"""
AITE (AI Task Exposure) -- S&P 500 job postings
================================================
Builds a firm-level AI Task Exposure measure from job postings.

Pipeline
  1. Job description -> task phrases (spaCy verb-object pairs + noun chunks;
     boilerplate such as EEO / benefits / pay language is dropped).
  2. Task phrases -> O*NET Generalized Work Activities (semantic matching,
     all-mpnet-base-v2 cosine similarity to the 41 activity names).
  3. Work activities -> SOC occupation: a posting's activity profile, its
     task phrases (vs O*NET task statements) and its job title (vs O*NET
     alternate titles) are compared with the O*NET occupations (blended cosine).
  4. Merge O*NET importance (IM) and level (LV) for the (SOC, activity) pair.
  5. Merge the taxonomy score for the (SOC, activity) pair: PV / DA / TK / AG
     (0-2, LLM-scored per Prompt.docx) reduced to one index by PCA (PC1,
     min-max scaled to [0, 1]; higher = more automatable / exposed).
  6. AITE_posting = sum_a(IM*LV * index) / sum_a(IM*LV) over the activities
     the posting actually contains (the weighted-average form of Felten et al.
     2021, which divides by the sum of weights).
  7. Aggregate: posting -> occupation (SOC) -> industry -> firm.
  8. Validate: compare with AIOE (Felten et al.) and with employee-review
     job titles matched to SOC.

No regressions here.

Run with the Anaconda base env (spaCy / sentence-transformers):
    python scripts/compute_aite_sp500.py
    python scripts/compute_aite_sp500.py --tickers AAPL BBY JPM XOM      # quick test

Outputs (data/processed/sp500_aite/)
    posting_level_aite.csv, occupation_level_aite.csv, soc_group_aite.csv,
    industry_level_aite.csv, sector_level_aite.csv, firm_level_aite.csv,
    review_verification_firm.csv, hand_check_sample.csv, coverage_summary.json,
    missing_firms.csv, postings_by_date.csv, taxonomy_pca.json,
    activity_summary.csv, phrase_activity_sample.csv
    reports/sp500_aite_diagnostics.txt
"""

import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
PROJECT_ROOT = SCRIPT_DIR.parent

JOBS_DIR_DEFAULT = PROJECT_ROOT / "data" / "raw" / "jobs" / "company"
REVIEWS_DIR_DEFAULT = PROJECT_ROOT / "data" / "raw" / "reviews" / "company"
CONFIG_PATH = PROJECT_ROOT / "config" / "sp500_companies.json"
GICS_MAP_PATH = PROJECT_ROOT / "config" / "gics_sector_map.json"
WORK_ACT_PATH = PROJECT_ROOT / "data" / "raw" / "Work_Activities_Scale.txt"
SCORES_PATH = PROJECT_ROOT / "data" / "processed" / "onet_work_activities_scores.csv"
OCC_PATH = PROJECT_ROOT / "data" / "raw" / "All_Occupations.xlsx"
AIOE_PATH = PROJECT_ROOT / "data" / "raw" / "AIOE and AIIE.xlsx"
ONET31_DIR = PROJECT_ROOT / "data" / "raw" / "onet_db_31_0" / "db_31_0_csv"
OUT_DIR_DEFAULT = PROJECT_ROOT / "data" / "processed" / "sp500_aite"
DIAG_PATH = PROJECT_ROOT / "reports" / "sp500_aite_diagnostics.txt"

SCORE_COLS = ["PV", "DA", "TK", "AG"]
MODEL_NAME = "all-mpnet-base-v2"

SOC_GROUPS = {
    "11": "Management", "13": "Business & Financial Operations", "15": "Computer & Mathematical",
    "17": "Architecture & Engineering", "19": "Life, Physical & Social Science",
    "21": "Community & Social Service", "23": "Legal", "25": "Educational Instruction & Library",
    "27": "Arts, Design, Entertainment, Sports & Media", "29": "Healthcare Practitioners & Technical",
    "31": "Healthcare Support", "33": "Protective Service", "35": "Food Preparation & Serving",
    "37": "Building & Grounds Cleaning & Maintenance", "39": "Personal Care & Service",
    "41": "Sales & Related", "43": "Office & Administrative Support",
    "45": "Farming, Fishing & Forestry", "47": "Construction & Extraction",
    "49": "Installation, Maintenance & Repair", "51": "Production",
    "53": "Transportation & Material Moving", "55": "Military Specific",
}

JUNK_TITLES = {"anonymous", "none given to me", "none", "na", "n/a", "unknown", "",
               "i do not want to say", "do not want to say", "prefer not to say"}
ABBREV_MAP = {
    "vp": "vice president", "svp": "senior vice president", "evp": "executive vice president",
    "ceo": "chief executive officer", "cfo": "chief financial officer", "coo": "chief operating officer",
    "cio": "chief information officer", "cto": "chief technology officer", "hr": "human resources",
    "it": "information technology", "ar": "accounts receivable", "a r": "accounts receivable",
    "ap": "accounts payable", "qa": "quality assurance", "qc": "quality control",
    "csr": "corporate social responsibility", "gm": "general manager", "rcm": "revenue cycle management",
    "esg": "environmental, social, and governance",
}
SENIORITY_TOKENS = {"sr", "jr", "senior", "junior", "i", "ii", "iii", "iv"}


def clean_title(t):
    if t is None or (isinstance(t, float) and np.isnan(t)):
        return None
    t = str(t).strip().lower()
    if t in ("", "nan"):
        return None
    t = re.sub(r"[()]", " ", t)
    for k, v in ABBREV_MAP.items():
        t = re.sub(rf"\b{k}\b", v, t)
    t = t.replace("&", " and ")
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = " ".join(w for w in t.split() if w not in SENIORITY_TOKENS).strip()
    return None if t in JUNK_TITLES else t


def extract_title_from_description(desc):
    if pd.isna(desc) or not isinstance(desc, str) or not desc.strip():
        return None
    first = re.split(r"[.\n]", desc.strip())[0]
    patterns = [
        r"^The\s+(.+?)\s+(?:is|will|shall|has|provides|supports|assists|ensures|manages|leads|oversees|reports)",
        r"^As\s+(?:a|an)\s+(.+?)\s*,",
        r"^We\s+are\s+(?:looking|seeking|hiring)\s+(?:for\s+)?(?:a|an)\s+(.+?)[\s,]",
        r"^The\s+(.+?)\s+role\b",
        r"^The\s+(.+?)\s+position\b",
    ]
    for pat in patterns:
        m = re.search(pat, first, re.IGNORECASE)
        if m and len(m.group(1).split()) <= 10:
            return m.group(1).strip()
    return None


def stamp(msg, t0):
    print(f"  [{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)


# =============================================================================
# Reference data: O*NET activities, taxonomy index, IM x LV weights
# =============================================================================

def load_reference():
    scores = pd.read_csv(SCORES_PATH)
    scores = scores.groupby(["SOC", "WorkActivity"], as_index=False)[SCORE_COLS].mean()

    wa = pd.read_csv(WORK_ACT_PATH, sep="\t")
    wa.columns = [c.strip() for c in wa.columns]
    wa["SOC"] = wa["O*NET-SOC Code"].str.extract(r"^(\d{2}-\d{4})")
    im = (wa[wa["Scale ID"] == "IM"].rename(columns={"Element Name": "WorkActivity", "Data Value": "IM"})
          .groupby(["SOC", "WorkActivity"], as_index=False)["IM"].mean())
    lv = (wa[wa["Scale ID"] == "LV"].rename(columns={"Element Name": "WorkActivity", "Data Value": "LV"})
          .groupby(["SOC", "WorkActivity"], as_index=False)["LV"].mean())
    tbl = scores.merge(im, on=["SOC", "WorkActivity"], how="inner").merge(lv, on=["SOC", "WorkActivity"], how="inner")
    tbl["weight"] = tbl["IM"] * tbl["LV"]

    activities = sorted(tbl["WorkActivity"].unique())
    counts = tbl.groupby("SOC")["WorkActivity"].nunique()
    soc_list = sorted(counts[counts == len(activities)].index)
    tbl = tbl[tbl["SOC"].isin(soc_list)].copy()

    # PCA composite of the four taxonomy scores (standardised, PC1, min-max -> [0, 1])
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(tbl[SCORE_COLS])
    pca = PCA(n_components=4).fit(X)
    pc1 = pca.transform(X)[:, 0]
    flipped = False
    if (pca.components_[0] > 0).sum() < 2:
        pc1, flipped = -pc1, True
    tbl["index"] = (pc1 - pc1.min()) / (pc1.max() - pc1.min())
    pca_info = {
        "n_rows": int(len(tbl)), "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "loadings_pc1": {c: float(v) for c, v in zip(SCORE_COLS, pca.components_[0] * (-1 if flipped else 1))},
        "flipped": flipped,
        "score_means": {c: float(tbl[c].mean()) for c in SCORE_COLS},
    }

    a_idx = {a: i for i, a in enumerate(activities)}
    s_idx = {s: i for i, s in enumerate(soc_list)}
    W = np.zeros((len(soc_list), len(activities)), dtype=np.float32)
    IDX = np.zeros_like(W)
    for s, a, w, ix in zip(tbl["SOC"], tbl["WorkActivity"], tbl["weight"], tbl["index"]):
        W[s_idx[s], a_idx[a]] = w
        IDX[s_idx[s], a_idx[a]] = ix

    occ = pd.read_excel(OCC_PATH, sheet_name="All Occupations", header=2)
    occ = occ.rename(columns=lambda c: str(c).strip())
    occ["SOC"] = occ["Code"].astype(str).str.extract(r"^(\d{2}-\d{4})")
    occ = occ.dropna(subset=["SOC"]).drop_duplicates("SOC").set_index("SOC")["Occupation"]
    fallback = pd.read_csv(SCORES_PATH, usecols=["SOC", "Occupation"]).drop_duplicates("SOC").set_index("SOC")["Occupation"]
    soc_title = [occ.get(s, fallback.get(s, s)) for s in soc_list]
    soc_title_clean = [clean_title(t) or t.lower() for t in soc_title]

    occ_aite = (W * IDX).sum(1) / W.sum(1)

    # sensitivity index: equal-weight mean of the four scores (each coded 2 = most automatable), rescaled to [0, 1]
    tbl["index_eq"] = tbl[SCORE_COLS].mean(axis=1) / 2.0
    IDX_EQ = np.zeros_like(W)
    for s, a, ix in zip(tbl["SOC"], tbl["WorkActivity"], tbl["index_eq"]):
        IDX_EQ[s_idx[s], a_idx[a]] = ix
    occ_aite_eq = (W * IDX_EQ).sum(1) / W.sum(1)
    pca_info["corr_pc1_vs_equal_weight_rows"] = float(np.corrcoef(tbl["index"], tbl["index_eq"])[0, 1])

    # residual "All Other" catch-all occupations and military occupations are not candidates for posting matches
    candidate = np.array([("all other" not in t.lower()) and not s.startswith("55-")
                          for s, t in zip(soc_list, soc_title)])
    return {
        "activities": activities, "soc_list": soc_list, "soc_title": soc_title,
        "soc_title_clean": soc_title_clean, "W": W, "IDX": IDX, "IDX_EQ": IDX_EQ, "occ_aite": occ_aite,
        "occ_aite_eq": occ_aite_eq, "candidate": candidate, "pca_info": pca_info, "tbl": tbl,
    }


def load_onet31_text(soc_list, activities):
    """O*NET 31.0 text resources: alternate/reported job titles, task statements and work-activity definitions,
    aggregated to the 6-digit SOC codes used everywhere else."""
    s_idx = {s: i for i, s in enumerate(soc_list)}
    six = lambda ser: ser.astype(str).str.extract(r"^(\d{2}-\d{4})")[0]

    jt = pd.read_csv(ONET31_DIR / "job_titles.csv")
    rt = pd.read_csv(ONET31_DIR / "sample_of_reported_titles.csv")
    od = pd.read_csv(ONET31_DIR / "occupation_data.csv")
    titles = pd.concat([
        pd.DataFrame({"soc": six(jt["O*NET-SOC Code"]), "t": jt["Job Title"], "official": False}),
        pd.DataFrame({"soc": six(jt["O*NET-SOC Code"]), "t": jt["Title"], "official": True}),
        pd.DataFrame({"soc": six(rt["O*NET-SOC Code"]), "t": rt["Reported Job Title"], "official": False}),
        pd.DataFrame({"soc": six(od["O*NET-SOC Code"]), "t": od["Title"], "official": True}),
    ], ignore_index=True)
    titles = titles[titles["soc"].isin(s_idx)]
    titles["t"] = titles["t"].apply(clean_title)
    titles = titles.dropna().copy()
    titles["i"] = titles["soc"].map(s_idx)
    titles = (titles.sort_values(["i", "official"], ascending=[True, False], kind="stable")
              .drop_duplicates(["i", "t"]).reset_index(drop=True))

    ts = pd.read_csv(ONET31_DIR / "task_statements.csv")
    ts["soc"] = six(ts["O*NET-SOC Code"])
    ts = ts[ts["soc"].isin(s_idx)].copy()
    ts["i"] = ts["soc"].map(s_idx)

    cm = pd.read_csv(ONET31_DIR / "content_model_reference.csv")
    desc = dict(zip(cm["Element Name"], cm["Description"]))
    act_text = [f"{a}: {desc.get(a, '')}".strip().rstrip(":") for a in activities]
    return titles, ts, act_text


def load_aioe():
    a = pd.read_excel(AIOE_PATH, sheet_name="AIOE")
    a = a.rename(columns={"SOC Code": "SOC"})[["SOC", "AIOE"]]
    lm = pd.read_excel(AIOE_PATH, sheet_name="LM AIOE").rename(
        columns={"SOC Code": "SOC", "Language Modeling AIOE": "LM_AIOE"})[["SOC", "LM_AIOE"]]
    out = a.merge(lm, on="SOC", how="outer")
    out["SOC"] = out["SOC"].astype(str).str.extract(r"^(\d{2}-\d{4})")[0]
    return out.drop_duplicates("SOC")


# =============================================================================
# Postings
# =============================================================================

def load_postings(jobs_dir, tickers, max_jobs):
    files = sorted(jobs_dir.glob("*_jobs.csv"))
    if tickers:
        wanted = {t.upper() for t in tickers}
        files = [f for f in files if f.stem.replace("_jobs", "").upper() in wanted]
    use = {"ticker", "Job_id", "Title_raw", "description", "description_bullets", "scrape_date", "Company"}
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f, usecols=lambda c: c in use, dtype={"Job_id": str}))
        except Exception as e:
            print(f"  WARNING: could not read {f.name}: {e}")
    jobs = pd.concat(frames, ignore_index=True)
    n_raw = len(jobs)
    has_id = jobs["Job_id"].notna()
    jobs = pd.concat([jobs[has_id].drop_duplicates("Job_id"), jobs[~has_id]], ignore_index=True)
    n_dedup = len(jobs)

    null_title = jobs["Title_raw"].isna()
    rec = jobs.loc[null_title, "description"].apply(extract_title_from_description)
    jobs.loc[null_title, "Title_raw"] = rec
    n_recovered = int(null_title.sum() - jobs["Title_raw"].isna().sum())

    desc = jobs["description"].fillna("").astype(str).str.strip()
    bullets = jobs["description_bullets"].fillna("").astype(str).str.strip() if "description_bullets" in jobs else ""
    jobs["text"] = np.where(desc.str.len() > 0, desc, bullets)
    no_text = jobs["text"].str.len() == 0
    n_no_text = int(no_text.sum())
    jobs = jobs[~no_text].reset_index(drop=True)
    jobs["title_clean"] = jobs["Title_raw"].apply(clean_title)

    if max_jobs and len(jobs) > max_jobs:
        jobs = jobs.sample(n=max_jobs, random_state=42).reset_index(drop=True)

    stats = {"files_read": len(files), "rows_raw": int(n_raw), "rows_after_dedup": int(n_dedup),
             "titles_recovered_from_description": n_recovered, "rows_dropped_no_text": n_no_text,
             "rows_final": int(len(jobs)), "rows_no_title": int(jobs["title_clean"].isna().sum())}
    return jobs, stats


def extract_phrases(unique_texts, n_process, cache_file, t0):
    key = hashlib.md5("".join(hashlib.md5(t.encode()).hexdigest() for t in unique_texts).encode()).hexdigest()
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            c = pickle.load(f)
        if c.get("key") == key:
            stamp(f"phrase cache hit ({len(c['id2phrase']):,} distinct phrases)", t0)
            return c["id2phrase"], c["doc_ids"]

    import multiprocessing as mp
    import aite_phrases
    CH = 100
    chunks = [(i, unique_texts[i:i + CH]) for i in range(0, len(unique_texts), CH)]
    phrase2id, doc_ids, done = {}, [None] * len(unique_texts), 0
    with mp.Pool(n_process, initializer=aite_phrases.init_worker) as pool:
        for start, res in pool.imap_unordered(aite_phrases.extract_chunk, chunks):
            for j, phrases in enumerate(res):
                doc_ids[start + j] = np.array([phrase2id.setdefault(p, len(phrase2id)) for p in phrases], dtype=np.int32)
            done += len(res)
            if (done // CH) % 100 == 0:
                stamp(f"phrase extraction {done:,}/{len(unique_texts):,}", t0)
    id2phrase = [None] * len(phrase2id)
    for p, i in phrase2id.items():
        id2phrase[i] = p
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump({"key": key, "id2phrase": id2phrase, "doc_ids": doc_ids}, f, protocol=4)
    return id2phrase, doc_ids


def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def embed(model, texts, batch=512):
    return model.encode(list(texts), batch_size=batch, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def cached_embed(model, texts, cache_dir, name):
    key = hashlib.md5("|".join(texts).encode()).hexdigest()[:12]
    f = Path(cache_dir) / f"{name}_{key}.npy"
    if f.exists():
        return np.load(f)
    E = embed(model, texts)
    np.save(f, E)
    return E


def l2rows(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return np.divide(M, n, out=np.zeros_like(M), where=n > 0)


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs-dir", default=str(JOBS_DIR_DEFAULT))
    ap.add_argument("--reviews-dir", default=str(REVIEWS_DIR_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--tickers", nargs="+", default=None)
    ap.add_argument("--max-jobs", type=int, default=None)
    ap.add_argument("--n-process", type=int, default=max(1, min(12, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--min-phrase-freq", type=int, default=5, help="min number of postings containing a phrase")
    ap.add_argument("--vocab-size", type=int, default=100000)
    ap.add_argument("--act-thresh", type=float, default=0.30, help="min cosine(phrase, activity name)")
    ap.add_argument("--min-mentions", type=int, default=1, help="phrases needed for an activity to count as present")
    ap.add_argument("--w-task", type=float, default=0.50, help="tie-break weight: task phrases vs O*NET task statements")
    ap.add_argument("--w-act", type=float, default=0.50, help="tie-break weight: activity profile vs IM x LV profile")
    ap.add_argument("--hub-gamma", type=float, default=1.0, help="strength of the hubness correction on title similarity")
    ap.add_argument("--title-delta", type=float, default=0.10, help="occupations within this title-cosine of the best are candidates")
    ap.add_argument("--accept", type=float, default=0.70, help="min best title cosine to accept a posting->SOC match")
    ap.add_argument("--title-min", type=float, default=0.70, help="min title cosine for review title->SOC")
    ap.add_argument("--skip-reviews", action="store_true")
    ap.add_argument("--rebuild-cache", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "all" if not args.tickers and not args.max_jobs else hashlib.md5(
        (",".join(sorted(args.tickers or [])) + str(args.max_jobs)).encode()).hexdigest()[:8]
    cache_dir = out_dir / f"cache_{tag}"
    cache_dir.mkdir(exist_ok=True)

    print("=" * 70)
    print("AITE -- AI Task Exposure, S&P 500 job postings")
    print("=" * 70)

    # ---- reference ----------------------------------------------------------------------
    print("\nStep 0: O*NET reference data + taxonomy index")
    ref = load_reference()
    activities, soc_list = ref["activities"], ref["soc_list"]
    W, IDX = ref["W"], ref["IDX"]
    print(f"  {len(activities)} work activities, {len(soc_list)} occupations with full IM/LV/taxonomy coverage")
    print(f"  PCA PC1 explains {ref['pca_info']['explained_variance_ratio'][0]:.1%}; loadings {ref['pca_info']['loadings_pc1']}")
    (out_dir / "taxonomy_pca.json").write_text(json.dumps(ref["pca_info"], indent=2))
    aioe = load_aioe()

    cfg = pd.DataFrame(json.load(open(CONFIG_PATH, encoding="utf-8"))["companies"])
    gmap = json.load(open(GICS_MAP_PATH, encoding="utf-8"))
    ind2sector = {ind: sec for sec, inds in gmap.items() if not sec.startswith("_") for ind in inds}
    cfg["industry"] = cfg["sector"]
    cfg["gics_sector"] = cfg["industry"].map(ind2sector).fillna("Unmapped")
    print(f"  Unmapped industries: {sorted(cfg.loc[cfg['gics_sector'] == 'Unmapped', 'industry'].unique())}")

    # ---- postings ------------------------------------------------------------------------
    print("\nStep 1: Load postings")
    jobs, jstats = load_postings(Path(args.jobs_dir), args.tickers, args.max_jobs)
    print(f"  {jstats}")
    jobs["text_key"] = jobs["text"].str.lower().str.strip().map(lambda s: hashlib.md5(s.encode()).hexdigest())
    doc_index, uniq_idx = pd.factorize(jobs["text_key"])
    uniq_texts = jobs.groupby(doc_index)["text"].first().tolist()
    jobs["doc"] = doc_index
    stamp(f"{len(jobs):,} postings, {len(uniq_texts):,} unique descriptions", t0)

    # ---- phrases ---------------------------------------------------------------------------
    print("\nStep 2: Task-phrase extraction")
    cf = cache_dir / "phrases.pkl"
    if args.rebuild_cache and cf.exists():
        cf.unlink()
    id2phrase, doc_ids = extract_phrases(uniq_texts, args.n_process, cf, t0)

    df_counts = np.bincount(np.concatenate(doc_ids), minlength=len(id2phrase))
    keep = np.where(df_counts >= args.min_phrase_freq)[0]
    keep = keep[np.argsort(-df_counts[keep], kind="stable")][:args.vocab_size]
    remap = -np.ones(len(id2phrase), dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    vocab = [id2phrase[i] for i in keep]
    rows = np.repeat(np.arange(len(doc_ids)), [len(d) for d in doc_ids])
    cols = remap[np.concatenate(doc_ids)]
    ok = cols >= 0
    X = sparse.csr_matrix((np.ones(ok.sum(), dtype=np.float32), (rows[ok], cols[ok])),
                          shape=(len(doc_ids), len(vocab)))
    stamp(f"vocab: {len(vocab):,} phrases (df>={args.min_phrase_freq}); mean {X.getnnz(1).mean():.0f} vocab phrases per description", t0)

    # ---- embeddings ------------------------------------------------------------------------
    print("\nStep 3: Embeddings + phrase -> work-activity matching")
    model = get_model()
    vhash = hashlib.md5(("|".join(vocab)).encode()).hexdigest()[:12]
    vfile = cache_dir / f"vocab_emb_{vhash}.npy"
    if vfile.exists():
        E_vocab = np.load(vfile)
    else:
        E_vocab = embed(model, vocab)
        np.save(vfile, E_vocab)
    stamp(f"embedded {len(vocab):,} phrases", t0)

    onet_titles, onet_tasks, act_text = load_onet31_text(soc_list, activities)
    own = pd.DataFrame({"soc": soc_list, "t": ref["soc_title_clean"], "i": range(len(soc_list)), "official": True})
    onet_titles = (pd.concat([onet_titles[["soc", "t", "i", "official"]], own])
                   .sort_values(["i", "official"], ascending=[True, False], kind="stable")
                   .drop_duplicates(["i", "t"]).reset_index(drop=True))
    # generic alternate titles (listed under several occupations, e.g. "project manager") cannot discriminate
    n_owner = onet_titles.groupby("t")["i"].transform("nunique")
    n_before = len(onet_titles)
    onet_titles = onet_titles[onet_titles["official"] | (n_owner <= 3)].sort_values("i", kind="stable").reset_index(drop=True)
    print(f"  dropped {n_before - len(onet_titles):,} ambiguous alternate titles (listed under >3 occupations)")
    n_no_tasks = len(soc_list) - onet_tasks["i"].nunique()
    print(f"  O*NET 31.0 text: {len(onet_titles):,} titles, {len(onet_tasks):,} task statements "
          f"({n_no_tasks} SOCs without task statements in v31)")
    E_act = embed(model, act_text)                                           # "name: O*NET definition"
    sims = E_vocab @ E_act.T
    best_a = sims.argmax(1)
    best_s = sims[np.arange(len(vocab)), best_a]
    mapped = best_s >= args.act_thresh
    phrase_act = np.where(mapped, best_a, -1)
    print(f"  phrases mapped to an activity (cos >= {args.act_thresh}): {mapped.mean():.1%}")
    rng = np.random.default_rng(0)
    samp = rng.choice(len(vocab), size=min(300, len(vocab)), replace=False)
    pd.DataFrame({"phrase": [vocab[i] for i in samp], "activity": [activities[best_a[i]] for i in samp],
                  "cosine": best_s[samp].round(3), "mapped": mapped[samp]}).to_csv(
        out_dir / "phrase_activity_sample.csv", index=False)

    PA = sparse.csr_matrix((np.ones(mapped.sum(), dtype=np.float32),
                            (np.where(mapped)[0], best_a[mapped])), shape=(len(vocab), len(activities)))
    M = np.asarray((X @ PA).todense(), dtype=np.float32)                     # docs x 41 mention counts
    rs = np.asarray(X.sum(1)).ravel()
    Xn = sparse.diags(np.divide(1.0, rs, out=np.zeros_like(rs), where=rs > 0)) @ X
    docE = l2rows(np.asarray(Xn @ E_vocab, dtype=np.float32))                # docs x 768
    stamp("built activity-mention matrix and description embeddings", t0)

    # ---- SOC assignment ---------------------------------------------------------------------
    print("\nStep 4: Title + O*NET tasks + work activities -> SOC")
    n_soc = len(soc_list)
    # (a) O*NET titles: official title + alternate + reported titles (generic ones removed above)
    shared_cache = out_dir / "cache_onet"
    shared_cache.mkdir(exist_ok=True)
    E_otitle = cached_embed(model, onet_titles["t"].tolist(), shared_cache, "onet_titles")
    o_soc = onet_titles["i"].values
    starts = np.r_[0, np.where(np.diff(o_soc) != 0)[0] + 1]
    assert len(starts) == n_soc, "every candidate SOC needs at least one title"
    # (b) O*NET task statements: centroid embedding per SOC
    E_task = cached_embed(model, onet_tasks["Task"].tolist(), shared_cache, "onet_tasks")
    E_task_soc = np.zeros((n_soc, E_task.shape[1]), dtype=np.float32)
    np.add.at(E_task_soc, onet_tasks["i"].values, E_task)
    E_task_soc = l2rows(E_task_soc)
    stamp(f"embedded {len(onet_titles):,} O*NET titles and {len(onet_tasks):,} task statements", t0)

    # posting titles: full cleaned title, and its first segment ("Role - Team/Location" -> "Role")
    seg = jobs["Title_raw"].astype(str).str.split(r"\s[-\u2013\u2014|/]\s|,|:|\(", n=1, regex=True).str[0].apply(clean_title)
    jobs["title_seg"] = np.where(seg.fillna("").str.split().str.len() >= 2, seg, jobs["title_clean"])
    titles = sorted(set(jobs["title_clean"].dropna()) | set(jobs["title_seg"].dropna()))
    E_post_title = embed(model, titles)
    TS = np.zeros((len(titles) + 1, n_soc), dtype=np.float32)                # title -> SOC (max over O*NET titles)
    for s0 in range(0, len(titles), 1500):
        sims_t = E_post_title[s0:s0 + 1500] @ E_otitle.T
        TS[s0:s0 + len(sims_t)] = np.maximum.reduceat(sims_t, starts, axis=1)
    t_index = {t: i for i, t in enumerate(titles)}
    title_idx = jobs["title_clean"].map(t_index).fillna(len(titles)).astype(int).values
    seg_idx = jobs["title_seg"].map(t_index).fillna(len(titles)).astype(int).values
    doc_idx = jobs["doc"].values
    stamp("title similarities computed", t0)

    A_n = l2rows(W)
    mu = A_n.mean(0)
    A_c = l2rows(A_n - mu)
    cand = ref["candidate"]
    # hubness correction: occupations whose title lists are generically similar to every posting title are penalised
    hub = TS[:len(titles)].mean(0)
    hub_c = (hub - hub[cand].mean()).astype(np.float32)
    print(f"  most 'hub-like' occupations (avg title similarity): "
          f"{[ref['soc_title'][i] for i in np.argsort(-np.where(cand, hub, -1))[:6]]}")

    n = len(jobs)
    best = np.zeros(n, dtype=int)
    b_bl = np.zeros(n, dtype=np.float32)
    b_t, b_d, b_a, b_gap = (np.zeros(n, dtype=np.float32) for _ in range(4))
    CH = 8000
    for s in range(0, n, CH):
        sl = slice(s, min(n, s + CH))
        T = np.maximum(TS[title_idx[sl]], TS[seg_idx[sl]])
        Ta = T - args.hub_gamma * hub_c
        Ta[:, ~cand] = -9.0
        tmax = Ta.max(1, keepdims=True)
        plausible = Ta >= tmax - args.title_delta
        D = docE[doc_idx[sl]] @ E_task_soc.T                                  # phrases vs O*NET task statements
        v = l2rows(M[doc_idx[sl]])
        has = (np.linalg.norm(v, axis=1, keepdims=True) > 0)
        vc = l2rows((v - mu) * has)
        Ac = vc @ A_c.T                                                       # activity profile vs IM x LV profile
        R = np.where(plausible, Ta + args.w_task * D + args.w_act * Ac, -np.inf)
        b = R.argmax(1)
        r = np.arange(len(b))
        Rs = np.sort(R, axis=1)
        best[sl], b_t[sl], b_d[sl], b_a[sl] = b, T[r, b], D[r, b], Ac[r, b]
        b_bl[sl] = T[r, b]
        b_gap[sl] = Rs[:, -1] - np.where(np.isfinite(Rs[:, -2]), Rs[:, -2], Rs[:, -1])
    stamp("assigned best SOC for every posting", t0)

    has_title = jobs["title_clean"].notna().values
    accepted = (b_bl >= args.accept) & has_title
    jobs["soc"] = np.where(accepted, np.array(soc_list)[best], None)
    jobs["soc_title"] = np.where(accepted, np.array(ref["soc_title"])[best], None)
    jobs["match_score"], jobs["title_cos"], jobs["task_cos"], jobs["act_cos"] = b_bl, b_t, b_d, b_a
    jobs["match_gap"] = b_gap
    jobs["soc_candidate"] = np.array(soc_list)[best]
    jobs["soc_candidate_title"] = np.array(ref["soc_title"])[best]

    # ---- AITE ---------------------------------------------------------------------------------
    print("\nStep 5: AITE (IM x LV weights, PCA taxonomy index)")
    Mp = M[doc_idx]
    Ws, Is, Is_eq = W[best], IDX[best], ref["IDX_EQ"][best]
    present = (Mp >= args.min_mentions).astype(np.float32)
    den = (present * Ws).sum(1)
    empty = np.full(n, np.nan, dtype=np.float32)
    aite = np.divide((present * Ws * Is).sum(1), den, out=empty.copy(), where=den > 0)
    aite_eq = np.divide((present * Ws * Is_eq).sum(1), den, out=empty.copy(), where=den > 0)
    Mw = Mp * Ws
    aite_m = np.divide((Mw * Is).sum(1), Mw.sum(1), out=empty.copy(), where=Mw.sum(1) > 0)
    jobs["n_activities"] = present.sum(1).astype(int)
    jobs["AITE"] = np.where(accepted, aite, np.nan)
    jobs["AITE_eq"] = np.where(accepted, aite_eq, np.nan)
    jobs["AITE_mention"] = np.where(accepted, aite_m, np.nan)
    jobs["AITE_occ"] = np.where(accepted, ref["occ_aite"][best], np.nan)
    jobs["AITE_occ_eq"] = np.where(accepted, ref["occ_aite_eq"][best], np.nan)
    jobs = jobs.merge(aioe.rename(columns={"SOC": "soc"}), on="soc", how="left")
    jobs["soc_group"] = jobs["soc"].str[:2]
    jobs = jobs.merge(cfg[["ticker", "name", "industry", "gics_sector"]], on="ticker", how="left")
    scored = jobs["AITE"].notna()
    stamp(f"{accepted.sum():,}/{n:,} postings matched to a SOC; {scored.sum():,} received an AITE score", t0)

    # top activities for hand check
    top_acts = []
    for row in Mp:
        idxs = np.argsort(-row)[:3]
        top_acts.append("; ".join(f"{activities[i]} ({int(row[i])})" for i in idxs if row[i] > 0))
    jobs["top_activities"] = top_acts

    # ---- outputs: posting / occupation / group / industry / sector / firm ----------------------
    print("\nStep 6: Aggregation")
    post_cols = ["ticker", "name", "Job_id", "Title_raw", "title_clean", "soc", "soc_title", "soc_candidate", "soc_candidate_title", "match_score",
                 "title_cos", "task_cos", "act_cos", "match_gap", "n_activities", "AITE", "AITE_eq", "AITE_mention", "AITE_occ", "AITE_occ_eq",
                 "AIOE", "LM_AIOE", "industry", "gics_sector", "scrape_date"]
    jobs[post_cols].to_csv(out_dir / "posting_level_aite.csv", index=False)

    sc = jobs[scored].copy()
    occ = pd.DataFrame({"soc": soc_list, "soc_title": ref["soc_title"], "AITE_occ": ref["occ_aite"],
                        "AITE_occ_eq": ref["occ_aite_eq"]})
    occ["soc_group"] = occ["soc"].str[:2]
    occ["soc_group_name"] = occ["soc_group"].map(SOC_GROUPS)
    g = sc.groupby("soc").agg(n_postings=("AITE", "size"), n_firms=("ticker", "nunique"),
                              AITE_posting_mean=("AITE", "mean"), AITE_eq_posting_mean=("AITE_eq", "mean")).reset_index()
    occ = occ.merge(g, on="soc", how="left").merge(aioe.rename(columns={"SOC": "soc"}), on="soc", how="left")
    occ["n_postings"] = occ["n_postings"].fillna(0).astype(int)
    occ.to_csv(out_dir / "occupation_level_aite.csv", index=False)

    grp = sc.groupby("soc_group").agg(n_postings=("AITE", "size"), n_firms=("ticker", "nunique"),
                                      AITE_posting_mean=("AITE", "mean"), AITE_eq_posting_mean=("AITE_eq", "mean"),
                                      AITE_occ_mean=("AITE_occ", "mean"), AIOE_mean=("AIOE", "mean")).reset_index()
    grp["soc_group_name"] = grp["soc_group"].map(SOC_GROUPS)
    grp.to_csv(out_dir / "soc_group_aite.csv", index=False)

    firm = sc.groupby("ticker").agg(
        AITE_mean=("AITE", "mean"), AITE_median=("AITE", "median"), AITE_sd=("AITE", "std"),
        AITE_eq_mean=("AITE_eq", "mean"), AITE_mention_mean=("AITE_mention", "mean"),
        AITE_occ_mean=("AITE_occ", "mean"), AITE_occ_eq_mean=("AITE_occ_eq", "mean"),
        AIOE_mean=("AIOE", "mean"), LM_AIOE_mean=("LM_AIOE", "mean"),
        n_scored=("AITE", "size"), n_occupations=("soc", "nunique")).reset_index()
    tot = jobs.groupby("ticker").size().rename("n_postings").reset_index()
    firm = firm.merge(tot, on="ticker", how="right").merge(
        cfg[["ticker", "name", "industry", "gics_sector"]], on="ticker", how="left")
    firm["share_scored"] = firm["n_scored"] / firm["n_postings"]
    firm.to_csv(out_dir / "firm_level_aite.csv", index=False)

    fi = firm[firm["n_scored"].fillna(0) >= 1]
    ind = sc.groupby(["industry", "gics_sector"]).agg(n_postings=("AITE", "size"), n_firms=("ticker", "nunique"),
                                                      AITE_posting_mean=("AITE", "mean"),
                                                      AITE_eq_posting_mean=("AITE_eq", "mean")).reset_index()
    ind = ind.merge(fi.groupby("industry")[["AITE_mean", "AITE_eq_mean"]].mean().add_suffix("_firm_avg").reset_index(), on="industry")
    ind.to_csv(out_dir / "industry_level_aite.csv", index=False)
    sec = sc.groupby("gics_sector").agg(n_postings=("AITE", "size"), n_firms=("ticker", "nunique"),
                                        AITE_posting_mean=("AITE", "mean"),
                                        AITE_eq_posting_mean=("AITE_eq", "mean")).reset_index()
    sec = sec.merge(fi.groupby("gics_sector")[["AITE_mean", "AITE_eq_mean"]].mean().add_suffix("_firm_avg").reset_index(), on="gics_sector")
    sec.to_csv(out_dir / "sector_level_aite.csv", index=False)

    act_tbl = ref["tbl"].groupby("WorkActivity").agg(index_mean=("index", "mean"), PV=("PV", "mean"), DA=("DA", "mean"),
                                                     TK=("TK", "mean"), AG=("AG", "mean")).reset_index()
    act_tbl["mentions"] = [int(M[:, i].sum()) for i in range(len(activities))]
    act_tbl.to_csv(out_dir / "activity_summary.csv", index=False)

    # ---- unique job title -> SOC mapping (one row per cleaned posting title) -------------------
    tt = jobs.dropna(subset=["title_clean"])
    per = (tt.groupby(["title_clean", "soc_candidate", "soc_candidate_title"])
           .agg(n_with_soc=("ticker", "size"), cosine_similarity=("match_score", "mean")).reset_index())
    top = per.sort_values(["title_clean", "n_with_soc"], ascending=[True, False]).drop_duplicates("title_clean")
    tot = tt.groupby("title_clean").agg(n_postings=("ticker", "size"), n_firms=("ticker", "nunique"),
                                        example_raw_title=("Title_raw", "first")).reset_index()
    tmap = tot.merge(top, on="title_clean")
    tmap["soc_agreement"] = tmap["n_with_soc"] / tmap["n_postings"]
    tmap["low_confidence"] = tmap["cosine_similarity"] < args.accept
    tmap = tmap.rename(columns={"title_clean": "job_title", "soc_candidate": "soc_code", "soc_candidate_title": "soc_title"})
    tmap = tmap[["job_title", "example_raw_title", "n_postings", "n_firms", "soc_code", "soc_title", "cosine_similarity",
                 "low_confidence", "soc_agreement"]].sort_values("n_postings", ascending=False)
    tmap.to_csv(out_dir / "job_title_to_soc_mapping.csv", index=False)

    # ---- coverage ----------------------------------------------------------------------------
    jobs_tickers = set(jobs["ticker"].unique())
    miss = cfg[~cfg["ticker"].isin(jobs_tickers)][["ticker", "name", "industry", "gics_sector"]].copy()
    all_files = {f.stem.replace("_jobs", "") for f in Path(args.jobs_dir).glob("*_jobs.csv")}
    miss["reason"] = np.where(miss["ticker"].isin(all_files), "job file present but no usable postings", "no job file scraped")
    if args.tickers:
        miss = miss[miss["ticker"].isin({t.upper() for t in args.tickers})]
    miss.to_csv(out_dir / "missing_firms.csv", index=False)
    dates = pd.to_datetime(jobs["scrape_date"], errors="coerce")
    pd.DataFrame({"scrape_date": dates.dt.date.value_counts().sort_index().index,
                  "postings": dates.dt.date.value_counts().sort_index().values}).to_csv(
        out_dir / "postings_by_date.csv", index=False)
    coverage = {
        "sp500_firms_in_config": int(len(cfg)), "firms_with_postings": int(len(jobs_tickers)),
        "firms_missing": int(len(miss)), "postings_total": int(len(jobs)),
        "postings_matched_to_soc": int(accepted.sum()), "postings_scored": int(scored.sum()),
        "unique_descriptions": int(len(uniq_texts)), "industries_covered": int(jobs["industry"].nunique()),
        "gics_sectors_covered": int(jobs["gics_sector"].nunique()),
        "scrape_date_min": str(dates.min().date()), "scrape_date_max": str(dates.max().date()),
        "n_scrape_days": int(dates.dt.date.nunique()), "posting_load_stats": jstats,
        "params": {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()},
        "phrases": {"vocab": int(len(vocab)), "share_mapped_to_activity": float(mapped.mean())},
        "soc_match": {"accept_threshold": args.accept, "mean_match_score": float(b_bl[has_title].mean()),
                      "share_accepted_of_titled": float(accepted[has_title].mean())},
    }

    # ---- hand-check sample ---------------------------------------------------------------------
    u = jobs.drop_duplicates(["title_clean", "soc_candidate"]).dropna(subset=["title_clean"])
    def take(df, k, seed):
        return df.sample(n=min(k, len(df)), random_state=seed)
    q25, q75 = u["match_score"].quantile(0.25), u["match_score"].quantile(0.75)
    hi = u[u["match_score"] >= q75]
    mid = u[(u["match_score"] >= q25) & (u["match_score"] < q75)]
    lo = u[u["match_score"] < q25]
    hc = pd.concat([take(hi, 30, 11).assign(stratum="top quartile of match score"),
                    take(mid, 30, 12).assign(stratum="middle 50%"),
                    take(lo, 30, 13).assign(stratum="bottom quartile")])
    hc["accepted"] = hc["match_score"] >= args.accept
    hc["description_start"] = hc["text"].str.slice(0, 260)
    hc[["stratum", "accepted", "ticker", "Title_raw", "soc_candidate", "soc_candidate_title", "match_score", "title_cos",
        "task_cos", "act_cos", "match_gap", "top_activities", "AITE", "description_start"]].to_csv(
        out_dir / "hand_check_sample.csv", index=False)

    # ---- review verification ---------------------------------------------------------------------
    verify = pd.DataFrame()
    if not args.skip_reviews:
        print("\nStep 7: Review verification")
        rfiles = sorted(Path(args.reviews_dir).glob("*_reviews.csv"))
        if args.tickers:
            wanted = {t.upper() for t in args.tickers}
            rfiles = [f for f in rfiles if f.stem.replace("_reviews", "").upper() in wanted]
        frames = []
        for f in rfiles:
            try:
                frames.append(pd.read_csv(f, usecols=["ticker", "job_title"]))
            except Exception as e:
                print(f"  WARNING: {f.name}: {e}")
        rev = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["ticker", "job_title"])
        rev["title_clean"] = rev["job_title"].apply(clean_title)
        stamp(f"{len(rev):,} reviews from {rev['ticker'].nunique()} firms; {rev['title_clean'].notna().sum():,} with a usable title", t0)
        rt = rev["title_clean"].dropna().unique().tolist()
        E_rt = embed(model, rt)
        rb, rv = np.zeros(len(rt), dtype=int), np.zeros(len(rt), dtype=np.float32)
        for s0 in range(0, len(rt), 1500):
            S = np.maximum.reduceat(E_rt[s0:s0 + 1500] @ E_otitle.T, starts, axis=1)
            S[:, ~cand] = -np.inf
            rb[s0:s0 + len(S)], rv[s0:s0 + len(S)] = S.argmax(1), S.max(1)
        r_soc = {t: (soc_list[b] if v >= args.title_min else None) for t, b, v in zip(rt, rb, rv)}
        rev["soc"] = rev["title_clean"].map(r_soc)
        rmap = pd.DataFrame({"job_title": rt, "soc_code": [soc_list[b] for b in rb],
                             "soc_title": [ref["soc_title"][b] for b in rb], "cosine_similarity": rv})
        rmap["n_reviews"] = rmap["job_title"].map(rev["title_clean"].value_counts())
        rmap["low_confidence"] = rmap["cosine_similarity"] < args.title_min
        rmap[["job_title", "n_reviews", "soc_code", "soc_title", "cosine_similarity", "low_confidence"]].sort_values(
            "n_reviews", ascending=False).to_csv(out_dir / "review_title_to_soc_mapping.csv", index=False)
        rev["soc_group"] = rev["soc"].str[:2]
        occ_aite = dict(zip(soc_list, ref["occ_aite"]))
        rev["AITE_occ"] = rev["soc"].map(occ_aite)
        rev["AITE_occ_eq"] = rev["soc"].map(dict(zip(soc_list, ref["occ_aite_eq"])))
        rows_v = []
        groups = sorted(SOC_GROUPS)
        for tk, gp in sc.groupby("ticker"):
            rg = rev[rev["ticker"] == tk]
            rm = rg[rg["soc"].notna()]
            if len(rm) == 0:
                continue
            p_counts = gp["soc_group"].value_counts().reindex(groups, fill_value=0).values.astype(float)
            r_counts = rm["soc_group"].value_counts().reindex(groups, fill_value=0).values.astype(float)
            cosg = float(p_counts @ r_counts / (np.linalg.norm(p_counts) * np.linalg.norm(r_counts) + 1e-12))
            psoc, rsoc = set(gp["soc"]), set(rm["soc"])
            rows_v.append({
                "ticker": tk, "n_reviews": len(rg), "n_reviews_matched": len(rm), "n_postings_scored": len(gp),
                "n_soc_postings": len(psoc), "n_soc_reviews": len(rsoc),
                "soc_group_cosine": cosg,
                "soc_coverage_share": len(psoc & rsoc) / len(psoc),
                "posting_weighted_coverage": float(gp["soc"].isin(rsoc).mean()),
                "AITE_occ_postings": float(gp["AITE_occ"].mean()), "AITE_occ_reviews": float(rm["AITE_occ"].mean()),
                "AITE_occ_eq_postings": float(gp["AITE_occ_eq"].mean()), "AITE_occ_eq_reviews": float(rm["AITE_occ_eq"].mean()),
            })
        verify = pd.DataFrame(rows_v)
        verify.to_csv(out_dir / "review_verification_firm.csv", index=False)
        coverage["reviews"] = {"reviews_total": int(len(rev)), "firms_with_reviews": int(rev["ticker"].nunique()),
                               "reviews_with_soc": int(rev["soc"].notna().sum()), "firms_verified": int(len(verify))}
        stamp(f"verification computed for {len(verify)} firms", t0)

    (out_dir / "coverage_summary.json").write_text(json.dumps(coverage, indent=2, default=str))

    # ---- diagnostics ---------------------------------------------------------------------------
    r_all = sc[["AITE", "AIOE"]].dropna()
    lines = ["=" * 70, "AITE diagnostics -- S&P 500 job postings", "=" * 70, "",
             f"postings loaded: {len(jobs):,}   matched to SOC: {accepted.sum():,}   scored: {scored.sum():,}",
             f"firms with postings: {len(jobs_tickers)}   missing from S&P 500 config: {len(miss)}",
             f"AITE (posting) mean {sc['AITE'].mean():.4f}  sd {sc['AITE'].std():.4f}  range [{sc['AITE'].min():.3f}, {sc['AITE'].max():.3f}]",
             f"AITE_occ occupation mean {np.mean(ref['occ_aite']):.4f}",
             f"posting-level corr(AITE, AIOE) = {r_all.corr().iloc[0, 1]:.3f}",
             f"runtime: {(time.time() - t0) / 60:.1f} min"]
    DIAG_PATH.parent.mkdir(parents=True, exist_ok=True)
    DIAG_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print("\nDone.")


if __name__ == "__main__":
    main()
