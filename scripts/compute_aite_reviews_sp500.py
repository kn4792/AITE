"""
AITE built from Glassdoor employee reviews only (S&P 500), compared with the posting-based AITE.

Same recipe as compute_aite_sp500.py, applied to review text instead of job descriptions:
  1. Review job title -> SOC by title cosine only (the canonical review mapping, cos >= 0.80,
     review_title_to_soc_mapping.csv from the posting run). Reviews have no description, so the
     task/activity tie-break used for postings is not available.
  2. Task phrases from the review body (pros + cons), with the same spaCy rules (verb-object pairs and
     2-4 word noun chunks, boilerplate filter). Vocabulary: phrases in >= 5 reviews, at most 100k.
  3. Each phrase -> nearest of the 41 O*NET work activities (cos >= 0.30, all-mpnet-base-v2).
  4. Review AITE = sum(present * IMxLV * index) / sum(present * IMxLV) over the activities the review
     mentions, with the weights of the review's SOC (PCA index and equal-weight index).

Firm measures (firms with >= 30 scored reviews):
  AITE_rev_mean     mean of review-level AITE
  AITE_rev_pooled   firm x SOC cells: pool all reviews' activities in the cell, score the cell, then
                    average cells weighted by review count (reviews are short, so pooling cuts noise)
  AITE_occ_rev      occupation mix only: mean O*NET AITE of the reviewers' SOCs (no review text)

Comparisons written to review_vs_posting_summary.txt:
  coverage; firm-level Pearson and Spearman correlations with posting AITE and AIOE; a task-signal test
  (firm mean of AITE minus its SOC's O*NET AITE, reviews vs postings); a within-SOC test on firm x SOC
  cells that have both postings and reviews; split-half reliability of firm means (reviews vs postings);
  which activities reviews mention vs postings; sector means; review AITE by year.

Run (about 15 min on CPU with 12 processes; the phrase cache makes reruns fast):
  python scripts/compute_aite_reviews_sp500.py
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import compute_aite_sp500 as ca  # noqa: E402

ROOT = SCRIPT_DIR.parent
POST_DIR = ROOT / "data" / "processed" / "sp500_aite"
OUT_DIR = ROOT / "data" / "processed" / "sp500_aite_reviews"
MIN_FIRM = 30


def load_reviews(reviews_dir, tickers=None):
    use = ["ticker", "job_title", "employee_status", "title", "rating", "date", "pros", "cons"]
    frames = []
    files = sorted(Path(reviews_dir).glob("*_reviews.csv"))
    if tickers:
        files = [f for f in files if f.stem.replace("_reviews", "").upper() in {t.upper() for t in tickers}]
    for f in files:
        try:
            frames.append(pd.read_csv(f, usecols=lambda c: c in use))
        except Exception as e:
            print(f"  WARNING: {f.name}: {e}")
    rev = pd.concat(frames, ignore_index=True)
    n_raw = len(rev)
    rev = rev.drop_duplicates(["ticker", "job_title", "date", "title", "pros", "cons"]).reset_index(drop=True)
    rev["text"] = (rev["pros"].fillna("").astype(str).str.strip() + ". "
                   + rev["cons"].fillna("").astype(str).str.strip()).str.strip(". ")
    rev["date"] = pd.to_datetime(rev["date"], format="%b %d, %Y", errors="coerce")
    rev["year"] = rev["date"].dt.year
    rev["title_clean"] = rev["job_title"].apply(ca.clean_title)
    return rev, n_raw


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return np.nan, np.nan, int(m.sum())
    return stats.pearsonr(a[m], b[m])[0], stats.spearmanr(a[m], b[m])[0], int(m.sum())


def split_half(df, key, val, min_n, seed=0):
    """Firm means from two random halves of each firm's items; Spearman-Brown corrected."""
    rng = np.random.default_rng(seed)
    d = df[[key, val]].dropna()
    d = d[d.groupby(key)[val].transform("size") >= min_n].copy()
    d["half"] = d.groupby(key)[val].transform(lambda s: rng.permutation(len(s)) % 2)
    h = d.groupby([key, "half"])[val].mean().unstack()
    r = h[0].corr(h[1])
    return r, 2 * r / (1 + r), len(h)


def score(present, Ws, Is):
    den = (present * Ws).sum(1)
    out = np.full(len(present), np.nan, dtype=np.float32)
    return np.divide((present * Ws * Is).sum(1), den, out=out, where=den > 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews-dir", default=str(ca.REVIEWS_DIR_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--n-process", type=int, default=max(1, min(12, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--min-phrase-freq", type=int, default=5)
    ap.add_argument("--vocab-size", type=int, default=100000)
    ap.add_argument("--act-thresh", type=float, default=0.30)
    ap.add_argument("--title-min", type=float, default=0.80)
    ap.add_argument("--min-firm", type=int, default=MIN_FIRM)
    ap.add_argument("--tickers", nargs="+", default=None, help="smoke test on a few firms (use another --out-dir)")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out_dir)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    print("Step 0: O*NET reference")
    ref = ca.load_reference()
    activities, soc_list = ref["activities"], ref["soc_list"]
    W, IDX, IDX_EQ = ref["W"], ref["IDX"], ref["IDX_EQ"]
    soc_i = {s: i for i, s in enumerate(soc_list)}
    aioe = ca.load_aioe()

    print("Step 1: Reviews + title -> SOC (canonical review mapping)")
    rev, n_raw = load_reviews(args.reviews_dir, args.tickers)
    rmap = pd.read_csv(POST_DIR / "review_title_to_soc_mapping.csv")
    rmap = rmap[rmap["cosine_similarity"] >= args.title_min]
    rev["soc"] = rev["title_clean"].map(dict(zip(rmap["job_title"], rmap["soc_code"])))
    rev.loc[~rev["soc"].isin(list(soc_i)), "soc"] = np.nan
    has_soc = rev["soc"].notna().values
    ca.stamp(f"{n_raw:,} review rows, {len(rev):,} after de-duplication, {has_soc.sum():,} with a SOC", t0)

    rev["text_key"] = rev["text"].str.lower().str.strip().map(lambda s: hashlib.md5(s.encode()).hexdigest())
    doc_index, _ = pd.factorize(rev["text_key"])
    uniq = rev.groupby(doc_index)["text"].first().tolist()
    rev["doc"] = doc_index

    print("Step 2: Task phrases from pros + cons")
    id2phrase, doc_ids = ca.extract_phrases(uniq, args.n_process, cache / "phrases.pkl", t0)
    df_counts = np.bincount(np.concatenate(doc_ids), minlength=len(id2phrase))
    keep = np.where(df_counts >= args.min_phrase_freq)[0]
    keep = keep[np.argsort(-df_counts[keep], kind="stable")][:args.vocab_size]
    remap = -np.ones(len(id2phrase), dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    vocab = [id2phrase[i] for i in keep]
    rows = np.repeat(np.arange(len(doc_ids)), [len(d) for d in doc_ids])
    cols = remap[np.concatenate(doc_ids)]
    ok = cols >= 0
    X = sparse.csr_matrix((np.ones(ok.sum(), dtype=np.float32), (rows[ok], cols[ok])), shape=(len(doc_ids), len(vocab)))
    ca.stamp(f"vocab {len(vocab):,} phrases; {X.getnnz(1).mean():.1f} vocab phrases per review text", t0)

    print("Step 3: Embeddings + phrase -> work activity")
    model = ca.get_model()
    vfile = cache / f"vocab_emb_{hashlib.md5('|'.join(vocab).encode()).hexdigest()[:12]}.npy"
    if vfile.exists():
        E_vocab = np.load(vfile)
    else:
        E_vocab = ca.embed(model, vocab)
        np.save(vfile, E_vocab)
    ca.stamp(f"embedded {len(vocab):,} phrases", t0)
    _, _, act_text = ca.load_onet31_text(soc_list, activities)
    E_act = ca.embed(model, act_text)
    sims = E_vocab @ E_act.T
    best_a = sims.argmax(1)
    best_s = sims[np.arange(len(vocab)), best_a]
    mapped = best_s >= args.act_thresh
    PA = sparse.csr_matrix((np.ones(mapped.sum(), dtype=np.float32), (np.where(mapped)[0], best_a[mapped])),
                           shape=(len(vocab), len(activities)))
    M = np.asarray((X @ PA).todense(), dtype=np.float32)
    top = np.argsort(-df_counts[keep])[:60]
    pd.DataFrame({"phrase": [vocab[i] for i in top], "n_reviews": df_counts[keep][top],
                  "activity": [activities[best_a[i]] for i in top], "cosine": best_s[top].round(3),
                  "mapped": mapped[top]}).to_csv(out / "top_review_phrases.csv", index=False)

    print("Step 4: Review-level AITE")
    d = rev["doc"].values
    Mr = M[d]
    present = (Mr >= 1).astype(np.float32)
    si = rev["soc"].map(soc_i).fillna(0).astype(int).values
    Ws, Is, Ie = W[si], IDX[si], IDX_EQ[si]
    rev["n_phrases"] = X.getnnz(1)[d]
    rev["n_activities"] = present.sum(1).astype(int)
    rev["AITE"] = np.where(has_soc, score(present, Ws, Is), np.nan)
    rev["AITE_eq"] = np.where(has_soc, score(present, Ws, Ie), np.nan)
    rev["AITE_occ"] = np.where(has_soc, ref["occ_aite"][si], np.nan)
    rev["AITE_occ_eq"] = np.where(has_soc, ref["occ_aite_eq"][si], np.nan)
    rev = rev.merge(aioe.rename(columns={"SOC": "soc"}), on="soc", how="left")
    sc = rev[rev["AITE"].notna()].copy()
    ca.stamp(f"{len(sc):,} reviews scored ({len(sc) / len(rev):.1%} of all, {len(sc) / has_soc.sum():.1%} of those with a SOC)", t0)
    rev[["ticker", "date", "year", "employee_status", "rating", "job_title", "soc", "n_phrases", "n_activities",
         "AITE", "AITE_eq", "AITE_occ", "AITE_occ_eq", "AIOE", "LM_AIOE"]].to_csv(out / "review_level_aite.csv", index=False)

    # firm x SOC cells: pool the activities of every review in the cell
    cell_key = rev["ticker"].astype(str) + "|" + rev["soc"].fillna("")
    ck, cidx = pd.factorize(cell_key[has_soc])
    Mc = np.zeros((len(cidx), len(activities)), dtype=np.float32)
    np.add.at(Mc, ck, Mr[has_soc])
    cells = pd.DataFrame({"key": cidx})
    cells[["ticker", "soc"]] = cells["key"].str.split("|", expand=True)
    cells["n_reviews"] = np.bincount(ck)
    ci = cells["soc"].map(soc_i).values
    pc = (Mc >= 1).astype(np.float32)
    cells["AITE_pooled"] = score(pc, W[ci], IDX[ci])
    cells["AITE_eq_pooled"] = score(pc, W[ci], IDX_EQ[ci])
    cells["n_activities"] = pc.sum(1).astype(int)

    print("Step 5: Firm measures + comparison with postings")
    posts = pd.read_csv(POST_DIR / "posting_level_aite.csv", usecols=["ticker", "soc", "AITE", "AITE_eq", "AITE_occ", "AIOE", "n_activities"],
                        dtype={"soc": str})
    ps = posts[posts["AITE"].notna()].copy()
    pfirm = pd.read_csv(POST_DIR / "firm_level_aite.csv")
    sc["dev"] = sc["AITE"] - sc["AITE_occ"]
    ps["dev"] = ps["AITE"] - ps["AITE_occ"]

    rf = sc.groupby("ticker").agg(n_scored_rev=("AITE", "size"), AITE_rev_mean=("AITE", "mean"),
                                  AITE_eq_rev_mean=("AITE_eq", "mean"), AITE_occ_rev=("AITE_occ", "mean"),
                                  dev_rev=("dev", "mean"), AIOE_rev=("AIOE", "mean")).reset_index()
    rf = rf.merge(rev.groupby("ticker").size().rename("n_reviews").reset_index(), on="ticker", how="right")
    pooled = cells.dropna(subset=["AITE_pooled"]).copy()
    for c in ["AITE_pooled", "AITE_eq_pooled"]:
        pooled[c + "_w"] = pooled[c] * pooled["n_reviews"]
    pooled = pooled.groupby("ticker")[["AITE_pooled_w", "AITE_eq_pooled_w", "n_reviews"]].sum()
    pooled = pd.DataFrame({"AITE_rev_pooled": pooled["AITE_pooled_w"] / pooled["n_reviews"],
                           "AITE_eq_rev_pooled": pooled["AITE_eq_pooled_w"] / pooled["n_reviews"]}).reset_index()
    rf = rf.merge(pooled, on="ticker", how="left")
    pdev = ps.groupby("ticker")["dev"].mean().rename("dev_post").reset_index()
    firm = rf.merge(pfirm[["ticker", "name", "gics_sector", "n_scored", "AITE_mean", "AITE_eq_mean", "AITE_occ_mean",
                           "AIOE_mean", "LM_AIOE_mean"]], on="ticker", how="left").merge(pdev, on="ticker", how="left")
    firm.to_csv(out / "firm_level_review_aite.csv", index=False)
    both = firm[(firm["n_scored_rev"] >= args.min_firm) & (firm["n_scored"] >= args.min_firm)]
    ronly = firm[firm["n_scored_rev"] >= args.min_firm]

    L = []
    say = L.append
    say("AITE from Glassdoor reviews only vs AITE from job postings -- S&P 500")
    say("=" * 78)
    say(f"reviews: {n_raw:,} rows, {len(rev):,} unique, {has_soc.sum():,} with a SOC (title cos >= {args.title_min}), "
        f"{len(sc):,} scored (SOC + >= 1 activity)")
    cov = json.load(open(POST_DIR / "coverage_summary.json"))
    say(f"postings: {cov['postings_total']:,} total, {cov['postings_scored']:,} scored")
    say(f"text per item: review pros+cons median {rev['text'].str.split().str.len().median():.0f} words; "
        f"vocab phrases per review {rev['n_phrases'].mean():.1f}")
    say(f"activities per scored item: reviews mean {sc['n_activities'].mean():.2f} (median {sc['n_activities'].median():.0f}), "
        f"postings mean {ps['n_activities'].mean():.2f} (median {ps['n_activities'].median():.0f})")
    say(f"phrases mapped to an activity (cos >= {args.act_thresh}): reviews {mapped.mean():.1%} of {len(vocab):,} vocab phrases "
        f"(postings {cov['phrases']['share_mapped_to_activity']:.1%})")
    say(f"firms with >= {args.min_firm} scored: reviews {len(ronly)}, postings {int((pfirm['n_scored'] >= args.min_firm).sum())}, "
        f"both {len(both)}")
    say(f"review AITE: mean {sc['AITE'].mean():.4f}, sd {sc['AITE'].std():.4f}; posting AITE mean {ps['AITE'].mean():.4f}, "
        f"sd {ps['AITE'].std():.4f}")
    say(f"item-level corr(AITE, AIOE): reviews {sc[['AITE', 'AIOE']].corr().iloc[0, 1]:.3f}, "
        f"postings {ps[['AITE', 'AIOE']].corr().iloc[0, 1]:.3f}")
    say("")
    say(f"Firm-level correlations (firms with >= {args.min_firm} scored reviews and postings, n = {len(both)})")
    say(f"  {'review measure':<22}{'posting measure':<22}{'Pearson':>9}{'Spearman':>10}{'n':>6}")
    pairs = [("AITE_rev_mean", "AITE_mean"), ("AITE_rev_pooled", "AITE_mean"), ("AITE_eq_rev_mean", "AITE_eq_mean"),
             ("AITE_occ_rev", "AITE_occ_mean"), ("AITE_occ_rev", "AITE_mean"), ("dev_rev", "dev_post"),
             ("AITE_rev_mean", "AIOE_mean"), ("AITE_rev_pooled", "AIOE_mean"), ("AITE_occ_rev", "AIOE_mean"),
             ("AIOE_rev", "AIOE_mean"), ("AITE_mean", "AIOE_mean"), ("AITE_rev_mean", "AITE_occ_rev")]
    res = []
    for a, b in pairs:
        p, s, n = corr(both[a].values, both[b].values)
        res.append({"review_measure": a, "posting_measure": b, "pearson": p, "spearman": s, "n": n})
        say(f"  {a:<22}{b:<22}{p:>9.3f}{s:>10.3f}{n:>6}")
    pd.DataFrame(res).to_csv(out / "firm_correlations.csv", index=False)
    # partial: review AITE vs posting AITE, net of each side's occupation mix
    rr = both.dropna(subset=["AITE_rev_mean", "AITE_occ_rev", "AITE_mean", "AITE_occ_mean"])
    e1 = rr["AITE_rev_mean"] - np.polyval(np.polyfit(rr["AITE_occ_rev"], rr["AITE_rev_mean"], 1), rr["AITE_occ_rev"])
    e2 = rr["AITE_mean"] - np.polyval(np.polyfit(rr["AITE_occ_mean"], rr["AITE_mean"], 1), rr["AITE_occ_mean"])
    say(f"  partial corr(review AITE, posting AITE | each side's occupation mix) = {np.corrcoef(e1, e2)[0, 1]:.3f}")
    r2 = np.corrcoef(rr["AITE_rev_mean"], rr["AITE_occ_rev"])[0, 1] ** 2
    r2p = np.corrcoef(rr["AITE_mean"], rr["AITE_occ_mean"])[0, 1] ** 2
    say(f"  share of firm variance explained by occupation mix alone: reviews {r2:.1%}, postings {r2p:.1%}")
    say("")

    # within-SOC: same firm x same SOC, postings vs reviews
    pc_ = ps.groupby(["ticker", "soc"]).agg(n_post=("AITE", "size"), AITE_post=("AITE", "mean")).reset_index()
    rc_ = sc.groupby(["ticker", "soc"]).agg(n_rev=("AITE", "size"), AITE_rev=("AITE", "mean")).reset_index()
    cc = pc_.merge(rc_, on=["ticker", "soc"]).merge(cells[["ticker", "soc", "AITE_pooled"]], on=["ticker", "soc"])
    cc = cc[(cc["n_post"] >= 5) & (cc["n_rev"] >= 5)]
    cc = cc[cc.groupby("soc")["ticker"].transform("size") >= 5].copy()
    for c in ["AITE_post", "AITE_rev", "AITE_pooled"]:
        cc[c + "_w"] = cc[c] - cc.groupby("soc")[c].transform("mean")
    p1, s1, n1 = corr(cc["AITE_post_w"].values, cc["AITE_rev_w"].values)
    p2, s2, n2 = corr(cc["AITE_post_w"].values, cc["AITE_pooled_w"].values)
    say(f"Within-occupation test: firm x SOC cells with >= 5 scored postings and >= 5 scored reviews, "
        f"SOCs seen at >= 5 firms ({n1} cells, {cc['soc'].nunique()} SOCs)")
    say("  AITE demeaned within SOC -- does the review text rank firms like the postings do, for the same job?")
    say(f"  review mean vs posting mean: Pearson {p1:.3f}, Spearman {s1:.3f}")
    say(f"  pooled review cell vs posting mean: Pearson {p2:.3f}, Spearman {s2:.3f}")
    cc.to_csv(out / "firm_soc_cells_both.csv", index=False)
    say("")

    # split-half reliability of firm means
    say(f"Split-half reliability of firm means (firms with >= {args.min_firm} scored items; Spearman-Brown in brackets)")
    for lab, df_, v in [("reviews AITE", sc, "AITE"), ("reviews AITE_occ", sc, "AITE_occ"), ("reviews dev", sc, "dev"),
                        ("postings AITE", ps, "AITE"), ("postings AITE_occ", ps, "AITE_occ"), ("postings dev", ps, "dev")]:
        r, sb, n = split_half(df_, "ticker", v, args.min_firm)
        say(f"  {lab:<20} r = {r:.3f} [{sb:.3f}]  firms {n}")
    say("")

    act_post = POST_DIR / "activity_summary.csv"
    say("Activity-profile check: share of reviews (with a SOC) mentioning each activity -- top 8")
    share = pd.Series(present[has_soc].mean(0), index=activities).sort_values(ascending=False)
    for a, v in share.head(8).items():
        say(f"  {v:6.1%}  {a}")
    if act_post.exists():
        ap_ = pd.read_csv(act_post)
        ps_share = ap_.set_index("WorkActivity")["mentions"]
        rv_share = pd.Series(M.sum(0), index=activities)
        j = pd.concat([ps_share.rename("post"), rv_share.rename("rev")], axis=1).dropna()
        say(f"  rank corr of activity mention totals, reviews vs postings: Spearman {stats.spearmanr(j['post'], j['rev'])[0]:.3f}")
    say("")

    # sectors
    sec = both.groupby("gics_sector")[["AITE_rev_mean", "AITE_mean", "AITE_occ_rev", "AIOE_mean"]].mean()
    say("Sector means (firms in both samples)")
    say(sec.round(4).to_string())
    p, s, n = corr(sec["AITE_rev_mean"].values, sec["AITE_mean"].values)
    say(f"  sector-level corr(review AITE, posting AITE): Pearson {p:.3f}, Spearman {s:.3f}, n {n}")
    say("")

    # by year
    yr = sc.groupby("year").agg(n=("AITE", "size"), AITE=("AITE", "mean"), AITE_occ=("AITE_occ", "mean"),
                                dev=("dev", "mean")).reset_index()
    yr.to_csv(out / "review_aite_by_year.csv", index=False)
    say("Review AITE by review year (all scored reviews)")
    say(yr[yr["n"] >= 500].round(4).to_string(index=False))
    say("")

    # top / bottom firms
    for lab, col in [("review AITE (mean)", "AITE_rev_mean"), ("posting AITE", "AITE_mean")]:
        b = both.sort_values(col)
        say(f"Lowest 8 by {lab}: " + ", ".join(b["ticker"].head(8)))
        say(f"Highest 8 by {lab}: " + ", ".join(b["ticker"].tail(8)[::-1]))
    say("")
    say("Most frequent review phrases and the activity they map to: top_review_phrases.csv")
    say(f"runtime {(time.time() - t0) / 60:.1f} min")
    (out / "review_vs_posting_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
