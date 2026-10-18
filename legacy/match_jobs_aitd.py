"""
AITD — Automation Index Task Description from Job Postings
===========================================================
Creates a company-specific automation potential score (AITD) derived
from actual job posting descriptions scraped from Glassdoor.

Pipeline:
  1. Load & merge 8 scraped job CSV files, deduplicate by Job_id
  2. Extract task phrases from descriptions (spaCy verb-object + noun chunks)
  3. Embed phrases with all-mpnet-base-v2, cluster with UMAP + HDBSCAN
  4. Match cluster centroids to 41 O*NET Work Activities (cosine sim)
  5. Match clean job titles to SOC codes (embedding cosine sim)
  6. Merge PV, DA, TK, AG taxonomy scores from onet_work_activities_scores.csv
  7. Merge IM, LV importance/level weights from Work_Activities_Scale.txt
  8. Compute AITD = Σ(IM×LV×AutoScore) / Σ(IM×LV)  (weighted average)

Output:
  data/processed/jobs/job_aitd_detailed.csv   (ticker × job × activity level)
  data/processed/jobs/job_aitd_summary.csv    (ticker × job with AITD score)
  reports/aitd_diagnostics.txt
"""

import os
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import spacy
from collections import Counter, defaultdict
from sentence_transformers import SentenceTransformer
import umap
import hdbscan
from sklearn.metrics.pairwise import cosine_similarity

# ===========================================================================
# Paths
# ===========================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

JOB_FILES = [
    os.path.join(PROJECT_ROOT, "data", "processed", "jobs", f)
    for f in [
        "all_reit_jobs_20260409_223004.csv",
        "all_reit_jobs_20260410_011018.csv",
        "all_reit_jobs_20260410_015032.csv",
        "all_reit_jobs_20260414_133705.csv",
        "all_reit_jobs_20260414_144413.csv",
        "all_reit_jobs_20260421_121847.csv",
        "all_reit_jobs_20260421_133457.csv",
        "all_reit_jobs_20260421_145638.csv",
    ]
]

WORK_ACT_PATH   = os.path.join(PROJECT_ROOT, "data", "raw", "Work_Activities_Scale.txt")
ONET_SCORES_PATH = os.path.join(PROJECT_ROOT, "data", "processed",
                                 "onet_work_activities_scores.csv")
ONET_OCC_PATH   = os.path.join(PROJECT_ROOT, "data", "All_Occupations.xlsx")

DETAIL_OUT  = os.path.join(PROJECT_ROOT, "data", "processed", "jobs", "job_aitd_detailed.csv")
SUMMARY_OUT = os.path.join(PROJECT_ROOT, "data", "processed", "jobs", "job_aitd_summary.csv")
DIAG_PATH   = os.path.join(PROJECT_ROOT, "reports", "aitd_diagnostics.txt")

# ===========================================================================
# Hyperparameters (aligned with match_onet_semantic.py)
# ===========================================================================
MIN_PHRASE_FREQ   = 3      # minimum phrase frequency across corpus
MIN_CLUSTER_SIZE  = 15     # HDBSCAN min_cluster_size
COS_SIM_THRESH    = 0.30   # min cosine sim for activity match
SOC_SIM_THRESH    = 0.55   # min cosine sim for SOC title match
SCORE_COLS        = ["PV", "DA", "TK", "AG"]

# ===========================================================================
# Title cleaning (reused from semantic_matching.py — no manual overrides)
# ===========================================================================
JUNK_TITLES = {
    "anonymous", "none given to me", "none", "na", "n/a", "unknown", "",
    "i do not want to say", "do not want to say", "prefer not to say"
}
ABBREV_MAP = {
    "vp": "vice president",
    "svp": "senior vice president",
    "evp": "executive vice president",
    "ceo": "chief executive officer",
    "cfo": "chief financial officer",
    "coo": "chief operating officer",
    "cio": "chief information officer",
    "cto": "chief technology officer",
    "hr": "human resources",
    "it": "information technology",
    "ar": "accounts receivable",
    "a r": "accounts receivable",
    "ap": "accounts payable",
    "qa": "quality assurance",
    "qc": "quality control",
    "csr": "corporate social responsibility",
    "gm": "general manager",
    "rcm": "revenue cycle management",
    "esg": "environmental, social, and governance",
}
SENIORITY_TOKENS = {"sr", "jr", "senior", "junior", "i", "ii", "iii", "iv"}


def clean_title(t):
    """Clean and normalise a job title string."""
    if t is None or (isinstance(t, float) and np.isnan(t)):
        return None
    t = str(t).strip().lower()
    if t == "" or t == "nan":
        return None

    # keep parenthetical content, remove parentheses
    t = re.sub(r"[()]", " ", t)

    # normalize abbreviations (word boundary)
    for k, v in ABBREV_MAP.items():
        t = re.sub(rf"\b{k}\b", v, t)

    t = t.replace("&", " and ")
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    # remove pure seniority markers
    tokens = [w for w in t.split() if w not in SENIORITY_TOKENS]
    t = " ".join(tokens).strip()

    if t in JUNK_TITLES:
        return None
    return t


def normalize_soc_code(x):
    """Normalize SOC code to XX-XXXX format."""
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    s = s.replace(".00", "").replace(".", "")
    s = re.sub(r"\s+", "", s)
    # normalize 151252 -> 15-1252
    m = re.match(r"^(\d{2})(\d{4})$", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    # normalize 15-1252 or 15-1252xx
    m = re.match(r"^(\d{2})-?(\d{4})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return s


def extract_title_from_description(desc):
    """
    Attempt to extract a job title from the first sentence of a description.
    Handles patterns like "The Senior Accountant is responsible for..."
    or "As a Marketing Manager, you will..."
    """
    if pd.isna(desc) or not isinstance(desc, str) or len(desc.strip()) == 0:
        return None

    # Take first sentence (up to first period or newline)
    first = re.split(r"[.\n]", desc.strip())[0]

    # Pattern: "The <Title> is/will/..." or "As a/an <Title>,..."
    patterns = [
        r"^The\s+(.+?)\s+(?:is|will|shall|has|provides|supports|assists|ensures|manages|leads|oversees|reports)",
        r"^As\s+(?:a|an)\s+(.+?)\s*,",
        r"^We\s+are\s+(?:looking|seeking|hiring)\s+(?:for\s+)?(?:a|an)\s+(.+?)[\s,]",
        r"^The\s+(.+?)\s+role\b",
        r"^The\s+(.+?)\s+position\b",
    ]
    for pat in patterns:
        match = re.search(pat, first, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            # Sanity: title should be short-ish (< 10 words)
            if len(candidate.split()) <= 10:
                return candidate

    return None


# ===========================================================================
# spaCy task-phrase extraction (reused from match_onet_semantic.py)
# ===========================================================================
def extract_task_phrases(text):
    """Verb-object pairs + noun chunks from a text string."""
    doc = nlp(text.lower()[:5000])
    phrases = []
    for token in doc:
        if token.pos_ == "VERB":
            dobj = [c for c in token.children if c.dep_ == "dobj"]
            pobj = []
            for child in token.children:
                if child.dep_ == "prep":
                    pobj.extend(gc for gc in child.children if gc.dep_ == "pobj")
            for obj in dobj + pobj:
                phrase = f"{token.lemma_} {obj.lemma_}"
                if len(phrase) > 4:
                    phrases.append(phrase)
    for chunk in doc.noun_chunks:
        txt = chunk.lemma_.strip()
        if 2 <= len(txt.split()) <= 4 and not txt.isdigit():
            phrases.append(txt)
    return list(dict.fromkeys(phrases))


# ###########################################################################
#  MAIN PIPELINE
# ###########################################################################

print("=" * 70)
print("AITD — Automation Index Task Description from Job Postings")
print("=" * 70)

# ── Step 1: Load, merge & clean ───────────────────────────────────────────
print("\n" + "─" * 70)
print("Step 1: Load, merge & clean job postings")
print("─" * 70)

dfs = []
for fp in JOB_FILES:
    if os.path.exists(fp):
        dfs.append(pd.read_csv(fp))
        print(f"  Loaded {os.path.basename(fp):45s} ({len(dfs[-1]):,} rows)")
    else:
        print(f"  WARNING: {os.path.basename(fp)} not found — skipping")

jobs = pd.concat(dfs, ignore_index=True)
print(f"\n  Total rows (raw concat):  {len(jobs):,}")

# Deduplicate by Job_id
before = len(jobs)
jobs = jobs.drop_duplicates(subset=["Job_id"], keep="first")
print(f"  After dedup by Job_id:    {len(jobs):,}  (removed {before - len(jobs):,} dupes)")
print(f"  Unique tickers:           {jobs['ticker'].nunique()}")

# Handle null Title_raw: extract from description
null_title_mask = jobs["Title_raw"].isna()
n_null_before = null_title_mask.sum()
print(f"\n  Null Title_raw:           {n_null_before:,}")

if n_null_before > 0:
    extracted = jobs.loc[null_title_mask, "description"].apply(extract_title_from_description)
    jobs.loc[null_title_mask, "Title_raw"] = extracted
    n_recovered = n_null_before - jobs["Title_raw"].isna().sum()
    print(f"  Titles recovered from desc: {n_recovered:,}")
    print(f"  Still null after recovery:  {jobs['Title_raw'].isna().sum():,}")

# Drop rows with no title AND no description
no_data = jobs["Title_raw"].isna() & jobs["description"].isna()
if no_data.sum() > 0:
    jobs = jobs[~no_data].reset_index(drop=True)
    print(f"  Dropped {no_data.sum():,} rows with no title AND no description")

# Clean titles
jobs["title_clean"] = jobs["Title_raw"].apply(clean_title)

# Combine description + description_bullets into one text field
jobs["full_text"] = (
    jobs["description"].fillna("")
    + " "
    + jobs["description_bullets"].fillna("")
).str.strip()

# Drop rows with no usable text
empty_text = jobs["full_text"].str.len() == 0
if empty_text.sum() > 0:
    print(f"  Dropped {empty_text.sum():,} rows with empty full_text")
    jobs = jobs[~empty_text].reset_index(drop=True)

print(f"\n  Final job dataset:  {len(jobs):,} rows,  {jobs['ticker'].nunique()} tickers")
print(f"  Clean titles avail: {jobs['title_clean'].notna().sum():,}")
print(f"  Descriptions avail: {(jobs['full_text'].str.len() > 0).sum():,}")

# ── Step 2: Extract task phrases from descriptions ────────────────────────
print("\n" + "─" * 70)
print("Step 2: Extract task phrases from job descriptions")
print("─" * 70)

print("\nLoading spaCy (en_core_web_sm)...")
nlp = spacy.load("en_core_web_sm", disable=["ner"])

all_phrases_flat = []
job_to_phrases = {}   # job index -> list of phrases

texts = jobs["full_text"].tolist()
idxs  = list(jobs.index)

BATCH = 100
for b_start in range(0, len(texts), BATCH):
    batch_texts = texts[b_start : b_start + BATCH]
    batch_docs  = list(nlp.pipe(batch_texts, batch_size=32))
    for i, doc in enumerate(batch_docs):
        idx = idxs[b_start + i]
        phrases = extract_task_phrases(doc.text)
        job_to_phrases[idx] = phrases
        all_phrases_flat.extend(phrases)
    if b_start % 500 == 0:
        pct = 100 * b_start / len(texts)
        print(f"  {pct:.0f}% ({b_start}/{len(texts)})...")

print(f"  100% ({len(texts)}/{len(texts)})")

phrase_counts = Counter(all_phrases_flat)
vocab_phrases = [p for p, c in phrase_counts.items() if c >= MIN_PHRASE_FREQ]
print(f"\n  Total phrase mentions:  {len(all_phrases_flat):,}")
print(f"  Unique phrases:        {len(phrase_counts):,}")
print(f"  Vocab (freq>={MIN_PHRASE_FREQ}):     {len(vocab_phrases):,}")

if len(vocab_phrases) < 50:
    print("  WARNING: Very few phrases passed frequency filter. "
          "Consider lowering MIN_PHRASE_FREQ.")

# ── Step 3: Embed & cluster phrases ───────────────────────────────────────
print("\n" + "─" * 70)
print("Step 3: Embed & cluster phrases (UMAP + HDBSCAN)")
print("─" * 70)

print("\nLoading SentenceTransformer (all-mpnet-base-v2)...")
model = SentenceTransformer("all-mpnet-base-v2")

print("Embedding phrases...")
phrase_embeddings = model.encode(
    vocab_phrases, show_progress_bar=True, convert_to_numpy=True, batch_size=256
)
print(f"  Embeddings shape: {phrase_embeddings.shape}")

print("\nDimensionality reduction (UMAP)...")
umap_model = umap.UMAP(
    n_neighbors=15, n_components=10, metric="cosine", random_state=42
)
embeddings_umap = umap_model.fit_transform(phrase_embeddings)

print("Clustering (HDBSCAN)...")
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=MIN_CLUSTER_SIZE, metric="euclidean",
    cluster_selection_method="eom"
)
cluster_labels = clusterer.fit_predict(embeddings_umap)

n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
n_noise    = (cluster_labels == -1).sum()
print(f"  Found {n_clusters} clusters, {n_noise} noise phrases")

# ── Step 4: Match clusters to O*NET Work Activities ───────────────────────
print("\n" + "─" * 70)
print("Step 4: Match cluster centroids → O*NET Work Activities")
print("─" * 70)

# Load the 41 unique Work Activity names from the Scale file
wa_raw = pd.read_csv(WORK_ACT_PATH, sep="\t")
activities = sorted(wa_raw["Element Name"].unique())
print(f"  {len(activities)} unique O*NET Work Activities")

print("  Embedding activity names...")
activity_embeddings = model.encode(activities, convert_to_numpy=True)

# Build cluster centroids in original 768-dim space
valid_mask = cluster_labels != -1
phrase_arr = np.array(vocab_phrases)
clust_ids  = np.unique(cluster_labels[valid_mask])

centroid_map = {}
for cid in clust_ids:
    mask = (cluster_labels == cid)
    centroid_map[cid] = phrase_embeddings[mask].mean(axis=0)

print(f"\n  Matching {len(centroid_map)} cluster centroids → {len(activities)} activities...")
cluster_to_activity = {}
for cid, centroid in centroid_map.items():
    sims = cosine_similarity([centroid], activity_embeddings)[0]
    ranked = np.argsort(sims)[::-1]
    best_sim = sims[ranked[0]]
    best_act = activities[ranked[0]]
    top3 = [(activities[r], round(float(sims[r]), 3)) for r in ranked[:3]]

    cluster_to_activity[cid] = {
        "activity": best_act if best_sim >= COS_SIM_THRESH else None,
        "sim":      round(float(best_sim), 3),
        "top3":     top3,
    }

# Print sample mappings
print("\n  Sample cluster → activity mappings:")
for cid in list(clust_ids)[:10]:
    info     = cluster_to_activity[cid]
    mask     = (cluster_labels == cid)
    examples = phrase_arr[mask][:4].tolist()
    act_str  = info["activity"] or "(no match)"
    print(f"    Cluster {cid:3d} (sim={info['sim']:.2f}) → {act_str}")
    print(f"      Phrases: {examples}")

# Build phrase → activity lookup
phrase_to_activity = {}
for i, (phrase, cid) in enumerate(zip(vocab_phrases, cluster_labels)):
    if cid == -1:
        continue
    info = cluster_to_activity.get(cid, {})
    act  = info.get("activity")
    if act:
        phrase_to_activity[phrase] = act

print(f"\n  Phrases with activity match: {len(phrase_to_activity):,}")

# Tag each job with its matched activities (from its phrases)
job_activities = {}   # job index -> set of matched activities
for idx, phrases in job_to_phrases.items():
    matched = set()
    for phrase in phrases:
        act = phrase_to_activity.get(phrase)
        if act:
            matched.add(act)
    job_activities[idx] = matched

n_jobs_matched = sum(1 for v in job_activities.values() if len(v) > 0)
avg_acts = np.mean([len(v) for v in job_activities.values() if len(v) > 0]) if n_jobs_matched > 0 else 0
print(f"  Jobs with ≥1 activity match: {n_jobs_matched:,} / {len(jobs):,}")
print(f"  Avg activities per matched job: {avg_acts:.1f}")

# ── Step 5: Match job titles → SOC codes ──────────────────────────────────
print("\n" + "─" * 70)
print("Step 5: Match clean job titles → SOC codes")
print("─" * 70)

# Load O*NET occupation titles
onet_occ = pd.read_excel(ONET_OCC_PATH, sheet_name="All Occupations", header=2)
onet_occ = onet_occ.rename(columns=lambda c: str(c).strip())
soc_df = onet_occ[["Code", "Occupation"]].copy()
soc_df.columns = ["soc_code", "soc_title"]
soc_df["soc_code"] = soc_df["soc_code"].apply(normalize_soc_code)
soc_df["soc_title_clean"] = soc_df["soc_title"].apply(clean_title)
soc_df = (soc_df
          .dropna(subset=["soc_code", "soc_title_clean"])
          .drop_duplicates(subset=["soc_code"])
          .reset_index(drop=True))

print(f"  {len(soc_df)} unique SOC occupations loaded")

# Get unique clean titles from jobs that have them
unique_titles = (
    jobs.loc[jobs["title_clean"].notna(), "title_clean"]
        .drop_duplicates()
        .tolist()
)
print(f"  {len(unique_titles)} unique clean job titles to match")

# Embed and match
print("  Embedding job titles...")
job_title_vecs = model.encode(unique_titles, show_progress_bar=True, convert_to_numpy=True)
print("  Embedding SOC occupation titles...")
soc_title_vecs = model.encode(soc_df["soc_title_clean"].tolist(), convert_to_numpy=True)

# Cosine similarity
S = cosine_similarity(job_title_vecs, soc_title_vecs)  # (n_titles, n_soc)
best_idx = np.argmax(S, axis=1)
best_sim = np.max(S, axis=1)

title_to_soc = pd.DataFrame({
    "title_clean":       unique_titles,
    "soc_code":          soc_df.loc[best_idx, "soc_code"].values,
    "soc_title":         soc_df.loc[best_idx, "soc_title"].values,
    "cosine_similarity": best_sim,
})

# Apply threshold
low_conf = title_to_soc["cosine_similarity"] < SOC_SIM_THRESH
title_to_soc.loc[low_conf, ["soc_code", "soc_title"]] = np.nan
n_matched = title_to_soc["soc_code"].notna().sum()
n_dropped = low_conf.sum()
print(f"\n  SOC matches (sim >= {SOC_SIM_THRESH}): {n_matched} / {len(unique_titles)}")
print(f"  Low-confidence dropped: {n_dropped}")

# Merge SOC back to jobs
jobs = jobs.merge(title_to_soc[["title_clean", "soc_code", "soc_title"]],
                  on="title_clean", how="left")

print(f"  Jobs with SOC assigned:  {jobs['soc_code'].notna().sum():,} / {len(jobs):,}")

# ── Step 6: Merge PV, DA, TK, AG taxonomy scores ─────────────────────────
print("\n" + "─" * 70)
print("Step 6: Merge PV, DA, TK, AG taxonomy scores")
print("─" * 70)

onet_scores = pd.read_csv(ONET_SCORES_PATH)
# Deduplicate (the file has known duplicates)
onet_scores = onet_scores.drop_duplicates(subset=["SOC", "WorkActivity", "Occupation"])
print(f"  Loaded onet_work_activities_scores: {len(onet_scores):,} rows, "
      f"{onet_scores['SOC'].nunique()} unique SOC codes")

# ── Step 7: Merge IM, LV weights ─────────────────────────────────────────
print("\n" + "─" * 70)
print("Step 7: Merge IM and LV weights from Work_Activities_Scale.txt")
print("─" * 70)

wa_raw["soc_code"] = wa_raw["O*NET-SOC Code"].apply(normalize_soc_code)

# Pivot to get IM and LV as separate columns per (SOC, WorkActivity)
wa_im = wa_raw[wa_raw["Scale ID"] == "IM"][
    ["soc_code", "Element Name", "Data Value"]
].rename(columns={"Element Name": "WorkActivity", "Data Value": "IM"})

wa_lv = wa_raw[wa_raw["Scale ID"] == "LV"][
    ["soc_code", "Element Name", "Data Value"]
].rename(columns={"Element Name": "WorkActivity", "Data Value": "LV"})

wa_weights = wa_im.merge(wa_lv, on=["soc_code", "WorkActivity"], how="outer")
# Deduplicate (some SOCs map to same 6-digit prefix)
wa_weights = wa_weights.drop_duplicates(subset=["soc_code", "WorkActivity"])
print(f"  IM/LV weight table: {len(wa_weights):,} rows, "
      f"{wa_weights['soc_code'].nunique()} SOC codes")

# ── Step 8: Build detailed dataset and compute AITD ───────────────────────
print("\n" + "─" * 70)
print("Step 8: Build detailed dataset and compute AITD")
print("─" * 70)

detail_rows = []

for idx, row in jobs.iterrows():
    ticker      = row["ticker"]
    title_raw   = row.get("Title_raw", None)
    title_clean = row.get("title_clean", None)
    soc_code    = row.get("soc_code", None)
    soc_title   = row.get("soc_title", None)
    matched_acts = job_activities.get(idx, set())

    if pd.isna(soc_code) or len(matched_acts) == 0:
        continue

    for act in matched_acts:
        detail_rows.append({
            "ticker":       ticker,
            "Title_raw":    title_raw,
            "Title_clean":  title_clean,
            "SOC":          soc_code,
            "Occupation":   soc_title,
            "WorkActivity": act,
        })

detail_df = pd.DataFrame(detail_rows)
print(f"  Initial detail rows (ticker × job × activity): {len(detail_df):,}")

if len(detail_df) == 0:
    print("\n  ERROR: No detail rows produced. Cannot compute AITD.")
    print("  Check that descriptions match activities and titles match SOCs.")
    import sys
    sys.exit(1)

# Merge PV, DA, TK, AG  (join on SOC + WorkActivity)
# onet_scores may have multiple Occupation entries per SOC; average them
onet_avg = (onet_scores
            .groupby(["SOC", "WorkActivity"])[SCORE_COLS]
            .mean()
            .reset_index())

detail_df = detail_df.merge(onet_avg, on=["SOC", "WorkActivity"], how="left")

# Merge IM, LV  (join on soc_code + WorkActivity)
detail_df = detail_df.merge(
    wa_weights.rename(columns={"soc_code": "SOC"}),
    on=["SOC", "WorkActivity"],
    how="left"
)

# Report merge success
n_with_scores = detail_df[SCORE_COLS[0]].notna().sum()
n_with_im     = detail_df["IM"].notna().sum()
n_with_lv     = detail_df["LV"].notna().sum()
print(f"  Rows with PV/DA/TK/AG: {n_with_scores:,} / {len(detail_df):,}")
print(f"  Rows with IM:          {n_with_im:,} / {len(detail_df):,}")
print(f"  Rows with LV:          {n_with_lv:,} / {len(detail_df):,}")

# Drop rows where taxonomy scores or weights are missing
detail_df = detail_df.dropna(subset=SCORE_COLS + ["IM", "LV"]).reset_index(drop=True)
print(f"  Detail rows after dropping NaN: {len(detail_df):,}")

# Compute AutoScore = mean(PV, DA, TK, AG) per row
detail_df["AutoScore"] = detail_df[SCORE_COLS].mean(axis=1)

# Compute weighted AITD per (ticker, Title_clean, SOC)
# AITD = Σ(IM × LV × AutoScore) / Σ(IM × LV)
detail_df["weight"]     = detail_df["IM"] * detail_df["LV"]
detail_df["weighted_score"] = detail_df["weight"] * detail_df["AutoScore"]

# Save detailed output
detail_out_cols = [
    "ticker", "SOC", "Occupation", "WorkActivity",
    "PV", "DA", "TK", "AG", "IM", "LV"
]
detail_df[detail_out_cols].to_csv(DETAIL_OUT, index=False)
print(f"\n  Saved detailed: {DETAIL_OUT}")
print(f"    {len(detail_df):,} rows")

# Compute summary AITD per (ticker, Title_clean, SOC)
summary = (
    detail_df
    .groupby(["ticker", "Title_clean", "SOC", "Occupation"])
    .agg(
        weighted_sum  = ("weighted_score", "sum"),
        weight_sum    = ("weight", "sum"),
        n_activities  = ("WorkActivity", "nunique"),
    )
    .reset_index()
)
summary["AITD"] = summary["weighted_sum"] / summary["weight_sum"]
summary = summary.drop(columns=["weighted_sum", "weight_sum"])
summary = summary.sort_values(["ticker", "AITD"], ascending=[True, False])

summary.to_csv(SUMMARY_OUT, index=False)
print(f"  Saved summary:  {SUMMARY_OUT}")
print(f"    {len(summary):,} rows  ({summary['ticker'].nunique()} tickers)")

# ── Step 9: Diagnostics ──────────────────────────────────────────────────
print("\n" + "─" * 70)
print("Step 9: Diagnostics")
print("─" * 70)

# Cross-company comparison for shared titles
shared_titles = (
    summary.groupby("Title_clean")["ticker"]
    .nunique()
    .loc[lambda x: x > 1]
    .index.tolist()
)

diag_lines = [
    "=" * 70,
    "AITD Diagnostics Report",
    "=" * 70,
    "",
    f"Total jobs loaded (after dedup):  {len(jobs):,}",
    f"Jobs with SOC + activities:       {len(detail_df.drop_duplicates(subset=['ticker','Title_clean','SOC'])):,}",
    f"Unique tickers in summary:        {summary['ticker'].nunique()}",
    f"Unique job titles in summary:     {summary['Title_clean'].nunique()}",
    f"Total summary rows:               {len(summary):,}",
    "",
    f"AITD score range:  [{summary['AITD'].min():.4f}, {summary['AITD'].max():.4f}]",
    f"AITD mean:         {summary['AITD'].mean():.4f}",
    f"AITD std:          {summary['AITD'].std():.4f}",
    "",
    "─" * 70,
    "AITD by ticker (mean):",
    "─" * 70,
]

ticker_means = summary.groupby("ticker")["AITD"].mean().sort_values(ascending=False)
for tk, val in ticker_means.items():
    n_jobs = summary[summary["ticker"] == tk].shape[0]
    diag_lines.append(f"  {tk:6s}  AITD={val:.4f}  ({n_jobs} jobs)")

diag_lines += [
    "",
    "─" * 70,
    f"Shared job titles across companies ({len(shared_titles)}):",
    "─" * 70,
]

for title in shared_titles[:20]:
    diag_lines.append(f"\n  «{title}»")
    subset = summary[summary["Title_clean"] == title].sort_values("AITD", ascending=False)
    for _, r in subset.iterrows():
        diag_lines.append(
            f"    {r['ticker']:6s}  SOC={r['SOC']}  AITD={r['AITD']:.4f}  "
            f"({r['n_activities']} activities)"
        )

diag_lines += [
    "",
    "─" * 70,
    "Cluster → Activity mapping summary:",
    "─" * 70,
]
for cid in sorted(cluster_to_activity.keys()):
    info = cluster_to_activity[cid]
    act  = info["activity"] or "(no match)"
    diag_lines.append(f"  Cluster {cid:3d}  sim={info['sim']:.3f}  → {act}")

diag_text = "\n".join(diag_lines)

os.makedirs(os.path.dirname(DIAG_PATH), exist_ok=True)
with open(DIAG_PATH, "w", encoding="utf-8") as f:
    f.write(diag_text)

print(f"\n  Diagnostics saved: {DIAG_PATH}")
print("\n" + diag_text)
print("\n" + "=" * 70)
print("Done.")
print("=" * 70)
