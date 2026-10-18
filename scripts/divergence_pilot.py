"""
Posting-practice divergence pilot on hand-retrieved LinkedIn examples.

For each role, three activity profiles are built with the same matcher as
compute_aite_sp500.py (spaCy task phrases -> all-mpnet-base-v2 -> nearest of the
41 O*NET work activities, kept if cosine >= 0.30):
  P  firm postings for the role (Glassdoor, 2026 snapshot)
  L  employees' LinkedIn experience sections (hand-retrieved, Aug-Oct 2026)
  R  Glassdoor reviews whose self-reported title matches the role (pros + cons)
A profile is the share of documents that mention each activity.
Divergence = 1 - cosine(profile_a, profile_b).

Validity check: if divergence measures task content, each role's postings should
sit closer to its own employees' profiles than to other roles' employees
(diagonal of the posting x LinkedIn matrix), tested with an exact permutation test.

Only aggregate profiles are written; no names or profile URLs leave this script.
"""

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import aite_phrases  # noqa: E402
import compute_aite_sp500 as ca  # noqa: E402

ROOT = SCRIPT_DIR.parent
JOBS = ROOT / "data" / "raw" / "jobs" / "company"
REVIEWS = ROOT / "data" / "raw" / "reviews" / "company"
LI = ROOT / "data" / "pilot_linkedin"
OUT = ROOT / "data" / "processed" / "divergence_pilot"

ACT_THRESH = 0.30
MAX_POSTINGS = 80
MAX_REVIEWS = 300
SEED = 0

CASES = [
    dict(key="BBY Geek Squad Agent", ticker="BBY", post=r"^geek squad agent",
         li=ROOT / "txt-files" / "Geek Squad Agent Best Buy", li_skip=12, rev=r"geek squad"),
    dict(key="AAPL Design Verification Eng.", ticker="AAPL", post=r"design verification",
         li=LI / "Design-Verification-Engineer-AAPL", rev=r"verification"),
    dict(key="INTC Verification Eng.", ticker="INTC", post=r"verification engineer|design verification",
         li=LI / "Design-Verification-Engineer-INTC", rev=r"verification"),
    dict(key="GOOGL TPM, AI Agents Dev.", ticker="GOOGL", post=r"ai agents development",
         li=LI / "GOOGL" / "AI-Agents-Development", rev=r"program manager"),
    dict(key="GOOGL Technical Program Mgr.", ticker="GOOGL", post=r"technical program manager",
         post_not=r"ai agents development", li=LI / "GOOGL" / "Technical-Program-Manager", rev=r"program manager"),
    dict(key="GOOGL Software Engineer", ticker="GOOGL", post=r"^software engineer",
         li=LI / "GOOGL" / "Software Engineer", rev=r"software engineer"),
    dict(key="GOOGL Red Team Consultant", ticker="GOOGL", post=r"red team",
         li=LI / "GOOGL" / "red-team-security-consultant", rev=r"red team|security consultant|mandiant"),
    dict(key="GOOGL Security Sales Spec.", ticker="GOOGL", post=r"security sales",
         li=LI / "GOOGL" / "security-sales-specialist", rev=r"sales specialist|security sales"),
]

NOISE_LINE = re.compile(r"linkedin\.com|https?://|^\s*·?\s*(1st|2nd|3rd|third)\s*$|^he/him|^she/her|^they/them",
                        re.IGNORECASE)


def linkedin_profiles(path, skip=0):
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()[skip:]
    cuts = [i for i, ln in enumerate(lines) if "linkedin.com/in/" in ln] + [len(lines)]
    profiles = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        text = "\n".join(ln for ln in lines[a:b] if not NOISE_LINE.search(ln.strip()))
        if len(text.split()) >= 20:
            profiles.append(text)
    return profiles


def postings(case):
    df = pd.read_csv(JOBS / f"{case['ticker']}_jobs.csv", usecols=["Title_raw", "description", "description_bullets"])
    m = df["Title_raw"].str.contains(case["post"], case=False, na=False)
    if case.get("post_not"):
        m &= ~df["Title_raw"].str.contains(case["post_not"], case=False, na=False)
    desc = df.loc[m, "description"].fillna("").astype(str).str.strip()
    bul = df.loc[m, "description_bullets"].fillna("").astype(str).str.strip()
    text = pd.Series(np.where(desc.str.len() > 0, desc, bul)).drop_duplicates()
    text = text[text.str.len() > 0]
    if len(text) > MAX_POSTINGS:
        text = text.sample(MAX_POSTINGS, random_state=SEED)
    return text.tolist()


def reviews(case):
    df = pd.read_csv(REVIEWS / f"{case['ticker']}_reviews.csv", usecols=["job_title", "pros", "cons"])
    df = df[df["job_title"].str.contains(case["rev"], case=False, na=False)]
    text = (df["pros"].fillna("") + ". " + df["cons"].fillna("")).str.strip()
    text = text[text.str.len() > 2]
    if len(text) > MAX_REVIEWS:
        text = text.sample(MAX_REVIEWS, random_state=SEED)
    return text.tolist()


class ActivityMatcher:
    def __init__(self):
        import spacy
        ref = ca.load_reference()
        self.activities = ref["activities"]
        _, _, act_text = ca.load_onet31_text(ref["soc_list"], self.activities)
        self.model = ca.get_model()
        self.E_act = ca.embed(self.model, act_text)
        self.nlp = spacy.load("en_core_web_sm", disable=["ner"])

    def mentions(self, docs):
        """docs -> (n_docs x 41 mention counts, phrases mapped per doc)"""
        phrase_lists = [aite_phrases._phrases_from_doc(d) for d in self.nlp.pipe([t.lower()[:20000] for t in docs])]
        vocab = sorted({p for ps in phrase_lists for p in ps})
        if not vocab:
            return np.zeros((len(docs), len(self.activities))), np.zeros(len(docs))
        sims = ca.embed(self.model, vocab) @ self.E_act.T
        best = dict(zip(vocab, np.where(sims.max(1) >= ACT_THRESH, sims.argmax(1), -1)))
        M = np.zeros((len(docs), len(self.activities)), dtype=np.float32)
        for i, ps in enumerate(phrase_lists):
            for p in ps:
                if best[p] >= 0:
                    M[i, best[p]] += 1
        return M, M.sum(1)


def profile(M):
    return (M > 0).mean(0) if len(M) else np.zeros(M.shape[1])


def divergence(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float("nan") if na == 0 or nb == 0 else float(1 - a @ b / (na * nb))


def split_half(M, reps=200, min_docs=4):
    if len(M) < min_docs:
        return float("nan")
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(reps):
        idx = rng.permutation(len(M))
        h = len(M) // 2
        vals.append(divergence(profile(M[idx[:h]]), profile(M[idx[h:]])))
    return float(np.nanmean(vals))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    matcher = ActivityMatcher()
    acts = matcher.activities
    P, L, R, rows = [], [], [], []
    for c in CASES:
        post_docs, li_docs, rev_docs = postings(c), linkedin_profiles(c["li"], c.get("li_skip", 0)), reviews(c)
        Mp, kp = matcher.mentions(post_docs)
        Ml, kl = matcher.mentions(li_docs)
        Mr, kr = matcher.mentions(rev_docs)
        P.append(profile(Mp)); L.append(profile(Ml)); R.append(profile(Mr))
        rows.append({
            "case": c["key"], "n_postings": len(post_docs), "n_linkedin": len(li_docs), "n_reviews": len(rev_docs),
            "phrases_per_posting": float(kp.mean()), "phrases_per_linkedin": float(kl.mean()),
            "phrases_per_review": float(kr.mean()) if len(kr) else float("nan"),
            "D_posting_linkedin": divergence(P[-1], L[-1]), "D_posting_reviews": divergence(P[-1], R[-1]),
            "noise_postings_split_half": split_half(Mp), "noise_linkedin_split_half": split_half(Ml),
        })
        print(f"{c['key']:<32} postings {len(post_docs):>3}  linkedin {len(li_docs):>2}  reviews {len(rev_docs):>3}  "
              f"D(P,L) {rows[-1]['D_posting_linkedin']:.3f}  D(P,R) {rows[-1]['D_posting_reviews']:.3f}")

    keys = [c["key"] for c in CASES]
    D = np.array([[divergence(p, l) for l in L] for p in P])
    pd.DataFrame(D, index=keys, columns=keys).to_csv(OUT / "matrix_posting_x_linkedin.csv")
    diag = np.diag(D)
    off = D[~np.eye(len(D), dtype=bool)]
    obs = diag.mean()
    perms = [np.mean([D[i, j] for i, j in enumerate(p)]) for p in itertools.permutations(range(len(D)))]
    p_value = float(np.mean(np.array(perms) <= obs + 1e-12))
    row_rank = [int((D[i] < D[i, i]).sum()) + 1 for i in range(len(D))]

    cases = pd.DataFrame(rows)
    cases["diag_rank_in_row"] = row_rank
    cases.to_csv(OUT / "cases.csv", index=False)

    gaps = []
    for k, p, l, r in zip(keys, P, L, R):
        for a, pa, la, ra in zip(acts, p, l, r):
            gaps.append({"case": k, "activity": a, "posting_share": float(pa), "linkedin_share": float(la),
                         "review_share": float(ra), "posting_minus_linkedin": float(pa - la)})
    pd.DataFrame(gaps).to_csv(OUT / "activity_shares.csv", index=False)

    summary = {
        "n_cases": len(CASES), "n_linkedin_profiles": int(cases["n_linkedin"].sum()),
        "n_postings": int(cases["n_postings"].sum()), "n_reviews": int(cases["n_reviews"].sum()),
        "mean_D_matched": float(obs), "mean_D_mismatched": float(off.mean()),
        "exact_permutation_p": p_value, "n_permutations": len(perms),
        "rows_where_matched_is_closest": int(sum(r == 1 for r in row_rank)),
        "mean_phrases_per_doc": {"posting": float(cases["phrases_per_posting"].mean()),
                                 "linkedin": float(cases["phrases_per_linkedin"].mean()),
                                 "review": float(cases["phrases_per_review"].mean())},
        "act_thresh": ACT_THRESH, "model": ca.MODEL_NAME,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
