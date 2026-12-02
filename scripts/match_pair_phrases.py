"""
Separate test from try_flair_chunker.py: match task phrases directly between one job posting and
one employee profile, with no O*NET step.

Input: the two text files in txt-files/flair-chunker-pair/ (body after the ==== line; the profile's
name line is already redacted). Phrases come from both extractors (current spaCy rules and the
Flair chunker, as in try_flair_chunker.py), embedded with all-mpnet-base-v2.

For each phrase, its nearest phrase in the other text (cosine). Reported per extractor:
  - mutual matches: posting phrase and profile phrase that are each other's nearest neighbour, cos >= MATCH_AT
  - coverage at several thresholds: share of posting phrases found in the profile, and vice versa
  - soft overlap: mean best-match cosine on each side, and their harmonic mean (F)
  - phrases on each side with no match >= MATCH_AT
As a reference, the same profile is also matched against a GOOGL sales posting (a different job family).

Writes phrase_matches.csv and phrase_match_summary.txt into the pair folder.
Run (same env as try_flair_chunker.py):  python scripts/match_pair_phrases.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import compute_aite_sp500 as ca  # noqa: E402
import divergence_pilot as dp  # noqa: E402
import try_flair_chunker as tf  # noqa: E402

ROOT = SCRIPT_DIR.parent
PAIR_DIR = ROOT / "txt-files" / "flair-chunker-pair"
POSTING_FILE = PAIR_DIR / "posting_GOOGL_technical_program_manager.txt"
PROFILE_FILE = PAIR_DIR / "profile_GOOGL_technical_program_manager.txt"
THRESHOLDS = (0.5, 0.6, 0.7)
MATCH_AT = 0.6
REF_TITLE = r"\bsales\b|account executive|account manager"
UNITS = {"yrs", "mos", "hrs", "min", "pct", "usd"}


def read_body(path):
    body = path.read_text(encoding="utf-8").split("=" * 80, 1)[1]
    return "\n".join(ln for ln in body.splitlines() if ln.replace("[name]", "").strip())


def reference_posting():
    df = pd.read_csv(dp.JOBS / "GOOGL_jobs.csv", usecols=["Title_raw", "description", "description_bullets"])
    df = df[df["Title_raw"].str.contains(REF_TITLE, case=False, na=False)
            & ~df["Title_raw"].str.contains("program manager", case=False, na=False)]
    text = df["description"].fillna("").astype(str).str.strip()
    text = text.where(text.str.len() > 0, df["description_bullets"].fillna("").astype(str).str.strip())
    df = df.assign(text=text, words=text.str.split().str.len())
    df = df[df["words"] > 50].sort_values("words").reset_index(drop=True)
    row = df.iloc[len(df) // 2]
    return row["Title_raw"], row["text"]


def keep(p):
    """Drop phrases with no real word: numbers, money, percentages and bare time units."""
    words = re.findall(r"[a-z]{3,}", p)
    return any(w not in UNITS for w in words)


def match(model, a, b):
    Ea, Eb = ca.embed(model, a), ca.embed(model, b)
    S = Ea @ Eb.T
    ja, ib = S.argmax(1), S.argmax(0)
    best_a, best_b = S.max(1), S.max(0)
    mutual = np.array([ib[ja[i]] == i for i in range(len(a))])
    return S, ja, ib, best_a, best_b, mutual


def scores(best_a, best_b):
    cov = {t: ((best_a >= t).mean(), (best_b >= t).mean()) for t in THRESHOLDS}
    sa, sb = best_a.mean(), best_b.mean()
    return cov, sa, sb, 2 * sa * sb / (sa + sb)


def main():
    import spacy
    from flair.models import SequenceTagger
    from flair.splitter import SegtokSentenceSplitter

    post, prof = read_body(POSTING_FILE), read_body(PROFILE_FILE)
    ref_title, ref = reference_posting()
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    tagger = SequenceTagger.load("flair/chunk-english-fast")
    splitter = SegtokSentenceSplitter()
    model = ca.get_model()

    extract = {
        "spacy": lambda t: tf.spacy_phrases(nlp, t),
        "flair": lambda t: tf.flair_phrases(tagger, splitter, nlp, t)[0],
    }
    out, rows = [], []
    say = out.append
    say("Direct phrase matching: posting vs employee profile (no O*NET step)")
    say(f"Posting: {POSTING_FILE.name}  ({len(post.split())} words)")
    say(f"Profile: {PROFILE_FILE.name}  ({len(prof.split())} words)")
    say(f"Reference: same profile vs a GOOGL sales posting, '{ref_title}' ({len(ref.split())} words)")
    say(f"Model {ca.MODEL_NAME}; a 'match' is a mutual nearest neighbour with cos >= {MATCH_AT}\n")

    for m, fn in extract.items():
        P = [p for p in fn(post) if keep(p)]
        L = [p for p in fn(prof) if keep(p)]
        R = [p for p in fn(ref) if keep(p)]
        S, jp, il, best_p, best_l, mutual = match(model, P, L)
        cov, sp, sl, F = scores(best_p, best_l)
        _, _, _, rbest_p, rbest_l, _ = match(model, R, L)
        rcov, rsp, rsl, rF = scores(rbest_p, rbest_l)

        say(f"=== {m.upper()}   posting phrases {len(P)}, profile phrases {len(L)}")
        say("  coverage = share of one side's phrases with a match >= t on the other side")
        say(f"  {'t':<5}{'posting found in profile':>26}{'profile found in posting':>26}"
            f"{'ref: sales posting in profile':>32}{'ref: profile in sales posting':>32}")
        for t in THRESHOLDS:
            say(f"  {t:<5}{cov[t][0]:>26.0%}{cov[t][1]:>26.0%}{rcov[t][0]:>32.0%}{rcov[t][1]:>32.0%}")
        say(f"  soft overlap (mean best cos): posting {sp:.3f}, profile {sl:.3f}, F {F:.3f}"
            f"   | reference pair F {rF:.3f}")

        pairs = sorted(((best_p[i], P[i], L[jp[i]]) for i in range(len(P)) if mutual[i] and best_p[i] >= MATCH_AT),
                       reverse=True)
        say(f"  mutual matches (cos >= {MATCH_AT}): {len(pairs)}")
        for c, a, b in pairs:
            say(f"    {c:.2f}  {a:<45} <-> {b}")
        only_p = sorted(((best_p[i], P[i], L[jp[i]]) for i in range(len(P)) if best_p[i] < MATCH_AT), reverse=True)
        only_l = sorted(((best_l[j], L[j], P[il[j]]) for j in range(len(L)) if best_l[j] < MATCH_AT), reverse=True)
        say(f"  posting phrases with no match >= {MATCH_AT}: {len(only_p)} of {len(P)}  (closest profile phrase in brackets)")
        say("    " + "; ".join(f"{a} [{b}, {c:.2f}]" for c, a, b in only_p[:30]))
        say(f"  profile phrases with no match >= {MATCH_AT}: {len(only_l)} of {len(L)}")
        say("    " + "; ".join(f"{a} [{b}, {c:.2f}]" for c, a, b in only_l[:30]))
        say("")

        for i, p in enumerate(P):
            rows.append({"extractor": m, "side": "posting", "phrase": p, "best_match_in_other": L[jp[i]],
                         "cos": round(float(best_p[i]), 3), "mutual": bool(mutual[i])})
        for j, p in enumerate(L):
            rows.append({"extractor": m, "side": "profile", "phrase": p, "best_match_in_other": P[il[j]],
                         "cos": round(float(best_l[j]), 3), "mutual": bool(il[j] < len(P) and jp[il[j]] == j)})

    pd.DataFrame(rows).to_csv(PAIR_DIR / "phrase_matches.csv", index=False, encoding="utf-8")
    (PAIR_DIR / "phrase_match_summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
