"""
Trial: Flair's phrase chunker (flair/chunk-english-fast) vs the current spaCy rules
for the task-phrase step, on one posting and one LinkedIn profile of the same role.

Everything except the chunker is held fixed: the pilot's loaders, the boilerplate and
requirements filters, all-mpnet-base-v2, and nearest-of-41 activities at cos >= 0.30.

  spaCy (current): verb + direct/prepositional object lemma pairs, plus noun chunks of 2-4 words.
  Flair:           VP followed by NP (or PRT NP, or PP NP) -> verb + NP head; NP spans of 2-4 words.
                   Lemmas come from spaCy tokens aligned by character offset, so only the spans differ.

Run (Python 3.12 env with flair, spaCy and sentence-transformers):  python scripts/try_flair_chunker.py
Printed output redacts person names found by spaCy NER in the profile.
"""

import re
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import aite_phrases  # noqa: E402
import divergence_pilot as dp  # noqa: E402
import compute_aite_sp500 as ca  # noqa: E402

CASE_KEY = "GOOGL Technical Program Mgr."
ACT_THRESH = dp.ACT_THRESH


def pick_example():
    case = next(c for c in dp.CASES if c["key"] == CASE_KEY)
    posts = dp.postings(case)
    lens = np.array([len(p.split()) for p in posts])
    post = posts[int(np.argsort(lens)[len(lens) // 2])]          # median-length posting
    profiles = dp.linkedin_profiles(case["li"], case.get("li_skip", 0))
    prof = max(profiles, key=lambda t: len(t.split()))            # longest profile
    return post, prof, len(posts), len(profiles)


def finish(phrases):
    """Same post-processing as the pipeline: dedupe, boilerplate filter, then the pilot's requirements filter."""
    out, seen = [], set()
    for p in phrases:
        p = re.sub(r"\s+", " ", p.strip().lower())
        if not p or p in seen or aite_phrases.BOILERPLATE_RE.search(p) or dp.REQ_RE.search(p):
            continue
        seen.add(p)
        out.append(p)
    return out


def spacy_phrases(nlp, text):
    return finish(aite_phrases._phrases_from_doc(nlp(text.lower()[:20000])))


def flair_phrases(tagger, splitter, nlp, text, show=0):
    sentences = splitter.split(text[:20000])
    tagger.predict(sentences, mini_batch_size=32)
    phrases, shown = [], []
    for s in sentences:
        sdoc = nlp(s.to_original_text())
        by_start = {t.idx: t for t in sdoc}

        def lem(tok):
            st = by_start.get(tok.start_position)
            return st.lemma_.lower() if st is not None and st.text.lower() == tok.text.lower() else tok.text.lower()

        def is_verb(tok):
            st = by_start.get(tok.start_position)
            return st is not None and st.text.lower() == tok.text.lower() and st.pos_ == "VERB"

        spans = sorted(s.get_spans("np"), key=lambda sp: sp.tokens[0].idx)
        if len(shown) < show and spans and len(s) >= 8:
            shown.append(" ".join(f"[{sp.tag} {sp.text}]" for sp in spans))
        for i, sp in enumerate(spans):
            if sp.tag == "VP":
                verb = sp.tokens[-1]
                if not is_verb(verb):          # same rule as the spaCy extractor: no auxiliaries or copulas
                    continue
                nxt = spans[i + 1: i + 3]
                obj = None
                if nxt and nxt[0].tag == "NP":
                    obj = nxt[0]
                elif len(nxt) == 2 and nxt[0].tag in ("PP", "PRT") and nxt[1].tag == "NP":
                    obj = nxt[1]
                if obj is not None:
                    p = f"{lem(verb)} {lem(obj.tokens[-1])}"
                    if len(p) > 4:
                        phrases.append(p)
            elif sp.tag == "NP":
                toks = [t for t in sp.tokens if t.text not in ("'s", "’s")]
                words = [lem(t) for t in toks]
                txt = re.sub(r"\s+([-/])\s+", r"\1", " ".join(words))
                if 2 <= len(words) <= 4 and not txt.replace(" ", "").isdigit():
                    phrases.append(txt)
    return finish(phrases), shown


class Matcher:
    def __init__(self):
        ref = ca.load_reference()
        self.acts = ref["activities"]
        _, _, act_text = ca.load_onet31_text(ref["soc_list"], self.acts)
        self.model = ca.get_model()
        self.E = ca.embed(self.model, act_text)

    def assign(self, phrases):
        if not phrases:
            return {}
        sims = ca.embed(self.model, phrases) @ self.E.T
        return {p: int(sims[i].argmax()) for i, p in enumerate(phrases) if sims[i].max() >= ACT_THRESH}


def vec(assign, n):
    v = np.zeros(n)
    for a in assign.values():
        v[a] = 1
    return v


def redact(items, names):
    if not names:
        return items
    rx = re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")\b")
    return [rx.sub("[name]", x) for x in items]


def main():
    import spacy
    from flair.models import SequenceTagger
    from flair.splitter import SegtokSentenceSplitter

    post, prof, n_posts, n_profiles = pick_example()
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    ner = spacy.load("en_core_web_sm")
    names = {w.lower() for e in ner(prof).ents if e.label_ == "PERSON" for w in e.text.split() if len(w) > 2}
    header = next((ln.strip() for ln in prof.splitlines() if ln.strip()), "")
    if len(header.split()) <= 4:                                  # first profile line is the person's name
        names |= {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'.-]+", header) if len(w) > 2}

    tagger = SequenceTagger.load("flair/chunk-english-fast")
    splitter = SegtokSentenceSplitter()
    matcher = Matcher()
    n = len(matcher.acts)

    res = {}
    for doc_name, text in (("posting", post), ("profile", prof)):
        t0 = time.perf_counter()
        sp = spacy_phrases(nlp, text)
        t_sp = time.perf_counter() - t0
        t0 = time.perf_counter()
        fl, shown = flair_phrases(tagger, splitter, nlp, text, show=2)
        t_fl = time.perf_counter() - t0
        res[doc_name] = {"words": len(text.split()), "spacy": sp, "flair": fl, "t_spacy": t_sp, "t_flair": t_fl,
                         "a_spacy": matcher.assign(sp), "a_flair": matcher.assign(fl), "shown": shown}

    print(f"Case: {CASE_KEY}  (median-length posting of {n_posts}; longest of {n_profiles} profiles)\n")
    for doc_name, r in res.items():
        red = (lambda xs: redact(xs, names)) if doc_name == "profile" else (lambda xs: xs)
        sp, fl = set(r["spacy"]), set(r["flair"])
        print(f"=== {doc_name.upper()}  ({r['words']} words)")
        print(f"  Flair chunks, first sentences: ")
        for s in red(r["shown"]):
            print(f"    {s[:300]}")
        for m in ("spacy", "flair"):
            a = r[f"a_{m}"]
            print(f"  {m:<6} phrases {len(r[m]):>3}  mapped {len(a):>3}  activities {len(set(a.values())):>2}"
                  f"  time {r[f't_{m}']:.2f}s")
        print(f"  phrase overlap: {len(sp & fl)} shared, {len(sp - fl)} spaCy-only, {len(fl - sp)} Flair-only")
        print(f"  spaCy-only: {'; '.join(red(sorted(sp - fl))[:25])}")
        print(f"  Flair-only: {'; '.join(red(sorted(fl - sp))[:25])}")
        a_sp, a_fl = set(r["a_spacy"].values()), set(r["a_flair"].values())
        print(f"  activities only spaCy finds: {[matcher.acts[a] for a in sorted(a_sp - a_fl)]}")
        print(f"  activities only Flair finds: {[matcher.acts[a] for a in sorted(a_fl - a_sp)]}")
        for m in ("spacy", "flair"):
            evid = {}
            for p, a in r[f"a_{m}"].items():
                evid.setdefault(matcher.acts[a], []).append(p)
            diff = sorted((a_fl - a_sp) if m == "flair" else (a_sp - a_fl))
            for a in diff:
                print(f"    {m} evidence for '{matcher.acts[a]}': {'; '.join(red(evid[matcher.acts[a]])[:5])}")
        print()

    print("=== DIVERGENCE (one posting vs one profile, binary activity vectors)")
    for m in ("spacy", "flair"):
        P, L = vec(res["posting"][f"a_{m}"], n), vec(res["profile"][f"a_{m}"], n)
        shared = int((P * L).sum())
        print(f"  {m:<6} D = {dp.divergence(P, L):.3f}   posting {int(P.sum())} acts, profile {int(L.sum())}, shared {shared}")


if __name__ == "__main__":
    main()
