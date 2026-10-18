"""
Task-phrase extraction worker for compute_aite_sp500.py.

Kept in its own light module so multiprocessing workers (Windows "spawn") only
import spaCy, not sentence-transformers / torch / umap.
"""

import re

_NLP = None

MAX_CHARS = 8000

# Non-task boilerplate that dominates job postings (EEO statements, benefits,
# pay/legal language). Phrases containing these are dropped before matching.
BOILERPLATE_RE = re.compile(
    r"equal opportunity|eeo|affirmative action|sexual orientation|gender identity|"
    r"national origin|protected veteran|disability|race color|religion|"
    r"benefit|insurance|401|paid time off|vacation|pto|holiday|sick leave|parental leave|"
    r"employee discount|tuition|salary|compensation|bonus|pay range|hourly rate|"
    r"apply|application|resume|applicant|accommodation|background check|drug test|"
    r"click here|privacy|cookie|our website|about us|our company|our team|our mission|"
    r"years of experience|year of experience|high school|bachelor|degree|"
    r"equal employment|e verify|work authorization|sponsorship|visa"
)


def _init_worker():
    global _NLP
    import spacy
    _NLP = spacy.load("en_core_web_sm", disable=["ner"])


def _phrases_from_doc(doc):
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
    out = []
    seen = set()
    for p in phrases:
        if p in seen or BOILERPLATE_RE.search(p):
            continue
        seen.add(p)
        out.append(p)
    return out


def extract_chunk(args):
    """args = (start_index, [texts]) -> (start_index, [[phrases]...])"""
    start, texts = args
    if _NLP is None:
        _init_worker()
    results = []
    for doc in _NLP.pipe([t.lower()[:MAX_CHARS] for t in texts], batch_size=32):
        results.append(_phrases_from_doc(doc))
    return start, results


def init_worker():
    _init_worker()
