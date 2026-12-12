"""
Posting vs. employee pilot: for each sector_sample job with a hand-pasted LinkedIn profile,
run the AITE steps on both texts and compare.

    text -> task phrases -> O*NET work activities (cos >= 0.30) -> SOC (title + tasks + activities,
    hubness-corrected, accept >= 0.80) -> AITE = sum(IM x LV x index) / sum(IM x LV) over the
    activities the text mentions.

Settings are those of compute_aite_sp500.py (canonical run). Differences, all applied to both sides:
  - every extracted phrase is used (the canonical run keeps only phrases found in >= 5 postings,
    which would drop most of an employee's own wording);
  - requirements / HR phrases are dropped (REQ_RE, as in divergence_pilot.py);
  - the posting text is only the blocks marked as job description in pair_parse.USE_BLOCKS.

Run with the environment that has sentence-transformers and spaCy:
    python scripts/pair_pilot.py
Outputs (no names or profile links):
    data/processed/pair_pilot/phrases.csv, summary.csv, validation.csv, cases.json
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_aite_sp500 as ca                      # noqa: E402
from aite_phrases import BOILERPLATE_RE              # noqa: E402
from divergence_pilot import REQ_RE                  # noqa: E402
from pair_parse import load_pairs                    # noqa: E402

ROOT = ca.PROJECT_ROOT
OUT = ROOT / "data" / "processed" / "pair_pilot"
AITE_OUT = ROOT / "data" / "processed" / "sp500_aite"
ACT_THRESH, ACCEPT, TITLE_DELTA, W_TASK, W_ACT, HUB_GAMMA = 0.30, 0.80, 0.10, 0.50, 0.50, 1.0
MAX_CHARS = 20000
SEG_RE = r"\s[-–—|/]\s|,|:|\("


def l2(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def divergence(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float("nan") if na == 0 or nb == 0 else float(1 - a @ b / (na * nb))


class Pipeline:
    def __init__(self):
        import spacy
        self.ref = ref = ca.load_reference()
        self.acts, self.socs = ref["activities"], ref["soc_list"]
        self.W, self.IDX, self.IDX_EQ = ref["W"], ref["IDX"], ref["IDX_EQ"]
        self.model = ca.get_model()
        self.nlp = spacy.load("en_core_web_sm", disable=["ner"])

        titles, tasks, act_text = ca.load_onet31_text(self.socs, self.acts)       # same as compute_aite_sp500.main
        own = pd.DataFrame({"soc": self.socs, "t": ref["soc_title_clean"], "i": range(len(self.socs)), "official": True})
        titles = (pd.concat([titles[["soc", "t", "i", "official"]], own])
                  .sort_values(["i", "official"], ascending=[True, False], kind="stable")
                  .drop_duplicates(["i", "t"]).reset_index(drop=True))
        n_owner = titles.groupby("t")["i"].transform("nunique")
        titles = titles[titles["official"] | (n_owner <= 3)].sort_values("i", kind="stable").reset_index(drop=True)
        cache = AITE_OUT / "cache_onet"
        self.E_otitle = ca.cached_embed(self.model, titles["t"].tolist(), cache, "onet_titles")
        o = titles["i"].values
        self.starts = np.r_[0, np.where(np.diff(o) != 0)[0] + 1]
        E_task = ca.cached_embed(self.model, tasks["Task"].tolist(), cache, "onet_tasks")
        E_task_soc = np.zeros((len(self.socs), E_task.shape[1]), dtype=np.float32)
        np.add.at(E_task_soc, tasks["i"].values, E_task)
        self.E_task_soc = ca.l2rows(E_task_soc)
        self.E_act = ca.embed(self.model, act_text)

        A_n = ca.l2rows(self.W)
        self.mu = A_n.mean(0)
        self.A_c = ca.l2rows(A_n - self.mu)
        self.cand = ref["candidate"]
        self.hub_c = self._hub()

    def _hub(self):
        """Mean title similarity of each SOC over all posting titles of the canonical run (hubness correction)."""
        OUT.mkdir(parents=True, exist_ok=True)
        f = OUT / "hub_vector.npy"
        if f.exists():
            hub = np.load(f)
        else:
            p = pd.read_csv(AITE_OUT / "posting_level_aite.csv", usecols=["Title_raw", "title_clean"])
            seg = p["Title_raw"].astype(str).str.split(SEG_RE, n=1, regex=True).str[0].apply(ca.clean_title)
            p["title_seg"] = np.where(seg.fillna("").str.split().str.len() >= 2, seg, p["title_clean"])
            titles = sorted(set(p["title_clean"].dropna()) | set(p["title_seg"].dropna()))
            print(f"  hubness: embedding {len(titles):,} posting titles")
            hub = np.zeros(len(self.socs), dtype=np.float64)
            for s0 in range(0, len(titles), 1000):
                E = ca.embed(self.model, titles[s0:s0 + 1000])
                hub += np.maximum.reduceat(E @ self.E_otitle.T, self.starts, axis=1).sum(0)
            hub = (hub / len(titles)).astype(np.float32)
            np.save(f, hub)
        return (hub - hub[self.cand].mean()).astype(np.float32)

    # ---- text -> phrases -> activities ----------------------------------------------------------
    def phrases(self, text, vocab=None, drop_req=True, max_chars=MAX_CHARS):
        """Same rules as aite_phrases._phrases_from_doc, keeping character spans for display.
        vocab / drop_req=False / max_chars=8000 reproduce the canonical run (validation only)."""
        low = text[:max_chars].lower()
        # each line is parsed on its own (LinkedIn bullets have no full stops); spans are offset back into the text
        found, off = [], 0
        for line in low.split("\n"):
            doc = self.nlp(line)
            for tok in doc:
                if tok.pos_ == "VERB":
                    objs = [c for c in tok.children if c.dep_ == "dobj"]
                    for ch in tok.children:
                        if ch.dep_ == "prep":
                            objs += [g for g in ch.children if g.dep_ == "pobj"]
                    for ob in objs:
                        ph = f"{tok.lemma_} {ob.lemma_}"
                        if len(ph) > 4:
                            a, b = min(tok.idx, ob.idx), max(tok.idx + len(tok), ob.idx + len(ob))
                            found.append((ph, off + a, off + b, 0))
            for ch in doc.noun_chunks:
                t = ch.lemma_.strip()
                if 2 <= len(t.split()) <= 4 and not t.isdigit():
                    found.append((t, off + ch.start_char, off + ch.end_char, 1))
            off += len(line) + 1
        # same order as aite_phrases (all verb-object pairs, then noun chunks), so duplicates resolve the same way
        found = [(ph, a, b) for ph, a, b, _ in sorted(found, key=lambda r: r[3])]
        rows, seen = [], {}
        for ph, a, b in found:
            if ph in seen:
                seen[ph]["spans"].append((a, b))
                continue
            status = ("boilerplate" if BOILERPLATE_RE.search(ph) else
                      "requirement/HR" if drop_req and REQ_RE.search(ph) else
                      "rare (<5 postings)" if vocab is not None and ph not in vocab else "kept")
            seen[ph] = {"phrase": ph, "status": status, "spans": [(a, b)]}
            rows.append(seen[ph])
        kept = [r for r in rows if r["status"] == "kept"]
        if kept:
            E = ca.embed(self.model, [r["phrase"] for r in kept])
            S = E @ self.E_act.T
            for r, s, e in zip(kept, S, E):
                j = int(s.argmax())
                r["cos"], r["emb"] = float(s[j]), e
                r["activity"] = self.acts[j] if s[j] >= ACT_THRESH else None
        M = np.zeros(len(self.acts), dtype=np.float32)
        for r in kept:
            if r.get("activity"):
                M[self.acts.index(r["activity"])] += 1
        docE = l2(np.mean([r["emb"] for r in kept], axis=0)) if kept else np.zeros(768, np.float32)
        return rows, M, docE

    # ---- title + text -> SOC -------------------------------------------------------------------------
    def title_sims(self, raw_title):
        tc = ca.clean_title(raw_title)
        seg = ca.clean_title(re.split(SEG_RE, str(raw_title), maxsplit=1)[0])
        seg = seg if seg and len(seg.split()) >= 2 else tc
        E = ca.embed(self.model, [tc, seg])
        T = np.maximum.reduceat(E @ self.E_otitle.T, self.starts, axis=1)
        return np.maximum(T[0], T[1]), tc

    def soc(self, raw_title, M, docE):
        T, tc = self.title_sims(raw_title)
        Ta = T - HUB_GAMMA * self.hub_c
        Ta[~self.cand] = -9.0
        plausible = Ta >= Ta.max() - TITLE_DELTA
        D = self.E_task_soc @ docE
        v = l2(M)
        vc = l2((v - self.mu) * (np.linalg.norm(v) > 0))
        Ac = self.A_c @ vc
        R = np.where(plausible, Ta + W_TASK * D + W_ACT * Ac, -np.inf)
        order = np.argsort(-R)
        top = [{"soc": self.socs[i], "title": self.ref["soc_title"][i], "title_cos": float(T[i]),
                "task_cos": float(D[i]), "act_cos": float(Ac[i]), "combined": float(R[i])}
               for i in order[:4] if np.isfinite(R[i])]
        b = int(order[0])
        return b, {"soc": self.socs[b], "soc_title": self.ref["soc_title"][b], "title_clean": tc,
                   "title_cos": float(T[b]), "task_cos": float(D[b]), "act_cos": float(Ac[b]),
                   "accepted": bool(T[b] >= ACCEPT), "n_plausible": int(plausible.sum()), "candidates": top}

    def aite(self, b, M):
        present = (M >= 1).astype(np.float32)
        w = present * self.W[b]
        den = w.sum()
        if den == 0:
            return {"AITE": np.nan, "AITE_eq": np.nan}
        return {"AITE": float((w * self.IDX[b]).sum() / den), "AITE_eq": float((w * self.IDX_EQ[b]).sum() / den),
                "AITE_occ": float(self.ref["occ_aite"][b]), "AITE_occ_eq": float(self.ref["occ_aite_eq"][b]),
                "sum_w": float(den)}

    def side(self, title, text, **kw):
        rows, M, docE = self.phrases(text, **kw)
        b, soc = self.soc(title, M, docE)
        return {"rows": rows, "M": M, "b": b, "soc": soc, "aite": self.aite(b, M)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs()
    pl = Pipeline()

    # validation: full posting text through this re-implementation vs. the canonical run's SOC
    canon = pd.read_csv(AITE_OUT / "posting_level_aite.csv", dtype={"Job_id": str},
                        usecols=["Job_id", "soc_candidate", "soc_candidate_title", "match_score", "AITE", "AITE_eq"])
    import pickle
    c = pickle.load(open(AITE_OUT / "cache_all" / "phrases.pkl", "rb"))
    dfc = np.bincount(np.concatenate(c["doc_ids"]), minlength=len(c["id2phrase"]))
    keep = np.where(dfc >= 5)[0]
    vocab = {c["id2phrase"][i] for i in keep[np.argsort(-dfc[keep], kind="stable")][:100000]}
    raw_desc = pd.read_csv(OUT.parent / "sector_sample" / "sector_sample.csv", dtype={"job_id": str}).set_index("ticker")["description"]
    val = []
    for p in pairs:
        s = pl.side(p["job_title"], str(raw_desc[p["ticker"]]), vocab=vocab, drop_req=False, max_chars=8000)
        c = canon[canon.Job_id == p["posting_id"]].iloc[0]
        val.append({"ticker": p["ticker"], "canonical_soc": c.soc_candidate, "canonical_title": c.soc_candidate_title,
                    "canonical_title_cos": round(c.match_score, 3), "canonical_AITE": c.AITE,
                    "pilot_soc": s["soc"]["soc"], "pilot_title": s["soc"]["soc_title"],
                    "pilot_title_cos": round(s["soc"]["title_cos"], 3), "pilot_AITE": s["aite"]["AITE"],
                    "same_soc": c.soc_candidate == s["soc"]["soc"]})
    val = pd.DataFrame(val)
    val.to_csv(OUT / "validation.csv", index=False)
    print(f"validation: same SOC as canonical run for {val.same_soc.sum()} of {len(val)} full postings")
    print(val[["ticker", "canonical_title", "pilot_title", "same_soc"]].to_string(index=False))

    phrase_rows, summary, cases = [], [], []
    for p in pairs:
        if not p["profiles"]:
            continue
        post = pl.side(p["job_title"], p["posting_text"])
        prof = p["profiles"][0]
        emp = pl.side(prof["title"], prof["text"])
        emp_under_post = pl.aite(post["b"], emp["M"])
        canon_kw = dict(vocab=vocab, drop_req=False, max_chars=8000)        # robustness: canonical phrase rules
        post_c, emp_c = pl.side(p["job_title"], p["posting_text"], **canon_kw), pl.side(prof["title"], prof["text"], **canon_kw)
        D = divergence((post["M"] > 0).astype(float), (emp["M"] > 0).astype(float))
        for side, s in (("posting", post), ("employee", emp)):
            for r in s["rows"]:
                phrase_rows.append({"ticker": p["ticker"], "side": side, "phrase": r["phrase"], "status": r["status"],
                                    "activity": r.get("activity"), "cos": round(r.get("cos", np.nan), 3)})
        row = {"ticker": p["ticker"], "company": p["company"], "job_title": p["job_title"],
               "employee_title": prof["title"], "employee_dates": prof["dates"],
               "posting_words": len(p["posting_text"].split()), "employee_words": len(prof["text"].split()),
               "posting_soc": post["soc"]["soc"], "posting_soc_title": post["soc"]["soc_title"],
               "posting_title_cos": post["soc"]["title_cos"], "posting_accepted": post["soc"]["accepted"],
               "employee_soc": emp["soc"]["soc"], "employee_soc_title": emp["soc"]["soc_title"],
               "employee_title_cos": emp["soc"]["title_cos"], "employee_accepted": emp["soc"]["accepted"],
               "posting_n_act": int((post["M"] > 0).sum()), "employee_n_act": int((emp["M"] > 0).sum()),
               "posting_AITE": post["aite"]["AITE"], "posting_AITE_eq": post["aite"]["AITE_eq"],
               "employee_AITE": emp["aite"]["AITE"], "employee_AITE_eq": emp["aite"]["AITE_eq"],
               "employee_AITE_postingSOC": emp_under_post["AITE"], "employee_AITE_eq_postingSOC": emp_under_post["AITE_eq"],
               "posting_static_eq": post["aite"].get("AITE_occ_eq"), "employee_static_eq": emp["aite"].get("AITE_occ_eq"),
               "divergence": D,
               "canon_posting_soc_title": post_c["soc"]["soc_title"], "canon_employee_soc_title": emp_c["soc"]["soc_title"],
               "canon_posting_AITE_eq": post_c["aite"]["AITE_eq"], "canon_employee_AITE_eq": emp_c["aite"]["AITE_eq"],
               "canon_employee_AITE_eq_postingSOC": pl.aite(post_c["b"], emp_c["M"])["AITE_eq"],
               "canon_divergence": divergence((post_c["M"] > 0).astype(float), (emp_c["M"] > 0).astype(float))}
        summary.append(row)
        acts = pl.acts
        cases.append({
            **{k: p[k] for k in ("ticker", "company", "sector", "job_title", "posting_id", "blocks", "use_blocks")},
            "employee": {k: prof[k] for k in ("title", "company", "dates", "text")},
            "summary": row,
            "sides": {name: {
                "text": text, "soc": s["soc"], "aite": s["aite"],
                "phrases": [{k: (v if k != "spans" else [list(x) for x in v]) for k, v in r.items() if k != "emb"}
                            for r in s["rows"]],
                "activities": {acts[i]: int(s["M"][i]) for i in np.where(s["M"] > 0)[0]},
                "weights": {acts[i]: {"IM": None, "w": float(pl.W[s["b"], i]), "idx": float(pl.IDX[s["b"], i]),
                                      "idx_eq": float(pl.IDX_EQ[s["b"], i])} for i in np.where(s["M"] > 0)[0]},
            } for name, s, text in (("posting", post, p["posting_text"]), ("employee", emp, prof["text"]))},
            "employee_under_posting_soc": emp_under_post,
            "employee_weights_under_posting_soc": {acts[i]: {"w": float(pl.W[post["b"], i]), "idx_eq": float(pl.IDX_EQ[post["b"], i])}
                                                   for i in np.where(emp["M"] > 0)[0]},
        })
    pd.DataFrame(phrase_rows).to_csv(OUT / "phrases.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(OUT / "summary.csv", index=False)
    json.dump(cases, open(OUT / "cases.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pd.set_option("display.width", 250)
    print(summ[["ticker", "posting_soc_title", "employee_soc_title", "posting_AITE_eq", "employee_AITE_eq",
                "employee_AITE_eq_postingSOC", "posting_n_act", "employee_n_act", "divergence"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
