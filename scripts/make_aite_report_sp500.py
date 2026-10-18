"""
AITE report -- S&P 500 job postings (descriptive + validation only, no regressions)
====================================================================================
Reads the outputs of scripts/compute_aite_sp500.py and writes one self-contained HTML report
(figures embedded) in the layout of reports/aitd_validation_report.html.

    python scripts/make_aite_report_sp500.py
    python scripts/make_aite_report_sp500.py --data-dir data/processed/sp500_aite --out reports/sp500_aite_report.html

Optional hand-written inputs (if present in the data dir):
    hand_check_judged.csv   columns: stratum, accepted, ticker, Title_raw, soc_candidate_title, match_score,
                            judgment (correct / plausible / wrong), note
    interpretation.json     {"ranking": "<html>", "validation": "<html>", "summary": "<html>", "limitations_extra": "<html>"}
"""

import argparse
import base64
import html
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MIN_FIRM_POSTINGS = 30      # firm must have this many scored postings to be ranked
MIN_OCC_POSTINGS = 30       # occupation must have this many scored postings to be ranked
MIN_IND_FIRMS = 3           # industry must have this many firms to be ranked

BLUE, ORANGE, GRAY, DARK = "#2563eb", "#d97706", "#94a3b8", "#1e293b"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#cbd5e1", "axes.labelcolor": DARK,
    "xtick.color": "#475569", "ytick.color": "#475569", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e5e7eb", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 110, "savefig.bbox": "tight",
})


FIG_DIR = None
_fig_n = [0]


def fig_html(fig, alt, caption):
    if FIG_DIR is not None:
        _fig_n[0] += 1
        fig.savefig(Path(FIG_DIR) / f"fig_{_fig_n[0]:02d}.png", dpi=130)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return (f'<figure><img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}">'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>')


def esc(x):
    return html.escape(str(x))


def table(df, cols, headers=None, fmt=None, cls="", max_rows=None):
    fmt = fmt or {}
    headers = headers or cols
    d = df[cols] if max_rows is None else df[cols].head(max_rows)
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = []
    for _, r in d.iterrows():
        tds = []
        for c in cols:
            v = r[c]
            if isinstance(v, (int, np.integer)) or (isinstance(v, float) and c in fmt and fmt[c] == "int"):
                s = f"{int(v):,}" if pd.notna(v) else ""
                tds.append(f"<td class='num'>{s}</td>")
            elif isinstance(v, (float, np.floating)):
                f = fmt.get(c, "{:.3f}")
                tds.append(f"<td class='num'>{f.format(v) if pd.notna(v) else ''}</td>")
            else:
                tds.append(f"<td>{esc(v)}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f"<div class='scroll'><table class='{cls}'><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def desc_row(label, s):
    s = pd.Series(s).dropna()
    if len(s) == 0:
        return None
    q = s.quantile([0.25, 0.5, 0.75])
    return {"Level": label, "N": len(s), "Mean": s.mean(), "SD": s.std(), "Min": s.min(), "P25": q[0.25],
            "Median": q[0.5], "P75": q[0.75], "Max": s.max()}


def corr_pair(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 3:
        return np.nan, np.nan, len(d)
    return d.corr().iloc[0, 1], d.corr(method="spearman").iloc[0, 1], len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "processed" / "sp500_aite"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "sp500_aite_report.html"))
    ap.add_argument("--fig-dir", default=str(PROJECT_ROOT / "reports" / "figures_sp500_aite"))
    ap.add_argument("--compare-dir", default=str(PROJECT_ROOT / "data" / "processed" / "sp500_aite_accept070"),
                    help="optional run with a different acceptance threshold, for the robustness table")
    args = ap.parse_args()
    D = Path(args.data_dir)
    global FIG_DIR
    FIG_DIR = Path(args.fig_dir)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cov = json.loads((D / "coverage_summary.json").read_text())
    pca = json.loads((D / "taxonomy_pca.json").read_text())
    post = pd.read_csv(D / "posting_level_aite.csv", low_memory=False)
    occ = pd.read_csv(D / "occupation_level_aite.csv")
    grp = pd.read_csv(D / "soc_group_aite.csv")
    ind = pd.read_csv(D / "industry_level_aite.csv")
    sec = pd.read_csv(D / "sector_level_aite.csv")
    firm = pd.read_csv(D / "firm_level_aite.csv")
    act = pd.read_csv(D / "activity_summary.csv")
    miss = pd.read_csv(D / "missing_firms.csv")
    ver = pd.read_csv(D / "review_verification_firm.csv") if (D / "review_verification_firm.csv").exists() else pd.DataFrame()
    judged = pd.read_csv(D / "hand_check_judged.csv") if (D / "hand_check_judged.csv").exists() else None
    interp = json.loads((D / "interpretation.json").read_text(encoding="utf-8")) if (D / "interpretation.json").exists() else {}

    thr_accept = cov["params"]["accept"]
    wrong_share = None
    if judged is not None and len(judged):
        judged["accepted"] = judged["match_score"] >= thr_accept
        if "weight" not in judged.columns:
            judged["weight"] = 1.0
        _a = judged[judged["accepted"]]
        wrong_share = _a.loc[_a["judgment"] == "wrong", "weight"].sum() / _a["weight"].sum()

    sc = post[post["AITE"].notna()].copy()
    firm_r = firm[firm["n_scored"].fillna(0) >= MIN_FIRM_POSTINGS].copy()
    occ_r = occ[occ["n_postings"] >= MIN_OCC_POSTINGS].copy()
    ind_r = ind[ind["n_firms"] >= MIN_IND_FIRMS].copy()

    figs = {}

    # ---------------- coverage figures
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.hist(firm["n_postings"].dropna(), bins=np.logspace(0, np.log10(max(firm["n_postings"].max(), 10)), 30), color=BLUE, edgecolor="white")
    ax.set_xscale("log"); ax.set_xlabel("Postings per firm (log scale)"); ax.set_ylabel("Firms")
    ax.axvline(firm["n_postings"].median(), color=DARK, ls="--", lw=1)
    ax.text(firm["n_postings"].median() * 1.05, ax.get_ylim()[1] * 0.92, f"median {firm['n_postings'].median():.0f}", fontsize=8)
    figs["cov_firm"] = fig_html(fig, "Postings per firm", "Figure 1a. Number of scraped postings per firm.")

    sec_n = firm.groupby("gics_sector").agg(firms=("ticker", "nunique"), postings=("n_postings", "sum")).sort_values("postings")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.barh(sec_n.index, sec_n["postings"], color=BLUE)
    for i, (n, f) in enumerate(zip(sec_n["postings"], sec_n["firms"])):
        ax.text(n, i, f"  {int(n):,} ({int(f)} firms)", va="center", fontsize=8, color="#475569")
    ax.set_xlabel("Postings"); ax.set_xlim(0, sec_n["postings"].max() * 1.35); ax.grid(axis="y", visible=False)
    figs["cov_sector"] = fig_html(fig, "Postings by sector", "Figure 1b. Postings and firms by GICS sector.")

    # ---------------- distributions
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.hist(sc["AITE"], bins=40, color=BLUE, edgecolor="white")
    ax.axvline(sc["AITE"].mean(), color=DARK, ls="--", lw=1)
    ax.set_xlabel("Posting-level AITE"); ax.set_ylabel("Postings")
    figs["dist_post"] = fig_html(fig, "Posting AITE distribution", "Figure 3a. Distribution of posting-level AITE.")

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.hist(firm_r["AITE_mean"].dropna(), bins=30, color=BLUE, edgecolor="white")
    ax.axvline(firm_r["AITE_mean"].mean(), color=DARK, ls="--", lw=1)
    ax.set_xlabel(f"Firm-level AITE (mean of posting scores; firms with >= {MIN_FIRM_POSTINGS} scored postings)"); ax.set_ylabel("Firms")
    figs["dist_firm"] = fig_html(fig, "Firm AITE distribution", "Figure 3b. Distribution of firm-level AITE.")

    # by SOC major group
    g = grp.sort_values("AITE_posting_mean")
    g = g[g["n_postings"] >= 50]
    fig, ax = plt.subplots(figsize=(7.2, max(3.5, 0.28 * len(g))))
    ax.barh(g["soc_group_name"], g["AITE_posting_mean"], color=BLUE)
    for i, (v, n) in enumerate(zip(g["AITE_posting_mean"], g["n_postings"])):
        ax.text(v, i, f" {v:.3f}  (n={int(n):,})", va="center", fontsize=7.5, color="#475569")
    lo = g["AITE_posting_mean"].min()
    ax.set_xlim(lo - 0.03, g["AITE_posting_mean"].max() + 0.06)
    ax.set_xlabel("Mean posting-level AITE"); ax.grid(axis="y", visible=False)
    figs["by_group"] = fig_html(fig, "AITE by SOC major group", "Figure 3c. Mean posting-level AITE by SOC major occupational group (groups with >= 50 scored postings; axis truncated).")

    # by GICS sector (firm level box)
    order = firm_r.groupby("gics_sector")["AITE_mean"].mean().sort_values().index
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.boxplot([firm_r.loc[firm_r["gics_sector"] == s, "AITE_mean"].dropna() for s in order], vert=False, labels=list(order),
               patch_artist=True, boxprops=dict(facecolor="#dbeafe", color=BLUE), medianprops=dict(color=DARK),
               whiskerprops=dict(color=GRAY), capprops=dict(color=GRAY), flierprops=dict(markerfacecolor=GRAY, markeredgecolor=GRAY, markersize=3))
    ax.set_xlabel("Firm-level AITE"); ax.grid(axis="y", visible=False)
    figs["by_sector"] = fig_html(fig, "AITE by sector", "Figure 3d. Firm-level AITE by GICS sector (firms with enough scored postings).")

    # ---------------- AIOE validation
    o = occ.dropna(subset=["AITE_occ", "AIOE"])
    r_o = corr_pair(occ["AITE_occ"], occ["AIOE"]); r_o_lm = corr_pair(occ["AITE_occ"], occ["LM_AIOE"])
    r_o_eq = corr_pair(occ["AITE_occ_eq"], occ["AIOE"]); r_o_eq_lm = corr_pair(occ["AITE_occ_eq"], occ["LM_AIOE"])
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    ax.scatter(o["AIOE"], o["AITE_occ"], s=9, color=BLUE, alpha=0.55, edgecolor="none")
    m, b = np.polyfit(o["AIOE"], o["AITE_occ"], 1)
    xs = np.linspace(o["AIOE"].min(), o["AIOE"].max(), 50)
    ax.plot(xs, m * xs + b, color=DARK, lw=1)
    ax.set_xlabel("AIOE (Felten, Raj & Seamans)"); ax.set_ylabel("AITE (occupation level)")
    ax.text(0.03, 0.95, f"r = {r_o[0]:.2f}, Spearman = {r_o[1]:.2f}\nN = {r_o[2]} occupations", transform=ax.transAxes, va="top", fontsize=8.5)
    figs["sc_occ"] = fig_html(fig, "AITE vs AIOE occupations", f"Figure 5a. Occupation-level AITE vs AIOE ({r_o[2]} of 774 SOC occupations have an AIOE value).")

    fr = firm_r.dropna(subset=["AITE_mean", "AIOE_mean"])
    r_f = corr_pair(firm_r["AITE_mean"], firm_r["AIOE_mean"]); r_f_lm = corr_pair(firm_r["AITE_mean"], firm_r["LM_AIOE_mean"])
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    ax.scatter(fr["AIOE_mean"], fr["AITE_mean"], s=14, color=BLUE, alpha=0.7, edgecolor="white", linewidth=0.4)
    m, b = np.polyfit(fr["AIOE_mean"], fr["AITE_mean"], 1)
    xs = np.linspace(fr["AIOE_mean"].min(), fr["AIOE_mean"].max(), 50)
    ax.plot(xs, m * xs + b, color=DARK, lw=1)
    ax.set_xlabel("Firm mean AIOE (same postings' occupations)"); ax.set_ylabel("Firm AITE")
    ax.text(0.03, 0.95, f"r = {r_f[0]:.2f}, Spearman = {r_f[1]:.2f}\nN = {r_f[2]} firms", transform=ax.transAxes, va="top", fontsize=8.5)
    figs["sc_firm"] = fig_html(fig, "AITE vs AIOE firms", "Figure 5b. Firm-level AITE vs firm-level AIOE.")

    r_p = corr_pair(sc["AITE"], sc["AIOE"])
    r_p_eq = corr_pair(sc["AITE_eq"], sc["AIOE"])
    r_f_eq = corr_pair(firm_r["AITE_eq_mean"], firm_r["AIOE_mean"])

    # percentile-rank shift AITE vs AIOE by SOC major group
    oo = occ.dropna(subset=["AITE_occ", "AIOE"]).copy()
    oo["p_aite"] = oo["AITE_occ"].rank(pct=True); oo["p_aioe"] = oo["AIOE"].rank(pct=True)
    oo["shift"] = oo["p_aite"] - oo["p_aioe"]
    shift = oo.groupby("soc_group_name").agg(shift=("shift", "mean"), n=("soc", "size")).sort_values("shift")
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    cols_ = [BLUE if v > 0 else ORANGE for v in shift["shift"]]
    ax.barh(shift.index, shift["shift"], color=cols_)
    ax.axvline(0, color=DARK, lw=0.8)
    ax.set_xlabel("Mean percentile rank: AITE minus AIOE (positive = ranked more exposed by AITE)"); ax.grid(axis="y", visible=False)
    figs["shift"] = fig_html(fig, "Rank shift by group", "Figure 5c. Where AITE and AIOE disagree: mean percentile-rank difference by SOC major group.")
    # hiring-mix percentiles
    pm = sc.dropna(subset=["soc"]).merge(oo[["soc", "p_aite", "p_aioe"]], on="soc", how="left")
    mix_aite, mix_aioe = pm["p_aite"].mean(), pm["p_aioe"].mean()

    # ---------------- review verification
    ver_html = ""
    if len(ver):
        vv = ver[(ver["n_reviews_matched"] >= 50) & (ver["n_postings_scored"] >= MIN_FIRM_POSTINGS)].copy()
        r_v = corr_pair(vv["AITE_occ_postings"], vv["AITE_occ_reviews"])
        r_v_eq = corr_pair(vv["AITE_occ_eq_postings"], vv["AITE_occ_eq_reviews"])
        fig, ax = plt.subplots(figsize=(6.0, 4.4))
        ax.scatter(vv["AITE_occ_reviews"], vv["AITE_occ_postings"], s=14, color=BLUE, alpha=0.7, edgecolor="white", linewidth=0.4)
        lim = [min(vv["AITE_occ_reviews"].min(), vv["AITE_occ_postings"].min()), max(vv["AITE_occ_reviews"].max(), vv["AITE_occ_postings"].max())]
        ax.plot(lim, lim, color=GRAY, lw=0.8, ls="--")
        ax.set_xlabel("Firm exposure implied by review job titles"); ax.set_ylabel("Firm exposure implied by posting occupations")
        ax.text(0.03, 0.95, f"r = {r_v[0]:.2f}, Spearman = {r_v[1]:.2f}\nN = {r_v[2]} firms", transform=ax.transAxes, va="top", fontsize=8.5)
        figs["ver_sc"] = fig_html(fig, "Postings vs reviews", "Figure 6a. Occupation-level exposure of a firm's postings vs of its employees' self-reported titles (occupation-level AITE, so only the occupation mix differs).")
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.hist(vv["soc_group_cosine"].dropna(), bins=20, range=(0, 1), color=BLUE, edgecolor="white")
        ax.axvline(vv["soc_group_cosine"].median(), color=DARK, ls="--", lw=1)
        ax.set_xlabel("Cosine similarity of occupation-group mix: postings vs reviews"); ax.set_ylabel("Firms")
        figs["ver_hist"] = fig_html(fig, "Group-mix similarity", "Figure 6b. Similarity of the occupational-group mix in postings and in reviews.")
        ver_html = f"""
<section><h2>6. Validation against employee reviews</h2>
<p>Reviews give a second, independent view of what jobs a firm actually has: each reviewer self-reports a job title, which is
matched to SOC using the same O*NET title matching. For the {len(vv)} firms with at least 50 matched reviews and {MIN_FIRM_POSTINGS} scored postings,
we ask whether the occupational mix implied by the postings resembles the mix implied by the workforce.</p>
<div class="kpis">
  <div><b>{vv['soc_group_cosine'].median():.2f}</b><span>median occupation-group mix similarity (cosine)</span></div>
  <div><b>{vv['posting_weighted_coverage'].mean():.0%}</b><span>of a firm's matched postings fall in an occupation that also appears in its reviews (mean)</span></div>
  <div><b>{r_v[0]:.2f}</b><span>correlation of firm exposure implied by postings vs by reviews</span></div>
</div>
<div class="fig2">{figs['ver_hist']}{figs['ver_sc']}</div>
<div class="info">Equal-weight index version of the correlation: r = {r_v_eq[0]:.2f}. Reviews are unevenly available: the median firm
has {int(ver['n_reviews'].median()):,} reviews, and several firms have very few, so this check is reported only for firms with enough matched reviews.
{interp.get('validation', '')}</div>
</section>"""

    # ---------------- rankings
    def rank_tbl(df, col, name_cols, hdr, n=12, fmts=None):
        top = df.sort_values(col, ascending=False).head(n)
        bot = df.sort_values(col, ascending=True).head(n)
        return (f"<div class='fig2'><div><h3>Highest</h3>{table(top, name_cols, hdr, fmts)}</div>"
                f"<div><h3>Lowest</h3>{table(bot, name_cols, hdr, fmts)}</div></div>")

    firm_rank = rank_tbl(firm_r.assign(AITE=firm_r["AITE_mean"]), "AITE", ["ticker", "name", "industry", "AITE", "n_scored"],
                         ["Ticker", "Firm", "Industry", "AITE", "Scored postings"], 12, {"n_scored": "int"})
    ind_rank = rank_tbl(ind_r.assign(AITE=ind_r["AITE_mean_firm_avg"]), "AITE", ["industry", "gics_sector", "AITE", "n_firms", "n_postings"],
                        ["Industry", "Sector", "AITE (firm avg)", "Firms", "Postings"], 10)
    occ_rank = rank_tbl(occ_r.assign(AITE=occ_r["AITE_occ"]), "AITE", ["soc_title", "AITE", "AIOE", "n_postings"],
                        ["Occupation", "AITE (occ.)", "AIOE", "Postings"], 10)

    # index sensitivity
    eq_firm = firm_r.dropna(subset=["AITE_mean", "AITE_eq_mean"])
    r_idx_firm = corr_pair(eq_firm["AITE_mean"], eq_firm["AITE_eq_mean"])
    r_idx_occ = corr_pair(occ["AITE_occ"], occ["AITE_occ_eq"])
    q_ = max(1, int(len(eq_firm) * 0.25))
    top_overlap = len(set(eq_firm.nlargest(q_, "AITE_mean")["ticker"]) & set(eq_firm.nlargest(q_, "AITE_eq_mean")["ticker"])) / q_
    bot_overlap = len(set(eq_firm.nsmallest(q_, "AITE_mean")["ticker"]) & set(eq_firm.nsmallest(q_, "AITE_eq_mean")["ticker"])) / q_
    sec_sp = sec["AITE_mean_firm_avg"].corr(sec["AITE_eq_mean_firm_avg"], method="spearman")
    occ_eq_rank = occ_r.assign(AITE=occ_r["AITE_occ_eq"])
    occ_eq_tbl = (f"<div class='fig2'><div><h3>Highest (equal-weight index)</h3>{table(occ_eq_rank.sort_values('AITE', ascending=False).head(8), ['soc_title', 'AITE', 'n_postings'], ['Occupation', 'AITE (eq.)', 'Postings'])}</div>"
                  f"<div><h3>Lowest (equal-weight index)</h3>{table(occ_eq_rank.sort_values('AITE').head(8), ['soc_title', 'AITE', 'n_postings'], ['Occupation', 'AITE (eq.)', 'Postings'])}</div></div>")
    act_s = act.sort_values("index_mean", ascending=False)
    act_tbl = (f"<div class='fig2'><div><h3>Activities with the highest PCA index</h3>{table(act_s.head(8), ['WorkActivity', 'index_mean', 'PV', 'DA', 'TK', 'AG'], ['Work activity', 'Index', 'PV', 'DA', 'TK', 'AG'], {c: '{:.2f}' for c in ['index_mean', 'PV', 'DA', 'TK', 'AG']})}</div>"
               f"<div><h3>Activities with the lowest PCA index</h3>{table(act_s.tail(8).iloc[::-1], ['WorkActivity', 'index_mean', 'PV', 'DA', 'TK', 'AG'], ['Work activity', 'Index', 'PV', 'DA', 'TK', 'AG'], {c: '{:.2f}' for c in ['index_mean', 'PV', 'DA', 'TK', 'AG']})}</div></div>")

    # ---------------- summary stats table
    rows = [
        desc_row(f"Posting (N = scored postings)", sc["AITE"]),
        desc_row("Occupation, all SOCs (static: IM x LV over all 41 activities)", occ["AITE_occ"]),
        desc_row(f"Occupation, observed (>= {MIN_OCC_POSTINGS} postings): mean posting AITE", occ_r["AITE_posting_mean"]),
        desc_row(f"Industry (>= {MIN_IND_FIRMS} firms): firm average", ind_r["AITE_mean_firm_avg"]),
        desc_row("GICS sector: firm average", sec["AITE_mean_firm_avg"]),
        desc_row(f"Firm (>= {MIN_FIRM_POSTINGS} scored postings)", firm_r["AITE_mean"]),
    ]
    rows_eq = [
        desc_row("Posting", sc["AITE_eq"]),
        desc_row("Occupation, all SOCs", occ["AITE_occ_eq"]),
        desc_row("Firm", firm_r["AITE_eq_mean"]),
    ]
    stat_tbl = table(pd.DataFrame([r for r in rows if r]), ["Level", "N", "Mean", "SD", "Min", "P25", "Median", "P75", "Max"],
                     fmt={"N": "int"}, cls="stats")
    stat_tbl_eq = table(pd.DataFrame([r for r in rows_eq if r]), ["Level", "N", "Mean", "SD", "Min", "P25", "Median", "P75", "Max"], cls="stats")

    # ---------------- coverage tables
    lm = cov["posting_load_stats"]
    cov_rows = [
        ("S&P 500 firms in config", f"{cov['sp500_firms_in_config']:,}"),
        ("Firms with usable postings", f"{cov['firms_with_postings']:,}"),
        ("Firms missing", f"{cov['firms_missing']:,}"),
        ("Postings (after de-duplication by Job_id)", f"{cov['postings_total']:,}"),
        ("Unique descriptions", f"{cov['unique_descriptions']:,}"),
        ("Postings matched to a SOC occupation", f"{cov['postings_matched_to_soc']:,} ({cov['postings_matched_to_soc'] / cov['postings_total']:.1%})"),
        ("Postings with an AITE score", f"{cov['postings_scored']:,} ({cov['postings_scored'] / cov['postings_total']:.1%})"),
        ("Industries / GICS sectors covered", f"{cov['industries_covered']} / {cov['gics_sectors_covered']}"),
        ("Median / mean postings per firm", f"{firm['n_postings'].median():.0f} / {firm['n_postings'].mean():.0f}"),
        ("Firms with >= 30 scored postings (used for rankings)", f"{len(firm_r):,}"),
        ("Raw rows read / after de-duplication", f"{lm['rows_raw']:,} / {lm['rows_after_dedup']:,}"),
        ("Titles recovered from description / rows dropped (no text)", f"{lm['titles_recovered_from_description']:,} / {lm['rows_dropped_no_text']:,}"),
    ]
    if "reviews" in cov:
        cov_rows += [("Reviews read (job title column only)", f"{cov['reviews']['reviews_total']:,} from {cov['reviews']['firms_with_reviews']} firms"),
                     ("Reviews matched to a SOC occupation", f"{cov['reviews']['reviews_with_soc']:,}")]
    cov_tbl = "<table class='kv'>" + "".join(f"<tr><th>{esc(a)}</th><td>{esc(b)}</td></tr>" for a, b in cov_rows) + "</table>"

    match_by_sector = post.assign(matched=post["soc"].notna()).groupby("gics_sector")["matched"].mean().sort_values()
    miss_tbl = table(miss, ["ticker", "name", "industry", "reason"], ["Ticker", "Firm", "Industry", "Reason"]) if len(miss) else "<p>None.</p>"

    # ---------------- hand-check
    if judged is not None and len(judged):
        acc = judged[judged["accepted"]]
        n_acc = len(acc)

        def wsh(df, j):
            return df.loc[df["judgment"] == j, "weight"].sum() / df["weight"].sum()
        hc_summary = (f"<div class='kpis'><div><b>{wsh(acc, 'correct'):.0%}</b><span>of accepted matches judged correct</span></div>"
                      f"<div><b>{wsh(acc, 'plausible'):.0%}</b><span>plausible (right occupation family, not the best O*NET fit)</span></div>"
                      f"<div><b>{wsh(acc, 'wrong'):.0%}</b><span>wrong</span></div></div>"
                      f"<p class='note'>Based on {n_acc} accepted matches out of {len(judged)} sampled (title-match score &ge; {thr_accept}). "
                      f"Percentages are weighted by stratum size, because the sample over-represents the top and bottom quartiles. The sample is small, so each figure is uncertain by roughly &plusmn;10 points.</p>")
        rej = judged[~judged["accepted"]]
        if len(rej):
            missed = rej.loc[rej["judgment"].isin(["correct", "plausible"]), "weight"].sum() / rej["weight"].sum()
            hc_summary += f"<p class='note'>Of the {len(rej)} sampled postings the threshold rejected, {missed:.0%} (weighted) had a correct or plausible best candidate, i.e. were matches we lost.</p>"
        cols_j = ["ticker", "Title_raw", "soc_candidate_title", "match_score", "judgment", "note"]
        hdr = ["Firm", "Posting title", "Matched O*NET occupation", "Title sim.", "Judgment", "Comment"]
        good = judged[(judged["judgment"] == "correct") & judged["accepted"]].head(12)
        bad = judged[(judged["judgment"] == "wrong") & judged["accepted"]].head(14)
        near = judged[(judged["judgment"] == "plausible") & judged["accepted"]].head(8)
        missed_tbl = judged[(~judged["accepted"]) & (judged["judgment"].isin(["correct", "plausible"]))].head(8)
        hc_html = (hc_summary + "<h3>Successful matches</h3>" + table(good, cols_j, hdr, {"match_score": "{:.2f}"}) +
                   "<h3>Plausible but imperfect</h3>" + table(near, cols_j, hdr, {"match_score": "{:.2f}"}) +
                   "<h3>Unsuccessful matches (accepted but wrong)</h3>" + table(bad, cols_j, hdr, {"match_score": "{:.2f}"}) +
                   "<h3>Missed matches (rejected by the threshold, but the best candidate was right)</h3>" + table(missed_tbl, cols_j, hdr, {"match_score": "{:.2f}"}))
    else:
        hc_html = "<p class='note'>hand_check_judged.csv not found: run the hand-check step first.</p>"

    # ---------------- robustness of firm-level AITE
    rob_rows = []

    def add_rob(label, x, y, extra=""):
        r = corr_pair(x, y)
        rob_rows.append({"Variant compared with the main firm score": label, "Pearson": r[0], "Spearman": r[1], "Firms": r[2], "Note": extra})

    a10 = sc[sc["n_activities"] >= 10].groupby("ticker")["AITE"].agg(m10="mean", n10="size").reset_index()
    mm = firm_r[["ticker", "AITE_mean"]].merge(a10, on="ticker")
    mm = mm[mm["n10"] >= MIN_FIRM_POSTINGS]
    short_share = (sc["n_activities"] < 10).mean()
    add_rob("Only postings with at least 10 detected work activities", mm["AITE_mean"], mm["m10"],
            f"{short_share:.0%} of scored postings have fewer than 10 detected activities")
    add_rob("Occupation-inherited score (each posting gets its occupation's static AITE)", firm_r["AITE_mean"], firm_r["AITE_occ_mean"],
            "removes all posting-text variation")
    add_rob("Equal-weight taxonomy index instead of PCA", firm_r["AITE_mean"], firm_r["AITE_eq_mean"], "")
    cdir = Path(args.compare_dir)
    thr_txt = ""
    if (cdir / "firm_level_aite.csv").exists() and (cdir / "coverage_summary.json").exists():
        f2 = pd.read_csv(cdir / "firm_level_aite.csv")
        c2 = json.loads((cdir / "coverage_summary.json").read_text())
        m2 = firm[["ticker", "AITE_mean", "n_scored"]].merge(f2[["ticker", "AITE_mean", "n_scored"]], on="ticker", suffixes=("_main", "_alt"))
        m2 = m2[(m2["n_scored_main"] >= MIN_FIRM_POSTINGS) & (m2["n_scored_alt"] >= MIN_FIRM_POSTINGS)]
        add_rob(f"Looser title-match threshold ({c2['params']['accept']} instead of {thr_accept})", m2["AITE_mean_main"], m2["AITE_mean_alt"],
                f"matches {c2['postings_scored'] / c2['postings_total']:.0%} of postings instead of {cov['postings_scored'] / cov['postings_total']:.0%}, with a higher hand-checked error rate")
    robust_html = ("<h3>Robustness of firm-level AITE</h3><p>Correlation of the main firm score with alternative constructions "
                   f"(firms with at least {MIN_FIRM_POSTINGS} scored postings):</p>" +
                   table(pd.DataFrame(rob_rows), ["Variant compared with the main firm score", "Pearson", "Spearman", "Firms", "Note"],
                         fmt={"Firms": "int", "Pearson": "{:.3f}", "Spearman": "{:.3f}"}))

    # ---------------- PCA
    pca_tbl = table(pd.DataFrame({"Dimension": ["PV: performance variance", "DA: data abundance", "TK: tacit knowledge (2 = minimal)", "AG: algorithmic efficiency gap (2 = minimal)"],
                                  "PC1 loading": [pca["loadings_pc1"][k] for k in ["PV", "DA", "TK", "AG"]],
                                  "Mean score (0-2)": [pca["score_means"][k] for k in ["PV", "DA", "TK", "AG"]]}),
                    ["Dimension", "PC1 loading", "Mean score (0-2)"], fmt={"PC1 loading": "{:+.3f}", "Mean score (0-2)": "{:.2f}"})
    params = cov["params"]

    css = """
:root{--blue:#2563eb;--blue-light:#eff6ff;--gray:#6b7280;--border:#e5e7eb}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',system-ui,sans-serif;background:#f8fafc;color:#1e293b;line-height:1.6}
.wrapper{max-width:1200px;margin:0 auto;padding:2rem 1.25rem}
header{background:linear-gradient(135deg,#1e3a5f 0%,#2563eb 100%);color:#fff;padding:2.2rem 2rem;border-radius:12px;margin-bottom:1.5rem}
header h1{font-size:1.75rem;margin-bottom:.3rem} header p{opacity:.9;font-size:.95rem}
.badge{display:inline-block;background:rgba(255,255,255,.2);padding:.2rem .7rem;border-radius:20px;font-size:.8rem;margin:.6rem .4rem 0 0}
nav{background:#fff;border:1px solid var(--border);border-radius:10px;padding:.7rem 1rem;margin-bottom:1.5rem;font-size:.85rem}
nav a{color:var(--blue);text-decoration:none;margin-right:1rem;white-space:nowrap}
section{background:#fff;border:1px solid var(--border);border-radius:10px;padding:1.4rem;margin-bottom:1.4rem;box-shadow:0 1px 4px rgba(0,0,0,.06)}
h2{font-size:1.1rem;color:var(--blue);border-bottom:2px solid var(--blue-light);padding-bottom:.45rem;margin-bottom:1rem}
h3{font-size:.95rem;color:#374151;margin:1rem 0 .4rem}
p{margin:.4rem 0} ol,ul{margin:.4rem 0 .4rem 1.4rem;font-size:.92rem} li{margin:.25rem 0}
.info{background:var(--blue-light);border-left:4px solid var(--blue);padding:.6rem 1rem;border-radius:4px;font-size:.85rem;margin:.8rem 0;color:#1e40af}
.warn{background:#fffbeb;border-left:4px solid #d97706;padding:.6rem 1rem;border-radius:4px;font-size:.85rem;margin:.8rem 0;color:#92400e}
.note{font-size:.82rem;color:var(--gray)}
.formula{background:#1e293b;color:#e2e8f0;padding:.7rem 1rem;border-radius:6px;font-family:Consolas,monospace;font-size:.82rem;margin:.6rem 0;white-space:pre-wrap;overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:.8rem;margin-top:.4rem}
th{background:#f1f5f9;color:#374151;font-weight:600;padding:.45rem .6rem;text-align:left;border:1px solid var(--border)}
td{padding:.35rem .6rem;border:1px solid var(--border);vertical-align:top} td.num{text-align:right;font-variant-numeric:tabular-nums}
tr:nth-child(even) td{background:#f9fafb} .scroll{overflow-x:auto}
table.kv th{width:46%;background:#f8fafc;font-weight:500} table.stats td.num{white-space:nowrap}
figure{margin:.8rem 0;text-align:center} figure img{max-width:100%;border:1px solid var(--border);border-radius:8px}
figcaption{font-size:.8rem;color:var(--gray);margin-top:.25rem}
.fig2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:1rem;align-items:start}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:.8rem;margin:.8rem 0}
.kpis div{background:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:.7rem .9rem}
.kpis b{display:block;font-size:1.5rem;color:var(--blue);line-height:1.2} .kpis span{font-size:.78rem;color:var(--gray)}
.flow{display:flex;flex-wrap:wrap;gap:.5rem;align-items:stretch;margin:.8rem 0}
.flow div{flex:1 1 150px;background:#f8fafc;border:1px solid var(--border);border-top:3px solid var(--blue);border-radius:6px;padding:.5rem .7rem;font-size:.8rem}
.flow b{display:block;color:var(--blue);font-size:.78rem}
details{margin:.6rem 0} summary{cursor:pointer;color:var(--blue);font-size:.88rem}
footer{text-align:center;color:var(--gray);font-size:.8rem;margin-top:1.5rem;padding-top:1rem;border-top:1px solid var(--border)}
"""

    body = f"""
<header>
  <h1>AITE Report: AI Task Exposure from S&amp;P 500 Job Postings</h1>
  <p>Firm-level AI Task Exposure built by matching job-posting text to O*NET work activities and SOC occupations. Descriptive and validation results only; no regressions.</p>
  <span class="badge">{cov['firms_with_postings']} firms</span><span class="badge">{cov['postings_total']:,} postings</span>
  <span class="badge">{cov['postings_scored']:,} scored</span>
  
</header>
<nav><a href="#summary">Summary</a><a href="#coverage">1. Coverage</a><a href="#method">2. Matching</a><a href="#handcheck">3. Hand-checks</a><a href="#stats">4. Summary statistics</a><a href="#aioe">5. AIOE</a><a href="#reviews">6. Reviews</a><a href="#rankings">7. Rankings</a><a href="#limits">8. Limitations</a></nav>

<section id="summary"><h2>Summary</h2>
<div class="kpis">
 <div><b>{cov['firms_with_postings']}</b><span>of {cov['sp500_firms_in_config']} S&amp;P 500 firms have postings ({cov['firms_missing']} missing)</span></div>
 <div><b>{cov['postings_scored']:,}</b><span>postings scored ({cov['postings_scored'] / cov['postings_total']:.0%} of {cov['postings_total']:,})</span></div>
 <div><b>{r_o[0]:.2f}</b><span>occupation-level correlation of AITE with AIOE</span></div>
 <div><b>{r_f[0]:.2f}</b><span>firm-level correlation of AITE with AIOE-implied exposure</span></div>
</div>
{interp.get('summary', '')}
</section>

<section id="coverage"><h2>1. Sample coverage</h2>
<div class="fig2"><div>{cov_tbl}</div><div>{figs['cov_sector']}</div></div>
<div class="fig2">{figs['cov_firm']}</div>
<div class="warn"><b>Snapshot, not a panel.</b> All postings come from a single collection period. Postings carry no posting date, so
the data cannot support cross-year plots; the measure describes current hiring demand. A firm-year version needs historical postings.</div>
<h3>Missing firms ({len(miss)})</h3>
<details><summary>Show the {len(miss)} S&amp;P 500 firms without usable postings</summary>{miss_tbl}</details>
<h3>Share of postings matched to a SOC occupation, by sector</h3>
{table(match_by_sector.reset_index().rename(columns={'gics_sector': 'Sector', 'matched': 'Matched share'}), ['Sector', 'Matched share'], fmt={'Matched share': '{:.1%}'})}
</section>

<section id="method"><h2>2. Matching procedure: postings to O*NET and SOC</h2>
<div class="flow">
 <div><b>1. Task phrases</b>Verb-object pairs and noun chunks are extracted from each description with spaCy. EEO, benefit, pay and application boilerplate is removed.</div>
 <div><b>2. O*NET work activities</b>Each frequent phrase ({cov['phrases']['vocab']:,}) is embedded (all-mpnet-base-v2) and assigned to the closest of the 41 O*NET Generalized Work Activities (name plus O*NET definition), if cosine &ge; {params['act_thresh']}. {cov['phrases']['share_mapped_to_activity']:.0%} of phrases map.</div>
 <div><b>3. SOC occupation</b>The posting title is compared with each occupation's O*NET titles (official + alternate + reported). Among occupations near the best title match, O*NET task statements and the IM&times;LV activity profile break ties.</div>
 <div><b>4. Weights and taxonomy</b>For the (SOC, activity) pair: O*NET importance (IM) and level (LV), and the PCA taxonomy index of the LLM scores PV, DA, TK, AG.</div>
 <div><b>5. AITE</b>Weighted average of the index over the posting's activities, weights IM&times;LV. Aggregated to occupation, industry and firm.</div>
</div>
<h3>Formula</h3>
<div class="formula">AITE(posting p) = sum over activities a in p [ IM(s,a) x LV(s,a) x Index(s,a) ]  /  sum over activities a in p [ IM(s,a) x LV(s,a) ]
   s = SOC occupation matched to p;  a = O*NET work activities found in p's task phrases
AITE(occupation s) = the same weighted average over all 41 activities of s (static, independent of any posting)
AITE(firm f) = mean of AITE(p) over the scored postings of f</div>
<p>The weighted-average form (dividing by the sum of weights) follows Felten, Raj and Seamans (2021), so occupations do not score high merely because they carry large weights.</p>
<h3>Taxonomy index (PCA of PV, DA, TK, AG)</h3>
<p>Each (SOC, work activity) pair was scored 0, 1 or 2 on the four dimensions by an LLM using the rubric in Prompt.docx (2 = most automatable). The four scores are standardised and reduced by PCA;
the first component ({pca['explained_variance_ratio'][0]:.0%} of variance) is min-max scaled to [0, 1] (higher = more exposed).</p>
{pca_tbl}
<div class="warn"><b>Sign check.</b> TK loads with the opposite sign of PV, DA and AG on PC1 (PV and TK are correlated at about -0.65 in the scores), so PC1 is not a pure &quot;automatability&quot; axis: it also rewards activities with high performance variance and high data abundance and, partly, a need for tacit knowledge.
The activities it ranks highest are judgment-heavy (making decisions, developing strategies, coaching), while routine information-processing activities rank in the middle.
The equal-weight index (mean of the four scores, each coded 2 = most automatable) is reported as a sensitivity check in section 4; it correlates {r_idx_occ[0]:.2f} with the PCA version across occupations and ranks clerical occupations highest.</div>
{act_tbl}
<h3>Parameters used</h3>
<p class="note">Activity-match threshold {params['act_thresh']}; title-match acceptance: best title cosine &ge; {params['accept']}; candidate occupations within {params['title_delta']} of the best title score; ambiguous alternate titles (listed under more than 3 occupations) and residual &quot;All Other&quot; and military occupations excluded; hubness correction {params['hub_gamma']};
phrases kept if in &ge; {params['min_phrase_freq']} postings. O*NET titles, task statements and activity definitions: O*NET 31.0. IM/LV weights and the LLM taxonomy scores use the earlier O*NET release used in the REIT project (774 SOC occupations).</p>
</section>

<section id="handcheck"><h2>3. Hand-checked matches</h2>
<p>A stratified sample of unique posting titles (top quartile, middle half and bottom quartile of title-match score) was read against the O*NET occupation it received.
&quot;Correct&quot; means the occupation is the natural O*NET classification; &quot;plausible&quot; means the right occupation family but not the best fit; &quot;wrong&quot; means a different kind of work.</p>
{hc_html}
</section>

<section id="stats"><h2>4. Summary statistics of AITE</h2>
<p>AITE is on a [0, 1] scale (higher = more exposed). Occupation, industry and firm rows are restricted to units with enough postings to be meaningful (thresholds in the row labels).</p>
{stat_tbl}
<div class="fig2">{figs['dist_post']}{figs['dist_firm']}</div>
<div class="fig2">{figs['by_group']}{figs['by_sector']}</div>
<h3>Sensitivity: equal-weight taxonomy index instead of PCA</h3>
{stat_tbl_eq}
{robust_html}
<div class="info">The PCA and equal-weight versions correlate {r_idx_occ[0]:.2f} across occupations and {r_idx_firm[0]:.2f} across firms. The sector ordering is nearly identical (Spearman {sec_sp:.2f}), and the top quartile of firms shares {top_overlap:.0%} of its members between the two indices (bottom quartile: {bot_overlap:.0%}).
Broad rankings therefore hold up, but individual firm ranks can move a lot, and the occupations at the extremes differ (below).</div>
{occ_eq_tbl}
</section>

<section id="aioe"><h2>5. Comparison with AIOE (Felten, Raj &amp; Seamans)</h2>
<p>AIOE is built from AI-progress benchmarks and Mechanical Turk ability judgments; AITE is built from a task-property taxonomy. If AITE captures related but not identical exposure, the two should correlate positively without being identical.</p>
{table(pd.DataFrame([
    {'Comparison': 'Occupation level (all SOC occupations), PCA index vs AIOE', 'Pearson': r_o[0], 'Spearman': r_o[1], 'N': r_o[2]},
    {'Comparison': 'Occupation level, PCA index vs Language-Modeling AIOE', 'Pearson': r_o_lm[0], 'Spearman': r_o_lm[1], 'N': r_o_lm[2]},
    {'Comparison': 'Occupation level, equal-weight index vs AIOE', 'Pearson': r_o_eq[0], 'Spearman': r_o_eq[1], 'N': r_o_eq[2]},
    {'Comparison': 'Occupation level, equal-weight index vs Language-Modeling AIOE', 'Pearson': r_o_eq_lm[0], 'Spearman': r_o_eq_lm[1], 'N': r_o_eq_lm[2]},
    {'Comparison': 'Posting level (AITE vs AIOE of the matched occupation)', 'Pearson': r_p[0], 'Spearman': r_p[1], 'N': r_p[2]},
    {'Comparison': 'Posting level, equal-weight index', 'Pearson': r_p_eq[0], 'Spearman': r_p_eq[1], 'N': r_p_eq[2]},
    {'Comparison': f'Firm level (>= {MIN_FIRM_POSTINGS} scored postings), PCA index', 'Pearson': r_f[0], 'Spearman': r_f[1], 'N': r_f[2]},
    {'Comparison': 'Firm level, PCA index vs Language-Modeling AIOE', 'Pearson': r_f_lm[0], 'Spearman': r_f_lm[1], 'N': r_f_lm[2]},
    {'Comparison': 'Firm level, equal-weight index', 'Pearson': r_f_eq[0], 'Spearman': r_f_eq[1], 'N': r_f_eq[2]},
]), ['Comparison', 'Pearson', 'Spearman', 'N'], fmt={'N': 'int', 'Pearson': '{:.3f}', 'Spearman': '{:.3f}'})}
<div class="fig2">{figs['sc_occ']}{figs['sc_firm']}</div>
<h3>Where the two measures disagree</h3>
<p>Both measures are converted to percentile ranks over the same occupations. Mean rank of the occupations in current postings: AITE {mix_aite:.3f} vs AIOE {mix_aioe:.3f}.</p>
{figs['shift']}
<div class="warn"><b>Reading the comparison.</b> AITE and AIOE are on different scales and built from different constructs, so only ranks (not levels) can be compared. A difference in rank cannot be attributed to the measures being built in different years:
AIOE's construction (O*NET 24.3, EFF data to 2020) and AITE's (current postings, a task taxonomy) differ in construct as well as in date.
{interp.get('validation_aioe', '')}</div>
</section>

{ver_html}

<section id="rankings"><h2>7. Preliminary rankings</h2>
<h3>Firms (at least {MIN_FIRM_POSTINGS} scored postings)</h3>
{firm_rank}
<h3>Industries (at least {MIN_IND_FIRMS} firms)</h3>
{ind_rank}
<h3>Occupations (at least {MIN_OCC_POSTINGS} scored postings)</h3>
{occ_rank}
<div class="info">{interp.get('ranking', 'See the interpretation in the accompanying email.')}</div>
</section>

<section id="limits"><h2>8. Limitations</h2>
<ul>
<li><b>Hiring demand, not the workforce.</b> Postings describe roles a firm is currently filling, which over-represents turnover-heavy and growing jobs and can differ from its existing employees. The review check in section 6 is a partial guard, not a fix.</li>
<li><b>Single snapshot.</b> All postings come from one collection period; there is no time dimension, so no cross-year plots and no firm-year panel.</li>
<li><b>Matching error.</b> Hand-checked accepted matches were {('about %.0f%%' % (100 * wrong_share)) if wrong_share is not None else 'not yet measured'} wrong (weighted, small sample), and title-based matching leaves postings unmatched ({1 - cov['postings_matched_to_soc'] / cov['postings_total']:.0%}), concentrated in technical and company-specific titles; firm scores are therefore based on the matched subset.</li>
<li><b>Missing firms and uneven coverage.</b> {cov['firms_missing']} firms have no postings, and postings per firm range from {int(firm['n_postings'].min())} to {int(firm['n_postings'].max()):,}; firm scores are ranked only when at least {MIN_FIRM_POSTINGS} postings are scored.</li>
<li><b>Occupation-level weights.</b> IM, LV and taxonomy scores are properties of occupation-activity pairs and do not vary by firm; within-occupation variation in AITE comes only from which activities each posting mentions.</li>
<li><b>Taxonomy index.</b> The PCA composite is not a pure automatability axis (see the sign check in section 2). The LLM scores were produced once per activity and occupation and have not been validated against human raters.</li>
<li><b>Boilerplate and text noise.</b> Postings include company boilerplate; phrase-to-activity matching (cosine to activity definitions) is noisy for short phrases.</li>
<li><b>Sector mapping.</b> The 11 GICS sectors were mapped from the 127 industry labels by hand.</li>
</ul>{interp.get('limitations_extra', '')}
<p class="note">No regressions are reported. Any link between AITE and firm fundamentals (Tobin's Q, operating efficiency) is a later, exploratory step that requires a firm-year panel and a completed novelty check of the literature.</p>
</section>
<footer>AITE, S&amp;P 500 job postings. Descriptive and validation report.</footer>
"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                   f"<title>AITE Report - S&P 500</title><style>{css}</style></head><body><div class='wrapper'>{body}</div></body></html>", encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
