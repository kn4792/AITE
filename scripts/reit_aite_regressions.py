"""
AITE vs CPI on REITs
====================
Runs the posting-based AITE through the two Capstone REIT regression designs and
compares it with the review-based CPI on the same REITs, the same firm-quarters
(firm-years), the same controls and the same fixed effects.

  DepVar_it = b1*X_i + b2*(X_i x Post_t) + Controls_it + FE + e_it

  X = AITE  posting-based AI Task Exposure, firm mean, equal-weight index
            (frozen S&P 500 run, title-match acceptance 0.80); PCA index as a check
      CPI   review-based Combined Potential Index from the Capstone REIT study
            (AIOE x review-based task index; Glassdoor review job titles -> SOC)

Designs (both from Capstone/reit-sentiment-analysis):
  Q  quarterly panel  firm_quarter_activity.csv  (scripts/quarterly_regressions.py, Mar 2026)
     Post = 2022Q4 onward; outcomes OER (SG&A / revenue in this panel), FFO/Assets, Tobin's Q
  A  annual panel     firm_year_panel.csv        (scripts/regressions.py, DSCI-781 report)
     Post = FY2023 onward; outcomes OER ((revenue - OIBDP) / revenue), FFO/Assets, Tobin's Q
  Fixed effects: property type + year (+ quarter), the Capstone design, or firm + year
  (+ quarter), which identifies only X x Post and absorbs Age. Controls: Leverage, Age,
  ln(assets), asset growth. SEs clustered by ticker; with about 20 REITs, p-values also come
  from a wild cluster bootstrap (restricted, Webb weights, 999 draws).

Sample: REITs that have both measures. Main: at least 10 scored postings (the rule used in
the S&P 500 regressions). Check: all 28 REITs. Exposures are standardized across the
sample's REITs (annual CPI, which varies by year, across its firm-years).

Outputs:
  data/processed/reit_panel/reit_aite_cpi_results.csv
  data/processed/reit_panel/reit_measures.csv
  reports/reit_aite_vs_cpi_tables.txt
  reports/reit_aite_regression_report.html
  reports/reit_aite_regression_tables.tex
  reports/figures_reit_regression/R1-R4 PNGs
"""

import os
import warnings
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CAP_DIR = os.path.join(PROJECT_ROOT, "Capstone", "reit-sentiment-analysis", "data", "processed")
Q_PATH = os.path.join(CAP_DIR, "firm_quarter_activity.csv")
A_PATH = os.path.join(CAP_DIR, "firm_year_panel.csv")
AITE_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "sp500_aite", "firm_level_aite.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "reit_panel")
REPORT_DIR = os.path.join(PROJECT_ROOT, "reports")
FIG_SUB = "figures_reit_regression"
FIG_DIR = os.path.join(REPORT_DIR, FIG_SUB)
for d_ in (OUT_DIR, FIG_DIR):
    os.makedirs(d_, exist_ok=True)

MIN_SCORED = 10
B_BOOT = 999
SEED = 20261118
EXCLUDE = {"CEG"}                       # Constellation Brands contamination (not a REIT anyway)

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.titlesize": 12.5,
    "axes.labelsize": 11, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
})
CPI_COL, AITE_COL, PCA_COL, GRAY = "#6b7280", "#2563eb", "#93c5fd", "#9ca3af"

DEP = ["OER", "FFOA", "TobinQ"]
DEP_LABEL = {"Q": {"OER": "OER (SG&A / revenue)", "FFOA": "FFO / Assets", "TobinQ": "Tobin's Q"},
             "A": {"OER": "OER ((revenue - OIBDP) / revenue)", "FFOA": "FFO / Assets", "TobinQ": "Tobin's Q"}}
SHORT = {"OER": "OER", "FFOA": "FFO/Assets", "TobinQ": "Tobin's Q"}
CONTROLS = ["Leverage", "Age", "ln_at", "AssetGrowth"]
DESIGNS = [("Q", "prop"), ("Q", "firm"), ("A", "prop"), ("A", "firm")]
DESIGN_LABEL = {("Q", "prop"): "Quarterly, property type + year + quarter FE",
                ("Q", "firm"): "Quarterly, firm + year + quarter FE",
                ("A", "prop"): "Annual, property type + year FE",
                ("A", "firm"): "Annual, firm + year FE"}
DESIGN_SHORT = {("Q", "prop"): "Q-type", ("Q", "firm"): "Q-firm", ("A", "prop"): "A-type", ("A", "firm"): "A-firm"}
SPECS = {
    "cpi_orig": ("CPI as specified in Capstone (CPI + its two parts)", ["CPI", "CPI_Post", "PART_TASK", "PART_AIOE"]),
    "cpi": ("CPI alone", ["CPI", "CPI_Post"]),
    "aite": ("AITE (posting-based, equal-weight)", ["AITE", "AITE_Post"]),
    "aite_pca": ("AITE (posting-based, PCA index)", ["AITEP", "AITEP_Post"]),
    "horse": ("Horse race: CPI and AITE together", ["CPI", "CPI_Post", "AITE", "AITE_Post"]),
}
BOOT_SPECS = {"cpi", "aite", "aite_pca", "horse"}


def stars(p):
    return "" if p is None or np.isnan(p) else "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def cell_class(p):
    return "" if p is None or np.isnan(p) else "sig3" if p < 0.01 else "sig2" if p < 0.05 else "sig1" if p < 0.10 else ""


# ================================================================
# Data
# ================================================================
aite_all = pd.read_csv(AITE_PATH)
reit_aite = aite_all[(aite_all["gics_sector"] == "Real Estate") & aite_all["industry"].str.contains("REIT", na=False)
                     & ~aite_all["ticker"].isin(EXCLUDE)].copy()
reit_aite = reit_aite.rename(columns={"AITE_eq_mean": "AITE_raw", "AITE_mean": "AITEP_raw",
                                      "LM_AIOE_mean": "LMAIOE_raw", "industry": "gics_subindustry"})
keep_a = ["ticker", "name", "gics_subindustry", "AITE_raw", "AITEP_raw", "LMAIOE_raw", "n_scored", "n_postings"]

q_raw = pd.read_csv(Q_PATH, low_memory=False)
q_raw = q_raw.rename(columns={"AITE": "TASK_REV", "AIOE": "AIOE_REV", "CPI": "CPI_raw"})
a_raw = pd.read_csv(A_PATH, low_memory=False)
a_raw = a_raw.rename(columns={"API": "TASK_REV", "AIOE": "AIOE_REV", "CPI": "CPI_raw"})
a_raw = a_raw[[c for c in a_raw.columns if not c.startswith(("PropFE", "YearFE"))]]

q_firm_cpi = q_raw.groupby("ticker")[["CPI_raw", "TASK_REV", "AIOE_REV"]].first()
both = sorted(set(reit_aite["ticker"]) & set(q_firm_cpi.dropna().index) & set(a_raw["ticker"]))
not_reit = sorted(set(aite_all.loc[aite_all["gics_sector"] == "Real Estate", "ticker"]) - set(reit_aite["ticker"]))
no_cpi = sorted(set(reit_aite["ticker"]) - set(both))
measures = (reit_aite[reit_aite["ticker"].isin(both)][keep_a]
            .merge(q_firm_cpi.reset_index().rename(columns={"CPI_raw": "CPIq_raw", "TASK_REV": "TASKq_raw",
                                                            "AIOE_REV": "AIOEq_raw"}), on="ticker", how="left"))
ptype = q_raw.groupby("ticker")["property_type"].agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
measures["property_type"] = measures["ticker"].map(ptype)
measures["main"] = measures["n_scored"] >= MIN_SCORED
SAMPLES = {"main": sorted(measures.loc[measures["main"], "ticker"]), "all": sorted(measures["ticker"])}
SAMPLE_LABEL = {"main": f"REITs with at least {MIN_SCORED} scored postings", "all": "All REITs with both measures"}

print("=" * 72)
print("AITE vs CPI on REITs")
print("=" * 72)
print(f"REITs with AITE: {len(reit_aite)} | with CPI too: {len(both)} | main (>= {MIN_SCORED} scored): {len(SAMPLES['main'])}")
print(f"  not REITs (dropped): {not_reit} | no CPI: {no_cpi}")
print(f"  dropped for < {MIN_SCORED} scored postings: {sorted(set(SAMPLES['all']) - set(SAMPLES['main']))}")


NO_AGE = sorted(t for t in SAMPLES["all"] if q_raw.loc[q_raw["ticker"] == t, "Age"].notna().sum() == 0)
print(f"  no IPO date in Compustat (Age missing): {NO_AGE}")


def zscore_firm(df, col_raw, firms):
    """Standardize a firm-level measure across the sample's firms (one value per firm)."""
    f = df.groupby("ticker")[col_raw].first().reindex(firms)
    return (df[col_raw] - f.mean()) / f.std()


def build_panel(kind, sample):
    firms = SAMPLES[sample]
    m = measures[measures["ticker"].isin(firms)]
    if kind == "Q":
        d = q_raw[q_raw["ticker"].isin(firms)].copy()
        d = d.merge(m[["ticker", "AITE_raw", "AITEP_raw", "LMAIOE_raw"]], on="ticker", how="left")
        d["CPI"] = zscore_firm(d, "CPI_raw", firms)
        d["PART_TASK"] = zscore_firm(d, "TASK_REV", firms)
        d["PART_AIOE"] = zscore_firm(d, "AIOE_REV", firms)
        d["period"] = d["year"].astype(int).astype(str) + "Q" + d["quarter"].astype(int).astype(str)
    else:
        d = a_raw[a_raw["ticker"].isin(firms)].copy()
        d = d.merge(m[["ticker", "AITE_raw", "AITEP_raw", "LMAIOE_raw"]], on="ticker", how="left")
        for raw, new in (("CPI_raw", "CPI"), ("TASK_REV", "PART_TASK"), ("AIOE_REV", "PART_AIOE")):
            s = d[raw]
            d[new] = (s - s.mean()) / s.std()        # firm-year measure: standardize across firm-years
    d["AITE"] = zscore_firm(d, "AITE_raw", firms)
    d["AITEP"] = zscore_firm(d, "AITEP_raw", firms)
    for x in ("CPI", "AITE", "AITEP"):
        d[f"{x}_Post"] = d[x] * d["Post"]
    return d


PANELS = {(k, s): build_panel(k, s) for k in ("Q", "A") for s in SAMPLES}


# ================================================================
# Estimation
# ================================================================

def fe_terms(kind, fe):
    unit = "C(property_type)" if fe == "prop" else "C(ticker)"
    terms = [unit, "C(year)"]
    if kind == "Q":
        terms.append("C(quarter)")
    return terms


def time_invariant(d, col):
    return d.groupby("ticker")[col].std().fillna(0).max() < 1e-9


def wild_boot(sub, formula, term, groups, B=B_BOOT, seed=SEED):
    """Restricted wild cluster bootstrap (WCR) p-value for H0: coefficient on `term` = 0, Webb weights."""
    y, X = patsy.dmatrices(formula, sub, return_type="dataframe")
    y = y.values.ravel()
    names = list(X.columns)
    k = names.index(term)
    Xv = X.values
    Xr = np.delete(Xv, k, axis=1)
    br = np.linalg.pinv(Xr) @ y
    fit_r = Xr @ br
    u_r = y - fit_r
    A = np.linalg.pinv(Xv)                     # k x n
    a_k = A[k]
    g = pd.factorize(groups)[0]
    G = g.max() + 1
    onehot = np.zeros((G, len(y)))
    onehot[g, np.arange(len(y))] = 1.0

    def tstats(Y):                             # Y: n x B
        Bh = A @ Y
        E = Y - Xv @ Bh
        S = onehot @ (a_k[:, None] * E)        # G x B cluster score sums for coefficient k
        return Bh[k] / np.sqrt((S ** 2).sum(axis=0))

    t_obs = tstats(y[:, None])[0]
    rng = np.random.default_rng(seed)
    webb = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
    W = webb[rng.integers(0, 6, size=(B, G))]  # B x G
    Ystar = fit_r[:, None] + u_r[:, None] * W[:, g].T
    t_b = tstats(Ystar)
    return float(np.mean(np.abs(t_b) >= np.abs(t_obs)))


def run(kind, fe, sample, dep, spec, boot=True, panel=None):
    d = PANELS[(kind, sample)] if panel is None else panel
    label, terms = SPECS[spec]
    ctrls = CONTROLS if fe == "prop" else [c for c in CONTROLS if c != "Age"]
    terms = [t for t in terms if not (fe == "firm" and time_invariant(d.dropna(subset=[t]), t))]
    extra = ["Post"] if kind == "Q" else []     # annual Post is collinear with year FE
    need = [dep] + terms + ctrls + ["property_type", "year", "ticker"] + (["quarter"] if kind == "Q" else [])
    sub = d.dropna(subset=need).copy()
    rhs = terms + extra + ctrls + fe_terms(kind, fe)
    formula = f"{dep} ~ " + " + ".join(rhs)
    groups = sub["ticker"].values
    res = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]}, use_t=True)
    rows = []
    for t in terms:
        if t not in res.params.index:
            continue
        p_wcb = wild_boot(sub, formula, t, groups) if (boot and spec in BOOT_SPECS) else np.nan
        lo, hi = res.conf_int().loc[t]
        rows.append({"panel": kind, "fe": fe, "sample": sample, "dep": dep, "spec": spec, "term": t,
                     "measure": t.replace("_Post", "").replace("AITEP", "AITE_PCA"),
                     "interaction": t.endswith("_Post"),
                     "b": res.params[t], "se": res.bse[t], "t": res.tvalues[t], "p": res.pvalues[t],
                     "p_wcb": p_wcb, "lo": lo, "hi": hi, "n": int(res.nobs), "firms": sub["ticker"].nunique(),
                     "r2": res.rsquared})
    return rows, res, sub


print("\nRunning regressions...")
ROWS = []
FITS = {}
for kind, fe in DESIGNS:
    for sample in SAMPLES:
        for dep in DEP:
            for spec in SPECS:
                if spec == "cpi_orig" and fe == "firm":
                    continue
                rows, res, sub = run(kind, fe, sample, dep, spec)
                ROWS += rows
                FITS[(kind, fe, sample, dep, spec)] = (res, sub)
    print(f"  done: {DESIGN_LABEL[(kind, fe)]}")

# full Capstone sample, CPI as originally specified, raw units (re-run from the panel files)
FULL = []
for kind in ("Q", "A"):
    d = (q_raw if kind == "Q" else a_raw).copy()
    d["CPI"], d["PART_TASK"], d["PART_AIOE"] = d["CPI_raw"], d["TASK_REV"], d["AIOE_REV"]
    d["CPI_Post"] = d["CPI"] * d["Post"]
    for dep in DEP:
        rows, res, sub = run(kind, "prop", "full", dep, "cpi_orig", boot=False, panel=d)
        FULL += rows
R = pd.DataFrame(ROWS)
RF = pd.DataFrame(FULL)
R.to_csv(os.path.join(OUT_DIR, "reit_aite_cpi_results.csv"), index=False)
RF.to_csv(os.path.join(OUT_DIR, "reit_cpi_full_sample_rerun.csv"), index=False)
measures.to_csv(os.path.join(OUT_DIR, "reit_measures.csv"), index=False)


def get(kind, fe, sample, dep, spec, term):
    r = R[(R.panel == kind) & (R.fe == fe) & (R["sample"] == sample) & (R.dep == dep) & (R.spec == spec) & (R.term == term)]
    return None if r.empty else r.iloc[0]


# ================================================================
# Scoreboard: CPI alone vs AITE, same rows
# ================================================================
SB = []
for sample in SAMPLES:
    for kind, fe in DESIGNS:
        for dep in DEP:
            for inter in (False, True):
                if fe == "firm" and not inter:
                    continue
                tc = "CPI_Post" if inter else "CPI"
                ta = "AITE_Post" if inter else "AITE"
                c, a = get(kind, fe, sample, dep, "cpi", tc), get(kind, fe, sample, dep, "aite", ta)
                if a is None or c is None:
                    continue
                SB.append({"sample": sample, "panel": kind, "fe": fe, "dep": dep, "term": "x Post" if inter else "level",
                           "cpi_b": c.b, "cpi_t": c.t, "cpi_p": c.p, "cpi_pw": c.p_wcb,
                           "aite_b": a.b, "aite_t": a.t, "aite_p": a.p, "aite_pw": a.p_wcb,
                           "n": a.n, "firms": a.firms,
                           "stronger": "AITE" if abs(a.t) > abs(c.t) else "CPI"})
SB = pd.DataFrame(SB)
SB.to_csv(os.path.join(OUT_DIR, "reit_scoreboard.csv"), index=False)


def tally(df):
    return {"cells": len(df),
            "aite_larger_t": int((df.stronger == "AITE").sum()),
            "aite_sig10": int((df.aite_p < 0.10).sum()), "cpi_sig10": int((df.cpi_p < 0.10).sum()),
            "aite_sig10_wcb": int((df.aite_pw < 0.10).sum()), "cpi_sig10_wcb": int((df.cpi_pw < 0.10).sum())}


TALLY = {}
for sample in SAMPLES:
    s = SB[SB["sample"] == sample]
    TALLY[sample] = {"all": tally(s), "post": tally(s[s.term == "x Post"]), "level": tally(s[s.term == "level"]),
                     "main_design": tally(s[(s.panel == "Q") & (s.fe == "prop")])}
print("\nScoreboard (main sample):", TALLY["main"])


# ================================================================
# Text tables
# ================================================================
def fmt(r, wcb=True):
    if r is None:
        return ""
    s = f"{r.b:+.4f}{stars(r.p)} ({r.se:.4f})"
    if wcb and not np.isnan(r.p_wcb):
        s += f" [wb p={r.p_wcb:.2f}]"
    return s


lines = ["AITE vs CPI on REITs: same REITs, same rows, same controls and fixed effects",
         "=" * 100,
         f"Generated {date.today().isoformat()}. Exposures standardized across the sample's REITs (per 1 SD).",
         "SEs clustered by ticker in parentheses; [wb p] = wild cluster bootstrap p-value (WCR, Webb, 999 draws).",
         "* p<0.10 ** p<0.05 *** p<0.01 (cluster-robust t, G-1 df).", ""]
for sample in SAMPLES:
    lines.append(f"\n##### Sample: {SAMPLE_LABEL[sample]} ({len(SAMPLES[sample])} REITs)")
    for kind, fe in DESIGNS:
        lines.append(f"\n--- {DESIGN_LABEL[(kind, fe)]} ---")
        hdr = f"{'Spec / term':<34}" + "".join(f"{SHORT[d]:>40}" for d in DEP)
        lines.append(hdr)
        for spec in SPECS:
            if spec == "cpi_orig" and fe == "firm":
                continue
            for term in SPECS[spec][1]:
                cells = [get(kind, fe, sample, d, spec, term) for d in DEP]
                if all(c is None for c in cells):
                    continue
                lines.append(f"{(spec + ': ' + term):<34}" + "".join(f"{fmt(c):>40}" for c in cells))
        ns = [get(kind, fe, sample, d, "aite", "AITE_Post") for d in DEP]
        lines.append(f"{'N / REITs':<34}" + "".join(f"{(str(c.n) + ' / ' + str(c.firms)) if c is not None else '':>40}" for c in ns))
lines.append("\n\n##### Full Capstone REIT sample, CPI as originally specified (raw units, re-run from panel files)")
for kind in ("Q", "A"):
    lines.append(f"--- {'Quarterly' if kind == 'Q' else 'Annual'}, property type + year{' + quarter' if kind == 'Q' else ''} FE ---")
    for term in ("CPI", "CPI_Post"):
        cells = [RF[(RF.panel == kind) & (RF.dep == d) & (RF.term == term)] for d in DEP]
        lines.append(f"{term:<34}" + "".join(f"{fmt(c.iloc[0], wcb=False) if len(c) else '':>40}" for c in cells))
    cells = [RF[(RF.panel == kind) & (RF.dep == d) & (RF.term == 'CPI')] for d in DEP]
    lines.append(f"{'N / REITs':<34}" + "".join(f"{(str(c.iloc[0].n) + ' / ' + str(c.iloc[0].firms)) if len(c) else '':>40}" for c in cells))
txt_path = os.path.join(REPORT_DIR, "reit_aite_vs_cpi_tables.txt")
open(txt_path, "w", encoding="utf-8").write("\n".join(lines))
print(f"Saved: {txt_path}")


# ================================================================
# Figures
# ================================================================
mm = measures[measures["main"]].copy()
for c in ("AITE_raw", "CPIq_raw", "LMAIOE_raw", "AITEP_raw"):
    mm[c.replace("_raw", "_z")] = (mm[c] - mm[c].mean()) / mm[c].std()
r_ac, p_ac = sp_stats.pearsonr(mm["AITE_z"], mm["CPIq_z"])
r_al, p_al = sp_stats.pearsonr(mm["AITE_z"], mm["LMAIOE_z"])
r_cl, p_cl = sp_stats.pearsonr(mm["CPIq_z"], mm["LMAIOE_z"])

# R1: the two measures disagree on which REITs are exposed
fig, ax = plt.subplots(figsize=(7.2, 5.6))
types = sorted(mm["property_type"].dropna().unique())
cmap = plt.get_cmap("tab20")
for i, t in enumerate(types):
    s = mm[mm["property_type"] == t]
    ax.scatter(s["CPIq_z"], s["AITE_z"], s=55, color=cmap(i % 20), edgecolor="black", linewidth=0.5, label=t, zorder=3)
pts = mm[["ticker", "CPIq_z", "AITE_z"]].values
for i, (tk, x, y) in enumerate(pts):
    close = [j for j, (_, x2, y2) in enumerate(pts) if j < i and abs(x2 - x) < 0.25 and abs(y2 - y) < 0.12]
    ax.annotate(tk, (x, y), xytext=(4, -11 if close else 3), textcoords="offset points", fontsize=8)
b1, b0 = np.polyfit(mm["CPIq_z"], mm["AITE_z"], 1)
xs = np.linspace(mm["CPIq_z"].min(), mm["CPIq_z"].max(), 50)
ax.plot(xs, b0 + b1 * xs, color=GRAY, lw=1.2, ls="--", zorder=2)
ax.set_xlabel("CPI, review-based (z-score)")
ax.set_ylabel("AITE, posting-based (z-score)")
ax.set_title(f"Two exposure measures for the same {len(mm)} REITs: r = {r_ac:.2f} (p = {p_ac:.2f})")
ax.legend(fontsize=7.5, ncol=2, loc="upper left", frameon=True)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "R1_aite_vs_cpi.png"), dpi=200)
plt.close(fig)

# R2: AITE by property type (face validity within REITs)
fig, ax = plt.subplots(figsize=(7.2, 5.0))
order = mm.groupby("property_type")["AITE_raw"].mean().sort_values().index.tolist()
for i, t in enumerate(order):
    s = mm[mm["property_type"] == t].sort_values("AITE_raw")
    ax.scatter(s["AITE_raw"], [i] * len(s), s=50, color=AITE_COL, edgecolor="black", linewidth=0.5, zorder=3)
    prev, flip = None, False
    for _, r in s.iterrows():
        flip = (not flip) if (prev is not None and r["AITE_raw"] - prev < 0.006) else False
        ax.annotate(r["ticker"], (r["AITE_raw"], i), xytext=(0, -13 if flip else 6), textcoords="offset points",
                    fontsize=7.5, ha="center")
        prev = r["AITE_raw"]
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order)
ax.set_xlabel("AITE, equal-weight (firm mean over scored postings)")
ax.set_title("Posting-based AITE by REIT property type")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "R2_aite_by_property_type.png"), dpi=200)
plt.close(fig)

# R3: |t| of exposure x Post, CPI vs AITE, every design (main sample)
s = SB[(SB["sample"] == "main") & (SB.term == "x Post")].copy()
s["row"] = s.apply(lambda r: f"{SHORT[r.dep]} | {DESIGN_SHORT[(r.panel, r.fe)]} ({r.firms} REITs)", axis=1)
s = s.iloc[::-1]
fig, ax = plt.subplots(figsize=(7.6, 6.0))
yy = np.arange(len(s))
ax.barh(yy + 0.2, s["cpi_t"].abs(), height=0.38, color=CPI_COL, label="CPI x Post (review-based)")
ax.barh(yy - 0.2, s["aite_t"].abs(), height=0.38, color=AITE_COL, label="AITE x Post (posting-based)")
for v, lab in ((1.65, "p = 0.10"), (1.96, "p = 0.05")):
    ax.axvline(v, color="black", lw=0.9, ls=":" if v < 1.9 else "--")
    ax.text(v + 0.03, len(s) - 0.4, lab, fontsize=8)
ax.set_yticks(yy)
ax.set_yticklabels(s["row"], fontsize=9)
ax.set_xlabel("|t-statistic| (cluster-robust by REIT)")
ax.set_title("After ChatGPT: exposure x Post, same REITs and rows")
ax.legend(fontsize=8.5, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "R3_tstat_post.png"), dpi=200)
plt.close(fig)

# R4: standardized coefficients with 95% CI, main design (quarterly, property type FE), main sample
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
for ax, dep in zip(axes, DEP):
    items = [("CPI", "cpi", "CPI", CPI_COL), ("CPI x Post", "cpi", "CPI_Post", CPI_COL),
             ("AITE", "aite", "AITE", AITE_COL), ("AITE x Post", "aite", "AITE_Post", AITE_COL)]
    his = []
    for j, (lab, spec, term, col) in enumerate(items):
        r = get("Q", "prop", "main", dep, spec, term)
        if r is None:
            continue
        ax.errorbar(r.b, j, xerr=[[r.b - r.lo], [r.hi - r.b]], fmt="o", color=col, ecolor=col, capsize=3, ms=6)
        ax.annotate(f"p={r.p:.2f}", (r.hi, j), xytext=(5, -3), textcoords="offset points", fontsize=8, ha="left")
        his.append((r.lo, r.hi))
    lo_, hi_ = min(h[0] for h in his), max(h[1] for h in his)
    ax.set_xlim(lo_ - 0.05 * (hi_ - lo_), hi_ + 0.45 * (hi_ - lo_))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([i[0] for i in items])
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_title(DEP_LABEL["Q"][dep], fontsize=11)
    ax.invert_yaxis()
fig.suptitle("Quarterly REIT design (property type + year + quarter FE): per 1 SD of exposure, 95% CI", fontsize=11.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "R4_coefficients_quarterly.png"), dpi=200)
plt.close(fig)
print("Saved figures R1-R4")


# ================================================================
# HTML report
# ================================================================
def p_txt(p):
    return "&ndash;" if p is None or np.isnan(p) else f"{p:.3f}" if p >= 0.001 else "&lt;0.001"


def html_cell(r):
    if r is None:
        return "<td></td>"
    w = f"<br><span class='diag'>wb p {p_txt(r.p_wcb)}</span>" if not np.isnan(r.p_wcb) else ""
    return (f"<td class='{cell_class(r.p)}'>{r.b:+.4f}{stars(r.p)}<br><span class='diag'>({r.se:.4f})</span>"
            f"<br><span class='diag'>p {p_txt(r.p)}</span>{w}</td>")


def html_design_table(kind, fe, sample, specs):
    head = "".join(f"<th>{DEP_LABEL[kind][d]}</th>" for d in DEP)
    body = ""
    for spec in specs:
        for term in SPECS[spec][1]:
            cells = [get(kind, fe, sample, d, spec, term) for d in DEP]
            if all(c is None for c in cells):
                continue
            nice = term.replace("_Post", " x Post").replace("AITEP", "AITE (PCA)").replace("PART_TASK", "review task index") \
                       .replace("PART_AIOE", "review AIOE")
            body += f"<tr><td><strong>{SPECS[spec][0]}</strong><br>{nice}</td>" + "".join(html_cell(c) for c in cells) + "</tr>"
    ns = [get(kind, fe, sample, d, "aite", "AITE_Post") for d in DEP]
    body += "<tr><td>N obs / REITs</td>" + "".join(f"<td>{c.n:,} / {c.firms}</td>" if c is not None else "<td></td>" for c in ns) + "</tr>"
    return f"<table><thead><tr><th>Specification / term</th>{head}</tr></thead><tbody>{body}</tbody></table>"


def html_scoreboard(sample):
    s = SB[SB["sample"] == sample]
    rows = ""
    for _, r in s.iterrows():
        win = "AITE" if r.stronger == "AITE" else "CPI"
        rows += (f"<tr><td>{DESIGN_LABEL[(r.panel, r.fe)]}</td><td>{SHORT[r.dep]}</td><td>{r.term}</td>"
                 f"<td class='{cell_class(r.cpi_p)}'>{r.cpi_b:+.4f}{stars(r.cpi_p)} (t {r.cpi_t:+.2f})</td>"
                 f"<td>{p_txt(r.cpi_p)} / {p_txt(r.cpi_pw)}</td>"
                 f"<td class='{cell_class(r.aite_p)}'>{r.aite_b:+.4f}{stars(r.aite_p)} (t {r.aite_t:+.2f})</td>"
                 f"<td>{p_txt(r.aite_p)} / {p_txt(r.aite_pw)}</td><td>{win}</td><td>{r.n:,} / {r.firms}</td></tr>")
    return ("<table><thead><tr><th>Design</th><th>Outcome</th><th>Term</th><th>CPI (per 1 SD)</th>"
            "<th>CPI p / wild-bootstrap p</th><th>AITE (per 1 SD)</th><th>AITE p / wild-bootstrap p</th>"
            "<th>Larger |t|</th><th>N / REITs</th></tr></thead><tbody>" + rows + "</tbody></table>")


def html_full():
    rows = ""
    for kind in ("Q", "A"):
        for term in ("CPI", "CPI_Post"):
            cells = [RF[(RF.panel == kind) & (RF.dep == d) & (RF.term == term)] for d in DEP]
            rows += (f"<tr><td>{'Quarterly' if kind == 'Q' else 'Annual'}: {term.replace('_Post', ' x Post')}</td>"
                     + "".join(html_cell(c.iloc[0]) if len(c) else "<td></td>" for c in cells) + "</tr>")
        cells = [RF[(RF.panel == kind) & (RF.dep == d) & (RF.term == "CPI")] for d in DEP]
        rows += ("<tr><td>N obs / REITs</td>" + "".join(f"<td>{c.iloc[0].n:,} / {c.iloc[0].firms}</td>" if len(c) else "<td></td>"
                                                         for c in cells) + "</tr>")
    return ("<table><thead><tr><th>Panel: term (raw units)</th>" + "".join(f"<th>{SHORT[d]}</th>" for d in DEP)
            + "</tr></thead><tbody>" + rows + "</tbody></table>")


def html_measures():
    m = measures.sort_values("AITE_raw", ascending=False)
    rows = "".join(
        f"<tr><td>{r.ticker}</td><td>{r['name']}</td><td>{r.property_type}</td><td>{int(r.n_scored)}</td>"
        f"<td>{r.AITE_raw:.3f}</td><td>{r.AITEP_raw:.3f}</td><td>{r.CPIq_raw:.3f}</td><td>{r.LMAIOE_raw:.2f}</td>"
        f"<td>{'yes' if r.main else 'no (&lt; ' + str(MIN_SCORED) + ' scored)'}</td></tr>" for _, r in m.iterrows())
    return ("<table><thead><tr><th>Ticker</th><th>REIT</th><th>Property type (Capstone)</th><th>Scored postings</th>"
            "<th>AITE (eq.)</th><th>AITE (PCA)</th><th>CPI (review)</th><th>LM-AIOE (postings)</th><th>Main sample</th>"
            "</tr></thead><tbody>" + rows + "</tbody></table>")


def img(fn, cap):
    return (f'<figure style="margin:1rem 0;text-align:center"><img src="{FIG_SUB}/{fn}" style="max-width:100%;'
            f'border:1px solid #e5e7eb;border-radius:6px"><figcaption style="font-size:.8rem;color:#6b7280">{cap}</figcaption></figure>')


T = TALLY["main"]
mq = SB[(SB["sample"] == "main") & (SB.panel == "Q") & (SB.fe == "prop")]
ma = SB[(SB["sample"] == "main") & (SB.panel == "A") & (SB.fe == "prop")]


def reading_lines():
    out = []
    p = T["post"]
    out.append(f"<li><strong>After ChatGPT (exposure x Post).</strong> Across the {p['cells']} like-for-like comparisons, "
               f"AITE x Post has the larger |t| in {p['aite_larger_t']}. It is significant at 10% in {p['aite_sig10']} "
               f"(wild bootstrap: {p['aite_sig10_wcb']}); CPI x Post in {p['cpi_sig10']} (wild bootstrap: {p['cpi_sig10_wcb']}).</li>")
    lv = T["level"]
    out.append(f"<li><strong>Levels (exposure over the whole period, property-type FE designs).</strong> AITE has the larger |t| "
               f"in {lv['aite_larger_t']} of {lv['cells']} comparisons; significant at 10% in {lv['aite_sig10']} for AITE "
               f"(wild bootstrap {lv['aite_sig10_wcb']}) and {lv['cpi_sig10']} for CPI (wild bootstrap {lv['cpi_sig10_wcb']}).</li>")
    for _, r in SB[SB["sample"] == "main"].iterrows():
        if min(r.cpi_p, r.aite_p) < 0.10:
            who = []
            if r.aite_p < 0.10:
                who.append(f"AITE {r.aite_b:+.4f} (p {r.aite_p:.3f}, wild bootstrap {r.aite_pw:.2f})")
            if r.cpi_p < 0.10:
                who.append(f"CPI {r.cpi_b:+.4f} (p {r.cpi_p:.3f}, wild bootstrap {r.cpi_pw:.2f})")
            out.append(f"<li>{DESIGN_LABEL[(r.panel, r.fe)]}, {SHORT[r.dep]}, {r.term} ({r.firms} REITs): "
                       + "; ".join(who) + ".</li>")
    out.append(f"<li><strong>The two measures rank REITs differently.</strong> Across the {len(mm)} main-sample REITs, "
               f"r(AITE, CPI) = {r_ac:.2f}; r(AITE, LM-AIOE of the posted occupations) = {r_al:.2f}; "
               f"r(CPI, LM-AIOE) = {r_cl:.2f}. CPI is close to AIOE of reviewers' job titles; AITE comes from the tasks firms write into postings.</li>")
    return "".join(out)


html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>AITE vs CPI on REITs</title>
<style>
  :root {{ --blue:#2563eb; --blue-light:#eff6ff; --gray:#6b7280; --border:#e5e7eb; --red:#dc2626; --green:#16a34a; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:'Segoe UI',system-ui,sans-serif; background:#f8fafc; color:#1e293b; line-height:1.6; }}
  .wrapper {{ max-width:1200px; margin:0 auto; padding:2rem 1.5rem; }}
  header {{ background:linear-gradient(135deg,#1e3a5f 0%,#2563eb 100%); color:#fff; padding:2.5rem 2rem; border-radius:12px; margin-bottom:2rem; }}
  header h1 {{ font-size:1.75rem; font-weight:700; margin-bottom:.4rem; }}
  header p {{ opacity:.85; font-size:.95rem; }}
  .badge {{ display:inline-block; background:rgba(255,255,255,.2); padding:.2rem .7rem; border-radius:20px; font-size:.8rem; margin-top:.6rem; margin-right:.4rem; }}
  section {{ background:#fff; border:1px solid var(--border); border-radius:10px; padding:1.5rem; margin-bottom:1.5rem; box-shadow:0 1px 4px rgba(0,0,0,.06); }}
  section h2 {{ font-size:1.1rem; font-weight:700; color:var(--blue); border-bottom:2px solid var(--blue-light); padding-bottom:.5rem; margin-bottom:1rem; }}
  section h3 {{ font-size:.95rem; font-weight:600; color:#374151; margin:1rem 0 .5rem; }}
  section p, section li {{ font-size:.9rem; margin:.4rem 0; }}
  section ul {{ padding-left:1.3rem; }}
  .formula {{ background:#1e293b; color:#e2e8f0; padding:.75rem 1rem; border-radius:6px; font-family:monospace; font-size:.83rem; margin:.5rem 0; white-space:pre-wrap; }}
  .info {{ background:var(--blue-light); border-left:4px solid var(--blue); padding:.6rem 1rem; border-radius:4px; font-size:.85rem; margin:.75rem 0; color:#1e40af; }}
  .warn {{ background:#fffbeb; border-left:4px solid #d97706; padding:.6rem 1rem; border-radius:4px; font-size:.85rem; margin:.75rem 0; color:#92400e; }}
  table {{ width:100%; border-collapse:collapse; font-size:.8rem; margin-top:.5rem; }}
  th {{ background:#f1f5f9; color:#374151; font-weight:600; padding:.5rem .65rem; text-align:left; border:1px solid var(--border); }}
  td {{ padding:.4rem .65rem; border:1px solid var(--border); vertical-align:top; }}
  tr:nth-child(even) td {{ background:#f9fafb; }}
  .sig3 {{ color:var(--red); font-weight:700; }} .sig2 {{ color:#d97706; font-weight:600; }} .sig1 {{ color:#15803d; }}
  .diag {{ color:var(--gray); font-size:.74rem; }}
  footer {{ text-align:center; color:var(--gray); font-size:.8rem; margin-top:2rem; padding-top:1rem; border-top:1px solid var(--border); }}
</style></head><body><div class="wrapper">

<header>
  <h1>AITE vs CPI on REITs</h1>
  <p>Does the posting-based AI Task Exposure (AITE) explain REIT performance better than the review-based Combined
  Potential Index (CPI) from the Capstone study, on the same REITs, rows, controls and fixed effects?</p>
  <span class="badge">{len(SAMPLES['main'])} REITs (main), {len(SAMPLES['all'])} (all)</span>
  <span class="badge">Capstone quarterly and annual REIT panels</span>
  <span class="badge">AITE: frozen run, accept 0.80</span>
  <span class="badge">Generated {date.today().strftime('%B %d, %Y')}</span>
</header>

<section>
  <h2>1. Design</h2>
  <div class="formula">DepVar_it = b1*X_i + b2*(X_i x Post_t) + Controls_it + PropertyTypeFE + YearFE (+ QuarterFE) + e_it
DepVar_it = b2*(X_i x Post_t) + Controls_it + FirmFE + YearFE (+ QuarterFE) + e_it        (firm FE; Age absorbed)
X = AITE (posting-based) or CPI (review-based), standardized across the sample's REITs</div>
  <ul>
  <li><strong>Panels.</strong> The two Capstone REIT panels the CPI regressions were run on: quarterly (Compustat quarterly,
  2010-2025, Post = 2022Q4 onward, OER = SG&amp;A / revenue) and annual (Compustat annual, firm-years with Glassdoor reviews,
  2008-2025, Post = FY2023 onward, OER = (revenue &minus; OIBDP) / revenue). Outcomes and controls are used as built in Capstone.</li>
  <li><strong>Same rows.</strong> CPI and AITE are compared on identical observations: every comparison drops the same
  rows, so differences come from the measure, not the sample.</li>
  <li><strong>CPI.</strong> Quarterly: the firm-level CPI (AIOE &times; review-based task index, time-invariant). Annual: the firm-year
  CPI (AIOE &times; API of that year's reviews). "CPI as specified in Capstone" adds the two parts as in the original Spec 3.</li>
  <li><strong>AITE.</strong> Firm mean of posting-level AITE, equal-weight index (PCA index as a check), from the frozen S&amp;P 500
  run. Only REITs in the S&amp;P 500 have it. Main sample: at least {MIN_SCORED} scored postings, the rule used in the S&amp;P 500 regressions.</li>
  <li><strong>Inference.</strong> Cluster-robust SEs by REIT (t with G&minus;1 df), as in Capstone. With about 20 clusters these can
  over-reject, so each key coefficient also gets a restricted wild cluster bootstrap p-value (Webb weights, {B_BOOT} draws).</li>
  </ul>
  <div class="warn">Not used: the S&amp;P 500 SEC panel's REIT rows. REIT operating income from XBRL tags does not line up with Compustat
  (OER correlation 0.43 on the 28 REITs), so the REIT test stays on the Capstone Compustat panels.</div>
</section>

<section>
  <h2>2. The REITs and their two measures</h2>
  <p>Real Estate firms in the AITE file: {len(aite_all[aite_all['gics_sector'] == 'Real Estate'])}. Dropped: {', '.join(not_reit)} (real estate
  services, not REITs). REITs with both AITE and CPI: {len(SAMPLES['all'])}. Main sample: {len(SAMPLES['main'])}
  (dropped for fewer than {MIN_SCORED} scored postings: {', '.join(sorted(set(SAMPLES['all']) - set(SAMPLES['main'])))}).
  Age (years since IPO) is missing in Compustat for {', '.join(NO_AGE)} (no IPO date on file),
  so the property-type FE designs, which control for Age, lose them; the firm FE designs keep them.</p>
  {html_measures()}
  {img('R1_aite_vs_cpi.png', f'Figure R1: AITE vs CPI across the {len(mm)} main-sample REITs (r = {r_ac:.2f})')}
  {img('R2_aite_by_property_type.png', 'Figure R2: Posting-based AITE by property type')}
</section>

<section>
  <h2>3. Scoreboard: CPI alone vs AITE on the same rows</h2>
  <div class="info">Each row is one outcome in one design. Both regressions use the same observations, controls and fixed effects;
  coefficients are per 1 SD of the measure. "Larger |t|" says which measure is estimated with more signal relative to noise.</div>
  <h3>Main sample ({len(SAMPLES['main'])} REITs)</h3>{html_scoreboard('main')}
  <h3>All {len(SAMPLES['all'])} REITs</h3>{html_scoreboard('all')}
  {img('R3_tstat_post.png', 'Figure R3: |t| of exposure x Post, CPI vs AITE, main sample')}
</section>

<section>
  <h2>4. Main design: quarterly panel, property type + year + quarter FE</h2>
  {html_design_table('Q', 'prop', 'main', list(SPECS))}
  {img('R4_coefficients_quarterly.png', 'Figure R4: Standardized coefficients, quarterly design, main sample')}
</section>

<section>
  <h2>5. Other designs (main sample)</h2>
  <h3>{DESIGN_LABEL[('Q', 'firm')]}</h3>{html_design_table('Q', 'firm', 'main', ['cpi', 'aite', 'aite_pca', 'horse'])}
  <h3>{DESIGN_LABEL[('A', 'prop')]}</h3>{html_design_table('A', 'prop', 'main', list(SPECS))}
  <h3>{DESIGN_LABEL[('A', 'firm')]}</h3>{html_design_table('A', 'firm', 'main', ['cpi', 'aite', 'aite_pca', 'horse'])}
  <p style="font-size:.78rem;color:#6b7280">Annual OER uses OIBDP, which Compustat rarely reports for REITs, so the annual OER
  regressions rest on very few REITs (see N); read them as uninformative.</p>
</section>

<section>
  <h2>6. Reference: CPI on the full Capstone REIT sample</h2>
  <p>CPI as originally specified (with its two parts), raw units, re-run from the Capstone panel files. The quarterly rows reproduce
  <code>reports/table2_quarterly_regressions.txt</code>; the annual rows reproduce <code>reports/regression_tables.txt</code>
  (the DSCI-781 report tables used min-max scaled indices, so their CPI numbers differ in scale and slightly in significance).</p>
  {html_full()}
</section>

<section>
  <h2>7. Reading the Results</h2>
  <ul>{reading_lines()}</ul>
  <div class="warn"><strong>Caveats.</strong>
  <ul>
  <li>Small samples: {len(SAMPLES['main'])} REITs, about 18 in the designs that control for Age. One or two REITs can move a coefficient;
  rely on the wild bootstrap p-values and on agreement across designs, not on a single star.</li>
  <li>AITE comes from 2026 postings, after the treatment date (as in the S&amp;P 500 regressions). Pre-2022 exposure (E10) is the fix.</li>
  <li>CPI was built from Glassdoor review job titles; AITE from the tasks in postings. They measure different things
  (r = {r_ac:.2f}), so a stronger result for one does not show the other is wrong.</li>
  <li>Many outcome-by-design cells are compared. A few p &lt; 0.10 results among {T['all']['cells']} comparisons are
  expected by chance; the count of significant cells is a description, not a test.</li>
  </ul></div>
</section>

<footer>AITE: AI Task Exposure from Job Postings &mdash; REIT comparison with the Capstone CPI &mdash; {date.today().strftime('%B %Y')}</footer>
</div></body></html>"""

report_path = os.path.join(REPORT_DIR, "reit_aite_regression_report.html")
open(report_path, "w", encoding="utf-8").write(html)
print(f"Saved: {report_path}")


# ================================================================
# LaTeX table for the paper
# ================================================================
def tex_b(r):
    if r is None:
        return ""
    s = stars(r.p)
    return f"${r.b:.4f}^{{{s}}}$" if s else f"${r.b:.4f}$"


def tex_se(r):
    return "" if r is None else f"({r.se:.4f})"


def tex_wb(r):
    return "" if r is None or np.isnan(r.p_wcb) else f"[{r.p_wcb:.2f}]"


tex = [f"% Generated by scripts/reit_aite_regressions.py on {date.today().isoformat()} -- requires booktabs, graphicx",
       r"\begin{table*}[t]", r"\caption{Posting-Based AITE vs.\ Review-Based CPI on the Same REITs}",
       r"\label{tab:reit_aite_cpi}", r"\centering", r"\resizebox{\linewidth}{!}{%",
       r"\begin{tabular}{llcccccc}", r"\toprule",
       r" & & \multicolumn{2}{c}{" + SHORT["OER"] + r"} & \multicolumn{2}{c}{FFO / Assets} & \multicolumn{2}{c}{Tobin's Q} \\",
       r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
       r"Design & Term & CPI & AITE & CPI & AITE & CPI & AITE \\", r"\midrule"]
for kind, fe in DESIGNS:
    terms = [("level", "CPI", "AITE"), ("$\\times$ Post", "CPI_Post", "AITE_Post")]
    if fe == "firm":
        terms = terms[1:]
    first = True
    for lab, tc, ta in terms:
        row_b, row_se, row_w = [], [], []
        for dep in DEP:
            c = get(kind, fe, "main", dep, "cpi", tc)
            a = get(kind, fe, "main", dep, "aite", ta)
            row_b += [tex_b(c), tex_b(a)]
            row_se += [tex_se(c), tex_se(a)]
            row_w += [tex_wb(c), tex_wb(a)]
        dl = DESIGN_SHORT[(kind, fe)] if first else ""
        tex.append(f"{dl} & {lab} & " + " & ".join(row_b) + r" \\")
        tex.append(" & & " + " & ".join(row_se) + r" \\")
        tex.append(" & & " + " & ".join(row_w) + r" \\")
        first = False
    ns = [get(kind, fe, "main", d, "aite", "AITE_Post") for d in DEP]
    tex.append(r" & N / REITs & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{c.n:,} / {c.firms}}}" if c is not None else r"\multicolumn{2}{c}{}" for c in ns) + r" \\")
    tex.append(r"\midrule" if (kind, fe) != DESIGNS[-1] else r"\bottomrule")
tex += [r"\end{tabular}}",
        r"\par\smallskip\footnotesize Each pair of columns compares CPI and AITE on the same observations, controls and fixed effects. "
        r"Q = Capstone quarterly REIT panel (OER = SG\&A/revenue, Post from 2022Q4); A = Capstone annual REIT panel "
        r"(OER = (revenue $-$ OIBDP)/revenue, Post from FY2023). type = property type + year (+ quarter) FE with controls "
        r"(leverage, age, log assets, asset growth); firm = firm + year (+ quarter) FE (age absorbed). Exposures standardized "
        r"across the " + str(len(SAMPLES["main"])) + r" REITs. Standard errors clustered by REIT in parentheses; "
        r"wild cluster bootstrap p-values in brackets. $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.",
        r"\end{table*}", "",
        r"\begin{figure}[t]", r"\centering",
        r"\includegraphics[width=\columnwidth]{" + FIG_SUB + r"/R3_tstat_post.png}",
        r"\caption{Exposure $\times$ Post on the same REITs: $|t|$ for CPI and AITE in each design.}",
        r"\label{fig:reit_tstat}", r"\end{figure}", ""]
tex_path = os.path.join(REPORT_DIR, "reit_aite_regression_tables.tex")
open(tex_path, "w", encoding="utf-8").write("\n".join(tex))
print(f"Saved: {tex_path}")
print("\nDone.")
