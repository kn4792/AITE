"""
AITE and Firm Performance: S&P 500 Panel Regressions
====================================================
Same design as the REIT regressions (Capstone/reit-sentiment-analysis/
scripts/yearly_aitd_regressions.py), applied to the S&P 500 AITE measure:

  DepVar_it = b1*AITE_i + b2*(AITE_i x Post_t) + Controls_it + FE + e_it

  * AITE_i: firm-level AI Task Exposure (equal-weight index), standardized
  * Post_t = 1 for fiscal years 2023+ (ChatGPT: 30 Nov 2022). Post itself is
    absorbed by the year fixed effects, so it is not estimated separately.
  * Controls (REIT set): Leverage, Age, ln(Total Assets), Asset Growth
  * Fixed effects: (1) GICS sector + year  [REIT analog: property type + year]
                   (2) GICS sub-industry + year
                   (3) firm + year  [AITE main effect absorbed]
  * Standard errors clustered by firm.

Outcomes: Operating Expense Ratio, ROA (OIBDP/Assets, in place of the
REIT-only FFO/Assets), Tobin's Q; SG&A/Revenue as an extra channel outcome.
Main sample: non-financial firms, FY2015-2025.

Figures (reports/figures_sp500_regression/):
  F1 firm-level AITE by GICS sector        F2 AITE distribution (both indices)
  F3 AITE vs AIOE (firm level)             F4 outcomes by AITE tercile over time
  F5 event study (AITE x year, base FY2022) F6 AITE x Post across robustness checks
Tables:
  T1 summary statistics + correlations     T2 main regressions
  T3 robustness (firm + year FE)           T4 SG&A/Revenue
Outputs:
  reports/sp500_aite_regression_report.html
  reports/sp500_aite_regression_tables.tex   (LaTeX tables + figure blocks for the paper)
  reports/sp500_table{1,2,3,4}_*.txt
  data/processed/sp500_panel/sp500_regression_results.csv
  data/processed/sp500_panel/sp500_event_study.csv
"""

import json
import os
import warnings
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as sp_stats
from scipy.stats import gaussian_kde

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PANEL_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "sp500_panel")
PANEL_PATH = os.path.join(PANEL_DIR, "firm_year_aite_panel.csv")
PANEL_LOG = os.path.join(PANEL_DIR, "sp500_panel_log.json")
REPORT_DIR = os.path.join(PROJECT_ROOT, "reports")
FIG_SUB = "figures_sp500_regression"
FIG_DIR = os.path.join(REPORT_DIR, FIG_SUB)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.titlesize": 13,
    "axes.labelsize": 11, "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
})
BLUE, RED, GREEN, GRAY = "#2563eb", "#dc2626", "#16a34a", "#6b7280"

DEP_VARS = ["OER", "ROA", "TobinQ"]
EXTRA_DEP = "SGA_ratio"
DEP_LABELS = {"OER": "Operating Expense Ratio", "ROA": "ROA (OIBDP / Assets)",
              "TobinQ": "Tobin's Q", "SGA_ratio": "SG&A / Revenue"}
CONTROLS = ["Leverage", "Age", "ln_at", "AssetGrowth"]
BASE_YEAR = 2022
SPECS = [("sector", "Sector + Year FE"), ("industry", "Sub-industry + Year FE"), ("firm", "Firm + Year FE")]
FE_TERMS = {"sector": ["C(gics_sector)", "C(fyear)"], "industry": ["C(industry)", "C(fyear)"],
            "firm": ["C(ticker)", "C(fyear)"]}
TERM_LABELS = {"AITE": "AITE", "AITE_Post": "AITE x Post", "Leverage": "Leverage (Debt/Assets)",
               "Age": "Firm Age (years)", "ln_at": "Log Total Assets", "AssetGrowth": "Asset Growth"}


# ================================================================
# Data
# ================================================================
df_all = pd.read_csv(PANEL_PATH, dtype={"cik": str})
log = json.load(open(PANEL_LOG, encoding="utf-8"))
fund_log_path = os.path.join(PANEL_DIR, f"sp500_fundamentals_{log['source']}_log.json")
fund_log = json.load(open(fund_log_path, encoding="utf-8")) if os.path.exists(fund_log_path) else {}
df = df_all[df_all["financial"] == 0].copy()          # main sample
firm = df.drop_duplicates("ticker")
years = sorted(df["fyear"].unique())

print("=" * 72)
print("AITE and Firm Performance: S&P 500 Panel Regressions")
print("=" * 72)
print(f"Main sample: {len(df):,} firm-years | {df['ticker'].nunique()} non-financial firms | FY{years[0]}-{years[-1]}")


# ================================================================
# Helpers
# ================================================================

def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def cell_class(p):
    return "sig3" if p < 0.01 else "sig2" if p < 0.05 else "sig1" if p < 0.10 else ""


def fit(d, dep, terms, fe, cluster="cik"):
    """OLS with fixed-effect dummies; SEs clustered by firm (as in the REIT regressions)."""
    need = [dep] + [t for t in terms] + [c for c in ("gics_sector", "industry", "ticker", "fyear") if c] + [cluster]
    sub = d.dropna(subset=list(dict.fromkeys(need)))
    if len(sub) < 50:
        return None, sub
    formula = f"{dep} ~ " + " + ".join(terms + FE_TERMS.get(fe, fe if isinstance(fe, list) else []))
    groups = pd.factorize(sub[cluster])[0]
    res = smf.ols(formula, data=sub).fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
    return res, sub


def coef(res, term):
    if res is None or term not in res.params.index:
        return None
    lo, hi = res.conf_int().loc[term]
    return {"b": float(res.params[term]), "se": float(res.bse[term]), "p": float(res.pvalues[term]),
            "lo": float(lo), "hi": float(hi)}


# ================================================================
# FIGURES 1-3: face and external validity
# ================================================================
print("\nF1: AITE by GICS sector...")
fa = df_all.drop_duplicates("ticker")
order = fa.groupby("gics_sector")["AITE_raw"].median().sort_values(ascending=False).index.tolist()
fig, ax = plt.subplots(figsize=(12, 6))
bp = ax.boxplot([fa.loc[fa["gics_sector"] == s, "AITE_raw"].values for s in order],
                patch_artist=True, labels=order, widths=0.6)
cmap = plt.cm.RdYlGn_r
for i, patch in enumerate(bp["boxes"]):
    patch.set_facecolor(cmap(i / len(bp["boxes"])))
    patch.set_alpha(0.75)
ax.axhline(fa["AITE_raw"].median(), color="gray", ls="--", alpha=0.6, label=f"Median ({fa['AITE_raw'].median():.3f})")
for i, s in enumerate(order):
    ax.text(i + 1, ax.get_ylim()[0] + 0.002, f"n={int((fa['gics_sector'] == s).sum())}", ha="center", fontsize=7, color="gray")
ax.set_ylabel("AITE (equal-weight, firm level)")
ax.set_title("Figure 1: Firm-Level AITE by GICS Sector", fontweight="bold")
ax.tick_params(axis="x", rotation=35)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "F1_aite_by_sector.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

print("F2: AITE distribution...")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, col, lab, color in ((axes[0], "AITE_raw", "AITE, equal-weight index", BLUE),
                            (axes[1], "AITE_pca_raw", "AITE, PCA index", GREEN)):
    v = fa[col].dropna()
    ax.hist(v, bins=30, density=True, alpha=0.65, color=color, edgecolor="white", linewidth=0.5)
    xk = np.linspace(v.min() - 0.01, v.max() + 0.01, 200)
    ax.plot(xk, gaussian_kde(v)(xk), color=RED, lw=2.5, label="Density (KDE)")
    ax.axvline(v.mean(), color=GREEN if color == BLUE else BLUE, ls="--", lw=1.5, label=f"Mean ({v.mean():.3f})")
    ax.axvline(v.median(), color="orange", ls=":", lw=1.5, label=f"Median ({v.median():.3f})")
    ax.set_xlabel(lab)
    ax.set_ylabel("Density")
    ax.text(0.03, 0.95, f"N = {len(v)} firms\nSD = {v.std():.3f}\nMin = {v.min():.3f}\nMax = {v.max():.3f}",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f0f0", alpha=0.9))
    ax.legend(fontsize=8, loc="upper right")
fig.suptitle("Figure 2: Distribution of Firm-Level AITE", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "F2_aite_distribution.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

print("F3: AITE vs AIOE...")
sc = fa.dropna(subset=["AITE_raw", "AIOE_raw"])
x, y = sc["AIOE_raw"].values, sc["AITE_raw"].values
r_aioe, p_aioe = sp_stats.pearsonr(x, y)
slope, intercept = np.polyfit(x, y, 1)
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(x, y, alpha=0.6, s=35, c=BLUE, edgecolors="white", linewidth=0.3)
xl = np.linspace(x.min(), x.max(), 100)
ax.plot(xl, slope * xl + intercept, color=RED, lw=2, label=f"OLS: AITE = {slope:.4f}*AIOE + {intercept:.4f}")
ax.set_xlabel("Language-modeling AIOE of the firm's posted occupations")
ax.set_ylabel("AITE (equal-weight, firm level)")
ax.set_title("Figure 3: AITE vs AIOE -- Firm-Level Correlation", fontweight="bold")
ax.text(0.05, 0.95, f"Pearson r = {r_aioe:.3f}\np = {p_aioe:.2g}\nN = {len(sc)} firms", transform=ax.transAxes,
        fontsize=10, va="top", bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat", alpha=0.8))
ax.legend(fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "F3_aite_vs_aioe.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"  r = {r_aioe:.3f}")


# ================================================================
# TABLE 1: summary statistics + correlations
# ================================================================
print("\n--- Table 1: Summary statistics ---")
SUMM = [("AITE_raw", "AITE, equal-weight (firm)", "firm"), ("AITE_pca_raw", "AITE, PCA index (firm)", "firm"),
        ("AIOE_raw", "LM-AIOE (firm)", "firm"),
        ("OER", DEP_LABELS["OER"], "fy"), ("ROA", DEP_LABELS["ROA"], "fy"), ("TobinQ", DEP_LABELS["TobinQ"], "fy"),
        ("SGA_ratio", DEP_LABELS["SGA_ratio"], "fy"), ("Leverage", "Leverage (Debt/Assets)", "fy"),
        ("Age", "Firm Age (years)", "fy"), ("ln_at", "Log Total Assets ($m)", "fy"),
        ("AssetGrowth", "Asset Growth", "fy")]
summ_rows = []
for v, lab, lvl in SUMM:
    s = (firm if lvl == "firm" else df)[v].dropna()
    summ_rows.append({"var": v, "Variable": lab, "Level": "Firm" if lvl == "firm" else "Firm-year", "N": len(s),
                      "Mean": s.mean(), "SD": s.std(), "Min": s.min(), "Median": s.median(), "Max": s.max()})
summ_df = pd.DataFrame(summ_rows)

CORR_VARS = ["AITE", "AIOE", "OER", "ROA", "TobinQ", "SGA_ratio", "Leverage", "Age", "ln_at", "AssetGrowth"]
CORR_LABELS = {"AITE": "AITE (z)", "AIOE": "LM-AIOE (z)", "OER": "Op. Expense Ratio", "ROA": "ROA",
               "TobinQ": "Tobin's Q", "SGA_ratio": "SG&A / Revenue", "Leverage": "Leverage", "Age": "Age",
               "ln_at": "Log Assets", "AssetGrowth": "Asset Growth"}
corr = df[CORR_VARS].corr()
pvals = pd.DataFrame(1.0, index=CORR_VARS, columns=CORR_VARS)
for a in CORR_VARS:
    for b in CORR_VARS:
        if a != b:
            sub = df[[a, b]].dropna()
            if len(sub) > 2:
                pvals.loc[a, b] = sp_stats.pearsonr(sub[a], sub[b])[1]


# ================================================================
# TABLE 2: main regressions (REIT design) and TABLE 4 (SG&A)
# ================================================================
print("\n--- Table 2: Main regressions ---")
main_res = {}
for dep in DEP_VARS + [EXTRA_DEP]:
    for spec, _ in SPECS:
        terms = (["AITE_Post"] if spec == "firm" else ["AITE", "AITE_Post"]) + CONTROLS
        res, sub = fit(df, dep, terms, spec)
        main_res[(dep, spec)] = (res, sub)
        if res is not None:
            c = coef(res, "AITE_Post")
            print(f"  {dep:9s} {spec:9s} N={len(sub):5d} firms={sub['ticker'].nunique():3d} "
                  f"AITExPost={c['b']:+.4f} (se {c['se']:.4f}, p={c['p']:.3f}) R2={res.rsquared:.3f}")


# ================================================================
# Event study + raw trends (F4, F5)
# ================================================================
print("\n--- Event study (AITE x year, base FY2022, firm + year FE) ---")
ev = df.copy()
ev_terms = []
for yv in years:
    if yv != BASE_YEAR:
        ev[f"AITE_y{yv}"] = ev["AITE"] * (ev["fyear"] == yv)
        ev_terms.append(f"AITE_y{yv}")
pre_terms = [t for t in ev_terms if int(t[-4:]) < BASE_YEAR]
post_terms = [t for t in ev_terms if int(t[-4:]) > BASE_YEAR]
event = {}
ev_rows = []
for dep in DEP_VARS:
    res, sub = fit(ev, dep, ev_terms, "firm")
    pre_p = float(res.f_test(", ".join(f"{t} = 0" for t in pre_terms)).pvalue)
    post_p = float(res.f_test(", ".join(f"{t} = 0" for t in post_terms)).pvalue)
    pre_mean = float(np.mean([res.params[t] for t in pre_terms]))
    post_mean = float(np.mean([res.params[t] for t in post_terms]))
    # does the post-period average differ from the pre-period average? (robust to the choice of base year)
    combo = " + ".join(f"{1 / len(post_terms):.10f}*{t}" for t in post_terms) + "".join(
        f" - {1 / len(pre_terms):.10f}*{t}" for t in pre_terms) + " = 0"
    diff_p = float(res.t_test(combo).pvalue)
    event[dep] = {"res": res, "pre_p": pre_p, "post_p": post_p, "n": len(sub),
                  "pre_mean": pre_mean, "post_mean": post_mean, "diff_p": diff_p}
    for yv in years:
        c = {"b": 0.0, "se": 0.0, "p": 1.0, "lo": 0.0, "hi": 0.0} if yv == BASE_YEAR else coef(res, f"AITE_y{yv}")
        ev_rows.append({"dep": dep, "fyear": yv, **c})
    print(f"  {dep:7s} pre-trend joint p={pre_p:.3f} | post joint p={post_p:.3f} | "
          f"mean pre {pre_mean:+.4f} vs mean post {post_mean:+.4f} (difference p={diff_p:.3f})")
ev_df = pd.DataFrame(ev_rows)
ev_df.to_csv(os.path.join(PANEL_DIR, "sp500_event_study.csv"), index=False)

print("F4: outcomes by AITE tercile...")
fm = df.drop_duplicates("ticker")[["ticker", "AITE"]].copy()
fm["tercile"] = pd.qcut(fm["AITE"], 3, labels=["Low AITE", "Middle", "High AITE"])
tr = df.merge(fm[["ticker", "tercile"]], on="ticker")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, dep in zip(axes, DEP_VARS):
    g = tr.groupby(["fyear", "tercile"])[dep].mean().unstack()
    for lab, color, ls in (("Low AITE", BLUE, "-"), ("Middle", GRAY, ":"), ("High AITE", RED, "-")):
        ax.plot(g.index, g[lab], color=color, ls=ls, lw=2, marker="o", ms=4, label=lab)
    ax.axvline(BASE_YEAR + 0.5, color="black", ls="--", alpha=0.6)
    ax.set_title(DEP_LABELS[dep], fontweight="bold")
    ax.set_xlabel("Fiscal year")
    ax.set_xticks(years[::2])
axes[0].legend(fontsize=9)
fig.suptitle("Figure 4: Mean Outcomes by AITE Tercile (dashed line: ChatGPT, after FY2022)",
             fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "F4_outcomes_by_aite_tercile.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

print("F5: event study...")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, dep in zip(axes, DEP_VARS):
    e = ev_df[ev_df["dep"] == dep]
    ax.errorbar(e["fyear"], e["b"], yerr=[e["b"] - e["lo"], e["hi"] - e["b"]], fmt="o", color=BLUE,
                ecolor=BLUE, capsize=3, lw=1.5, ms=5)
    ax.axhline(0, color="black", lw=1)
    ax.axvline(BASE_YEAR + 0.5, color=RED, ls="--", alpha=0.7)
    ev_ = event[dep]
    ax.axhline(ev_["pre_mean"], xmin=0.0, xmax=0.62, color=GRAY, ls=":", lw=1.5)
    ax.axhline(ev_["post_mean"], xmin=0.72, xmax=1.0, color=GRAY, ls=":", lw=1.5)
    ax.set_title(f"{DEP_LABELS[dep]}\npre-trend p = {ev_['pre_p']:.2f}; mean pre {ev_['pre_mean']:+.3f} vs "
                 f"post {ev_['post_mean']:+.3f} (p = {ev_['diff_p']:.2f})", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Fiscal year")
    ax.set_xticks(years[::2])
axes[0].set_ylabel("Coefficient on AITE x year (base FY2022)")
fig.suptitle("Figure 5: Event Study -- AITE x Fiscal Year (firm + year FE, 95% CI, SEs clustered by firm; "
             "dotted: pre/post means)", fontsize=13, fontweight="bold", y=1.04)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "F5_event_study.png"), dpi=200, bbox_inches="tight")
plt.close(fig)


# ================================================================
# TABLE 3: robustness (firm + year FE)
# ================================================================
print("\n--- Table 3: Robustness (AITE x Post, firm + year FE) ---")
pl = df[df["fyear"] <= BASE_YEAR].copy()
pl["AITE_FakePost"] = pl["AITE"] * (pl["fyear"] >= 2019)
ROBUST = [
    ("base", "Baseline: AITE, equal-weight", df, ["AITE_Post"] + CONTROLS, "AITE_Post"),
    ("pca", "AITE, PCA index", df, ["AITE_pca_Post"] + CONTROLS, "AITE_pca_Post"),
    ("occ", "AITE from occupation mix only", df, ["AITE_occ_Post"] + CONTROLS, "AITE_occ_Post"),
    ("noctrl", "No controls", df, ["AITE_Post"], "AITE_Post"),
    ("horse_aite", "Horse race: AITE x Post", df, ["AITE_Post", "AIOE_Post"] + CONTROLS, "AITE_Post"),
    ("horse_aioe", "Horse race: LM-AIOE x Post", df, ["AITE_Post", "AIOE_Post"] + CONTROLS, "AIOE_Post"),
    ("aioe", "LM-AIOE x Post alone (benchmark)", df, ["AIOE_Post"] + CONTROLS, "AIOE_Post"),
    ("n30", "Firms with 30+ scored postings", df[df["n_scored"] >= 30], ["AITE_Post"] + CONTROLS, "AITE_Post"),
    ("noit", "Excluding Information Technology", df[df["gics_sector"] != "Information Technology"],
     ["AITE_Post"] + CONTROLS, "AITE_Post"),
    ("nocovid", "Excluding FY2020-2021", df[~df["fyear"].isin([2020, 2021])], ["AITE_Post"] + CONTROLS, "AITE_Post"),
    ("placebo", "Placebo: Post = FY2019+, FY2015-2022 only", pl, ["AITE_FakePost"] + CONTROLS, "AITE_FakePost"),
    ("withfin", "Including Financials (Tobin's Q only)", df_all, ["AITE_Post"] + CONTROLS, "AITE_Post"),
]
rob = {}
for key, lab, d, terms, term in ROBUST:
    for dep in DEP_VARS:
        if key == "withfin" and dep != "TobinQ":
            rob[(key, dep)] = None
            continue
        res, sub = fit(d, dep, terms, "firm")
        c = coef(res, term)
        rob[(key, dep)] = None if c is None else {**c, "n": len(sub), "firms": sub["ticker"].nunique()}
    row = " | ".join(f"{dep}: {rob[(key, dep)]['b']:+.4f}{stars(rob[(key, dep)]['p'])}" for dep in DEP_VARS
                     if rob[(key, dep)])
    print(f"  {lab:45s} {row}")

print("F6: robustness coefficient plot...")
fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), sharey=True)
labels = [lab for _, lab, *_ in ROBUST]
for ax, dep in zip(axes, DEP_VARS):
    for i, (key, lab, *_rest) in enumerate(ROBUST):
        c = rob[(key, dep)]
        if c is None:
            continue
        color = GRAY if key == "placebo" else (GREEN if key in ("aioe", "horse_aioe") else BLUE)
        ax.errorbar(c["b"], i, xerr=[[c["b"] - c["lo"]], [c["hi"] - c["b"]]], fmt="o", color=color, capsize=3)
    ax.axvline(0, color="black", lw=1)
    ax.set_title(DEP_LABELS[dep], fontweight="bold")
    ax.set_xlabel("Coefficient (95% CI)")
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
axes[0].set_yticks(range(len(labels)))
axes[0].set_yticklabels(labels, fontsize=9)
axes[0].invert_yaxis()
fig.suptitle("Figure 6: Exposure x Post Across Robustness Checks (firm + year FE)", fontsize=13,
             fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "F6_robustness_coefficients.png"), dpi=200, bbox_inches="tight")
plt.close(fig)


# ================================================================
# Save machine-readable results
# ================================================================
rows = []
for (dep, spec), (res, sub) in main_res.items():
    if res is None:
        continue
    for term in ["AITE", "AITE_Post"] + CONTROLS:
        c = coef(res, term)
        if c:
            rows.append({"table": "T2/T4", "dep": dep, "spec": spec, "term": term, **c, "n": len(sub),
                         "firms": sub["ticker"].nunique(), "r2": res.rsquared})
for (key, dep), c in rob.items():
    if c:
        rows.append({"table": "T3", "dep": dep, "spec": key, "term": "exposure_x_post", **c})
pd.DataFrame(rows).to_csv(os.path.join(PANEL_DIR, "sp500_regression_results.csv"), index=False)


# ================================================================
# Text tables (same idea as the REIT table*.txt files)
# ================================================================

def fmt_cell(c):
    return f"{c['b']:+.4f}{stars(c['p'])}" if c else ""


def write_txt():
    lines = ["Table 1. Summary statistics (main sample: non-financial S&P 500 firms)", "-" * 100,
             f"{'Variable':38s}{'Level':>11s}{'N':>7s}{'Mean':>10s}{'SD':>10s}{'Min':>10s}{'Median':>10s}{'Max':>10s}"]
    for _, r in summ_df.iterrows():
        lines.append(f"{r['Variable']:38s}{r['Level']:>11s}{r['N']:>7d}{r['Mean']:>10.4f}{r['SD']:>10.4f}"
                     f"{r['Min']:>10.4f}{r['Median']:>10.4f}{r['Max']:>10.4f}")
    open(os.path.join(REPORT_DIR, "sp500_table1_summary_stats.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    for name, deps, title in (("sp500_table2_main_regressions.txt", DEP_VARS, "Table 2. AITE and firm performance"),
                              ("sp500_table4_sga_regressions.txt", [EXTRA_DEP], "Table 4. AITE and SG&A / Revenue")):
        lines = [title + " (coefficient, SE in parentheses; SEs clustered by firm)", "-" * 110]
        short = {"OER": "OER", "ROA": "ROA", "TobinQ": "TobinQ", "SGA_ratio": "SGA/Rev"}
        head = f"{'':28s}" + "".join(f"{(short[d] + ' (' + str(i + 1) + ')'):>16s}" for d in deps for i in range(3))
        lines.append(head)
        for term in ["AITE", "AITE_Post"] + CONTROLS:
            cs = [coef(main_res[(d, s)][0], term) for d in deps for s, _ in SPECS]
            lines.append(f"{TERM_LABELS[term]:28s}" + "".join(f"{fmt_cell(c):>16s}" for c in cs))
            lines.append(f"{'':28s}" + "".join(f"{('(' + format(c['se'], '.4f') + ')') if c else '':>16s}" for c in cs))
        lines.append(f"{'N':28s}" + "".join(f"{len(main_res[(d, s)][1]):>16d}" for d in deps for s, _ in SPECS))
        lines.append(f"{'Firms':28s}" + "".join(f"{main_res[(d, s)][1]['ticker'].nunique():>16d}" for d in deps for s, _ in SPECS))
        lines.append(f"{'R-squared':28s}" + "".join(f"{main_res[(d, s)][0].rsquared:>16.4f}" for d in deps for s, _ in SPECS))
        lines.append(f"{'Fixed effects':28s}" + "".join(f"{lab.replace(' + Year FE', '+Yr'):>16s}" for d in deps for _, lab in SPECS))
        lines += ["", "* p<0.10 ** p<0.05 *** p<0.01. AITE is standardized; Post = FY2023+, absorbed by year FE."]
        open(os.path.join(REPORT_DIR, name), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    lines = ["Table 3. Robustness: exposure x Post, firm + year FE, controls unless noted", "-" * 110,
             f"{'Check':48s}" + "".join(f"{DEP_LABELS[d][:20]:>22s}" for d in DEP_VARS)]
    for key, lab, *_ in ROBUST:
        lines.append(f"{lab:48s}" + "".join(f"{fmt_cell(rob[(key, d)]):>22s}" for d in DEP_VARS))
        lines.append(f"{'':48s}" + "".join(f"{('(' + format(rob[(key, d)]['se'], '.4f') + ')') if rob[(key, d)] else '':>22s}" for d in DEP_VARS))
    open(os.path.join(REPORT_DIR, "sp500_table3_robustness.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


write_txt()


# ================================================================
# Plain-language reading of the main coefficients (generated from the estimates)
# ================================================================

def describe(dep, spec, term="AITE_Post"):
    c = coef(main_res[(dep, spec)][0], term)
    sig = "significant at 1%" if c["p"] < 0.01 else "significant at 5%" if c["p"] < 0.05 else \
          "significant at 10%" if c["p"] < 0.10 else "not significant"
    return c, sig


def sig_words(p):
    return ("significant at 1%" if p < 0.01 else "significant at 5%" if p < 0.05 else
            "significant at 10%" if p < 0.10 else "not significant")


reading = []
for dep in DEP_VARS:
    c_lvl, s_lvl = describe(dep, "sector", "AITE")
    c_did, s_did = describe(dep, "sector")
    c_fe, s_fe = describe(dep, "firm")
    sd = df[dep].std()
    ev_ = event[dep]
    reading.append(
        f"<li><strong>{DEP_LABELS[dep]}.</strong> Within sectors, one standard deviation more AITE goes with a "
        f"{DEP_LABELS[dep].split(' (')[0]} that is {abs(c_lvl['b']):.4f} {'higher' if c_lvl['b'] > 0 else 'lower'} "
        f"over the whole period ({s_lvl}; outcome SD {sd:.3f}). The AITE x Post coefficient is "
        f"{c_did['b']:+.4f} with sector and year FE ({s_did}) and {c_fe['b']:+.4f} with firm and year FE "
        f"({s_fe}). In the event study the pre-trend test gives p = {ev_['pre_p']:.2f}, and the average "
        f"coefficient is {ev_['pre_mean']:+.4f} before FY2022 and {ev_['post_mean']:+.4f} after "
        f"(difference {sig_words(ev_['diff_p'])}, p = {ev_['diff_p']:.2f}).</li>")
c_s_lvl, _ = describe(EXTRA_DEP, "sector", "AITE")
c_s_fe, s_s_fe = describe(EXTRA_DEP, "firm")
reading.append(
    f"<li><strong>SG&amp;A / Revenue.</strong> Higher-AITE firms spend more on SG&amp;A relative to revenue "
    f"({c_s_lvl['b']:+.4f} per SD within sectors, {sig_words(c_s_lvl['p'])}), which fits a white-collar-heavy "
    f"workforce. After FY2022 the ratio falls slightly more for them ({c_s_fe['b']:+.4f} with firm and year FE, "
    f"{s_s_fe}; N = {len(main_res[(EXTRA_DEP, 'firm')][1]):,} firm-years with SG&amp;A reported).</li>")
aioe_txt = ", ".join(f"{DEP_LABELS[d].split(' (')[0]} {rob[('aioe', d)]['b']:+.4f}{stars(rob[('aioe', d)]['p'])}"
                     for d in DEP_VARS)
horse_txt = ", ".join(f"{DEP_LABELS[d].split(' (')[0]} {rob[('horse_aite', d)]['b']:+.4f}{stars(rob[('horse_aite', d)]['p'])}"
                      for d in DEP_VARS)
reading.append(
    f"<li><strong>Benchmark against AIOE.</strong> LM-AIOE x Post alone: {aioe_txt}. With both interactions in "
    f"one model, AITE x Post is {horse_txt}. The occupation-mix-only AITE behaves like AIOE "
    f"(ROA {rob[('occ', 'ROA')]['b']:+.4f}{stars(rob[('occ', 'ROA')]['p'])}), so the one post-ChatGPT relation in "
    f"the table (ROA) tracks which occupations a firm hires for rather than the task content of its postings.</li>")
plac = ", ".join(f"{DEP_LABELS[d].split(' (')[0]} {rob[('placebo', d)]['b']:+.4f}{stars(rob[('placebo', d)]['p'])}"
                 for d in DEP_VARS)
reading.append(f"<li><strong>Placebo.</strong> Moving Post to FY2019 inside the pre-ChatGPT years gives {plac}.</li>")


# ================================================================
# HTML report (same layout as the REIT validation reports)
# ================================================================

def html_summ():
    rows = "".join(
        f"<tr><td>{r['Variable']}</td><td style='text-align:center'>{r['Level']}</td><td style='text-align:center'>{int(r['N']):,}</td>"
        f"<td style='text-align:right'>{r['Mean']:.4f}</td><td style='text-align:right'>{r['SD']:.4f}</td>"
        f"<td style='text-align:right'>{r['Min']:.4f}</td><td style='text-align:right'>{r['Median']:.4f}</td>"
        f"<td style='text-align:right'>{r['Max']:.4f}</td></tr>" for _, r in summ_df.iterrows())
    return ("<table><thead><tr><th>Variable</th><th>Level</th><th>N</th><th>Mean</th><th>SD</th><th>Min</th>"
            f"<th>Median</th><th>Max</th></tr></thead><tbody>{rows}</tbody></table>")


def html_corr():
    head = "<tr><th>Variable</th>" + "".join(f"<th>({i + 1})</th>" for i in range(len(CORR_VARS))) + "</tr>"
    body = ""
    for i, a in enumerate(CORR_VARS):
        body += f"<tr><td style='text-align:left;font-size:.78rem'>({i + 1}) {CORR_LABELS[a]}</td>"
        for j, b in enumerate(CORR_VARS):
            if i == j:
                body += "<td class='diag'>1.000</td>"
            else:
                p = pvals.loc[a, b]
                body += f"<td class='{cell_class(p)}'>{corr.loc[a, b]:.3f}{stars(p)}</td>"
        body += "</tr>"
    return f"<table class='corr-table'><thead>{head}</thead><tbody>{body}</tbody></table>"


def html_reg(deps):
    out = []
    for dep in deps:
        head = "<tr><th>Variable</th>" + "".join(f"<th style='text-align:center'>({i + 1}) {lab}</th>"
                                                 for i, (_, lab) in enumerate(SPECS)) + "</tr>"
        body = ""
        for term in ["AITE", "AITE_Post"] + CONTROLS:
            rc, rs, has = f"<td style='text-align:left'>{TERM_LABELS[term]}</td>", "<td></td>", False
            for spec, _ in SPECS:
                c = coef(main_res[(dep, spec)][0], term)
                if c:
                    rc += f"<td class='{cell_class(c['p'])}' style='text-align:center'>{c['b']:+.4f}{stars(c['p'])}</td>"
                    rs += f"<td style='text-align:center;color:#6b7280'>({c['se']:.4f})</td>"
                    has = True
                else:
                    rc += "<td style='text-align:center;color:#9ca3af'>absorbed</td>" if term == "AITE" else "<td></td>"
                    rs += "<td></td>"
            if has:
                body += f"<tr>{rc}</tr><tr>{rs}</tr>"
        fn = "<td style='font-weight:600'>N (firm-years)</td>" + "".join(
            f"<td style='text-align:center'>{len(main_res[(dep, s)][1]):,}</td>" for s, _ in SPECS)
        ff = "<td style='font-weight:600'>Firms</td>" + "".join(
            f"<td style='text-align:center'>{main_res[(dep, s)][1]['ticker'].nunique()}</td>" for s, _ in SPECS)
        fr = "<td style='font-weight:600'>R-squared</td>" + "".join(
            f"<td style='text-align:center'>{main_res[(dep, s)][0].rsquared:.4f}</td>" for s, _ in SPECS)
        fa_ = "<td style='font-weight:600'>Adj. R-squared</td>" + "".join(
            f"<td style='text-align:center'>{main_res[(dep, s)][0].rsquared_adj:.4f}</td>" for s, _ in SPECS)
        body += f"<tr style='border-top:2px solid #374151'>{fn}</tr><tr>{ff}</tr><tr>{fr}</tr><tr>{fa_}</tr>"
        out.append(f"""<h3>Dependent variable: {DEP_LABELS[dep]}</h3>
        <table><thead>{head}</thead><tbody>{body}</tbody></table>
        <p style="font-size:.78rem;color:#6b7280;margin-top:.3rem">SEs clustered by firm. * p&lt;0.10 ** p&lt;0.05
        *** p&lt;0.01. AITE is standardized across non-financial firms. Post (FY2023+) is absorbed by the year FE.
        Controls: Leverage, Age, ln(Total Assets), Asset Growth.</p>""")
    return "\n".join(out)


def html_rob():
    head = "<tr><th>Check</th>" + "".join(f"<th style='text-align:center'>{DEP_LABELS[d]}</th>" for d in DEP_VARS) + "</tr>"
    body = ""
    for key, lab, *_ in ROBUST:
        rc, rs = f"<td style='text-align:left'>{lab}</td>", "<td></td>"
        for dep in DEP_VARS:
            c = rob[(key, dep)]
            if c:
                rc += f"<td class='{cell_class(c['p'])}' style='text-align:center'>{c['b']:+.4f}{stars(c['p'])}</td>"
                rs += f"<td style='text-align:center;color:#6b7280'>({c['se']:.4f}) N={c['n']:,}</td>"
            else:
                rc += "<td style='text-align:center;color:#9ca3af'>n/a</td>"
                rs += "<td></td>"
        body += f"<tr>{rc}</tr><tr>{rs}</tr>"
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


def html_flow():
    rows = "".join(f"<tr><td>{s}</td><td style='text-align:right'>{n}</td></tr>" for s, n in log["sample_flow"])
    p = log["panel"]
    rows += (f"<tr><td>with fundamentals in FY2015-2025 (all sectors)</td><td style='text-align:right'>{p['firms']}</td></tr>"
             f"<tr style='font-weight:600'><td>Main sample: non-financial firms</td><td style='text-align:right'>"
             f"{p['nonfinancial_firms']} firms, {len(df):,} firm-years</td></tr>")
    return f"<table><thead><tr><th>Step</th><th>Firms</th></tr></thead><tbody>{rows}</tbody></table>"


def html_check():
    s = log.get("sec_vs_compustat")
    if not s:
        return "<p>No overlap with a Compustat file was available for this source.</p>"
    names = {"at": "Total assets", "revt": "Revenue", "oibdp": "OIBDP", "mkt_equity": "Market equity",
             "TobinQ": "Tobin's Q", "OER": "Operating expense ratio"}
    rows = "".join(f"<tr><td>{names[k]}</td><td style='text-align:center'>{v['n']}</td><td style='text-align:center'>{v['corr']:.3f}</td>"
                   f"<td style='text-align:center'>{v['median_abs_pct_diff']:.2f}%</td><td style='text-align:center'>"
                   f"{v['share_within_5pct'] * 100:.0f}%</td></tr>" for k, v in s.items() if isinstance(v, dict))
    return (f"<p>The SEC-built items are compared with the WRDS Compustat file from the REIT project for the "
            f"{s['firms']} REITs that are also in the S&amp;P 500 sample ({s['firm_years']} firm-years).</p>"
            "<table><thead><tr><th>Item</th><th>N</th><th>Correlation</th><th>Median abs. difference</th>"
            f"<th>Within 5%</th></tr></thead><tbody>{rows}</tbody></table>")


def html_sources():
    cs = fund_log.get("concept_sources", {})
    names = {"src_revt": "Revenue", "src_oiadp": "Operating income", "src_dp": "Depreciation & amortization",
             "src_csho": "Shares outstanding", "src_dltt": "Long-term debt", "src_dlc": "Debt in current liabilities",
             "src_xsga": "SG&A"}
    rows = ""
    for k, lab in names.items():
        if k in cs:
            tot = sum(cs[k].values())
            items = sorted(cs[k].items(), key=lambda kv: -kv[1])
            txt = "; ".join(f"{a if a not in ('None', 'nan') else 'missing'} {100 * b / tot:.0f}%" for a, b in items[:4])
            rows += f"<tr><td>{lab}</td><td style='font-size:.78rem'>{txt}</td></tr>"
    return f"<table><thead><tr><th>Item</th><th>XBRL tag used (share of firm-years)</th></tr></thead><tbody>{rows}</tbody></table>"


fig_tags = {f: f'<div style="margin:1rem 0;text-align:center"><img src="{FIG_SUB}/{f}" style="max-width:100%;border:1px solid #e5e7eb;border-radius:8px"><p style="font-size:.85rem;color:#6b7280;margin-top:.3rem">{cap}</p></div>'
            for f, cap in [("F1_aite_by_sector.png", "Figure 1: Firm-level AITE by GICS sector"),
                           ("F2_aite_distribution.png", "Figure 2: Distribution of firm-level AITE"),
                           ("F3_aite_vs_aioe.png", "Figure 3: AITE vs AIOE, firm level"),
                           ("F4_outcomes_by_aite_tercile.png", "Figure 4: Mean outcomes by AITE tercile"),
                           ("F5_event_study.png", "Figure 5: Event study, AITE x fiscal year"),
                           ("F6_robustness_coefficients.png", "Figure 6: Exposure x Post across robustness checks")]}

src_note = ("Fundamentals: SEC EDGAR XBRL company facts (10-K), prices from Yahoo Finance month-end closes, "
            "CIK and founding year from Wikipedia. Preliminary: swap in WRDS Compustat with "
            "<code>build_sp500_fundamentals.py --source compustat</code>." if log["source"] == "sec"
            else "Fundamentals: WRDS Compustat Fundamentals Annual.")

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>AITE and Firm Performance: S&amp;P 500 Regressions</title>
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
  table {{ width:100%; border-collapse:collapse; font-size:.82rem; margin-top:.5rem; }}
  th {{ background:#f1f5f9; color:#374151; font-weight:600; padding:.55rem .75rem; text-align:left; border:1px solid var(--border); }}
  td {{ padding:.45rem .75rem; border:1px solid var(--border); vertical-align:top; }}
  tr:nth-child(even) td {{ background:#f9fafb; }}
  .corr-table td {{ text-align:center; white-space:nowrap; font-size:.75rem; padding:.35rem .5rem; }}
  .corr-table th {{ text-align:center; font-size:.72rem; padding:.35rem .5rem; }}
  .sig3 {{ color:var(--red); font-weight:700; }} .sig2 {{ color:#d97706; font-weight:600; }} .sig1 {{ color:#15803d; }}
  .diag {{ color:var(--gray); }}
  footer {{ text-align:center; color:var(--gray); font-size:.8rem; margin-top:2rem; padding-top:1rem; border-top:1px solid var(--border); }}
</style></head><body><div class="wrapper">

<header>
  <h1>AITE and Firm Performance: S&amp;P 500 Panel Regressions</h1>
  <p>Does firm-level AI Task Exposure (AITE) relate to operating efficiency, profitability and valuation,
  and did the relationship change after ChatGPT?</p>
  <span class="badge">{df['ticker'].nunique()} non-financial firms</span>
  <span class="badge">{len(df):,} firm-years, FY{years[0]}-{years[-1]}</span>
  <span class="badge">AITE: frozen run, accept 0.80</span>
  <span class="badge">Generated {date.today().strftime('%B %d, %Y')}</span>
</header>

<section>
  <h2>1. Data and Sample</h2>
  <p>Same design as the REIT study: a time-invariant, firm-level exposure measure built from job postings,
  interacted with a post-ChatGPT indicator, in a firm-year panel of fundamentals. AITE comes from the frozen
  S&amp;P 500 run (postings scraped June-September 2026, title-match acceptance 0.80). {src_note}</p>
  <h3>Sample construction</h3>{html_flow()}
  <h3>Variables</h3>
  <table><thead><tr><th>Variable</th><th>Definition</th><th>REIT study</th></tr></thead><tbody>
  <tr><td>AITE</td><td>Firm mean of posting-level AITE, equal-weight taxonomy index; standardized across non-financial firms</td><td>AITD (job-title AITD)</td></tr>
  <tr><td>Post</td><td>1 if fiscal year &ge; 2023 (ChatGPT released 30 Nov 2022)</td><td>same</td></tr>
  <tr><td>Operating Expense Ratio</td><td>(Revenue &minus; OIBDP) / Revenue</td><td>same</td></tr>
  <tr><td>ROA</td><td>OIBDP / Total assets</td><td>FFO / Total assets (REIT-only)</td></tr>
  <tr><td>Tobin's Q</td><td>(Market equity + Debt) / Total assets; market equity = fiscal-year-end price &times; shares</td><td>same</td></tr>
  <tr><td>SG&amp;A / Revenue</td><td>Selling, general and administrative expense / Revenue (extra outcome)</td><td>&ndash;</td></tr>
  <tr><td>Leverage</td><td>(Long-term debt + Debt in current liabilities) / Total assets</td><td>Debt / Common equity</td></tr>
  <tr><td>Age</td><td>Fiscal year &minus; founding year</td><td>Years since IPO</td></tr>
  <tr><td>Log Total Assets, Asset Growth</td><td>ln(assets, $ millions); assets growth over the prior fiscal year</td><td>same</td></tr>
  </tbody></table>
  <p style="font-size:.8rem;color:#6b7280">Outcomes and controls winsorized at the 1st/99th percentiles. Financials are
  excluded from the main sample because revenue and operating income are not comparable for banks and insurers.
  Leverage uses assets rather than equity because several S&amp;P 500 firms have negative book equity.</p>
  <h3>Where the SEC items come from</h3>{html_sources()}
  <h3>Check against Compustat</h3>{html_check()}
</section>

<section>
  <h2>2. Face Validity</h2>
  <p>Does AITE rank sectors and firms the way one would expect?</p>
  {fig_tags['F1_aite_by_sector.png']}{fig_tags['F2_aite_distribution.png']}
</section>

<section>
  <h2>3. External Validity: AITE vs AIOE</h2>
  <div class="formula">AITE_i = alpha + beta * AIOE_i + e_i</div>
  <div class="info">Firm-level Pearson r = {r_aioe:.3f} (p = {p_aioe:.2g}, N = {len(sc)} firms). AIOE here is the
  language-modeling AIOE of the occupations each firm posts for, so both measures share the firm's occupation mix.</div>
  {fig_tags['F3_aite_vs_aioe.png']}
</section>

<section><h2>Table 1: Summary Statistics</h2>{html_summ()}</section>
<section><h2>Pearson Correlation Matrix (firm-years)</h2>
  <div class="info">Significance: <strong class="sig3">***</strong> p&lt;0.01 &nbsp; <strong class="sig2">**</strong> p&lt;0.05 &nbsp; <strong class="sig1">*</strong> p&lt;0.10</div>
  {html_corr()}
</section>

<section>
  <h2>Table 2: AI Task Exposure and Firm Performance</h2>
  <div class="formula">(1)-(2) DepVar_it = b1*AITE_i + b2*(AITE_i x Post_t) + Controls_it + SectorFE (or Sub-industryFE) + YearFE + e_it
(3)     DepVar_it = b2*(AITE_i x Post_t) + Controls_it + FirmFE + YearFE + e_it</div>
  <div class="info">b1 is the level relation between exposure and the outcome over the whole period; b2 is the change
  after ChatGPT. Column (1) is the REIT specification with GICS sector in place of property type.</div>
  {html_reg(DEP_VARS)}
</section>

<section>
  <h2>4. Timing: Raw Trends and Event Study</h2>
  {fig_tags['F4_outcomes_by_aite_tercile.png']}
  <div class="formula">DepVar_it = sum over k != 2022 of g_k*(AITE_i x 1[fyear = k]) + FirmFE + YearFE + e_it</div>
  <div class="info">Joint test that all pre-2022 coefficients are zero: OER p = {event['OER']['pre_p']:.2f},
  ROA p = {event['ROA']['pre_p']:.2f}, Tobin's Q p = {event['TobinQ']['pre_p']:.2f}. A small p-value means
  high- and low-AITE firms were already drifting apart before ChatGPT, which weakens a post-2022 reading.
  Because every coefficient is measured against FY2022, the figure titles also compare the average coefficient
  before and after FY2022: Tobin's Q {event['TobinQ']['pre_mean']:+.3f} vs {event['TobinQ']['post_mean']:+.3f}
  (p = {event['TobinQ']['diff_p']:.2f}). High-AITE firms' Q dipped in FY2022 relative to both the years before
  and the years after, so post-2022 coefficients that differ from zero do not by themselves show a change after ChatGPT.</div>
  {fig_tags['F5_event_study.png']}
</section>

<section>
  <h2>Table 3: Robustness (exposure x Post, firm + year FE)</h2>
  {html_rob()}
  <p style="font-size:.78rem;color:#6b7280;margin-top:.3rem">Each cell is a separate regression with controls (except
  "No controls"). Horse race rows come from one model with both interactions. The placebo moves Post to FY2019 inside
  the pre-ChatGPT years. * p&lt;0.10 ** p&lt;0.05 *** p&lt;0.01.</p>
  {fig_tags['F6_robustness_coefficients.png']}
</section>

<section>
  <h2>Table 4: Channel Check -- SG&amp;A / Revenue</h2>
  {html_reg([EXTRA_DEP])}
</section>

<section>
  <h2>5. Reading the Results</h2>
  <ul>{''.join(reading)}</ul>
  <div class="warn"><strong>Caveats.</strong>
  <ul>
  <li>AITE is measured from 2026 postings, after the treatment date; firms that adopted AI may already post different
  jobs. A pre-2022 exposure (occupation AITE x each firm's pre-2022 occupation mix, experiment E10) is the fix.</li>
  <li>The sample is the 2026 S&amp;P 500, so firms that left the index are missing (survivorship).</li>
  <li>With a continuous exposure, b2 compares more- and less-exposed firms; reading it as a dose-response effect
  needs stronger assumptions than parallel trends (Callaway, Goodman-Bacon and Sant'Anna 2024).</li>
  {"<li>Fundamentals are built from SEC XBRL tags, which vary across firms; see the tag table and the Compustat check in Section 1.</li>" if log["source"] == "sec" else ""}
  </ul></div>
</section>

<footer>AITE: AI Task Exposure from Job Postings of U.S. Public Firms &mdash; S&amp;P 500 panel regressions &mdash; {date.today().strftime('%B %Y')}</footer>
</div></body></html>"""

report_path = os.path.join(REPORT_DIR, "sp500_aite_regression_report.html")
open(report_path, "w", encoding="utf-8").write(html)
print(f"\nSaved: {report_path}")


# ================================================================
# LaTeX tables for the paper (IEEEtran, booktabs)
# ================================================================

def tex_cell(c):
    if not c:
        return ""
    s = stars(c["p"])
    return f"${c['b']:.4f}^{{{s}}}$" if s else f"${c['b']:.4f}$"


def tex_se(c):
    return f"({c['se']:.4f})" if c else ""


def latex():
    L = [f"% Generated by scripts/sp500_aite_regressions.py on {date.today().isoformat()} -- requires booktabs, graphicx",
         f"% Sample: {df['ticker'].nunique()} non-financial S&P 500 firms, {len(df):,} firm-years, FY{years[0]}--{years[-1]}", ""]
    # Table 1
    L += [r"\begin{table}[t]", r"\caption{Summary Statistics}", r"\label{tab:sp500_summary}", r"\centering",
          r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrrrrrr}", r"\toprule",
          r"Variable & N & Mean & SD & Min & Median & Max \\", r"\midrule"]
    for _, r in summ_df.iterrows():
        lab = r["Variable"].replace("&", r"\&").replace("$", r"\$")
        L.append(f"{lab} & {int(r['N']):,} & {r['Mean']:.3f} & {r['SD']:.3f} & {r['Min']:.3f} & {r['Median']:.3f} & {r['Max']:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\par\smallskip\footnotesize Exposures are firm-level (one value per firm); other variables are firm-years. "
          r"Outcomes and controls are winsorized at the 1st and 99th percentiles.", r"\end{table}", ""]
    # Table 2
    L += [r"\begin{table*}[t]", r"\caption{AI Task Exposure and Firm Performance, S\&P 500 (Non-Financial Firms)}",
          r"\label{tab:sp500_main}", r"\centering", r"\resizebox{\linewidth}{!}{%",
          r"\begin{tabular}{l" + "c" * 9 + "}", r"\toprule",
          r" & \multicolumn{3}{c}{Operating Expense Ratio} & \multicolumn{3}{c}{ROA (OIBDP/Assets)} & \multicolumn{3}{c}{Tobin's Q} \\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
          " & " + " & ".join(f"({i})" for i in range(1, 10)) + r" \\", r"\midrule"]
    for term in ["AITE", "AITE_Post"] + CONTROLS:
        cs = [coef(main_res[(d, s)][0], term) for d in DEP_VARS for s, _ in SPECS]
        lab = TERM_LABELS[term].replace(" x ", r" $\times$ ")
        L.append(f"{lab} & " + " & ".join(tex_cell(c) for c in cs) + r" \\")
        L.append(" & " + " & ".join(tex_se(c) for c in cs) + r" \\")
    L += [r"\midrule",
          "Sector FE & " + " & ".join("Yes" if s == "sector" else "No" for _ in DEP_VARS for s, _ in SPECS) + r" \\",
          "Sub-industry FE & " + " & ".join("Yes" if s == "industry" else "No" for _ in DEP_VARS for s, _ in SPECS) + r" \\",
          "Firm FE & " + " & ".join("Yes" if s == "firm" else "No" for _ in DEP_VARS for s, _ in SPECS) + r" \\",
          "Year FE & " + " & ".join("Yes" for _ in range(9)) + r" \\",
          "Observations & " + " & ".join(f"{len(main_res[(d, s)][1]):,}" for d in DEP_VARS for s, _ in SPECS) + r" \\",
          "Firms & " + " & ".join(str(main_res[(d, s)][1]["ticker"].nunique()) for d in DEP_VARS for s, _ in SPECS) + r" \\",
          "$R^2$ & " + " & ".join(f"{main_res[(d, s)][0].rsquared:.3f}" for d in DEP_VARS for s, _ in SPECS) + r" \\",
          r"\bottomrule", r"\end{tabular}}",
          r"\par\smallskip\footnotesize AITE is the firm's mean AI Task Exposure across its scored job postings "
          r"(equal-weight index), standardized across firms. Post $=1$ for fiscal years 2023 and later and is absorbed "
          r"by the year fixed effects; the AITE main effect is absorbed by firm fixed effects in columns (3), (6) and (9). "
          r"Standard errors clustered by firm in parentheses. $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.",
          r"\end{table*}", ""]
    # Table 3
    L += [r"\begin{table}[t]", r"\caption{Robustness: Exposure $\times$ Post with Firm and Year Fixed Effects}",
          r"\label{tab:sp500_robust}", r"\centering", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lccc}",
          r"\toprule", r"Check & OER & ROA & Tobin's Q \\", r"\midrule"]
    for key, lab, *_ in ROBUST:
        lab_t = lab.replace("&", r"\&").replace(" x ", r" $\times$ ").replace("FY2015-2022", "FY2015--2022").replace("FY2020-2021", "FY2020--2021")
        L.append(f"{lab_t} & " + " & ".join(tex_cell(rob[(key, d)]) if rob[(key, d)] else "--" for d in DEP_VARS) + r" \\")
        L.append(" & " + " & ".join(tex_se(rob[(key, d)]) for d in DEP_VARS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\par\smallskip\footnotesize Each cell is a separate regression with controls (except ``No controls''); "
          r"horse-race rows come from one model with both interactions. Standard errors clustered by firm. "
          r"$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.", r"\end{table}", ""]
    # Figures
    for f, cap, lab in [("F5_event_study.png", "Event study: coefficients on AITE $\\times$ fiscal year (base FY2022), firm and year fixed effects, 95\\% confidence intervals.", "fig:sp500_event"),
                        ("F4_outcomes_by_aite_tercile.png", "Mean outcomes by AITE tercile. The dashed line separates FY2022 from FY2023, the first post-ChatGPT fiscal year.", "fig:sp500_trends"),
                        ("F1_aite_by_sector.png", "Firm-level AITE by GICS sector.", "fig:sp500_sector"),
                        ("F3_aite_vs_aioe.png", "Firm-level AITE versus language-modeling AIOE.", "fig:sp500_aioe")]:
        env = "figure*" if f.startswith(("F4", "F5")) else "figure"
        width = r"\linewidth" if env == "figure*" else r"\columnwidth"
        L += [rf"\begin{{{env}}}[t]", r"\centering", rf"\includegraphics[width={width}]{{{FIG_SUB}/{f}}}",
              rf"\caption{{{cap}}}", rf"\label{{{lab}}}", rf"\end{{{env}}}", ""]
    open(os.path.join(REPORT_DIR, "sp500_aite_regression_tables.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")


latex()
print(f"Saved: {os.path.join(REPORT_DIR, 'sp500_aite_regression_tables.tex')}")
print("Done.")
