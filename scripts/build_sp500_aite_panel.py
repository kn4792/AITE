"""
Build S&P 500 Firm-Year AITE Panel
==================================
Merges the firm-level AI Task Exposure (AITE) measure with the annual
fundamentals panel (build_sp500_fundamentals.py) to produce the dataset
for the AITE x Post regressions. Mirrors the REIT pipeline
(Capstone/reit-sentiment-analysis/scripts/build_yearly_aitd_panel.py).

Exposure is firm-specific and time-invariant (built from the June-September
2026 postings, frozen run with --accept 0.80). Post = 1 for fiscal years
2023 and later (ChatGPT launched 30 November 2022).

Sample rules (logged in sp500_panel_log.json):
  * CEG dropped: its postings and reviews were scraped from Constellation
    Brands' Glassdoor pages (see ceg-stz bug); the frozen firm file still has them
  * at least --min-scored scored postings per firm (default 10)
  * one row per company (CIK): dual-class tickers keep the share class with
    more scored postings (e.g. GOOG over GOOGL)
  * fiscal years 2015-2025
  * Financials are kept in the file but flagged; the regressions exclude them
    from the operating outcomes (revenue and operating income are not
    comparable for banks and insurers)

Exposures are standardized (z-scores) across the non-financial firms, so
coefficients read "per one standard deviation of exposure".
Outcomes and controls are winsorized at the 1st/99th percentiles, as in the
REIT panel.

Inputs:
  data/processed/sp500_aite/firm_level_aite.csv
  data/processed/sp500_panel/sp500_fundamentals_<source>.csv
Outputs:
  data/processed/sp500_panel/firm_year_aite_panel.csv
  data/processed/sp500_panel/sp500_panel_log.json
  data/processed/sp500_panel/sec_vs_compustat_check.csv   (REIT overlap check)
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AITE_FIRM_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "sp500_aite", "firm_level_aite.csv")
PANEL_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "sp500_panel")
REIT_COMPUSTAT = os.path.join(PROJECT_ROOT, "Capstone", "reit-sentiment-analysis", "data", "raw", "tics_fundamentals.csv")

CHATGPT_POST_FYEAR = 2023
YEARS = (2015, 2025)
DROP_TICKERS = {"CEG": "postings/reviews scraped from Constellation Brands' Glassdoor pages"}
EXPOSURES = {   # panel name: column in the firm file
    "AITE": "AITE_eq_mean",          # equal-weight index (team's primary)
    "AITE_pca": "AITE_mean",         # PCA-weighted index
    "AITE_occ": "AITE_occ_eq_mean",  # occupation-mix only: O*NET profiles of the posted occupations
    "AIOE": "LM_AIOE_mean",          # Felten et al. language-modeling AIOE of the posted occupations
}
WINSOR = ["OER", "ROA", "TobinQ", "SGA_ratio", "Leverage", "AssetGrowth"]


def winsorize(s, lo=0.01, hi=0.99):
    a, b = s.quantile(lo), s.quantile(hi)
    return s.clip(a, b), int(((s < a) | (s > b)).sum())


def sec_vs_compustat(fund):
    """Compare SEC-built items with the Compustat REIT file for overlapping firm-years."""
    if not os.path.exists(REIT_COMPUSTAT):
        return None, {}
    cs = pd.read_csv(REIT_COMPUSTAT, low_memory=False)
    cs["fdate"] = pd.to_datetime(cs["fdate"], errors="coerce")
    cs = cs.sort_values(["tic", "fyear", "fdate"]).drop_duplicates(["tic", "fyear"], keep="last")
    cs["mkt_equity_cs"] = cs["prcc_f"] * cs["csho"]
    cs["TobinQ_cs"] = (cs["mkt_equity_cs"] + cs["dltt"].fillna(0) + cs["dlc"].fillna(0)) / cs["at"]
    cs["OER_cs"] = (cs["revt"] - cs["oibdp"]) / cs["revt"]
    m = fund.merge(cs[["tic", "fyear", "at", "revt", "oibdp", "mkt_equity_cs", "TobinQ_cs", "OER_cs"]]
                   .rename(columns={"tic": "ticker", "at": "at_cs", "revt": "revt_cs", "oibdp": "oibdp_cs"}),
                   on=["ticker", "fyear"], how="inner")
    if m.empty:
        return None, {}
    out = {"firms": int(m["ticker"].nunique()), "firm_years": int(len(m))}
    pairs = [("at", "at_cs", 1e6), ("revt", "revt_cs", 1e6), ("oibdp", "oibdp_cs", 1e6),
             ("mkt_equity", "mkt_equity_cs", 1e6), ("TobinQ", "TobinQ_cs", 1), ("OER", "OER_cs", 1)]
    for a, b, scale in pairs:
        x, y = m[a] / scale, m[b]
        ok = x.notna() & y.notna() & (y != 0)
        if ok.sum() < 5:
            continue
        rel = ((x[ok] - y[ok]).abs() / y[ok].abs())
        out[a] = {"n": int(ok.sum()), "corr": round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 4),
                  "median_abs_pct_diff": round(float(rel.median() * 100), 2),
                  "share_within_5pct": round(float((rel <= 0.05).mean()), 3)}
    return m, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sec", "compustat"], default="sec")
    ap.add_argument("--min-scored", type=int, default=10)
    args = ap.parse_args()
    log = {"source": args.source, "min_scored": args.min_scored, "post_from_fyear": CHATGPT_POST_FYEAR}

    print("=" * 72)
    print("Build S&P 500 Firm-Year AITE Panel")
    print("=" * 72)
    firms = pd.read_csv(AITE_FIRM_PATH)
    fund = pd.read_csv(os.path.join(PANEL_DIR, f"sp500_fundamentals_{args.source}.csv"), dtype={"cik": str})
    log["aite_firms"] = int(len(firms))
    print(f"AITE firm file: {len(firms)} firms | fundamentals: {len(fund):,} firm-years, {fund['ticker'].nunique()} firms")

    # --- firm-level filters ---
    flow = [("AITE firm file", len(firms))]
    firms = firms[firms["AITE_eq_mean"].notna()]
    flow.append(("with an AITE score", len(firms)))
    firms = firms[~firms["ticker"].isin(DROP_TICKERS)]
    flow.append(("after dropping CEG (scrape error)", len(firms)))
    firms = firms[firms["n_scored"] >= args.min_scored]
    flow.append((f"with >= {args.min_scored} scored postings", len(firms)))
    ciks = fund.groupby("ticker")["cik"].first()
    firms = firms.assign(cik=firms["ticker"].map(ciks))
    no_fund = sorted(firms.loc[firms["cik"].isna(), "ticker"])
    firms = firms[firms["cik"].notna()]
    flow.append(("matched to SEC fundamentals", len(firms)))
    dual = firms[firms.duplicated("cik", keep=False)].sort_values(["cik", "n_scored"], ascending=[True, False])
    firms = firms.sort_values("n_scored", ascending=False).drop_duplicates("cik", keep="first")
    flow.append(("one row per company (dual-class merged)", len(firms)))
    log["sample_flow"] = flow
    log["no_fundamentals"] = no_fund
    log["dual_class_kept_dropped"] = dual[["ticker", "cik", "n_scored"]].to_dict("records")
    for step, n in flow:
        print(f"  {step:45s} {n}")

    firms["financial"] = (firms["gics_sector"] == "Financials").astype(int)
    keep = ["ticker", "cik", "name", "gics_sector", "industry", "financial", "n_scored", "n_postings",
            "share_scored", "n_occupations"] + list(EXPOSURES.values())
    firms = firms[keep].rename(columns={v: k for k, v in EXPOSURES.items()})
    nonfin = firms["financial"] == 0
    for k in EXPOSURES:   # standardize across the non-financial firms
        mu, sd = firms.loc[nonfin, k].mean(), firms.loc[nonfin, k].std()
        firms[k + "_raw"] = firms[k]
        firms[k] = (firms[k] - mu) / sd
        log[f"{k}_mean_sd_nonfin"] = [round(float(mu), 5), round(float(sd), 5)]

    # --- firm-year panel ---
    f = fund[(fund["fyear"] >= YEARS[0]) & (fund["fyear"] <= YEARS[1])].copy()
    f = f.drop(columns=[c for c in ["cik", "conm"] if c in f.columns])
    panel = firms.merge(f, on="ticker", how="inner")
    panel["Post"] = (panel["fyear"] >= CHATGPT_POST_FYEAR).astype(int)
    for k in EXPOSURES:
        panel[f"{k}_Post"] = panel[k] * panel["Post"]

    # winsorize on the non-financial firm-years (the estimation sample for operating outcomes)
    wlog = {}
    nf = panel["financial"] == 0
    for c in WINSOR:
        lo, hi = panel.loc[nf, c].quantile(0.01), panel.loc[nf, c].quantile(0.99)
        n = int((nf & ((panel[c] < lo) | (panel[c] > hi))).sum())
        panel.loc[nf, c] = panel.loc[nf, c].clip(lo, hi)
        if c == "TobinQ":   # Q is also used with financials included: winsorize them on their own
            fn = panel["financial"] == 1
            panel.loc[fn, c] = panel.loc[fn, c].clip(panel.loc[fn, c].quantile(0.01), panel.loc[fn, c].quantile(0.99))
        wlog[c] = {"n_clipped_nonfin": n, "bounds": [round(float(lo), 4), round(float(hi), 4)]}
    log["winsorized"] = wlog

    panel = panel.sort_values(["ticker", "fyear"])
    out = os.path.join(PANEL_DIR, "firm_year_aite_panel.csv")
    panel.to_csv(out, index=False)
    log["panel"] = {"firm_years": int(len(panel)), "firms": int(panel["ticker"].nunique()),
                    "nonfinancial_firms": int(panel.loc[nf, "ticker"].nunique()),
                    "years": [int(panel["fyear"].min()), int(panel["fyear"].max())],
                    "post_firm_years": int(panel["Post"].sum())}
    cov = {v: int(panel.loc[nf, v].notna().sum()) for v in ["OER", "ROA", "TobinQ", "SGA_ratio", "Leverage",
                                                            "Age", "ln_at", "AssetGrowth"]}
    log["coverage_nonfin"] = cov
    print(f"\nPanel: {len(panel):,} firm-years | {panel['ticker'].nunique()} firms "
          f"({panel.loc[nf, 'ticker'].nunique()} non-financial) | FY{panel['fyear'].min()}-{panel['fyear'].max()}")
    print("Non-financial coverage:", cov)

    chk, summ = sec_vs_compustat(fund) if args.source == "sec" else (None, {})
    if chk is not None:
        chk.to_csv(os.path.join(PANEL_DIR, "sec_vs_compustat_check.csv"), index=False)
        log["sec_vs_compustat"] = summ
        print("SEC vs Compustat (REIT overlap):", json.dumps(summ))
    with open(os.path.join(PANEL_DIR, "sp500_panel_log.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2, default=str)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
