"""
Build S&P 500 Firm-Year Fundamentals
====================================
Annual fundamentals for the S&P 500 firms in the AITE sample, in the same
variable definitions as the REIT panel (Capstone/reit-sentiment-analysis/
scripts/build_firm_year_panel.py), so the AITE regressions can mirror the
REIT regressions.

Two sources, same output columns:

  --source sec        (default) free, public data:
                        * 10-K financial statement facts from SEC EDGAR XBRL
                          (data.sec.gov/api/xbrl/companyfacts)
                        * month-end share prices and split history from the
                          Yahoo Finance chart endpoint (for market value)
                        * CIK, GICS classification and founding year from the
                          Wikipedia "List of S&P 500 companies" table
  --source compustat  a WRDS Compustat Fundamentals Annual export with the
                      same columns as the REIT file tics_fundamentals.csv
                      (tic, datadate, fyear, at, ceq, dlc, dltt, oibdp, revt,
                      xsga, prcc_f, csho, ipodate, fdate). Pass it with
                      --compustat-file. This script writes the ticker list
                      to upload to WRDS (wrds_ticker_list.txt).

Variables (REIT definitions, adapted to non-REIT firms):
  OER          (Revenue - OIBDP) / Revenue          operating expense ratio
  ROA          OIBDP / Total Assets                 replaces FFO/Assets (REIT-only)
  TobinQ       (Market Equity + Debt) / Total Assets
  SGA_ratio    SG&A / Revenue                       extra outcome (overhead)
  Leverage     Debt / Total Assets
  ln_at        log(Total Assets, $ millions)
  AssetGrowth  Assets_t / Assets_{t-1} - 1
  Age          fiscal year - founding year (REIT: years since IPO)
  fyear        Compustat convention: year of fiscal year end if the FYE
               month is June or later, otherwise that year minus one

Outputs (data/processed/sp500_panel/):
  sp500_constituents_wiki.csv      ticker, CIK, GICS, founding year
  sp500_fundamentals_<source>.csv  firm-year panel (raw items + variables)
  sp500_fundamentals_<source>_log.json  coverage and source counts
  wrds_ticker_list.txt             tickers for a WRDS Compustat query

Raw downloads are cached (data/raw/sec_companyfacts, data/raw/yahoo_monthly),
so reruns do not hit the servers again. Requests carry a generic user agent
and no personal information.

Run (Anaconda Python on Windows: put <anaconda>\\Library\\bin on PATH first
so the ssl module loads):
  python -I scripts/build_sp500_fundamentals.py
  python -I scripts/build_sp500_fundamentals.py --source compustat --compustat-file data/raw/sp500_compustat.csv
"""

import argparse
import gzip
import io
import json
import os
import re
import ssl
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AITE_FIRM_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "sp500_aite", "firm_level_aite.csv")
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "sp500_panel")
SEC_CACHE = os.path.join(PROJECT_ROOT, "data", "raw", "sec_companyfacts")
YAHOO_CACHE = os.path.join(PROJECT_ROOT, "data", "raw", "yahoo_monthly")

USER_AGENT = "AITE-academic-research-script/1.0 (university research; non-commercial)"
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_PAGE = "List_of_S&P_500_companies"
CONFIG_DATE = "2026-06-08"   # date the S&P 500 config for the AITE scrape was built
# Predecessor registrants whose 10-K history belongs to a current ticker (merged or renamed entities)
CIK_ALIASES = {"PSKY": [("0000813828", "Paramount Global (formerly CBS/ViacomCBS)")]}
FYEAR_MIN, FYEAR_MAX = 2014, 2025   # 2014 is kept only to compute 2015 asset growth

# ---------------------------------------------------------------------------
# XBRL concept fallbacks (first available wins unless noted)
# ---------------------------------------------------------------------------
# Total-revenue tags first. Contract revenue (ASC 606) can exceed total revenue when a firm
# books derivative losses in revenue (e.g. NextEra 2022), so it is not used ahead of totals.
REV_PRIORITY = [
    "Revenues", "RegulatedAndUnregulatedOperatingRevenue", "RevenuesNetOfInterestExpense",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet", "ElectricUtilityRevenue", "HealthCareOrganizationRevenue",
    "RealEstateRevenueNet", "OperatingLeasesIncomeStatementLeaseRevenue", "OilAndGasRevenue",
]
REV_PARTS = ["SalesRevenueGoodsNet", "SalesRevenueServicesNet"]   # summed when no total is tagged
OPINC = ["OperatingIncomeLoss"]
COSTS = ["CostsAndExpenses"]
PRETAX = ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
          "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"]
INTEXP = ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"]
DA = ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
      "DepreciationAndAmortization", "DepreciationAmortizationAndOther"]
DEPR_ONLY = ["Depreciation", "RealEstateAccumulatedDepreciationDepreciationExpense"]
AMORT = ["AmortizationOfIntangibleAssets", "FiniteLivedIntangibleAssetsAmortizationExpense"]
NI = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
SGA = ["SellingGeneralAndAdministrativeExpense"]
GA, SM = ["GeneralAndAdministrativeExpense"], ["SellingAndMarketingExpense"]
RND = ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"]
AT = ["Assets"]
CEQ = ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]
DLTT = ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"]
LTD_TOTAL = ["LongTermDebt"]
DLC = ["DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"]
DLC_PARTS = ["LongTermDebtCurrent", "ShortTermBorrowings", "CommercialPaper"]
SHARES_BS = ["CommonStockSharesOutstanding"]
SHARES_AVG = ["WeightedAverageNumberOfSharesOutstandingBasic"]


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
_CTX = ssl.create_default_context()


def http_get(url, retries=4, pause=1.0):
    last = None
    for k in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(req, timeout=60, context=_CTX) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return raw
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 404:
                return None
            time.sleep(pause * (2 ** k))
        except Exception as e:  # timeouts, resets
            last = e
            time.sleep(pause * (2 ** k))
    raise RuntimeError(f"GET failed after {retries} tries: {url} ({last})")


# ---------------------------------------------------------------------------
# 1. Constituents (CIK, GICS, founding year) from Wikipedia
# ---------------------------------------------------------------------------

def wiki_table(oldid=None):
    params = {"action": "parse", "prop": "text", "format": "json", "formatversion": "2"}
    if oldid:
        params["oldid"] = str(oldid)
    else:
        params["page"] = WIKI_PAGE
    raw = http_get(WIKI_API + "?" + urllib.parse.urlencode(params))
    html = json.loads(raw)["parse"]["text"]
    tab = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    tab.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in tab.columns]
    return tab


def wiki_revision_before(day):
    params = {"action": "query", "prop": "revisions", "titles": WIKI_PAGE, "rvlimit": "1",
              "rvstart": f"{day}T00:00:00Z", "rvdir": "older", "rvprop": "ids|timestamp", "format": "json"}
    raw = json.loads(http_get(WIKI_API + "?" + urllib.parse.urlencode(params)))
    page = next(iter(raw["query"]["pages"].values()))
    rev = page["revisions"][0]
    return rev["revid"], rev["timestamp"]


def founded_year(s):
    m = re.search(r"(1[5-9]\d\d|20[0-2]\d)", str(s))
    return int(m.group(1)) if m else np.nan


def load_constituents():
    path = os.path.join(OUT_DIR, "sp500_constituents_wiki.csv")
    if os.path.exists(path):
        return pd.read_csv(path, dtype={"cik": str})
    print("  Wikipedia: current constituents table")
    cur = wiki_table()
    revid, ts = wiki_revision_before(CONFIG_DATE)
    print(f"  Wikipedia: revision {revid} ({ts}), the list as of the AITE config date")
    old = wiki_table(oldid=revid)
    rows = []
    for src, tab in (("current", cur), (f"rev{revid}", old)):
        for _, r in tab.iterrows():
            rows.append({"ticker": str(r["Symbol"]).strip(), "security": r["Security"],
                         "gics_sector_wiki": r["GICS Sector"], "gics_sub_industry_wiki": r["GICS Sub-Industry"],
                         "cik": str(int(r["CIK"])).zfill(10), "founded_raw": r.get("Founded", np.nan),
                         "founded_year": founded_year(r.get("Founded", np.nan)), "wiki_source": src})
    # keep every (ticker, CIK) pair: a firm that moved into a new holding company has a new CIK
    # in the current table but its 10-K history sits under the old CIK (e.g. ExxonMobil)
    out = pd.DataFrame(rows).drop_duplicates(["ticker", "cik"], keep="first")
    out.to_csv(path, index=False)
    print(f"  Saved {out['ticker'].nunique()} tickers ({len(out)} ticker-CIK pairs) -> {path}")
    return out


# ---------------------------------------------------------------------------
# 2. SEC XBRL company facts -> annual items
# ---------------------------------------------------------------------------

def fetch_companyfacts(cik):
    os.makedirs(SEC_CACHE, exist_ok=True)
    path = os.path.join(SEC_CACHE, f"CIK{cik}.json.gz")
    if os.path.exists(path):
        with gzip.open(path, "rb") as f:
            return json.loads(f.read())
    raw = http_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
    time.sleep(0.15)   # SEC fair access: at most 10 requests per second
    if raw is None:
        return None
    with gzip.open(path, "wb") as f:
        f.write(raw)
    return json.loads(raw)


def _facts(cf, concept, unit="USD", taxonomy="us-gaap"):
    try:
        items = cf["facts"][taxonomy][concept]["units"][unit]
    except KeyError:
        return []
    return [x for x in items if str(x.get("form", "")).startswith("10-K")]


def _d(s):
    return datetime.strptime(s, "%Y-%m-%d").date()


def annual_flows(cf, concept, unit="USD"):
    """{fiscal year end date: (value, filed)} from annual (~1 year) facts in 10-K filings.
    The earliest filing is kept, i.e. the value as first reported."""
    out = {}
    for x in _facts(cf, concept, unit):
        if x.get("fp") != "FY" or "start" not in x:
            continue
        days = (_d(x["end"]) - _d(x["start"])).days
        if not 340 <= days <= 380:
            continue
        e = _d(x["end"])
        if e not in out or x["filed"] < out[e][1]:
            out[e] = (float(x["val"]), x["filed"])
    return out


def instants(cf, concept, unit="USD", taxonomy="us-gaap"):
    """{date: (value, filed)} from instant facts in 10-K filings (earliest filing kept)."""
    out = {}
    for x in _facts(cf, concept, unit, taxonomy):
        if "start" in x:
            continue
        e = _d(x["end"])
        if e not in out or x["filed"] < out[e][1]:
            out[e] = (float(x["val"]), x["filed"])
    return out


def near(d, fye, tol=10):
    """Value for date fye, or for the closest date within tol days (52/53-week years can
    put one concept's period end a few days from another's)."""
    if fye in d:
        return d[fye]
    best = min(d, key=lambda e: abs((e - fye).days), default=None)
    return d[best] if best is not None and abs((best - fye).days) <= tol else None


def first_flow(cf, concepts, fye):
    for c in concepts:
        v = near(annual_flows(cf, c), fye)
        if v is not None:
            return v[0], c
    return np.nan, None


def first_instant(cf, concepts, fye, unit="USD"):
    for c in concepts:
        v = near(instants(cf, c, unit), fye)
        if v is not None:
            return v[0], c, v[1]
    return np.nan, None, None


def to_fyear(d):
    return d.year if d.month >= 6 else d.year - 1


def fiscal_year_ends(cf):
    """Fiscal year end dates: union of the period ends of annual income and revenue facts
    (firms switch tags over time, e.g. Caterpillar's NetIncomeLoss stops in 2011).
    Per fiscal year, the end date reported by the most tags wins (the later one on ties)."""
    votes = {}
    for c in NI + OPINC + REV_PRIORITY:
        for e in annual_flows(cf, c):
            votes.setdefault(to_fyear(e), {}).setdefault(e, 0)
            votes[to_fyear(e)][e] += 1
    return {fy: max(v.items(), key=lambda kv: (kv[1], kv[0]))[0]
            for fy, v in votes.items() if FYEAR_MIN <= fy <= FYEAR_MAX}


def extract_firm(cf):
    rows = []
    for fy, fye in sorted(fiscal_year_ends(cf).items()):
        r = {"fyear": fy, "fye": fye.isoformat()}
        # revenue: first total-revenue tag in priority order; else goods + services
        r["revt"], r["src_revt"] = first_flow(cf, REV_PRIORITY, fye)
        if np.isnan(r["revt"]):
            parts = [first_flow(cf, [c], fye)[0] for c in REV_PARTS]
            if any(not np.isnan(p) for p in parts):
                r["revt"], r["src_revt"] = float(np.nansum(parts)), "Goods+Services"
        # operating income
        oi, src = first_flow(cf, OPINC, fye)
        if np.isnan(oi) and not np.isnan(r["revt"]):
            costs, _ = first_flow(cf, COSTS, fye)
            if not np.isnan(costs):
                oi, src = r["revt"] - costs, "Revenue-CostsAndExpenses"
        if np.isnan(oi):
            pt, _ = first_flow(cf, PRETAX, fye)
            ie, _ = first_flow(cf, INTEXP, fye)
            if not np.isnan(pt):
                oi, src = pt + (0.0 if np.isnan(ie) else ie), "Pretax+InterestExpense"
        r["oiadp"], r["src_oiadp"] = oi, src
        # depreciation and amortization
        da, src = first_flow(cf, DA, fye)
        if np.isnan(da):
            dep, _ = first_flow(cf, DEPR_ONLY, fye)
            if not np.isnan(dep):
                am, _ = first_flow(cf, AMORT, fye)
                da, src = dep + (0.0 if np.isnan(am) else am), "Depreciation(+Amortization)"
        r["dp"], r["src_dp"] = da, src
        r["oibdp"] = oi + da if not (np.isnan(oi) or np.isnan(da)) else np.nan
        r["ni"], _ = first_flow(cf, NI, fye)
        sga, src = first_flow(cf, SGA, fye)
        if np.isnan(sga):
            ga, _ = first_flow(cf, GA, fye)
            sm, _ = first_flow(cf, SM, fye)
            if not np.isnan(ga) and not np.isnan(sm):
                sga, src = ga + sm, "G&A+S&M"
        r["xsga"], r["src_xsga"] = sga, src
        r["xrd"], _ = first_flow(cf, RND, fye)
        # balance sheet at fiscal year end
        r["at"], _, _ = first_instant(cf, AT, fye)
        r["ceq"], _, _ = first_instant(cf, CEQ, fye)
        dltt, src, _ = first_instant(cf, DLTT, fye)
        if np.isnan(dltt):
            ltd, _, _ = first_instant(cf, LTD_TOTAL, fye)
            if not np.isnan(ltd):
                cur, _, _ = first_instant(cf, ["LongTermDebtCurrent"], fye)
                dltt, src = ltd - (0.0 if np.isnan(cur) else cur), "LongTermDebt-Current"
        r["dltt"], r["src_dltt"] = dltt, src
        dlc, src, _ = first_instant(cf, DLC, fye)
        if np.isnan(dlc):
            parts = [first_instant(cf, [c], fye)[0] for c in DLC_PARTS]
            if any(not np.isnan(p) for p in parts):
                dlc, src = float(np.nansum(parts)), "sum(LTDCurrent,STBorrowings,CP)"
        r["dlc"], r["src_dlc"] = dlc, src
        # share-count candidates; the choice is made once the price is known (choose_shares)
        bs_val, _, bs_filed = first_instant(cf, SHARES_BS, fye, unit="shares")
        cover = [(e, v) for e, v in instants(cf, "EntityCommonStockSharesOutstanding", "shares", "dei").items()
                 if 0 <= (e - fye).days <= 150]
        cv, cfiled = (min(cover)[1] if cover else (np.nan, None))
        wv = near(annual_flows(cf, SHARES_AVG[0], unit="shares"), fye)
        r["share_cands"] = [(bs_val, SHARES_BS[0], bs_filed),
                            (cv, "dei:EntityCommonStockSharesOutstanding", cfiled),
                            (wv[0] if wv else np.nan, SHARES_AVG[0], wv[1] if wv else None)]
        # public float (sanity check for market value): as of mid fiscal year, reported in this FY's 10-K
        fl = [(e, v) for e, v in instants(cf, "EntityPublicFloat", "USD", "dei").items()
              if 0 <= (fye - e).days <= 300]
        r["public_float"] = max(fl)[1][0] if fl else np.nan
        rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# 3. Yahoo monthly prices (split-adjusted) and split history
# ---------------------------------------------------------------------------

def fetch_yahoo(ticker):
    os.makedirs(YAHOO_CACHE, exist_ok=True)
    sym = ticker.replace(".", "-")
    path = os.path.join(YAHOO_CACHE, f"{sym}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    p1 = int(datetime(2013, 1, 1, tzinfo=timezone.utc).timestamp())
    p2 = int(datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}"
           f"?period1={p1}&period2={p2}&interval=1mo&events=split")
    raw = http_get(url)
    time.sleep(0.4)
    if raw is None:
        return None
    data = json.loads(raw)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def yahoo_series(data):
    """Monthly close (split-adjusted, by year-month) and list of (split date, ratio)."""
    res = data["chart"]["result"][0]
    ts = res.get("timestamp") or []
    close = res["indicators"]["quote"][0].get("close") or []
    closes = {}
    for t, c in zip(ts, close):
        if c is None:
            continue
        d = datetime.fromtimestamp(t, tz=timezone.utc).date()
        closes[(d.year, d.month)] = float(c)
    splits = []
    for s in (res.get("events", {}) or {}).get("splits", {}).values():
        if s.get("denominator"):
            splits.append((datetime.fromtimestamp(s["date"], tz=timezone.utc).date(),
                           float(s["numerator"]) / float(s["denominator"])))
    return closes, sorted(splits)


def market_equity(closes, splits, fye, shares, shares_filed):
    """Price at fiscal year end x shares outstanding.
    Yahoo closes are split-adjusted; multiply back by the splits after the date the share
    count was filed (10-K share counts are restated for splits made before filing)."""
    c = closes.get((fye.year, fye.month))
    if c is None or np.isnan(shares):
        return np.nan, np.nan
    ref = _d(shares_filed) if shares_filed else fye
    factor = float(np.prod([r for d, r in splits if d > ref])) if splits else 1.0
    price = c * factor
    return price, price * shares


def choose_shares(cands, closes, splits, fye, assets):
    """Pick the share count. Several filers tag one of the three sources at the wrong scale
    (thousands, millions, or x1000: Garmin, ConocoPhillips, McDonald's, Carnival), so:
      1. drop candidates whose implied market equity is outside 0.005-100x total assets;
      2. among the rest, take the one that agrees (within 1.5x) with the most other candidates;
      3. break ties by source: balance sheet, then cover page, then weighted-average basic."""
    ok = []
    for rank, (val, src, filed) in enumerate(cands):
        if val is None or np.isnan(val) or val <= 0:
            continue
        price, me = market_equity(closes, splits, fye, val, filed)
        if not np.isnan(me) and assets and assets > 0 and not 0.005 <= me / assets <= 100:
            continue
        ok.append((rank, val, src, filed, price, me))
    if not ok:
        return np.nan, None, None, np.nan, np.nan
    def support(x):
        return sum(1 for y in ok if 1 / 1.5 <= x[1] / y[1] <= 1.5)
    best = max(ok, key=lambda x: (support(x), -x[0]))
    _, val, src, filed, price, me = best
    return val, src, filed, price, me


# ---------------------------------------------------------------------------
# 4. Variables (REIT definitions)
# ---------------------------------------------------------------------------

def add_variables(df):
    m = 1e6 if df.attrs.get("units") == "usd" else 1.0   # SEC values are in dollars; Compustat in $ millions
    df = df.sort_values(["ticker", "fyear"]).copy()
    # an S&P 500 firm with under $50 million of assets is a tagging error (e.g. Linde 2017: $9.2M)
    tiny = df["at"] < 50 * m
    df.attrs["assets_dropped"] = df.loc[tiny, ["ticker", "fyear"]].values.tolist()
    df.loc[tiny, "at"] = np.nan
    df["debt"] = df["dltt"].fillna(0) + df["dlc"].fillna(0)
    df["OER"] = (df["revt"] - df["oibdp"]) / df["revt"]
    df["ROA"] = df["oibdp"] / df["at"]
    df["TobinQ"] = (df["mkt_equity"] + df["debt"]) / df["at"]
    df["SGA_ratio"] = df["xsga"] / df["revt"]
    df["Leverage"] = df["debt"] / df["at"]
    df["ln_at"] = np.log((df["at"] / m).where(df["at"] > 0))
    df["at_lag"] = df.groupby("ticker")["at"].shift(1)
    lag_ok = df.groupby("ticker")["fyear"].diff() == 1
    df["AssetGrowth"] = np.where(lag_ok, df["at"] / df["at_lag"] - 1, np.nan)
    df["Age"] = (df["fyear"] - df["founded_year"]).clip(lower=0)
    for c in ["OER", "ROA", "TobinQ", "SGA_ratio", "Leverage", "AssetGrowth"]:
        bad = (df["revt"] <= 0) if c in ("OER", "SGA_ratio") else ~(df["at"] > 0)
        df.loc[bad, c] = np.nan
    df.loc[~(df["at_lag"] > 0), "AssetGrowth"] = np.nan
    # impossible Q values signal a units error in a tag; drop them before any winsorizing
    bad_q = (df["TobinQ"] < 0.03) | (df["TobinQ"] > 60)
    df.attrs["tobinq_dropped"] = df.loc[bad_q, ["ticker", "fyear", "TobinQ"]].round(3).values.tolist()
    df.loc[bad_q, ["TobinQ", "mkt_equity"]] = np.nan
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_sec(firms, cons):
    rows, log = [], {"no_cik": [], "no_companyfacts": [], "no_prices": [], "split_or_share_flags": []}
    tickers = firms["ticker"].tolist()
    for i, t in enumerate(tickers, 1):
        cands = cons.loc[cons["ticker"] == t]
        if cands.empty:
            log["no_cik"].append(t)
            continue
        for alias_cik, alias_name in CIK_ALIASES.get(t, []):
            extra = cands.iloc[[0]].copy()
            extra["cik"], extra["wiki_source"] = alias_cik, f"alias: {alias_name}"
            cands = pd.concat([cands, extra], ignore_index=True)
        # extract every CIK the ticker has had; the CIK with the longest history leads,
        # and fiscal years it lacks are filled from the other CIK(s)
        by_cik = []
        for _, c in cands.iterrows():
            cf = fetch_companyfacts(c["cik"])
            if cf is not None:
                by_cik.append((c, extract_firm(cf)))
        if not by_cik or not any(recs for _, recs in by_cik):
            log["no_companyfacts"].append(t)
            continue
        by_cik.sort(key=lambda x: -len(x[1]))
        c, recs = by_cik[0]
        have = {r["fyear"] for r in recs}
        for c2, recs2 in by_cik[1:]:
            extra = [dict(r, cik_alt=c2["cik"]) for r in recs2 if r["fyear"] not in have]
            recs += extra
            have |= {r["fyear"] for r in extra}
            if extra:
                log.setdefault("filled_from_second_cik", []).append(f"{t}: {len(extra)} years from CIK {c2['cik']}")
        recs.sort(key=lambda r: r["fyear"])
        y = fetch_yahoo(t)
        closes, splits = yahoo_series(y) if y else ({}, [])
        if not closes:
            log["no_prices"].append(t)
        for r in recs:
            fye = _d(r["fye"])
            cands = r.pop("share_cands")
            r["csho"], r["src_csho"], r["shares_filed"], r["prcc_f"], r["mkt_equity"] = choose_shares(
                cands, closes, splits, fye, r.get("at"))
            if not np.isnan(r.get("public_float", np.nan)) and not np.isnan(r["mkt_equity"]) and r["public_float"] > 0:
                ratio = r["mkt_equity"] / r["public_float"]
                r["me_to_float"] = ratio
                if ratio > 4 or ratio < 0.5:
                    log["split_or_share_flags"].append(f"{t} {r['fyear']} ME/float={ratio:.2f}")
            r.update({"ticker": t, "cik": c["cik"], "conm": c["security"], "founded_year": c["founded_year"]})
            rows.append(r)
        if i % 25 == 0 or i == len(tickers):
            print(f"  {i}/{len(tickers)} firms processed ({len(rows):,} firm-years)")
    df = pd.DataFrame(rows)
    df.attrs["units"] = "usd"
    return df, log


def build_compustat(path, cons):
    fund = pd.read_csv(path)
    fund.columns = [c.lower() for c in fund.columns]
    if "fdate" in fund:
        fund = fund.sort_values(["tic", "fyear", "fdate"], na_position="first")
    fund = fund.drop_duplicates(["tic", "fyear"], keep="last").rename(columns={"tic": "ticker"})
    fund = fund[(fund["fyear"] >= FYEAR_MIN) & (fund["fyear"] <= FYEAR_MAX)].copy()
    fund["mkt_equity"] = fund["prcc_f"] * fund["csho"]
    if "ipodate" in fund:   # REIT definition: years since IPO; founding year where IPO date is missing
        ipo = pd.to_datetime(fund["ipodate"], errors="coerce").dt.year
        fund = fund.merge(cons[["ticker", "founded_year"]], on="ticker", how="left")
        fund["founded_year"] = ipo.fillna(fund["founded_year"])
    fund.attrs["units"] = "millions"
    return fund, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["sec", "compustat"], default="sec")
    ap.add_argument("--compustat-file", default=None)
    ap.add_argument("--tickers", default=None, help="comma-separated subset, for testing (writes a _test file)")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 72)
    print(f"Build S&P 500 Firm-Year Fundamentals (source: {args.source})")
    print("=" * 72)
    firms = pd.read_csv(AITE_FIRM_PATH)
    print(f"AITE firm file: {len(firms)} firms")
    suffix = ""
    if args.tickers:
        firms = firms[firms["ticker"].isin(args.tickers.split(","))]
        suffix = "_test"
        print(f"Test run on {len(firms)} tickers")
    cons = load_constituents()
    with open(os.path.join(OUT_DIR, "wrds_ticker_list.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(firms["ticker"])) + "\n")   # Compustat tic keeps the dot (BRK.B, BF.B)

    if args.source == "sec":
        df, log = build_sec(firms, cons)
    else:
        if not args.compustat_file:
            sys.exit("--compustat-file is required with --source compustat")
        df, log = build_compustat(args.compustat_file, cons)
    df = add_variables(df)

    out = os.path.join(OUT_DIR, f"sp500_fundamentals_{args.source}{suffix}.csv")
    df.to_csv(out, index=False)
    cov = {v: int(df[v].notna().sum()) for v in ["revt", "oibdp", "at", "mkt_equity", "OER", "ROA", "TobinQ",
                                                 "SGA_ratio", "Leverage", "ln_at", "AssetGrowth", "Age"]}
    srcs = {c: df[c].value_counts(dropna=False).to_dict() for c in df.columns if c.startswith("src_")}
    srcs = {k: {str(a): int(b) for a, b in v.items()} for k, v in srcs.items()}
    summary = {"source": args.source, "built": date.today().isoformat(), "firm_years": int(len(df)),
               "firms": int(df["ticker"].nunique()), "coverage": cov, "concept_sources": srcs,
               "tobinq_dropped_impossible": df.attrs.get("tobinq_dropped", []),
               "assets_dropped_under_50m": df.attrs.get("assets_dropped", []),
               **{k: v for k, v in log.items()}}
    with open(os.path.join(OUT_DIR, f"sp500_fundamentals_{args.source}{suffix}_log.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {len(df):,} firm-years for {df['ticker'].nunique()} firms -> {out}")
    print("Coverage:", cov)
    for k in ("no_cik", "no_companyfacts", "no_prices"):
        if log.get(k):
            print(f"{k}: {log[k]}")
    if log.get("split_or_share_flags"):
        print(f"Market value flags (ME/float outside 0.5-4): {len(log['split_or_share_flags'])}")


if __name__ == "__main__":
    main()
