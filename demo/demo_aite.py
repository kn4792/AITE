"""Guided demo of the AITE pipeline: job postings go through it live, step by step.

usage (from the repository root, in the environment of requirements.txt):
  python demo/demo_aite.py                                 # guided: pauses before each step
  python demo/demo_aite.py --no-pause > demo-output.txt    # run straight through and save the output
  add --open-reports to open the two HTML reports (validation, regressions) at step 6

Loading takes about a minute (sentence-transformer + O*NET embeddings), so start it before presenting;
it waits at "Ready" until you press Enter. It needs the outputs of scripts/compute_aite_sp500.py in
data/processed/sp500_aite/ (see "Demo" in the README).

The matcher is scripts/pair_pilot.py's Pipeline: the canonical S&P 500 settings (activity cosine >= 0.30,
occupation accepted at title cosine >= 0.80, IM x LV weights, PCA taxonomy index), applied to one text.
The two postings and the employee description below were written for this demo. No scraped posting,
review or LinkedIn text is printed.
"""
import argparse
import contextlib
import io
import json
import sys
import time
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # repository root
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data" / "processed" / "sp500_aite"

POSTING_A = ("Financial Analyst", """Analyze monthly financial statements and prepare variance reports for management
Build forecasting models in Excel and Python to project revenue and expenses
Reconcile general ledger accounts and investigate discrepancies
Present findings to department heads and recommend cost savings
Maintain documentation of accounting procedures and controls""")

POSTING_B = ("CDL-A Truck Driver", """Drive a tractor-trailer on regional routes and deliver freight on schedule
Inspect the vehicle before and after each trip
Load and unload freight safely
Keep delivery logs and communicate with dispatch""")

EMPLOYEE_A = ("Financial Analyst", """Automate the monthly variance commentary with Python scripts and ChatGPT
Design dashboards that track spending for the finance team
Review the forecasts that an AI tool produces and correct the errors
Train new analysts on the forecasting tools
Explain budget results to department heads""")

BOLD, DIM, END = ("\033[1m", "\033[2m", "\033[0m") if sys.stdout.isatty() else ("", "", "")


def head(n, title, deliverable):
    print(f"\n{BOLD}{'=' * 78}\nStep {n}. {title}   [{deliverable}]\n{'=' * 78}{END}")


def pause(args, msg="next step"):
    if not args.no_pause:
        input(f"\n{DIM}[Enter] {msg} ...{END}")


def show_text(title, text):
    print(f"\n  Title: {title}")
    for line in text.splitlines():
        print(f"  | {line}")


def score(pl, title, text):
    s = pl.side(title, text)
    return s


def show_phrases(s, k=14):
    rows = [r for r in s["rows"]]
    kept = [r for r in rows if r["status"] == "kept"]
    dropped = [r for r in rows if r["status"] != "kept"]
    matched = [r for r in kept if r.get("activity")]
    print(f"\n  {len(rows)} phrases found; {len(dropped)} dropped as boilerplate or requirements; "
          f"{len(matched)} matched an O*NET activity (cosine >= 0.30)\n")
    print(f"  {'task phrase':<30} {'nearest of the 41 O*NET work activities':<44} cos")
    print(f"  {'-' * 30} {'-' * 44} ----")
    for r in sorted(kept, key=lambda r: -r.get("cos", 0))[:k]:
        act = r["activity"] if r.get("activity") else "(below 0.30, not counted)"
        print(f"  {r['phrase'][:30]:<30} {act[:44]:<44} {r.get('cos', float('nan')):.2f}")


def show_soc(s):
    so = s["soc"]
    print(f"\n  Occupation candidates (title within 0.10 of the best; title + tasks + activities decide):")
    print(f"  {'SOC':<8} {'O*NET occupation':<44} {'title':>5} {'tasks':>6} {'acts':>6}")
    for c in so["candidates"][:3]:
        print(f"  {c['soc']:<8} {c['title'][:44]:<44} {c['title_cos']:>5.2f} {c['task_cos']:>6.2f} {c['act_cos']:>6.2f}")
    ok = "ACCEPTED" if so["accepted"] else "REJECTED"
    print(f"\n  -> {so['soc']} {so['soc_title']}: title cosine {so['title_cos']:.2f} (needs >= 0.80) -> {ok}")


def show_aite(pl, s):
    b, M = s["b"], s["M"]
    idx = np.where(M > 0)[0]
    w, ix = pl.W[b][idx], pl.IDX[b][idx]
    order = np.argsort(-w)
    print(f"\n  {'activity in the posting':<54} {'IM x LV':>8} {'automation':>11}")
    print(f"  {'-' * 54} {'-' * 8} {'-' * 11}")
    for o in order:
        print(f"  {pl.acts[idx[o]][:54]:<54} {w[o]:>8.1f} {ix[o]:>11.2f}")
    a = s["aite"]
    print(f"\n  AITE = sum(IM x LV x automation) / sum(IM x LV) = {(w * ix).sum():.1f} / {w.sum():.1f} = "
          f"{BOLD}{a['AITE']:.3f}{END}")
    print(f"  (equal-weight baseline index: {a['AITE_eq']:.3f})")


def percentile(dist, x):
    return 100.0 * (dist < x).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pause", action="store_true", help="run straight through (to capture the output)")
    ap.add_argument("--open-reports", action="store_true", help="open the HTML reports at step 6")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    print("Loading the sentence-transformer and the O*NET reference (about a minute) ...")
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        import pair_pilot
        pl = pair_pilot.Pipeline()
    post = pd.read_csv(OUT / "posting_level_aite.csv", usecols=["ticker", "soc", "AITE"])
    occ = pd.read_csv(OUT / "occupation_level_aite.csv", dtype={"soc": str})
    cov = json.load(open(OUT / "coverage_summary.json"))
    print(f"Ready ({time.time() - t0:.0f} s).")
    pause(args, "start the demo")

    # 1 -----------------------------------------------------------------------------------------
    head(1, "The data behind the measure", "D1 Data")
    r = cov["reviews"]
    print(f"\n  Job postings scraped from Glassdoor : {cov['postings_total']:,} from {cov['firms_with_postings']} of "
          f"{cov['sp500_firms_in_config']} S&P 500 firms ({cov['scrape_date_min']} to {cov['scrape_date_max']})")
    print(f"  Matched to an O*NET occupation     : {cov['postings_matched_to_soc']:,}")
    print(f"  Scored with AITE                   : {cov['postings_scored']:,} postings, "
          f"{post.dropna(subset=['AITE'])['soc'].nunique()} occupations")
    print(f"  Employee reviews (2008-2026)       : {r['reviews_total']:,} from {r['firms_with_reviews']} firms")
    print(f"  O*NET 31.0 reference               : {len(pl.socs)} occupations x {len(pl.acts)} work activities")
    pause(args)

    # 2 -----------------------------------------------------------------------------------------
    head(2, "A posting becomes task phrases, then O*NET activities", "D2 Matching")
    show_text(*POSTING_A)
    sA = score(pl, *POSTING_A)
    show_phrases(sA)
    pause(args, "match the occupation")
    show_soc(sA)
    pause(args)

    # 3 -----------------------------------------------------------------------------------------
    head(3, "Score the activities: the AITE number", "D3 AITE")
    show_aite(pl, sA)
    pause(args)

    # 4 -----------------------------------------------------------------------------------------
    head(4, "A very different job, same pipeline", "D2 + D3")
    show_text(*POSTING_B)
    sB = score(pl, *POSTING_B)
    so = sB["soc"]
    print(f"\n  -> {so['soc']} {so['soc_title']} (title cosine {so['title_cos']:.2f}, "
          f"{'accepted' if so['accepted'] else 'rejected'})")
    show_aite(pl, sB)
    pause(args, "same text, plain title 'Truck Driver'")
    sC = score(pl, "Truck Driver", POSTING_B[1])
    print("\n  Same description, title just 'Truck Driver':")
    show_soc(sC)
    print(f"  AITE {sC['aite']['AITE']:.3f} vs. {sB['aite']['AITE']:.3f}: the occupation is wrong, but the score moves little,")
    print("  because it comes from the activities in the text. Errors like this are the 28% in the hand check.")
    pause(args)

    # 5 -----------------------------------------------------------------------------------------
    head(5, "Where the two postings land, and the benchmark", "D3 validation")
    dist = post["AITE"].dropna().values
    occ_aite = occ["AITE_occ"].values
    aioe = occ["AIOE"].dropna().values
    print(f"\n  {'':<20} {'AITE':>6} {'percentile among':>18} {'occupation':>11} {'AIOE':>6} {'AIOE pct':>9}")
    print(f"  {'':<20} {'':>6} {'94,717 postings':>18} {'mean AITE':>11} {'':>6} {'(occ.)':>9}")
    for name, s in (("Financial Analyst", sA), ("CDL-A Truck Driver", sB)):
        soc = s["soc"]["soc"]
        o = occ[occ["soc"] == soc]
        om = o["AITE_posting_mean"].iloc[0] if len(o) else np.nan
        ao = o["AIOE"].iloc[0] if len(o) else np.nan
        print(f"  {name:<20} {s['aite']['AITE']:>6.3f} {percentile(dist, s['aite']['AITE']):>17.0f}% {om:>11.3f} "
              f"{ao:>6.2f} {percentile(aioe, ao):>8.0f}%")
    print("\n  AIOE = AI Occupational Exposure (Felten, Raj & Seamans, 2021), the benchmark.")
    print("  Across occupations AITE and AIOE correlate r = 0.90; across firms r = 0.78-0.84.")
    print("  25-32% of AITE's variance lies within occupations: the part an occupation score cannot see.")
    pause(args)

    # 6 -----------------------------------------------------------------------------------------
    head(6, "Posting vs. what an employee reports: divergence", "D5 Divergence (pilot)")
    show_text(*EMPLOYEE_A)
    sE = score(pl, *EMPLOYEE_A)
    a, e = (sA["M"] > 0), (sE["M"] > 0)
    both = [pl.acts[i] for i in np.where(a & e)[0]]
    only_p = [pl.acts[i] for i in np.where(a & ~e)[0]]
    only_e = [pl.acts[i] for i in np.where(~a & e)[0]]
    print(f"\n  In both          : {'; '.join(both) or '-'}")
    print(f"  Posting only     : {'; '.join(only_p) or '-'}")
    print(f"  Employee only    : {'; '.join(only_e) or '-'}")
    D = pair_pilot.divergence(a.astype(float), e.astype(float))
    print(f"\n  Divergence = 1 - cosine(posting activities, employee activities) = {BOLD}{D:.2f}{END}")
    print("  Pilot on real data: 0.11-0.44 across 8 roles and 44 LinkedIn profiles.")
    print("  On hold: no record links an employee to the posting they were hired under.")
    reports = [ROOT / "reports" / "sp500_aite_report.html", ROOT / "reports" / "sp500_aite_regression_report.html"]
    print("\n  Reports (D3 validation, D4 firm-performance tests):")
    for f in reports:
        print(f"    {f.relative_to(ROOT)}")
    if args.open_reports:
        for f in reports:
            webbrowser.open(f.as_uri())

    # 7 -----------------------------------------------------------------------------------------
    if args.no_pause:
        return
    pause(args, "your turn (optional)")
    head(7, "Your turn: any job title and description", "D2 + D3")
    while True:
        title = input("\n  Job title (Enter to quit): ").strip()
        if not title:
            break
        print("  Description, one line at a time; an empty line ends it:")
        lines = []
        while True:
            ln = input("  > ")
            if not ln.strip():
                break
            lines.append(ln)
        s = score(pl, title, "\n".join(lines))
        so = s["soc"]
        print(f"\n  -> {so['soc']} {so['soc_title']} (title cosine {so['title_cos']:.2f}, "
              f"{'accepted' if so['accepted'] else 'rejected'})")
        if np.isnan(s["aite"]["AITE"]):
            print("  No activity matched, so there is no AITE score.")
        else:
            show_aite(pl, s)
            print(f"  Percentile among S&P 500 postings: {percentile(dist, s['aite']['AITE']):.0f}%")
    print("\nEnd of demo.")


if __name__ == "__main__":
    main()
