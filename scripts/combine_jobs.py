#!/usr/bin/env python3
"""
Combine all per-company job CSVs into one file for aggregate stats.

Usage:
    python scripts/combine_jobs.py
    python scripts/combine_jobs.py --dir data/raw/jobs/company --out data/raw/jobs/all/combined_jobs.csv
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Combine per-company job CSVs into one file")
    parser.add_argument(
        "--dir",
        default="data/raw/jobs/company",
        help="Directory containing per-company CSV files (default: data/raw/jobs/company)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path (default: data/raw/jobs/all/all_jobs_combined_<timestamp>.csv)",
    )
    args = parser.parse_args()

    base = Path(args.dir)
    if not base.exists():
        print(f"Directory not found: {base}")
        return

    files = sorted(base.glob("*_jobs.csv"))
    if not files:
        print("No CSV files found.")
        return

    print(f"Combining {len(files)} file(s) from {base}")
    frames = [pd.read_csv(path) for path in files]
    combined = pd.concat(frames, ignore_index=True)

    if args.out:
        out_path = Path(args.out)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path("data/raw/jobs/all") / f"all_jobs_combined_{timestamp}.csv"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)

    print(f"Wrote {len(combined):,} rows ({combined['ticker'].nunique() if 'ticker' in combined.columns else '?'} tickers) to {out_path}")


if __name__ == "__main__":
    main()
