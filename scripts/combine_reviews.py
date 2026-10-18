#!/usr/bin/env python3
"""
Combine all per-company review CSVs into one file for aggregate stats.

Usage:
    python scripts/combine_reviews.py
    python scripts/combine_reviews.py --dir data/raw/reviews/company --out data/raw/reviews/all/combined_reviews.csv
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Combine per-company review CSVs into one file")
    parser.add_argument(
        "--dir",
        default="data/raw/reviews/company",
        help="Directory containing per-company CSV files (default: data/raw/reviews/company)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path (default: data/raw/reviews/all/all_reviews_combined_<timestamp>.csv)",
    )
    args = parser.parse_args()

    base = Path(args.dir)
    if not base.exists():
        print(f"Directory not found: {base}")
        return

    files = sorted(base.glob("*_reviews.csv"))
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
        out_path = Path("data/raw/reviews/all") / f"all_reviews_combined_{timestamp}.csv"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)

    print(f"Wrote {len(combined):,} rows ({combined['ticker'].nunique() if 'ticker' in combined.columns else '?'} tickers) to {out_path}")


if __name__ == "__main__":
    main()
