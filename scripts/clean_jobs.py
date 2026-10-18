#!/usr/bin/env python3
"""
Clean company job CSV files:
  - Remove duplicate postings
  - Sort by scrape date ascending (oldest first)

Usage:
    python scripts/clean_jobs.py
    python scripts/clean_jobs.py --dir data/raw/jobs/company
    python scripts/clean_jobs.py --ticker ANET GOOGL
"""

import argparse
from pathlib import Path

import pandas as pd


DEDUP_COLS = ['Job_id']


def clean_file(path: Path, dry_run: bool = False) -> dict:
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return {'file': path.name, 'error': str(e)}

    original_count = len(df)

    # Deduplicate on the same column scrape-jobs.py uses for resume
    valid_dedup = [c for c in DEDUP_COLS if c in df.columns]
    if valid_dedup:
        df.drop_duplicates(subset=valid_dedup, keep='first', inplace=True)

    removed = original_count - len(df)

    if 'scrape_date' in df.columns:
        df['_parsed_date'] = pd.to_datetime(df['scrape_date'], errors='coerce')
        df.sort_values('_parsed_date', ascending=True, inplace=True, kind='stable')
        df.drop(columns=['_parsed_date'], inplace=True)

    df.reset_index(drop=True, inplace=True)

    if not dry_run:
        df.to_csv(path, index=False)

    return {
        'file': path.name,
        'original': original_count,
        'after_dedup': len(df),
        'removed': removed,
    }


def main():
    parser = argparse.ArgumentParser(description='Deduplicate and sort company job CSVs')
    parser.add_argument(
        '--dir',
        default='data/raw/jobs/company',
        help='Directory containing per-company CSV files (default: data/raw/jobs/company)',
    )
    parser.add_argument(
        '--ticker',
        nargs='+',
        metavar='TICKER',
        help='Only clean specific tickers (e.g. --ticker ANET GOOGL)',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what would change without writing files',
    )
    args = parser.parse_args()

    base = Path(args.dir)
    if not base.exists():
        print(f"Directory not found: {base}")
        return

    if args.ticker:
        files = []
        for t in args.ticker:
            p = base / f"{t.upper()}_jobs.csv"
            if p.exists():
                files.append(p)
            else:
                print(f"  Not found: {p.name}")
    else:
        files = sorted(base.glob('*_jobs.csv'))

    if not files:
        print("No CSV files found.")
        return

    print(f"{'DRY RUN — ' if args.dry_run else ''}Cleaning {len(files)} file(s) in {base}\n")

    total_removed = 0
    for path in files:
        result = clean_file(path, dry_run=args.dry_run)

        if 'error' in result:
            print(f"  {result['file']}: ERROR — {result['error']}")
            continue

        removed_str = f" (-{result['removed']} dupes)" if result['removed'] else ""
        status = "would write" if args.dry_run else "saved"
        print(f"  {result['file']}: {result['original']:,} → {result['after_dedup']:,}{removed_str}  [{status}]")
        total_removed += result['removed']

    print(f"\nDone. Total duplicates removed: {total_removed:,}")


if __name__ == '__main__':
    main()
