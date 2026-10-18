#!/usr/bin/env python3
"""
Clean company review CSV files:
  - Remove duplicate reviews
  - Sort by review date ascending (oldest first)
  - scrape_reviews.py resumes by scanning all page_url values for the max page number.

Usage:
    python scripts/clean_reviews.py
    python scripts/clean_reviews.py --dir data/raw/reviews/company
    python scripts/clean_reviews.py --ticker ANET GOOGL
"""

import argparse
import re
from pathlib import Path

import pandas as pd


DEDUP_COLS = ['title', 'date', 'rating', 'pros']


def page_num_from_url(url: str) -> int:
    """Extract Glassdoor page number from a page_url value. Page 1 has no _P suffix."""
    if pd.isna(url) or not isinstance(url, str):
        return 0
    m = re.search(r'_P(\d+)\.htm', url)
    return int(m.group(1)) if m else 1


def clean_file(path: Path, dry_run: bool = False) -> dict:
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return {'file': path.name, 'error': str(e)}

    original_count = len(df)

    # Deduplicate on the same columns the scraper uses
    valid_dedup = [c for c in DEDUP_COLS if c in df.columns]
    if valid_dedup:
        df.drop_duplicates(subset=valid_dedup, keep='first', inplace=True)

    removed = original_count - len(df)

    # Sort by review date DESCENDING (newest first, oldest last) to mirror Glassdoor's
    # page order: page 1 = newest reviews, page N = oldest reviews. Row i therefore
    # maps to page (i//5)+1, which is what fix_page_urls.py uses to assign _P numbers.
    if 'date' in df.columns:
        df['_parsed_date'] = pd.to_datetime(df['date'], format='%b %d, %Y', errors='coerce')
        df.sort_values('_parsed_date', ascending=False, inplace=True, kind='stable')
        df.drop(columns=['_parsed_date'], inplace=True)

    df.reset_index(drop=True, inplace=True)

    if not dry_run:
        df.to_csv(path, index=False)

    # Report the highest page number seen across ALL page_url values (same as
    # what scrape_reviews.py now does for resume — not just the last row).
    last_page = None
    if 'page_url' in df.columns:
        page_nums = df['page_url'].dropna().apply(page_num_from_url)
        valid = page_nums[page_nums > 1]
        if not valid.empty:
            last_page = int(valid.max())

    return {
        'file': path.name,
        'original': original_count,
        'after_dedup': len(df),
        'removed': removed,
        'last_page': last_page,
    }


def main():
    parser = argparse.ArgumentParser(description='Deduplicate and sort company review CSVs')
    parser.add_argument(
        '--dir',
        default='data/raw/reviews/company',
        help='Directory containing per-company CSV files (default: data/raw/reviews/company)',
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
            p = base / f"{t.upper()}_reviews.csv"
            if p.exists():
                files.append(p)
            else:
                print(f"  Not found: {p.name}")
    else:
        files = sorted(base.glob('*_reviews.csv'))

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
        last_pg_str = f" | last page: {result['last_page']}" if result['last_page'] else ""
        status = "would write" if args.dry_run else "saved"
        print(f"  {result['file']}: {result['original']:,} → {result['after_dedup']:,}{removed_str}{last_pg_str}  [{status}]")
        total_removed += result['removed']

    print(f"\nDone. Total duplicates removed: {total_removed:,}")


if __name__ == '__main__':
    main()
