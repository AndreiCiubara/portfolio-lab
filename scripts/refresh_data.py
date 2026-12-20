"""Download the latest 12-industry returns from Kenneth French's Data Library.

python scripts/refresh_data.py data/ff12_latest.csv
python scripts/run_study.py --data data/ff12_latest.csv --out docs/latest
"""

from __future__ import annotations

import argparse
from pathlib import Path

from portfolio_lab.data import fetch_french


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="where to write the CSV")
    args = parser.parse_args()
    df = fetch_french()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(args.out)
    print(f"wrote {len(df)} months ({df.index[0]} to {df.index[-1]}) to {args.out}")


if __name__ == "__main__":
    main()
