"""Automatic model comparison, fingerprint verification, leaderboard export, and chart generation CLI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.reporting.comparison import compare_and_rank


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--search",
        type=Path,
        nargs="+",
        default=[Path("/kaggle/input"), Path("/kaggle/working"), Path("../results/experiments")],
        help="Directories to scan for standardized experiment outputs (metrics.json)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/kaggle/working/comparison_results"),
        help="Output directory for leaderboard, winner_config.json, and charts",
    )
    parser.add_argument("--fingerprint", type=str, default=None, help="Optional expected dataset_fingerprint")
    parser.add_argument("--historical", type=Path, default=None, help="Optional historical_results.json")
    args = parser.parse_args()

    summary = compare_and_rank(
        search_roots=args.search,
        out_dir=args.out,
        expected_dataset_fingerprint=args.fingerprint,
        historical_path=args.historical,
    )
    print(
        json.dumps(
            {
                "completed_count": summary["completed_count"],
                "incompatible_count": summary["incompatible_count"],
                "pending_count": summary["pending_count"],
                "best_overall": summary["highlights"]["best_overall"],
                "target_below_6pct_achieved": summary["highlights"]["target_below_6pct_achieved"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
