"""Run-once CLI for advanced multi-stage Franco-to-Arabic data cleaning and curation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.cleaning import run_cleaning_pipeline
from src.utils.io import discover_kaggle_raw_dataset, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None, help="Path to raw dataset.csv (auto-discovered if omitted)")
    parser.add_argument("--val-csv", type=Path, default=None, help="Optional official labelled validation CSV")
    parser.add_argument("--test-csv", type=Path, default=None, help="Optional official test CSV")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/kaggle/working/cleaned_dataset"),
        help="Output directory for reusable cleaned dataset",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "configs" / "cleaning.json",
        help="Path to cleaning configuration JSON",
    )
    parser.add_argument("--sample-fraction", type=float, default=None, help="Override document sampling fraction (0, 1]")
    parser.add_argument("--doc-cap", type=int, default=None, help="Override max segments per doc (0 = unlimited)")
    parser.add_argument("--val-docs", type=int, default=None, help="Override held-out validation document count")
    parser.add_argument("--test-docs", type=int, default=None, help="Override held-out test document count")
    parser.add_argument("--max-raw-docs", type=int, default=None, help="Optional raw doc cap for smoke testing")
    parser.add_argument("--workers", type=int, default=None, help="CPU worker processes")
    parser.add_argument("--no-repair", action="store_true", help="Disable conservative single-word lexical repair")
    args = parser.parse_args()

    discovered = discover_kaggle_raw_dataset(args.csv)
    raw_csv = discovered["train_csv"]
    val_csv = args.val_csv or discovered["val_csv"]
    test_csv = args.test_csv or discovered["test_csv"]

    overrides = {}
    if args.sample_fraction is not None:
        overrides["sample_fraction"] = args.sample_fraction
    if args.doc_cap is not None:
        overrides["doc_segment_cap"] = args.doc_cap
    if args.val_docs is not None:
        overrides["val_docs"] = args.val_docs
    if args.test_docs is not None:
        overrides["test_docs"] = args.test_docs
    if args.max_raw_docs is not None:
        overrides["max_raw_docs"] = args.max_raw_docs
    if args.workers is not None:
        overrides["workers"] = args.workers
    if args.no_repair:
        overrides["enable_repair"] = False

    cfg = load_config(args.config, overrides)
    print(f"[preprocess] Raw CSV: {raw_csv}", flush=True)
    print(f"[preprocess] Output:  {args.out}", flush=True)
    summary = run_cleaning_pipeline(
        raw_csv=raw_csv,
        output_dir=args.out,
        config=cfg,
        official_val_csv=val_csv,
        official_test_csv=test_csv,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
