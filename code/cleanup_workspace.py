"""Safe, backup-first legacy repository cleanup script.

Defaults to --dry-run (prints what would be archived without modifying anything).
Pass --execute to move obsolete legacy root files/folders into `_legacy_backup/`
outside `Franco_Arabic_Project/`.

NEVER deletes:
- dataset.csv (original raw dataset)
- Franco_Arabic_Project/ (clean deliverable repository)
- .venv/ and .git/
- best_model/models/ checkpoints (archived safely into _legacy_backup/ instead of deleted!)
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

PROTECTED_TOP_LEVEL = {
    "Franco_Arabic_Project",
    "dataset.csv",
    ".git",
    ".gitignore",
    ".venv",
    "_legacy_backup",
    "NLP-Project-F26.pdf",
}

LEGACY_CANDIDATES = [
    "app.py",
    "run_pipeline.py",
    "run_transformer.py",
    "verify_cleaning.py",
    "requirements.txt",
    "README.md",
    "Research_Report.md",
    "Data_Cleaning_Report.md",
    "Character_Transformer_Report.md",
    "Model_Build_Guide.pdf",
    "Franco_to_Arabic_Training.ipynb",
    "Experiment_Comparison.ipynb",
    "Train_Transformer_From_Cleaned_Data.ipynb",
    "kaggle_train_transformer.ipynb",
    "code.zip",
    "Cleaned_Datasets.zip",
    "Research_Results.zip",
    "Character_Transformer.zip",
    "best_model",
    "research",
    "configs",
    "tools",
    "tests",
    "training_run",
    "research_run",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Root repository directory containing Franco_Arabic_Project/ and legacy files",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually move legacy items into _legacy_backup/ (omit for dry-run preview)",
    )
    args = parser.parse_args()

    ws = args.workspace.resolve()
    backup_dir = ws / "_legacy_backup"
    present = [ws / name for name in LEGACY_CANDIDATES if name not in PROTECTED_TOP_LEVEL and (ws / name).exists()]

    print(f"Workspace root: {ws}")
    print(f"Protected items (never moved/deleted): {sorted(PROTECTED_TOP_LEVEL)}")
    print(f"Legacy items found ({len(present)}):")
    for item in present:
        print(f"  - {item.name}")

    if not args.execute:
        print("\n[DRY RUN] No files were moved. Re-run with --execute to archive legacy items into _legacy_backup/.")
        return

    backup_dir.mkdir(parents=True, exist_ok=True)
    for item in present:
        dest = backup_dir / item.name
        if dest.exists():
            print(f"  [skip] Already exists in backup: {dest}")
            continue
        shutil.move(str(item), str(dest))
        print(f"  [archived] {item.name} -> _legacy_backup/{item.name}")
    print(f"\nDone! All legacy items safely backed up in {backup_dir}.")


if __name__ == "__main__":
    main()
