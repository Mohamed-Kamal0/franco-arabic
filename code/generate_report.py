"""Generate the academic report from measured experiment artifacts."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from src.reporting.pdf_report import generate_academic_pdf


def _auto_find(name: str, roots: list[Path]) -> Optional[Path]:
    for r in roots:
        if not r.exists():
            continue
        if r.is_file() and r.name == name:
            return r
        if r.is_dir():
            matches = sorted(r.rglob(name))
            if matches:
                return matches[0]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/kaggle/working/Franco_Arabic_Complete_Project_Report.pdf"),
        help="Destination PDF file path",
    )
    parser.add_argument("--cleaning-report", type=Path, default=None, help="Path to cleaning_report.json")
    parser.add_argument("--comparison", type=Path, default=None, help="Path to comparison_summary.json")
    parser.add_argument("--historical", type=Path, default=None, help="Path to historical_results.json")
    parser.add_argument(
        "--search",
        type=Path,
        nargs="*",
        default=[Path("/kaggle/input"), Path("/kaggle/working"), Path("../results")],
        help="Search roots for auto-discovering reports if explicit paths are omitted",
    )
    parser.add_argument("--local-panel-metrics", type=Path)
    args = parser.parse_args()

    roots = [Path(p) for p in args.search]
    cleaning_p = args.cleaning_report or _auto_find("cleaning_report.json", roots)
    comp_p = args.comparison or _auto_find("comparison_summary.json", roots)
    hist_p = args.historical or _auto_find("historical_results.json", roots)

    print(f"[generate_report] Cleaning report:   {cleaning_p}", flush=True)
    print(f"[generate_report] Comparison report: {comp_p}", flush=True)
    print(f"[generate_report] Historical report: {hist_p}", flush=True)
    pdf_path = generate_academic_pdf(
        output_pdf=args.out,
        cleaning_report_path=cleaning_p,
        comparison_summary_path=None if args.local_panel_metrics else comp_p,
        local_panel_metrics=args.local_panel_metrics,
        historical_path=None if args.local_panel_metrics else hist_p,
    )
    print(f"[generate_report] Generated academic PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
