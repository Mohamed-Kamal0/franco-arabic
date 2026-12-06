"""One-command local build and verification harness.

Runs:
1. Full unittest suite (tests/test_pipeline.py)
2. Notebook & JSON config validation + SHA-256 verified code.zip creation
3. Preliminary Franco_Arabic_Complete_Project_Report.pdf generation from verified workspace/historical data
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_ROOT.parent


def run_step(desc: str, cmd: list[str]) -> None:
    print(f"\n=== {desc} ===", flush=True)
    subprocess.run(cmd, cwd=CODE_ROOT, check=True)


def main() -> None:
    py = sys.executable
    run_step("1/3 Running unit & end-to-end CPU smoke tests", [py, "-m", "unittest", "discover", "-s", "tests", "-v"])
    run_step("2/3 Validating notebooks & packaging code.zip", [py, "package_code.py", "--out", str(PROJECT_ROOT / "code.zip")])
    run_step(
        "3/3 Generating academic PDF report (preliminary or complete)",
        [
            py,
            "generate_report.py",
            "--out",
            str(PROJECT_ROOT / "reports" / "Franco_Arabic_Complete_Project_Report.pdf"),
            "--local-panel-metrics",
            str(PROJECT_ROOT / "results/local_pilot/cleaned_validation_comparison/metrics.json"),
            "--cleaning-report",
            str(PROJECT_ROOT / "results" / "local_pilot" / "cleaned_all_splits" / "cleaning_report.json"),
        ],
    )
    print("\nALL LOCAL DELIVERABLES BUILT AND VERIFIED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
