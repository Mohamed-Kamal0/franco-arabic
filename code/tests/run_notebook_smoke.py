"""Execute all nine notebook entry points in fresh local kernels against a synthetic course fixture.
Run after package_code.py with nbclient, ipykernel and nbformat installed.
"""
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as tmp:
        kaggle = Path(tmp)
        inputs = kaggle / "input"
        work = kaggle / "working"
        inputs.mkdir()
        work.mkdir()
        shutil.copy2(ROOT / "code.zip", inputs / "code.zip")
        for name, span in (("dataset", range(80)), ("val", range(81,87)), ("test", range(91,97))):
            with (inputs / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["ID","Franco","Egyptian"])
                for i in span:
                    writer.writerow([i,f"ana katabt {i}",f"أنا كتبت {i}"])
        with (inputs / "hidden.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["ID", "Franco"])
            writer.writerows((i, f"ana katabt {i}") for i in range(91,97))
        def execute(prefix, final=False):
            p = next((ROOT / "notebooks").rglob(prefix + "_*.ipynb"))
            book = nbformat.read(p, as_version=4)
            nbformat.validate(book)
            for cell in book.cells:
                if cell.cell_type == "code":
                    cell.source = cell.source.replace("/kaggle", kaggle.as_posix())
            if prefix == "00":
                overrides = dict(RAW_CSV_PATH=str(inputs / "dataset.csv"), CLEANING_MODE="smoke", WORKERS=1)
            else:
                overrides = dict(CLEANED_DATA_DIR=str(work / "cleaned_dataset"), EXECUTION_MODE="smoke")
            if prefix == "03":
                overrides["RUN_CLEANING_ABLATION"] = True
            if prefix == "08" and final:
                overrides["HIDDEN_TEST_CSV"] = str(inputs / "hidden.csv")
            if prefix == "08":
                overrides.update(SEARCH_ROOTS=[str(work), str(inputs)], EVALUATE_LOCKED_WINNER=final)
            book.cells[1].source += "\n" + "\n".join(f"{k} = {v!r}" for k,v in overrides.items())
            NotebookClient(book, kernel_name="python3", timeout=600, resources={"metadata":{"path":str(work)}}).execute()
            print(p.name, "passed", flush=True)
        for name in ("00","01","02","03","04","05","06","08","07"):
            execute(name)
        execute("08", final=True)
        summary = json.loads((work / "comparison_results" / "comparison_summary.json").read_text(encoding="utf-8"))
        variants = summary["transformer_factorial_comparison"]["variants"]
        assert len(variants) == 4 and all(v["val_cer"] is not None for v in variants)
        assert summary["leaderboard"][0]["val_cer"] == min(r["val_cer"] for r in summary["leaderboard"])

        assert (work / "Franco_Arabic_Complete_Project_Report.pdf").read_bytes().startswith(b"%PDF")
        assert (work / "comparison_results" / "locked_test_result.json").is_file()
        with (work / "submission.csv").open(encoding="utf-8-sig") as f:
            assert [r["ID"] for r in csv.DictReader(f)] == [str(i) for i in range(91, 97)]


if __name__ == "__main__":
    main()
