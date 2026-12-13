"""Validate syntax, notebooks, and build the verified shared code.zip archive from code/."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

CODE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_ROOT.parent

EXCLUDED_DIR_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache", "_pdf_assets", ".git", "notebooks"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pt", ".parquet", ".zip", ".log"}
EXCLUDED_FILES = {"SHA256SUMS.json", "historical_results.json"}


def collect_code_files(code_root: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(code_root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(code_root).parts
        if any(part in EXCLUDED_DIR_NAMES for part in rel_parts):
            continue
        if p.name in EXCLUDED_FILES or p.suffix.lower() in EXCLUDED_SUFFIXES:
            continue
        files.append(p)
    return files


def validate_notebooks(notebooks_dir: Path) -> list[str]:
    validated: list[str] = []
    if not notebooks_dir.is_dir():
        return validated
    for nb_path in sorted(notebooks_dir.rglob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4, f"{nb_path.name}: expected nbformat=4"
        assert nb.get("cells"), f"{nb_path.name}: notebook has no cells"
        seen_ids = set()
        for idx, cell in enumerate(nb["cells"]):
            cid = cell.get("id")
            if cid:
                assert cid not in seen_ids, f"{nb_path.name}: duplicate cell id {cid}"
                seen_ids.add(cid)
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                # Ignore Jupyter shell magics (!...) when syntax checking
                lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))]
                compile("\n".join(lines), f"{nb_path.name}#cell{idx}", "exec")
        validated.append(nb_path.relative_to(notebooks_dir).as_posix())
    return validated


def build_code_zip(output_zip: Path, code_root: Path = CODE_ROOT) -> Path:
    files = collect_code_files(code_root)
    if not files:
        raise ValueError(f"No source files found under {code_root}")

    # Validate all notebooks alongside code/
    nbs = validate_notebooks(PROJECT_ROOT / "notebooks")
    print(f"[package_code] Validated {len(nbs)} notebooks: {nbs}", flush=True)

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_zip.with_suffix(".partial.zip")
    manifest: dict[str, str] = {}

    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as zf:
        for fpath in files:
            rel = fpath.relative_to(code_root).as_posix()
            raw = fpath.read_bytes()
            if fpath.suffix == ".py":
                compile(raw, rel, "exec")
            elif fpath.suffix == ".json":
                json.loads(raw.decode("utf-8"))
            manifest[rel] = hashlib.sha256(raw).hexdigest()
            zf.writestr(rel, raw)
        for name in nbs:
            raw = (PROJECT_ROOT / "notebooks" / name).read_bytes()
            rel = "notebooks/" + name
            manifest[rel] = hashlib.sha256(raw).hexdigest()
            zf.writestr(rel, raw)
        history = PROJECT_ROOT / "results/historical/historical_results.json"
        if history.is_file():
            raw = history.read_bytes()
            manifest["historical_results.json"] = hashlib.sha256(raw).hexdigest()
            zf.writestr("historical_results.json", raw)
        zf.writestr("SHA256SUMS.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    # Independent integrity verification
    with zipfile.ZipFile(tmp, "r") as zf:
        assert zf.testzip() is None, "Corrupted ZIP archive!"
        stored_manifest = json.loads(zf.read("SHA256SUMS.json").decode("utf-8"))
        for rel, expected_hash in stored_manifest.items():
            assert hashlib.sha256(zf.read(rel)).hexdigest() == expected_hash, f"Hash mismatch: {rel}"

    tmp.replace(output_zip)
    print(f"[package_code] Verified {len(files)} files in {output_zip} ({output_zip.stat().st_size:,} bytes)", flush=True)
    return output_zip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "code.zip", help="Destination code.zip path")
    args = parser.parse_args()
    build_code_zip(args.out)


if __name__ == "__main__":
    main()
