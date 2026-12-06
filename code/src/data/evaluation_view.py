"""Create a verified evaluation view sharing the cleaned training artifacts."""
import json
import os
import shutil
from pathlib import Path
import pyarrow.parquet as pq

from .dataset import verify_cleaned_dataset
from .cleaning import stream_csv_rows
from .normalization import source_doc_key, source_mode
from ..utils.io import atomic_write_json, sha256_file, sha256_json


def original_evaluation_view(cleaned, output, raw_csvs):
    cleaned, output = Path(cleaned), Path(output)
    verified = verify_cleaned_dataset(cleaned)
    keys = {}
    for split in ("val", "test"):
        path = cleaned / (split + ".parquet")
        keys[split] = {r["doc_hash"] for r in pq.read_table(path).to_pylist()} if path.exists() else set()
    rows = {"val": {}, "test": {}}
    for path in raw_csvs:
        for ident, source, target in stream_csv_rows(path, require_target=False):
            key = source_doc_key(source).hex()
            for split in rows:
                if key in keys[split]:
                    rows[split].setdefault(key, dict(ID=ident, doc_hash=key, Franco=source, Egyptian=target, mode=source_mode(source)))
    for split in rows:
        if set(rows[split]) != keys[split]:
            raise ValueError(f"Attach original CSVs covering every retained {split} document")
    if output.exists() and any(output.iterdir()):
        return output if verify_cleaned_dataset(output)["split_manifest"].get("parent_dataset_fingerprint") == verified["fingerprint"]["dataset_fingerprint"] else _conflict()
    output.mkdir(parents=True, exist_ok=True)
    for path in cleaned.iterdir():
        if path.is_file():
            try:
                os.link(path, output / path.name)
            except OSError:
                shutil.copy2(path, output / path.name)
    # Replace linked files atomically so the parent snapshot remains immutable.
    from .cleaning import PANEL_SCHEMA
    from ..utils.io import atomic_write_parquet
    for split, found in rows.items():
        if found:
            atomic_write_parquet(output / (split + ".parquet"), list(found.values()), schema=PANEL_SCHEMA)
    manifest = dict(verified["split_manifest"])
    manifest.update(evaluation_reference_policy="original_retained_documents",
                    parent_dataset_fingerprint=verified["fingerprint"]["dataset_fingerprint"])
    atomic_write_json(output / "split_manifest.json", manifest)
    fp = dict(verified["fingerprint"])
    fp["artifact_sha256"] = {name: sha256_file(output / name) for name in fp["artifact_sha256"]}
    fp["split_manifest_sha256"] = sha256_json(manifest)
    fp.pop("dataset_fingerprint")
    fp.pop("split_fingerprint")
    fp["dataset_fingerprint"] = sha256_json(fp)
    fp["split_fingerprint"] = sha256_json({k: fp["artifact_sha256"].get(k) for k in ("val.parquet","test.parquet")})
    atomic_write_json(output / "dataset_fingerprint.json", fp)
    verify_cleaned_dataset(output)
    return output


def _conflict():
    raise ValueError("Use an empty evaluation output directory")
