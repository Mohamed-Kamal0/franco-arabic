"""Evaluate the lightweight rule-based phonetic baseline on the frozen cleaned dataset.

Exports the EXACT same standardized artifact schema (`metrics.json`, `error_analysis.json`,
`predictions.csv`, `confusions.csv`, `model_config.json`, `experiment_metadata.json`) as all
neural models so `compare_models.py` / Notebook 08 automatically includes it in the leaderboard.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from tqdm.auto import tqdm
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.data.dataset import load_eval_panel, load_training_rows, verify_cleaned_dataset
from src.data.phonetic import tokenize_for_alignment
from src.data.probes import CORE_PHONETIC_PROBES, ENGLISH_LOANWORD_PROBES
from src.evaluation.error_analysis import export_predictions_csv, export_confusion_csv, run_error_analysis
from src.evaluation.metrics import compute_corpus_metrics, evaluation_identity
from src.models.rule_baseline import RuleBasedPhoneticBaseline, StatisticalBackoffBaseline
from src.data.statistical_phonetics import StatisticalPhoneticModel
from src.utils.hardware import detect_hardware
from src.utils.io import atomic_write_json, discover_cleaned_dataset


def run_rule_baseline(
    *,
    data_dir: Path | str,
    out_dir: Path | str,
    experiment_id: str = "01_rule_based_phonetic",
    eval_test: bool = False,
    statistical: bool = False,
    max_val_docs: Optional[int] = None,
) -> Dict[str, Any]:
    print("Verifying cleaned dataset files...", flush=True)
    verified = verify_cleaned_dataset(data_dir)
    dataset_fp = verified["fingerprint"]["dataset_fingerprint"]
    split_fp = verified["fingerprint"]["split_fingerprint"]
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    baseline = RuleBasedPhoneticBaseline()
    if statistical:
        baseline = StatisticalBackoffBaseline(StatisticalPhoneticModel.load(Path(data_dir) / "phonetic_stats.json"))
        if experiment_id == "01_rule_based_phonetic":
            experiment_id = "01_statistical_backoff"
    val_panel = load_eval_panel(data_dir, split="val", max_rows=max_val_docs)

    # Zero-shot baseline has no training word inventory.
    train_word_freq = None
    n_train_rows = 0

    t0 = time.monotonic()
    val_preds = [baseline.transliterate_document(r["Franco"]) for r in tqdm(val_panel, desc="Baseline validation predictions", mininterval=5)]
    val_sec = time.monotonic() - t0

    val_records = [
        {
            "ID": r.get("ID", str(i)),
            "mode": r.get("mode", "unknown"),
            "source": r["Franco"],
            "reference": r["Egyptian"],
            "prediction": p,
        }
        for i, (r, p) in enumerate(zip(val_panel, val_preds))
    ]
    export_predictions_csv(out / "predictions.csv", val_records)
    print("Computing corpus metrics...", flush=True)
    val_metrics = compute_corpus_metrics(
        [r["reference"] for r in val_records],
        [r["prediction"] for r in val_records],
        with_edit_rates=True,
    )
    print(f"Validation CER {val_metrics['CER']:.2%}; computing detailed error analysis...", flush=True)
    error_report = run_error_analysis(val_records, train_word_freq=train_word_freq)

    # Diagnostic probes
    probe_recs = [
        {"ID": f"p{i}", "mode": m, "source": s, "reference": t, "prediction": baseline.transliterate_document(s)}
        for i, (s, t, m) in enumerate(CORE_PHONETIC_PROBES)
    ]
    probe_metrics = compute_corpus_metrics([r["reference"] for r in probe_recs], [r["prediction"] for r in probe_recs])
    en_recs = [
        {"ID": f"e{i}", "mode": m, "source": s, "reference": t, "prediction": baseline.transliterate_document(s)}
        for i, (s, t, m) in enumerate(ENGLISH_LOANWORD_PROBES)
    ]
    en_metrics = compute_corpus_metrics([r["reference"] for r in en_recs], [r["prediction"] for r in en_recs])

    test_metrics: Optional[Dict[str, Any]] = None
    if eval_test and (Path(data_dir) / "test.parquet").is_file() and verified["split_manifest"].get("test_has_labels", False):
        test_panel = load_eval_panel(data_dir, split="test")
        t_preds = baseline.transliterate_batch([r["Franco"] for r in test_panel])
        test_recs = [
            {"ID": r.get("ID", str(i)), "mode": r.get("mode", "unknown"), "source": r["Franco"], "reference": r["Egyptian"], "prediction": p}
            for i, (r, p) in enumerate(zip(test_panel, t_preds))
        ]
        test_metrics = compute_corpus_metrics([r["reference"] for r in test_recs], [r["prediction"] for r in test_recs], with_edit_rates=True)
        export_predictions_csv(out / "test_predictions.csv", test_recs)

    mcfg = {"arch": baseline.arch_name, "deterministic_rules": not statistical}
    metrics_payload = {
        "experiment_id": experiment_id,
        "model_name": "Statistical emission backoff" if statistical else "Rule-based phonetic baseline",
        "arch": baseline.arch_name,
        "arch_version": "1.0",
        "execution_mode": "deterministic",
        "dataset_fingerprint": dataset_fp,
        "split_fingerprint": split_fp,
        "data_variant": "training_only_phonetic_tables" if statistical else "none_zero_shot",
        "augmentation_enabled": False,
        "checkpoint_averaging_used": False,
        "decoding_config": {"beam_size": 1, "length_penalty": 0.0, "phonetic_rerank_weight": 0.0},
        "decoding_trials": [],
        "validation": val_metrics,
        **evaluation_identity(val_panel, verified["split_manifest"]["val_documents"]),
        "validation_slices": error_report["slices"],
        "validation_word_slices": error_report["word_slices"],
        "core_probes": {"metrics": probe_metrics, "examples": probe_recs},
        "english_loanword_probes": {"metrics": en_metrics, "examples": en_recs},
        "test": test_metrics,
        "parameters": {"total_params": 0, "trainable_params": 0},
        "training_rows": baseline.stats.trained_pairs if statistical else n_train_rows,
        "epochs_completed": 0,
        "training_time_seconds": 0.0,
        "val_inference_seconds": round(val_sec, 3),
        "inference_docs_per_second": round(len(val_panel) / max(val_sec, 1e-6), 2),
        "inference_chars_per_second": round(val_metrics["ref_chars"] / max(val_sec, 1e-6), 1),
        "peak_gpu_memory_mb": 0.0,
    }
    exp_meta = {
        "experiment_id": experiment_id,
        "model_name": metrics_payload["model_name"],
        "arch": baseline.arch_name,
        "arch_version": "1.0",
        "execution_mode": "deterministic",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset_fingerprint": dataset_fp,
        "split_fingerprint": split_fp,
        "hardware": detect_hardware(),
        "evaluation_protocol": "raw_unicode_corpus_cer_total_edits_div_total_ref_chars",
        "hyperparameters": {"model": mcfg},
    }

    atomic_write_json(out / "metrics.json", metrics_payload)
    atomic_write_json(out / "error_analysis.json", error_report)
    atomic_write_json(out / "model_config.json", mcfg)
    atomic_write_json(out / "experiment_metadata.json", exp_meta)
    export_predictions_csv(out / "predictions.csv", val_records)
    export_confusion_csv(out / "confusions.csv", error_report["top_confusions"])

    print(
        f"=== FINISHED {experiment_id} | Val CER: {val_metrics['CER']:.2%} | "
        f"Val WER: {val_metrics['WER']:.2%} | Exact: {val_metrics['exact_match']:.2%} | "
        f"Time: {val_sec:.2f}s ===",
        flush=True,
    )
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None, help="Pre-cleaned dataset directory (auto-discovered if omitted)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for standardized metrics & predictions")
    parser.add_argument("--experiment-id", type=str, default="01_rule_based_phonetic")
    parser.add_argument("--statistical", action="store_true")
    parser.add_argument("--max-val-docs", type=int, default=None)
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    data_dir = discover_cleaned_dataset(args.data)
    res = run_rule_baseline(
        data_dir=data_dir,
        out_dir=args.out,
        experiment_id=args.experiment_id,
        eval_test=args.eval_test,
        max_val_docs=args.max_val_docs, statistical=args.statistical,
    )
    print(json.dumps(res["validation"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
