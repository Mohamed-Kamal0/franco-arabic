"""Automatic experiment discovery, fingerprint compatibility verification, model ranking, and ablation synthesis."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..utils.io import atomic_write_json, atomic_write_text
from .charts import plot_comparison_charts

EXPECTED_CORE_EXPERIMENTS = (
    "01_bilstm_attention",
    "02_char_transformer",
    "03_hybrid_cnn_transformer",
    "04_best_optimized_model",
)


def discover_experiments(search_roots: Sequence[Path | str]) -> List[Path]:
    """Find all standardized experiment output directories containing metrics.json."""
    found = set()
    for raw in search_roots:
        p = Path(raw)
        if not p.exists():
            continue
        if p.is_file() and p.name == "metrics.json":
            found.add(p.parent.resolve())
        elif p.is_dir():
            for mf in p.rglob("metrics.json"):
                if (mf.parent / "experiment_metadata.json").is_file() or (mf.parent / "model_config.json").is_file():
                    found.add(mf.parent.resolve())
    return sorted(found)


def _read_history_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            parsed: Dict[str, Any] = {"stage": r.get("stage", "stage1")}
            for k in ("epoch", "global_step"):
                if r.get(k):
                    parsed[k] = int(float(r[k]))
            for k in ("train_loss", "val_loss", "val_cer", "val_wer", "val_exact_match", "lr", "epoch_seconds", "peak_gpu_mb"):
                if r.get(k):
                    parsed[k] = float(r[k])
            rows.append(parsed)
    return rows


def _read_predictions_csv(path: Path, limit: int = 20) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    out: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i >= limit:
                break
            out.append(dict(r))
    return out


def compare_and_rank(
    search_roots: Sequence[Path | str],
    out_dir: Path | str,
    *,
    expected_dataset_fingerprint: Optional[str] = None,
    historical_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Collect all completed experiments, verify fingerprint parity, rank by validation CER, and export artifacts."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    exp_dirs = discover_experiments(search_roots)
    loaded: List[Dict[str, Any]] = []
    histories: Dict[str, List[Dict[str, Any]]] = {}
    pred_samples: Dict[str, List[Dict[str, str]]] = {}

    fp_counter: Counter = Counter()
    seen_eids: set[str] = set()
    raw_completed_ids: set[str] = set()
    for d in exp_dirs:
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        raw_eid = str(m.get("experiment_id", d.name))
        raw_completed_ids.add(raw_eid)
        eid = raw_eid
        if eid in seen_eids:
            cand = f"{raw_eid}__{d.name}"
            idx = 2
            while cand in seen_eids:
                cand = f"{raw_eid}__{d.name}_{idx}"
                idx += 1
            eid = cand
        seen_eids.add(eid)
        dfp = m.get("dataset_fingerprint", "unknown")
        sfp = m.get("split_fingerprint", "unknown")
        fp_counter[(dfp, sfp)] += 1
        val = m.get("validation", {})
        test = m.get("test") or {}
        entry = {
            "experiment_id": eid,
            "model_name": m.get("model_name", m.get("arch", eid)),
            "arch": m.get("arch", "unknown"),
            "execution_mode": m.get("execution_mode", "unknown"),
            "data_variant": m.get("data_variant", "gold_silver"),
            "augmentation_enabled": bool(m.get("augmentation_enabled", False)),
            "checkpoint_averaging_used": bool(m.get("checkpoint_averaging_used", False)),
            "dataset_fingerprint": dfp,
            "split_fingerprint": sfp,
            "val_cer": val.get("CER"),
            "val_wer": val.get("WER"),
            "val_exact_match": val.get("exact_match"),
            "val_ins_rate": val.get("insertion_rate"),
            "val_del_rate": val.get("deletion_rate"),
            "val_sub_rate": val.get("substitution_rate"),
            "test_cer": test.get("CER") if test else None,
            "test_wer": test.get("WER") if test else None,
            "test_exact_match": test.get("exact_match") if test else None,
            "core_probes_cer": (m.get("core_probes") or {}).get("metrics", {}).get("CER"),
            "english_probes_cer": (m.get("english_loanword_probes") or {}).get("metrics", {}).get("CER"),
            "trainable_params": (m.get("parameters") or {}).get("trainable_params", 0),
            "training_rows": m.get("training_rows", 0),
            "epochs_completed": m.get("epochs_completed", 0),
            "training_time_seconds": m.get("training_time_seconds", 0.0),
            "inference_docs_per_second": m.get("inference_docs_per_second", 0.0),
            "inference_chars_per_second": m.get("inference_chars_per_second", 0.0),
            "peak_gpu_memory_mb": m.get("peak_gpu_memory_mb", 0.0),
            "decoding_config": m.get("decoding_config", {}),
            "result_dir": str(d),
            "best_checkpoint": str(d / "best_model.pt") if (d / "best_model.pt").is_file() else None,
            "status": "completed",
        }
        loaded.append(entry)
        histories[eid] = _read_history_csv(d / "training_history.csv")
        pred_samples[eid] = _read_predictions_csv(d / "predictions.csv", limit=15)

    # Determine canonical fingerprint for fair ranking
    canonical_dfp = expected_dataset_fingerprint
    canonical_sfp = None
    if canonical_dfp is None and fp_counter:
        (canonical_dfp, canonical_sfp), _ = fp_counter.most_common(1)[0]

    compatible: List[Dict[str, Any]] = []
    incompatible: List[Dict[str, Any]] = []
    for e in loaded:
        is_compat = (canonical_dfp is None) or (e["dataset_fingerprint"] == canonical_dfp)
        if canonical_sfp and e["split_fingerprint"] != canonical_sfp:
            is_compat = False
        e["fingerprint_compatible"] = is_compat
        if is_compat:
            compatible.append(e)
        else:
            incompatible.append(e)

    # Primary sort: validation CER ascending; tie-break by WER, -exact_match, -inference speed, param count
    compatible.sort(
        key=lambda r: (
            r["val_cer"] if r["val_cer"] is not None else 999.0,
            r["val_wer"] if r["val_wer"] is not None else 999.0,
            -(r["val_exact_match"] or 0.0),
            -(r["inference_chars_per_second"] or 0.0),
            r["trainable_params"] or 0,
        )
    )
    for rank_i, row in enumerate(compatible, start=1):
        row["rank"] = rank_i

    # Mark pending core models cleanly without fabricating numbers
    completed_ids = raw_completed_ids | {r["experiment_id"] for r in loaded}
    pending = [
        {"experiment_id": cid, "status": "pending_kaggle_execution"}
        for cid in EXPECTED_CORE_EXPERIMENTS
        if cid not in completed_ids
    ]

    # Build side-by-side predictions across compatible models
    side_by_side: List[Dict[str, Any]] = []
    if compatible:
        anchor_id = compatible[0]["experiment_id"]
        anchor_preds = pred_samples.get(anchor_id, [])
        by_model_id = {
            eid: {row.get("ID", str(i)): row.get("prediction", "") for i, row in enumerate(rows)}
            for eid, rows in pred_samples.items()
        }
        for i, row in enumerate(anchor_preds[:10]):
            rec_id = row.get("ID", str(i))
            entry = {
                "ID": rec_id,
                "mode": row.get("mode", ""),
                "source": row.get("source", "")[:220],
                "reference": row.get("reference", "")[:220],
                "predictions": {r["experiment_id"]: by_model_id.get(r["experiment_id"], {}).get(rec_id, "")[:220] for r in compatible},
            }
            side_by_side.append(entry)

    # Key evidence-driven conclusions
    def _best_matching(pred_fn) -> Optional[Dict[str, Any]]:
        matches = [r for r in compatible if pred_fn(r)]
        return matches[0] if matches else None

    best_overall = compatible[0] if compatible else None
    best_char_tf = _best_matching(lambda r: r["arch"] == "char_transformer")
    best_hybrid = _best_matching(lambda r: r["arch"] == "hybrid_cnn_transformer")
    best_bilstm = _best_matching(lambda r: r["arch"] == "bilstm_attention")
    most_efficient = (
        max(compatible, key=lambda r: r.get("inference_chars_per_second", 0.0)) if compatible else None
    )

    # Ablation deltas (strictly from real measured experiments!)
    basic_run = _best_matching(lambda r: r["data_variant"] == "basic")
    adv_same_arch = (
        _best_matching(lambda r: r["arch"] == basic_run["arch"] and r["data_variant"] != "basic")
        if basic_run
        else None
    )
    cleaning_delta = (
        round(adv_same_arch["val_cer"] - basic_run["val_cer"], 6)
        if (basic_run and adv_same_arch and basic_run["val_cer"] is not None and adv_same_arch["val_cer"] is not None)
        else None
    )
    hybrid_delta = (
        round(best_hybrid["val_cer"] - best_char_tf["val_cer"], 6)
        if (best_hybrid and best_char_tf and best_hybrid["val_cer"] is not None and best_char_tf["val_cer"] is not None)
        else None
    )

    target_achieved = bool(best_overall and best_overall["val_cer"] is not None and best_overall["val_cer"] < 0.06)
    stretch_achieved = bool(best_overall and best_overall["val_cer"] is not None and best_overall["val_cer"] < 0.04)

    charts = plot_comparison_charts(compatible, {r["experiment_id"]: histories.get(r["experiment_id"], []) for r in compatible}, out / "charts")

    historical_data = None
    if historical_path and Path(historical_path).is_file():
        historical_data = json.loads(Path(historical_path).read_text(encoding="utf-8"))

    summary = {
        "canonical_dataset_fingerprint": canonical_dfp,
        "canonical_split_fingerprint": canonical_sfp,
        "completed_count": len(compatible),
        "incompatible_count": len(incompatible),
        "pending_count": len(pending),
        "leaderboard": compatible,
        "incompatible_experiments": incompatible,
        "pending_experiments": pending,
        "highlights": {
            "best_overall": best_overall,
            "best_char_transformer": best_char_tf,
            "best_hybrid_cnn_transformer": best_hybrid,
            "best_bilstm_baseline": best_bilstm,
            "most_efficient_inference": most_efficient,
            "target_below_6pct_achieved": target_achieved,
            "stretch_below_4pct_achieved": stretch_achieved,
            "cleaning_cer_delta": cleaning_delta,
            "hybrid_vs_char_tf_cer_delta": hybrid_delta,
        },
        "side_by_side_predictions": side_by_side,
        "charts": charts,
        "historical_reference": historical_data,
    }

    atomic_write_json(out / "comparison_summary.json", summary)
    if best_overall:
        atomic_write_json(
            out / "winner_config.json",
            {
                "selected_by": "validation_CER",
                "experiment_id": best_overall["experiment_id"],
                "arch": best_overall["arch"],
                "val_cer": best_overall["val_cer"],
                "dataset_fingerprint": best_overall["dataset_fingerprint"],
                "split_fingerprint": best_overall["split_fingerprint"],
                "best_checkpoint": best_overall["best_checkpoint"],
            },
        )

    # Export CSV leaderboard
    csv_fields = [
        "rank", "experiment_id", "arch", "data_variant", "val_cer", "val_wer",
        "val_exact_match", "test_cer", "trainable_params", "training_time_seconds",
        "inference_chars_per_second", "peak_gpu_memory_mb", "execution_mode",
    ]
    with (out / "leaderboard.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for row in compatible:
            writer.writerow(row)

    # Export Markdown leaderboard summary
    md_lines = [
        "# Model Comparison & Validation Leaderboard",
        "",
        f"- **Canonical Dataset Fingerprint:** `{canonical_dfp or 'Pending'}`",
        f"- **Completed Compatible Experiments:** {len(compatible)}",
        f"- **Incompatible (Flagged) Experiments:** {len(incompatible)}",
        f"- **Pending Core Experiments:** {len(pending)}",
        f"- **Target (<6% Validation CER) Achieved:** {'YES' if target_achieved else ('PENDING' if not compatible else 'NOT YET')}",
        "",
    ]
    def _fmt_pct_md(v: Optional[float], fallback: str = "—") -> str:
        return f"{v:.2%}" if v is not None else fallback

    if compatible:
        md_lines += [
            "| Rank | Experiment | Architecture | Variant | Val CER ↓ | Val WER ↓ | Exact ↑ | Test CER (Held-Out) | Params | Train Time | Speed (ch/s) |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in compatible:
            tc = _fmt_pct_md(r["test_cer"], "Not evaluated")
            md_lines.append(
                f"| {r['rank']} | {r['experiment_id']} | `{r['arch']}` | {r['data_variant']} | "
                f"**{_fmt_pct_md(r['val_cer'])}** | {_fmt_pct_md(r['val_wer'])} | {_fmt_pct_md(r['val_exact_match'])} | {tc} | "
                f"{r['trainable_params']:,} | {r['training_time_seconds']/60:.1f}m | {r['inference_chars_per_second']:.0f} |"
            )
    else:
        md_lines.append("_No completed experiments found yet. Run Notebooks 01–04 on Kaggle and re-run Notebook 05._")

    if pending:
        md_lines += ["", "## Pending Experiments", ""]
        for p_item in pending:
            md_lines.append(f"- `{p_item['experiment_id']}` — pending Kaggle execution")

    if incompatible:
        md_lines += ["", "## Flagged Incompatible Experiments (Excluded from Ranking)", ""]
        for inc in incompatible:
            md_lines.append(
                f"- `{inc['experiment_id']}` (dataset fingerprint `{inc['dataset_fingerprint'][:12]}` != canonical `{str(canonical_dfp)[:12]}`)"
            )

    atomic_write_text(out / "leaderboard.md", "\n".join(md_lines) + "\n")
    return summary
