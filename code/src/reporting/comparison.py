"""Automatic experiment discovery, fingerprint compatibility verification, model ranking, and ablation synthesis."""
from __future__ import annotations

import csv
import json
import math
from ..utils.io import sha256_json
from ..evaluation.metrics import EVALUATION_PROTOCOL, compute_corpus_metrics, paired_bootstrap_cer_ci
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..utils.io import atomic_write_json, atomic_write_text
from .charts import plot_comparison_charts

EXPECTED_CORE_EXPERIMENTS = (
    "01_rule_based_phonetic",
    "03_char_transformer",
    "05_char_cnn_transformer",
    "06_char_phonetic_cnn_transformer",
    "07_best_optimized_model",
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
    return sorted(d for d in found if "locked_test" not in d.parts)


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


def _read_predictions_csv(path: Path, limit: Optional[int] = None) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    out: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if limit is not None and i >= limit:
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
    predictions: Dict[str, List[str]] = {}
    references: Dict[str, List[str]] = {}
    pred_samples: Dict[str, List[Dict[str, str]]] = {}

    fp_counter: Counter = Counter()
    seen_eids: set[str] = set()
    for d in exp_dirs:
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        raw_eid = str(m.get("experiment_id", d.name))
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
        panel_id = m.get("validation_panel_sha256")
        protocol = m.get("evaluation_protocol")
        full = m.get("full_validation_panel", False)
        rows = _read_predictions_csv(d / "predictions.csv")
        verified_scores = False
        if rows and all({"ID","source","reference","prediction"} <= r.keys() for r in rows):
            refs = [r["reference"] for r in rows]
            preds = [r["prediction"] for r in rows]
            observed_panel = sha256_json([(r["ID"], r["source"], r["reference"]) for r in rows])
            counts = compute_corpus_metrics(refs, preds)
            logged = m.get("validation", {})
            verified_scores = (observed_panel == panel_id and
                all(counts[k] == logged.get(k) for k in
                    ("rows", "char_edits", "ref_chars", "word_edits", "ref_words", "exact_matches")) and
                all(math.isclose(counts[k], logged.get(k, -1), abs_tol=1e-12) for k in ("CER","WER","exact_match")))
            if verified_scores:
                references[eid], predictions[eid] = refs, preds
        if verified_scores and panel_id and protocol == EVALUATION_PROTOCOL and (not expected_dataset_fingerprint or dfp == expected_dataset_fingerprint):
            fp_counter[(dfp, sfp, panel_id, full)] += 1
        meta_path = d / "experiment_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        hp = meta.get("hyperparameters", {})
        backbone = {k: v for k, v in hp.get("model", {}).items() if k in
                    ("d_model","nhead","enc_layers","dec_layers","ffn_dim","dropout","activation","norm_type",
                     "use_rope","use_diagonal_bias","diag_bias_init","ctc_weight")}
        train = {k:v for k,v in hp.get("training", {}).items() if k != "data_config"}
        budget = [backbone, train, hp.get("data"), meta.get("world_size"), m.get("training_rows")]
        clean_control = [hp.get("model"), train, {k:v for k,v in hp.get("data", {}).items() if k != "variant"}]
        val = m.get("validation", {})
        test = m.get("test") or {}
        mcfg = json.loads((d / "model_config.json").read_text(encoding="utf-8")) if (d / "model_config.json").is_file() else {}
        arch = m.get("arch", "unknown")
        # Normalize feature flags across all 4 controlled Transformer variants
        if arch == "char_transformer":
            feat_flags = {"use_cnn": False, "use_phonetic_features": False, "use_word_boundaries": False, "use_word_pooling": False}
        elif arch in ("char_cnn_transformer", "char_phonetic_transformer", "char_phonetic_cnn_transformer", "hybrid_cnn_transformer"):
            feat_flags = {
                "use_cnn": bool(mcfg.get("use_cnn", arch != "char_phonetic_transformer")),
                "use_phonetic_features": bool(mcfg.get("use_phonetic_features", arch != "char_cnn_transformer")),
                "use_word_boundaries": bool(mcfg.get("use_word_boundaries", mcfg.get("use_phonetic_features", arch != "char_cnn_transformer"))),
                "use_word_pooling": bool(mcfg.get("use_word_pooling", False)),
            }
        else:
            feat_flags = {"use_cnn": False, "use_phonetic_features": False, "use_word_boundaries": False, "use_word_pooling": False}
        feat_flags["use_emission_prior"] = bool(mcfg.get("use_emission_prior", False))
        entry = {
            "experiment_id": eid,
            "model_name": m.get("model_name", m.get("arch", eid)),
            "arch": arch,
            "model_feature_flags": feat_flags,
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
            "full_panel": full, "panel_id": panel_id, "protocol": protocol,
            "budget": sha256_json(budget), "clean_control": sha256_json(clean_control),
        }
        entry["prediction_scores_verified"] = verified_scores
        entry["source_experiment_id"] = raw_eid
        entry["decoding_trials"] = m.get("decoding_trials", [])
        error_path = d / "error_analysis.json"
        entry["edit_categories"] = (json.loads(error_path.read_text(encoding="utf-8")).get("edit_categories", {})
                                   if error_path.is_file() else {})
        loaded.append(entry)
        histories[eid] = _read_history_csv(d / "training_history.csv")
        pred_samples[eid] = rows[:15]

    # Determine canonical fingerprint for fair ranking
    canonical_dfp = expected_dataset_fingerprint
    canonical_sfp = None
    canonical_panel = None
    if fp_counter:
        # A full frozen panel takes precedence over smoke subsets. Never use scores to pick a cohort.
        canonical_dfp, canonical_sfp, canonical_panel, _ = max(fp_counter, key=lambda k: (k[3], fp_counter[k], k[:3]))
    compatible: List[Dict[str, Any]] = []
    incompatible: List[Dict[str, Any]] = []
    for e in loaded:
        is_compat = (e["prediction_scores_verified"] and e["dataset_fingerprint"] == canonical_dfp and e["split_fingerprint"] == canonical_sfp
                     and e["panel_id"] is not None and e["panel_id"] == canonical_panel
                     and e["protocol"] == EVALUATION_PROTOCOL and isinstance(e["val_cer"], (float, int))
                     and math.isfinite(e["val_cer"]) and e["val_cer"] >= 0)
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

    if compatible:
        lead = compatible[0]["experiment_id"]
        for row in compatible[1:]:
            other = row["experiment_id"]
            row["cer_difference_to_leader"] = {
                "difference": row["val_cer"] - compatible[0]["val_cer"],
                **paired_bootstrap_cer_ci(references[lead], predictions[other], predictions[lead])
            }

    # Mark pending core models cleanly without fabricating numbers
    completed_ids = {r["source_experiment_id"] for r in compatible}
    canonical_runs = {"rule_based_phonetic":"01_rule_based_phonetic", "statistical_backoff":"01_statistical_backoff",
                      "char_transformer":"03_char_transformer", "char_cnn_transformer":"05_char_cnn_transformer",
                      "hybrid_cnn_transformer":"06_char_phonetic_cnn_transformer"}
    completed_ids.update(canonical_runs.get(r["arch"]) for r in compatible if r["full_panel"])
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
    best_char_tf = _best_matching(
        lambda r: r["arch"] == "char_transformer" and r["data_variant"] == "gold_silver" and not r["augmentation_enabled"]
        or (
            r["arch"] in ("char_cnn_transformer", "char_phonetic_transformer", "char_phonetic_cnn_transformer", "hybrid_cnn_transformer")
            and not r["model_feature_flags"]["use_cnn"]
            and not r["model_feature_flags"]["use_phonetic_features"]
        )
    )
    def _matched_transformer(pred):
        return _best_matching(lambda r: best_char_tf is not None and r["budget"] == best_char_tf["budget"] and pred(r))

    best_char_cnn = _matched_transformer(
        lambda r: r["arch"] == "char_cnn_transformer"
        or (
            r["arch"] in ("char_phonetic_cnn_transformer", "hybrid_cnn_transformer")
            and r["model_feature_flags"]["use_cnn"]
            and not r["model_feature_flags"]["use_phonetic_features"]
        )
    )
    best_char_phon = _matched_transformer(
        lambda r: r["arch"] == "char_phonetic_transformer"
        or (
            r["arch"] in ("char_phonetic_cnn_transformer", "hybrid_cnn_transformer")
            and not r["model_feature_flags"]["use_cnn"]
            and r["model_feature_flags"]["use_phonetic_features"]
        )
    )
    best_hybrid = _matched_transformer(
        lambda r: r["arch"] in ("char_phonetic_cnn_transformer", "hybrid_cnn_transformer")
        and r["model_feature_flags"]["use_cnn"]
        and r["model_feature_flags"]["use_phonetic_features"]
    )
    best_bilstm = _best_matching(lambda r: r["arch"] == "bilstm_attention")
    best_rule = _best_matching(lambda r: r["arch"] == "rule_based_phonetic")
    most_efficient = (
        max(compatible, key=lambda r: r.get("inference_chars_per_second", 0.0)) if compatible else None
    )

    # Controlled 4-way Transformer factorial analysis & evidence-driven retention decisions
    base_cer = best_char_tf["val_cer"] if (best_char_tf and best_char_tf.get("val_cer") is not None) else None

    def _delta(entry: Optional[Dict[str, Any]]) -> Optional[float]:
        if entry is None or entry.get("val_cer") is None or base_cer is None:
            return None
        return round(entry["val_cer"] - base_cer, 6)

    factorial_variants = [
        {"variant": "Character Transformer", "arch": "char_transformer", "entry": best_char_tf, "delta_vs_char_tf": 0.0 if base_cer is not None else None},
        {"variant": "Character + CNN Transformer", "arch": "char_cnn_transformer", "entry": best_char_cnn, "delta_vs_char_tf": _delta(best_char_cnn)},
        {"variant": "Character + Phonetic Transformer", "arch": "char_phonetic_transformer", "entry": best_char_phon, "delta_vs_char_tf": _delta(best_char_phon)},
        {"variant": "Character + Phonetic + CNN Transformer", "arch": "hybrid_cnn_transformer", "entry": best_hybrid, "delta_vs_char_tf": _delta(best_hybrid)},
    ]
    completed_tf = [fv for fv in factorial_variants if fv["entry"] is not None and fv["entry"].get("val_cer") is not None]
    best_tf_variant = min(completed_tf, key=lambda fv: fv["entry"]["val_cer"]) if completed_tf else None
    ordered_tf = sorted(completed_tf, key=lambda fv: (fv["entry"]["val_cer"], fv["entry"]["val_wer"], fv["arch"]))
    full_comparison = bool(ordered_tf) and all(fv["entry"]["full_panel"] for fv in ordered_tf)
    shortlist = [fv["arch"] for fv in ordered_tf[:3]] if full_comparison else []
    factorial_summary = {
        "kaggle_shortlist_by_validation_cer": shortlist,
        "compared_families": len(completed_tf),
        "reference_char_transformer_cer": base_cer,
        "variants": [
            {
                "variant": fv["variant"],
                "arch": fv["arch"],
                "experiment_id": fv["entry"]["experiment_id"] if fv["entry"] else None,
                "val_cer": fv["entry"]["val_cer"] if fv["entry"] else None,
                "val_wer": fv["entry"]["val_wer"] if fv["entry"] else None,
                "trainable_params": fv["entry"]["trainable_params"] if fv["entry"] else None,
                "delta_vs_char_tf": fv["delta_vs_char_tf"],
                "retained": fv["arch"] in shortlist,
            }
            for fv in factorial_variants
        ],
        "winning_transformer_variant": best_tf_variant["variant"] if best_tf_variant else None,
        "winning_transformer_arch": best_tf_variant["entry"]["arch"] if best_tf_variant else None,
        "winning_feature_flags": best_tf_variant["entry"]["model_feature_flags"] if best_tf_variant else None,
    }

    # Ablation deltas (strictly from real measured experiments!)
    basic_run = _best_matching(lambda r: r["data_variant"] == "basic")
    adv_same_arch = (
        _best_matching(lambda r: r["arch"] == basic_run["arch"] and r["data_variant"] == "gold_silver" and r["clean_control"] == basic_run["clean_control"])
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

    target_achieved = bool(best_overall and best_overall["full_panel"] and best_overall["val_cer"] is not None and best_overall["val_cer"] < 0.06)
    stretch_achieved = bool(best_overall and best_overall["full_panel"] and best_overall["val_cer"] is not None and best_overall["val_cer"] < 0.04)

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
            "best_char_cnn_transformer": best_char_cnn,
            "best_char_phonetic_transformer": best_char_phon,
            "best_hybrid_cnn_transformer": best_hybrid,
            "best_bilstm_baseline": best_bilstm,
            "best_rule_baseline": best_rule,
            "most_efficient_inference": most_efficient,
            "target_below_6pct_achieved": target_achieved,
            "stretch_below_4pct_achieved": stretch_achieved,
            "cleaning_cer_delta": cleaning_delta,
            "hybrid_vs_char_tf_cer_delta": hybrid_delta,
        },
        "transformer_factorial_comparison": factorial_summary,
        "side_by_side_predictions": side_by_side,
        "charts": charts,
        "historical_reference": historical_data,
    }

    atomic_write_json(out / "comparison_summary.json", summary)
    # Preserve rule and restricted-panel results in the table; promote a model only on the complete panel.
    winner = best_overall if best_overall and best_overall["full_panel"] else None
    if winner:
        atomic_write_json(
            out / "winner_config.json",
            {
                "selected_by": "validation_CER",
                "experiment_id": best_overall["experiment_id"],
                "arch": best_overall["arch"],
                "model_feature_flags": best_overall.get("model_feature_flags", {}),
                "val_cer": best_overall["val_cer"],
                "dataset_fingerprint": best_overall["dataset_fingerprint"],
                "split_fingerprint": best_overall["split_fingerprint"],
                "best_checkpoint": best_overall["best_checkpoint"],
            },
        )

    else:
        (out / "winner_config.json").unlink(missing_ok=True)

    neural = next((r for r in compatible if r["best_checkpoint"] and r["full_panel"]), None)
    if neural:
        atomic_write_json(out / "neural_candidate.json", {
            k: neural[k] for k in ("experiment_id", "arch", "model_feature_flags", "val_cer",
                                   "dataset_fingerprint", "split_fingerprint")})
    else:
        (out / "neural_candidate.json").unlink(missing_ok=True)
    atomic_write_json(out / "kaggle_shortlist.json", {"dataset_fingerprint": canonical_dfp, "panel_sha256": canonical_panel, "ranked_architectures": shortlist, "compared_families": len(completed_tf)})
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
        md_lines.append("_No completed experiments found yet. Run Notebooks 01–07 on Kaggle and re-run Notebook 08._")

    md_lines += [
        "",
        "## Controlled 4-Way Transformer Factorial Comparison",
        "",
        "| Variant | Experiment ID | Val CER ↓ | Δ vs. Char TF | Val WER ↓ | Params | Kaggle shortlist |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for fv in factorial_summary["variants"]:
        delta_s = (
            f"{fv['delta_vs_char_tf'] * 100:+.2f} pp"
            if fv["delta_vs_char_tf"] is not None
            else "Pending"
        )
        p_str = f"{fv['trainable_params']:,}" if fv["trainable_params"] is not None else "—"
        ret_s = ("Top three" if fv["retained"] else ("Outside shortlist" if fv["val_cer"] is not None and shortlist else "Pending"))
        md_lines.append(
            f"| {fv['variant']} | `{fv['experiment_id'] or 'Pending'}` | "
            f"{_fmt_pct_md(fv['val_cer'], 'Pending')} | {delta_s} | {_fmt_pct_md(fv['val_wer'], 'Pending')} | "
            f"{p_str} | {ret_s} |"
        )

    if pending:
        md_lines += ["", "## Pending Experiments", ""]
        for p_item in pending:
            md_lines.append(f"- `{p_item['experiment_id']}` — pending Kaggle execution")

    if incompatible:
        md_lines += ["", "## Flagged Incompatible Experiments (Excluded from Ranking)", ""]
        for inc in incompatible:
            md_lines.append(
                f"- `{inc['experiment_id']}` (check dataset, split, evaluated panel, protocol and finite validation metrics)"
            )

    atomic_write_text(out / "leaderboard.md", "\n".join(md_lines) + "\n")
    return summary


def evaluate_locked_winner(summary, data_dir, out_dir, code_dir):
    """Score only the already selected winner and attach its internal test result to the report."""
    import subprocess
    import sys
    from ..data.dataset import verify_cleaned_dataset
    out_dir = Path(out_dir)
    verified = verify_cleaned_dataset(data_dir)
    if not verified["split_manifest"].get("test_has_labels"):
        raise ValueError("The official hidden set has no references. Generate a submission with predict.py.")
    winner = json.loads((out_dir / "winner_config.json").read_text(encoding="utf-8"))
    row = summary["leaderboard"][0]
    if not row["full_panel"] or winner["experiment_id"] != row["experiment_id"]:
        raise ValueError("Final evaluation requires a full-panel validation selection.")
    previous = out_dir / "locked_test_result.json"
    if previous.exists():
        lock = json.loads(previous.read_text(encoding="utf-8"))
        if lock["selection"] != winner:
            raise ValueError("This output already contains a different locked selection")
    dest = out_dir / "locked_test"
    if previous.exists():
        test = lock["test"]
    elif row["arch"] in ("rule_based_phonetic", "statistical_backoff"):
        from eval_rule_baseline import run_rule_baseline
        test = run_rule_baseline(data_dir=data_dir, out_dir=dest, eval_test=True, statistical=row["arch"] == "statistical_backoff")["test"]
    else:
        subprocess.run([sys.executable, str(Path(code_dir) / "evaluate.py"), "--models", row["best_checkpoint"],
                        "--split", "test", "--data", str(data_dir), "--out", str(dest)], check=True)
        test = json.loads((dest / "test_evaluation.json").read_text(encoding="utf-8"))["overall"]
    row.update(test_cer=test["CER"], test_wer=test["WER"], test_exact_match=test["exact_match"])
    summary["highlights"]["best_overall"] = row
    table = out_dir / "leaderboard.csv"
    with table.open(encoding="utf-8", newline="") as f:
        fields = csv.DictReader(f).fieldnames
    with table.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary["leaderboard"])
    report = out_dir / "leaderboard.md"
    lines = report.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith(f"| 1 | {row['experiment_id']} |"):
            cells = line.split("|")
            cells[8] = f" {test['CER']:.2%} "
            lines[i] = "|".join(cells)
    atomic_write_text(report, "\n".join(lines) + "\n")
    atomic_write_json(out_dir / "locked_test_result.json", {"selection": winner, "test": test})
    atomic_write_json(out_dir / "comparison_summary.json", summary)
    return summary
