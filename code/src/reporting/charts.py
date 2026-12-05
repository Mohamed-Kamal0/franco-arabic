"""Publication-quality Matplotlib charts, cleaning distributions, and architecture diagrams."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

PALETTE = ["#1D4ED8", "#0F766E", "#D97706", "#DC2626", "#7C3AED", "#0284C7", "#475569"]


def _style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_training_artifacts(history: Sequence[Dict[str, Any]], out_dir: Path | str) -> Dict[str, str]:
    """Generate standardized training_curves.png, cer_curves.png, and wer_curves.png."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not history:
        return {}
    epochs = [h["epoch"] for h in history]
    train_loss = [h.get("train_loss", 0.0) for h in history]
    val_loss = [h.get("val_loss", 0.0) for h in history]
    val_cer = [100.0 * h.get("val_cer", 0.0) for h in history]
    val_wer = [100.0 * h.get("val_wer", 0.0) for h in history]
    val_em = [100.0 * h.get("val_exact_match", 0.0) for h in history]

    saved: Dict[str, str] = {}

    # 1. Loss curves
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.plot(epochs, train_loss, marker="o", lw=2, color=PALETTE[0], label="Train Loss")
    if any(v > 0 for v in val_loss):
        ax.plot(epochs, val_loss, marker="s", lw=2, color=PALETTE[2], label="Validation Loss")
    _style_ax(ax, "Training & Validation Cross-Entropy Loss", "Epoch", "Token Loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    p_loss = out / "training_curves.png"
    fig.savefig(p_loss)
    plt.close(fig)
    saved["training_curves"] = str(p_loss)

    # 2. CER curve
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.plot(epochs, val_cer, marker="o", lw=2.2, color=PALETTE[1], label="Validation CER (%)")
    ax.axhline(6.0, color="#DC2626", linestyle="--", lw=1.4, label="Primary Target (6.0%)")
    ax.axhline(4.0, color="#059669", linestyle=":", lw=1.4, label="Stretch Target (4.0%)")
    best_idx = int(np.argmin(val_cer))
    ax.scatter([epochs[best_idx]], [val_cer[best_idx]], color="#DC2626", zorder=5, s=55)
    ax.annotate(f"Best: {val_cer[best_idx]:.2f}%", (epochs[best_idx], val_cer[best_idx]), textcoords="offset points", xytext=(8, 8), fontsize=9, fontweight="bold")
    _style_ax(ax, "Validation Character Error Rate (CER) Progression", "Epoch", "CER (%) ↓")
    ax.legend(frameon=False)
    fig.tight_layout()
    p_cer = out / "cer_curves.png"
    fig.savefig(p_cer)
    plt.close(fig)
    saved["cer_curves"] = str(p_cer)

    # 3. WER & Exact Match curve
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.plot(epochs, val_wer, marker="o", lw=2, color=PALETTE[3], label="Validation WER (%) ↓")
    ax.plot(epochs, val_em, marker="^", lw=2, color=PALETTE[4], label="Exact Match (%) ↑")
    _style_ax(ax, "Validation WER & Exact Match Progression", "Epoch", "Percentage (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    p_wer = out / "wer_curves.png"
    fig.savefig(p_wer)
    plt.close(fig)
    saved["wer_curves"] = str(p_wer)
    return saved


def plot_cleaning_charts(cleaning_report: Dict[str, Any], out_dir: Path | str) -> Dict[str, str]:
    """Generate data cleaning tier distribution, quality score histogram, and rejection reason charts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    # Tier breakdown + Score histogram
    tiers = cleaning_report.get("tier_counts", {})
    deciles = cleaning_report.get("score_deciles", {})
    if tiers or deciles:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
        if tiers:
            names = ["gold", "silver", "bronze", "rejected"]
            vals = [tiers.get(k, 0) for k in names]
            colors = ["#D97706", "#0284C7", "#7C3AED", "#DC2626"]
            bars = axes[0].bar([n.title() for n in names], vals, color=colors, width=0.58)
            for b, v in zip(bars, vals):
                axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:,}", ha="center", va="bottom", fontsize=8.5)
            _style_ax(axes[0], "Dataset Quality Tiers", "Tier", "Segments")
        if deciles:
            labels = list(deciles.keys())
            vals = [deciles[k] for k in labels]
            axes[1].bar(range(len(labels)), vals, color=PALETTE[0], alpha=0.85)
            axes[1].set_xticks(range(len(labels)))
            axes[1].set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
            _style_ax(axes[1], "Composite Phonetic Quality Score Distribution", "Score Decile", "Segments")
        fig.tight_layout()
        p = out / "cleaning_tiers_and_scores.png"
        fig.savefig(p)
        plt.close(fig)
        saved["cleaning_tiers_and_scores"] = str(p)

    # Rejection reasons horizontal bar chart
    rej = cleaning_report.get("rejection_reasons", {})
    if rej:
        top_rej = sorted(rej.items(), key=lambda kv: kv[1], reverse=True)[:12]
        labels = [k.replace("_", " ").title() for k, _ in top_rej][::-1]
        vals = [v for _, v in top_rej][::-1]
        fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=150)
        bars = ax.barh(labels, vals, color="#DC2626", alpha=0.85)
        for b, v in zip(bars, vals):
            ax.text(v, b.get_y() + b.get_height() / 2, f" {v:,}", va="center", fontsize=8.5)
        _style_ax(ax, "Top Data Cleaning Rejection Reasons", "Rejected Segments", "")
        fig.tight_layout()
        p = out / "cleaning_rejections.png"
        fig.savefig(p)
        plt.close(fig)
        saved["cleaning_rejections"] = str(p)

    return saved


def plot_comparison_charts(
    leaderboard: Sequence[Dict[str, Any]],
    histories: Dict[str, List[Dict[str, Any]]],
    out_dir: Path | str,
) -> Dict[str, str]:
    """Generate all cross-model comparison charts for 05_Model_Comparison_and_Ranking & PDF report."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}
    valid = [r for r in leaderboard if r.get("val_cer") is not None]
    if not valid:
        return saved

    names = [r["experiment_id"] for r in valid]
    cers = [100.0 * r["val_cer"] for r in valid]
    wers = [100.0 * r["val_wer"] for r in valid]
    ems = [100.0 * r.get("val_exact_match", 0.0) for r in valid]
    params_m = [r.get("trainable_params", 0) / 1e6 for r in valid]
    train_min = [r.get("training_time_seconds", 0.0) / 60.0 for r in valid]
    speed = [r.get("inference_chars_per_second", 0.0) for r in valid]

    # 1. CER & WER Bar Comparison
    bar_colors = [PALETTE[i % len(PALETTE)] for i in range(len(names))]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)
    x = np.arange(len(names))
    b1 = axes[0].bar(x, cers, color=bar_colors, width=0.58)
    axes[0].axhline(6.0, color="#DC2626", linestyle="--", lw=1.3, label="Target <6%")
    axes[0].axhline(4.0, color="#059669", linestyle=":", lw=1.3, label="Stretch <4%")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=25, ha="right", fontsize=8.5)
    for b, v in zip(b1, cers):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    _style_ax(axes[0], "Validation CER Comparison (Lower is Better)", "", "CER (%) ↓")
    axes[0].legend(frameon=False, fontsize=8)

    b2 = axes[1].bar(x, wers, color=bar_colors, alpha=0.82, width=0.58)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=25, ha="right", fontsize=8.5)
    for b, v in zip(b2, wers):
        axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
    _style_ax(axes[1], "Validation WER Comparison (Lower is Better)", "", "WER (%) ↓")
    fig.tight_layout()
    p = out / "comparison_cer_wer.png"
    fig.savefig(p)
    plt.close(fig)
    saved["comparison_cer_wer"] = str(p)

    # 2. Convergence Curves across models
    if histories:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=150)
        for idx, (eid, hist) in enumerate(histories.items()):
            if not hist:
                continue
            c = PALETTE[idx % len(PALETTE)]
            eps = [h["epoch"] for h in hist]
            axes[0].plot(eps, [h.get("train_loss", 0.0) for h in hist], lw=2, marker="o", ms=3.5, color=c, label=eid)
            axes[1].plot(eps, [100.0 * h.get("val_cer", 0.0) for h in hist], lw=2, marker="o", ms=3.5, color=c, label=eid)
        axes[1].axhline(6.0, color="#DC2626", linestyle="--", lw=1.2, label="6% Target")
        _style_ax(axes[0], "Training Loss Convergence", "Epoch", "Token Loss")
        _style_ax(axes[1], "Validation CER Convergence", "Epoch", "CER (%) ↓")
        axes[0].legend(frameon=False, fontsize=8)
        axes[1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        p = out / "comparison_convergence.png"
        fig.savefig(p)
        plt.close(fig)
        saved["comparison_convergence"] = str(p)

    # 3. Efficiency Trade-off: Parameters vs CER & Training Time / Inference Speed
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), dpi=150)
    axes[0].scatter(params_m, cers, s=90, c=bar_colors, zorder=4)
    for nm, px, py in zip(names, params_m, cers):
        axes[0].annotate(nm, (px, py), textcoords="offset points", xytext=(5, 5), fontsize=8)
    _style_ax(axes[0], "Accuracy vs. Model Size", "Parameters (Millions)", "Val CER (%) ↓")

    axes[1].bar(x, train_min, color=bar_colors, alpha=0.85, width=0.55)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    _style_ax(axes[1], "Training Wall Time", "", "Minutes")

    axes[2].bar(x, speed, color=bar_colors, alpha=0.85, width=0.55)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    _style_ax(axes[2], "Inference Throughput", "", "Chars / Second ↑")
    fig.tight_layout()
    p = out / "comparison_efficiency.png"
    fig.savefig(p)
    plt.close(fig)
    saved["comparison_efficiency"] = str(p)

    # 4. Exact Match comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    b = ax.bar(x, ems, color=bar_colors, width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8.5)
    for bar, v in zip(b, ems):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
    _style_ax(ax, "Validation Exact Match Rate (Higher is Better)", "", "Exact Match (%) ↑")
    fig.tight_layout()
    p = out / "comparison_exact_match.png"
    fig.savefig(p)
    plt.close(fig)
    saved["comparison_exact_match"] = str(p)

    return saved


def draw_cleaning_pipeline_diagram(out_path: Path | str) -> str:
    """Render a crisp vector-like diagram of the run-once multi-stage data cleaning pipeline."""
    fig, ax = plt.subplots(figsize=(11.0, 3.6), dpi=180)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    boxes = [
        (0.2, 1.35, 1.55, 1.25, "#EFF6FF", "#1D4ED8", "1. Freeze Splits\nSource-Only Hash\nVal/Test Verbatim\n0-Leakage Lock"),
        (2.0, 1.35, 1.65, 1.25, "#F0FDFA", "#0F766E", "2. DP Segmentation\nMultiline Align\nLossless Norm\nKeep 0-9 & Punct"),
        (3.9, 1.35, 1.75, 1.25, "#FEF3C7", "#D97706", "3. 8-Signal Audit\nSkeleton + Word DP\nRev N-Gram + 3-Fold\nOOF Verifier"),
        (5.9, 1.35, 1.70, 1.25, "#FEF2F2", "#DC2626", "4. Semantic Filter\n400+ EN Watchlist\nFalse Cognates\nClitic Stemmer"),
        (7.85, 1.35, 1.50, 1.25, "#F5F3FF", "#7C3AED", "5. Repair & Dedup\n>=96% Consensus\nConflict Resolver\nAudit Trail"),
        (9.55, 1.35, 1.30, 1.25, "#ECFDF5", "#059669", "6. Export Once\nGold/Silver/Bronze\nSHA-256 Lock\nParquet Views"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor=fc, edgecolor=ec, lw=1.6)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A")

    arrow_xs = [(1.80, 1.98), (3.70, 3.88), (5.70, 5.88), (7.65, 7.83), (9.40, 9.53)]
    for x1, x2 in arrow_xs:
        ax.annotate("", xy=(x2, 1.97), xytext=(x1, 1.97), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.8))

    ax.text(5.5, 3.15, "Run-Once Evidence-Driven Data Curation Pipeline (00_Advanced_Data_Cleaning.ipynb)", ha="center", fontsize=11, fontweight="bold", color="#0F172A")
    ax.text(5.5, 0.55, "Output: /kaggle/working/cleaned_dataset/  ->  Reused identically by Notebooks 01, 02, 03, 04, and 05 via SHA-256 Fingerprint", ha="center", fontsize=8.8, style="italic", color="#475569")

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    return str(dest)


def draw_architecture_comparison_diagram(out_path: Path | str) -> str:
    """Render a side-by-side architectural schematic of the three retained neural models."""
    fig, ax = plt.subplots(figsize=(11.2, 5.0), dpi=180)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    ax.text(5.6, 4.7, "Retained Character-Level Model Architectures", ha="center", fontsize=11.5, fontweight="bold", color="#0F172A")

    cols = [
        (
            0.25, "Model 1: BiLSTM + Attention", "#1D4ED8", "#EFF6FF",
            [
                "Input Franco Characters (c_1..c_S)",
                "Char Embedding (d=256)",
                "2-Layer Bidirectional LSTM Encoder",
                "Bahdanau / Luong Attention",
                "2-Layer Input-Feeding LSTM Decoder",
                "Linear Head -> Arabic Char Output",
            ],
        ),
        (
            3.95, "Model 2: Character Transformer", "#0F766E", "#F0FDFA",
            [
                "Input Franco Characters (c_1..c_S)",
                "Scaled Char Emb + Sinusoidal PE",
                "6x Pre-Norm SwiGLU + RoPE Encoder",
                "Aux CTC Head (train) + Soft Diag Bias",
                "6x Pre-Norm SwiGLU + RoPE Decoder",
                "Tied Output Head -> KV-Cached Beam",
            ],
        ),
        (
            7.65, "Model 3: Controlled Hybrid Factorial", "#7C3AED", "#F5F3FF",
            [
                "Char + Phonetic (Type/Bnd/Digit/Digraph)",
                "Sigmoid Gated Feature Fusion (+/-)",
                "Multi-Scale Conv1D k=2,3,4,5 (+/-)",
                "6x Pre-Norm SwiGLU + RoPE Encoder",
                "Aux CTC + Soft Diagonal Cross-Attn",
                "6x Decoder -> Stat Phonetic Rerank",
            ],
        ),
    ]

    for cx, title, ec, fc, blocks in cols:
        frame = FancyBboxPatch((cx, 0.25), 3.3, 4.15, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor="#FFFFFF", edgecolor=ec, lw=1.8)
        ax.add_patch(frame)
        ax.text(cx + 1.65, 4.18, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=ec)
        y = 3.55
        for idx, btxt in enumerate(blocks):
            bp = FancyBboxPatch((cx + 0.16, y), 2.98, 0.44, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor=fc, edgecolor=ec, lw=1.0)
            ax.add_patch(bp)
            ax.text(cx + 1.65, y + 0.22, btxt, ha="center", va="center", fontsize=7.6, color="#0F172A")
            if idx < len(blocks) - 1:
                ax.annotate("", xy=(cx + 1.65, y - 0.13), xytext=(cx + 1.65, y), arrowprops=dict(arrowstyle="->", color=ec, lw=1.2))
            y -= 0.60

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)
    return str(dest)
