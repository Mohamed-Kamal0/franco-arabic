"""Atomic full-state checkpointing, resume compatibility verification, and top-K checkpoint averaging."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from ..data.tokenizer import CharacterTokenizer
from ..models.factory import build_model


def atomic_torch_save(payload: Dict[str, Any], path: Path | str) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.partial.{os.getpid()}")
    torch.save(payload, tmp)
    tmp.replace(dest)
    return dest


def verify_checkpoint_compatibility(
    ckpt: Dict[str, Any],
    *,
    dataset_fingerprint: str,
    split_fingerprint: str,
    model_config: Dict[str, Any],
    allow_arch_upgrade: bool = False,
) -> None:
    ckpt_dfp = ckpt.get("dataset_fingerprint")
    ckpt_sfp = ckpt.get("split_fingerprint")
    if dataset_fingerprint and ckpt_dfp != dataset_fingerprint:
        raise ValueError(
            f"Checkpoint dataset fingerprint mismatch! Checkpoint={str(ckpt_dfp)[:16]}, Current={dataset_fingerprint[:16]}. "
            "Attach the exact cleaned dataset used to create this checkpoint."
        )
    if split_fingerprint and ckpt_sfp != split_fingerprint:
        raise ValueError(
            f"Checkpoint split fingerprint mismatch! Checkpoint={ckpt_sfp}, Current={split_fingerprint}."
        )
    saved_cfg = ckpt.get("model_config", {})
    saved_arch = saved_cfg.get("arch")
    cur_arch = model_config.get("arch")
    if allow_arch_upgrade:
        for dim_key in ("d_model", "nhead", "ffn_dim", "dec_layers"):
            if saved_cfg.get(dim_key) != model_config.get(dim_key):
                raise ValueError(
                    f"Warm-start upgrade requires matching {dim_key}: saved={saved_cfg.get(dim_key)}, current={model_config.get(dim_key)}"
                )
        if int(model_config.get("enc_layers", 0)) < int(saved_cfg.get("enc_layers", 0)):
            raise ValueError("Warm-start upgrade cannot shrink enc_layers.")
    elif saved_arch and cur_arch and saved_arch != cur_arch:
        raise ValueError(f"Checkpoint architecture {saved_arch!r} does not match current {cur_arch!r}.")


def load_warmstart_weights(
    model: nn.Module,
    ckpt_state: Dict[str, torch.Tensor],
    old_tokenizer: CharacterTokenizer,
    new_tokenizer: CharacterTokenizer,
) -> Dict[str, int]:
    """Load compatible parent weights into an upgraded model, preserving embeddings and zero-init extensions."""
    target_sd = model.state_dict()
    copied = 0
    vocab_resized = 0
    src_emb = ckpt_state.get("src_emb.weight")
    tgt_emb = ckpt_state.get("tgt_emb.weight")
    tgt_norm = float(tgt_emb[4:].norm(dim=-1).mean().item()) if tgt_emb is not None and tgt_emb.size(0) > 4 else 0.05

    with torch.no_grad():
        for name, dst_tensor in target_sd.items():
            if name not in ckpt_state:
                continue
            src_tensor = ckpt_state[name]
            if src_tensor.shape == dst_tensor.shape:
                dst_tensor.copy_(src_tensor)
                copied += 1
            elif name in ("tgt_emb.weight", "out_proj.weight", "ctc_head.weight") and src_tensor.ndim == 2 and src_tensor.size(1) == dst_tensor.size(1):
                # Map existing target tokens by symbol so expanded vocab preserves exact weights
                for old_idx, tok_str in enumerate(old_tokenizer.tgt_tokens):
                    new_idx = new_tokenizer.tgt_to_id.get(tok_str)
                    if new_idx is not None:
                        dst_tensor[new_idx].copy_(src_tensor[old_idx])
                if name == "tgt_emb.weight" and src_emb is not None:
                    for new_idx, tok_str in enumerate(new_tokenizer.tgt_tokens):
                        if tok_str not in old_tokenizer.tgt_to_id and tok_str in new_tokenizer.src_to_id:
                            s_vec = src_emb[new_tokenizer.src_to_id[tok_str]].float()
                            s_norm = float(s_vec.norm().item())
                            if s_norm > 1e-6:
                                dst_tensor[new_idx].copy_((s_vec * (tgt_norm / s_norm)).to(dst_tensor.dtype))
                elif name == "ctc_head.weight":
                    for new_idx, tok_str in enumerate(new_tokenizer.tgt_tokens):
                        if tok_str not in old_tokenizer.tgt_to_id:
                            dst_tensor[new_idx].zero_()
                vocab_resized += 1
            elif name == "ctc_head.bias" and src_tensor.ndim == 1:
                dst_tensor.fill_(-10.0)
                for old_idx, tok_str in enumerate(old_tokenizer.tgt_tokens):
                    new_idx = new_tokenizer.tgt_to_id.get(tok_str)
                    if new_idx is not None:
                        dst_tensor[new_idx].copy_(src_tensor[old_idx])
                vocab_resized += 1

    # Re-tie out_proj to tgt_emb if tied
    if hasattr(model, "out_proj") and hasattr(model, "tgt_emb"):
        model.out_proj.weight = model.tgt_emb.weight
    return {"copied_tensors": copied, "vocab_resized": vocab_resized, "total_tensors": len(target_sd)}


def save_training_checkpoint(
    path: Path | str,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    epoch: int,
    batch_cursor: int,
    global_step: int,
    best_val_cer: float,
    stale_epochs: int,
    history: List[Dict[str, Any]],
    rng_states: List[Dict[str, Any]],
    tokenizer: CharacterTokenizer,
    model_config: Dict[str, Any],
    training_config: Dict[str, Any],
    dataset_fingerprint: str,
    split_fingerprint: str,
    experiment_id: str,
    ema_state: Optional[Dict[str, torch.Tensor]] = None,
    stage: str = "stage1",
) -> Path:
    payload = {
        "checkpoint_format": "franco_v2_full",
        "experiment_id": experiment_id,
        "stage": stage,
        "model_state_dict": model.state_dict(),
        "ema_state_dict": {k: v.detach().cpu() for k, v in ema_state.items()} if ema_state else None,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": int(epoch),
        "batch_cursor": int(batch_cursor),
        "global_step": int(global_step),
        "best_val_cer": float(best_val_cer),
        "stale_epochs": int(stale_epochs),
        "history": history,
        "rng_states": rng_states,
        "tokenizer": tokenizer.to_dict(),
        "model_config": model_config,
        "training_config": training_config,
        "dataset_fingerprint": dataset_fingerprint,
        "split_fingerprint": split_fingerprint,
    }
    return atomic_torch_save(payload, path)


def save_portable_model(
    path: Path | str,
    *,
    model_state_dict: Dict[str, torch.Tensor],
    tokenizer: CharacterTokenizer,
    model_config: Dict[str, Any],
    dataset_fingerprint: str,
    split_fingerprint: str,
    experiment_id: str,
    val_metrics: Dict[str, Any],
    epoch: int,
    decoding_config: Optional[Dict[str, Any]] = None,
    train_word_freq: Optional[Dict[str, int]] = None,
    phonetic_stats: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save compact inference-ready best_model.pt without optimizer/scaler bloat."""
    cpu_state = {k: v.detach().cpu() for k, v in model_state_dict.items()}
    payload = {
        "checkpoint_format": "franco_v2_portable",
        "experiment_id": experiment_id,
        "model_state_dict": cpu_state,
        "tokenizer": tokenizer.to_dict(),
        "model_config": model_config,
        "dataset_fingerprint": dataset_fingerprint,
        "split_fingerprint": split_fingerprint,
        "val_metrics": val_metrics,
        "epoch": int(epoch),
        "decoding_config": decoding_config or {"beam_size": 1, "length_penalty": 0.6, "phonetic_rerank_weight": 0.0},
        "train_word_freq": train_word_freq or {},
        "phonetic_stats": phonetic_stats,
    }
    return atomic_torch_save(payload, path)


def load_portable_model(
    path: Path | str,
    device: torch.device,
) -> Tuple[nn.Module, CharacterTokenizer, Dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    tokenizer = CharacterTokenizer.from_dict(payload["tokenizer"])
    model = build_model(payload["model_config"], tokenizer).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, tokenizer, payload


class TopKCheckpointManager:
    """Retains only the Top-K lowest-CER lightweight weight snapshots for SWA checkpoint averaging."""

    _NAME_CER_RX = re.compile(r"_cer([0-9]+(?:\.[0-9]+)?)\.pt$")

    def __init__(self, directory: Path | str, k: int = 3) -> None:
        self.dir = Path(directory)
        self.k = max(1, int(k))
        self.entries: List[Tuple[float, Path]] = []
        if self.dir.is_dir():
            for p in sorted(self.dir.glob("ckpt_ep*_cer*.pt")):
                m = self._NAME_CER_RX.search(p.name)
                cer_val: Optional[float] = None
                if m:
                    try:
                        cer_val = float(m.group(1))
                    except ValueError:
                        cer_val = None
                if cer_val is None:
                    try:
                        payload = torch.load(p, map_location="cpu", weights_only=False)
                        cer_val = float(payload["val_cer"])
                    except Exception:
                        continue
                self.entries.append((cer_val, p))
            self.entries.sort(key=lambda x: x[0])
            self.entries = self.entries[: self.k]

    def record(self, val_cer: float, epoch: int, state_dict: Dict[str, torch.Tensor]) -> Optional[Path]:
        if len(self.entries) >= self.k and val_cer >= self.entries[-1][0]:
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"ckpt_ep{epoch:03d}_cer{val_cer:.5f}.pt"
        cpu_sd = {k: v.detach().cpu() for k, v in state_dict.items()}
        atomic_torch_save({"val_cer": float(val_cer), "epoch": int(epoch), "model_state_dict": cpu_sd}, path)
        self.entries = [(c, p) for c, p in self.entries if p != path]
        self.entries.append((float(val_cer), path))
        self.entries.sort(key=lambda x: x[0])
        while len(self.entries) > self.k:
            _, evicted = self.entries.pop()
            if evicted.is_file():
                try:
                    evicted.unlink()
                except OSError:
                    pass
        return path

    def checkpoint_paths(self) -> List[Path]:
        return [p for _, p in self.entries if p.is_file()]


def average_state_dicts(paths: Sequence[Path | str]) -> Dict[str, torch.Tensor]:
    """Compute uniform weight average (checkpoint soup / SWA) across top-K checkpoints."""
    valid = [Path(p) for p in paths if Path(p).is_file()]
    if not valid:
        raise ValueError("No valid checkpoints supplied for averaging")
    acc: Optional[Dict[str, torch.Tensor]] = None
    n = len(valid)
    for p in valid:
        payload = torch.load(p, map_location="cpu", weights_only=False)
        sd = payload["model_state_dict"] if "model_state_dict" in payload else payload
        if acc is None:
            acc = {k: (v.float().clone() if v.is_floating_point() else v.clone()) for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    acc[k] += v.float()
    assert acc is not None
    out: Dict[str, torch.Tensor] = {}
    first_sd = torch.load(valid[0], map_location="cpu", weights_only=False)
    ref_sd = first_sd["model_state_dict"] if "model_state_dict" in first_sd else first_sd
    for k, v in acc.items():
        if v.is_floating_point():
            out[k] = (v / float(n)).to(ref_sd[k].dtype)
        else:
            out[k] = v
    return out
