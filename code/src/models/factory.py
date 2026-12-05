"""Unified model factory, parameter accounting, and architecture summary utilities."""
from __future__ import annotations

from typing import Any, Dict

from torch import nn

from ..data.tokenizer import CharacterTokenizer
from .bilstm import BiLSTMAttentionSeq2Seq
from .hybrid import HybridCNNTransformerSeq2Seq
from .transformer import CharacterTransformerSeq2Seq

MODEL_REGISTRY = {
    "bilstm_attention": BiLSTMAttentionSeq2Seq,
    "char_transformer": CharacterTransformerSeq2Seq,
    "char_cnn_transformer": HybridCNNTransformerSeq2Seq,
    "char_phonetic_transformer": HybridCNNTransformerSeq2Seq,
    "char_phonetic_cnn_transformer": HybridCNNTransformerSeq2Seq,
    "hybrid_cnn_transformer": HybridCNNTransformerSeq2Seq,
}


def build_model(model_config: Dict[str, Any], tokenizer: CharacterTokenizer) -> nn.Module:
    arch = model_config.get("arch", "char_transformer")
    if arch not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model architecture {arch!r}. Available: {sorted(MODEL_REGISTRY)}")
    cfg = dict(model_config)
    # Apply canonical defaults for the 4 controlled Transformer factorial variants if not explicitly set
    if arch == "char_cnn_transformer":
        cfg.setdefault("use_phonetic_features", False)
        cfg.setdefault("use_word_boundaries", False)
        cfg.setdefault("use_cnn", True)
        cfg.setdefault("use_word_pooling", False)
    elif arch == "char_phonetic_transformer":
        cfg.setdefault("use_phonetic_features", True)
        cfg.setdefault("use_word_boundaries", True)
        cfg.setdefault("use_cnn", False)
        cfg.setdefault("use_word_pooling", False)
    elif arch in ("char_phonetic_cnn_transformer", "hybrid_cnn_transformer"):
        cfg.setdefault("use_phonetic_features", True)
        cfg.setdefault("use_word_boundaries", True)
        cfg.setdefault("use_cnn", True)
        cfg.setdefault("use_word_pooling", False)
    return MODEL_REGISTRY[arch](cfg, tokenizer)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


def model_summary_str(model: nn.Module) -> str:
    counts = count_parameters(model)
    arch = getattr(model, "arch_name", model.__class__.__name__)
    cfg = getattr(model, "config", {})
    return (
        f"Architecture: {arch}\n"
        f"Total parameters:     {counts['total_params']:,}\n"
        f"Trainable parameters: {counts['trainable_params']:,}\n"
        f"Config: {cfg}"
    )
