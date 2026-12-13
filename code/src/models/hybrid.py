"""Hybrid Character-First Transformer supporting controlled 4-way factorial ablations:

  1. Character Transformer                (use_phonetic_features=False, use_cnn=False)
  2. Character + CNN Transformer          (use_phonetic_features=False, use_cnn=True)
  3. Character + Phonetic Transformer     (use_phonetic_features=True,  use_cnn=False)
  4. Character + Phonetic + CNN Transformer (use_phonetic_features=True, use_cnn=True)

Components:
  - Learned Phonetic Feature Embeddings (GPU-vectorized with zero DataLoader overhead):
      (a) 9-class phonetic character type (Arabizi digit, decimal digit, vowel, consonant, clitic, punct, space)
      (b) 5-class word-boundary position (single / start / middle / end / non-word)
      (c) 4-class contextual digit disambiguator (Arabizi phoneme inside word vs standalone number 2026)
      (d) 6-class digraph / phonetic-cluster role (sh/kh/gh/th/dh/ch/ph, 3'/7'/6'/9', long vowels, doubled consonants, el-/al-)
  - Learned Sigmoid-Gated Feature Fusion (`GatedFeatureFusion`) merging character & phonetic representations
  - Multi-Scale Parallel Conv1D Bank (kernels k=2,3,4,5) with sigmoid-gated residual fusion
  - Optional Open-Vocabulary Character-to-Word Context Pooling (`use_word_pooling`, zero OOV)
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
from torch import nn

from ..data.tokenizer import CharacterTokenizer, NUM_BOUNDARY_TYPES, NUM_CHAR_TYPES
from .layers import CharacterToWordPooling, GatedFeatureFusion, MultiScaleConvFrontend
from .transformer import CharacterTransformerSeq2Seq

NUM_DIGIT_CTX_CLASSES = 4
NUM_DIGRAPH_CLASSES = 6

# Predefined Franco digraph sets (lowercased character pairs)
_CONSONANT_DIGRAPHS = frozenset({"sh", "kh", "gh", "th", "dh", "ch", "ph", "zh"})
_APOSTROPHE_DIGRAPHS = frozenset({"3'", "7'", "6'", "9'", "5'"})
_VOWEL_DIGRAPHS = frozenset({"aa", "ee", "oo", "ou", "ay", "ey", "ai", "ei", "ow", "aw", "ie"})


def _build_phonetic_luts(tokenizer: CharacterTokenizer) -> Dict[str, torch.Tensor]:
    """Precompute compact vocab-level lookup tables for GPU-vectorized phonetic context tagging."""
    vocab = tokenizer.src_tokens
    n = len(vocab)
    is_alpha = [0] * n
    is_digit = [0] * n
    is_arabizi = [0] * n
    lower_code = [0] * n  # ASCII ord of lowercased single char (0 if non-ASCII/special)

    for idx, tok in enumerate(vocab):
        if idx < 4 or not tok:
            continue
        ch = tok[0]
        if ch.isalpha():
            is_alpha[idx] = 1
        if ch.isdigit():
            is_digit[idx] = 1
        if ch in "2356789":
            is_arabizi[idx] = 1
        cl = ch.lower()
        if len(cl) == 1 and ord(cl) < 128:
            lower_code[idx] = ord(cl)

    # Compact 128x128 bigram lookup table: pair_class[ord(c1), ord(c2)] -> digraph class ID
    pair_cls = torch.zeros((128, 128), dtype=torch.long)
    for p in _CONSONANT_DIGRAPHS:
        pair_cls[ord(p[0]), ord(p[1])] = 1
    for p in _APOSTROPHE_DIGRAPHS:
        pair_cls[ord(p[0]), ord(p[1])] = 2
    for p in _VOWEL_DIGRAPHS:
        pair_cls[ord(p[0]), ord(p[1])] = 3
    for c in "bcdfghjklmnpqrstvwxz":
        pair_cls[ord(c), ord(c)] = 4
    # Definite article markers el / al
    pair_cls[ord("e"), ord("l")] = 5
    pair_cls[ord("a"), ord("l")] = 5

    return {
        "char_type_lut": torch.tensor(tokenizer.src_char_types, dtype=torch.long),
        "is_alpha_lut": torch.tensor(is_alpha, dtype=torch.bool),
        "is_digit_lut": torch.tensor(is_digit, dtype=torch.bool),
        "is_arabizi_lut": torch.tensor(is_arabizi, dtype=torch.bool),
        "lower_code_lut": torch.tensor(lower_code, dtype=torch.long),
        "pair_cls_lut": pair_cls,
    }


class HybridCNNTransformerSeq2Seq(CharacterTransformerSeq2Seq):
    """Unified Hybrid Transformer supporting Char+CNN, Char+Phonetic, and Char+Phonetic+CNN variants."""

    arch_name = "hybrid_cnn_transformer"

    def __init__(self, config: Dict[str, Any], tokenizer: CharacterTokenizer) -> None:
        super().__init__(config, tokenizer)
        self.arch_name = str(config.get("arch", "hybrid_cnn_transformer"))
        d = self.d_model
        dropout = float(config.get("dropout", 0.1))
        self.use_phonetic_features = bool(config.get("use_phonetic_features", True))
        self.use_word_boundaries = bool(config.get("use_word_boundaries", self.use_phonetic_features))
        self.use_cnn = bool(config.get("use_cnn", True))
        self.use_word_pooling = bool(config.get("use_word_pooling", False))
        init_gate_bias = float(config.get("init_gate_bias", 0.0))

        if self.use_phonetic_features:
            luts = _build_phonetic_luts(tokenizer)
            for name, tensor in luts.items():
                self.register_buffer(name, tensor, persistent=True)

            if config.get("use_emission_prior", False):
                # Source token IDs index unigrams. A compact second block stores digraph emissions.
                self.prior_units = list(tokenizer.src_tokens) + sorted(
                    _CONSONANT_DIGRAPHS | _APOSTROPHE_DIGRAPHS | _VOWEL_DIGRAPHS)
                pairs = torch.zeros((128, 128), dtype=torch.long)
                for idx, pair in enumerate(self.prior_units[len(tokenizer.src_tokens):], len(tokenizer.src_tokens)):
                    pairs[ord(pair[0]), ord(pair[1])] = idx
                self.register_buffer("prior_pairs", pairs, persistent=False)
                self.register_buffer("emissions", torch.zeros(len(self.prior_units), tokenizer.tgt_vocab_size))
                self.prior_scale = nn.Parameter(torch.tensor(0.10))

            # Learned multi-attribute phonetic embeddings fused via GatedFeatureFusion
            sub_dim = max(16, d // 4)
            self.char_type_emb = nn.Embedding(NUM_CHAR_TYPES, sub_dim, padding_idx=0)
            self.digit_ctx_emb = nn.Embedding(NUM_DIGIT_CTX_CLASSES, sub_dim, padding_idx=0)
            self.digraph_emb = nn.Embedding(NUM_DIGRAPH_CLASSES, sub_dim, padding_idx=0)
            feat_dim = sub_dim * 3
            if self.use_word_boundaries:
                self.boundary_emb = nn.Embedding(NUM_BOUNDARY_TYPES, sub_dim, padding_idx=0)
                feat_dim += sub_dim
            else:
                self.boundary_emb = None
            for emb in (self.char_type_emb, self.digit_ctx_emb, self.digraph_emb, self.boundary_emb):
                if emb is not None:
                    nn.init.normal_(emb.weight, std=sub_dim ** -0.5)
                    with torch.no_grad():
                        emb.weight[0].zero_()
            self.phonetic_fusion = GatedFeatureFusion(d, feat_dim, dropout=dropout, init_gate_bias=init_gate_bias)
        elif self.use_word_boundaries:
            sub_dim = max(16, d // 4)
            self.boundary_emb = nn.Embedding(NUM_BOUNDARY_TYPES, sub_dim, padding_idx=0)
            nn.init.normal_(self.boundary_emb.weight, std=sub_dim ** -0.5)
            with torch.no_grad():
                self.boundary_emb.weight[0].zero_()
            self.phonetic_fusion = GatedFeatureFusion(d, sub_dim, dropout=dropout, init_gate_bias=init_gate_bias)
        else:
            self.boundary_emb = None
            self.phonetic_fusion = None

        if self.use_cnn:
            kernels = tuple(config.get("cnn_kernels", (2, 3, 4, 5)))
            self.cnn_frontend = MultiScaleConvFrontend(d, kernels=kernels, dropout=dropout)

        if self.use_word_pooling:
            self.word_pool = CharacterToWordPooling(d, dropout=dropout, init_gate_bias=init_gate_bias)

    @torch.no_grad()
    def load_emission_prior(self, stats, tokenizer):
        """Expected target-character mass per source unit, fitted in the cleaning notebook."""
        self.emissions.zero_()
        for i, unit in enumerate(self.prior_units):
            for emission, log_probability in stats.uni_logp.get(unit.lower(), {}).items():
                for char in emission:
                    target_id = tokenizer.tgt_to_id.get(char)
                    if target_id is not None:
                        self.emissions[i, target_id] += math.exp(log_probability) / len(emission)

    def _compute_phonetic_tags(
        self,
        src_ids: torch.Tensor,
        src_boundaries: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (char_types, digit_context_classes, digraph_classes) directly on GPU."""
        clamped = src_ids.clamp(max=self.char_type_lut.size(0) - 1)
        char_types = self.char_type_lut[clamped]

        # Contextual digit disambiguator: Arabizi inside word (e.g., 3ayez) vs standalone number (2026)
        is_alpha = self.is_alpha_lut[clamped]
        is_digit = self.is_digit_lut[clamped]
        is_arabizi = self.is_arabizi_lut[clamped]
        left_alpha = torch.zeros_like(is_alpha)
        right_alpha = torch.zeros_like(is_alpha)
        if src_ids.size(1) > 1:
            left_alpha[:, 1:] = is_alpha[:, :-1]
            right_alpha[:, :-1] = is_alpha[:, 1:]
        adj_alpha = left_alpha | right_alpha
        # 0: non-digit, 1: Arabizi phoneme adjacent to letter, 2: standalone numeric digit, 3: isolated Arabizi digit
        digit_ctx = torch.zeros_like(src_ids)
        digit_ctx = torch.where(is_digit & (~is_arabizi | ~adj_alpha), torch.full_like(digit_ctx, 2), digit_ctx)
        digit_ctx = torch.where(is_arabizi & (~adj_alpha), torch.full_like(digit_ctx, 3), digit_ctx)
        digit_ctx = torch.where(is_arabizi & adj_alpha, torch.full_like(digit_ctx, 1), digit_ctx)

        # Digraph / phonetic-cluster membership from (prev, cur) and (cur, next) pairs
        codes = self.lower_code_lut[clamped]  # [B, S] in [0, 127]
        digraph = torch.zeros_like(src_ids)
        if src_ids.size(1) > 1:
            pair_fwd = self.pair_cls_lut[codes[:, :-1], codes[:, 1:]]  # [B, S-1]
            # Restrict class 5 (el/al definite article) to word-start positions if boundaries are known
            if src_boundaries is not None:
                at_start = src_boundaries[:, :-1].eq(2)
                pair_fwd = torch.where(pair_fwd.eq(5) & ~at_start, torch.zeros_like(pair_fwd), pair_fwd)
            digraph[:, :-1] = torch.maximum(digraph[:, :-1], pair_fwd)
            digraph[:, 1:] = torch.maximum(digraph[:, 1:], pair_fwd)

        return char_types, digit_ctx, digraph

    def _embed_source(
        self,
        src_ids: torch.Tensor,
        src_pad_mask: torch.Tensor,
        src_boundaries: Optional[torch.Tensor] = None,
        src_word_groups: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.src_emb(src_ids) * math.sqrt(self.d_model)
        if self.use_phonetic_features and self.phonetic_fusion is not None:
            char_types, digit_ctx, digraph = self._compute_phonetic_tags(src_ids, src_boundaries)
            if hasattr(self, "emissions"):
                codes = self.lower_code_lut[src_ids]
                pairs = self.prior_pairs[codes[:, :-1], codes[:, 1:]]
                starts = torch.nn.functional.pad(pairs, (0, 1))
                ends = torch.nn.functional.pad(pairs, (1, 0))
                # Prefer a known digraph starting here, then one ending here.
                known = self.emissions.sum(-1) > 0
                units = torch.where(known[starts], starts, torch.where(known[ends], ends, src_ids))
                prior_embeddings = self.emissions @ self.tgt_emb.weight
                x = x + self.prior_scale * prior_embeddings[units] * math.sqrt(self.d_model)
            feats = [
                self.char_type_emb(char_types),
                self.digit_ctx_emb(digit_ctx),
                self.digraph_emb(digraph),
            ]
            if self.boundary_emb is not None:
                bnds = (
                    src_boundaries.clamp(max=NUM_BOUNDARY_TYPES - 1)
                    if src_boundaries is not None
                    else torch.zeros_like(src_ids)
                )
                feats.append(self.boundary_emb(bnds))
            x = self.phonetic_fusion(x, torch.cat(feats, dim=-1), src_pad_mask)
        elif self.boundary_emb is not None and self.phonetic_fusion is not None:
            bnds = (
                src_boundaries.clamp(max=NUM_BOUNDARY_TYPES - 1)
                if src_boundaries is not None
                else torch.zeros_like(src_ids)
            )
            x = self.phonetic_fusion(x, self.boundary_emb(bnds), src_pad_mask)

        if self.use_cnn:
            x = self.cnn_frontend(x, src_pad_mask)
        if self.use_word_pooling and src_word_groups is not None:
            x = self.word_pool(x, src_word_groups)
        x = self.pos_enc(x, offset=0)
        return self.emb_drop(x)
