"""Model 3: Character-First Hybrid Multi-Scale Conv1D + Phonetic Feature + Transformer Architecture.

Adds local phonetic n-gram extraction and explicit structural/phonetic embeddings on top of
the Pre-Norm SwiGLU RoPE Character Transformer:
1. Explicit Phonetic Character-Type Embedding (9 classes: Arabizi digits, vowels, consonants, clitics, etc.)
2. Explicit Word-Boundary Position Embedding (5 classes: single/start/middle/end/non-word)
3. Multi-Scale Parallel Conv1D Bank (kernels 2, 3, 4, 5) with gated residual fusion to capture
   digraphs (sh, kh, gh, 3', 7'), trigraphs (eed, el-), and English clusters (tion, ing)
4. Optional Open-Vocabulary Character-to-Word Context Pooling (zero fixed word vocab, zero OOV!)
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
from torch import nn

from ..data.tokenizer import CharacterTokenizer, NUM_BOUNDARY_TYPES, NUM_CHAR_TYPES
from .layers import CharacterToWordPooling, MultiScaleConvFrontend
from .transformer import CharacterTransformerSeq2Seq


class HybridCNNTransformerSeq2Seq(CharacterTransformerSeq2Seq):
    """Hybrid Multi-Scale CNN + Phonetic Feature + Character Transformer."""

    arch_name = "hybrid_cnn_transformer"

    def __init__(self, config: Dict[str, Any], tokenizer: CharacterTokenizer) -> None:
        super().__init__(config, tokenizer)
        d = self.d_model
        dropout = float(config.get("dropout", 0.1))
        self.use_phonetic_features = bool(config.get("use_phonetic_features", True))
        self.use_word_boundaries = bool(config.get("use_word_boundaries", True))
        self.use_cnn = bool(config.get("use_cnn", True))
        self.use_word_pooling = bool(config.get("use_word_pooling", False))

        if self.use_phonetic_features:
            self.register_buffer(
                "char_type_lut",
                torch.tensor(tokenizer.src_char_types, dtype=torch.long),
                persistent=True,
            )
            self.char_type_emb = nn.Embedding(NUM_CHAR_TYPES, d, padding_idx=0)
            nn.init.normal_(self.char_type_emb.weight, std=d ** -0.5)
            with torch.no_grad():
                self.char_type_emb.weight[0].zero_()

        if self.use_word_boundaries:
            self.boundary_emb = nn.Embedding(NUM_BOUNDARY_TYPES, d, padding_idx=0)
            nn.init.normal_(self.boundary_emb.weight, std=d ** -0.5)
            with torch.no_grad():
                self.boundary_emb.weight[0].zero_()

        if self.use_cnn:
            kernels = tuple(config.get("cnn_kernels", (2, 3, 4, 5)))
            self.cnn_frontend = MultiScaleConvFrontend(d, kernels=kernels, dropout=dropout)

        if self.use_word_pooling:
            self.word_pool = CharacterToWordPooling(d, dropout=dropout)

    def _embed_source(
        self,
        src_ids: torch.Tensor,
        src_pad_mask: torch.Tensor,
        src_boundaries: Optional[torch.Tensor] = None,
        src_word_groups: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.src_emb(src_ids) * math.sqrt(self.d_model)
        if self.use_phonetic_features:
            types = self.char_type_lut[src_ids.clamp(max=self.char_type_lut.size(0) - 1)]
            x = x + self.char_type_emb(types)
        if self.use_word_boundaries and src_boundaries is not None:
            x = x + self.boundary_emb(src_boundaries.clamp(max=NUM_BOUNDARY_TYPES - 1))
        if self.use_cnn:
            x = self.cnn_frontend(x, src_pad_mask)
        if self.use_word_pooling and src_word_groups is not None:
            x = self.word_pool(x, src_word_groups)
        x = self.pos_enc(x, offset=0)
        return self.emb_drop(x)
