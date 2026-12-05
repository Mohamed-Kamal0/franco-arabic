"""Model 1: Character-Level Seq2Seq BiLSTM with Bahdanau/Luong Attention and Input Feeding."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..data.tokenizer import CharacterTokenizer, PAD_ID


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim: int, attn_dim: int) -> None:
        super().__init__()
        self.w_q = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.w_k = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def project_keys(self, memory: torch.Tensor) -> torch.Tensor:
        return self.w_k(memory)

    def forward(
        self,
        query: torch.Tensor,          # [B, H]
        memory: torch.Tensor,         # [B, S, H]
        proj_keys: torch.Tensor,      # [B, S, A]
        src_pad_mask: torch.Tensor,   # [B, S] True where padded
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.v(torch.tanh(self.w_q(query).unsqueeze(1) + proj_keys)).squeeze(-1)  # [B, S]
        scores = scores.float().masked_fill(src_pad_mask, -1e9)
        attn_weights = F.softmax(scores, dim=-1).to(memory.dtype)
        context = torch.bmm(attn_weights.unsqueeze(1), memory).squeeze(1)  # [B, H]
        return context, attn_weights


class LuongAttention(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.w = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.scale = hidden_dim ** -0.5

    def project_keys(self, memory: torch.Tensor) -> torch.Tensor:
        return self.w(memory)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        proj_keys: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = torch.bmm(proj_keys, query.unsqueeze(2)).squeeze(2) * self.scale  # [B, S]
        scores = scores.float().masked_fill(src_pad_mask, -1e9)
        attn_weights = F.softmax(scores, dim=-1).to(memory.dtype)
        context = torch.bmm(attn_weights.unsqueeze(1), memory).squeeze(1)
        return context, attn_weights


class BiLSTMAttentionSeq2Seq(nn.Module):
    """Character-level Bidirectional LSTM encoder + Attentive LSTM decoder with input-feeding."""

    arch_name = "bilstm_attention"

    def __init__(self, config: Dict[str, Any], tokenizer: CharacterTokenizer) -> None:
        super().__init__()
        self.config = dict(config)
        self.emb_dim = int(config.get("emb_dim", 256))
        self.hidden_dim = int(config.get("hidden_dim", 512))
        self.enc_layers = int(config.get("enc_layers", 2))
        self.dec_layers = int(config.get("dec_layers", 2))
        self.dropout = float(config.get("dropout", 0.2))
        self.attn_type = str(config.get("attn_type", "bahdanau"))
        self.use_ctc = bool(config.get("ctc_weight", 0.0) > 0.0)

        assert self.hidden_dim % 2 == 0, "hidden_dim must be even for bidirectional LSTM"

        self.src_emb = nn.Embedding(tokenizer.src_vocab_size, self.emb_dim, padding_idx=PAD_ID)
        self.tgt_emb = nn.Embedding(tokenizer.tgt_vocab_size, self.emb_dim, padding_idx=PAD_ID)
        self.emb_drop = nn.Dropout(self.dropout)

        self.encoder = nn.LSTM(
            input_size=self.emb_dim,
            hidden_size=self.hidden_dim // 2,
            num_layers=self.enc_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.dropout if self.enc_layers > 1 else 0.0,
        )

        # Map final bidirectional encoder states to decoder initial hidden/cell states
        self.init_h = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.init_c = nn.Linear(self.hidden_dim, self.hidden_dim)

        # Input-feeding decoder LSTM: takes [tgt_emb ; prev_attn_vec]
        self.decoder = nn.LSTM(
            input_size=self.emb_dim + self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.dec_layers,
            batch_first=True,
            dropout=self.dropout if self.dec_layers > 1 else 0.0,
        )

        if self.attn_type == "luong":
            self.attention: nn.Module = LuongAttention(self.hidden_dim)
        else:
            self.attention = BahdanauAttention(self.hidden_dim, int(config.get("attn_dim", self.hidden_dim // 2)))

        self.attn_combine = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        self.out_drop = nn.Dropout(self.dropout)
        self.out_proj = nn.Linear(self.hidden_dim, tokenizer.tgt_vocab_size)
        self.ctc_head = nn.Linear(self.hidden_dim, tokenizer.tgt_vocab_size) if self.use_ctc else None

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.src_emb.weight, std=self.emb_dim ** -0.5)
        nn.init.normal_(self.tgt_emb.weight, std=self.emb_dim ** -0.5)
        with torch.no_grad():
            self.src_emb.weight[PAD_ID].zero_()
            self.tgt_emb.weight[PAD_ID].zero_()

    def encode(
        self,
        src_ids: torch.Tensor,
        src_boundaries: Optional[torch.Tensor] = None,
        src_word_groups: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src_pad_mask = src_ids.eq(PAD_ID)
        lengths = (~src_pad_mask).sum(dim=1).clamp_min(1).cpu()
        x = self.emb_drop(self.src_emb(src_ids))
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        enc_packed, _ = self.encoder(packed)
        memory, _ = pad_packed_sequence(enc_packed, batch_first=True, total_length=src_ids.size(1))
        return memory, src_pad_mask

    def init_decoder_state(self, memory: torch.Tensor, src_pad_mask: torch.Tensor) -> Dict[str, Any]:
        b = memory.size(0)
        valid = (~src_pad_mask).unsqueeze(-1).to(memory.dtype)
        pooled = (memory * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        h0 = torch.tanh(self.init_h(pooled)).unsqueeze(0).repeat(self.dec_layers, 1, 1).contiguous()
        c0 = torch.tanh(self.init_c(pooled)).unsqueeze(0).repeat(self.dec_layers, 1, 1).contiguous()
        prev_attn = torch.zeros((b, self.hidden_dim), device=memory.device, dtype=memory.dtype)
        proj_keys = self.attention.project_keys(memory)
        return {
            "memory": memory,
            "src_pad_mask": src_pad_mask,
            "proj_keys": proj_keys,
            "h": h0,
            "c": c0,
            "prev_attn": prev_attn,
        }

    def decode_step(
        self,
        token: torch.Tensor,  # [B]
        step: int,
        state: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        emb = self.emb_drop(self.tgt_emb(token))  # [B, E]
        lstm_in = torch.cat([emb, state["prev_attn"]], dim=-1).unsqueeze(1)  # [B, 1, E+H]
        out, (h_new, c_new) = self.decoder(lstm_in, (state["h"], state["c"]))
        h_top = out.squeeze(1)  # [B, H]
        context, _ = self.attention(h_top, state["memory"], state["proj_keys"], state["src_pad_mask"])
        attn_vec = torch.tanh(self.attn_combine(torch.cat([h_top, context], dim=-1)))
        logits = self.out_proj(self.out_drop(attn_vec))
        new_state = {
            "memory": state["memory"],
            "src_pad_mask": state["src_pad_mask"],
            "proj_keys": state["proj_keys"],
            "h": h_new,
            "c": c_new,
            "prev_attn": attn_vec,
        }
        return logits, new_state

    def reorder_state(self, state: Dict[str, Any], indices: torch.Tensor) -> Dict[str, Any]:
        return {
            "memory": state["memory"],
            "src_pad_mask": state["src_pad_mask"],
            "proj_keys": state["proj_keys"],
            "h": state["h"].index_select(1, indices),
            "c": state["c"].index_select(1, indices),
            "prev_attn": state["prev_attn"].index_select(0, indices),
        }

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_in: torch.Tensor,
        src_boundaries: Optional[torch.Tensor] = None,
        src_word_groups: Optional[torch.Tensor] = None,
        return_ctc: bool = False,
    ) -> Any:
        memory, src_pad_mask = self.encode(src_ids, src_boundaries, src_word_groups)
        state = self.init_decoder_state(memory, src_pad_mask)
        tgt_len = tgt_in.size(1)
        outputs = []
        for t in range(tgt_len):
            logits_t, state = self.decode_step(tgt_in[:, t], t, state)
            outputs.append(logits_t)
        logits = torch.stack(outputs, dim=1)  # [B, T, V]
        if return_ctc and self.ctc_head is not None:
            return logits, self.ctc_head(memory)
        return logits
