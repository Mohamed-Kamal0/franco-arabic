"""Reusable neural building blocks: RMSNorm, RoPE, SwiGLU, Multi-Head Attention with KV-cache,
Soft Diagonal Cross-Attention Bias, Multi-Scale Conv1D Bank, and Open-Vocabulary Word Pooling.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in float32 for AMP FP16 stability)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms * self.weight.float()).to(orig_dtype)


def make_norm(dim: int, norm_type: str = "rmsnorm") -> nn.Module:
    return RMSNorm(dim) if norm_type == "rmsnorm" else nn.LayerNorm(dim)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024) -> None:
        super().__init__()
        self.d_model = d_model
        self._build_pe(max_len, device=torch.device("cpu"))

    def _build_pe(self, max_len: int, device: torch.device) -> None:
        pe = torch.zeros(max_len, self.d_model, dtype=torch.float32, device=device)
        position = torch.arange(0, max_len, dtype=torch.float32, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: self.d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        needed = offset + x.size(1)
        if needed > self.pe.size(1):
            self._build_pe(max(needed, self.pe.size(1) * 2), device=x.device)
        return x + self.pe[:, offset:needed].to(device=x.device, dtype=x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE) supporting arbitrary incremental decoding offsets."""

    def __init__(self, head_dim: int, max_len: int = 1024, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, f"RoPE requires even head_dim, got {head_dim}"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_len)

    def _build_cache(self, max_len: int) -> None:
        t = torch.arange(max_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_len, head_dim]
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def get_cos_sin(self, seq_len: int, offset: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        needed = offset + seq_len
        if needed > self.cos_cached.size(2):
            self._build_cache(max(needed, self.cos_cached.size(2) * 2))
        cos = self.cos_cached[:, :, offset:needed, :].to(device=device, dtype=dtype)
        sin = self.sin_cached[:, :, offset:needed, :].to(device=device, dtype=dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


class SwiGLUFeedForward(nn.Module):
    """Gated SwiGLU Feed-Forward Network (Shazeer, 2020)."""

    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        # Scale hidden width by ~2/3 (rounded to multiple of 16) to stay parameter-matched to standard 4x FFN
        hidden = max(64, int(((2 * ffn_dim) // 3 + 15) // 16 * 16))
        self.w_gate_up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class GELUFeedForward(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class SoftDiagonalBias(nn.Module):
    """Learnable per-head Gaussian monotonic cross-attention bias encouraging phonetic alignment."""

    def __init__(self, nhead: int, init_strength: float = 0.35, expected_src_per_tgt: float = 1.15) -> None:
        super().__init__()
        self.nhead = nhead
        self.expected_src_per_tgt = expected_src_per_tgt
        # Inverse softplus of init_strength
        raw = math.log(math.expm1(max(init_strength, 1e-3)))
        self.raw_strength = nn.Parameter(torch.full((1, nhead, 1, 1), raw, dtype=torch.float32))

    def forward(
        self,
        tgt_positions: torch.Tensor,  # [T]
        src_len: int,
        src_valid_lens: torch.Tensor,  # [B]
        dtype: torch.dtype,
    ) -> torch.Tensor:
        device = tgt_positions.device
        j = torch.arange(src_len, device=device, dtype=torch.float32)  # [S]
        i = tgt_positions.float()  # [T]
        delta = j[None, :] - self.expected_src_per_tgt * i[:, None]  # [T, S]
        sigma = (5.0 + 0.08 * src_valid_lens.float()).clamp_min(4.0)  # [B]
        penalty = (-0.5 * (delta[None, :, :] / sigma[:, None, None]).square()).clamp_min(-8.0)  # [B, T, S]
        strength = F.softplus(self.raw_strength)  # [1, H, 1, 1]
        return (strength * penalty.unsqueeze(1)).to(dtype)  # [B, H, T, S]


class MultiHeadAttention(nn.Module):
    """Multi-head attention using PyTorch SDPA with exact KV-caching and optional RoPE."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.1,
        use_rope: bool = False,
        max_len: int = 1024,
    ) -> None:
        super().__init__()
        assert d_model % nhead == 0, f"d_model ({d_model}) must be divisible by nhead ({nhead})"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, max_len=max_len) if use_rope else None

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.nhead, self.head_dim).transpose(1, 2)

    def project_kv(self, kv_source: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._split(self.k_proj(kv_source)), self._split(self.v_proj(kv_source))

    def forward(
        self,
        query: torch.Tensor,
        key_value: Optional[torch.Tensor] = None,
        *,
        attn_bias: Optional[torch.Tensor] = None,  # broadcastable to [B, H, T_q, T_k], additive float mask
        is_causal: bool = False,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        is_cross_kv_cached: bool = False,
        rope_offset: int = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        q = self._split(self.q_proj(query))
        if is_cross_kv_cached and past_kv is not None:
            k, v = past_kv
            out_kv: Tuple[Any, ...] = (k, v)
        else:
            src = query if key_value is None else key_value
            k = self._split(self.k_proj(src))
            v = self._split(self.v_proj(src))
            if self.rope is not None:
                cos_q, sin_q = self.rope.get_cos_sin(q.size(2), rope_offset, q.device, q.dtype)
                q = apply_rotary(q, cos_q, sin_q)
                cos_k, sin_k = self.rope.get_cos_sin(k.size(2), rope_offset, k.device, k.dtype)
                k = apply_rotary(k, cos_k, sin_k)
            if past_kv is not None and not is_cross_kv_cached:
                if len(past_kv) == 3:
                    k_buf, v_buf, cur_len = past_kv
                    t_new = k.size(2)
                    end = cur_len + t_new
                    if k_buf.dtype != k.dtype:
                        k_buf = k_buf.to(k.dtype)
                        v_buf = v_buf.to(v.dtype)
                    if end > k_buf.size(2):
                        new_cap = max(end, k_buf.size(2) * 2)
                        nk = torch.empty((k_buf.size(0), k_buf.size(1), new_cap, k_buf.size(3)), device=k_buf.device, dtype=k_buf.dtype)
                        nv = torch.empty_like(nk)
                        if cur_len > 0:
                            nk[:, :, :cur_len, :] = k_buf[:, :, :cur_len, :]
                            nv[:, :, :cur_len, :] = v_buf[:, :, :cur_len, :]
                        k_buf, v_buf = nk, nv
                    k_buf[:, :, cur_len:end, :] = k
                    v_buf[:, :, cur_len:end, :] = v
                    k = k_buf[:, :, :end, :]
                    v = v_buf[:, :, :end, :]
                    out_kv = (k_buf, v_buf, end)
                else:
                    pk, pv = past_kv
                    k = torch.cat([pk, k], dim=2)
                    v = torch.cat([pv, v], dim=2)
                    out_kv = (k, v)
            else:
                out_kv = (k, v)
        if self.rope is not None and key_value is None and is_cross_kv_cached:
            cos_q, sin_q = self.rope.get_cos_sin(q.size(2), rope_offset, q.device, q.dtype)
            q = apply_rotary(q, cos_q, sin_q)

        drop_p = self.dropout if self.training else 0.0
        # Ensure k, v, and attn_bias strictly match q.dtype under AMP FP16/BF16
        if k.dtype != q.dtype:
            k = k.to(q.dtype)
        if v.dtype != q.dtype:
            v = v.to(q.dtype)
        if attn_bias is not None and attn_bias.dtype != q.dtype and attn_bias.dtype != torch.bool:
            attn_bias = attn_bias.to(q.dtype)
        # PyTorch SDPA disallows is_causal=True together with attn_mask
        if is_causal and attn_bias is not None:
            tq, tk = q.size(2), k.size(2)
            causal = torch.triu(
                torch.full((tq, tk), float("-inf"), device=q.device, dtype=q.dtype),
                diagonal=1 + (tk - tq),
            )
            attn_bias = attn_bias + causal[None, None, :, :]
            is_causal = False

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=drop_p, is_causal=is_causal)
        out = out.transpose(1, 2).contiguous().view(query.size(0), query.size(1), self.d_model)
        return self.o_proj(out), out_kv


class ConformerConvModule(nn.Module):
    """Conformer-style depthwise separable Conv1D module with GLU gating and padding isolation."""

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 7,
        dropout: float = 0.1,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        k = int(kernel_size)
        if k % 2 == 0:
            k += 1
        self.norm = RMSNorm(d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model, bias=False)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=k, padding=k // 2, groups=d_model, bias=False)
        self.conv_norm = RMSNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.res_scale = nn.Parameter(torch.zeros(()) if zero_init else torch.ones(()))

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        valid = (
            (~pad_mask).unsqueeze(-1).to(x.dtype)
            if pad_mask is not None
            else torch.ones((*x.shape[:2], 1), device=x.device, dtype=x.dtype)
        )
        gate, up = self.pw1(self.norm(x)).chunk(2, dim=-1)
        h = (F.silu(gate) * up) * valid
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.conv_norm(h))
        h = self.pw2(self.drop(h))
        return x + self.res_scale.to(x.dtype) * self.drop(h) * valid


class PreNormEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        ffn_dim: int,
        dropout: float = 0.1,
        *,
        activation: str = "swiglu",
        norm_type: str = "rmsnorm",
        use_rope: bool = True,
        max_len: int = 1024,
        use_conformer_conv: bool = False,
        conformer_kernel: int = 7,
        conformer_zero_init: bool = False,
        zero_init_residual: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = make_norm(d_model, norm_type)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout=dropout, use_rope=use_rope, max_len=max_len)
        self.drop1 = nn.Dropout(dropout)
        self.conv_module = (
            ConformerConvModule(d_model, kernel_size=conformer_kernel, dropout=dropout, zero_init=conformer_zero_init)
            if use_conformer_conv
            else None
        )
        self.norm2 = make_norm(d_model, norm_type)
        self.ffn = (
            SwiGLUFeedForward(d_model, ffn_dim, dropout)
            if activation == "swiglu"
            else GELUFeedForward(d_model, ffn_dim, dropout)
        )
        self.drop2 = nn.Dropout(dropout)
        if zero_init_residual:
            self.attn_scale: Optional[nn.Parameter] = nn.Parameter(torch.zeros(()))
            self.ffn_scale: Optional[nn.Parameter] = nn.Parameter(torch.zeros(()))
        else:
            self.attn_scale = None
            self.ffn_scale = None

    def forward(
        self,
        x: torch.Tensor,
        src_bias: Optional[torch.Tensor] = None,
        src_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_out, _ = self.self_attn(self.norm1(x), attn_bias=src_bias)
        attn_delta = self.drop1(attn_out)
        if self.attn_scale is not None:
            attn_delta = self.attn_scale.to(x.dtype) * attn_delta
        x = x + attn_delta
        if self.conv_module is not None:
            x = self.conv_module(x, src_pad_mask)
        ffn_delta = self.drop2(self.ffn(self.norm2(x)))
        if self.ffn_scale is not None:
            ffn_delta = self.ffn_scale.to(x.dtype) * ffn_delta
        x = x + ffn_delta
        return x


class PreNormDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        ffn_dim: int,
        dropout: float = 0.1,
        *,
        activation: str = "swiglu",
        norm_type: str = "rmsnorm",
        use_rope: bool = True,
        max_len: int = 1024,
    ) -> None:
        super().__init__()
        self.norm1 = make_norm(d_model, norm_type)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout=dropout, use_rope=use_rope, max_len=max_len)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = make_norm(d_model, norm_type)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout=dropout, use_rope=False, max_len=max_len)
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = make_norm(d_model, norm_type)
        self.ffn = (
            SwiGLUFeedForward(d_model, ffn_dim, dropout)
            if activation == "swiglu"
            else GELUFeedForward(d_model, ffn_dim, dropout)
        )
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        *,
        self_bias: Optional[torch.Tensor] = None,
        cross_bias: Optional[torch.Tensor] = None,
        is_causal: bool = True,
        self_past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cross_cached_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rope_offset: int = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        sa_out, new_self_kv = self.self_attn(
            self.norm1(x),
            attn_bias=self_bias,
            is_causal=is_causal,
            past_kv=self_past_kv,
            is_cross_kv_cached=False,
            rope_offset=rope_offset,
        )
        x = x + self.drop1(sa_out)

        ca_out, _ = self.cross_attn(
            self.norm2(x),
            key_value=None if cross_cached_kv is not None else memory,
            attn_bias=cross_bias,
            is_causal=False,
            past_kv=cross_cached_kv,
            is_cross_kv_cached=(cross_cached_kv is not None),
        )
        x = x + self.drop2(ca_out)
        x = x + self.drop3(self.ffn(self.norm3(x)))
        return x, new_self_kv


class GatedFeatureFusion(nn.Module):
    """Learned sigmoid-gated residual fusion between character embeddings and auxiliary phonetic features."""

    def __init__(self, d_model: int, feat_dim: int, dropout: float = 0.1, init_gate_bias: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Linear(feat_dim, d_model)
        self.norm = RMSNorm(d_model)
        self.gate = nn.Linear(2 * d_model, d_model)
        self.drop = nn.Dropout(dropout)
        if init_gate_bias != 0.0:
            nn.init.constant_(self.gate.bias, float(init_gate_bias))

    def forward(self, base: torch.Tensor, aux_feats: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        valid = (~pad_mask).unsqueeze(-1).to(base.dtype)
        h_aux = self.norm(F.gelu(self.proj(aux_feats))) * valid
        g = torch.sigmoid(self.gate(torch.cat([base, h_aux], dim=-1)))
        return (base + self.drop(g * h_aux)) * valid


class MultiScaleConvFrontend(nn.Module):
    """Parallel multi-scale Conv1D bank (kernels 2,3,4,5) with gated residual fusion for Franco digraph/n-gram extraction."""

    def __init__(
        self,
        d_model: int,
        kernels: Sequence[int] = (2, 3, 4, 5),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.kernels = tuple(int(k) for k in kernels)
        n_k = len(self.kernels)
        # Divide channels evenly across kernels; pad last channel if needed
        base_ch = d_model // n_k
        chs = [base_ch] * n_k
        chs[-1] += d_model - sum(chs)
        self.convs = nn.ModuleList(nn.Conv1d(d_model, ch, kernel_size=k) for k, ch in zip(self.kernels, chs))
        self.gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # Zero padded positions before convolutions so padding never leaks across boundaries
        valid = (~pad_mask).unsqueeze(-1).to(x.dtype)
        x_clean = x * valid
        ch_first = x_clean.transpose(1, 2)  # [B, D, S]
        feats = []
        for k, conv in zip(self.kernels, self.convs):
            left = (k - 1) // 2
            right = k // 2
            feats.append(conv(F.pad(ch_first, (left, right))))
        cat = F.gelu(torch.cat(feats, dim=1).transpose(1, 2))  # [B, S, D]
        gated = torch.sigmoid(self.gate(x_clean)) * self.out_proj(cat)
        return self.norm(x + self.drop(gated)) * valid


class CharacterToWordPooling(nn.Module):
    """Open-vocabulary hierarchical character-to-word context pooling with gated residual fusion."""

    def __init__(self, d_model: int, dropout: float = 0.1, init_gate_bias: float = 0.0) -> None:
        super().__init__()
        self.word_proj = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(2 * d_model, d_model)
        self.drop = nn.Dropout(dropout)
        if init_gate_bias != 0.0:
            nn.init.constant_(self.gate.bias, float(init_gate_bias))

    def forward(self, x: torch.Tensor, word_groups: torch.Tensor) -> torch.Tensor:
        # word_groups: [B, S] with 0 for non-word/pad/BOS/EOS and 1..W for word spans
        valid = word_groups.gt(0).unsqueeze(-1).to(x.dtype)
        b, s, d = x.shape
        max_groups = int(word_groups.max().item()) + 1
        if max_groups <= 1:
            # Keep word_proj and gate connected to autograd with zero gradient for DDP safety
            zero_touch = 0.0 * (self.word_proj(x) + self.gate(torch.cat([x, x], dim=-1)))
            return x + zero_touch
        idx = word_groups.unsqueeze(-1).expand(b, s, d)
        sums = torch.zeros((b, max_groups, d), device=x.device, dtype=x.dtype)
        counts = torch.zeros((b, max_groups, 1), device=x.device, dtype=x.dtype)
        sums.scatter_add_(1, idx, x * valid)
        counts.scatter_add_(1, word_groups.unsqueeze(-1), valid)
        means = sums / counts.clamp_min(1.0)
        word_ctx = means.gather(1, idx)
        proj = F.gelu(self.word_proj(word_ctx))
        g = torch.sigmoid(self.gate(torch.cat([x, proj], dim=-1)))
        return x + self.drop(g * proj) * valid
