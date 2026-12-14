"""Fast KV-cached greedy & batched beam search, anti-repetition guard, N-best phonetic-consistency
reranking, multi-model ensembling, and lossless multiline document chunking.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from tqdm.auto import tqdm
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from ..data.normalization import basic_unicode_clean, split_sentences
from ..data.phonetic import fast_edit_distance
from ..data.statistical_phonetics import StatisticalPhoneticModel
from ..data.tokenizer import BOS_ID, CharacterTokenizer, EOS_ID, PAD_ID, UNK_ID

try:
    from rapidfuzz.distance.Levenshtein import distance as _edit_distance
except ImportError:  # pragma: no cover
    _edit_distance = fast_edit_distance

_DEFAULT_PHONETIC_SCORER = StatisticalPhoneticModel()


def _prepare_src_tensors(
    tokenizer: CharacterTokenizer,
    strings: Sequence[str],
    device: torch.device,
    max_src_len: int = 320,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = [tokenizer.encode_source(s, max_len=max_src_len) for s in strings]
    src_ids = pad_sequence([torch.tensor(c, dtype=torch.long) for c, _, _ in encoded], batch_first=True, padding_value=PAD_ID)
    src_bnds = pad_sequence([torch.tensor(b, dtype=torch.long) for _, b, _ in encoded], batch_first=True, padding_value=0)
    src_grps = pad_sequence([torch.tensor(g, dtype=torch.long) for _, _, g in encoded], batch_first=True, padding_value=0)
    return src_ids.to(device), src_bnds.to(device), src_grps.to(device)


def _phonetic_consistency_score(
    source: str,
    candidate: str,
    phonetic_model: Optional[StatisticalPhoneticModel] = None,
) -> float:
    """Alignment-aware statistical phonetic reranking score (penalizes semantic translations, omissions & numeric drift)."""
    scorer = phonetic_model if phonetic_model is not None else _DEFAULT_PHONETIC_SCORER
    return float(scorer.score_candidate(source, candidate)["combined"])


def _select_nbest_output(
    src_text: str,
    cands: List[str],
    norm_scores: List[float],
    *,
    phonetic_rerank_weight: float = 0.0,
    phonetic_model: Optional[StatisticalPhoneticModel] = None,
    mbr_tau: float = 0.0,
) -> str:
    """Select best hypothesis using optional phonetic consistency reranking and/or Minimum Bayes Risk (MBR)."""
    if len(cands) == 1 or (phonetic_rerank_weight <= 0.0 and mbr_tau <= 0.0):
        return cands[0]
    top_lp = max(norm_scores)
    combined_scores = []
    for cand, lp in zip(cands, norm_scores):
        sc = lp - top_lp
        if phonetic_rerank_weight > 0.0:
            sc += phonetic_rerank_weight * _phonetic_consistency_score(
                src_text, cand, phonetic_model=phonetic_model
            )
        combined_scores.append(sc)
    if mbr_tau <= 0.0:
        best_idx = max(range(len(cands)), key=lambda i: combined_scores[i])
        return cands[best_idx]

    uniq_probs: Dict[str, float] = {}
    scaled = [s * float(mbr_tau) for s in combined_scores]
    m_max = max(scaled)
    exps = [math.exp(max(-40.0, s - m_max)) for s in scaled]
    z = max(sum(exps), 1e-12)
    for cand, e in zip(cands, exps):
        uniq_probs[cand] = uniq_probs.get(cand, 0.0) + (e / z)
    uniq_cands = list(uniq_probs.keys())
    if len(uniq_cands) == 1:
        return uniq_cands[0]
    probs = [uniq_probs[c] for c in uniq_cands]
    best_cand = uniq_cands[0]
    best_risk = float("inf")
    for i, ci in enumerate(uniq_cands):
        risk = 0.0
        for j, cj in enumerate(uniq_cands):
            if i != j:
                risk += probs[j] * float(_edit_distance(ci, cj))
        if risk < best_risk - 1e-9:
            best_risk = risk
            best_cand = ci
    return best_cand


def _close_repeating_beams(log_probs: torch.Tensor, seq: torch.Tensor, finished: torch.Tensor) -> torch.Tensor:
    tail = seq[..., -8:]
    repeated = (tail == seq[..., -16:-8]).all(-1) & (tail == seq[..., -24:-16]).all(-1) & ~finished
    guarded = log_probs.masked_fill(repeated.unsqueeze(-1), float("-inf"))
    guarded[..., EOS_ID] = torch.where(repeated, -20.0, guarded[..., EOS_ID])
    return guarded


@torch.inference_mode()
def beam_decode_batch(
    model: nn.Module,
    tokenizer: CharacterTokenizer,
    strings: Sequence[str],
    device: torch.device,
    *,
    beam_size: int = 1,
    length_penalty: float = 0.6,
    max_len_ratio: float = 1.65,
    max_len_abs: int = 360,
    repetition_guard: bool = True,
    phonetic_rerank_weight: float = 0.0,
    phonetic_model: Optional[StatisticalPhoneticModel] = None,
    mbr_tau: float = 0.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> List[str]:
    """Batched KV-cached greedy / beam decoding with optional N-best phonetic reranking / MBR."""
    if not strings:
        return []
    model.eval()
    src_ids, src_bnds, src_grps = _prepare_src_tensors(tokenizer, strings, device)
    batch = src_ids.size(0)
    k = max(1, min(int(beam_size), tokenizer.tgt_vocab_size - 4))

    with torch.amp.autocast(device.type, enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
        memory, src_pad_mask = model.encode(src_ids, src_bnds, src_grps)

    src_lens = (~src_pad_mask).sum(dim=1)
    limits = (src_lens.float() * max_len_ratio + 16.0).long().clamp(min=8, max=max_len_abs)
    max_steps = int(limits.max().item())

    with torch.amp.autocast(device.type, enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
        mem_exp = memory if k == 1 else memory.repeat_interleave(k, dim=0)
        mask_exp = src_pad_mask if k == 1 else src_pad_mask.repeat_interleave(k, dim=0)
        try:
            state = model.init_decoder_state(mem_exp, mask_exp, max_steps=max_steps + 2)
        except TypeError:
            state = model.init_decoder_state(mem_exp, mask_exp)

    if k == 1:
        ys_g = torch.full((batch, max_steps + 1), EOS_ID, dtype=torch.long, device=device)
        ys_g[:, 0] = BOS_ID
        finished_g = torch.zeros(batch, dtype=torch.bool, device=device)
        prev_tok = ys_g[:, 0]
        last_step = -1
        for step in range(max_steps):
            last_step = step
            with torch.amp.autocast(device.type, enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
                logits, state = model.decode_step(prev_tok, step, state)
            logits = logits.float()
            logits[:, PAD_ID] = float("-inf")
            logits[:, BOS_ID] = float("-inf")
            logits[:, UNK_ID] = float("-inf")
            forced_done = finished_g | (step >= (limits - 1))
            if repetition_guard and step >= 24:
                tail = ys_g[:, step - 7 : step + 1]
                rep = (tail == ys_g[:, step - 15 : step - 7]).all(-1) & (tail == ys_g[:, step - 23 : step - 15]).all(-1)
                forced_done = forced_done | rep
            next_tok = torch.where(forced_done, EOS_ID, logits.argmax(dim=-1))
            ys_g[:, step + 1] = next_tok
            finished_g = finished_g | next_tok.eq(EOS_ID)
            prev_tok = next_tok
            if ((step & 7) == 7 or step == max_steps - 1) and finished_g.all():
                break
        return [tokenizer.decode_target(row) for row in ys_g[:, 1 : last_step + 2].tolist()]

    ys = torch.full((batch, k, 1), BOS_ID, dtype=torch.long, device=device)
    scores = torch.full((batch, k), float("-inf"), dtype=torch.float32, device=device)
    scores[:, 0] = 0.0
    lengths = torch.zeros((batch, k), dtype=torch.float32, device=device)
    finished = torch.zeros((batch, k), dtype=torch.bool, device=device)
    vocab_size = tokenizer.tgt_vocab_size

    for step in range(max_steps):
        prev_tok = ys[:, :, -1].reshape(batch * k)
        with torch.amp.autocast(device.type, enabled=(use_amp and device.type == "cuda"), dtype=amp_dtype):
            logits, state = model.decode_step(prev_tok, step, state)
        logits = logits.float()
        logits[:, PAD_ID] = float("-inf")
        logits[:, BOS_ID] = float("-inf")
        logits[:, UNK_ID] = float("-inf")

        log_probs = F.log_softmax(logits, dim=-1).view(batch, k, vocab_size)

        # Force EOS once finished or at per-example length limit
        forced_done = finished | (step >= (limits[:, None] - 1))
        log_probs = log_probs.masked_fill(forced_done.unsqueeze(-1), float("-inf"))
        log_probs[:, :, EOS_ID] = torch.where(forced_done, torch.zeros_like(log_probs[:, :, EOS_ID]), log_probs[:, :, EOS_ID])

        if repetition_guard and step >= 24:
            # Heavily penalize degenerate character-loop beams while closing them cleanly via EOS
            log_probs = _close_repeating_beams(log_probs, ys, forced_done)

        cand_scores = scores.unsqueeze(-1) + log_probs  # [B, K, V]
        cand_lens = lengths + (~finished).float()  # [B, K]
        # Wu et al. smooth length normalization: ((5 + L) / 6)^alpha
        len_norm = ((5.0 + cand_lens.clamp_min(1.0)) / 6.0).pow(length_penalty).unsqueeze(-1)
        rank_scores = cand_scores / len_norm

        top_idx = rank_scores.view(batch, -1).topk(k, dim=-1).indices  # [B, K]
        parent_beams = top_idx // vocab_size
        next_tokens = top_idx % vocab_size

        if k > 1:
            flat_parents = (parent_beams + torch.arange(batch, device=device).unsqueeze(1) * k).reshape(-1)
            state = model.reorder_state(state, flat_parents)

        scores = cand_scores.view(batch, -1).gather(1, top_idx)
        lengths = cand_lens.gather(1, parent_beams)
        finished = finished.gather(1, parent_beams) | next_tokens.eq(EOS_ID)
        ys = torch.cat(
            [ys.gather(1, parent_beams.unsqueeze(-1).expand(-1, -1, ys.size(2))), next_tokens.unsqueeze(-1)],
            dim=-1,
        )
        if ((step & 7) == 7 or step == max_steps - 1) and finished.all():
            break

    # Decode top-1 or rerank / MBR over top-K N-best hypotheses
    final_norm = scores / ((5.0 + lengths.clamp_min(1.0)) / 6.0).pow(length_penalty)
    outputs: List[str] = []
    ys_list = ys.tolist()
    norm_list = final_norm.tolist()
    for bi in range(batch):
        if k == 1 or (phonetic_rerank_weight <= 0.0 and mbr_tau <= 0.0):
            outputs.append(tokenizer.decode_target(ys_list[bi][0][1:]))
        else:
            cands = [tokenizer.decode_target(ys_list[bi][ki][1:]) for ki in range(k)]
            outputs.append(
                _select_nbest_output(
                    strings[bi],
                    cands,
                    norm_list[bi],
                    phonetic_rerank_weight=phonetic_rerank_weight,
                    phonetic_model=phonetic_model,
                    mbr_tau=mbr_tau,
                )
            )
    return outputs


def _build_vocab_remap(src_tok: CharacterTokenizer, dst_tok: CharacterTokenizer, device: torch.device) -> Optional[torch.Tensor]:
    """Return index mapping dst_id -> src_id (-1 if missing) when ensemble members have extended target vocabs."""
    if src_tok.tgt_tokens == dst_tok.tgt_tokens:
        return None
    mapping = [src_tok.tgt_to_id.get(t, -1) for t in dst_tok.tgt_tokens]
    return torch.tensor(mapping, dtype=torch.long, device=device)


@torch.inference_mode()
def ensemble_beam_decode_batch(
    models: Sequence[nn.Module],
    tokenizer: CharacterTokenizer,
    strings: Sequence[str],
    device: torch.device,
    *,
    tokenizers: Optional[Sequence[CharacterTokenizer]] = None,
    weights: Optional[Sequence[float]] = None,
    beam_size: int = 4,
    length_penalty: float = 0.6,
    max_len_ratio: float = 1.65,
    max_len_abs: int = 360,
    repetition_guard: bool = True,
    phonetic_rerank_weight: float = 0.0,
    phonetic_model: Optional[StatisticalPhoneticModel] = None,
    mbr_tau: float = 0.0,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> List[str]:
    """Step-level log-probability ensemble decoding across multiple models (supports extended target vocabs)."""
    if len(models) == 1:
        tok0 = tokenizers[0] if tokenizers else tokenizer
        return beam_decode_batch(
            models[0], tok0, strings, device,
            beam_size=beam_size, length_penalty=length_penalty,
            max_len_ratio=max_len_ratio, max_len_abs=max_len_abs,
            repetition_guard=repetition_guard,
            phonetic_rerank_weight=phonetic_rerank_weight,
            phonetic_model=phonetic_model,
            mbr_tau=mbr_tau,
            use_amp=use_amp, amp_dtype=amp_dtype,
        )
    if not strings:
        return []
    m_weights = list(weights) if weights else [1.0 / len(models)] * len(models)
    if len(m_weights) != len(models) or any(w <= 0 or not math.isfinite(w) for w in m_weights):
        raise ValueError("Specify one positive finite weight per model.")
    total_w = sum(m_weights)
    m_weights = [w / total_w for w in m_weights]

    tok_list = list(tokenizers) if tokenizers is not None else [tokenizer] * len(models)
    primary_tok = max(tok_list, key=lambda t: t.tgt_vocab_size)
    remaps = [_build_vocab_remap(t, primary_tok, device) for t in tok_list]

    for m in models:
        m.eval()
    src_ids, src_bnds, src_grps = _prepare_src_tensors(primary_tok, strings, device)
    batch = src_ids.size(0)
    k = max(1, min(int(beam_size), primary_tok.tgt_vocab_size - 4))

    states = []
    src_pad_mask = None
    amp_enabled = bool(use_amp and device.type == "cuda")
    with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
        for m, m_tok in zip(models, tok_list):
            if m_tok.src_tokens == primary_tok.src_tokens:
                m_src_ids, m_src_bnds, m_src_grps = src_ids, src_bnds, src_grps
            else:
                m_src_ids, m_src_bnds, m_src_grps = _prepare_src_tensors(m_tok, strings, device)
            mem, mask = m.encode(m_src_ids, m_src_bnds, m_src_grps)
            src_pad_mask = mask
            mem_k = mem.repeat_interleave(k, 0)
            mask_k = mask.repeat_interleave(k, 0)
            src_lens_tmp = (~mask).sum(dim=1)
            est_steps = int((src_lens_tmp.float() * max_len_ratio + 16.0).long().clamp(min=8, max=max_len_abs).max().item())
            try:
                states.append(m.init_decoder_state(mem_k, mask_k, max_steps=est_steps + 2))
            except TypeError:
                states.append(m.init_decoder_state(mem_k, mask_k))

    assert src_pad_mask is not None
    src_lens = (~src_pad_mask).sum(dim=1)
    limits = (src_lens.float() * max_len_ratio + 16.0).long().clamp(min=8, max=max_len_abs)
    max_steps = int(limits.max().item())

    ys = torch.full((batch, k, 1), BOS_ID, dtype=torch.long, device=device)
    scores = torch.full((batch, k), float("-inf"), dtype=torch.float32, device=device)
    scores[:, 0] = 0.0
    lengths = torch.zeros((batch, k), dtype=torch.float32, device=device)
    finished = torch.zeros((batch, k), dtype=torch.bool, device=device)
    vocab_size = primary_tok.tgt_vocab_size

    for step in range(max_steps):
        prev_tok = ys[:, :, -1].reshape(batch * k)
        ens_log_probs = None
        new_states = []
        with torch.amp.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
            for m, st, mw, remap in zip(models, states, m_weights, remaps):
                if remap is not None:
                    m_raw = remap[prev_tok]
                    m_prev = torch.where(m_raw.lt(0), UNK_ID, m_raw)
                else:
                    m_prev = prev_tok
                logits, nst = m.decode_step(m_prev, step, st)
                new_states.append(nst)
                logits = logits.float()
                logits[:, [PAD_ID, BOS_ID, UNK_ID]] = float("-inf")
                lp = F.log_softmax(logits, dim=-1)
                if remap is not None:
                    aligned = torch.full((lp.size(0), vocab_size), -14.0, dtype=lp.dtype, device=lp.device)
                    valid_cols = remap.ge(0)
                    aligned[:, valid_cols] = lp[:, remap[valid_cols]]
                    aligned[:, [PAD_ID, BOS_ID, UNK_ID]] = float("-inf")
                    lp = aligned
                lp = lp * mw
                ens_log_probs = lp if ens_log_probs is None else (ens_log_probs + lp)
        states = new_states
        assert ens_log_probs is not None
        log_probs = ens_log_probs.view(batch, k, vocab_size)

        forced_done = finished | (step >= (limits[:, None] - 1))
        log_probs = log_probs.masked_fill(forced_done.unsqueeze(-1), float("-inf"))
        log_probs[:, :, EOS_ID] = torch.where(forced_done, torch.zeros_like(log_probs[:, :, EOS_ID]), log_probs[:, :, EOS_ID])

        if repetition_guard and step >= 24:
            log_probs = _close_repeating_beams(log_probs, ys, forced_done)

        cand_scores = scores.unsqueeze(-1) + log_probs
        cand_lens = lengths + (~finished).float()
        len_norm = ((5.0 + cand_lens.clamp_min(1.0)) / 6.0).pow(length_penalty).unsqueeze(-1)
        top_idx = (cand_scores / len_norm).view(batch, -1).topk(k, dim=-1).indices
        parent_beams = top_idx // vocab_size
        next_tokens = top_idx % vocab_size

        if k > 1:
            flat_parents = (parent_beams + torch.arange(batch, device=device).unsqueeze(1) * k).reshape(-1)
            states = [m.reorder_state(st, flat_parents) for m, st in zip(models, states)]

        scores = cand_scores.view(batch, -1).gather(1, top_idx)
        lengths = cand_lens.gather(1, parent_beams)
        finished = finished.gather(1, parent_beams) | next_tokens.eq(EOS_ID)
        ys = torch.cat(
            [ys.gather(1, parent_beams.unsqueeze(-1).expand(-1, -1, ys.size(2))), next_tokens.unsqueeze(-1)],
            dim=-1,
        )
        if ((step & 7) == 7 or step == max_steps - 1) and finished.all():
            break

    final_norm = scores / ((5.0 + lengths.clamp_min(1.0)) / 6.0).pow(length_penalty)
    outputs: List[str] = []
    ys_list = ys.tolist()
    norm_list = final_norm.tolist()
    for bi in range(batch):
        if k == 1 or (phonetic_rerank_weight <= 0.0 and mbr_tau <= 0.0):
            outputs.append(primary_tok.decode_target(ys_list[bi][0][1:]))
        else:
            cands = [primary_tok.decode_target(ys_list[bi][ki][1:]) for ki in range(k)]
            outputs.append(
                _select_nbest_output(
                    strings[bi],
                    cands,
                    norm_list[bi],
                    phonetic_rerank_weight=phonetic_rerank_weight,
                    phonetic_model=phonetic_model,
                    mbr_tau=mbr_tau,
                )
            )
    return outputs


def chunk_document(text: str, max_chunk_chars: int = 300) -> List[Tuple[bool, str]]:
    """Split arbitrary multiline documents into (needs_decode, segment) pieces preserving exact newlines."""
    pieces: List[Tuple[bool, str]] = []
    for part in re.split(r"(\r\n|\r|\n)", text or ""):
        if not part:
            continue
        if part in ("\n", "\r", "\r\n"):
            pieces.append((False, "\n"))
            continue
        cleaned = basic_unicode_clean(part)
        if not cleaned:
            continue
        if len(cleaned) <= max_chunk_chars:
            pieces.append((True, cleaned))
            continue
        sents = split_sentences(cleaned)
        packed: List[str] = []
        buf = ""
        for sent in sents:
            if not buf:
                buf = sent
            elif len(buf) + 1 + len(sent) <= max_chunk_chars:
                buf = buf + " " + sent
            else:
                packed.append(buf)
                buf = sent
        if buf:
            packed.append(buf)
        for s_idx, sent in enumerate(packed):
            if s_idx > 0:
                pieces.append((False, " "))
            rem = sent
            while len(rem) > max_chunk_chars:
                cut = rem.rfind(" ", 0, max_chunk_chars + 1)
                if cut <= 0:
                    pieces.append((True, rem[:max_chunk_chars]))
                    rem = rem[max_chunk_chars:]
                else:
                    pieces.append((True, rem[:cut]))
                    pieces.append((False, " "))
                    rem = rem[cut + 1 :]
            if rem:
                pieces.append((True, rem))
    return pieces


def translate_documents(
    models: nn.Module | Sequence[nn.Module],
    tokenizer: CharacterTokenizer,
    sources: Sequence[str],
    device: torch.device,
    *,
    tokenizers: Optional[Sequence[CharacterTokenizer]] = None,
    weights: Optional[Sequence[float]] = None,
    batch_size: int = 32,
    beam_size: int = 1,
    length_penalty: float = 0.6,
    phonetic_rerank_weight: float = 0.0,
    phonetic_model: Optional[StatisticalPhoneticModel] = None,
    mbr_tau: float = 0.0,
    max_chunk_chars: int = 300,
    strategy: str = "autoregressive",
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> List[str]:
    """Translate arbitrary short sentences or multiline documents cleanly with length-sorted batching and OOM recovery."""
    model_list = [models] if isinstance(models, nn.Module) else list(models)
    if strategy not in ("autoregressive", "ctc_greedy"):
        raise ValueError(f"Unknown decoding strategy: {strategy}")
    if strategy == "ctc_greedy" and (len(model_list) != 1 or getattr(model_list[0], "ctc_head", None) is None):
        raise ValueError("CTC decoding requires one checkpoint with a trained CTC head.")
    slots: List[List[str]] = [[] for _ in sources]
    pending: List[Tuple[int, int, int, str]] = []

    for doc_i, src in enumerate(sources):
        for active, piece in chunk_document(src, max_chunk_chars=max_chunk_chars):
            slot_i = len(slots[doc_i])
            slots[doc_i].append(piece)
            if active:
                pending.append((len(piece), doc_i, slot_i, piece))

    pending.sort(key=lambda x: x[0])

    def _run_chunk(chunk_items: List[Tuple[int, int, int, str]]) -> List[str]:
        texts = [it[3] for it in chunk_items]
        try:
            if strategy == "ctc_greedy":
                model = model_list[0]
                model.eval()
                ids, boundaries, groups = _prepare_src_tensors(tokenizer, texts, device)
                with torch.inference_mode(), torch.amp.autocast(device.type, enabled=use_amp and device.type == "cuda", dtype=amp_dtype):
                    memory, pad_mask = model.encode(ids, boundaries, groups)
                    logits = model.ctc_head(memory)
                    logits[..., [BOS_ID, EOS_ID, UNK_ID]] = float("-inf")
                    path = logits.argmax(-1).masked_fill(pad_mask, PAD_ID)
                return [tokenizer.decode_target(torch.unique_consecutive(row).tolist()) for row in path.cpu()]
            if len(model_list) == 1:
                return beam_decode_batch(
                    model_list[0],
                    tokenizers[0] if tokenizers else tokenizer,
                    texts, device,
                    beam_size=beam_size, length_penalty=length_penalty,
                    phonetic_rerank_weight=phonetic_rerank_weight,
                    phonetic_model=phonetic_model,
                    mbr_tau=mbr_tau,
                    use_amp=use_amp, amp_dtype=amp_dtype,
                )
            return ensemble_beam_decode_batch(
                model_list, tokenizer, texts, device,
                tokenizers=tokenizers,
                weights=weights,
                beam_size=beam_size, length_penalty=length_penalty,
                phonetic_rerank_weight=phonetic_rerank_weight,
                phonetic_model=phonetic_model,
                mbr_tau=mbr_tau,
                use_amp=use_amp, amp_dtype=amp_dtype,
            )
        except torch.cuda.OutOfMemoryError:
            if len(chunk_items) == 1:
                raise
            torch.cuda.empty_cache()
            mid = len(chunk_items) // 2
            return _run_chunk(chunk_items[:mid]) + _run_chunk(chunk_items[mid:])

    for start in tqdm(range(0, len(pending), max(1, batch_size)), desc=f"Decoding on {device}", mininterval=10):
        sub = pending[start : start + batch_size]
        preds = _run_chunk(sub)
        for (_, doc_i, slot_i, _), pred in zip(sub, preds):
            slots[doc_i][slot_i] = pred

    return ["".join(parts) for parts in slots]
