"""Inference CLI for single sentences or Kaggle hidden-test submission CSV generation."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List

import torch

from src.data.cleaning import stream_csv_rows
from src.data.statistical_phonetics import StatisticalPhoneticModel
from src.inference.decoder import translate_documents
from src.training.checkpoint import load_portable_model


def generate_submission(
    models,
    tokenizer,
    test_csv: Path,
    output_csv: Path,
    device: torch.device,
    *,
    baseline=None,
    template_csv: Path | None = None,
    batch_size: int = 32,
    strategy: str = "autoregressive",
    beam_size: int = 4,
    length_penalty: float = 0.6,
    phonetic_rerank: float = 0.0,
    phonetic_model: StatisticalPhoneticModel | None = None,
) -> int:
    rows = list(stream_csv_rows(test_csv, require_target=False))
    ids = [r[0] for r in rows]
    if len(set(ids)) != len(ids) or any(not i for i in ids):
        raise ValueError("Test CSV needs unique, nonempty IDs")
    sources = [r[1] for r in rows]
    if baseline is None:
        preds = translate_documents(
            models, tokenizer, sources, device,
            strategy=strategy, batch_size=batch_size, beam_size=beam_size,
            length_penalty=length_penalty, phonetic_rerank_weight=phonetic_rerank,
            phonetic_model=phonetic_model,
        )
    else:
        preds = baseline.transliterate_batch(sources)
    if len(preds) != len(ids):
        raise ValueError("Every source document requires one prediction")
    pred_map = dict(zip(ids, preds))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_csv.with_suffix(".partial.csv")

    if template_csv and not template_csv.is_file():
        raise FileNotFoundError(template_csv)
    if template_csv:
        with template_csv.open("r", encoding="utf-8-sig", newline="") as tf:
            reader = csv.DictReader(tf)
            fields = reader.fieldnames or ["ID", "Egyptian"]
            id_col = next(c for c in fields if c.strip().casefold() == "id")
            targets = [c for c in fields if c.strip().casefold() in ("egyptian","target","prediction","arabic")]
            if len(targets) != 1:
                if len(fields) != 2:
                    raise ValueError("Template must identify the target column")
                targets = [c for c in fields if c != id_col]
            tgt_col = targets[0]
            template_rows = list(reader)
            template_ids = [r[id_col] for r in template_rows]
            if len(template_ids) != len(ids) or set(template_ids) != set(ids):
                raise ValueError("Template and test IDs must match one to one")
        with tmp.open("w", encoding="utf-8", newline="") as out_f:
            writer = csv.DictWriter(out_f, fieldnames=fields)
            writer.writeheader()
            for tr in template_rows:
                k = str(tr[id_col])
                if k not in pred_map:
                    raise ValueError(f"Template ID {k!r} missing from test CSV {test_csv}")
                writer.writerow({**tr, tgt_col: pred_map[k]})
        written = len(template_rows)
    else:
        with tmp.open("w", encoding="utf-8", newline="") as out_f:
            writer = csv.writer(out_f)
            writer.writerow(["ID", "Egyptian"])
            for k, p in zip(ids, preds):
                writer.writerow([k, p])
        written = len(ids)

    tmp.replace(output_csv)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True, help="One or more portable best_model.pt checkpoints")
    parser.add_argument("--text", type=str, default=None, help="Single Franco sentence to transliterate")
    parser.add_argument("--test-csv", type=Path, default=None, help="Test CSV with ID,Franco columns")
    parser.add_argument("--template-csv", type=Path, default=None, help="Optional sample_submission.csv")
    parser.add_argument("--out", type=Path, default=Path("submission.csv"), help="Output submission CSV path")
    parser.add_argument("--beam", type=int, default=None)
    parser.add_argument("--length-penalty", type=float, default=None)
    parser.add_argument("--phonetic-rerank", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    models: List = []
    tokenizer = None
    first_payload = None
    for mp in args.models:
        m, tok, payload = load_portable_model(mp, device)
        if tokenizer is None:
            tokenizer = tok
            first_payload = payload
        elif tok.to_dict() != tokenizer.to_dict():
            raise ValueError(
                f"Ensemble tokenizer mismatch between {args.models[0]} and {mp}; "
                "all ensemble checkpoints must share the exact same tokenizer vocabulary."
            )
        models.append(m)
    assert tokenizer is not None and first_payload is not None
    dec = first_payload.get("decoding_config", {})
    beam = args.beam if args.beam is not None else int(dec.get("beam_size", 4))
    lp = args.length_penalty if args.length_penalty is not None else float(dec.get("length_penalty", 0.6))
    pr = args.phonetic_rerank if args.phonetic_rerank is not None else float(dec.get("phonetic_rerank_weight", 0.0))
    phon_model = (
        StatisticalPhoneticModel.from_dict(first_payload["phonetic_stats"])
        if first_payload.get("phonetic_stats")
        else None
    )

    if args.text is not None:
        out = translate_documents(
            models, tokenizer, [args.text], device,
            strategy=dec.get("strategy", "autoregressive"), batch_size=1, beam_size=beam, length_penalty=lp,
            phonetic_rerank_weight=pr, phonetic_model=phon_model,
        )[0]
        print(out, flush=True)
    elif args.test_csv is not None:
        n = generate_submission(
            models, tokenizer, args.test_csv, args.out, device,
            template_csv=args.template_csv, batch_size=args.batch_size,
            strategy=dec.get("strategy", "autoregressive"), beam_size=beam, length_penalty=lp, phonetic_rerank=pr,
            phonetic_model=phon_model,
        )
        print(f"Wrote {n:,} verified predictions to {args.out}", flush=True)
    else:
        parser.error("Provide either --text or --test-csv")


if __name__ == "__main__":
    main()
