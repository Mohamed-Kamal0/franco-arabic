"""Interactive Streamlit Demo for the Franco-to-Arabic Phonetic Transliteration System (Deliverable #4)."""
from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st
import torch

from src.data.statistical_phonetics import StatisticalPhoneticModel
from src.inference.decoder import translate_documents
from src.models.rule_baseline import RuleBasedPhoneticBaseline
from src.training.checkpoint import load_portable_model

EXAMPLES = [
    "ana 3ayz aroo7 el gam3a",
    "enta 3amel eh?",
    "ana mesh fahm el mawdoo3",
    "momken tesa3edny?",
    "ana 3andy meeting bokra",
    "el project sa3b bas momken n5alaso",
]

st.set_page_config(page_title="Franco-to-Arabic Phonetic Transliterator", page_icon=":material/translate:")


def _discover_checkpoint() -> Path | None:
    import json
    import os
    env_ckpt = os.environ.get("FRANCO_CHECKPOINT")
    if env_ckpt and Path(env_ckpt).is_file():
        return Path(env_ckpt)
    root = Path(__file__).resolve().parent.parent
    selection = root / "results" / "leaderboard" / "comparison_summary.json"
    if selection.is_file():
        summary = json.loads(selection.read_text(encoding="utf-8"))
        best = (summary.get("highlights") or {}).get("best_overall") or {}
        saved = best.get("best_checkpoint")
        if saved:
            path = Path(saved)
            if path.is_file():
                return path
            local = root / "results" / "local_pilot" / "final_validation" / path.parent.name / path.name
            if local.is_file():
                return local
    return None


@st.cache_resource(show_spinner="Loading Franco-to-Arabic neural model...")
def _load_engine(ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, payload = load_portable_model(ckpt_path, device)
    phon = (
        StatisticalPhoneticModel.from_dict(payload["phonetic_stats"])
        if payload.get("phonetic_stats")
        else None
    )
    return model, tok, payload, phon, device


st.title("Egyptian Franco-to-Arabic Phonetic Transliterator")
st.write(
    "Convert Egyptian Arabizi (Franco) and mixed Franco-English text into Egyptian Arabic script "
    "while preserving spoken pronunciation and Egyptian dialect."
)

default_ckpt = _discover_checkpoint()
with st.sidebar:
    st.subheader("Model Checkpoint")
    ckpt_str = st.text_input("Path to `best_model.pt`", value=str(default_ckpt) if default_ckpt else "")

if "franco_input" not in st.session_state:
    st.session_state["franco_input"] = EXAMPLES[0]

st.caption("Quick examples:")
cols = st.columns(3)
for idx, ex in enumerate(EXAMPLES):
    if cols[idx % 3].button(ex, use_container_width=True):
        st.session_state["franco_input"] = ex

with st.form("transliterate_form"):
    text = st.text_area("Franco input", key="franco_input", height=120)
    submitted = st.form_submit_button("Transliterate", type="primary")

if submitted:
    if not text.strip():
        st.warning("Enter Franco text to transliterate.")
    elif not ckpt_str or not Path(ckpt_str).is_file():
        st.info("No `best_model.pt` attached — showing lightweight Rule-Based Phonetic Baseline output.")
        out = RuleBasedPhoneticBaseline().transliterate_document(text)
        with st.container(border=True):
            st.html(
                f'<div lang="ar" dir="rtl" style="white-space:pre-wrap;font-size:1.75rem;line-height:1.7">'
                f"{escape(out)}</div>"
            )
    else:
        model, tok, payload, phon, device = _load_engine(ckpt_str)
        dec = payload.get("decoding_config", {})
        out = translate_documents(
            model,
            tok,
            [text],
            device,
            batch_size=1,
            strategy=dec.get("strategy", "autoregressive"),
            beam_size=int(dec.get("beam_size", 4)),
            length_penalty=float(dec.get("length_penalty", 0.6)),
            phonetic_rerank_weight=float(dec.get("phonetic_rerank_weight", 0.0)),
            phonetic_model=phon,
        )[0]
        val_cer = (payload.get("val_metrics") or {}).get("CER")
        st.caption(
            f"Model: `{payload.get('model_config', {}).get('arch', 'unknown')}` · Device: `{device.type.upper()}`"
            + (f" · Val CER: `{val_cer:.2%}`" if val_cer is not None else "")
        )
        with st.container(border=True):
            st.html(
                f'<div lang="ar" dir="rtl" style="white-space:pre-wrap;font-size:1.75rem;line-height:1.7">'
                f"{escape(out)}</div>"
            )
