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
    roots = [
        Path(__file__).resolve().parent.parent / "results" / "experiments",
        Path(__file__).resolve().parent,
        Path.cwd(),
    ]
    for r in roots:
        if r.is_dir():
            matches = sorted(r.rglob("best_model.pt"))
            if matches:
                return matches[-1]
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
    beam_size = st.slider("Beam Size", min_value=1, max_value=6, value=4)
    length_penalty = st.slider("Length Penalty", min_value=0.2, max_value=1.2, value=0.6, step=0.1)
    phonetic_rerank = st.slider("Phonetic Rerank Weight", min_value=0.0, max_value=0.5, value=0.15, step=0.05)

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
        out = translate_documents(
            model,
            tok,
            [text],
            device,
            batch_size=1,
            beam_size=beam_size,
            length_penalty=length_penalty,
            phonetic_rerank_weight=phonetic_rerank,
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
