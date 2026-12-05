# Experimental Results & Controlled Ablation Plan

> **Integrity Notice:** This file strictly distinguishes **verified historical measurements** already recorded in this workspace from **pending Kaggle GPU experiments** designed for Notebooks `00`–`05`. No metric is ever fabricated or extrapolated.

---

## 1. Verified Historical Workspace Results (Pre-Redesign)

### Track 1 — Legacy v1 Curated Segmented Splits (1,200 Val / 1,200 Test; 25% `en` slice, punctuation-stripped & `0-9 -> ٠-٩`)
| Model | Train Pairs | Val CER (All) | Val `franco` (540) | Val `mixed` (300) | Val `en` (300) | Test CER (All) | Test `franco` (544) | Test `mixed` (302) | Test `en` (293) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Statistical Transducer (`sequence_full_strong`) | 899,963 | 21.07% | — | — | — | 13.89% | — | — | — |
| Hybrid Seq2Seq Transformer (`best_transformer.pt.gz`, 27.59M) | 899,963 | **17.67%** | **4.88%** | **6.01%** | 55.98% | **11.92%** | **4.75%** | **3.87%** | 45.94% |

### Track 2 — Prior Research Pipeline (4% Sample = 48,105 Balanced / 40,250 Gold; Frozen 24-Doc Verbatim Val = 52,921 chars, CPU)
| Model | Training View | Params | Val CER | Val WER | 17 EN Probes CER | Internal Test CER |
|---|---|---:|---:|---:|---:|---:|
| Statistical Transducer (Unrefined) | Original (57,423) | — | 18.90% | 44.31% | 32.94% | — |
| Statistical Transducer (Refined) | Original (57,423) | — | 17.79% | 43.01% | 28.60% | — |
| Statistical Transducer (Refined) | Balanced (48,105) | — | 18.02% | 43.27% | 27.61% | — |
| Statistical Transducer (Refined, `--no-repair`) | Gold (40,250) | — | 17.72% | 43.19% | 27.61% | **14.45%** |
| Word-Level Emission Transformer (Pure, ep 12) | Balanced (48,105) | 199,245 | 18.40% | 50.87% | — | — |
| Word-Level Emission Transformer (+ Lookup, ep 12) | Balanced (48,105) | 199,245 | **16.50%** | **42.15%** | **19.13%** | — |
| Autoregressive `character_control` (3 ep CPU pilot) | Balanced (4,096) | 246,631 | 131.49% | — | — | — |
| Autoregressive `alignment_pilot` (3 ep CPU pilot) | Balanced (4,096) | 265,575 | 79.05% | — | — | — |

---

## 2. New Controlled Experimental Matrix (Kaggle GPU — Identical SHA-256 Dataset Fingerprint)

All experiments below share the exact same frozen 120-doc verbatim validation panel (`val.parquet`), 120-doc held-out test panel (`test.parquet`), corpus CER formula, and dataset fingerprint exported once by `00_Advanced_Data_Cleaning.ipynb`.

| # | Experiment ID | Notebook | Architecture / Variant | Data View | Key Hypothesis Tested | Status |
|---:|---|---|---|---|---|---|
| 0 | `00_rule_based_phonetic` | `01` | Lightweight Rule-Based Phonetic Baseline | Zero-shot | Interpretable deterministic lower bound (<5s, zero params) | Pending Kaggle Run |
| 1 | `01_bilstm_attention` | `01` (optional) | BiLSTM + Bahdanau Attention | Gold+Silver | Classical RNN baseline vs. self-attention Transformers | Pending Kaggle GPU |
| 2 | `02_char_transformer` | `02` | **Character Transformer** (6+6 Pre-Norm SwiGLU RoPE + CTC) | Gold+Silver | Primary Transformer reference backbone | Pending Kaggle GPU |
| 3 | `ablation_char_tf_basic` | `02` (toggle) | Character Transformer | Basic Cleaning | Quantifies CER gain of multi-stage statistical phonetic cleaning | Pending Kaggle GPU |
| 4 | `ablation_char_tf_gold` | `02` (toggle) | Character Transformer | Gold Only | Data size vs. ultra-clean precision trade-off | Pending Kaggle GPU |
| 5 | `03a_char_cnn_transformer` | `03` | **Character + CNN Transformer** (Multi-Scale Conv1D `k=2,3,4,5`) | Gold+Silver | Isolates Δ Val CER from local Conv1D n-gram bank alone | Pending Kaggle GPU |
| 6 | `03b_char_phonetic_transformer` | `03` | **Character + Phonetic Transformer** (4-Attr Emb + Gated Fusion) | Gold+Silver | Isolates Δ Val CER from learned phonetic embeddings + gate alone | Pending Kaggle GPU |
| 7 | `03c_char_phonetic_cnn_transformer` | `03` | **Character + Phonetic + CNN Transformer** (Full Hybrid) | Gold+Silver | Tests whether combining gated phonetic + CNN improves CER over best single module | Pending Kaggle GPU |
| 8 | `04_best_optimized_model` | `04` | Validated Winner (`d_model=512`, 6+6, winning flags only) | Gold+Silver → Gold FT | Full stack: Augmentation + Confidence Weighting + Gold FT + SWA + Statistical Phonetic Beam Reranking | Pending Kaggle GPU |

---

## 3. Automatic Result Collection & PDF Update

Once Kaggle runs complete, attach the saved experiment outputs to **`05_Model_Comparison_and_Ranking.ipynb`** and run all cells. Notebook 05 automatically:
- Verifies `dataset_fingerprint` and `split_fingerprint` compatibility across all runs.
- Populates `leaderboard.csv`, `leaderboard.md`, `comparison_summary.json`, and `winner_config.json`.
- Plots convergence, CER/WER, efficiency, and side-by-side predictions.
- Regenerates the complete 34-chapter `Franco_Arabic_Complete_Project_Report.pdf` with every real measured score.
