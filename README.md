# Franco-to-Arabic Phonetic Transliteration System

**Cairo University — Computer Engineering Department (NLP Project, Fall 2026)**  
**Objective:** Exceptionally accurate, dialect-preserving Egyptian Franco-to-Arabic phonetic transliteration targeting **Corpus CER < 6%** (stretch **< 4%**) using **zero external datasets or pretrained models**.

---

## Core Design Highlights

1. **Targeted Statistical Phonetics in Three High-Leverage Areas (No Classical Model Bloat):**
   - **Area 1 — Run-Once Multi-Stage Data Cleaning (`00_Advanced_Data_Cleaning.ipynb`):** Document-grouped zero-leakage splitting FIRST, alignment-aware DP multiline segmentation, lossless normalization (preserving `91.7%` Western `0-9` digits, punctuation, `ه/ة`, `ي/ى`, and hamzas), out-of-fold many-to-many probabilistic phonetic alignment (`StatisticalPhoneticModel`), semantic English translation rejection, ≥96% consensus repair, and SHA-256-locked Parquet exports + reusable `phonetic_stats.json`.
   - **Area 2 — Controlled 4-Way Character-First Transformer Factorial (`02` & `03`):** Compares under identical backbone hyperparameters (`d_model=384`, 6+6 Pre-Norm SwiGLU RoPE + Soft Diagonal Bias + Aux CTC):
     1. **Character Transformer** (`char_transformer`)
     2. **Character + CNN Transformer** (`char_cnn_transformer`: Multi-Scale Conv1D `k=2,3,4,5` + sigmoid gate)
     3. **Character + Phonetic Transformer** (`char_phonetic_transformer`: learned 4-attribute phonetic embeddings + sigmoid `GatedFeatureFusion`)
     4. **Character + Phonetic + CNN Transformer** (`hybrid_cnn_transformer`: gated phonetic embeddings + multi-scale Conv1D)
     *Retains ONLY components that measurably improve validation CER.*
   - **Area 3 — Alignment-Aware Statistical Phonetic Decoding (`src/inference/decoder.py`):** Combines neural beam log-probabilities with trained many-to-many statistical phonetic alignment log-likelihood, word priors, coverage/numeric verification, and semantic-translation penalties (tuned strictly on validation CER).
2. **Lightweight Academic Baselines (`01_BiLSTM_Attention.ipynb`):**
   - Includes a fast, zero-parameter **Rule-Based Phonetic Baseline** (`00_rule_based_phonetic`, <5s) plus an optional BiLSTM+Attention RNN baseline (`01_bilstm_attention`) on the exact same frozen dataset — without wasting effort on standalone WFST/HMM/CRF models.
3. **Final Optimization & Zero-Manual-Editing Academic Reporting (`04` & `05`):**
   - `04_Best_Optimized_Model.ipynb` automatically inherits ONLY the validated winning feature flags from `winner_config.json` and scales up with augmentation, Stage-2 Gold fine-tuning, Top-K SWA averaging, and statistical phonetic beam reranking.
   - `05_Model_Comparison_and_Ranking.ipynb` verifies dataset fingerprints, builds the full leaderboard + 4-way Transformer factorial retention table, and automatically generates the 34-chapter Arabic-RTL **`Franco_Arabic_Complete_Project_Report.pdf`**.

---

## Repository Structure

```text
Franco_Arabic_Project/
├── README.md
├── KAGGLE_INSTRUCTIONS.md
├── code.zip                          # Built from code/ via code/package_code.py
├── notebooks/
│   ├── 00_Advanced_Data_Cleaning.ipynb
│   ├── 01_BiLSTM_Attention.ipynb
│   ├── 02_Character_Transformer.ipynb
│   ├── 03_Hybrid_CNN_Transformer.ipynb
│   ├── 04_Best_Optimized_Model.ipynb
│   └── 05_Model_Comparison_and_Ranking.ipynb
├── code/
│   ├── configs/                      # cleaning + 4 model configs with smoke/fast/pilot/recommended/max_perf modes
│   ├── src/
│   │   ├── data/                     # normalization, phonetic, semantic, cleaning, tokenizer, augmentation, dataset
│   │   ├── models/                   # layers (RMSNorm/RoPE/SwiGLU/CNN/WordPool), bilstm, transformer, hybrid, factory
│   │   ├── training/                 # checkpointing, SWA averaging, shared DDP + AMP trainer
│   │   ├── evaluation/               # exact corpus CER/WER, Myers edit decomposition, linguistic error slices
│   │   ├── inference/                # KV-cached beam search, phonetic reranking, ensembling, doc chunking
│   │   ├── reporting/                # charts, fingerprint-verified comparison, 34-chapter Arabic-RTL PDF generator
│   │   └── utils/                    # atomic I/O, hashing, Kaggle auto-discovery, seeding, hardware/DDP
│   ├── tests/test_pipeline.py        # Comprehensive unittest + end-to-end CPU smoke suite
│   ├── preprocess.py                 # CLI for run-once data cleaning
│   ├── train.py                      # CLI for single-GPU / torchrun DDP training
│   ├── evaluate.py                   # CLI for val/test & ensemble evaluation
│   ├── predict.py                    # CLI for single sentence & verified Kaggle submission.csv
│   ├── compare_models.py             # CLI for automatic leaderboard & charts
│   ├── generate_report.py            # CLI for automatic 34-chapter PDF generation
│   ├── package_code.py               # Validates code & notebooks and builds SHA-256 verified code.zip
│   ├── build_deliverables.py         # One-command local test + code.zip + preliminary PDF builder
│   ├── cleanup_workspace.py          # Safe backup-first legacy root archival (--dry-run default)
│   ├── app.py                        # Interactive Streamlit Demo (Course Deliverable #4)
│   └── requirements.txt
├── reports/
│   ├── WORKSPACE_INVESTIGATION.md
│   ├── DATA_CLEANING_REPORT.md
│   ├── EXPERIMENTAL_RESULTS.md
│   ├── PROJECT_DISCUSSION.md
│   ├── VERIFICATION_REPORT.md
│   └── Franco_Arabic_Complete_Project_Report.pdf  # Auto-generated by generate_report.py / Notebook 05
└── results/
    ├── historical/historical_results.json         # Preserved verified Track 1 & Track 2 workspace results
    ├── experiments/
    └── leaderboard/
```

---

## Quick Start (Local)

```powershell
# 1. Install dependencies (using your Windows Python 3.11+)
python -m pip install -r Franco_Arabic_Project\code\requirements.txt

# 2. Run all 9 unit & end-to-end CPU smoke tests, build code.zip, and generate the 34-chapter PDF
python Franco_Arabic_Project\code\build_deliverables.py

# 3. Launch the interactive Streamlit demo (works immediately with rule baseline or trained best_model.pt)
python -m streamlit run Franco_Arabic_Project\code\app.py
```

For full Kaggle dual-T4 GPU execution, follow **[KAGGLE_INSTRUCTIONS.md](KAGGLE_INSTRUCTIONS.md)**.
