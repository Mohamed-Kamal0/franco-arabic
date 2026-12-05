# Franco-to-Arabic Phonetic Transliteration System

**Cairo University — Computer Engineering Department (NLP Project, Fall 2026)**  
**Objective:** Exceptionally accurate, dialect-preserving Egyptian Franco-to-Arabic phonetic transliteration targeting **Corpus CER < 6%** (stretch **< 4%**) using **zero external datasets or pretrained models**.

---

## Core Design Highlights

1. **Forensic Workspace Fixes:**
   - **Stops self-inflicted digit & punctuation corruption:** Raw `Egyptian` targets in `dataset.csv` use **91.7% Western digits (`0-9`)** and retain standard punctuation (`. : ( ) - ! "`). Unlike prior pipelines, our cleaner and tokenizers preserve authentic digits and punctuation while never merging `ه/ة`, `ي/ى`, or hamza forms.
   - **Run-Once 8-Signal Multi-Stage Data Cleaning (`00_Advanced_Data_Cleaning.ipynb`):** Document-grouped zero-leakage splitting FIRST, alignment-aware DP multiline segmentation, Arabic-in-Franco contamination & garbled-Arabizi filtering, 8-signal bidirectional + 3-fold OOF phonetic scoring, 400+ word/sentence semantic-translation rejection, conservative consensus repair, smart conflict resolution, and Gold/Silver/Bronze tiers locked by SHA-256 fingerprints.
2. **Three Retained Character-Level Neural Architectures + Final Optimization:**
   - **Model 1 (`01_BiLSTM_Attention.ipynb`):** 2-layer BiLSTM Encoder + Bahdanau/Luong Attention + 2-layer Input-Feeding LSTM Decoder (classical recurrent baseline).
   - **Model 2 (`02_Character_Transformer.ipynb`):** Primary **Pre-Norm (RMSNorm) SwiGLU RoPE Character Transformer** (6+6 layers, weight-tied output, learnable Soft Diagonal Cross-Attention Bias, Auxiliary Encoder CTC alignment loss at zero inference cost, EMA, KV-cached beam search).
   - **Model 3 (`03_Hybrid_CNN_Transformer.ipynb`):** Character-first **Multi-Scale Conv1D (`k=2,3,4,5`) + 9-Class Phonetic Character-Type + 5-Class Word-Boundary + Open-Vocabulary Character-to-Word Pooling Transformer** (zero fixed word vocab, zero OOV).
   - **Model 4 (`04_Best_Optimized_Model.ipynb`):** Validation-selected winner enhanced with data-driven Franco spelling augmentation, confidence-weighted loss, curriculum warmup, Stage-2 Gold fine-tuning, Top-K checkpoint averaging (SWA), and dialect-preserving phonetic-consistency N-best beam reranking.
3. **Zero-Manual-Editing Academic Reporting (`05_Model_Comparison_and_Ranking.ipynb`):**
   - Auto-discovers all exported Kaggle results, verifies dataset fingerprint compatibility, ranks models strictly by validation CER, generates publication charts, and automatically renders the complete 34-chapter Arabic-RTL **`Franco_Arabic_Complete_Project_Report.pdf`**.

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
# 1. Install dependencies
.\.venv\Scripts\python -m pip install -r Franco_Arabic_Project\code\requirements.txt

# 2. Run all unit & end-to-end CPU smoke tests, build code.zip, and generate the preliminary PDF
.\.venv\Scripts\python Franco_Arabic_Project\code\build_deliverables.py

# 3. Launch the interactive Streamlit demo once you download a trained best_model.pt from Kaggle
.\.venv\Scripts\python -m streamlit run Franco_Arabic_Project\code\app.py
```

For full Kaggle dual-T4 GPU execution, follow **[KAGGLE_INSTRUCTIONS.md](KAGGLE_INSTRUCTIONS.md)**.
