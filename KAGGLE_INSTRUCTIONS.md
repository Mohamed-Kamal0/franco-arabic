# Kaggle Step-by-Step Execution Guide

This guide walks through executing the entire Franco-to-Arabic project on Kaggle with **zero repeated data cleaning**, **dual-T4 DDP GPU scaling**, **session-safe checkpoint resume**, and **automatic academic PDF generation**.

---

## Step 1 — Build and Upload `code.zip` Once

1. Locally in PowerShell, build and verify `Franco_Arabic_Project/code.zip`:
   ```powershell
   python Franco_Arabic_Project\code\build_deliverables.py
   ```
2. On Kaggle, go to **Datasets → New Dataset**, upload **`Franco_Arabic_Project/code.zip`**, and name it (e.g., **`franco-arabic-code-v2`**).
   - Keeping `code.zip` in its own private dataset lets you update code independently without re-uploading any data.

---

## Step 2 — Run Data Cleaning ONCE (`00_Advanced_Data_Cleaning.ipynb`)

1. Create a new Kaggle Notebook and import **`notebooks/00_Advanced_Data_Cleaning.ipynb`**.
2. **Accelerator:** Keep **None (CPU)** (4 vCPUs, 30 GB RAM — faster and saves your weekly GPU quota!).
3. Click **Add Input** and attach:
   - **`bedosaber77/nlp-dataset-cmp27`** (contains `dataset.csv`).
   - **`franco-arabic-code-v2`** (contains `code.zip`).
4. In Cell 1, confirm `CLEANING_MODE = "full"` (processes all 542,947 documents with 120 frozen val docs + 120 frozen test docs).
5. Click **Save Version → Save & Run All** (ensure **Save output files** is checked).
6. **Persist the Cleaned Dataset Permanently:**
   - Remember: `/kaggle/working/` is ephemeral and disappears when a session closes!
   - Once Notebook 00 finishes, open its saved version → **Output** tab → click **New Dataset** and save `/kaggle/working/cleaned_dataset/` as **`franco-arabic-cleaned-v1`** (or attach Notebook 00's saved output directly to downstream notebooks).
   - Verify the output contains: `train.parquet`, `train_basic.parquet`, `train_gold.parquet`, `train_silver.parquet`, `train_bronze.parquet`, `val.parquet`, `test.parquet`, **`phonetic_stats.json`** (reusable training-only statistical phonetic table for decoding), `cleaning_report.json`, `cleaning_statistics.csv`, `corrected_samples.parquet`, `rejected_samples.parquet`, `split_manifest.json`, `dataset_metadata.json`, `dataset_fingerprint.json`, and `preprocessing_config.json`.

---

## Step 3 — Run Academic Baselines (`01_BiLSTM_Attention.ipynb`)

1. Import **`notebooks/01_BiLSTM_Attention.ipynb`**.
2. **Accelerator:** Select **GPU T4 x2** (if `RUN_BILSTM = True`), or CPU if running ONLY the lightweight rule-based phonetic baseline (`RUN_RULE_BASELINE = True`, `RUN_BILSTM = False`, finishes in ~5 seconds).
3. **Add Input:** Attach **`franco-arabic-code-v2`** + **`franco-arabic-cleaned-v1`**. *(Never attach raw `dataset.csv` — cleaning is never rerun!)*
4. Set `EXECUTION_MODE = "recommended"` (or `"fast"` / `"smoke"` for a quick sanity check first).
5. Click **Save Version → Save & Run All** (with output files enabled).

---

## Step 4 — Train Primary Character Transformer (`02_Character_Transformer.ipynb`)

1. Import **`notebooks/02_Character_Transformer.ipynb`**.
2. **Accelerator:** **GPU T4 x2** (FP16 AMP + 2-GPU DDP).
3. **Add Input:** Attach **`franco-arabic-code-v2`** + **`franco-arabic-cleaned-v1`**.
4. Set `EXECUTION_MODE = "recommended"`.
   - *(Optional ablation)* Set `RUN_CLEANING_ABLATION = True` to also benchmark `train_basic.parquet` vs `train.parquet` vs `train_gold.parquet` on the exact same architecture.
5. Click **Save Version → Save & Run All**.

---

## Step 5 — Run Controlled 4-Way Transformer Factorial Comparison (`03_Hybrid_CNN_Transformer.ipynb`)

1. Import **`notebooks/03_Hybrid_CNN_Transformer.ipynb`**.
2. **Accelerator:** **GPU T4 x2**.
3. **Add Input:** Attach **`franco-arabic-code-v2`** + **`franco-arabic-cleaned-v1`**.
4. In Cell 1, select `FACTORIAL_VARIANTS = ["char_cnn", "char_phonetic", "char_phonetic_cnn"]` (or run one variant per session to fit comfortably inside Kaggle's 9–12h window) with `USE_WORD_POOLING = False` for a pure unconfounded 2x2 factorial against Notebook 02's pure Character Transformer.
5. Click **Save Version → Save & Run All**.

---

## Step 6 — Check Validation Factorial Ranking & Run Final Winner (`04_Best_Optimized_Model.ipynb`)

1. Run **`05_Model_Comparison_and_Ranking.ipynb`** once with the outputs of Notebooks `01`, `02`, and `03` attached to inspect the 4-way Transformer factorial table, feature retention decisions, and export `winner_config.json` (which locks ONLY the validated winning `arch` and `model_feature_flags`).
2. Import **`notebooks/04_Best_Optimized_Model.ipynb`**.
3. **Accelerator:** **GPU T4 x2**.
4. **Add Input:** Attach **`franco-arabic-code-v2`** + **`franco-arabic-cleaned-v1`** + *(Notebook 05 output containing `winner_config.json`, or set `WINNER_ARCH_OVERRIDE` explicitly)*.
5. Set `EXECUTION_MODE = "max_perf"` and `EVALUATE_HELD_OUT_TEST = True` (now that validation architecture selection is finalized!).
6. When the official hidden `test.csv` is released one day before submission, attach it, set `HIDDEN_TEST_CSV`, and run Cell 7 to export verified `/kaggle/working/submission.csv`.

---

## Step 7 — Generate Final Leaderboard & Complete 34-Chapter Academic PDF (`05_Model_Comparison_and_Ranking.ipynb`)

1. Open **`notebooks/05_Model_Comparison_and_Ranking.ipynb`** (CPU accelerator is enough).
2. **Add Input:** Attach:
   - **`franco-arabic-code-v2`**
   - **`franco-arabic-cleaned-v1`** (supplies `cleaning_report.json`)
   - Saved notebook outputs of Notebooks **`01`**, **`02`**, **`03`**, and **`04`**.
3. Click **Save Version → Save & Run All**.
4. Download from the **Output** tab:
   - **`Franco_Arabic_Complete_Project_Report.pdf`** (complete 34-chapter academic report with Arabic RTL text, charts, tables, ablations, and final rankings!)
   - **`comparison_results/leaderboard.csv`**, **`leaderboard.md`**, **`comparison_summary.json`**, and all comparison PNGs!

---

## How to Resume Training Across Kaggle Sessions (Session Timeout Recovery)

Kaggle GPU sessions time out after 9–12 hours. Every training notebook atomically writes `latest_checkpoint.pt` every 500 optimizer steps and every epoch boundary (saving weights, EMA, optimizer, scheduler, AMP scaler, RNG states, epoch, batch cursor, tokenizer, and fingerprints).

To continue seamlessly across sessions:
1. Before closing an interactive session (or after a timed-out/saved run), save the notebook version with **Save output files** enabled.
2. In the next session, click **Add Input** and attach that previous notebook version's output.
3. In Cell 1, set:
   ```python
   EXECUTION_MODE = "resume"
   RESUME_FROM_DIR = "/kaggle/input/<your-previous-notebook-output>/experiments/<experiment_id>"
   ```
4. Click **Run All** — training resumes cleanly from the last saved optimizer step with verified dataset fingerprint compatibility!
