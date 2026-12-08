# Kaggle execution runbook

1. Save the completed output of notebook 00, including its fingerprints and all cleaned Parquets.
2. Import notebook 05 and attach that saved output and the latest code.zip. Select a GPU. Set EXECUTION_MODE to alignment_pilot for a small trial or select the larger training budget you intend to run. Keep DATA_VARIANT as gold_silver.
3. Import notebook 09 and attach the same inputs plus the original course CSV dataset. Use the same training mode and variant as 05. It restores original evaluation text for the retained document IDs.
4. Save the complete experiment output from each run, including checkpoints, vocabulary, histories, metrics and predictions. Preserve the cleaned dataset version used by both.
5. Compare CER within each reference policy. Keep test evaluation disabled during development and enable it after the model configuration is finalized.

Notebook 01 and the other models are in notebooks/archive and are optional. Training 05 or 09 does not depend on completing them. The original-reference view requires the original CSVs to cover every retained evaluation document.

A saved latest_checkpoint.pt and run_spec.json support resume mode with the same experiment configuration. An inference-only run uses the saved best_model.pt.

Notebooks 05 and 09 both default to `finetune` with a 10-hour session budget (`SESSION_HOURS_REMAINING = 10`, reserving 30 minutes for final saving). Attach a saved `best_model.pt` (`optimized_cnn_cleaned/best_model.pt` for Notebook 05; `optimized_cnn_original/best_model.pt` or `optimized_cnn_cleaned/best_model.pt` plus the original CSVs for Notebook 09) and run with two T4 GPUs. `finetune` runs an epoch-0 baseline guard, Stage 1 broad fine-tuning (4 epochs × 1.25M confidence-weighted augmented `gold_silver` rows, EMA), Stage 2 clean Gold orthography polish (3 epochs × 750k `gold` rows, low LR, sharper label smoothing), Top-K SWA checkpoint soup, distributed validation decoding optimization (up to beam=3 + length penalty + phonetic reranking + CTC comparison), and distributed dual-GPU full validation across all retained validation documents before clean NCCL teardown and error analysis. For a quick 2-epoch Gold-only pass choose `short_finetune`; to continue an earlier optimizer/schedule choose `resume` (attaching `latest_checkpoint.pt` and `run_spec.json`); for a fresh single-session run from scratch choose `one_session`. Recommended mode enables the full multi-session scratch budget, and `refinement_pilot` provides the smaller locally tested budget.
