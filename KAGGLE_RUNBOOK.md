# Kaggle execution runbook

1. Save the completed output of notebook 00, including its fingerprints and all cleaned Parquets.
2. Import notebook 05 and attach that saved output and the latest code.zip. Select a GPU. Set EXECUTION_MODE to alignment_pilot for a small trial or select the larger training budget you intend to run. Keep DATA_VARIANT as gold_silver.
3. Import notebook 09 and attach the same inputs plus the original course CSV dataset. Use the same training mode and variant as 05. It restores original evaluation text for the retained document IDs.
4. Save the complete experiment output from each run, including checkpoints, vocabulary, histories, metrics and predictions. Preserve the cleaned dataset version used by both.
5. Compare CER within each reference policy. Keep test evaluation disabled during development and enable it after the model configuration is finalized.

Notebook 01 and the other models are in notebooks/archive and are optional. Training 05 or 09 does not depend on completing them. The original-reference view requires the original CSVs to cover every retained evaluation document.

A saved latest_checkpoint.pt and run_spec.json support resume mode with the same experiment configuration. An inference-only run uses the saved best_model.pt.
