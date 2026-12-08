# Egyptian Franco-to-Arabic transliteration

The active training workflow uses Character + CNN in two notebooks with matched training settings.

| Notebook | Purpose | Required inputs |
|---|---|---|
| 00 Advanced Data Cleaning | Prepare the shared cleaned dataset | Original course CSV and code.zip |
| 05 Character CNN Transformer | Train on cleaned data and evaluate cleaned validation/test pairs | Saved notebook 00 output and code.zip |
| 09 Best CNN Original Validation Test | Train the same family using original text for retained evaluation IDs | Saved notebook 00 output, original course CSVs and code.zip |

Use the same execution mode, data variant and seed in 05 and 09. Select a GPU. Notebook 01 is optional and is preserved with the other models in notebooks/archive.

The original-text view restores the full text for document IDs retained during cleaning. Entirely removed documents are outside this view. Scores from different reference policies describe different panels.

The optimized local checkpoint scored 10.98% CER on 114 cleaned validation documents. Kaggle full-training results remain pending. See reports/EXPERIMENTAL_RESULTS.md and KAGGLE_RUNBOOK.md.

The archive preserves prior models, configurations and comparison notebooks for reproduction. The shared code still supports those configurations.

Notebooks 05 and 09 now use configs/optimized_char_cnn.json with matched optimized training. Fresh IDs optimized_cnn_cleaned and optimized_cnn_original distinguish this recipe from earlier runs. Recommended mode enables augmentation, confidence weighting, EMA, Gold fine-tuning, averaging and decoder comparison. Refinement_pilot provides the smaller locally tested optimization budget.
