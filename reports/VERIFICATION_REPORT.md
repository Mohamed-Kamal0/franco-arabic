# Verification report

The all-split cleaning change passed 15 automated tests. Notebook 00 was run on the 880-training-document local cohort and produced cleaned validation and test panels. All eight downstream notebooks check the cleaned-reference policy. The local comparison decoded three existing checkpoints on the same 114 retained validation documents and saved their individual predictions and aggregate metrics. The test panel was prepared and held out from scoring.

The full-data Kaggle runtime, hidden-test score and dual-T4 execution remain unverified. [Split manifest](../results/local_pilot/cleaned_all_splits/split_manifest.json) ? [Measured results](EXPERIMENTAL_RESULTS.md)
