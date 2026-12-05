# Experiment Outputs Directory

Place downloaded Kaggle experiment folders here (each containing standardized `metrics.json`, `training_history.csv`, `predictions.csv`, `error_analysis.json`, `model_config.json`, `experiment_metadata.json`, `tokenizer.json`, `best_model.pt`, and curve PNGs):

- `01_bilstm_attention/`
- `02_char_transformer/`
- `03_hybrid_cnn_transformer/`
- `04_best_optimized_model/`

Then run `python code/compare_models.py --search results/experiments --out results/leaderboard` and `python code/generate_report.py --out reports/Franco_Arabic_Complete_Project_Report.pdf`.
