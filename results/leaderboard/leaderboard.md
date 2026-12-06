# Model Comparison & Validation Leaderboard

- **Canonical Dataset Fingerprint:** `132f6153b3d3f85d82177a5c27743a9de6abc7fb98ab9ca4e89642c6503f64ad`
- **Completed Compatible Experiments:** 7
- **Incompatible (Flagged) Experiments:** 0
- **Pending Core Experiments:** 0
- **Target (<6% Validation CER) Achieved:** NOT YET

| Rank | Experiment | Architecture | Variant | Val CER ↓ | Val WER ↓ | Exact ↑ | Test CER (Held-Out) | Params | Train Time | Speed (ch/s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 07_best_optimized_model | `char_cnn_transformer` | gold_silver | **21.75%** | 51.91% | 0.00% | Not evaluated | 238,044 | 6.2m | 277740 |
| 2 | audit_char_cnn_transformer | `char_cnn_transformer` | gold_silver | **22.20%** | 54.87% | 0.00% | Not evaluated | 237,915 | 4.0m | 293158 |
| 3 | audit_hybrid_cnn_transformer | `hybrid_cnn_transformer` | gold_silver | **22.42%** | 55.15% | 0.00% | Not evaluated | 250,780 | 3.5m | 270750 |
| 4 | audit_char_transformer | `char_transformer` | gold_silver | **23.08%** | 58.14% | 0.00% | Not evaluated | 215,131 | 3.1m | 346028 |
| 5 | audit_char_phonetic_transformer | `char_phonetic_transformer` | gold_silver | **23.26%** | 58.70% | 0.00% | Not evaluated | 227,996 | 3.8m | 160983 |
| 6 | 00_statistical_backoff | `statistical_backoff` | training_only_phonetic_tables | **23.75%** | 66.16% | 0.00% | Not evaluated | 0 | 0.0m | 758872 |
| 7 | 00_rule_based_phonetic | `rule_based_phonetic` | none_zero_shot | **27.63%** | 72.79% | 0.00% | Not evaluated | 0 | 0.0m | 523426 |

## Controlled 4-Way Transformer Factorial Comparison

| Variant | Experiment ID | Val CER ↓ | Δ vs. Char TF | Val WER ↓ | Params | Kaggle shortlist |
|---|---|---:|---:|---:|---:|---|
| Character Transformer | `audit_char_transformer` | 23.08% | +0.00 pp | 58.14% | 215,131 | Top three |
| Character + CNN Transformer | `audit_char_cnn_transformer` | 22.20% | -0.89 pp | 54.87% | 237,915 | Top three |
| Character + Phonetic Transformer | `audit_char_phonetic_transformer` | 23.26% | +0.17 pp | 58.70% | 227,996 | Outside shortlist |
| Character + Phonetic + CNN Transformer | `audit_hybrid_cnn_transformer` | 22.42% | -0.66 pp | 55.15% | 250,780 | Top three |
