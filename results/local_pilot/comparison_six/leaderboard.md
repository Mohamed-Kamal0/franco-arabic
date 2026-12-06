# Model Comparison & Validation Leaderboard

- **Canonical Dataset Fingerprint:** `fd684341a11b7030ccfac765556ecbe462933be9f97960703f5116aafd5f1fd7`
- **Completed Compatible Experiments:** 6
- **Incompatible (Flagged) Experiments:** 0
- **Pending Core Experiments:** 6
- **Target (<6% Validation CER) Achieved:** NOT YET

| Rank | Experiment | Architecture | Variant | Val CER ↓ | Val WER ↓ | Exact ↑ | Test CER (Held-Out) | Params | Train Time | Speed (ch/s) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 00_rule_based_phonetic | `rule_based_phonetic` | none_zero_shot | **29.21%** | 75.94% | 0.00% | Not evaluated | 0 | 0.0m | 536337 |
| 2 | local_char_cnn_transformer_gold_silver | `char_cnn_transformer` | gold_silver | **103.98%** | 149.62% | 0.00% | Not evaluated | 236,175 | 0.7m | 2352 |
| 3 | local_char_transformer_gold_silver | `char_transformer` | gold_silver | **128.59%** | 168.06% | 0.00% | Not evaluated | 213,391 | 0.7m | 2600 |
| 4 | local_char_phonetic_transformer_gold_silver | `char_phonetic_transformer` | gold_silver | **139.22%** | 168.94% | 0.00% | Not evaluated | 226,256 | 0.7m | 2537 |
| 5 | local_hybrid_cnn_transformer_gold_silver | `hybrid_cnn_transformer` | gold_silver | **141.67%** | 167.19% | 0.00% | Not evaluated | 249,040 | 0.7m | 2375 |
| 6 | local_char_transformer_basic | `char_transformer` | basic | **145.42%** | 164.23% | 0.00% | Not evaluated | 213,391 | 0.6m | 2483 |

## Controlled 4-Way Transformer Factorial Comparison

| Variant | Experiment ID | Val CER ↓ | Δ vs. Char TF | Val WER ↓ | Params | This budget |
|---|---|---:|---:|---:|---:|---|
| Character Transformer | `local_char_transformer_gold_silver` | 128.59% | +0.00 pp | 168.06% | 213,391 | Reference |
| Character + CNN Transformer | `local_char_cnn_transformer_gold_silver` | 103.98% | -24.60 pp | 149.62% | 236,175 | Lower CER |
| Character + Phonetic Transformer | `local_char_phonetic_transformer_gold_silver` | 139.22% | +10.63 pp | 168.94% | 226,256 | Equal or higher CER |
| Character + Phonetic + CNN Transformer | `local_hybrid_cnn_transformer_gold_silver` | 141.67% | +13.08 pp | 167.19% | 249,040 | Equal or higher CER |

## Pending Experiments

- `01_bilstm_attention` — pending Kaggle execution
- `02_char_transformer` — pending Kaggle execution
- `03a_char_cnn_transformer` — pending Kaggle execution
- `03b_char_phonetic_transformer` — pending Kaggle execution
- `03c_char_phonetic_cnn_transformer` — pending Kaggle execution
- `04_best_optimized_model` — pending Kaggle execution
