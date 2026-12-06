# Archived model notebooks

| Notebook | Local evidence | Status |
|---|---|---|
| 04 Character + Phonetic Transformer | 23.26% CER, fourth of four matched Transformer families | Independently runnable with the exact cleaned snapshot and shared code. Retained for replication. |
| 02 BiLSTM + Attention | 84.42% CER on the 120-document panel after one CPU epoch | Available for reproducing the recurrent comparison. Excluded from the three-Transformer Kaggle training schedule. |

The three active Transformer notebooks are 05 Character + CNN, 06 Character + Phonetic + CNN, and 03 Character. Notebook numbers are stable so logs and model IDs stay traceable. CPU baselines and the optimized retraining of a selected family do not consume a slot in this architecture shortlist. All original local predictions and checkpoints remain available. [Four-way selection](../../results/local_pilot/architecture_comparison/leaderboard.md)
