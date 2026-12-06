# Local validation results

The optimized Character + CNN checkpoint scored **10.98% CER and 41.06% WER** on 114 cleaned validation documents. Full Kaggle training and held-out test scoring are pending.

| Checkpoint | Character edits / reference characters | CER | WER |
|---|---:|---:|---:|
| Optimized Character + CNN | 17,086 / 155,610 | 10.98% | 41.06% |
| Character + CNN, original training cleaner | 18,430 / 155,610 | 11.84% | 44.72% |
| Character + CNN, fast training cleaner | 18,827 / 155,610 | 12.10% | 45.98% |

Each existing checkpoint was decoded on the same cleaned inputs. Changing the evaluation panel reduced the optimized checkpoint?s CER from 21.75% to 10.98% without updating its weights. This comparison measures performance on the retained pairs. Only these three checkpoints were rescored. The earlier four-family screening remains the basis of the Kaggle shortlist. [Metrics and predictions](../results/local_pilot/cleaned_validation_comparison)
