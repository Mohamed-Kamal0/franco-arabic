# Egyptian Franco-to-Arabic transliteration

Train and compare character-level models that write Egyptian Arabizi in Arabic script while preserving pronunciation, dialect, word order and numerical values. For example, `ana 3andy meeting` should produce «أنا عندي ميتينج». The course corpus is the only training source.

## Which models go to Kaggle?

Four independent Transformers were trained locally on the same 10,000 training segments for six epochs and evaluated on all 120 frozen validation documents. The panel contains 254,629 reference characters. The three lowest-CER families form the Kaggle shortlist.

| Priority | Architecture | Validation CER | WER | Independent notebook |
|---:|---|---:|---:|---|
| 1 | Character + CNN | 22.20% | 54.87% | [05 Character + CNN](notebooks/05_Character_CNN_Transformer.ipynb) |
| 2 | Character + Phonetic + CNN | 22.42% | 55.15% | [06 Character + Phonetic + CNN](notebooks/06_Character_Phonetic_CNN_Transformer.ipynb) |
| 3 | Pure Character | 23.08% | 58.14% | [03 Character](notebooks/03_Character_Transformer.ipynb) |
| Archived | Character + Phonetic | 23.26% | 58.70% | [04 Character + Phonetic](notebooks/archive/04_Character_Phonetic_Transformer.ipynb) |

The phonetic neural branch combines learned embeddings for digit context, digraphs, word position and character type with a frozen training-derived emission prior. CNN variants add gated parallel convolutions. All four share training, masking, tokenization and scoring code. The CPU rules and statistical backoff are separate references. Notebook 07 optimizes one selected architecture. It does not add a fourth Kaggle family.

## Run

1. Import notebook 00 and attach [code.zip](code.zip) and the course CSV. Run cleaning once and save the complete output as a versioned input.
2. Attach that snapshot and code to notebook 01 for CPU references, then to **05, 06 and 03** for the shortlisted training runs. Use the same mode and hardware for architecture comparisons.
3. Run 08 on the resulting artifacts. Attach its selected neural configuration to 07 and train the optimized challenger. Rerun 08 with all candidates. It verifies stored predictions, ranks validation CER, and generates the PDF. Score a labeled held-out set only after freezing all choices.

The BiLSTM and the fourth Transformer are retained in [the runnable archive](notebooks/archive/README.md). [Complete Kaggle runbook](FINAL_KAGGLE_RUNBOOK.md)

## Results and reproducibility

The optimized Character + CNN checkpoint scored **10.98% CER and 41.06% WER** on 114 cleaned validation documents. Full Kaggle training and held-out test scoring are pending.

- [Independent scientific audit](ASTRA_FINAL_REVIEW.md) and [verification evidence](reports/VERIFICATION_REPORT.md)
- [Local leaderboard](results/leaderboard/leaderboard.md), [experimental results](reports/EXPERIMENTAL_RESULTS.md) and [academic PDF](reports/Franco_Arabic_Complete_Project_Report.pdf)
- [Cleaning and leakage audit](reports/DATA_CLEANING_REPORT.md) and [project discussion guide](reports/PROJECT_DISCUSSION.md)
- [Course specification](NLP-Project-F26.pdf) and [historical ledger](results/historical/historical_results.json)

From the repository root, `python code/build_deliverables.py` runs the unit suite, validates and packages the notebooks, and rebuilds the PDF from the local leaderboard. With Jupyter test dependencies installed, `python code/tests/run_notebook_smoke.py` executes the notebook workflow in fresh kernels against synthetic data. To run the demo, install Streamlit and use `streamlit run code/app.py`. A portable neural checkpoint contains its character vocabulary, learned feature buffers and selected decoder.
