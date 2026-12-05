# Workspace Investigation Report — Franco-to-Arabic Phonetic Transliteration

**Workspace audited:** `d:\cmp_4th\nlp\franco-translator`  
**Audit date:** 2026-12-05  
**Course specification:** Cairo University, Faculty of Engineering, Computer Engineering Department — NLP Project (Fall 2026, `NLP-Project-F26.pdf`)

---

## 1. Executive Summary

This workspace contains **two separate historical development tracks** built on the official course dataset (`dataset.csv`, 3.03 GiB, 542,947 quoted multiline records with columns `ID,Franco,Egyptian`):

1. **Track 1 — Legacy Production Pipeline (`best_model/`, `training_run/`, `run_pipeline.py`, `run_transformer.py`, `kaggle_train_transformer.ipynb`)**:
   - Trained a **27.59M-parameter Hybrid Char + Conv1D + 40K-Word Encoder-Decoder Transformer** (`d_model=320`, 8 heads, 5+5 layers) on **899,963 v1 curated segments**.
   - Achieved **4.75% CER on `franco`** (544 internal-test rows), **3.87% CER on `mixed`** (302 rows), and **4.71% CER on `unknown`** (61 rows), proving that a full sentence-level character-first Transformer already breaks the 6% barrier on clean Franco/mixed text.
   - However, its overall score was dragged down to **17.67% validation CER / 11.92% internal-test CER** because: (a) the v1 evaluation panels artificially set 25% of rows to `en` (vs. 0.49% in training), (b) the v1 dataset did not filter semantic English translations (`"share this post" -> "شارك هذا المنشور"`), misaligned shifted sentences, or MSA paraphrases, leading to **55.98% val / 45.94% test CER on `en`** (77% of all validation edits!), and (c) `guard()` stripped standard punctuation (`. : ( ) - ! "`) and forced all ASCII digits `0-9` into Arabic-Indic `٠-٩`.
   - `best_model/pipeline_src/preprocess.py` was later upgraded to `CLEANER_VERSION = 2` (with consonant-skeleton + banded word alignment + semantic-English rejection), **but the saved model `best_transformer.pt.gz` was never retrained on v2 data**.

2. **Track 2 — Research Pipeline (`research/`, `research_run/`, `Franco_to_Arabic_Training.ipynb`, `Experiment_Comparison.ipynb`, `Train_Transformer_From_Cleaned_Data.ipynb`)**:
   - Improved split hygiene dramatically by freezing source-selected whole documents (`validation.parquet`, `test.parquet`) with verbatim references and adding a 3-fold out-of-fold cross-fitted verifier (`research/quality.py`).
   - However, all local runs executed on **CPU only** using a **4% training sample** (`fraction=0.04, doc_cap=3` -> 60,354 audited segments -> 48,105 Balanced Clean segments).
   - Its shipped neural model (`research/char_transducer.py`, `EmissionTransformer`) was a tiny **199,245-parameter (2-layer, d=64) word-independent encoder** with **zero sentence context**. It reached **16.50% validation CER** (18.40% pure without lookup) vs. **17.72% validation / 14.45% internal-test CER** for the Gold statistical transducer (`--no-repair`).
   - Full-size sentence-level Transformers (`research/model.py`: `char`, `cnn`, `hybrid`, `aligned`, `word`, `bigru`) were only smoke-tested on CPU with 1,536–4,096 rows for 2–3 epochs (79%–147% CER) and **never trained at full scale on GPU**.

---

## 2. Root-Cause Diagnosis: Why CER Was 16.5%–17.7% Instead of <6%

Deep forensic inspection of `raw_profile.json`, `research_run/verified/Data_Cleaning_Report.json`, `best_model/models/validation_predictions.json`, `research_run/char_full_balanced/validation/metrics.json`, and `research_run/final_test/metrics.json` revealed **six concrete bottlenecks**:

### Bottleneck 1 — Catastrophic Self-Inflicted Numeral & Punctuation Corruption
Raw `Egyptian` target character statistics from `research_run/verified/Data_Cleaning_Report.json` (`before_t`) prove:
- **91.7% of all digits in raw `Egyptian` targets are Western digits `0-9`** (117,983 Western vs. 10,662 Arabic-Indic `٠-٩` across the 60,354-segment sample: e.g., `'0': 24,533` vs `'٠': 2,075`, `'1': 23,505` vs `'١': 2,130`).
- Standard punctuation is heavily preserved in raw targets: `'.': 159,599`, `'"': 29,579`, `'-': 24,898`, `')': 15,293`, `':': 14,940`, `'(': 14,807`, `'!': 5,356`, `'/'`: 4,861, `'%'`: 2,437, alongside Arabic `'،': 154,693`, `'؟': 8,413`, `'؛': 3,269`.
- **Both previous pipelines corrupted this convention:** Track 1's `guard()` deleted `. : ( ) - ! "` and force-mapped `0-9 -> ٠-٩`; Track 2's `char_transducer.py` and `statistical.py` applied `.translate(old.PUNCT)`, converting `0-9 -> ٠-٩` against verbatim raw references (`0 -> ٠` alone caused 94 edits and `1 -> ١` caused 74 edits on just 24 test docs!).

### Bottleneck 2 — Severe Data Noise in Raw `dataset.csv`
Full-corpus scan (`raw_profile.json`: 542,947 records, median 1,993 source chars / 1,662 target chars) and error inspection revealed:
- **Mixed Arabic characters contaminating Franco sources:** Millions of stray Arabic letters appear directly inside the `Franco` column (`ا`: 5.06M, `ل`: 3.70M, `ي`: 2.94M, `م`: 2.14M, `و`: 1.94M; e.g., `t3deel el-seلوك`, `el-fترات`).
- **Garbled synthetic/LLM Franco:** Documents such as `ID 268553` contain corrupted Arabizi (`t5'6ee3`, `7'6a'6'6`, `2an'6'6`, `b3'5'5`, and mismatched IP/section numbers `184.108.40.206` vs `126.96.36.199`).
- **Semantic English translations:** Pairs like `"share this post" -> "شارك هذا المنشور"`, `"project 110" -> "مشروع ١١٠"`, `"secondary school" -> "الثانوية"`, `"FDA (Food and Drug Administration)" -> "إدارة الغذاء والدواء (FDA)"`, and full academic citations translated semantically into Arabic.
- **MSA paraphrases & dialect drift:** E.g., `"fe elbth elshabky dah, han3mel el7agat de:" -> "في هذا البث الشبكي، سنقوم بما يلي"` and `"elkoshan sahlat el3omlat de" -> "قام الكوشان بصهر هذه العملات"`.
- **Misaligned / shifted sentences & trailing paragraphs:** E.g., `"fe ketabo 'ana mawalt hitler'..." -> "مذكرة حكومية اترفع عنها السرية مؤخراً..."` (63 edits) and trailing unmatched sentences when line/sentence counts disagree.
- **Unicode / structural corruption:** 11 empty sources, 1 empty target, 47 U+FFFD replacement chars, 4,632 distinct source chars / 5,280 target chars (including CJK, Cyrillic, Greek, Hebrew, Kannada, emoji, HTML/wiki pipes, SEO spam).

### Bottleneck 3 — Word-Independent Modeling vs. Sentence Context
- In `research/char_transducer.py`, translating words in isolation (199K params, no sentence self-attention) caused **1,291 / 8,732 edits (14.8%) to be whitespace/clitic errors** (e.g., splitting `w` / `el-` / `be-` / `le-` / `fe-`, where `"-"` occurs **12.44M times** in raw Franco sources!), plus inability to resolve contextual homographs (`men` = من/مين, `el gam3a` = الجامعة/الجمعة, gender agreement, hamza forms).

### Bottleneck 4 — Extreme Under-Sampling & Small Capacity in Track 2
- Track 2 trained locally on only **48,105 segments (4% of documents)**, and even its Kaggle default (`doc_cap=2`) discarded >80% of segments in multiline documents (median ~15 segments/document). By contrast, Track 1 trained a 27.6M sentence-level Transformer on 899,963 segments and immediately hit 4.75% CER on `franco` and 3.87% CER on `mixed`.

### Bottleneck 5 — Unreliable Evaluation Comparisons & Split Hygiene
- Track 1 used label-dependent quality filtering on `val_gold`/`test_gold`, leaked evaluation target fingerprints into training exclusion, and inflated `en` to 25%.
- Track 2 fixed leakage via source-only document selection, but only kept **24 validation documents** (very high variance: 2 noisy docs out of 24 contributed 47.2% of all edits!). A larger frozen development split (e.g., 120–200 held-out documents AND a paired clean-reference diagnostic slice alongside verbatim raw evaluation) gives far tighter variance and clearer model selection while keeping held-out references strictly unmodified.

### Bottleneck 6 — Training & Architectural Efficiency Gaps
- Neither Track 1 nor Track 2 implemented:
  - A **BiLSTM + Attention** baseline for fair recurrent-vs-Transformer comparison (Track 2 only had an un-trained `bigru` sketch).
  - Modern Transformer upgrades proven on character-level seq2seq: **Pre-Norm + SwiGLU + RoPE (or relative bias) + Auxiliary CTC encoder alignment loss + Learnable soft diagonal cross-attention bias + Top-K checkpoint averaging (SWA) + N-best phonetic-consistency reranking**.
  - A strict **run-cleaning-once** architecture exporting a persistent, fingerprinted Parquet dataset reused identically across all model notebooks.

---

## 3. Summary of Verified Historical Benchmarks

### Track 1 — Legacy v1 Curated Segmented Splits (1,200 Val / 1,200 Internal Test; 25% `en`)
| Model | Train Rows | Val CER (All) | Val `franco` (540) | Val `mixed` (300) | Val `en` (300) | Test CER (All) | Test `franco` (544) | Test `mixed` (302) | Test `en` (293) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Statistical Transducer (`sequence_full_strong`) | 899,963 | 21.07% | — | — | — | 13.89% | — | — | — |
| Hybrid Seq2Seq Transformer (`best_transformer.pt.gz`, 27.6M) | 899,963 | **17.67%** | **4.88%** | **6.01%** | 55.98% | **11.92%** | **4.75%** | **3.87%** | 45.94% |

### Track 2 — Frozen 24-Document Verbatim Panel (4% Training Sample, CPU)
| Model | View / Rows | Params | Val CER (24 docs) | Val WER | 17 EN Probes CER | Internal Test CER (24 docs) |
|---|---|---:|---:|---:|---:|---:|
| Statistical Transducer (Unrefined) | Original (57,423) | — | 18.90% | 44.31% | 32.94% | — |
| Statistical Transducer (Refined) | Original (57,423) | — | 17.79% | 43.01% | 28.60% | — |
| Statistical Transducer (Refined) | Balanced (48,105) | — | 18.02% | 43.27% | 27.61% | — |
| Statistical Transducer (Refined, `--no-repair`) | Gold (40,250) | — | 17.72% | 43.19% | 27.61% | **14.45%** |
| Character Emission Transformer (Pure, ep 12) | Balanced (48,105) | 199,245 | 18.40% | 50.87% | — | — |
| Character Emission Transformer (+ Lookup, ep 12) | Balanced (48,105) | 199,245 | **16.50%** | **42.15%** | **19.13%** | — |
| Autoregressive `character_control` (CPU pilot, 3 ep) | Balanced (4,096) | 246,631 | 131.49% | — | — | — |
| Autoregressive `alignment_pilot` (CPU pilot, 3 ep) | Balanced (4,096) | 265,575 | 79.05% | — | — | — |

---

## 4. Strategic Redesign Decisions

Based on the evidence above, our redesigned project (`Franco_Arabic_Project/`) implements:
1. **Run-Once Multi-Stage Data Curation (`00_Advanced_Data_Cleaning.ipynb`)**:
   - Processes **100% of `dataset.csv`** (all 542,947 documents) with leakage-safe document hashing FIRST, alignment-aware DP paragraph/sentence segmentation, authentic target numeral/punctuation preservation (stopping the `0-9 -> ٠-٩` and punctuation corruption), 8-signal phonetic + bidirectional + 3-fold OOF verification, expanded word/sentence semantic-translation rejection, conservative audited lexical repair, conflict resolution, and Gold/Silver/Bronze tiering.
2. **Three Core Retained Neural Architectures + Optimized Final Winner**:
   - **Notebook 01 (`bilstm_attention`)**: Character-level BiLSTM + Luong/Bahdanau Attention baseline with input feeding and beam search.
   - **Notebook 02 (`char_transformer`)**: Primary optimized Pure Character-Level Pre-Norm SwiGLU/GELU Transformer with RoPE, optional auxiliary CTC alignment loss, learnable soft diagonal cross-attention bias, and KV-cached beam search.
   - **Notebook 03 (`hybrid_cnn_transformer`)**: Character-first Hybrid Multi-Scale Conv1D (kernels 2/3/4/5) + Explicit Phonetic Character-Type & Word-Boundary Embeddings + optional open-vocabulary Character-to-Word Context Pooling + Transformer.
   - **Notebook 04 (`best_optimized`)**: Automatically trains/fine-tunes the validation-selected winner with data-driven Franco spelling augmentation, confidence-weighted loss, Stage-2 Gold fine-tuning, Top-K checkpoint averaging, and validation-tuned N-best phonetic-consistency beam reranking (plus optional ensemble decoding).
   - **Notebook 05 (`comparison_and_ranking`)**: Fingerprint-verified leaderboard, ablation analysis, side-by-side predictions, publication charts, and automatic generation of the 34-chapter `Franco_Arabic_Complete_Project_Report.pdf`.
3. **Zero External Data Compliance**: Every vocabulary, verifier, augmentation table, and neural weight is learned strictly from `dataset.csv` training splits only, fully compliant with Cairo University's zero-external-data policy.
