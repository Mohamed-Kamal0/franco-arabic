# Advanced Data Cleaning & Curation Report

**Pipeline Entrypoints:** `00_Advanced_Data_Cleaning.ipynb` and `code/preprocess.py` (`src/data/cleaning.py`)  
**Export Target (Run Once):** `/kaggle/working/cleaned_dataset/` → Kaggle dataset **`franco-arabic-cleaned-v1`**

---

## 1. Raw Corpus Forensic Audit (`dataset.csv`)

Verified directly from the full 542,947-record scan (`raw_profile.json`) and 60,354-segment character audit (`Data_Cleaning_Report.json`):

| Corpus Metric | Measured Value | Engineering Implication |
|---|---:|---|
| Total raw records (`ID,Franco,Egyptian`) | **542,947** (3.03 GiB) | Multiline passages; requires streaming + DP segmentation |
| Median source / target length | **1,993 / 1,662 chars** | Each raw row contains ~10–20 sentences |
| Target-to-source length ratio (p10 / p50 / p90) | **0.782 / 0.826 / 0.959** | Guides expected diagonal ratio (~1.15 src chars/tgt char) |
| Distinct source / target character types | **4,632 / 5,280** | Severe script contamination (CJK, Greek, Hebrew, Cyrillic, emoji) |
| Distinct source / target whitespace word types | **11,071,987 / 3,715,125** | 3× word sparsity in Franco → justifies character-level modeling |
| Missing source / target fields | **11 / 1** | Structural drop |
| U+FFFD replacement-char documents | **47** | Corrupted encoding drop |
| Raw source stray Arabic letters (e.g., `ا`, `ل`, `ي`) | **5.06M / 3.70M / 2.94M** | Mixed Arabic-in-Franco contamination (`el-fترات`, `el-seلوك`) |
| Raw source hyphens `"-"` | **12,442,002** | Clitic hyphenation (`el-`, `be-`, `we-`, `fe-`, `le-`) is pervasive |
| Raw target digits: Western `0-9` vs Arabic-Indic `٠-٩` | **117,983 (91.7%) vs 10,662 (8.3%)** | **CRITICAL FIX:** Never force `0-9 -> ٠-٩`! |
| Raw target punctuation (`.`, `،`, `"`, `-`, `:`, `(`, `)`, `؟`) | **159,599 / 154,693 / 29,579 / 24,898 ...** | **CRITICAL FIX:** Never strip authentic punctuation! |

---

## 2. Why Earlier Cleaning Pipelines Were Insufficient

1. **Legacy v1 (`best_model/pipeline_src/preprocess.py` v1):** Did not filter semantic English translations (`"share this post" -> "شارك هذا المنشور"`), shifted paragraphs, or MSA paraphrases; `guard()` deleted `. : ( ) - ! "` and force-mapped all Western digits `0-9 -> ٠-٩`; evaluation panels used label-dependent filtering and inflated `en` to 25%.
2. **Research 4% Audit (`research/clean.py`):** Improved split hygiene and added 3-fold OOF scoring, but only processed **4% of documents** locally (48,105 segments), dropped all segments when parallel line counts differed by even one line, rejected legitimate alternative phonetic spellings on conflicts, and still suffered `0-9 -> ٠-٩` conversion inside its statistical/character-emission decoders.

---

## 3. Our Redesigned 6-Stage Evidence-Driven Pipeline

### Stage 1 — Zero-Leakage Source-Only Splitting (Before Any Label Inspection)
- Every raw document is hashed using deterministic 64-bit `blake2b` over its normalized, casefolded, non-word-stripped `Franco` text (`source_doc_key`).
- Bottom-$k$ distinct document hashes freeze `val.parquet` (120 whole documents) and `test.parquet` (120 whole documents) with **verbatim unmodified references** (or use official validation/test CSVs when attached).
- Exact, consonant-family, and 1-word-deletion source signatures from `val.parquet`, `test.parquet`, and all 32 diagnostic probes (`src/data/probes.py`) are excluded from training. An independent post-export audit asserts **strictly 0 overlaps** across all splits.

### Stage 2 — Alignment-Aware Multiline & Sentence Segmentation
- Multiline documents split line-by-line when non-empty parallel line counts match.
- When line counts or sentence counts slightly disagree (e.g., one extra trailing or merged line), **`_dp_align_unit_lists`** runs banded dynamic programming using consonant-skeleton similarity to recover genuinely aligned pairs and drop shifted/extra lines instead of discarding the document or pairing shifted sentences!

### Stage 3 — Lossless, Orthography-Preserving Normalization
- **Applied:** Unicode NFKC, zero-width/bidi removal (`\u200b-\u200f`, `\u202a-\u202e`, `\ufeff`, `\u00ad`), smart quote/dash standardization, tatweel (`ـ`) removal, Persian/Urdu letter normalization (`ک→ك`, `ی→ي`, `ہ/ھ→ه`, `ے→ي`, `ۀ→ة`, `ٱ→ا`), tanween-alef ordering (`\u064b\u0627 → \u0627\u064b`), sporadic short-vowel harakaat cleanup (preserving tanween fath `ً`), and capping extreme source character elongations (`sooooo -> soo`).
- **Explicitly Preserved:** `ه` vs `ة`, `ي` vs `ى`, all hamza forms (`أ إ آ ا ؤ ئ ء`), meaningful Arabizi digits (`2, 3, 5, 6, 7, 8, 9`), authentic Western/Arabic-Indic target numerals, and standard punctuation.
- **Structural Rejections:** Arabic characters inside Franco source (`arabic_contamination_in_source`), garbled LLM Arabizi (`t5'6ee3`, `7'6a'6'6`), URLs/emails/HTML/wiki pipes, academic citations, SEO spam, U+FFFD, cross-script numeric value mismatches, and extreme length-ratio outliers.

### Stage 4 — 8-Signal Multi-Algorithm Phonetic Alignment & Semantic Filter
For every structurally eligible training segment, we compute 8 independent evidence signals (fitted 3-fold out-of-fold on non-conflicting independent training documents):
1. **Consonant-Skeleton Similarity + Head/Tail Boundary Check ($s_{\text{skel}}$)** — handles dual `2→∅` and `2→k/q`, English silent clusters (`gh/kn/wr/wh/ps`), and catches truncated/extra tails.
2. **Weighted Many-to-Many Character-Unit DP Cost ($s_{\text{rule}}$)** — aligns multi-char Franco units (`3'`, `7'`, `sh`, `kh`, `gh`, `th`, `dh`, `ch`, `ph`, `ee`, `oo`, `aa`, `ou`, `ay`) with low optional-vowel skip cost (`0.20`) and weak-Arabic insertion cost (`0.25`).
3. **Banded Monotonic Word Alignment Coverage ($s_{\text{cov}}$)** — supports `1:1`, `2:1` (`w el ↔ وال`), `1:2` (`laptop ↔ لاب توب`), `2:2` (`fel bet ↔ في البيت`), and gaps (`1:0`/`0:1`); detects consecutive severe mismatches (`local_consecutive_mismatch`).
4. **Bidirectional Reverse Arabic-to-Franco 3-Gram Cosine Similarity ($s_{\text{rev}}$)** — projects Arabic back to canonical Franco phonemes for independent bidirectional consistency.
5. **3-Fold Out-of-Fold Contextual Grapheme-Emission Agreement ($s_{\text{oof}}$)**.
6. **Out-of-Fold Arabic Character Trigram Plausibility ($s_{\text{ngram}}$)**.
7. **Bucketed Median/MAD Log Length-Ratio Z-Score ($z$)**.
8. **Word & Sentence Semantic Translation Detector** — 400+ unambiguous English watchwords (carefully excluding Egyptian Franco homographs such as `hat/هات`, `been/بين`, `can/كان`, `did/ضد`), explicit false-cognate pairs (`computer→حاسوب`, `meeting→اجتماع`, `good→جيد`, `share→شارك`, `book→كتاب`), and clitic-aware stem stripping (`el-book ↔ الكتاب`).

Composite quality score:
$$S = 0.36 s_{\text{rule}} + 0.18 s_{\text{cov}} + 0.16 s_{\text{rev}} + 0.15 s_{\text{oof}} + 0.10 s_{\text{skel}} + 0.05 s_{\text{ngram}} - 0.025 \min(5, \max(0, z - 3))$$
with hard caps for semantic violations ($S \le 0.40$) and consecutive local mismatches ($S \le 0.54$).

### Stage 5 — Conservative Multi-Signal Repair & Smart Conflict Resolution
- **Lexical Repair:** Repairs a single misaligned word ONLY when OOF lexical consensus has $\ge 5$ votes with $\ge 96\%$ majority, matches the OOF grapheme predictor, has phonetic cost $\le 0.19$ (vs $>0.49$ original), and rescored full sentence achieves $S \ge 0.82$ and coverage $\ge 0.90$. Every edit is logged in `corrected_samples.parquet`.
- **Conflict Resolution:** When identical normalized sources have conflicting targets, clear consensus winners ($\ge 85\%$ vote share, $S \ge 0.85$ vs noisy alternatives $<0.65$) are resolved cleanly; attested high-confidence phonetic variants ($S \ge 0.85$) are preserved rather than blindly discarded; ambiguous low-confidence conflicts are rejected.

### Stage 6 — Quality Tiers & Run-Once Export
| File in `/kaggle/working/cleaned_dataset/` | Definition | Role |
|---|---|---|
| `train_basic.parquet` | Structurally valid + exact dedup only | Basic-cleaning ablation control |
| `train.parquet` | **Gold + Silver** ($S \ge 0.72$, zero semantic/local flags) | Recommended primary training dataset |
| `train_gold.parquet` | **Gold** ($S \ge 0.88$) | Gold-only training & Stage-2 fine-tuning |
| `train_silver.parquet` | **Silver** ($0.72 \le S < 0.88$) | Tier inspection & threshold ablations |
| `train_bronze.parquet` | **Bronze** ($0.55 \le S < 0.72$) | Optional confidence-weighted broad pretraining |
| `val.parquet` / `test.parquet` | Frozen verbatim held-out documents | Unchanged evaluation panels |
| `corrected_samples.parquet` / `rejected_samples.parquet` | Full before/after & rejection audit trails | Reproducibility & manual inspection |
| `dataset_fingerprint.json` / `split_manifest.json` | SHA-256 cryptographic locks | Guarantees fair cross-model comparisons |

---

## 4. Reference Audit Baseline vs. Full Kaggle Execution

- **Previous 4% Workspace Audit (Measured Locally):** 21,656 sampled docs → 60,354 audited segments → 48,105 Balanced (79.70%), 40,495 Gold (67.10%), 690 lexical repairs, 9,996 removed, 2,253 quarantined.
- **New 100% Full-Corpus Cleaning (`00_Advanced_Data_Cleaning.ipynb`):** Pending Kaggle execution on all 542,947 documents (~1.5M–2.5M expected Gold+Silver segments). Running Notebook 00 automatically exports `cleaning_report.json`, `cleaning_statistics.csv`, and cleaning charts consumed by Notebook 05 and `generate_report.py`.
