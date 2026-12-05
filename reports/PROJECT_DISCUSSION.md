# Project Discussion & Academic Defense Guide (`PROJECT_DISCUSSION.md`)

This guide prepares every team member to explain, justify, and defend every engineering, mathematical, and experimental decision in our Franco-to-Arabic Phonetic Transliteration system during the Cairo University NLP project discussion.

---

## 1. Core Story of the Project (2-Minute Pitch)

1. **Objective:** Convert Egyptian Arabizi (Franco: Latin letters + Arabizi numerals like `2, 3, 5, 6, 7, 8, 9`) and mixed Franco-English text into **Egyptian Arabic script** with **Corpus CER < 6%** (stretch < 4%), using **zero external datasets or pretrained models** (strictly `dataset.csv`, 542,947 records).
2. **Transliteration, NOT Translation:** Every English loanword must be spelled phonetically (`computer -> كمبيوتر`, `meeting -> ميتينج`, `good morning -> جود مورنينج`, `hat el book -> هات البوك`), and Egyptian dialect must be preserved (`عايز، مش، ده، عشان` — never converted to MSA `أريد، ليس، هذا، لأن`).
3. **Why Earlier Approaches Struggled (Our Forensic Breakthrough):**
   - Raw targets in `dataset.csv` use **91.7% Western digits (`0-9`)** and keep standard punctuation (`. : ( ) - ! "`), yet previous pipelines forced `0-9 -> ٠-٩` and stripped punctuation—creating massive self-inflicted CER errors.
   - Raw documents contain severe noise: over 5M stray Arabic characters inside the Franco column (`el-fترات`), garbled synthetic Arabizi (`t5'6ee3`, `7'6a'6'6`), semantic English translations (`share this post -> شارك هذا المنشور`), MSA paraphrases, and shifted multiline paragraphs.
   - Track 1's 27.6M sentence-level Transformer ALREADY hit **4.75% test CER on `franco`** and **3.87% on `mixed`**, proving full sentence-level Transformers easily beat 6% once data noise and evaluation bugs are fixed! Meanwhile Track 2 fell back to a 199K word-independent encoder on 4% of the data, suffering 14.8% whitespace/clitic edits from missing sentence context.
4. **Our Two-Pillar Solution:**
   - **Pillar 1 (Run-Once 8-Signal Data Cleaning — Notebook 00):** Leakage-safe source-only document splits, DP multiline alignment, lossless orthography-preserving normalization, 8-signal bidirectional + 3-fold OOF phonetic scoring, 400+ word/sentence semantic-translation rejection, conservative consensus repair, and Gold/Silver/Bronze tiers exported once with SHA-256 fingerprints.
   - **Pillar 2 (Three Retained Character-Level Architectures + Final Optimization — Notebooks 01–04):** BiLSTM+Attention baseline, Pre-Norm SwiGLU RoPE Character Transformer with auxiliary CTC and soft diagonal cross-attention bias, and Hybrid Multi-Scale CNN + Phonetic Features + Open-Vocabulary Word Pooling Transformer, followed by data-driven Franco augmentation, Stage-2 Gold fine-tuning, Top-K checkpoint averaging (SWA), and dialect-preserving phonetic N-best beam reranking.

---

## 2. Deep-Dive Technical Explanations (Know These Cold)

### Why Character-Level Modeling Beats Word-Level Modeling for Franco
- In `dataset.csv`, there are **11.07 million distinct Franco word types** vs. **3.72 million Arabic word types** (a 3× lexical explosion!).
- Why? Franco has no standardized spelling: `"عايز"` can be written `3ayz, 3ayez, 3aiz, 3aiez, 3ayiz, ayz...`; `"دلوقتي"` as `delwa2ty, dlwa2ty, dlw2ty, delw2ti...`.
- A fixed word vocabulary (e.g., 40,000 words) maps rare/unseen spelling variants to `<unk>`, completely destroying generalization.
- A character-level vocabulary has only **~120 tokens**, **0% OOV rate**, compact embedding tables, and directly learns grapheme-to-phoneme mapping rules (`sh -> ش`, `3 -> ع`, `7 -> ح`, `el- -> ال`) that generalize immediately to brand-new words.
- Where word-level context *does* help (resolving ambiguous words like `el gam3a` = الجامعة vs الجمعة), **sentence-level Transformer self-attention** and our **open-vocabulary Character-to-Word Pooling** capture whole-word and whole-sentence meaning WITHOUT any fixed word vocabulary!

### How the 8-Signal Phonetic Cleaning Algorithm Works
1. **Structural & Script Audit:** Rejects empty/overlong pairs, U+FFFD, mixed Arabic characters inside Franco source, garbled LLM Arabizi (`7'6a'6'6`), URLs/HTML/wiki pipes, academic citations, and cross-script numeric value mismatches (`1995` matches both `1995` and `١٩٩٥`, never `2020`).
2. **Consonant-Skeleton Similarity + Head/Tail Boundary Check ($O(L)$):** Projects Franco+English digraphs (`sh/ch->X`, `kh/7'->5`, `gh/3'->8`, `ph->f`, `tion->Xn`, silent `gh/kn/wr/wh`) and Arabic consonants into a shared skeleton (testing both `2->∅` and `2->k/q`). Checks the first and last 14 consonants separately to catch truncated or extra trailing sentences.
3. **Weighted Many-to-Many Character-Unit DP (`phonetic_word_cost`):** Aligns Franco phonetic units (`3', 7', sh, kh, gh, th, ee, oo...`) to Arabic characters where valid phonetic priors cost `0.02`, skipping optional Franco vowels/repeated letters costs `0.20`, inserting weak Arabic vowels (`ا و ي ة`) costs `0.25`, and phonetic mismatches cost `1.35`.
4. **Banded Monotonic Word Alignment (`align_words`):** 2D DP allowing `1:1`, `2:1` (`w el -> وال`), `1:2` (`laptop -> لاب توب`), `2:2` (`fel bet -> في البيت`), and skips (`1:0`/`0:1`). Flags consecutive severe word mismatches (`local_consecutive_mismatch`).
5. **Bidirectional Reverse Arabic-to-Franco 3-Gram Cosine Similarity:** Maps Arabic characters back to canonical Franco phonemes and compares character 3-gram cosine similarity against the source.
6. **3-Fold Out-of-Fold Cross-Fitted Verifier:** Splits training documents into 3 document-grouped folds. Each fold learns contextual character-unit emissions, word votes, Arabic character trigrams, and robust median/MAD log length-ratio statistics ONLY from clean non-conflicting documents in the other 2 folds—zero overfitting!
7. **Semantic Translation Detector:** Uses a 400+ unambiguous English watchlist (strictly excluding Egyptian Franco homographs like `hat/هات`, `been/بين`, `can/كان`, `did/ضد`), explicit false-cognate pairs (`computer->حاسوب`, `share->شارك`, `good->جيد`), and clitic-aware stem stripping (`el-book -> الكتاب`).
8. **Conservative Multi-Signal Repair:** Only repairs a single discrepant word when OOF lexical consensus has $\ge 5$ observations at $\ge 96\%$ majority, matches the OOF grapheme predictor, has phonetic cost $\le 0.19$ (vs $>0.49$ original), and rescored sentence achieves $\ge 0.82$ score and $\ge 90\%$ coverage.

### How Each Retained Neural Architecture Works

#### Model 1: BiLSTM + Bahdanau Attention (`src/models/bilstm.py`)
- **Encoder:** Character embeddings (`d=256`) → 2-layer Bidirectional LSTM (`hidden=512`, i.e., 256 forward + 256 backward) packed to exact non-pad lengths. Captures left and right character context sequentially.
- **Attention:** At decoder step $t$, Bahdanau additive attention scores every encoder position $j$:
  $$e_{t,j} = v^\top \tanh(W_q h_t^{\text{dec}} + W_k h_j^{\text{enc}}), \qquad \alpha_{t,j} = \text{softmax}_j(e_{t,j}), \qquad c_t = \sum_j \alpha_{t,j} h_j^{\text{enc}}$$
- **Input Feeding Decoder:** Concatenates the previous attentional output $\tilde{h}_{t-1}$ with the current target embedding $e(y_t)$ as input to the 2-layer LSTM decoder so the decoder explicitly remembers where it attended at the previous character!

#### Model 2: Character-Level Transformer (`src/models/transformer.py`)
- **Pre-Norm (RMSNorm):** Normalizes inputs *before* attention and FFN sublayers for smooth gradient flow without warmup instability.
- **Multi-Head Self-Attention + RoPE:** Rotates query and key vectors by position-dependent angles so dot products depend directly on relative character distance $(i - j)$, improving generalization across varying word/sentence lengths.
- **SwiGLU Feed-Forward:** $\text{SwiGLU}(x) = (\text{SiLU}(x W_{\text{gate}}) \odot x W_{\text{up}}) W_{\text{down}}$ — empirically stronger representational capacity per parameter than ReLU/GELU.
- **Learnable Soft Diagonal Cross-Attention Bias:** Adds $-\text{softplus}(\alpha_h) \min(8, \frac{(j - 1.15 i)^2}{2\sigma^2})$ to cross-attention logits per head. Alignment heads keep $\alpha_h > 0$ for crisp left-to-right phonetic tracking; global context heads can learn $\alpha_h \to 0$.
- **Auxiliary Encoder CTC Loss (`ctc_weight=0.10`):** Supervises the encoder directly to align monotonically with target Arabic characters during training, while adding **zero parameters and zero latency at inference**.
- **KV-Cached Incremental Decoding:** Caches decoder self-attention $(K, V)$ prefixes and pre-projects cross-attention $(K, V)$ once, cutting autoregressive decoding complexity from $O(T^3)$ to $O(T^2)$.

#### Model 3: Hybrid Multi-Scale CNN + Phonetic Features + Transformer (`src/models/hybrid.py`)
- **Phonetic Character-Type Embedding (9 classes):** Immediately tells the network whether a character is an Arabizi consonant digit (`2,3,5,6,7,8,9`), numeric digit (`0,1,4`), Latin vowel, consonant, clitic hyphen/apostrophe, or whitespace.
- **Word-Boundary Embedding (5 classes):** Marks single-char, word-start, word-middle, word-end, and non-word positions so prefix/suffix rules (`el-`, `-een`, `-at`, final `a -> ة/ا`) are learned effortlessly.
- **Multi-Scale Parallel Conv1D Bank (`k=2,3,4,5`) + Gated Fusion:** Extracts 2-gram (`sh, kh, 3'`), 3-gram (`el-, eed, ing`), 4-gram (`tion, shwa`), and 5-gram phonetic patterns in parallel and merges them via sigmoid gating: $x + \sigma(W_g x) \odot W_o\,\text{GELU}(\text{Concat}(\text{Conv}_k(x)))$.
- **Open-Vocabulary Character-to-Word Pooling:** Averages character features within each whitespace word and fuses them back with a learned gate—giving whole-word contextual awareness with **zero fixed vocabulary and zero OOV**.

### How Evaluation, Leakage Prevention, and Fair Comparisons Work
- **Corpus CER:** $\text{CER} = \frac{\sum_i \text{EditDist}_{\text{char}}(r_i, \hat{y}_i)}{\sum_i |r_i|}$. Exact raw Unicode code points.
- **Corpus WER:** $\text{WER} = \frac{\sum_i \text{EditDist}_{\text{word}}(r_i.\text{split}(), \hat{y}_i.\text{split}())}{\sum_i |r_i.\text{split}()|}$.
- **Leakage Prevention:** Document-grouped source-only splitting BEFORE cleaning + multi-signature exclusion + independent post-export zero-overlap check + training-only tokenizers/verifiers/augmenters.
- **Fair Comparison:** Every experiment logs `dataset_fingerprint` and `split_fingerprint` (SHA-256). `compare_models.py` refuses to rank incompatible experiments together and flags them automatically. Model selection uses validation CER ONLY; held-out test CER is reported separately once finalized.

---

## 3. High-Probability Professor Questions & Model Answers

1. **Q: Why didn't you use a pretrained multilingual model like mBART, NLLB, ByT5, or AraT5?**
   - *A:* The Cairo University project specification (`NLP-Project-F26.pdf`) explicitly forbids any external dataset or pretrained model ("results in a ZERO grade"). Every single weight, tokenizer, verifier, and augmentation table in our system is learned strictly from scratch on the supplied `dataset.csv` training split.

2. **Q: Your friends got ~6% CER with Transformers and data cleaning. Why did your workspace's previous models get 16.5%–17.7%?**
   - *A:* Two completely different reasons across the two prior tracks. Track 1's 27.6M Transformer actually achieved **4.75% test CER on `franco`** and **3.87% on `mixed`**, but its overall score was distorted to 17.67% val / 11.92% test because v1 artificially set 25% of validation to noisy semantic-translated pure English and corrupted digits (`0-9 -> ٠-٩`) and punctuation. Track 2 fixed split hygiene, but only trained a tiny 199K word-independent encoder on 4% of the data on CPU, losing all sentence context and causing 14.8% whitespace edits. Fixing both—full-scale 8-signal cleaning + authentic digit/punctuation preservation + full sentence-level character Transformers—directly closes that gap.

3. **Q: Why shouldn't you merge `ه/ة`, `ي/ى`, or hamza forms (`أ/إ/آ/ا`) during normalization?**
   - *A:* Because competition CER is evaluated against exact reference Arabic code points! Merging `ة -> ه` or stripping hamzas during training would teach the model to ALWAYS output `ه` and `ا`, guaranteeing a permanent substitution error on every `ة`, `أ`, `إ`, and `ي` in the hidden test set.

4. **Q: How do you distinguish the number `3` (three) from the Arabizi phoneme `3` (`ع`)?**
   - *A:* At both data-cleaning time and model time! In cleaning, `SRC_NUM_RX` distinguishes standalone/prefixed numbers (`1995`, `30`, `sa3a 3`) from Arabizi digits embedded inside Latin words (`3ayez`, `ba3d`, `el-gam3a`). In the neural models, sentence-level self-attention and Multi-Scale Conv1D immediately see surrounding characters (spaces/digits vs. Latin letters) and learn when `3` maps to `3` vs. `ع`.

5. **Q: Why did you include an auxiliary CTC loss on a Transformer encoder-decoder?**
   - *A:* Standard seq2seq cross-attention has no built-in monotonicity prior and can occasionally skip words or loop endlessly on long Franco passages. Adding a lightweight linear CTC head on encoder states (`ctc_weight=0.10`) forces monotonic phonetic alignment between Latin characters and Arabic characters during training, and is completely discarded at inference (zero extra latency or memory).

6. **Q: Why did you use RoPE AND Sinusoidal Positional Encoding in the Transformer?**
   - *A:* RoPE injects relative position directly into self-attention ($Q, K$ dot products), which excels at length generalization. However, cross-attention compares decoder queries to encoder keys across different sequence lengths (Arabic is ~0.83× the length of Franco), where RoPE alone does not align absolute positions—so keeping Sinusoidal PE on embeddings plus our learnable Soft Diagonal Cross-Attention Bias anchors cross-attention cleanly.

7. **Q: How do you prevent your data cleaning from being too aggressive and hurting generalization on rare spellings?**
   - *A:* Instead of binary accept/reject, we assign continuous composite quality scores and create tiers (`basic`, `gold`, `silver`, `bronze`), plus we preserve attested high-confidence spelling variants during conflict resolution. We then explicitly ablate `basic` vs `gold_silver` vs `gold` and support Stage-1 broad training (`gold_silver` + data-driven Franco spelling augmentation) followed by Stage-2 `gold` fine-tuning—getting both broad rare-word coverage AND Gold orthographic sharpness.

8. **Q: Why did you choose data-driven Franco augmentation instead of random character noise?**
   - *A:* Random character insertions/deletions create unrealistic gibberish that contradicts the Arabic target (e.g., turning `3ayz` into `3ayk` changes the sound!). Instead, `FrancoAugmenter` mines real same-consonant spelling variants directly from high-confidence training pairs (`3ayz <-> 3ayez <-> 3aiz`), applies phonetically equivalent Arabizi swaps (`kh <-> 5`, `gh <-> 3'`), and jitters clitic hyphens (`el-gam3a <-> el gam3a`) and capitalization—strictly preserving the exact Arabic target.

9. **Q: Why not use an external Arabic language model during beam search reranking?**
   - *A:* External models violate the zero-external-data rule, and even an internal Arabic LM biased toward frequent words can rewrite dialectal Egyptian words or phonetic English loanwords (`ميتينج -> اجتماع`, `بوك -> كتاب`). Our N-best reranker instead combines neural log-probability with a dialect-neutral **bidirectional phonetic consistency score** and an explicit **semantic-translation penalty**, tuned strictly on validation.

10. **Q: What happens if a Kaggle GPU session times out after 9 hours?**
    - *A:* Every 500 optimizer steps and every epoch boundary, `latest_checkpoint.pt` atomically saves model weights, EMA weights, optimizer, LR scheduler, AMP GradScaler, epoch, batch cursor, global step, best CER, early stopping counter, per-rank CPU/CUDA/NumPy/Python RNG states, tokenizer, and dataset fingerprints. Saving the notebook output and pointing `RESUME_FROM_DIR` to it in the next session resumes seamlessly without losing progress.

11. **Q: How did you guarantee that the BiLSTM, Character Transformer, and Hybrid CNN+Transformer were compared fairly?**
    - *A:* All models consume the exact same run-once cleaned dataset verified by `dataset_fingerprint.json` and `split_manifest.json`, use identical corpus CER/WER implementations, identical verbatim validation documents, and comparable training schedules. `compare_models.py` automatically flags and excludes any experiment whose fingerprint does not match.

12. **Q: When should you choose the Pure Character Transformer over the Hybrid CNN+Transformer (or vice versa)?**
    - *A:* Strictly based on validation CER and efficiency trade-offs! If the Hybrid CNN+Transformer achieves measurably lower validation CER (especially on unseen words, digraphs, and Arabizi digits), we select it; if the Pure Character Transformer matches or beats it with fewer parameters and faster throughput, we select the simpler Pure Transformer. If both are strong and make complementary errors, our `predict.py` also supports step-level log-probability ensembling across them.
