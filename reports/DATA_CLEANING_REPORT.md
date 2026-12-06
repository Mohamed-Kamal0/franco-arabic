# Data cleaning and evaluation panels

The local pilot processed 880 training documents and retained 5,271 Gold and 6,190 Silver training segments. Validation retained 1,534 of 2,240 candidate segments across 114 of 120 documents. Test retained 1,556 of 2,195 segments across 115 of 120 documents. Notebook 00 normalizes labeled evaluation segments and applies the frozen training verifier and Silver threshold. Retained segments are joined within their original document ID. Unlabeled test inputs receive source normalization.

## Six phases in Notebook 00

1. Index source documents and identify the split membership.
2. Reserve the validation and test documents (2a), then audit and segment the training documents (2b).
3. Fit phonetic verifiers on separate folds of the training data.
4. Score staged training segments for phonetic alignment and label quality. This phase supports shard checkpoints.
5. Resolve training duplicates and conflicting labels, assign quality tiers and export training Parquets.
6. Clean and export the evaluation panels, verify training/held-out overlap checks, and write counts, fingerprints and manifests. Labeled panels use the frozen training verifiers. Unlabeled test inputs keep their IDs.

## How the score is built

1. Reserve supplied evaluation documents or choose deterministic source groups before estimating statistics. Protect normalized document and segment signatures, including the implemented near-duplicate signatures. Audit cross-split overlap again after export.
2. Align document spans monotonically using length and phonetic evidence. Training normalization handles Unicode, erratic elongations and selected diacritics. Protect meaningful punctuation, standalone numbers and loanword letters. Stage exceptions keep document IDs and reasons.
3. Find independent seeds across document folds. Each of three verifiers sees seed evidence from the other folds. Word-level DP allows gaps, splits and joins. Within a word, a digraph can act as one unit, absent vowels can have low cost, and a unit can emit an Arabic substring. Count local-context and unit emissions on aligned training material. Global frozen counts are available to downstream models.
4. The scalar score uses 0.36 × rule alignment, 0.18 × coverage, 0.16 × reverse similarity, 0.15 × other-fold support, 0.10 × consonant skeleton agreement and 0.05 × n-gram support. Length outliers and alignment gaps incur penalties. Localized mismatches, semantic substitutions and poor boundaries cap confidence. Strong consistent local alignment can override a misleading skeleton. Scores rank evidence and have no human-calibrated probability interpretation.
5. Apply thresholds of 0.88 for Gold, 0.72 for Silver and 0.55 for Bronze along with hard structural, semantic and duplicate rules. Keep raw targets alongside training transformations. All training variants use the same cleaned references. Downstream models reuse the frozen artifacts.

The most frequent revised rejection reasons were markup or corruption (1,006), invalid target script (672), Arabic contamination in the source (597), phonetic skeleton disagreement (204), excess length (188), boundary mismatch (187), and local disagreement (168). Another 130 had a numerical mismatch and 34 triggered the explicit semantic translation detector. These are assigned reasons, and several conditions may apply to the same row.

## What direct inspection changed

Eight rows per stratum were sampled from the diagnostic build with seed 27042 reset for each stratum. The 40 complete training examples and source IDs are preserved in [the stratified review](../results/local_pilot/training_tier_audit.csv). This is a single-reviewer diagnostic. It is too small to estimate corpus-wide precision or inter-annotator agreement.

| Stratum | Observed examples | Consequence |
|---|---|---|
| Gold | 109445 maps `tahleel el-monafasa` to «تحليل المنافسة». In 150899 the source itself uses formal Arabic vocabulary. | Preserve the words actually spoken, including formal words already present in the source. |
| Silver | 99248 expands a pronoun to «الناس». 527561 changes a clause, while 505954 includes a plausible named entity. | Some fluent paraphrases pass the scorer. Automatically dropping all rare items would also remove valid examples. |
| Bronze | 452480 and 238005 contain meaning-preserving substitutions that alter the utterance. | Keep Bronze separately available for weighted trials and exclude it from the default Gold + Silver run. |
| Rejected | 501922 contains the untranslated Latin acronym HIV. 12195 contains the legitimate sequence `da3'6` for ضغط. | A script anomaly can be meaningful. The old digit-pattern rule overreached. Its corrected version recovers the 12195 segment into Silver. |
| Proposed repairs | In 362208, «مش واضحة» became «مش واحدة» because the source contains `wa7da`. In 63940 a high-vote local correction still leaves a broader clause mismatch. | Disable automatic repair by default. Local majority and a higher phonetic score cannot establish the intended sentence. |

[Current split manifest](../results/local_pilot/cleaned_all_splits/split_manifest.json)
