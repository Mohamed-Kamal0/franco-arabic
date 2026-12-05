"""Comprehensive unit and end-to-end integration tests for Franco-to-Arabic transliteration."""
from __future__ import annotations

import csv
import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from eval_rule_baseline import run_rule_baseline
from src.data.augmentation import FrancoAugmenter
from src.data.cleaning import run_cleaning_pipeline
from src.data.dataset import verify_cleaned_dataset
from src.data.normalization import (
    normalize_source,
    normalize_target,
    numbers_match,
    structural_rejection_reason,
)
from src.data.phonetic import (
    align_words,
    phonetic_word_cost,
    reverse_ngram_similarity,
    segment_document_pair,
    skeleton_similarity,
    tokenize_for_alignment,
)
from src.data.semantic import detect_semantic_translation, is_semantic_english_word_pair
from src.data.statistical_phonetics import StatisticalPhoneticModel
from src.data.tokenizer import BOS_ID, CharacterTokenizer, PAD_ID, SubwordBPETokenizer
from src.evaluation.error_analysis import run_error_analysis
from src.evaluation.metrics import compute_corpus_metrics, edit_operations_traceback, levenshtein_distance
from src.inference.decoder import beam_decode_batch, ensemble_beam_decode_batch, translate_documents
from src.models.factory import build_model, count_parameters
from src.models.rule_baseline import RuleBasedPhoneticBaseline
from src.reporting.comparison import compare_and_rank
from src.training.checkpoint import average_state_dicts, load_portable_model, save_portable_model
from src.training.trainer import run_experiment
from src.utils.io import load_config

CODE_ROOT = Path(__file__).resolve().parents[1]


class TestNormalizationAndPhonetics(unittest.TestCase):
    def test_lossless_normalization_preserves_orthography_and_digits(self) -> None:
        # Must NOT merge ه/ة, ي/ى, hamzas, or force 0-9 -> ٠-٩ or strip periods
        t, _ = normalize_target("أنا عارف إن سنة 2026 مهمة جدًا على مستوى القاهرة.")
        self.assertIn("2026", t)
        self.assertIn(".", t)
        self.assertIn("أنا", t)
        self.assertIn("إن", t)
        self.assertIn("على", t)
        self.assertIn("القاهرة", t)
        self.assertIn("جداً", t)  # tanween-alef canonicalized

        s, changes = normalize_source("anaaaa 3ayez a2ool 7aga!!")
        self.assertEqual(s, "anaa 3ayez a2ool 7aga!!")
        self.assertIn("cap_char_repeats", changes)

    def test_cross_script_numbers_and_structural_filters(self) -> None:
        self.assertTrue(numbers_match("been 1995 w 2015.", "بين 1995 و2015."))
        self.assertTrue(numbers_match("been 1995 w 2015.", "بين ١٩٩٥ و٢٠١٥."))
        self.assertFalse(numbers_match("been 1995 w 2015.", "بين 1995 و2020."))
        self.assertEqual(
            structural_rejection_reason("el-fترات elly fatet", "الفترات اللي فاتت"),
            "arabic_contamination_in_source",
        )
        self.assertEqual(
            structural_rejection_reason("et3'5'5l m3 ramad elnar 7'6a'6'6", "اتعامل مع رماد النار"),
            "markup_garbled_or_spam",
        )

    def test_phonetic_alignment_and_semantic_detection(self) -> None:
        # Clean phonetic English & Franco pairs should have low cost and NOT trigger semantic violation
        good_pairs = [
            ("ana 3ayz aroo7 el gam3a", "أنا عايز أروح الجامعة"),
            ("hat el book", "هات البوك"),
            ("el meeting bokra", "الميتينج بكرة"),
            ("good morning", "جود مورنينج"),
            ("computer", "كمبيوتر"),
            ("el project sa3b", "البروجيكت صعب"),
        ]
        for s, t in good_pairs:
            sim, skel_rej = skeleton_similarity(s, t)
            self.assertIsNone(skel_rej, f"False skeleton reject on {s!r} -> {t!r} (sim={sim})")
            self.assertGreater(reverse_ngram_similarity(s, t), 0.35)
            xs, spans = tokenize_for_alignment(s, t)
            ys = [m.group() for m in spans]
            al = align_words(xs, ys)
            sem = detect_semantic_translation(xs, ys, al)
            self.assertFalse(sem["is_semantic"], f"False semantic flag on {s!r} -> {t!r}: {sem}")

        # Semantic English translations MUST be flagged
        bad_pairs = [
            ("computer", "حاسوب"),
            ("meeting", "اجتماع"),
            ("hat el book", "هات الكتاب"),
            ("share this post", "شارك هذا المنشور"),
            ("good morning", "صباح الخير"),
            ("el project sa3b", "المشروع صعب"),
        ]
        for s, t in bad_pairs:
            xs, spans = tokenize_for_alignment(s, t)
            ys = [m.group() for m in spans]
            al = align_words(xs, ys)
            sem = detect_semantic_translation(xs, ys, al)
            self.assertTrue(sem["is_semantic"], f"Missed semantic translation: {s!r} -> {t!r}")

        # Egyptian Franco homographs must NOT be misflagged
        self.assertFalse(is_semantic_english_word_pair("hat", "هات"))
        self.assertFalse(is_semantic_english_word_pair("been", "بين"))
        self.assertFalse(is_semantic_english_word_pair("did", "ضد"))

    def test_dp_multiline_segmentation_recovers_aligned_pairs(self) -> None:
        src = "ana 3ayez ashoof el film.\nmesh 3aref emta.\n7abibi 5alas."
        tgt = "أنا عايز أشوف الفيلم.\nحبيبي خلاص."  # middle line dropped in target!
        segs = segment_document_pair(src, tgt, max_len=200)
        self.assertEqual(len(segs), 2)
        self.assertIn("3ayez", segs[0][0])
        self.assertIn("عايز", segs[0][1])
        self.assertIn("7abibi", segs[1][0])
        self.assertIn("حبيبي", segs[1][1])

    def test_statistical_phonetic_model_and_rule_baseline(self) -> None:
        pairs = [
            ("ana 3ayez aroo7 el gam3a", "أنا عايز أروح الجامعة"),
            ("el meeting bokra sa3a 10", "الميتينج بكرة ساعة 10"),
            ("computer 2026", "كمبيوتر 2026"),
            ("7abibi 5alas ba7ebak", "حبيبي خلاص بحبك"),
        ] * 5
        sm = StatisticalPhoneticModel.fit(pairs, min_ctx_count=2, min_word_count=2)
        sm2 = StatisticalPhoneticModel.from_dict(sm.to_dict())
        good_sc = sm2.score_candidate("computer 2026", "كمبيوتر 2026")["combined"]
        sem_sc = sm2.score_candidate("computer 2026", "حاسوب 2026")["combined"]
        num_bad = sm2.score_candidate("computer 2026", "كمبيوتر 2020")["combined"]
        self.assertGreater(good_sc, sem_sc + 0.4)
        self.assertGreater(good_sc, num_bad + 0.2)

        rb = RuleBasedPhoneticBaseline()
        out = rb.transliterate_document("ana 3ayez computer 2026?")
        self.assertIn("أنا", out)
        self.assertIn("عايز", out)
        self.assertIn("2026", out)
        self.assertIn("؟", out)


class TestModelsAndDecoding(unittest.TestCase):
    def setUp(self) -> None:
        self.sources = [
            "ana 3ayez aroo7 el gam3a",
            "enta 3amel eh?",
            "mesh 3aref el mawdoo3 dah",
            "el meeting bokra sa3a 10",
            "7abibi 5alas ba7ebak",
        ]
        self.targets = [
            "أنا عايز أروح الجامعة",
            "أنت عامل إيه؟",
            "مش عارف الموضوع ده",
            "الميتينج بكرة ساعة 10",
            "حبيبي خلاص بحبك",
        ]
        self.tok = CharacterTokenizer.fit(self.sources, self.targets, min_freq=1)

    def test_tokenizers_and_augmentation(self) -> None:
        bpe = SubwordBPETokenizer.fit_bpe(self.sources, self.targets, num_merges=32)
        ids, _, _ = bpe.encode_source("ana 3ayez")
        self.assertEqual(ids[0], BOS_ID)
        t_ids = bpe.encode_target("أنا عايز")
        self.assertEqual(bpe.decode_target(t_ids[1:]), "أنا عايز")

        aug = FrancoAugmenter.fit_from_training(self.sources * 4, self.targets * 4, min_count=1)
        out = aug.augment("ana 3ayez aroo7 el-gam3a", random.Random(7))
        self.assertTrue(len(out) > 0)

    def test_all_factorial_models_forward_backward_and_kv_cache_equivalence(self) -> None:
        configs = [
            {"arch": "bilstm_attention", "emb_dim": 32, "hidden_dim": 64, "enc_layers": 1, "dec_layers": 1, "dropout": 0.0, "ctc_weight": 0.1},
            {"arch": "char_transformer", "d_model": 32, "nhead": 4, "enc_layers": 2, "dec_layers": 2, "ffn_dim": 64, "dropout": 0.0, "use_rope": True, "use_diagonal_bias": True, "ctc_weight": 0.1},
            {"arch": "char_cnn_transformer", "d_model": 32, "nhead": 4, "enc_layers": 2, "dec_layers": 2, "ffn_dim": 64, "dropout": 0.0, "use_rope": True, "use_cnn": True, "use_phonetic_features": False, "ctc_weight": 0.1},
            {"arch": "char_phonetic_transformer", "d_model": 32, "nhead": 4, "enc_layers": 2, "dec_layers": 2, "ffn_dim": 64, "dropout": 0.0, "use_rope": True, "use_cnn": False, "use_phonetic_features": True, "ctc_weight": 0.1},
            {"arch": "hybrid_cnn_transformer", "d_model": 32, "nhead": 4, "enc_layers": 2, "dec_layers": 2, "ffn_dim": 64, "dropout": 0.0, "use_rope": True, "use_cnn": True, "use_phonetic_features": True, "use_word_pooling": True, "ctc_weight": 0.1},
        ]
        device = torch.device("cpu")
        src_enc = [self.tok.encode_source(s) for s in self.sources[:2]]
        tgt_enc = [self.tok.encode_target(t) for t in self.targets[:2]]
        max_s = max(len(x[0]) for x in src_enc)
        max_t = max(len(x) for x in tgt_enc)
        src_ids = torch.full((2, max_s), PAD_ID, dtype=torch.long)
        src_bnds = torch.zeros((2, max_s), dtype=torch.long)
        src_grps = torch.zeros((2, max_s), dtype=torch.long)
        tgt_ids = torch.full((2, max_t), PAD_ID, dtype=torch.long)
        for i, ((c, b, g), t) in enumerate(zip(src_enc, tgt_enc)):
            src_ids[i, : len(c)] = torch.tensor(c)
            src_bnds[i, : len(b)] = torch.tensor(b)
            src_grps[i, : len(g)] = torch.tensor(g)
            tgt_ids[i, : len(t)] = torch.tensor(t)

        for cfg in configs:
            torch.manual_seed(123)
            model = build_model(cfg, self.tok).to(device)
            self.assertGreater(count_parameters(model)["trainable_params"], 0)

            # Forward + Backward pass
            model.train()
            logits, ctc_logits = model(src_ids, tgt_ids[:, :-1], src_bnds, src_grps, return_ctc=True)
            loss = logits.pow(2).mean() + 0.1 * ctc_logits.pow(2).mean()
            loss.backward()
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    self.assertFalse(torch.isnan(p.grad).any(), f"NaN grad in {cfg['arch']}")

            # Exact numerical equivalence between full forward() and KV-cached incremental decode_step()
            model.eval()
            with torch.no_grad():
                full_logits = model(src_ids, tgt_ids[:, :-1], src_bnds, src_grps, return_ctc=False)
                mem, mask = model.encode(src_ids, src_bnds, src_grps)
                state = model.init_decoder_state(mem, mask)
                inc_steps = []
                for step in range(tgt_ids.size(1) - 1):
                    step_logits, state = model.decode_step(tgt_ids[:, step], step, state)
                    inc_steps.append(step_logits)
                inc_logits = torch.stack(inc_steps, dim=1)
                max_diff = (full_logits - inc_logits).abs().max().item()
                self.assertLess(max_diff, 1e-4, f"KV cache mismatch in {cfg['arch']}: max_diff={max_diff}")

            # Greedy, Beam=3, and Reranked decoding smoke checks
            out_g = beam_decode_batch(model, self.tok, self.sources[:2], device, beam_size=1, max_len_abs=24)
            out_b = beam_decode_batch(model, self.tok, self.sources[:2], device, beam_size=3, phonetic_rerank_weight=0.15, max_len_abs=24)
            self.assertEqual(len(out_g), 2)
            self.assertEqual(len(out_b), 2)

            # Ensemble smoke check
            out_e = ensemble_beam_decode_batch([model, model], self.tok, self.sources[:2], device, beam_size=2, max_len_abs=24)
            self.assertEqual(len(out_e), 2)


class TestMetricsAndEndToEndPipeline(unittest.TestCase):
    def test_corpus_metrics_and_traceback_consistency(self) -> None:
        refs = ["أنا عايز أروح الجامعة", "الميتينج بكرة 10"]
        hyps = ["انا عايز اروح الجامعة", "الميتنج بكرة 10"]
        m = compute_corpus_metrics(refs, hyps, with_edit_rates=True)
        self.assertEqual(m["insertions"] + m["deletions"] + m["substitutions"], m["char_edits"])
        for r, h in zip(refs, hyps):
            self.assertEqual(sum(edit_operations_traceback(r, h).values()), levenshtein_distance(r, h))
        ea = run_error_analysis(
            [{"ID": "1", "source": "ana 3ayz aroo7 el gam3a", "reference": refs[0], "prediction": hyps[0]}]
        )
        self.assertIn("overall", ea)
        self.assertIn("word_slices", ea)

    def test_end_to_end_clean_train_resume_compare_and_configs(self) -> None:
        # Validate all shipped JSON configs parse cleanly
        for cfg_name in (
            "cleaning.json",
            "bilstm_attention.json",
            "char_transformer.json",
            "char_cnn_transformer.json",
            "char_phonetic_transformer.json",
            "hybrid_cnn_transformer.json",
            "best_optimized.json",
        ):
            cfg = load_config(CODE_ROOT / "configs" / cfg_name)
            self.assertIsInstance(cfg, dict)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_csv = root / "dataset.csv"
            vocab_pairs = [
                ("ana", "أنا"), ("3ayez", "عايز"), ("aroo7", "أروح"), ("el gam3a", "الجامعة"),
                ("7abibi", "حبيبي"), ("5alas", "خلاص"), ("mesh", "مش"), ("3aref", "عارف"),
                ("ba7ebak", "بحبك"), ("bokra", "بكرة"), ("computer", "كمبيوتر"), ("meeting", "ميتينج"),
            ]
            with raw_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["ID", "Franco", "Egyptian"])
                idx = 1
                for i in range(len(vocab_pairs)):
                    for j in range(len(vocab_pairs)):
                        s = f"{vocab_pairs[i][0]} {vocab_pairs[j][0]} 2026"
                        t = f"{vocab_pairs[i][1]} {vocab_pairs[j][1]} 2026"
                        w.writerow([str(idx), s, t])
                        idx += 1
                # Inject semantic noise & garbled rows that MUST be rejected
                w.writerow([str(idx), "share this post", "شارك هذا المنشور"])
                w.writerow([str(idx + 1), "hat el book", "هات الكتاب"])
                w.writerow([str(idx + 2), "el-fترات elly fatet", "الفترات اللي فاتت"])

            clean_dir = root / "cleaned_dataset"
            clean_cfg = load_config(
                CODE_ROOT / "configs" / "cleaning.json",
                {"val_docs": 6, "test_docs": 6, "workers": 1, "min_repair_votes": 2, "oof_folds": 3},
            )
            summary = run_cleaning_pipeline(raw_csv, clean_dir, clean_cfg)
            self.assertTrue((clean_dir / "train.parquet").is_file())
            self.assertTrue((clean_dir / "train_basic.parquet").is_file())
            self.assertTrue((clean_dir / "train_gold.parquet").is_file())
            self.assertTrue((clean_dir / "val.parquet").is_file())
            self.assertTrue((clean_dir / "phonetic_stats.json").is_file())
            self.assertTrue((clean_dir / "dataset_fingerprint.json").is_file())
            verified = verify_cleaned_dataset(clean_dir, strict_hashes=True)
            self.assertEqual(verified["fingerprint"]["dataset_fingerprint"], summary["dataset_fingerprint"])

            # Train Char Transformer smoke run (1 epoch) + resume to 2 epochs via cli_overrides
            tf_cfg = load_config(CODE_ROOT / "configs" / "char_transformer.json")
            exp1_dir = root / "exp_tf"
            res1 = run_experiment(
                data_dir=clean_dir,
                out_dir=exp1_dir,
                config=tf_cfg,
                mode="smoke",
                force_cpu=True,
                cli_overrides={"training": {"epochs": 1, "checkpoint_every_steps": 2}},
            )
            self.assertIn("CER", res1["validation"])
            self.assertEqual(res1["epochs_completed"], 1)
            self.assertTrue((exp1_dir / "best_model.pt").is_file())
            self.assertTrue((exp1_dir / "latest_checkpoint.pt").is_file())
            self.assertTrue((exp1_dir / "metrics.json").is_file())

            # Resume for 1 more epoch
            res1_resumed = run_experiment(
                data_dir=clean_dir,
                out_dir=exp1_dir,
                config=tf_cfg,
                mode="smoke",
                resume=True,
                force_cpu=True,
                cli_overrides={"training": {"epochs": 2, "checkpoint_every_steps": 2}},
            )
            self.assertEqual(res1_resumed["epochs_completed"], 2)

            # Run lightweight Rule-Based Phonetic Baseline on the EXACT same cleaned dataset
            exp0_dir = root / "exp_rule"
            res0 = run_rule_baseline(data_dir=clean_dir, out_dir=exp0_dir)
            self.assertIn("CER", res0["validation"])

            # Train Char+CNN and Char+Phonetic smoke runs for controlled factorial comparison
            cnn_cfg = load_config(CODE_ROOT / "configs" / "char_cnn_transformer.json")
            exp_cnn_dir = root / "exp_cnn"
            run_experiment(data_dir=clean_dir, out_dir=exp_cnn_dir, config=cnn_cfg, mode="smoke", force_cpu=True, cli_overrides={"training": {"epochs": 1}})

            phon_cfg = load_config(CODE_ROOT / "configs" / "char_phonetic_transformer.json")
            exp_phon_dir = root / "exp_phon"
            run_experiment(data_dir=clean_dir, out_dir=exp_phon_dir, config=phon_cfg, mode="smoke", force_cpu=True, cli_overrides={"training": {"epochs": 1}})

            hyb_cfg = load_config(CODE_ROOT / "configs" / "hybrid_cnn_transformer.json")
            exp_hyb_dir = root / "exp_hyb"
            run_experiment(data_dir=clean_dir, out_dir=exp_hyb_dir, config=hyb_cfg, mode="smoke", force_cpu=True, cli_overrides={"training": {"epochs": 1}})

            # Verify portable load (including bundled phonetic_stats) & checkpoint averaging
            m_loaded, tok_loaded, payload_loaded = load_portable_model(exp1_dir / "best_model.pt", torch.device("cpu"))
            self.assertIsNotNone(payload_loaded.get("phonetic_stats"))
            stat_loaded = StatisticalPhoneticModel.from_dict(payload_loaded["phonetic_stats"])
            out_preds = translate_documents(
                m_loaded, tok_loaded, ["ana 3ayez"], torch.device("cpu"),
                beam_size=2, phonetic_rerank_weight=0.15, phonetic_model=stat_loaded,
            )
            self.assertEqual(len(out_preds), 1)
            avg_sd = average_state_dicts([exp1_dir / "best_model.pt", exp1_dir / "best_model.pt"])
            self.assertEqual(set(avg_sd.keys()), set(m_loaded.state_dict().keys()))

            # Compare & rank all 5 models + verify 4-way Transformer factorial analysis
            cmp_dir = root / "comparison"
            cmp_summary = compare_and_rank([exp0_dir, exp1_dir, exp_cnn_dir, exp_phon_dir, exp_hyb_dir], cmp_dir)
            self.assertEqual(cmp_summary["completed_count"], 5)
            self.assertEqual(cmp_summary["incompatible_count"], 0)
            fac = cmp_summary["transformer_factorial_comparison"]
            self.assertEqual(len(fac["variants"]), 4)
            self.assertIsNotNone(fac["winning_transformer_variant"])
            self.assertTrue((cmp_dir / "leaderboard.csv").is_file())
            self.assertTrue((cmp_dir / "winner_config.json").is_file())


if __name__ == "__main__":
    unittest.main()
