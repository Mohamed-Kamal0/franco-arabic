"""Unit and integration tests for Notebook 09 breakthrough enhancements."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from src.data.cleaning import run_cleaning_pipeline
from src.data.normalization import structural_rejection_reason
from src.data.tokenizer import CharacterTokenizer
from src.inference.decoder import chunk_document, translate_documents
from src.models.factory import build_model
from src.training import trainer
from src.training.checkpoint import load_portable_model, load_warmstart_weights
from src.utils.io import load_config
from tests.test_audit import fixture


class Breakthrough09Tests(unittest.TestCase):
    def test_acronym_filter_allows_matched_and_rejects_unmatched(self):
        from src.data.cleaning import _strip_shared_target_acronyms
        self.assertEqual(
            _strip_shared_target_acronyms("metlazemet WPW mohema", "متلازمة WPW مهمة"),
            ("metlazemet mohema", "متلازمة مهمة"),
        )
        self.assertIsNotNone(structural_rejection_reason("metlazemet WPW", "متلازمة WPW", max_target_latin_ratio=0.0))
        self.assertIsNone(structural_rejection_reason("metlazemet WPW", "متلازمة WPW", max_target_latin_ratio=0.35))
        self.assertIsNone(
            structural_rejection_reason("aw metlazemet WPW heya no3", "أو متلازمة WPW هي نوع", max_target_latin_ratio=0.20)
        )
        self.assertEqual(
            structural_rejection_reason("metlazemet kaza", "متلازمة WPW", max_target_latin_ratio=0.35),
            "unmatched_target_latin",
        )
        self.assertEqual(
            structural_rejection_reason("hello world today", "hello world today", max_target_latin_ratio=0.35),
            "invalid_target_script",
        )

    def test_warmstart_upgrade_step0_equivalence_and_ensemble(self):
        srcs = ["ana 3ayz aroo7 el gam3a", "metlazemet WPW mohema", "enta 3amel eh?"]
        tgts = ["أنا عايز أروح الجامعة", "متلازمة مهما", "أنت عامل إيه؟"]
        base_tok = CharacterTokenizer.fit(srcs, tgts, min_freq=1)
        base_cfg = {
            "arch": "char_cnn_transformer",
            "d_model": 64,
            "nhead": 4,
            "enc_layers": 2,
            "dec_layers": 2,
            "ffn_dim": 192,
            "dropout": 0.0,
            "use_cnn": True,
            "cnn_kernels": [2, 3, 4, 5],
            "use_phonetic_features": False,
            "use_word_boundaries": False,
            "use_word_pooling": False,
            "ctc_weight": 0.1,
        }
        base_model = build_model(base_cfg, base_tok).eval()

        up_tok, added = base_tok.with_extra_target_tokens(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
        self.assertGreater(len(added), 0)
        up_cfg = dict(
            base_cfg,
            arch="char_phonetic_cnn_transformer",
            enc_layers=4,
            base_enc_layers=2,
            use_phonetic_features=True,
            use_word_boundaries=True,
            use_word_pooling=True,
            use_conformer_conv=True,
            conformer_kernel=5,
            conformer_zero_init=True,
            init_gate_bias=-20.0,
        )
        up_model = build_model(up_cfg, up_tok).eval()
        load_warmstart_weights(up_model, base_model.state_dict(), base_tok, up_tok)

        s_ids, s_bnd, s_grp = base_tok.encode_source(srcs[0])
        t_ids = base_tok.encode_target(tgts[0])
        src_t = torch.tensor([s_ids])
        bnd_t = torch.tensor([s_bnd])
        grp_t = torch.tensor([s_grp])
        tgt_in = torch.tensor([t_ids[:-1]])
        with torch.no_grad():
            base_logits = base_model(src_t, tgt_in, bnd_t, grp_t)
            up_logits = up_model(src_t, tgt_in, bnd_t, grp_t)
        torch.testing.assert_close(
            up_logits[:, :, : base_tok.tgt_vocab_size],
            base_logits,
            rtol=1e-4,
            atol=1e-4,
        )

        # Heterogeneous-vocab ensemble decoding with MBR should run cleanly
        preds = translate_documents(
            [base_model, up_model],
            up_tok,
            srcs,
            torch.device("cpu"),
            tokenizers=[base_tok, up_tok],
            weights=[0.4, 0.6],
            beam_size=3,
            mbr_tau=1.0,
        )
        self.assertEqual(len(preds), len(srcs))

    def test_chunk_document_packs_sentences_up_to_300(self):
        text = "Sentence one here. Sentence two here. " + ("word " * 70)
        pieces = [p for active, p in chunk_document(text, max_chunk_chars=300) if active]
        self.assertTrue(all(len(p) <= 300 for p in pieces))
        self.assertIn("Sentence one here. Sentence two here.", pieces[0])

    def test_breakthrough_warmstart_pipeline_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _ = fixture(root)
            base_cfg = load_config(CODE / "configs/optimized_char_cnn.json")
            parent_dir = root / "parent_05"
            trainer.run_experiment(
                data_dir=data,
                out_dir=parent_dir,
                config=base_cfg,
                mode="smoke",
                force_cpu=True,
                cli_overrides={"training": {"epochs": 1, "gold_finetune_epochs": 0, "final_beam_size": 1}},
            )
            parent_ckpt = parent_dir / "best_model.pt"

            bt_cfg = load_config(CODE / "configs/breakthrough_09.json")
            out_dir = root / "bt_09"
            res = trainer.run_experiment(
                data_dir=data,
                out_dir=out_dir,
                config=bt_cfg,
                mode="breakthrough_finetune",
                force_cpu=True,
                init_from_checkpoint=parent_ckpt,
                cli_overrides={
                    "model": {"d_model": 64, "nhead": 4, "enc_layers": 3, "dec_layers": 2, "ffn_dim": 192},
                    "data": {"max_rows": 24},
                    "training": {
                        "epochs": 1,
                        "gold_finetune_epochs": 1,
                        "gold_finetune_max_rows": 24,
                        "max_batch_size": 8,
                        "max_tokens": 1024,
                        "grad_accum": 1,
                        "rdrop_alpha": 0.4,
                        "rdrop_prob": 1.0,
                        "scheduled_sampling_prob": 0.15,
                        "gold_finetune_rdrop_alpha": 0.5,
                        "gold_finetune_focal_gamma": 0.5,
                        "selection_docs": 2,
                        "eval_batch_size": 16,
                        "final_beam_size": 3,
                        "tune_decoding_on_val": True,
                        "keep_top_k": 3,
                        "checkpoint_averaging": True,
                        "checkpoint_every_steps": 50,
                        "num_workers": 0,
                    },
                },
            )
            self.assertTrue((out_dir / "best_model.pt").is_file())
            self.assertTrue((out_dir / "full_validation.json").is_file())
            self.assertEqual(res["epochs_completed"], 2)
            m, tok, _ = load_portable_model(out_dir / "best_model.pt", torch.device("cpu"))
            self.assertIn("W", tok.tgt_to_id)
            self.assertEqual(len(m.encoder_layers), 3)


if __name__ == "__main__":
    unittest.main()
