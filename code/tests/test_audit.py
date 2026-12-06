"""Regression checks for evaluation integrity, masks and deterministic mid-epoch recovery."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.data.cleaning import run_cleaning_pipeline
from src.data.dataset import verify_cleaned_dataset
from src.data.normalization import is_markup_or_spam, normalize_target, numbers_match
from src.evaluation.metrics import compute_corpus_metrics
from src.models.factory import build_model
from src.data.tokenizer import CharacterTokenizer
from src.training import trainer
from src.utils.io import load_config

CODE = Path(__file__).resolve().parents[1]


def fixture(root):
    csv_path = root / "input.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Franco", "Egyptian"])
        for i in range(37):
            writer.writerow([i, f"ana katabt {i}", f"أنا كتبت {i}"])
    cfg = load_config(CODE / "configs/cleaning.json", {"val_docs": 3, "test_docs": 3, "workers": 1})
    dest = root / "cleaned"
    run_cleaning_pipeline(csv_path, dest, cfg)
    return dest, csv_path, cfg


class AuditRegressionTests(unittest.TestCase):
    def test_preserve_numeric_values_loanword_letters_and_micro_average(self):
        self.assertTrue(numbers_match("sana ٢٠٢٦", "سنة 2026"))
        self.assertFalse(is_markup_or_spam("da3'6 baset"))
        self.assertTrue(is_markup_or_spam("t5'6ee3"))
        self.assertEqual(normalize_target("ڤيديو وچاكيت")[0], "ڤيديو وچاكيت")
        m = compute_corpus_metrics(["أ", "ب" * 9], ["", "ب" * 9])
        self.assertAlmostEqual(m["CER"], 0.1)
        self.assertAlmostEqual(m["WER"], 0.5)
        self.assertAlmostEqual(m["exact_match"], 0.5)

    def test_causality_padding_and_shifted_logits(self):
        tok = CharacterTokenizer.fit(["ana katabt"], ["أنا كتبت"])
        for family in ("char_transformer", "hybrid_cnn_transformer", "bilstm_attention"):
            cfg = trainer.apply_execution_mode(load_config(CODE / f"configs/{family}.json"), "smoke")
            net = build_model(cfg["model"], tok).eval()
            ids, bnd, grp = (torch.tensor([x]) for x in tok.encode_source("ana"))
            y = torch.tensor([tok.encode_target("أنا")[:-1]])
            pred = net(ids, y, bnd, grp)
            new_y = y.clone()
            new_y[:, -1] = 3
            torch.testing.assert_close(net(ids, new_y, bnd, grp)[:, :-1], pred[:, :-1])
            pad = lambda x: torch.nn.functional.pad(x, (0, 4))
            torch.testing.assert_close(net(pad(ids), y, pad(bnd), pad(grp)), pred, atol=2e-5, rtol=2e-5)

    def test_snapshot_reuse_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest, raw, cfg = fixture(Path(tmp))
            self.assertTrue(run_cleaning_pipeline(raw, dest, cfg)["reused"])
            with self.assertRaises(FileExistsError):
                run_cleaning_pipeline(raw, dest, {**cfg, "seed": 8})
            p = dest / "train_basic.parquet"
            p.write_bytes(p.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                verify_cleaned_dataset(dest)

    def test_four_transformer_notebook_contracts(self):
        import copy
        families = [("03", "char_transformer", False, False), ("04", "char_phonetic_transformer", True, False),
                    ("05", "char_cnn_transformer", False, True), ("06", "hybrid_cnn_transformer", True, True)]
        configs = []
        for prefix, family, phonetic, cnn in families:
            cfg = load_config(CODE / "configs" / (family + ".json"))
            book = next((CODE.parent / "notebooks").rglob(prefix + "_*.ipynb"))
            cells = json.loads(book.read_text(encoding="utf-8"))["cells"]
            self.assertIn(f'"{family}.json"', "".join(cells[3]["source"]))
            self.assertIn(cfg["experiment_id"], "".join(cells[1]["source"]))
            for flag, expected in (("use_cnn", cnn), ("use_phonetic_features", phonetic), ("use_emission_prior", phonetic)):
                self.assertEqual(cfg["model"].get(flag, False), expected)
            resolved = copy.deepcopy(cfg)
            for key in ("arch","use_cnn","cnn_kernels","use_phonetic_features","use_emission_prior","use_word_boundaries","use_word_pooling"):
                resolved["model"].pop(key, None)
            configs.append([resolved[k] for k in ("model","data","training","modes")])
        self.assertTrue(all(cfg == configs[0] for cfg in configs))

    def test_comparison_requires_verified_predictions_and_full_panel(self):
        from eval_rule_baseline import run_rule_baseline
        from src.reporting.comparison import compare_and_rank
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _ = fixture(root)
            dest, out = root / "trial", root / "ranking"
            run_rule_baseline(data_dir=data, out_dir=dest)
            with patch("src.reporting.comparison.plot_comparison_charts", return_value={}):
                self.assertEqual(compare_and_rank([dest], out)["completed_count"], 1)
                path = dest / "metrics.json"
                metrics = json.loads(path.read_text(encoding="utf-8"))
                metrics["full_validation_panel"] = False
                path.write_text(json.dumps(metrics), encoding="utf-8")
                compare_and_rank([dest], out)
                self.assertFalse((out / "winner_config.json").exists())
                metrics["validation"]["CER"] = 0.012345
                path.write_text(json.dumps(metrics), encoding="utf-8")
                self.assertEqual(compare_and_rank([dest], out)["incompatible_count"], 1)

    def test_mid_epoch_continuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _ = fixture(root)
            cfg = load_config(CODE / "configs/char_transformer.json")
            args = dict(config=cfg, mode="smoke", force_cpu=True, data_dir=data,
                        cli_overrides={"training":{"epochs":1, "max_batch_size":4, "grad_accum":2,
                                                 "ema_decay":0.9, "checkpoint_every_steps":1, "final_beam_size":1}})
            trainer.run_experiment(out_dir=root/"control", **args)
            original = trainer.save_training_checkpoint
            def interrupt(path, **kwargs):
                original(path, **kwargs)
                if kwargs["batch_cursor"] > 0:
                    raise InterruptedError("after atomic save")
            with patch.object(trainer, "save_training_checkpoint", interrupt), self.assertRaises(InterruptedError):
                trainer.run_experiment(out_dir=root/"resume", **args)
            trainer.run_experiment(out_dir=root/"resume", resume=True, **args)
            def load(folder):
                return torch.load(root/folder/"latest_checkpoint.pt", map_location="cpu", weights_only=False)
            ref, got = load("control"), load("resume")
            self.assertEqual(ref["global_step"], got["global_step"])
            self.assertEqual(ref["history"][0]["train_loss"], got["history"][0]["train_loss"])
            for field in ("model_state_dict", "ema_state_dict"):
                for name in ref[field]:
                    torch.testing.assert_close(ref[field][name], got[field][name], rtol=0, atol=0)
