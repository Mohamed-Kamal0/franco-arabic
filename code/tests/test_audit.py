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
            notebook_config = "optimized_char_cnn" if prefix == "05" else family
            self.assertIn(f'"{notebook_config}.json"', "".join(cells[3]["source"]))
            self.assertIn("cnn_cleaned_one_session" if prefix == "05" else cfg["experiment_id"], "".join(cells[1]["source"]))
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

    def test_finetune_two_stage_and_original_view_init_from_parent(self):
        from src.data.evaluation_view import original_evaluation_view
        from src.reporting.comparison import compare_and_rank
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, raw_csv, _ = fixture(root)
            cfg = load_config(CODE / "configs/optimized_char_cnn.json")
            # 1. Create a parent cleaned-view checkpoint
            parent_dir = root / "parent"
            trainer.run_experiment(
                data_dir=data,
                out_dir=parent_dir,
                config=cfg,
                mode="smoke",
                force_cpu=True,
                cli_overrides={"training": {"epochs": 1, "gold_finetune_epochs": 0, "final_beam_size": 1}},
            )
            parent_ckpt = parent_dir / "best_model.pt"
            self.assertTrue(parent_ckpt.is_file())

            # 2. Fine-tune on the cleaned view using finetune mode (2-stage + SWA + decoding tuning + selection->full)
            ft_dir = root / "ft_cleaned"
            ft_overrides = {
                "model": {"d_model": 64, "nhead": 4, "enc_layers": 2, "dec_layers": 2, "ffn_dim": 192},
                "data": {"max_rows": 32},
                "training": {
                    "epochs": 1,
                    "gold_finetune_epochs": 1,
                    "gold_finetune_max_rows": 24,
                    "max_batch_size": 8,
                    "max_tokens": 1024,
                    "grad_accum": 1,
                    "selection_docs": 2,
                    "eval_batch_size": 16,
                    "final_beam_size": 2,
                    "tune_decoding_on_val": True,
                    "keep_top_k": 3,
                    "checkpoint_averaging": True,
                    "checkpoint_every_steps": 50,
                    "num_workers": 0,
                },
            }
            ft_res = trainer.run_experiment(
                data_dir=data,
                out_dir=ft_dir,
                config=cfg,
                mode="finetune",
                force_cpu=True,
                init_from_checkpoint=parent_ckpt,
                cli_overrides=ft_overrides,
            )
            self.assertTrue((ft_dir / "full_validation.json").is_file())
            self.assertTrue((ft_dir / "selection_metrics.json").is_file())
            self.assertTrue(ft_res["full_validation_panel"])
            self.assertEqual(ft_res["epochs_completed"], 2)
            self.assertGreaterEqual(len(ft_res["decoding_trials"]), 3)
            with patch("src.reporting.comparison.plot_comparison_charts", return_value={}):
                cmp_out = compare_and_rank([ft_dir], root / "cmp_cleaned")
                self.assertEqual(cmp_out["completed_count"], 1)
                self.assertEqual(cmp_out["incompatible_count"], 0)

            # 3. Fine-tune on the original_evaluation_view initialized from parent cleaned checkpoint
            orig_data = original_evaluation_view(data, root / "orig_view", [raw_csv])
            ft_orig_dir = root / "ft_orig"
            ft_orig_res = trainer.run_experiment(
                data_dir=orig_data,
                out_dir=ft_orig_dir,
                config=cfg,
                mode="finetune",
                force_cpu=True,
                init_from_checkpoint=parent_ckpt,
                cli_overrides=ft_overrides,
            )
            self.assertTrue(ft_orig_res["full_validation_panel"])
            self.assertTrue((ft_orig_dir / "full_validation.json").is_file())
            self.assertEqual(ft_orig_res["epochs_completed"], 2)

    def test_ddp_two_rank_distributed_final_evaluation_and_clean_teardown(self):
        import os
        import socket
        import subprocess
        import sys
        from src.reporting.comparison import compare_and_rank
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _, _ = fixture(root)
            cfg = load_config(CODE / "configs/optimized_char_cnn.json")
            # Build a compact smoke config JSON for fast 2-rank DDP verification
            ddp_cfg = trainer.apply_execution_mode(cfg, "smoke")
            ddp_cfg["training"].update({
                "epochs": 1,
                "gold_finetune_epochs": 1,
                "selection_docs": 2,
                "eval_batch_size": 16,
                "final_beam_size": 2,
                "tune_decoding_on_val": False,
                "checkpoint_averaging": True,
                "keep_top_k": 3,
                "checkpoint_every_steps": 50,
            })
            cfg_path = root / "ddp_smoke.json"
            cfg_path.write_text(json.dumps(ddp_cfg), encoding="utf-8")
            out_dir = root / "ddp_out"
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                port = str(s.getsockname()[1])
            cmd = [
                sys.executable,
                str(CODE / "train.py"),
                "--config", str(cfg_path),
                "--data", str(data),
                "--out", str(out_dir),
                "--mode", "max_perf",
                "--cpu",
            ]
            procs = []
            for rank in (0, 1):
                env = dict(
                    os.environ,
                    PYTHONPATH=str(CODE),
                    OMP_NUM_THREADS="1",
                    USE_LIBUV="0",
                    MASTER_ADDR="127.0.0.1",
                    MASTER_PORT=port,
                    WORLD_SIZE="2",
                    RANK=str(rank),
                    LOCAL_RANK=str(rank),
                )
                procs.append(subprocess.Popen(cmd, cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            outputs = [p.communicate(timeout=180) for p in procs]
            for rank, (p, (out_s, err_s)) in enumerate(zip(procs, outputs)):
                self.assertEqual(p.returncode, 0, f"DDP rank {rank} failed:\nSTDOUT:\n{out_s}\nSTDERR:\n{err_s}")
            self.assertTrue((out_dir / "metrics.json").is_file())
            self.assertTrue((out_dir / "full_validation.json").is_file())
            self.assertTrue((out_dir / "predictions.csv").is_file())
            self.assertFalse(list(out_dir.glob(".eval_shard_r*.json")))
            self.assertFalse((out_dir / ".swa_candidate.pt").exists())
            with patch("src.reporting.comparison.plot_comparison_charts", return_value={}):
                cmp_out = compare_and_rank([out_dir], root / "cmp_ddp")
                self.assertEqual(cmp_out["completed_count"], 1)
                self.assertEqual(cmp_out["incompatible_count"], 0)
