"""Common launcher for the four independently configured Kaggle Transformer notebooks."""
import shutil
import subprocess
import sys
from pathlib import Path

from .io import discover_saved_run


def run_transformer_notebook(code_dir, data_dir, cfg_path, output_dir, experiment_id, mode,
                             variant, gpu_count, resume_from=None, cleaning_ablation=False):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    mode_key = "recommended" if mode in ("resume", "inference_only") else mode
    if mode in ("resume", "inference_only") and not resume_from:
        resume_from = discover_saved_run(experiment_id, mode, out_path)
    if resume_from:
        previous = Path(resume_from)
        if previous.resolve() != out_path.resolve():
            for item in previous.iterdir():
                dest = out_path / item.name
                if item.is_file() and not dest.exists():
                    shutil.copy2(item, dest)
                elif item.name == "top_k_checkpoints" and item.is_dir():
                    shutil.copytree(item, dest, dirs_exist_ok=True)
    if mode == "inference_only":
        cmd = [sys.executable, str(code_dir / "evaluate.py"), "--models", str(out_path / "best_model.pt"),
               "--data", str(data_dir), "--split", "val", "--out", str(out_path)]
        subprocess.run(cmd, cwd=code_dir, check=True)
        return out_path

    variants = [(experiment_id, variant, out_path)]
    if cleaning_ablation:
        for tier in ("basic", "gold"):
            name = f"{experiment_id}_{tier}"
            variants.append((name, tier, out_path.parent / name))
    for name, tier, dest in variants:
        cmd = [sys.executable]
        if gpu_count >= 2:
            cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpu_count}"]
        cmd += [str(code_dir / "train.py"), "--config", str(cfg_path), "--data", str(data_dir),
                "--out", str(dest), "--mode", mode_key, "--experiment-id", name, "--variant", tier]
        if mode == "resume" or (dest / "latest_checkpoint.pt").is_file():
            cmd.append("--resume")
        print("Launching", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=code_dir, check=True)
    return out_path
