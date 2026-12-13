"""Modal.com cloud GPU runner for RL Worker 2 (Anggota 5 — Main SAC Seed 101, --dr).

Uses NVIDIA H100 (~$3.95/hr) paired with 20 vCPUs and n_envs=20 for
ultra-fast SAC training (~14-16 min total, ~$1.30 total cost).

Usage (from repo root):
    # Detached background run (recommended — keeps running even if terminal closes):
    modal run --detach rl_training/training/modal_train_worker2.py

    # Foreground run (streams logs and automatically downloads inspect_policy_s101.onnx):
    modal run rl_training/training/modal_train_worker2.py

    # Download artifacts from Modal Volume after a detached run:
    modal volume get auv-rl-worker2-s101 models/inspect_policy_s101.onnx \
        ros2_ws/src/auv_autonomy/models/inspect_policy_s101.onnx
    modal volume get auv-rl-worker2-s101 checkpoints/inspect_policy_v2_main_sac_dr1_s101 \
        rl_training/checkpoints/inspect_policy_v2_main_sac_dr1_s101
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import modal

_SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = _SCRIPT_PATH.parents[2] if len(_SCRIPT_PATH.parents) > 2 else Path("/workspace")
VOLUME_NAME = "auv-rl-worker2-s101"
RUN_NAME = "inspect_policy_v2_main_sac_dr1_s101"

app = modal.App("auv-rl-worker2-a5")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.1.0",
    "gymnasium>=0.29.0",
    "stable-baselines3>=2.3.0",
    "numpy>=1.24.0",
    "pyyaml>=6.0",
    "onnx>=1.15.0",
    "onnxruntime>=1.17.0",
    "tensorboard>=2.15.0",
)

if modal.is_local():
    image = (
        image.add_local_dir(str(REPO_ROOT / "contracts"), remote_path="/workspace/contracts")
        .add_local_dir(
            str(REPO_ROOT / "rl_training" / "envs"),
            remote_path="/workspace/rl_training/envs",
            ignore=["__pycache__"],
        )
        .add_local_dir(
            str(REPO_ROOT / "rl_training" / "training"),
            remote_path="/workspace/rl_training/training",
            ignore=["__pycache__"],
        )
    )


def _run_cmd(cmd: list[str], cwd: str) -> None:
    print(f"\n[Modal] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


@app.function(
    image=image,
    gpu="H100",
    cpu=20.0,
    memory=32768,
    timeout=3600,  # 60 min safety cap (target ~14-16 min)
    volumes={"/vol": volume},
)
def train_worker2_sac_s101(
    total_timesteps: int = 1_200_000,
    n_envs: int = 20,
    eval_episodes: int = 30,
    resume_relpath: str = "",
) -> dict[str, Any]:
    """Train SAC Seed 101 (--dr), run 30-ep deterministic eval, and export ONNX."""
    import torch  # noqa: PLC0415

    t0 = time.time()
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    print(
        f"[Modal] Worker 2 (Anggota 5 — SAC s101) | CUDA={cuda_ok} ({gpu_name}) | "
        f"timesteps={total_timesteps} | n_envs={n_envs}",
        flush=True,
    )

    rl_dir = Path("/workspace/rl_training")
    vol_dir = Path("/vol")
    (vol_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (vol_dir / "logs").mkdir(parents=True, exist_ok=True)
    (vol_dir / "models").mkdir(parents=True, exist_ok=True)

    # Symlink checkpoints and logs into the persistent Modal Volume
    for name in ("checkpoints", "logs"):
        link_path = rl_dir / name
        if link_path.is_symlink() or link_path.exists():
            link_path.unlink()
        link_path.symlink_to(vol_dir / name)

    # 1. Train Worker 2 (SAC Seed 101, --dr, v2_main.yaml)
    train_cmd = [
        sys.executable,
        "training/train.py",
        "--config",
        "training/configs/v2_main.yaml",
        "--algo",
        "sac",
        "--seed",
        "101",
        "--dr",
        "--n-envs",
        str(n_envs),
        "--device",
        "cuda" if cuda_ok else "cpu",
        "--total-timesteps",
        str(total_timesteps),
    ]
    if resume_relpath:
        train_cmd.extend(["--resume", str(vol_dir / resume_relpath)])

    # Periodic volume commit every 120s so checkpoints/logs survive interruptions
    stop_commit = threading.Event()

    def _periodic_commit() -> None:
        while not stop_commit.wait(120.0):
            try:
                volume.commit()
            except Exception as exc:  # noqa: BLE001
                print(f"[Modal] Periodic volume.commit() warning: {exc}", flush=True)

    commit_thread = threading.Thread(target=_periodic_commit, daemon=True)
    commit_thread.start()
    try:
        _run_cmd(train_cmd, cwd=str(rl_dir))
    finally:
        stop_commit.set()
        commit_thread.join(timeout=5.0)
        volume.commit()

    ckpt_dir = vol_dir / "checkpoints" / RUN_NAME
    best_model = ckpt_dir / "best_model.zip"
    final_model = ckpt_dir / "final_model.zip"
    onnx_out = vol_dir / "models" / "inspect_policy_s101.onnx"

    results: dict[str, Any] = {
        "run_name": RUN_NAME,
        "gpu": gpu_name,
        "total_timesteps": total_timesteps,
        "n_envs": n_envs,
    }

    # 2. Deterministic 30-episode evaluation (oil_rig, --no-dr, seeds 1000..1029)
    for label, model_file in (("best", best_model), ("final", final_model)):
        if model_file.exists():
            out_json = ckpt_dir / f"eval_{label}_s101.json"
            _run_cmd(
                [
                    sys.executable,
                    "training/eval_worker.py",
                    "--model",
                    str(model_file),
                    "--algo",
                    "sac",
                    "--episodes",
                    str(eval_episodes),
                    "--seed-start",
                    "1000",
                    "--no-dr",
                    "--device",
                    "cpu",
                    "--output-json",
                    str(out_json),
                ],
                cwd=str(rl_dir),
            )
            summary = json.loads(out_json.read_text(encoding="utf-8"))
            summary.pop("per_episode", None)
            results[f"eval_{label}"] = summary

    # 3. Export best_model.zip -> inspect_policy_s101.onnx + verify
    export_src = best_model if best_model.exists() else final_model
    if export_src.exists():
        _run_cmd(
            [
                sys.executable,
                "training/export_onnx.py",
                "--model",
                str(export_src),
                "--algo",
                "sac",
                "--output",
                str(onnx_out),
            ],
            cwd=str(rl_dir),
        )
        onnx_eval_json = ckpt_dir / "eval_onnx_s101.json"
        _run_cmd(
            [
                sys.executable,
                "training/eval_worker.py",
                "--model",
                str(onnx_out),
                "--config",
                "training/configs/v2_main.yaml",
                "--episodes",
                str(eval_episodes),
                "--seed-start",
                "1000",
                "--no-dr",
                "--output-json",
                str(onnx_eval_json),
            ],
            cwd=str(rl_dir),
        )
        onnx_summary = json.loads(onnx_eval_json.read_text(encoding="utf-8"))
        onnx_summary.pop("per_episode", None)
        results["eval_onnx"] = onnx_summary
        results["onnx_bytes"] = onnx_out.read_bytes()

    elapsed_min = round((time.time() - t0) / 60.0, 2)
    results["elapsed_minutes"] = elapsed_min
    (ckpt_dir / "modal_summary.json").write_text(
        json.dumps({k: v for k, v in results.items() if k != "onnx_bytes"}, indent=2),
        encoding="utf-8",
    )
    volume.commit()
    print(f"\n[Modal] Done in {elapsed_min} min! Volume '{VOLUME_NAME}' committed.", flush=True)
    return results


@app.local_entrypoint()
def main(
    total_timesteps: int = 1_200_000,
    n_envs: int = 20,
    eval_episodes: int = 30,
    resume_relpath: str = "",
    wait: bool = False,
) -> None:
    if not wait:
        call = train_worker2_sac_s101.spawn(
            total_timesteps=total_timesteps,
            n_envs=n_envs,
            eval_episodes=eval_episodes,
            resume_relpath=resume_relpath,
        )
        print(f"[Modal] Spawned detached job: {call.object_id}")
        print(
            "[Modal] CLI will now exit cleanly while H100 continues running in the cloud.\n"
            f"        Download ONNX when done:\n"
            f"          modal volume get {VOLUME_NAME} models/inspect_policy_s101.onnx "
            f"ros2_ws/src/auv_autonomy/models/inspect_policy_s101.onnx"
        )
        return

    res = train_worker2_sac_s101.remote(
        total_timesteps=total_timesteps,
        n_envs=n_envs,
        eval_episodes=eval_episodes,
        resume_relpath=resume_relpath,
    )
    onnx_bytes = res.pop("onnx_bytes", None)
    if onnx_bytes:
        local_onnx = (
            REPO_ROOT / "ros2_ws" / "src" / "auv_autonomy" / "models" / "inspect_policy_s101.onnx"
        )
        local_onnx.parent.mkdir(parents=True, exist_ok=True)
        local_onnx.write_bytes(onnx_bytes)
        print(f"[Local] Saved ONNX model to {local_onnx}")

    print("\n[Summary]")
    print(json.dumps(res, indent=2))

