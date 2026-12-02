"""Modal runner for PatchGuard-Inkling: Halo 1.3.0 SFT, Rollouts, Sandbox Verification, Offline GRPO, and Eval."""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("patchguard-inkling")

# Halo's prebuilt Blackwell / Hopper 1.3.0 image (select B200 or H200)
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace:/mnt/halo/repo",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir("patchguard", remote_path="/mnt/halo/patchguard_src")
)

VOLUME = modal.Volume.from_name("patchguard-halo", create_if_missing=True, version=2)


def _ensure_dirs() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "data", "evals"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def smoke_test_inkling2(dataset_volume_path: str = "/mnt/halo/data/sft_train.jsonl") -> int:
    """Run a 4-step Inkling-2-Mini LoRA SFT smoke test to verify memory, speed, and checkpoint saving."""
    import os
    import whitehalo as wh

    _ensure_dirs()
    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        base="/workspace/examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml",
        overrides=(
            wh.ConfigEntry(key="dataset", value=[dataset_volume_path]),
            wh.ConfigEntry(key="max_steps", value=4),
            wh.ConfigEntry(key="output_dir", value="/mnt/halo/checkpoints/smoke-inkling2-mini"),
            wh.ConfigEntry(key="save_strategy", value="steps"),
            wh.ConfigEntry(key="save_steps", value=4),
            wh.ConfigEntry(key="eval_strategy", value="no"),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    res = wh.sft(cfg)
    VOLUME.commit()
    return res.returncode


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def run_sft(
    dataset_volume_path: str = "/mnt/halo/data/sft_train.jsonl",
    output_dir: str = "/mnt/halo/checkpoints/patchguard-sft-lora",
    max_steps: int = -1,
    epochs: float = 2.0,
) -> int:
    """Stage 1: Run Inkling-2-Mini LoRA SFT via Halo."""
    import os
    import whitehalo as wh

    _ensure_dirs()
    os.chdir("/workspace")
    entries = [
        wh.ConfigEntry(key="dataset", value=[dataset_volume_path]),
        wh.ConfigEntry(key="output_dir", value=output_dir),
        wh.ConfigEntry(key="num_train_epochs", value=epochs),
        wh.ConfigEntry(key="report_to", value="none"),
    ]
    if max_steps > 0:
        entries.append(wh.ConfigEntry(key="max_steps", value=max_steps))

    cfg = wh.InlineConfig(base="/mnt/halo/patchguard_src/configs/inkling2-mini-sft-lora.yaml", overrides=tuple(entries))
    res = wh.sft(cfg)
    VOLUME.commit()
    return res.returncode


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def run_offline_grpo(
    dataset_volume_path: str = "/mnt/halo/data/offline_grpo_whitecircle.jsonl",
    base_model: str = "/mnt/halo/checkpoints/patchguard-sft-merged",
    output_dir: str = "/mnt/halo/checkpoints/patchguard-offline-grpo-whitecircle",
    config_path: str = "/mnt/halo/patchguard_src/configs/inkling2-mini-offline-grpo-whitecircle.yaml",
) -> int:
    """Stage 3: Run Halo Offline GRPO on verified + White Circle-scored rollouts."""
    import os
    import whitehalo as wh

    _ensure_dirs()
    os.chdir("/workspace")
    cfg = wh.InlineConfig(
        base=config_path,
        overrides=(
            wh.ConfigEntry(key="model_name_or_path", value=base_model),
            wh.ConfigEntry(key="dataset", value=[dataset_volume_path]),
            wh.ConfigEntry(key="output_dir", value=output_dir),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    res = wh.grpo_offline(cfg)
    VOLUME.commit()
    return res.returncode


@app.function(image=IMAGE, cpu=4.0, timeout=1800)
def verify_rollouts_sandbox(tasks_and_completions: list[dict]) -> list[dict]:
    """Run deterministic PatchGuard functional + exploit verification inside isolated Modal sandboxes."""
    import sys

    sys.path.insert(0, "/mnt/halo/patchguard_src/..")
    from patchguard.verifier import verify_completion

    return [verify_completion(item["task"], item["completion"]) for item in tasks_and_completions]


@app.local_entrypoint()
def main(action: str = "smoke", dataset: str = "/mnt/halo/data/sft_train.jsonl") -> None:
    if action == "smoke":
        rc = smoke_test_inkling2.remote(dataset_volume_path=dataset)
    elif action == "sft":
        rc = run_sft.remote(dataset_volume_path=dataset)
    elif action == "grpo":
        rc = run_offline_grpo.remote(dataset_volume_path=dataset)
    else:
        raise SystemExit(f"Unknown action: {action}")
    if rc != 0:
        raise SystemExit(rc)
