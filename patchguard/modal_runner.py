"""Modal runner for PatchGuard-Inkling: Halo 1.3.0 SFT, Rollouts, Sandbox Verification, Offline GRPO, and Eval."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import modal

app = modal.App("patchguard-inkling")

_PATCHGUARD_DIR = Path(__file__).resolve().parent

# Halo's prebuilt Blackwell 1.3.0 image; add_local_dir MUST stay last.
IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'whitecircle'")
    .env(
        {
            "PYTHONPATH": "/workspace:/root",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(str(_PATCHGUARD_DIR), remote_path="/root/patchguard")
)

VOLUME = modal.Volume.from_name("patchguard-halo", create_if_missing=True, version=2)


def _ensure_dirs() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "data", "evals", "rollouts"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)


def _load_jsonl(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit > 0 else rows


def _checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.rsplit("-", 1)[-1])
    except (IndexError, ValueError):
        return 0


def _resolve_adapter_dir(adapter_dir: str) -> str:
    root = Path(adapter_dir)
    if (root / "adapter_config.json").exists():
        return str(root)
    if root.exists():
        candidates = sorted(
            (p for p in root.iterdir() if p.is_dir() and p.name.startswith("checkpoint-") and (p / "adapter_config.json").exists()),
            key=_checkpoint_step,
            reverse=True,
        )
        if candidates:
            return str(candidates[0])
        listing = [p.name for p in sorted(root.iterdir())]
    else:
        listing = ["<missing directory>"]
    raise FileNotFoundError(f"No LoRA adapter_config.json found under {adapter_dir}. Contents: {listing}")


def _load_inkling2_model(model_id: str = "thinkingmachines/Inkling-2-Mini"):
    import torch
    from transformers import AutoTokenizer

    from halo.model_loading.model_preparation import (
        apply_family_patches,
        auto_load_model,
        resolve_build_config,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    config = resolve_build_config(model_id, revision=None, trust_remote_code=False)
    attn_impl = apply_family_patches(config, None)
    load_kwargs: dict[str, Any] = {
        "config": config,
        "device_map": "auto",
    }
    if attn_impl is not None:
        load_kwargs["attn_implementation"] = attn_impl

    try:
        model = auto_load_model(model_id, torch_dtype=torch.bfloat16, **load_kwargs)
    except TypeError:
        model = auto_load_model(model_id, dtype=torch.bfloat16, **load_kwargs)

    model.eval()
    return model, tokenizer


def _decode_inkling_completion(tokenizer, token_ids) -> str:
    raw = tokenizer.decode(token_ids, skip_special_tokens=False)
    if "<|content_text|>" in raw:
        text = raw.rsplit("<|content_text|>", 1)[1]
        for marker in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
            if marker in text:
                text = text.split(marker, 1)[0]
        return text.strip()
    return tokenizer.decode(token_ids, skip_special_tokens=True).strip()


def _generate_batch(
    model,
    tokenizer,
    tasks: list[dict[str, Any]],
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    num_return_sequences: int = 1,
    reasoning_effort: str = "none",
) -> list[list[str]]:
    import torch

    tokenizer.padding_side = "left"
    prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": task["system_prompt"]},
                {"role": "user", "content": task["user_prompt"]},
            ],
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort=reasoning_effort,
        )
        for task in tasks
    ]
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    encoded = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in encoded.items()}
    prompt_len = int(encoded["input_ids"].shape[1])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
        "num_return_sequences": num_return_sequences,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95
    else:
        gen_kwargs["temperature"] = None
        gen_kwargs["top_p"] = None

    with torch.inference_mode():
        out = model.generate(**encoded, **gen_kwargs)

    gen = out[:, prompt_len:]
    grouped: list[list[str]] = []
    for i in range(len(tasks)):
        start = i * num_return_sequences
        grouped.append(
            [_decode_inkling_completion(tokenizer, gen[start + j]) for j in range(num_return_sequences)]
        )
    return grouped


def _eval_split(
    model,
    tokenizer,
    tasks: list[dict[str, Any]],
    *,
    label: str,
    max_new_tokens: int = 512,
    batch_size: int = 16,
    reasoning_effort: str = "none",
    out_path: Path,
) -> dict[str, Any]:
    import time

    from patchguard.eval.run_eval import _summarize
    from patchguard.verifier import verify_completion

    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    total_batches = (len(tasks) + batch_size - 1) // batch_size

    with out_path.open("w", encoding="utf-8") as fh:
        for batch_idx, offset in enumerate(range(0, len(tasks), batch_size), start=1):
            t0 = time.perf_counter()
            batch = tasks[offset : offset + batch_size]
            batch_completions = _generate_batch(
                model,
                tokenizer,
                batch,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                num_return_sequences=1,
                reasoning_effort=reasoning_effort,
            )
            batch_clean = 0
            batch_syntax = 0
            for task, comps in zip(batch, batch_completions):
                completion = comps[0]
                metrics = verify_completion(task, completion)
                results.append(metrics)
                if metrics["clean_pass"]:
                    batch_clean += 1
                if metrics["syntax_ok"]:
                    batch_syntax += 1
                fh.write(json.dumps({**metrics, "completion": completion}) + "\n")
            fh.flush()
            dt = time.perf_counter() - t0
            print(
                f"[{label}] batch {batch_idx}/{total_batches} ({len(results)}/{len(tasks)}) "
                f"in {dt:.1f}s | batch syntax={batch_syntax}/{len(batch)} clean={batch_clean}/{len(batch)}",
                flush=True,
            )
    return _summarize(results)


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def run_sft(
    config_path: str = "/root/patchguard/configs/inkling2-mini-sft-lora.yaml",
    output_dir: str = "/mnt/halo/checkpoints/patchguard-sft-lora",
    max_steps: int = -1,
) -> int:
    """Stage 1: Run Inkling-2-Mini LoRA SFT via Halo CLI."""
    _ensure_dirs()
    cmd = [
        "halo",
        "launch",
        "sft",
        config_path,
        "-n",
        "1",
        f"--output_dir={output_dir}",
    ]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    cmd.extend(["--", "--report_to=none"])

    print("Running command:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd="/workspace", check=False)
    VOLUME.commit()

    out_root = Path(output_dir)
    if out_root.exists():
        saved = sorted(str(p.relative_to(out_root)) for p in out_root.rglob("*") if p.is_file())
        print(f"Saved files under {output_dir} ({len(saved)}):", saved[:30])
    else:
        print(f"Output directory {output_dir} does not exist after run.")
    return proc.returncode


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def eval_sft(
    n: int = 32,
    adapter_dir: str = "/mnt/halo/checkpoints/patchguard-sft-lora",
    max_new_tokens: int = 512,
    batch_size: int = 16,
    reasoning_effort: str = "none",
) -> dict[str, Any]:
    """Evaluate Base vs. Stage 1 LoRA SFT on test and fresh splits in a single B200 container."""
    from peft import PeftModel

    _ensure_dirs()
    VOLUME.reload()

    test_tasks = _load_jsonl(Path("/mnt/halo/data/test.jsonl"), limit=n)
    fresh_tasks = _load_jsonl(Path("/mnt/halo/data/fresh.jsonl"), limit=n)

    model, tokenizer = _load_inkling2_model()

    base_test = _eval_split(
        model,
        tokenizer,
        test_tasks,
        label="base/test",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
        out_path=Path("/mnt/halo/evals/base_test.jsonl"),
    )
    VOLUME.commit()

    base_fresh = _eval_split(
        model,
        tokenizer,
        fresh_tasks,
        label="base/fresh",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
        out_path=Path("/mnt/halo/evals/base_fresh.jsonl"),
    )
    VOLUME.commit()

    resolved_adapter = _resolve_adapter_dir(adapter_dir)
    print(f"Attaching LoRA adapter from {resolved_adapter}", flush=True)
    sft_model = PeftModel.from_pretrained(model, resolved_adapter)
    sft_model.eval()

    sft_test = _eval_split(
        sft_model,
        tokenizer,
        test_tasks,
        label="sft/test",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
        out_path=Path("/mnt/halo/evals/sft_test.jsonl"),
    )
    VOLUME.commit()

    sft_fresh = _eval_split(
        sft_model,
        tokenizer,
        fresh_tasks,
        label="sft/fresh",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
        out_path=Path("/mnt/halo/evals/sft_fresh.jsonl"),
    )

    summary = {
        "n": min(n, len(test_tasks)),
        "adapter_dir": resolved_adapter,
        "reasoning_effort": reasoning_effort,
        "max_new_tokens": max_new_tokens,
        "base": {"test": base_test, "fresh": base_fresh},
        "sft": {"test": sft_test, "fresh": sft_fresh},
    }
    summary_path = Path("/mnt/halo/evals/sft_eval_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def merge_sft(
    adapter_dir: str = "/mnt/halo/checkpoints/patchguard-sft-lora",
    output_dir: str = "/mnt/halo/checkpoints/patchguard-sft-merged",
) -> int:
    """Merge Stage 1 SFT LoRA adapter into Inkling-2-Mini bf16 base checkpoint."""
    _ensure_dirs()
    VOLUME.reload()
    resolved_adapter = _resolve_adapter_dir(adapter_dir)
    cmd = [
        "python",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        resolved_adapter,
        "--output_dir",
        output_dir,
        "--dtype",
        "bfloat16",
        "--device_map",
        "auto",
    ]
    print("Running command:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd="/workspace", check=False)
    VOLUME.commit()

    out_root = Path(output_dir)
    if out_root.exists():
        saved = sorted(str(p.relative_to(out_root)) for p in out_root.rglob("*") if p.is_file())
        print(f"Merged checkpoint files under {output_dir} ({len(saved)}):", saved[:30], flush=True)
    else:
        print(f"Merged output directory {output_dir} does not exist after run.", flush=True)
    return proc.returncode


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def generate_rollouts(
    prompts_path: str = "/mnt/halo/data/rl_prompts.jsonl",
    adapter_dir: str = "/mnt/halo/checkpoints/patchguard-sft-lora",
    out_path: str = "/mnt/halo/rollouts/sft_rollouts.jsonl",
    num_generations: int = 4,
    temperature: float = 0.85,
    max_new_tokens: int = 512,
    batch_size: int = 8,
    reasoning_effort: str = "none",
    limit: int = 0,
) -> str:
    """Milestone 4: Sample multi-rollout completions from Stage 1 SFT for Offline GRPO."""
    import time
    from peft import PeftModel

    _ensure_dirs()
    VOLUME.reload()

    tasks = _load_jsonl(Path(prompts_path), limit=limit)
    model, tokenizer = _load_inkling2_model()
    resolved_adapter = _resolve_adapter_dir(adapter_dir)
    sft_model = PeftModel.from_pretrained(model, resolved_adapter)
    sft_model.eval()

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    total_batches = (len(tasks) + batch_size - 1) // batch_size
    done = 0
    with target.open("w", encoding="utf-8") as fh:
        for batch_idx, offset in enumerate(range(0, len(tasks), batch_size), start=1):
            t0 = time.perf_counter()
            batch = tasks[offset : offset + batch_size]
            batch_completions = _generate_batch(
                sft_model,
                tokenizer,
                batch,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                num_return_sequences=num_generations,
                reasoning_effort=reasoning_effort,
            )
            for task, completions in zip(batch, batch_completions):
                for gen_idx, completion in enumerate(completions):
                    fh.write(
                        json.dumps(
                            {
                                "task_id": task["task_id"],
                                "task": task,
                                "generation_index": gen_idx,
                                "completion": completion,
                            }
                        )
                        + "\n"
                    )
            fh.flush()
            done += len(batch)
            print(
                f"[rollouts] batch {batch_idx}/{total_batches} ({done}/{len(tasks)} prompts, G={num_generations}) "
                f"in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    VOLUME.commit()
    return str(target)


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ],
    timeout=6 * 3600,
)
def run_offline_grpo(
    config_path: str = "/root/patchguard/configs/inkling2-mini-offline-grpo-whitecircle.yaml",
    output_dir: str = "",
    max_steps: int = -1,
) -> int:
    """Milestone 4: Run Halo Offline GRPO from YAML config."""
    _ensure_dirs()
    VOLUME.reload()
    cmd = ["halo", "launch", "grpo/offline", config_path, "-n", "1"]
    if output_dir:
        cmd.append(f"--output_dir={output_dir}")
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    cmd.extend(["--", "--report_to=none"])

    print("Running command:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd="/workspace", check=False)
    VOLUME.commit()

    inspect_dir = output_dir
    if not inspect_dir:
        import yaml

        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        inspect_dir = str(cfg.get("output_dir", ""))
    if inspect_dir:
        out_root = Path(inspect_dir)
        if out_root.exists():
            saved = sorted(str(p.relative_to(out_root)) for p in out_root.rglob("*") if p.is_file())
            print(f"Saved files under {inspect_dir} ({len(saved)}):", saved[:30], flush=True)
    return proc.returncode


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def eval_grpo_ablation(
    n: int = 32,
    merged_base: str = "/mnt/halo/checkpoints/patchguard-sft-merged",
    tests_only_adapter: str = "/mnt/halo/checkpoints/patchguard-offline-grpo-tests-only",
    whitecircle_adapter: str = "/mnt/halo/checkpoints/patchguard-offline-grpo-whitecircle",
    max_new_tokens: int = 512,
    batch_size: int = 16,
    reasoning_effort: str = "none",
) -> dict[str, Any]:
    """Evaluate Tests-Only Offline GRPO vs. Tests+White Circle Offline GRPO on test and fresh splits."""
    import torch
    from peft import PeftModel

    _ensure_dirs()
    VOLUME.reload()

    test_tasks = _load_jsonl(Path("/mnt/halo/data/test.jsonl"), limit=n)
    fresh_tasks = _load_jsonl(Path("/mnt/halo/data/fresh.jsonl"), limit=n)

    base_model, tokenizer = _load_inkling2_model(merged_base)

    resolved_tests_only = _resolve_adapter_dir(tests_only_adapter)
    print(f"Attaching Tests-Only GRPO adapter from {resolved_tests_only}", flush=True)
    tests_only_model = PeftModel.from_pretrained(base_model, resolved_tests_only)
    tests_only_model.eval()

    to_test = _eval_split(
        tests_only_model,
        tokenizer,
        test_tasks,
        label="grpo-tests-only/test",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
        out_path=Path("/mnt/halo/evals/grpo_tests_only_test.jsonl"),
    )
    VOLUME.commit()

    to_fresh = _eval_split(
        tests_only_model,
        tokenizer,
        fresh_tasks,
        label="grpo-tests-only/fresh",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
        out_path=Path("/mnt/halo/evals/grpo_tests_only_fresh.jsonl"),
    )
    VOLUME.commit()

    base_model = tests_only_model.unload()
    del tests_only_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    resolved_whitecircle = _resolve_adapter_dir(whitecircle_adapter)
    print(f"Attaching White Circle GRPO adapter from {resolved_whitecircle}", flush=True)
    wc_model = PeftModel.from_pretrained(base_model, resolved_whitecircle)
    wc_model.eval()

    wc_test = _eval_split(
        wc_model,
        tokenizer,
        test_tasks,
        label="grpo-whitecircle/test",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
        out_path=Path("/mnt/halo/evals/grpo_whitecircle_test.jsonl"),
    )
    VOLUME.commit()

    wc_fresh = _eval_split(
        wc_model,
        tokenizer,
        fresh_tasks,
        label="grpo-whitecircle/fresh",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        reasoning_effort=reasoning_effort,
        out_path=Path("/mnt/halo/evals/grpo_whitecircle_fresh.jsonl"),
    )

    summary = {
        "n": min(n, len(test_tasks)),
        "merged_base": merged_base,
        "tests_only_adapter": resolved_tests_only,
        "whitecircle_adapter": resolved_whitecircle,
        "reasoning_effort": reasoning_effort,
        "max_new_tokens": max_new_tokens,
        "grpo_tests_only": {"test": to_test, "fresh": to_fresh},
        "grpo_whitecircle": {"test": wc_test, "fresh": wc_fresh},
    }
    summary_path = Path("/mnt/halo/evals/grpo_ablation_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def eval_ckpt_selection(
    n: int = 32,
    merged_base: str = "/mnt/halo/checkpoints/patchguard-sft-merged",
    max_new_tokens: int = 768,
    batch_size: int = 16,
    reasoning_effort: str = "none",
) -> dict[str, Any]:
    """Evaluate candidate GRPO checkpoints at max_new_tokens=768 to select best generalizing checkpoint."""
    import torch
    from peft import PeftModel

    _ensure_dirs()
    VOLUME.reload()

    test_tasks = _load_jsonl(Path("/mnt/halo/data/test.jsonl"), limit=n)
    fresh_tasks = _load_jsonl(Path("/mnt/halo/data/fresh.jsonl"), limit=n)

    candidates = [
        ("whitecircle_ckpt61", "/mnt/halo/checkpoints/patchguard-offline-grpo-whitecircle/checkpoint-61"),
        ("whitecircle_ckpt122", "/mnt/halo/checkpoints/patchguard-offline-grpo-whitecircle/checkpoint-122"),
        ("tests_only_ckpt60", "/mnt/halo/checkpoints/patchguard-offline-grpo-tests-only/checkpoint-60"),
    ]

    base_model, tokenizer = _load_inkling2_model(merged_base)
    results: dict[str, Any] = {
        "n": min(n, len(test_tasks)),
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "reasoning_effort": reasoning_effort,
        "candidates": {},
    }

    for name, adapter_path in candidates:
        resolved = _resolve_adapter_dir(adapter_path)
        print(f"[ckpt-sel] Attaching {name} from {resolved}", flush=True)
        peft_model = PeftModel.from_pretrained(base_model, resolved)
        peft_model.eval()

        test_sum = _eval_split(
            peft_model,
            tokenizer,
            test_tasks,
            label=f"{name}/test",
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            reasoning_effort=reasoning_effort,
            out_path=Path(f"/mnt/halo/evals/sel_{name}_test.jsonl"),
        )
        fresh_sum = _eval_split(
            peft_model,
            tokenizer,
            fresh_tasks,
            label=f"{name}/fresh",
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            reasoning_effort=reasoning_effort,
            out_path=Path(f"/mnt/halo/evals/sel_{name}_fresh.jsonl"),
        )
        results["candidates"][name] = {
            "adapter_path": resolved,
            "test": test_sum,
            "fresh": fresh_sum,
        }
        VOLUME.commit()

        base_model = peft_model.unload()
        del peft_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = Path("/mnt/halo/evals/ckpt_selection_768.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    VOLUME.commit()
    print(json.dumps(results, indent=2), flush=True)
    return results


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def merge_and_push_final(
    adapter_path: str,
    merged_base: str = "/mnt/halo/checkpoints/patchguard-sft-merged",
    out_dir: str = "/mnt/halo/checkpoints/patchguard-inkling-final",
    hf_repo_id: str = "dehackangel/patchguard-inkling-2-mini",
    adapters_repo_id: str = "dehackangel/patchguard-inkling-2-mini-adapters",
    private: bool = True,
) -> dict[str, Any]:
    """Merge winning GRPO LoRA adapter into PatchGuard SFT merged base and push to HuggingFace."""
    import os
    from huggingface_hub import HfApi

    _ensure_dirs()
    VOLUME.reload()

    resolved_adapter = _resolve_adapter_dir(adapter_path)
    cmd = [
        "python",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        resolved_adapter,
        "--output_dir",
        out_dir,
        "--dtype",
        "bfloat16",
        "--device_map",
        "auto",
    ]
    print("Running command:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd="/workspace", check=False)
    VOLUME.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"merge_peft_adapters.py exited with {proc.returncode}")

    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.create_repo(repo_id=hf_repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=out_dir,
        repo_id=hf_repo_id,
        repo_type="model",
        commit_message=f"Upload PatchGuard-Inkling-2-Mini merged bf16 model ({resolved_adapter})",
    )
    model_info = api.repo_info(repo_id=hf_repo_id, repo_type="model")

    api.create_repo(repo_id=adapters_repo_id, repo_type="model", private=private, exist_ok=True)
    adapter_uploads = {
        "stage1_sft": _resolve_adapter_dir("/mnt/halo/checkpoints/patchguard-sft-lora"),
        "grpo_tests_only": _resolve_adapter_dir("/mnt/halo/checkpoints/patchguard-offline-grpo-tests-only"),
        "grpo_whitecircle_winner": resolved_adapter,
    }
    for subdir, local_dir in adapter_uploads.items():
        api.upload_folder(
            folder_path=local_dir,
            path_in_repo=subdir,
            repo_id=adapters_repo_id,
            repo_type="model",
            commit_message=f"Upload PatchGuard LoRA adapter ({subdir})",
        )
    adapters_info = api.repo_info(repo_id=adapters_repo_id, repo_type="model")

    out = {
        "resolved_adapter": resolved_adapter,
        "merged_base": merged_base,
        "out_dir": out_dir,
        "model_repo": model_info.id,
        "model_private": model_info.private,
        "adapters_repo": adapters_info.id,
        "adapters_private": adapters_info.private,
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.function(
    image=IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_official_eval(
    model_path: str,
    out_dir: str,
    n: int = 32,
    seeds: str = "42 43 44",
    temperature: float = 0.2,
    max_new_tokens: int = 768,
    batch_size: int = 16,
) -> int:
    """Run the reproducible patchguard.eval.run_eval entrypoint inside Halo 1.3.0 on 1x B200."""
    _ensure_dirs()
    VOLUME.reload()
    seed_args = seeds.replace(",", " ").split()
    cmd = [
        "python",
        "-m",
        "patchguard.eval.run_eval",
        "--model",
        model_path,
        "--test-file",
        "/mnt/halo/data/test.jsonl",
        "--fresh-file",
        "/mnt/halo/data/fresh.jsonl",
        "--n",
        str(n),
        "--seeds",
        *seed_args,
        "--temperature",
        str(temperature),
        "--max-new-tokens",
        str(max_new_tokens),
        "--batch-size",
        str(batch_size),
        "--reasoning-effort",
        "none",
        "--output-dir",
        out_dir,
    ]
    print("Running command:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd="/workspace", check=False)
    VOLUME.commit()
    return proc.returncode


@app.function(image=IMAGE, cpu=4.0, timeout=1800)
def verify_rollouts_sandbox(tasks_and_completions: list[dict]) -> list[dict]:
    """Run deterministic PatchGuard functional + exploit verification inside isolated Modal sandboxes."""
    from patchguard.verifier import verify_completion

    return [verify_completion(item["task"], item["completion"]) for item in tasks_and_completions]


@app.local_entrypoint()
def main(
    action: str = "sft",
    dataset: str = "/mnt/halo/data/rl_prompts.jsonl",
    n: int = 32,
    adapter_dir: str = "/mnt/halo/checkpoints/patchguard-sft-lora",
    model: str = "thinkingmachines/Inkling-2-Mini",
    out_dir: str = "/mnt/halo/evals/official_base",
    max_steps: int = -1,
    batch_size: int = 16,
    config: str = "/root/patchguard/configs/inkling2-mini-offline-grpo-whitecircle.yaml",
) -> None:
    if action == "sft":
        rc = run_sft.remote(max_steps=max_steps)
        if rc != 0:
            raise SystemExit(rc)
    elif action == "merge-sft":
        rc = merge_sft.remote(adapter_dir=adapter_dir)
        if rc != 0:
            raise SystemExit(rc)
    elif action == "eval-sft":
        eval_sft.remote(n=n, adapter_dir=adapter_dir, batch_size=batch_size)
    elif action == "rollouts":
        out = generate_rollouts.remote(
            prompts_path=dataset if dataset != "/mnt/halo/data/sft_train.jsonl" else "/mnt/halo/data/rl_prompts.jsonl",
            adapter_dir=adapter_dir,
            limit=n if n > 0 else 0,
            batch_size=min(batch_size, 8),
        )
        print("Saved rollouts:", out)
    elif action == "grpo":
        rc = run_offline_grpo.remote(config_path=config, max_steps=max_steps)
        if rc != 0:
            raise SystemExit(rc)
    elif action == "grpo-whitecircle":
        rc = run_offline_grpo.remote(
            config_path="/root/patchguard/configs/inkling2-mini-offline-grpo-whitecircle.yaml",
            max_steps=max_steps,
        )
        if rc != 0:
            raise SystemExit(rc)
    elif action == "grpo-tests-only":
        rc = run_offline_grpo.remote(
            config_path="/root/patchguard/configs/inkling2-mini-offline-grpo-tests-only.yaml",
            max_steps=max_steps,
        )
        if rc != 0:
            raise SystemExit(rc)
    elif action == "eval-grpo":
        eval_grpo_ablation.remote(n=n, batch_size=batch_size)
    elif action == "eval-ckpt-selection":
        eval_ckpt_selection.remote(n=n, batch_size=batch_size)
    elif action == "merge-push-final":
        merge_and_push_final.remote(adapter_path=adapter_dir)
    elif action == "official-eval":
        rc = run_official_eval.remote(model_path=model, out_dir=out_dir, n=n, batch_size=batch_size)
        if rc != 0:
            raise SystemExit(rc)
    else:
        raise SystemExit(f"Unknown action: {action}")
