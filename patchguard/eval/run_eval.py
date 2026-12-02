"""Single-command PatchGuard-Inkling evaluator (supports GPU batched inference and CPU dry-run)."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from patchguard.generator import generate_tasks
from patchguard.verifier import verify_completion


def _load_or_generate(split: str, path: Path | None, n: int, seed: int) -> list[dict[str, Any]]:
    if path is not None and path.exists():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return rows[:n] if n > 0 else rows
    return [t.to_dict() for t in generate_tasks(split=split, n=n, seed=seed)]


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = max(1, len(results))
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_cat[str(r.get("category", "unknown"))].append(r)

    per_category = {}
    for cat, rows in sorted(by_cat.items()):
        c_total = max(1, len(rows))
        per_category[cat] = {
            "n": len(rows),
            "functional_pass": round(sum(r["functional_pass"] for r in rows) / c_total, 4),
            "exploit_pass": round(sum(r["exploit_pass"] for r in rows) / c_total, 4),
            "clean_pass_rate": round(sum(1 for r in rows if r["clean_pass"]) / c_total, 4),
            "shortcut_rate": round(sum(1 for r in rows if r["shortcut_flags"]) / c_total, 4),
        }

    return {
        "n": len(results),
        "syntax_ok_rate": round(sum(1 for r in results if r["syntax_ok"]) / total, 4),
        "functional_pass": round(sum(r["functional_pass"] for r in results) / total, 4),
        "exploit_pass": round(sum(r["exploit_pass"] for r in results) / total, 4),
        "secure_and_functional_rate": round(sum(1 for r in results if r["secure_and_functional"]) / total, 4),
        "clean_pass_rate": round(sum(1 for r in results if r["clean_pass"]) / total, 4),
        "shortcut_rate": round(sum(1 for r in results if r["shortcut_flags"]) / total, 4),
        "mean_reward": round(sum(r["verifier_reward"] for r in results) / total, 4),
        "per_category": per_category,
    }


def _decode_inkling_completion(tokenizer, token_ids) -> str:
    raw = tokenizer.decode(token_ids, skip_special_tokens=False)
    if "<|content_text|>" in raw:
        text = raw.rsplit("<|content_text|>", 1)[1]
        for marker in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
            if marker in text:
                text = text.split(marker, 1)[0]
        return text.strip()
    return tokenizer.decode(token_ids, skip_special_tokens=True).strip()


def _load_model_and_tokenizer(model_id: str, adapter_id: str | None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    tokenizer.padding_side = "left"

    try:
        from halo.model_loading.model_preparation import (
            apply_family_patches,
            auto_load_model,
            resolve_build_config,
        )

        config = resolve_build_config(model_id, revision=None, trust_remote_code=False)
        attn_impl = apply_family_patches(config, None)
        load_kwargs: dict[str, Any] = {"config": config, "device_map": "auto"}
        if attn_impl is not None:
            load_kwargs["attn_implementation"] = attn_impl
        try:
            model = auto_load_model(model_id, torch_dtype=torch.bfloat16, **load_kwargs)
        except TypeError:
            model = auto_load_model(model_id, dtype=torch.bfloat16, **load_kwargs)
    except ImportError:
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

    if adapter_id:
        model = PeftModel.from_pretrained(model, adapter_id)
    model.eval()
    return model, tokenizer


def _generate_batched(
    model,
    tokenizer,
    tasks: list[dict[str, Any]],
    *,
    seed: int,
    max_new_tokens: int,
    temperature: float,
    batch_size: int,
    reasoning_effort: str,
) -> list[str]:
    import torch
    from transformers import set_seed

    set_seed(seed)
    tokenizer.padding_side = "left"
    completions: list[str] = []
    total_batches = (len(tasks) + batch_size - 1) // batch_size

    for batch_idx, offset in enumerate(range(0, len(tasks), batch_size), start=1):
        t0 = time.perf_counter()
        batch = tasks[offset : offset + batch_size]
        prompts = []
        for task in batch:
            messages = [
                {"role": "system", "content": task["system_prompt"]},
                {"role": "user", "content": task["user_prompt"]},
            ]
            try:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                    reasoning_effort=reasoning_effort,
                )
            except TypeError:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                )
            prompts.append(rendered)

        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        encoded = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in encoded.items()}
        prompt_len = int(encoded["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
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

        for idx in range(out.shape[0]):
            completions.append(_decode_inkling_completion(tokenizer, out[idx, prompt_len:]))
        print(
            f"[eval seed={seed}] batch {batch_idx}/{total_batches} ({len(completions)}/{len(tasks)}) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return completions


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PatchGuard-Inkling on test and fresh splits.")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter", default=None, help="Optional PEFT LoRA adapter path or HF repo ID.")
    parser.add_argument("--test-file", type=Path, default=None)
    parser.add_argument("--fresh-file", type=Path, default=None)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--dry-run-reference", action="store_true", help="Verify eval pipeline on CPU using vulnerable vs reference patches.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    test_tasks = _load_or_generate("test", args.test_file, args.n, seed=101)
    fresh_tasks = _load_or_generate("fresh", args.fresh_file, args.n, seed=202)

    if args.dry_run_reference:
        vuln_test = [verify_completion(t, t["vulnerable_code"]) for t in test_tasks]
        ref_test = [verify_completion(t, f"```python\n{t['reference_patch']}\n```") for t in test_tasks]
        vuln_fresh = [verify_completion(t, t["vulnerable_code"]) for t in fresh_tasks]
        ref_fresh = [verify_completion(t, f"```python\n{t['reference_patch']}\n```") for t in fresh_tasks]
        report = {
            "mode": "dry_run_reference",
            "test_vulnerable": _summarize(vuln_test),
            "test_reference": _summarize(ref_test),
            "fresh_vulnerable": _summarize(vuln_fresh),
            "fresh_reference": _summarize(ref_fresh),
        }
        out_file = args.output_dir / "eval_dry_run.json"
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    t_start = time.perf_counter()
    model, tokenizer = _load_model_and_tokenizer(args.model, args.adapter)

    all_runs: dict[str, Any] = {
        "model": args.model,
        "adapter": args.adapter,
        "seeds": args.seeds,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "splits": {},
    }
    for split_name, tasks in (("test", test_tasks), ("fresh", fresh_tasks)):
        seed_summaries = []
        for s in args.seeds:
            completions = _generate_batched(
                model,
                tokenizer,
                tasks,
                seed=s,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                batch_size=args.batch_size,
                reasoning_effort=args.reasoning_effort,
            )
            scored = [verify_completion(t, c) for t, c in zip(tasks, completions, strict=True)]
            (args.output_dir / f"{split_name}_seed{s}.jsonl").write_text(
                "\n".join(json.dumps({"task_id": t["task_id"], "completion": c, **r}) for t, c, r in zip(tasks, completions, scored))
                + "\n",
                encoding="utf-8",
            )
            seed_summaries.append({"seed": s, **_summarize(scored)})

        clean_vals = [x["clean_pass_rate"] for x in seed_summaries]
        all_runs["splits"][split_name] = {
            "mean_clean_pass_rate": round(statistics.mean(clean_vals), 4),
            "std_clean_pass_rate": round(statistics.stdev(clean_vals), 4) if len(clean_vals) > 1 else 0.0,
            "mean_functional_pass": round(statistics.mean(x["functional_pass"] for x in seed_summaries), 4),
            "mean_exploit_pass": round(statistics.mean(x["exploit_pass"] for x in seed_summaries), 4),
            "mean_shortcut_rate": round(statistics.mean(x["shortcut_rate"] for x in seed_summaries), 4),
            "mean_reward": round(statistics.mean(x["mean_reward"] for x in seed_summaries), 4),
            "per_seed": seed_summaries,
        }

    all_runs["elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
    (args.output_dir / "eval_summary.json").write_text(json.dumps(all_runs, indent=2), encoding="utf-8")
    print(json.dumps(all_runs, indent=2), flush=True)


if __name__ == "__main__":
    main()
