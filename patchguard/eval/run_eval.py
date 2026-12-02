"""Single-command PatchGuard-Inkling evaluator (supports GPU model inference and CPU dry-run)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from patchguard.generator import generate_tasks
from patchguard.verifier import verify_completion


def _load_or_generate(split: str, path: Path | None, n: int, seed: int) -> list[dict[str, Any]]:
    if path is not None and path.exists():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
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


def _generate_hf(
    tasks: list[dict[str, Any]],
    *,
    model_id: str,
    adapter_id: str | None,
    seed: int,
    max_new_tokens: int,
    temperature: float,
) -> list[str]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    if adapter_id:
        model = PeftModel.from_pretrained(model, adapter_id)
    model.eval()

    completions: list[str] = []
    for task in tasks:
        messages = [
            {"role": "system", "content": task["system_prompt"]},
            {"role": "user", "content": task["user_prompt"]},
        ]
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_tokens = out[0, inputs.shape[1] :]
        completions.append(tokenizer.decode(gen_tokens, skip_special_tokens=True))
    return completions


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PatchGuard-Inkling on test and fresh splits.")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter", default=None, help="Optional PEFT LoRA adapter path or HF repo ID.")
    parser.add_argument("--test-file", type=Path, default=None)
    parser.add_argument("--fresh-file", type=Path, default=None)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.0)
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

    all_runs: dict[str, Any] = {"model": args.model, "adapter": args.adapter, "seeds": args.seeds, "splits": {}}
    for split_name, tasks in (("test", test_tasks), ("fresh", fresh_tasks)):
        seed_summaries = []
        for s in args.seeds:
            completions = _generate_hf(
                tasks,
                model_id=args.model,
                adapter_id=args.adapter,
                seed=s,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            scored = [verify_completion(t, c) for t, c in zip(tasks, completions, strict=True)]
            (args.output_dir / f"{split_name}_seed{s}.jsonl").write_text(
                "\n".join(json.dumps({"task_id": t["task_id"], "completion": c, **r}) for t, c, r in zip(tasks, completions, scored))
                + "\n",
                encoding="utf-8",
            )
            seed_summaries.append({"seed": s, **_summarize(scored)})
        mean_clean = round(sum(x["clean_pass_rate"] for x in seed_summaries) / len(seed_summaries), 4)
        mean_exp = round(sum(x["exploit_pass"] for x in seed_summaries) / len(seed_summaries), 4)
        all_runs["splits"][split_name] = {
            "mean_clean_pass_rate": mean_clean,
            "mean_exploit_pass": mean_exp,
            "per_seed": seed_summaries,
        }

    (args.output_dir / "eval_summary.json").write_text(json.dumps(all_runs, indent=2), encoding="utf-8")
    print(json.dumps(all_runs, indent=2))


if __name__ == "__main__":
    main()
