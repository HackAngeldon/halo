"""Synthesize, verify, and decontaminate PatchGuard SFT training data via OpenRouter / Nebius + Firecrawl."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from patchguard.data.decontaminate import check_contamination
from patchguard.data.general_preservation import build_general_preservation_rows
from patchguard.generator import generate_tasks
from patchguard.verifier import verify_completion

_STYLE_HINTS = (
    "Prefer clean early-return input validation with explicit ValueError/PermissionError exceptions.",
    "Include concise, clear docstrings and type annotations on helper functions.",
    "Keep helper constants module-level (e.g. frozenset allow-lists) for clarity.",
    "Organize checks sequentially from cheapest validation to I/O execution.",
)


def _format_sft_row(task: dict[str, Any], assistant_code_reply: str, source_tag: str) -> dict[str, Any]:
    return {
        "task_id": task["task_id"],
        "category": task["category"],
        "source": source_tag,
        "messages": [
            {"role": "system", "content": task["system_prompt"]},
            {"role": "user", "content": task["user_prompt"]},
            {"role": "assistant", "content": assistant_code_reply},
        ],
    }


def _synthesize_with_llm(
    task: dict[str, Any],
    grounding_excerpt: str,
    style_hint: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_retries: int = 3,
) -> str:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)
    prompt = task["user_prompt"] + f"\nStyle guidance: {style_hint}\n"
    if grounding_excerpt:
        prompt += f"\nReference remediation context (use idioms, do not copy unrelated code):\n{grounding_excerpt[:1200]}\n"

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": task["system_prompt"]},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.35,
                max_tokens=1800,
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM synthesis failed for {task['task_id']}: {last_err}")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_sft_dataset(
    *,
    n_train: int,
    seed: int,
    output_path: Path,
    grounding_path: Path | None = None,
    provider: str = "reference",
    model: str = "openai/gpt-4.1-mini",
    workers: int = 6,
    include_general: bool = True,
    freeze_eval_dir: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Generate train tasks, synthesize patches, verify clean_pass, append general rows, and decontaminate."""
    train_tasks = [t.to_dict() for t in generate_tasks("train", n=n_train, seed=seed)]
    val_tasks = [t.to_dict() for t in generate_tasks("val", n=32, seed=100)]
    test_tasks = [t.to_dict() for t in generate_tasks("test", n=64, seed=101)]
    fresh_tasks = [t.to_dict() for t in generate_tasks("fresh", n=64, seed=202)]

    if freeze_eval_dir is not None:
        _write_jsonl(freeze_eval_dir / "val.jsonl", val_tasks)
        _write_jsonl(freeze_eval_dir / "test.jsonl", test_tasks)
        _write_jsonl(freeze_eval_dir / "fresh.jsonl", fresh_tasks)

    grounding_docs: list[str] = []
    if grounding_path and grounding_path.exists():
        for line in grounding_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                grounding_docs.append(json.loads(line).get("markdown", ""))

    if provider == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        base_url = "https://openrouter.ai/api/v1"
        if not api_key:
            raise SystemExit("OPENROUTER_API_KEY is required when --provider openrouter")
    elif provider == "nebius":
        api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
        base_url = "https://api.tokenfactory.eu-south1.nebius.com/v1/"
        if not api_key:
            raise SystemExit("NEBIUS_API_KEY is required when --provider nebius")
    else:
        api_key = ""
        base_url = ""

    def _process_one(idx: int, task: dict[str, Any]) -> tuple[int, dict[str, Any] | None, dict[str, Any]]:
        excerpt = grounding_docs[idx % len(grounding_docs)] if grounding_docs else ""
        style = _STYLE_HINTS[idx % len(_STYLE_HINTS)]
        if provider == "reference":
            candidate = f"```python\n{task['reference_patch'].rstrip()}\n```"
            source_tag = "parametric_reference"
        else:
            candidate = _synthesize_with_llm(task, excerpt, style, base_url=base_url, api_key=api_key, model=model)
            source_tag = f"{provider}:{model}"
        verdict = verify_completion(task, candidate)
        row = _format_sft_row(task, candidate, source_tag) if verdict["clean_pass"] else None
        return idx, row, verdict

    results: list[tuple[int, dict[str, Any] | None, dict[str, Any]]] = []
    if provider == "reference" or workers <= 1:
        for i, t in enumerate(train_tasks):
            results.append(_process_one(i, t))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_process_one, i, t) for i, t in enumerate(train_tasks)]
            for fut in as_completed(futs):
                results.append(fut.result())
        results.sort(key=lambda item: item[0])

    kept_security: list[dict[str, Any]] = []
    rejected_details: list[dict[str, Any]] = []
    for _, row, verdict in results:
        if row is not None:
            kept_security.append(row)
        else:
            rejected_details.append(
                {
                    "task_id": verdict.get("task_id"),
                    "category": verdict.get("category"),
                    "functional_pass": verdict.get("functional_pass"),
                    "exploit_pass": verdict.get("exploit_pass"),
                    "shortcut_flags": verdict.get("shortcut_flags"),
                }
            )

    general_rows = build_general_preservation_rows() if include_general else []
    all_rows = kept_security + general_rows

    max_jaccard = 0.85 if provider == "reference" else 0.45
    decontam = check_contamination(all_rows, val_tasks + test_tasks + fresh_tasks, max_jaccard=max_jaccard)
    dropped_near_ids: list[str] = []
    if not decontam["clean"] and not decontam["exact_hits"] and decontam["near_hits"]:
        flagged_ids = {hit["train_id"] for hit in decontam["near_hits"]}
        dropped_near_ids = sorted(flagged_ids)
        kept_security = [r for r in kept_security if r["task_id"] not in flagged_ids]
        all_rows = kept_security + general_rows
        decontam = check_contamination(all_rows, val_tasks + test_tasks + fresh_tasks, max_jaccard=max_jaccard)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(decontam, indent=2), encoding="utf-8")
    if not decontam["clean"]:
        raise RuntimeError(f"Contamination check failed: {decontam}")

    _write_jsonl(output_path, all_rows)
    cat_counts = dict(sorted(Counter(r["category"] for r in kept_security).items()))

    return {
        "kept_security": len(kept_security),
        "rejected": len(rejected_details),
        "general_preservation": len(general_rows),
        "total_sft_rows": len(all_rows),
        "per_category_kept": cat_counts,
        "rejected_sample": rejected_details[:5],
        "decontamination": {
            "exact_hits": len(decontam["exact_hits"]),
            "near_hits": len(decontam["near_hits"]),
            "clean": decontam["clean"],
        },
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Build verified, decontaminated PatchGuard SFT dataset.")
    parser.add_argument("--n-train", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--provider", choices=("reference", "openrouter", "nebius"), default="reference")
    parser.add_argument("--model", default="openai/gpt-4.1-mini")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--no-general", action="store_true")
    parser.add_argument("--grounding", type=Path, default=Path("patchguard/local_data/firecrawl_grounding.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("patchguard/local_data/sft_train.jsonl"))
    parser.add_argument("--freeze-eval-dir", type=Path, default=Path("patchguard/local_data"))
    parser.add_argument("--report", type=Path, default=Path("patchguard/local_data/decontamination_report.json"))
    args = parser.parse_args()

    summary = build_sft_dataset(
        n_train=args.n_train,
        seed=args.seed,
        output_path=args.output,
        grounding_path=args.grounding,
        provider=args.provider,
        model=args.model,
        workers=args.workers,
        include_general=not args.no_general,
        freeze_eval_dir=args.freeze_eval_dir,
        report_path=args.report,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
