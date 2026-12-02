"""Synthesize and verify clean SFT training data via OpenRouter / Nebius Token Factory + Firecrawl grounding."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from patchguard.data.decontaminate import check_contamination
from patchguard.generator import generate_tasks
from patchguard.verifier import verify_completion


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
    *,
    base_url: str,
    api_key: str,
    model: str,
) -> str | None:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)
    prompt = task["user_prompt"]
    if grounding_excerpt:
        prompt += f"\nReference remediation guidance:\n{grounding_excerpt[:1500]}\n"
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": task["system_prompt"]},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=1800,
    )
    return resp.choices[0].message.content


def build_sft_dataset(
    *,
    n_train: int,
    seed: int,
    output_path: Path,
    grounding_path: Path | None = None,
    provider: str = "reference",
    model: str = "qwen/qwen3-coder",
) -> dict[str, Any]:
    """Generate train tasks, optionally synthesize patches with OpenRouter/Nebius, and filter via verifier."""
    train_tasks = [t.to_dict() for t in generate_tasks("train", n=n_train, seed=seed)]
    val_tasks = [t.to_dict() for t in generate_tasks("val", n=32, seed=seed + 1)]
    test_tasks = [t.to_dict() for t in generate_tasks("test", n=64, seed=seed + 2)]
    fresh_tasks = [t.to_dict() for t in generate_tasks("fresh", n=64, seed=seed + 3)]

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

    kept_rows: list[dict[str, Any]] = []
    rejected = 0

    for idx, task in enumerate(train_tasks):
        excerpt = grounding_docs[idx % len(grounding_docs)] if grounding_docs else ""
        if provider == "reference":
            candidate = f"```python\n{task['reference_patch'].rstrip()}\n```"
            source_tag = "parametric_reference"
        else:
            raw = _synthesize_with_llm(task, excerpt, base_url=base_url, api_key=api_key, model=model)
            candidate = raw or ""
            source_tag = f"{provider}:{model}"

        verdict = verify_completion(task, candidate)
        if verdict["clean_pass"]:
            kept_rows.append(_format_sft_row(task, candidate, source_tag))
        else:
            rejected += 1

    max_jaccard = 0.85 if provider == "reference" else 0.45
    decontam = check_contamination(kept_rows, val_tasks + test_tasks + fresh_tasks, max_jaccard=max_jaccard)
    if not decontam["clean"]:
        raise RuntimeError(f"Contamination check failed: {decontam}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in kept_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {"kept": len(kept_rows), "rejected": rejected, "decontamination": decontam}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified, decontaminated PatchGuard SFT dataset.")
    parser.add_argument("--n-train", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--provider", choices=("reference", "openrouter", "nebius"), default="reference")
    parser.add_argument("--model", default="qwen/qwen3-coder")
    parser.add_argument("--grounding", type=Path, default=Path("patchguard/local_data/firecrawl_grounding.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("patchguard/local_data/sft_train.jsonl"))
    args = parser.parse_args()

    summary = build_sft_dataset(
        n_train=args.n_train,
        seed=args.seed,
        output_path=args.output,
        grounding_path=args.grounding,
        provider=args.provider,
        model=args.model,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
