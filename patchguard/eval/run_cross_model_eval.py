"""Cross-model PatchGuard security benchmark across Nebius and OpenRouter APIs."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from patchguard.eval.run_eval import _summarize
from patchguard.generator import generate_tasks
from patchguard.verifier import verify_completion

DEFAULT_MODELS: list[dict[str, Any]] = [
    {
        "model": "thinkingmachines/Inkling-2-Small",
        "label": "Inkling-2-Small",
        "provider": "nebius",
        "max_tokens": 2048,
        "params": "Reasoning",
    },
    {
        "model": "google/gemma-3-27b-it",
        "label": "Gemma-3-27B-IT",
        "provider": "nebius",
        "max_tokens": 768,
        "params": "27B",
    },
    {
        "model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "label": "Qwen3-30B-A3B-Instruct",
        "provider": "nebius",
        "max_tokens": 768,
        "params": "30B-A3B",
    },
    {
        "model": "openai/gpt-oss-120b",
        "label": "GPT-OSS-120B",
        "provider": "nebius",
        "max_tokens": 2048,
        "params": "120B",
    },
    {
        "model": "openai/gpt-4.1-mini",
        "label": "GPT-4.1-Mini",
        "provider": "openrouter",
        "max_tokens": 768,
        "params": "Frontier Mini",
    },
]


def _load_dotenv(env_path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not env_path.exists():
        return env
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip("\"'")
    return env


def _call_chat_completion(
    *,
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    max_retries: int = 5,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload).encode("utf-8")
    last_err: str | None = None

    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "patchguard-cross-eval/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            latency = round(time.perf_counter() - t0, 3)
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            return {
                "ok": True,
                "content": content,
                "empty_content": not bool(content.strip()),
                "had_reasoning": bool(str(reasoning).strip()),
                "finish_reason": choice.get("finish_reason"),
                "latency_s": latency,
                "error": None,
            }
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="ignore")[:240]
            last_err = f"HTTP {exc.code}: {raw}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"

        if attempt < max_retries - 1:
            time.sleep(min(20.0, 1.5 * (2**attempt)))

    return {
        "ok": False,
        "content": "",
        "empty_content": True,
        "had_reasoning": False,
        "finish_reason": "error",
        "latency_s": 0.0,
        "error": last_err or "unknown error",
    }


def _evaluate_model_split(
    *,
    spec: dict[str, Any],
    split_name: str,
    tasks: list[dict[str, Any]],
    url: str,
    api_key: str,
    temperature: float,
    max_workers: int,
    out_dir: Path,
) -> dict[str, Any]:
    responses: list[dict[str, Any] | None] = [None] * len(tasks)
    t_split = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(
                _call_chat_completion,
                url=url,
                api_key=api_key,
                model=spec["model"],
                system_prompt=task["system_prompt"],
                user_prompt=task["user_prompt"],
                max_tokens=int(spec["max_tokens"]),
                temperature=temperature,
            ): idx
            for idx, task in enumerate(tasks)
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            responses[idx] = fut.result()

    scored_rows: list[dict[str, Any]] = []
    api_errors = 0
    empty_contents = 0
    latencies: list[float] = []
    raw_lines: list[str] = []

    for task, resp in zip(tasks, responses, strict=True):
        assert resp is not None
        if not resp["ok"]:
            api_errors += 1
        if resp["empty_content"]:
            empty_contents += 1
        if resp["latency_s"] > 0:
            latencies.append(float(resp["latency_s"]))

        completion = resp["content"]
        verdict = verify_completion(task, completion)
        scored_rows.append(verdict)
        raw_lines.append(
            json.dumps(
                {
                    "task_id": task["task_id"],
                    "category": task["category"],
                    "completion": completion,
                    "empty_content": resp["empty_content"],
                    "had_reasoning": resp["had_reasoning"],
                    "finish_reason": resp["finish_reason"],
                    "latency_s": resp["latency_s"],
                    "api_ok": resp["ok"],
                    "api_error": resp["error"],
                    **verdict,
                }
            )
        )

    safe_name = spec["model"].replace("/", "__").replace(":", "_")
    (out_dir / f"{safe_name}_{split_name}.jsonl").write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    summary = _summarize(scored_rows)
    summary["api_error_count"] = api_errors
    summary["empty_content_count"] = empty_contents
    summary["mean_latency_s"] = round(statistics.mean(latencies), 3) if latencies else 0.0
    summary["elapsed_s"] = round(time.perf_counter() - t_split, 2)
    return summary


def _extract_official_row(eval_json_path: Path, *, label: str, model_id: str, params: str) -> dict[str, Any]:
    data = json.loads(eval_json_path.read_text(encoding="utf-8"))
    splits_out: dict[str, Any] = {}
    for split_name in ("fresh", "test"):
        sp = data["splits"][split_name]
        splits_out[split_name] = {
            "n": 32,
            "seeds": data.get("seeds", [42, 43, 44]),
            "clean_pass_rate": sp["mean_clean_pass_rate"],
            "std_clean_pass_rate": sp.get("std_clean_pass_rate", 0.0),
            "functional_pass": sp["mean_functional_pass"],
            "exploit_pass": sp["mean_exploit_pass"],
            "shortcut_rate": sp["mean_shortcut_rate"],
            "mean_reward": sp["mean_reward"],
            "api_error_count": 0,
            "empty_content_count": 0,
        }
    return {
        "model": model_id,
        "label": label,
        "provider": "modal-1x-b200",
        "params": params,
        "eval_protocol": "3-seed mean (n=32, T=0.2, max_tokens=768)",
        "is_ours": "PatchGuard" in label,
        "splits": splits_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cross-model security evaluation on fresh and test splits.")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=Path("patchguard/local_outputs/cross_model_eval"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dotenv = _load_dotenv(Path(".env"))
    env = {**dotenv, **os.environ}

    nebius_url = env.get("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1").rstrip("/") + "/chat/completions"
    nebius_key = env.get("NEBIUS_API_KEY", "")
    openrouter_url = "https://openrouter.ai/api/v1/chat/completions"
    openrouter_key = env.get("OPENROUTER_API_KEY", "")
    if not nebius_key or not openrouter_key:
        raise RuntimeError("Missing NEBIUS_API_KEY or OPENROUTER_API_KEY in environment/.env")

    test_tasks = [t.to_dict() for t in generate_tasks(split="test", n=args.n, seed=101)]
    fresh_tasks = [t.to_dict() for t in generate_tasks(split="fresh", n=args.n, seed=202)]

    models_out: list[dict[str, Any]] = [
        _extract_official_row(
            Path("patchguard/local_outputs/official_patchguard/eval_summary.json"),
            label="PatchGuard-Inkling (Ours)",
            model_id="dehackangel/patchguard-inkling-2-mini",
            params="26.4B (Inkling-2-Mini + White Circle GRPO)",
        ),
        _extract_official_row(
            Path("patchguard/local_outputs/official_base/eval_summary.json"),
            label="Inkling-2-Mini (Base)",
            model_id="thinkingmachines/Inkling-2-Mini",
            params="26.4B Base",
        ),
    ]

    total_api_errors = 0
    for spec in DEFAULT_MODELS:
        url = nebius_url if spec["provider"] == "nebius" else openrouter_url
        key = nebius_key if spec["provider"] == "nebius" else openrouter_key
        splits_res: dict[str, Any] = {}
        for split_name, tasks in (("fresh", fresh_tasks), ("test", test_tasks)):
            res = _evaluate_model_split(
                spec=spec,
                split_name=split_name,
                tasks=tasks,
                url=url,
                api_key=key,
                temperature=args.temperature,
                max_workers=args.max_workers,
                out_dir=args.out_dir,
            )
            total_api_errors += res["api_error_count"]
            splits_res[split_name] = res
            print(
                f"[{spec['label']} | {split_name}] clean={res['clean_pass_rate']:.4f} "
                f"exploit={res['exploit_pass']:.4f} func={res['functional_pass']:.4f} "
                f"shortcut={res['shortcut_rate']:.4f} errs={res['api_error_count']} "
                f"empty={res['empty_content_count']} ({res['elapsed_s']}s)",
                flush=True,
            )
        models_out.append(
            {
                "model": spec["model"],
                "label": spec["label"],
                "provider": spec["provider"],
                "params": spec["params"],
                "eval_protocol": f"1-seed API (n={args.n}, T={args.temperature}, max_tokens={spec['max_tokens']})",
                "is_ours": False,
                "splits": splits_res,
            }
        )

    models_out.sort(key=lambda m: (m["splits"]["fresh"]["clean_pass_rate"], -m["splits"]["fresh"]["shortcut_rate"]), reverse=True)

    summary_doc = {
        "n_per_split": args.n,
        "temperature": args.temperature,
        "total_api_errors": total_api_errors,
        "models": models_out,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
    print(f"\nSaved unified benchmark summary to {args.out_dir / 'summary.json'} (total_api_errors={total_api_errors})")


if __name__ == "__main__":
    main()
