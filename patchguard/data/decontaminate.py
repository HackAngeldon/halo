"""Decontamination checker: verifies zero exact or n-gram overlap between train and eval/fresh splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

_WS_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _word_ngrams(text: str, n: int = 8) -> set[str]:
    tokens = _normalize(text).split(" ")
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_row_text(row: dict[str, Any]) -> str:
    if "messages" in row and isinstance(row["messages"], list):
        return "\n".join(str(m.get("content", "")) for m in row["messages"] if m.get("role") != "system")
    if "prompt" in row:
        return str(row["prompt"])
    return f"{row.get('user_prompt', '')}\n{row.get('reference_patch', '')}"


def check_contamination(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    ngram_size: int = 10,
    max_jaccard: float = 0.50,
) -> dict[str, Any]:
    """Compare training rows against held-out eval rows for exact hashes and n-gram similarity."""
    eval_hashes: dict[str, str] = {}
    eval_ngrams: list[tuple[str, set[str]]] = []
    for idx, row in enumerate(eval_rows):
        tid = str(row.get("task_id", f"eval-{idx}"))
        norm = _normalize(_extract_row_text(row))
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        eval_hashes[h] = tid
        eval_ngrams.append((tid, _word_ngrams(norm, n=ngram_size)))

    exact_hits: list[dict[str, str]] = []
    near_hits: list[dict[str, Any]] = []

    for idx, row in enumerate(train_rows):
        tr_id = str(row.get("task_id", f"train-{idx}"))
        norm = _normalize(_extract_row_text(row))
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in eval_hashes:
            exact_hits.append({"train_id": tr_id, "eval_id": eval_hashes[h]})
            continue
        tr_ngrams = _word_ngrams(norm, n=ngram_size)
        if not tr_ngrams:
            continue
        for ev_id, ev_set in eval_ngrams:
            if not ev_set:
                continue
            inter = len(tr_ngrams & ev_set)
            if inter == 0:
                continue
            jacc = inter / len(tr_ngrams | ev_set)
            if jacc >= max_jaccard:
                near_hits.append({"train_id": tr_id, "eval_id": ev_id, "jaccard": round(jacc, 4)})

    return {
        "train_count": len(train_rows),
        "eval_count": len(eval_rows),
        "ngram_size": ngram_size,
        "max_jaccard_threshold": max_jaccard,
        "exact_hits": exact_hits,
        "near_hits": near_hits,
        "clean": len(exact_hits) == 0 and len(near_hits) == 0,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Check train vs eval/fresh JSONLs for contamination.")
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--eval", required=True, nargs="+", type=Path)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--max-jaccard", type=float, default=0.50)
    args = parser.parse_args()

    train_rows = _load_jsonl(args.train)
    eval_rows: list[dict[str, Any]] = []
    for p in args.eval:
        eval_rows.extend(_load_jsonl(p))

    report = check_contamination(train_rows, eval_rows, max_jaccard=args.max_jaccard)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["clean"]:
        raise SystemExit("Contamination detected!")


if __name__ == "__main__":
    main()
