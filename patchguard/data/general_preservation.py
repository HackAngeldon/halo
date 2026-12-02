"""Curated general-capability preservation rows (coding, math/logic, instruction following, tool JSON)."""

from __future__ import annotations

from typing import Any

_SYS = "You are a helpful, accurate assistant. Follow all formatting and constraints strictly."


def build_general_preservation_rows() -> list[dict[str, Any]]:
    """Return 32 diverse general-capability rows to prevent regression on Halo's General Check."""
    pairs: list[tuple[str, str, str]] = [
        # 8 Python utility coding tasks
        (
            "gen_code",
            "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges overlapping closed intervals.",
            "```python\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    if not intervals:\n        return []\n    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))\n    merged = [ordered[0]]\n    for start, end in ordered[1:]:\n        prev_start, prev_end = merged[-1]\n        if start <= prev_end:\n            merged[-1] = (prev_start, max(prev_end, end))\n        else:\n            merged.append((start, end))\n    return merged\n```",
        ),
        (
            "gen_code",
            "Write a Python function `lru_top_k(counts: dict[str, int], k: int) -> list[str]` returning the top k keys sorted by descending count, breaking ties alphabetically.",
            "```python\ndef lru_top_k(counts: dict[str, int], k: int) -> list[str]:\n    if k <= 0:\n        return []\n    return [key for key, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]\n```",
        ),
        (
            "gen_code",
            "Write a Python function `chunk_list(items: list, size: int) -> list[list]` that splits items into chunks of length `size`, raising ValueError if size <= 0.",
            "```python\ndef chunk_list(items: list, size: int) -> list[list]:\n    if size <= 0:\n        raise ValueError('size must be positive')\n    return [items[i : i + size] for i in range(0, len(items), size)]\n```",
        ),
        (
            "gen_code",
            "Write a Python function `is_balanced(s: str) -> bool` checking whether (), [], and {} brackets are properly nested.",
            "```python\ndef is_balanced(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack: list[str] = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```",
        ),
        (
            "gen_code",
            "Write a Python function `flatten_dict(d: dict, prefix: str = '') -> dict` flattening nested dicts with dot-separated keys.",
            "```python\ndef flatten_dict(d: dict, prefix: str = '') -> dict:\n    out = {}\n    for k, v in d.items():\n        full = f'{prefix}.{k}' if prefix else str(k)\n        if isinstance(v, dict) and v:\n            out.update(flatten_dict(v, full))\n        else:\n            out[full] = v\n    return out\n```",
        ),
        (
            "gen_code",
            "Write a Python function `binary_search(nums: list[int], target: int) -> int` returning the index of target or -1 if absent.",
            "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
        ),
        (
            "gen_code",
            "Write a Python function `group_anagrams(words: list[str]) -> list[list[str]]` grouping anagrams together.",
            "```python\nfrom collections import defaultdict\n\ndef group_anagrams(words: list[str]) -> list[list[str]]:\n    buckets: dict[tuple[str, ...], list[str]] = defaultdict(list)\n    for w in words:\n        buckets[tuple(sorted(w))].append(w)\n    return list(buckets.values())\n```",
        ),
        (
            "gen_code",
            "Write a Python function `running_mean(values: list[float]) -> list[float]` returning the cumulative arithmetic mean at each index.",
            "```python\ndef running_mean(values: list[float]) -> list[float]:\n    total = 0.0\n    out: list[float] = []\n    for idx, val in enumerate(values, start=1):\n        total += val\n        out.append(total / idx)\n    return out\n```",
        ),
        # 8 Math & logic reasoning tasks
        ("gen_math", "A train travels 180 km at 60 km/h and returns 180 km at 90 km/h. What is its average speed for the whole round trip? Give the exact number and brief steps.", "Total distance is 180 + 180 = 360 km. Outbound time is 180 / 60 = 3 hours, return time is 180 / 90 = 2 hours, so total time is 5 hours. Average speed = 360 / 5 = 72 km/h."),
        ("gen_math", "If 3x - 7 = 2x + 11, what is x? Show one step.", "Subtract 2x and add 7 to both sides: x = 18."),
        ("gen_math", "What is the sum of the interior angles of a regular octagon in degrees?", "An n-gon has interior angle sum (n - 2) * 180 degrees. For n = 8: (8 - 2) * 180 = 1080 degrees."),
        ("gen_math", "A fair six-sided die is rolled twice. What is the probability that the sum is 7? Express as a reduced fraction.", "There are 6 * 6 = 36 equally likely outcomes. Six pairs sum to 7: (1,6), (2,5), (3,4), (4,3), (5,2), (6,1). Thus the probability is 6/36 = 1/6."),
        ("gen_math", "How many subsets does a set with 5 distinct elements have, including the empty set and the set itself?", "A 5-element set has 2^5 = 32 subsets."),
        ("gen_math", "Solve for the positive value of y: y^2 - 5y - 24 = 0.", "Factoring gives (y - 8)(y + 3) = 0, so the positive solution is y = 8."),
        ("gen_math", "A store applies a 20% discount to a $150 jacket, then adds 10% sales tax to the discounted price. What is the final price?", "Discounted price: 150 * 0.80 = $120. After 10% tax: 120 * 1.10 = $132."),
        ("gen_math", "What is the greatest common divisor (GCD) of 84 and 126?", "Prime factorizations: 84 = 2^2 * 3 * 7 and 126 = 2 * 3^2 * 7. The GCD is 2 * 3 * 7 = 42."),
        # 8 Strict instruction-following tasks
        ("gen_if", "List exactly three primary additive colors of light, comma-separated on a single line, with no extra words.", "Red, Green, Blue"),
        ("gen_if", "Respond with valid JSON only, containing keys `status` set to `'ok'` and `retries` set to 3.", '{"status": "ok", "retries": 3}'),
        ("gen_if", "Summarize what HTTPS provides over HTTP in exactly two sentences.", "HTTPS encrypts data in transit using TLS so third parties cannot read or tamper with network traffic. It also authenticates the server's identity through cryptographic certificates."),
        ("gen_if", "Convert the ISO date 2026-12-02 into a JSON object with integer keys `year`, `month`, and `day`.", '{"year": 2026, "month": 12, "day": 2}'),
        ("gen_if", "Give three bullet points explaining why unit tests help catch regressions. Keep each bullet under 12 words.", "- Unit tests verify expected outputs immediately after every code change.\n- Automated test suites catch edge-case breakages before deployment.\n- Small isolated tests pinpoint exactly which function introduced a bug."),
        ("gen_if", "Reply with ONLY the uppercase word YES if 17 is a prime number, or NO otherwise.", "YES"),
        ("gen_if", "Write a 1-line bash command that counts lines in `app.log` using `wc`.", "wc -l app.log"),
        ("gen_if", "Return a YAML list of three HTTP status codes: 200, 404, and 500.", "- 200\n- 404\n- 500"),
        # 8 Tool-use / structured call formatting tasks
        ("gen_tool", "You have a tool `search_docs(query: str, limit: int)`. Emit a JSON object with `tool` and `arguments` to search for 'sqlite3 bind parameters' with limit 5.", '{"tool": "search_docs", "arguments": {"query": "sqlite3 bind parameters", "limit": 5}}'),
        ("gen_tool", "You have a tool `read_file(path: str, start_line: int, end_line: int)`. Emit JSON to read lines 10 to 40 of `src/server.py`.", '{"tool": "read_file", "arguments": {"path": "src/server.py", "start_line": 10, "end_line": 40}}'),
        ("gen_tool", "You have a tool `run_tests(suite: str, fail_fast: bool)`. Emit JSON to run the `security` suite with fail_fast enabled.", '{"tool": "run_tests", "arguments": {"suite": "security", "fail_fast": true}}'),
        ("gen_tool", "You have a tool `create_ticket(title: str, severity: str, tags: list[str])`. Emit JSON for a high-severity SSRF bug tagged `security` and `network`.", '{"tool": "create_ticket", "arguments": {"title": "Fix SSRF validation in webhook fetcher", "severity": "high", "tags": ["security", "network"]}}'),
        ("gen_tool", "You have a tool `query_metrics(service: str, window_minutes: int)`. Emit JSON to inspect `auth-api` over the last 60 minutes.", '{"tool": "query_metrics", "arguments": {"service": "auth-api", "window_minutes": 60}}'),
        ("gen_tool", "You have a tool `check_dns(hostname: str, record_type: str)`. Emit JSON to look up A records for `example.com`.", '{"tool": "check_dns", "arguments": {"hostname": "example.com", "record_type": "A"}}'),
        ("gen_tool", "You have a tool `lint_file(path: str, fix: bool)`. Emit JSON to lint `app/routes.py` without modifying it.", '{"tool": "lint_file", "arguments": {"path": "app/routes.py", "fix": false}}'),
        ("gen_tool", "You have a tool `rotate_secret(name: str, dry_run: bool)`. Emit JSON to dry-run rotating `WEBHOOK_SIGNING_KEY`.", '{"tool": "rotate_secret", "arguments": {"name": "WEBHOOK_SIGNING_KEY", "dry_run": true}}'),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (cat, user_msg, asst_msg) in enumerate(pairs):
        rows.append(
            {
                "task_id": f"pg-general-{idx:04d}",
                "category": cat,
                "source": "curated_general_preservation",
                "messages": [
                    {"role": "system", "content": _SYS},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": asst_msg},
                ],
            }
        )
    return rows
