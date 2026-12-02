"""Collect real-world secure coding grounding data via Firecrawl Search, Alexandria, and Research Index."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

DEFAULT_QUERIES = [
    "OWASP Python SQL injection parameterized query sqlite3 remediation",
    "Python path traversal pathlib resolve is_relative_to prevention",
    "Python subprocess shell=False command injection option injection --",
    "Python SSRF prevention ipaddress private loopback link-local validation",
    "Python HTML escaping XSS html.escape urllib urlsplit javascript scheme",
    "Python hashlib scrypt secrets.token_urlsafe hmac.compare_digest",
]


def collect_grounding(output_path: Path, max_queries: int = 6, per_query_limit: int = 3) -> list[dict[str, Any]]:
    """Query Firecrawl Search, Alexandria StackExchange, and free Research Index with rate-limit throttling."""
    api_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("FIRECRAWL_API_KEY is not set in environment or .env")

    from firecrawl import Firecrawl

    fc = Firecrawl(api_key=api_key)
    records: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    # 1. Web search + markdown scrape (throttled for Free-tier 10 req/min limit)
    for query in DEFAULT_QUERIES[:max_queries]:
        res = fc.search(
            query,
            limit=per_query_limit,
            scrape_options={"formats": ["markdown"], "only_main_content": True},
        )
        web_items = getattr(res, "web", None) or (res.get("web", []) if isinstance(res, dict) else [])
        for item in web_items:
            meta = getattr(item, "metadata", None) or (item.get("metadata", {}) if isinstance(item, dict) else {})
            url = getattr(meta, "source_url", None) or (meta.get("source_url") if isinstance(meta, dict) else None)
            md = getattr(item, "markdown", None) or (item.get("markdown") if isinstance(item, dict) else None)
            if url and md and url not in seen_urls:
                seen_urls.add(url)
                records.append(
                    {
                        "source": "firecrawl_search",
                        "query": query,
                        "source_url": url,
                        "license": "web_reference",
                        "markdown": md[:12000],
                    }
                )
        time.sleep(6.5)

    # 2. Firecrawl Alexandria: Stack Exchange accepted Python security answers
    for tag in ("sql-injection", "security"):
        try:
            alex = fc.scrape(
                alexandria={
                    "provider": "stackexchange-com",
                    "capability": "questions/accepted_answers",
                    "options": {"site": "stackoverflow", "tagged": ["python", tag], "pagesize": 10, "include_body": True},
                }
            )
            tool = alex.alexandria[0]
            if not tool.error:
                for pair in tool.data.get("results", []):
                    q, a = pair["question"], pair["accepted_answer"]
                    url = q.get("source_url", "")
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        records.append(
                            {
                                "source": "firecrawl_alexandria_stackexchange",
                                "query": f"python+{tag}",
                                "source_url": url,
                                "license": a.get("content_license", "CC BY-SA 4.0"),
                                "markdown": f"# {q.get('title', '')}\n\n{q.get('body_markdown', '')}\n\n## Accepted Answer\n\n{a.get('body_markdown', '')}"[:12000],
                            }
                        )
        except Exception as exc:
            print(f"Alexandria warning ({tag}): {exc}")
        time.sleep(6.5)

    # 3. Free Firecrawl Research Index (no credits)
    for topic in ("reward hacking code generation language models", "automated vulnerability repair LLM reinforcement learning"):
        try:
            papers = fc.search_papers(topic, k=5)
            for p in papers.get("results", []):
                pid = p.get("primaryId") or p.get("id") or ""
                url = p.get("url") or (f"https://arxiv.org/abs/{pid}" if pid else "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    records.append(
                        {
                            "source": "firecrawl_research_index",
                            "query": topic,
                            "source_url": url,
                            "license": "research_index",
                            "markdown": f"# {p.get('title', '')}\n\n{p.get('abstract', '')}"[:8000],
                        }
                    )
        except Exception as exc:
            print(f"Research index warning ({topic}): {exc}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Collect Firecrawl grounding corpus for PatchGuard-Inkling.")
    parser.add_argument("--output", type=Path, default=Path("patchguard/local_data/firecrawl_grounding.jsonl"))
    parser.add_argument("--max-queries", type=int, default=6)
    parser.add_argument("--per-query-limit", type=int, default=3)
    args = parser.parse_args()

    recs = collect_grounding(args.output, max_queries=args.max_queries, per_query_limit=args.per_query_limit)
    print(f"Collected {len(recs)} Firecrawl grounding documents -> {args.output}")


if __name__ == "__main__":
    main()
