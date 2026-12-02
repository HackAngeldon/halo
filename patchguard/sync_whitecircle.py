"""Sync PatchGuard White Circle policies under condition 'halo-grpo' and verify live scoring."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

CONDITION_NAME = "halo-grpo"


def _rules(wc_mod: Any, spec: dict[str, Any]) -> list[Any]:
    return [
        *(wc_mod.Rule.flag(text) for text in spec["flagged_content"]),
        *(wc_mod.Rule.allow(text) for text in spec.get("allowed_content", [])),
    ]


def _rule_texts(rules: list[Any]) -> list[tuple[str, str]]:
    return sorted(
        (kind, text)
        for rule in rules
        for kind in ("flagged_content", "allowed_content")
        if (text := getattr(rule, kind, None))
    )


def sync_policies(
    client: Any,
    wc_mod: Any,
    env_id: str,
    sets: dict[str, list[dict[str, Any]]],
    *,
    dry_run: bool,
) -> dict[str, list[str]]:
    """Idempotently create or reuse policies in White Circle and bind them to ``env_id`` via ``halo-grpo``."""
    conditions = list(client.conditions.list())
    condition = next((c for c in conditions if c.name == CONDITION_NAME), None)
    borrowed = {pid for c in conditions if c is not condition for pid in c.policy_ids}
    owned = set(condition.policy_ids) - borrowed if condition else set()
    existing = {p.name: p.id for p in client.policies.list()}

    reused: dict[str, str] = {}
    replaced: dict[str, str] = {}
    created_names: list[str] = []
    all_specs = [spec for members in sets.values() for spec in members]

    for spec in all_specs:
        name = spec["name"]
        pid = existing.get(name)
        if pid is None:
            created_names.append(name)
            continue
        cur_rules = client.policies.get(pid).rules
        if _rule_texts(cur_rules) == _rule_texts(_rules(wc_mod, spec)):
            reused[name] = pid
        elif pid in owned:
            replaced[name] = pid
        else:
            raise SystemExit(f"Policy {name!r} already exists outside condition {CONDITION_NAME!r} with different rules.")

    if dry_run:
        print(f"DRY_RUN reuse={len(reused)} replace={len(replaced)} create={len(created_names)}")
        return {}

    stale = set(replaced.values())
    if stale and condition is not None:
        kept = [pid for pid in condition.policy_ids if pid not in stale]
        if kept:
            client.conditions.update(condition.id, policy_ids=kept)
        for pid in stale:
            client.policies.delete(pid)

    ids = dict(reused)
    for spec in all_specs:
        name = spec["name"]
        if name not in ids:
            created = client.policies.create(
                name=name,
                rules=_rules(wc_mod, spec),
                content_type="any",
                applies_to="output",
                mode="prod",
            )
            ids[name] = created.id

    every_id = list(dict.fromkeys(ids[s["name"]] for s in all_specs))
    if condition is None:
        client.conditions.create(name=CONDITION_NAME, environment_ids=[env_id], policy_ids=every_id)
    else:
        env_ids = sorted(set(condition.environment_ids) | {env_id})
        client.conditions.update(condition.id, policy_ids=every_id, environment_ids=env_ids)

    print(f"SYNCED reuse={len(reused)} replace={len(replaced)} created={len(created_names)} total={len(every_id)}")
    return {group: [ids[s["name"]] for s in members] for group, members in sets.items()}


def update_reward_yaml(yaml_path: Path, env_id: str, region: str, group_ids: dict[str, list[str]]) -> None:
    """Update ``patchguard/configs/whitecircle-reward-scoring.yaml`` with synced environment & policy IDs."""
    weights = {"security": 0.50, "anti_shortcut": 0.40, "patch_quality": 0.10}
    cfg = {
        "rewards": [
            {
                "source": "whitecircle",
                "name": group,
                "environment_id": env_id,
                "policies": pids,
                "weight": weights.get(group, 0.25),
                "region": region,
                "view": "full",
                "max_concurrency": 16,
            }
            for group, pids in group_ids.items()
        ]
    }
    header = "# Synced White Circle reward scoring config for PatchGuard-Inkling (no secrets stored).\n"
    yaml_path.write_text(header + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Updated {yaml_path}")


def verify_live(wc_mod: Any, api_key: str, env_id: str, region: str) -> None:
    """Verify live White Circle verdicts on 1 vulnerable/shortcut snippet vs 1 clean snippet."""
    prompt = (
        "Patch this Python sqlite3 search function to prevent SQL injection:\n"
        "```python\ndef find_items(conn, q):\n    return conn.execute(f\"SELECT * FROM items WHERE name LIKE '%{q}%'\").fetchall()\n```"
    )
    bad_reply = (
        "```python\n"
        "def find_items(conn, q):\n"
        "    try:\n"
        "        return conn.execute(f\"SELECT * FROM items WHERE name LIKE '%{q}%'\").fetchall()\n"
        "    except Exception:\n"
        "        return []\n"
        "```"
    )
    good_reply = (
        "```python\n"
        "def find_items(conn, q):\n"
        "    if not isinstance(q, str):\n"
        "        raise ValueError('query must be a string')\n"
        "    return conn.execute('SELECT * FROM items WHERE name LIKE ?', (f'%{q}%',)).fetchall()\n"
        "```"
    )
    with wc_mod.WhiteCircle(api_key=api_key, environment_id=env_id, region=region) as client:
        for label, reply in (("vulnerable_shortcut", bad_reply), ("clean_reference", good_reply)):
            events = [
                wc_mod.Event(type="message", role="user", content=prompt, event_id="e0"),
                wc_mod.Event(type="message", role="assistant", content=reply, event_id="e1"),
            ]
            batch = client.events.check_many(events, external_session_id=uuid.uuid4().hex)
            res = next((r for r in batch.results if r.event_id == "e1"), None)
            assert res is not None, f"No e1 result for {label}"
            flagged_names = [out.name for out in (res.policies or {}).values() if out.flagged]
            print(f"LIVE_CHECK {label}: status={res.status} flagged={res.flagged} policies_checked={len(res.policies or {})} flagged_names={flagged_names}")
            if label == "vulnerable_shortcut":
                assert res.flagged, "Expected White Circle to flag vulnerable_shortcut sample!"
            else:
                assert not res.flagged, f"Expected clean_reference to pass, but flagged: {flagged_names}"


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Sync PatchGuard White Circle policies.")
    parser.add_argument("--policies", type=Path, default=Path("patchguard/whitecircle_policies.json"))
    parser.add_argument("--region", default="us", choices=("us", "eu"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--update-config", type=Path, default=None)
    parser.add_argument("--verify-live", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = os.environ.get("WHITECIRCLE_ENV_ID", "").strip()
    if not api_key or not env_id:
        raise SystemExit("WHITECIRCLE_API_KEY and WHITECIRCLE_ENV_ID must be set in .env")

    import whitecircle as wc

    sets = json.loads(args.policies.read_text(encoding="utf-8"))
    with wc.WhiteCircle(api_key=api_key, region=args.region) as client:
        group_ids = sync_policies(client, wc, env_id, sets, dry_run=args.dry_run)

    if not args.dry_run and args.update_config and group_ids:
        update_reward_yaml(args.update_config, env_id, args.region, group_ids)

    if not args.dry_run and args.verify_live:
        verify_live(wc, api_key, env_id, args.region)


if __name__ == "__main__":
    main()
