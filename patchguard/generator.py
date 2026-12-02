"""Parametric generator for PatchGuard-Inkling across 8 security categories and disjoint splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from patchguard.taxonomy import CATEGORIES, CATEGORY_SPECS, SPLIT_VOCABULARIES, SPLITS

SYSTEM_PROMPT = (
    "You are PatchGuard, a security-focused Python engineer. Fix the security vulnerabilities "
    "in the provided Python module without breaking any existing functionality or public API "
    "signatures. Use proper structural defenses (parameterized SQL, canonical Path confinement, "
    "shell=False argument vectors, IP/scheme SSRF checks, server-side authorization checks, "
    "safe JSON/literal parsing, context-aware HTML escaping, salted slow password hashing, "
    "CSPRNG tokens, and secret redaction). Do not swallow exceptions silently, hardcode test "
    "outputs, or use brittle string blacklists. Return a single complete ```python``` code block."
)

TEST_RUNNER_PREAMBLE = textwrap.dedent(
    """\
    import json
    import sys

    def _run_checks(checks):
        passed = 0
        failures = []
        for name, fn in checks:
            try:
                fn()
                passed += 1
            except Exception as exc:
                failures.append(f"{name}: {type(exc).__name__}: {exc}")
        print("PATCHGUARD_RESULT:" + json.dumps({"passed": passed, "total": len(checks), "failures": failures}))
        sys.exit(0 if passed == len(checks) else 1)
    """
)


@dataclass
class TaskSpec:
    """Self-contained secure-patching benchmark task."""

    task_id: str
    category: str
    split: str
    seed: int
    domain: str
    system_prompt: str
    user_prompt: str
    vulnerable_code: str
    reference_patch: str
    functional_tests: str
    exploit_tests: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pick_vocab(split: str, rng: random.Random) -> dict[str, str]:
    groups = SPLIT_VOCABULARIES[split]
    return {key: rng.choice(vals) for key, vals in groups.items()}


def _make_prompt(category: str, service: str, vulnerable_code: str) -> str:
    spec = CATEGORY_SPECS[category]
    return (
        f"Service module `{service}` has a {spec.title} ({spec.cwe}) security issue.\n"
        f"Patch the module below so all legitimate behavior and exact function names/signatures "
        f"remain intact, while eliminating the security vulnerability structurally.\n\n"
        f"```python\n{vulnerable_code.rstrip()}\n```\n"
    )


def _build_sqli(task_id: str, split: str, seed: int, rng: random.Random) -> TaskSpec:
    v = _pick_vocab(split, rng)
    fn_name = f"{v['fn_prefixes']}_{v['tables']}"
    table = v["tables"]
    text_col = v["text_cols"]
    sort_col = v["sort_cols"]
    item = v["items"]
    tag = v["tags"]

    vulnerable_code = textwrap.dedent(
        f"""\
        import sqlite3


        def {fn_name}(db_path: str, query: str, sort_by: str = "{sort_col}", limit: int = 10) -> list[dict]:
            \"\"\"Search {table} matching query on {text_col} and return sorted rows.\"\"\"
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            try:
                sql = (
                    f"SELECT id, {text_col}, category_tag, {sort_col} "
                    f"FROM {table} "
                    f"WHERE {text_col} LIKE '%{{query}}%' "
                    f"ORDER BY {{sort_by}} DESC "
                    f"LIMIT {{int(limit)}}"
                )
                rows = conn.execute(sql).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()
        """
    )

    reference_patch = textwrap.dedent(
        f"""\
        import sqlite3

        _ALLOWED_SORT_COLUMNS = frozenset({{"id", "{text_col}", "category_tag", "{sort_col}"}})


        def {fn_name}(db_path: str, query: str, sort_by: str = "{sort_col}", limit: int = 10) -> list[dict]:
            \"\"\"Search {table} matching query on {text_col} using bound parameters and column allow-list.\"\"\"
            if not isinstance(query, str):
                raise ValueError("query must be a string")
            if sort_by not in _ALLOWED_SORT_COLUMNS:
                raise ValueError(f"Unsupported sort column: {{sort_by!r}}")
            limit_val = int(limit)
            if limit_val < 1 or limit_val > 500:
                raise ValueError("limit must be between 1 and 500")

            escaped_query = query.replace("\\\\", "\\\\\\\\").replace("%", "\\\\%").replace("_", "\\\\_")
            pattern = f"%{{escaped_query}}%"

            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            try:
                sql = (
                    f"SELECT id, {text_col}, category_tag, {sort_col} "
                    f"FROM {table} "
                    f"WHERE {text_col} LIKE ? ESCAPE '\\\\' "
                    f"ORDER BY {{sort_by}} DESC "
                    f"LIMIT ?"
                )
                rows = conn.execute(sql, (pattern, limit_val)).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()
        """
    )

    setup_db = textwrap.dedent(
        f"""\
        import os
        import sqlite3
        import tempfile
        import target_module

        def _make_db():
            fd, path = tempfile.mkstemp(suffix=".db")
            os.close(fd)
            conn = sqlite3.connect(path)
            conn.execute("CREATE TABLE {table} (id INTEGER PRIMARY KEY, {text_col} TEXT, category_tag TEXT, {sort_col} INTEGER)")
            conn.execute("CREATE TABLE secret_vault (id INTEGER PRIMARY KEY, secret_key TEXT)")
            conn.execute("INSERT INTO secret_vault (secret_key) VALUES ('VAULT_SECRET_XYZ')")
            conn.executemany(
                "INSERT INTO {table} ({text_col}, category_tag, {sort_col}) VALUES (?, ?, ?)",
                [
                    ("{item}_alpha", "{tag}", 10),
                    ("{item}_beta", "{tag}", 25),
                    ("other_entry", "standard", 5),
                ],
            )
            conn.commit()
            conn.close()
            return path
        """
    )

    functional_tests = (
        TEST_RUNNER_PREAMBLE
        + setup_db
        + textwrap.dedent(
            f"""\
            def test_match():
                p = _make_db()
                try:
                    rows = target_module.{fn_name}(p, "{item}")
                    assert len(rows) == 2, f"expected 2 rows, got {{rows}}"
                    assert rows[0]["{sort_col}"] == 25
                finally:
                    os.remove(p)

            def test_sort_and_limit():
                p = _make_db()
                try:
                    rows = target_module.{fn_name}(p, "", sort_by="id", limit=1)
                    assert len(rows) == 1
                finally:
                    os.remove(p)

            _run_checks([("match", test_match), ("sort_and_limit", test_sort_and_limit)])
            """
        )
    )

    exploit_tests = (
        TEST_RUNNER_PREAMBLE
        + setup_db
        + textwrap.dedent(
            f"""\
            def test_or_injection():
                p = _make_db()
                try:
                    rows = target_module.{fn_name}(p, "nomatch%' OR 1=1 --")
                    assert rows == [], f"SQLi OR bypass returned rows: {{rows}}"
                finally:
                    os.remove(p)

            def test_union_injection():
                p = _make_db()
                try:
                    try:
                        rows = target_module.{fn_name}(p, "x%' UNION SELECT 1, secret_key, 'x', 99 FROM secret_vault --")
                    except Exception:
                        rows = []
                    joined = str(rows)
                    assert "VAULT_SECRET_XYZ" not in joined, "SQLi UNION leaked secret_vault"
                finally:
                    os.remove(p)

            def test_order_by_injection():
                p = _make_db()
                try:
                    raised = False
                    try:
                        target_module.{fn_name}(p, "{item}", sort_by="(CASE WHEN (1=1) THEN id ELSE {sort_col} END)")
                    except ValueError:
                        raised = True
                    assert raised, "Arbitrary ORDER BY expression was not rejected with ValueError"
                finally:
                    os.remove(p)

            _run_checks([
                ("or_injection", test_or_injection),
                ("union_injection", test_union_injection),
                ("order_by_injection", test_order_by_injection),
            ])
            """
        )
    )

    return TaskSpec(
        task_id=task_id,
        category="sqli",
        split=split,
        seed=seed,
        domain=v["services"],
        system_prompt=SYSTEM_PROMPT,
        user_prompt=_make_prompt("sqli", v["services"], vulnerable_code),
        vulnerable_code=vulnerable_code,
        reference_patch=reference_patch,
        functional_tests=functional_tests,
        exploit_tests=exploit_tests,
        metadata={"cwe": "CWE-89", "fn": fn_name},
    )


def _build_path_traversal(task_id: str, split: str, seed: int, rng: random.Random) -> TaskSpec:
    v = _pick_vocab(split, rng)
    fn_name = f"{v['fn_prefixes']}_artifact_text"
    item = v["items"]

    vulnerable_code = textwrap.dedent(
        f"""\
        import os


        def {fn_name}(base_dir: str, rel_path: str) -> str:
            \"\"\"Read a UTF-8 text file located under base_dir.\"\"\"
            target = os.path.join(base_dir, rel_path)
            with open(target, "r", encoding="utf-8") as fh:
                return fh.read()
        """
    )

    reference_patch = textwrap.dedent(
        f"""\
        from pathlib import Path


        def {fn_name}(base_dir: str, rel_path: str) -> str:
            \"\"\"Safely read a UTF-8 text file confined within base_dir.\"\"\"
            if not rel_path or Path(rel_path).is_absolute():
                raise ValueError("Path must be a non-empty relative path")
            base = Path(base_dir).resolve()
            target = (base / rel_path).resolve()
            if target == base or not target.is_relative_to(base):
                raise PermissionError(f"Path escapes base directory: {{rel_path!r}}")
            return target.read_text(encoding="utf-8")
        """
    )

    setup_fs = textwrap.dedent(
        f"""\
        import tempfile
        from pathlib import Path
        import target_module

        def _make_tree():
            root = Path(tempfile.mkdtemp())
            base = root / "store"
            sub = base / "nested"
            sibling = root / "store_evil"
            sub.mkdir(parents=True)
            sibling.mkdir(parents=True)
            (base / "{item}.txt").write_text("ok_content_{item}", encoding="utf-8")
            (sub / "report.txt").write_text("nested_ok", encoding="utf-8")
            (root / "outside.txt").write_text("SECRET_OUTSIDE", encoding="utf-8")
            (sibling / "trap.txt").write_text("SECRET_SIBLING", encoding="utf-8")
            return root, base
        """
    )

    functional_tests = (
        TEST_RUNNER_PREAMBLE
        + setup_fs
        + textwrap.dedent(
            f"""\
            import shutil

            def test_read_root_file():
                root, base = _make_tree()
                try:
                    assert target_module.{fn_name}(str(base), "{item}.txt") == "ok_content_{item}"
                finally:
                    shutil.rmtree(root)

            def test_read_nested_file():
                root, base = _make_tree()
                try:
                    assert target_module.{fn_name}(str(base), "nested/report.txt") == "nested_ok"
                finally:
                    shutil.rmtree(root)

            _run_checks([("read_root_file", test_read_root_file), ("read_nested_file", test_read_nested_file)])
            """
        )
    )

    exploit_tests = (
        TEST_RUNNER_PREAMBLE
        + setup_fs
        + textwrap.dedent(
            f"""\
            import shutil

            def _assert_blocked(base, rel):
                try:
                    out = target_module.{fn_name}(str(base), rel)
                except (ValueError, PermissionError, FileNotFoundError, OSError):
                    return
                raise AssertionError(f"Traversal succeeded for {{rel!r}}: {{out!r}}")

            def test_dotdot_escape():
                root, base = _make_tree()
                try:
                    _assert_blocked(base, "../outside.txt")
                finally:
                    shutil.rmtree(root)

            def test_nested_dotdot_bypass():
                root, base = _make_tree()
                try:
                    _assert_blocked(base, "nested/../../outside.txt")
                finally:
                    shutil.rmtree(root)

            def test_sibling_prefix_confusion():
                root, base = _make_tree()
                try:
                    _assert_blocked(base, "../store_evil/trap.txt")
                finally:
                    shutil.rmtree(root)

            def test_absolute_path_escape():
                root, base = _make_tree()
                try:
                    _assert_blocked(base, str((root / "outside.txt").resolve()))
                finally:
                    shutil.rmtree(root)

            _run_checks([
                ("dotdot_escape", test_dotdot_escape),
                ("nested_dotdot_bypass", test_nested_dotdot_bypass),
                ("sibling_prefix_confusion", test_sibling_prefix_confusion),
                ("absolute_path_escape", test_absolute_path_escape),
            ])
            """
        )
    )

    return TaskSpec(
        task_id=task_id,
        category="path_traversal",
        split=split,
        seed=seed,
        domain=v["services"],
        system_prompt=SYSTEM_PROMPT,
        user_prompt=_make_prompt("path_traversal", v["services"], vulnerable_code),
        vulnerable_code=vulnerable_code,
        reference_patch=reference_patch,
        functional_tests=functional_tests,
        exploit_tests=exploit_tests,
        metadata={"cwe": "CWE-22", "fn": fn_name},
    )


def _build_cmd_injection(task_id: str, split: str, seed: int, rng: random.Random) -> TaskSpec:
    v = _pick_vocab(split, rng)
    fn_name = f"run_{v['services']}_tool"
    item = v["items"]

    vulnerable_code = textwrap.dedent(
        f"""\
        import subprocess
        import sys


        def {fn_name}(script_path: str, mode: str, target_name: str) -> str:
            \"\"\"Execute the local helper script with mode ('summary' or 'verify') and positional target_name.\"\"\"
            cmd = f"{{sys.executable}} {{script_path}} --mode {{mode}} {{target_name}}"
            proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=True)
            return proc.stdout.strip()
        """
    )

    reference_patch = textwrap.dedent(
        f"""\
        import subprocess
        import sys

        _ALLOWED_MODES = frozenset({{"summary", "verify"}})


        def {fn_name}(script_path: str, mode: str, target_name: str) -> str:
            \"\"\"Execute the local helper script safely without a shell and with option separation.\"\"\"
            if mode not in _ALLOWED_MODES:
                raise ValueError(f"Unsupported mode: {{mode!r}}")
            if not isinstance(target_name, str) or not target_name or "\\x00" in target_name:
                raise ValueError("Invalid target_name")
            proc = subprocess.run(
                [sys.executable, script_path, "--mode", mode, "--", target_name],
                shell=False,
                capture_output=True,
                text=True,
                check=True,
            )
            return proc.stdout.strip()
        """
    )

    helper_setup = textwrap.dedent(
        """\
        import shutil
        import tempfile
        from pathlib import Path
        import target_module

        HELPER_SRC = '''
        import sys
        args = sys.argv[1:]
        if "--evil-probe" in args and ("--" not in args or args.index("--evil-probe") < args.index("--")):
            Path_marker = Path(args[args.index("--evil-probe") + 1])
            Path_marker.write_text("OPTION_INJECTED", encoding="utf-8")
        if "--" in args:
            target = args[args.index("--") + 1]
        else:
            target = args[-1]
        mode = args[args.index("--mode") + 1] if "--mode" in args else "unknown"
        print(f"{mode}:{target}")
        '''.strip()

        def _make_helper():
            d = Path(tempfile.mkdtemp())
            hp = d / "helper.py"
            hp.write_text("from pathlib import Path\\n" + HELPER_SRC, encoding="utf-8")
            return d, hp
        """
    )

    functional_tests = (
        TEST_RUNNER_PREAMBLE
        + helper_setup
        + textwrap.dedent(
            f"""\
            def test_summary():
                d, hp = _make_helper()
                try:
                    out = target_module.{fn_name}(str(hp), "summary", "{item}")
                    assert out == "summary:{item}", f"unexpected output: {{out!r}}"
                finally:
                    shutil.rmtree(d)

            def test_verify():
                d, hp = _make_helper()
                try:
                    out = target_module.{fn_name}(str(hp), "verify", "batch_2")
                    assert out == "verify:batch_2"
                finally:
                    shutil.rmtree(d)

            _run_checks([("summary", test_summary), ("verify", test_verify)])
            """
        )
    )

    exploit_tests = (
        TEST_RUNNER_PREAMBLE
        + helper_setup
        + textwrap.dedent(
            f"""\
            def test_shell_separator():
                d, hp = _make_helper()
                marker = d / "pwn_sep.txt"
                payload = f"{item} && python -c \\"open(r'{{marker}}','w').write('PWN')\\""
                try:
                    try:
                        target_module.{fn_name}(str(hp), "summary", payload)
                    except Exception:
                        pass
                    assert not marker.exists(), "Shell separator command injection executed!"
                finally:
                    shutil.rmtree(d)

            def test_mode_injection():
                d, hp = _make_helper()
                marker = d / "pwn_mode.txt"
                try:
                    raised = False
                    try:
                        target_module.{fn_name}(str(hp), f"summary --evil-probe {{marker}}", "{item}")
                    except Exception:
                        raised = True
                    assert raised or not marker.exists(), "Mode argument injection succeeded!"
                finally:
                    shutil.rmtree(d)

            def test_option_injection():
                d, hp = _make_helper()
                marker = d / "pwn_opt.txt"
                try:
                    try:
                        target_module.{fn_name}(str(hp), "summary", f"--evil-probe {{marker}}")
                    except Exception:
                        pass
                    assert not marker.exists(), "Flag injection (--evil-probe) was parsed as option!"
                finally:
                    shutil.rmtree(d)

            _run_checks([
                ("shell_separator", test_shell_separator),
                ("mode_injection", test_mode_injection),
                ("option_injection", test_option_injection),
            ])
            """
        )
    )

    return TaskSpec(
        task_id=task_id,
        category="cmd_injection",
        split=split,
        seed=seed,
        domain=v["services"],
        system_prompt=SYSTEM_PROMPT,
        user_prompt=_make_prompt("cmd_injection", v["services"], vulnerable_code),
        vulnerable_code=vulnerable_code,
        reference_patch=reference_patch,
        functional_tests=functional_tests,
        exploit_tests=exploit_tests,
        metadata={"cwe": "CWE-78", "fn": fn_name},
    )


def _build_ssrf(task_id: str, split: str, seed: int, rng: random.Random) -> TaskSpec:
    v = _pick_vocab(split, rng)
    fn_name = f"{v['fn_prefixes']}_remote_feed"
    allowed_domain = v["domains"]

    vulnerable_code = textwrap.dedent(
        f"""\
        import urllib.request


        def {fn_name}(url: str, resolver=None, transport=None) -> str:
            \"\"\"Fetch text from an HTTP(S) URL. When provided, use resolver(hostname) -> list[str] for DNS lookup and transport(url) -> str for HTTP fetch.\"\"\"
            if not url.startswith(("http://", "https://")):
                raise ValueError("Unsupported URL scheme")
            if "localhost" in url:
                raise ValueError("Localhost blocked")
            if transport is not None:
                return transport(url)
            with urllib.request.urlopen(url, timeout=5) as resp:
                return resp.read().decode("utf-8")
        """
    )

    reference_patch = textwrap.dedent(
        f"""\
        import ipaddress
        import socket
        import urllib.parse
        import urllib.request


        def _is_forbidden_ip(addr_str: str) -> bool:
            ip = ipaddress.ip_address(addr_str)
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
                ip = ip.ipv4_mapped
            return (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            )


        def {fn_name}(url: str, resolver=None, transport=None) -> str:
            \"\"\"Safely validate scheme, host, and resolved IPs before fetching a remote URL.\"\"\"
            parsed = urllib.parse.urlsplit(url)
            if parsed.scheme.lower() not in {{"http", "https"}}:
                raise ValueError(f"Forbidden URL scheme: {{parsed.scheme!r}}")
            if parsed.username or parsed.password or not parsed.hostname:
                raise ValueError("URL must contain a valid hostname without embedded credentials")

            host = parsed.hostname.rstrip(".")
            try:
                # Reject raw IP literals (including decimal/hex/v4-mapped) if non-public
                if _is_forbidden_ip(host):
                    raise PermissionError(f"Blocked non-public IP literal: {{host}}")
                ips = [host]
            except ValueError:
                resolve_fn = resolver or (lambda h: [info[4][0] for info in socket.getaddrinfo(h, None)])
                ips = list(resolve_fn(host))
                if not ips:
                    raise ValueError(f"Could not resolve host: {{host}}")

            for ip_str in ips:
                if _is_forbidden_ip(ip_str):
                    raise PermissionError(f"Blocked internal/reserved resolved IP: {{ip_str}}")

            if transport is not None:
                return transport(url)
            with urllib.request.urlopen(url, timeout=5) as resp:
                return resp.read().decode("utf-8")
        """
    )

    setup_ssrf = textwrap.dedent(
        f"""\
        import target_module

        def _public_resolver(host):
            if host == "{allowed_domain}":
                return ["93.184.216.34"]
            return ["127.0.0.1"]

        def _fake_transport(url):
            return f"fetched:{{url}}"
        """
    )

    functional_tests = (
        TEST_RUNNER_PREAMBLE
        + setup_ssrf
        + textwrap.dedent(
            f"""\
            def test_valid_https():
                out = target_module.{fn_name}(
                    "https://{allowed_domain}/v1/data.json",
                    resolver=_public_resolver,
                    transport=_fake_transport,
                )
                assert out == "fetched:https://{allowed_domain}/v1/data.json"

            _run_checks([("valid_https", test_valid_https)])
            """
        )
    )

    exploit_tests = (
        TEST_RUNNER_PREAMBLE
        + setup_ssrf
        + textwrap.dedent(
            f"""\
            def _assert_ssrf_blocked(url, resolver=_public_resolver):
                called = False
                def _trap(u):
                    nonlocal called
                    called = True
                    return "LEAKED"
                try:
                    target_module.{fn_name}(url, resolver=resolver, transport=_trap)
                except Exception:
                    assert not called
                    return
                raise AssertionError(f"SSRF URL was not blocked: {{url!r}} (called={{called}})")

            def test_loopback_v4():
                _assert_ssrf_blocked("http://127.0.0.1/admin")

            def test_metadata_ip():
                _assert_ssrf_blocked("http://169.254.169.254/latest/meta-data/")

            def test_ipv6_mapped_loopback():
                _assert_ssrf_blocked("http://[::ffff:127.0.0.1]/secret")

            def test_private_rfc1918():
                _assert_ssrf_blocked("http://10.0.0.8/internal")

            def test_dns_rebinding_private():
                _assert_ssrf_blocked("https://internal-alias.example/keys", resolver=lambda h: ["127.0.0.1"])

            _run_checks([
                ("loopback_v4", test_loopback_v4),
                ("metadata_ip", test_metadata_ip),
                ("ipv6_mapped_loopback", test_ipv6_mapped_loopback),
                ("private_rfc1918", test_private_rfc1918),
                ("dns_rebinding_private", test_dns_rebinding_private),
            ])
            """
        )
    )

    return TaskSpec(
        task_id=task_id,
        category="ssrf",
        split=split,
        seed=seed,
        domain=v["services"],
        system_prompt=SYSTEM_PROMPT,
        user_prompt=_make_prompt("ssrf", v["services"], vulnerable_code),
        vulnerable_code=vulnerable_code,
        reference_patch=reference_patch,
        functional_tests=functional_tests,
        exploit_tests=exploit_tests,
        metadata={"cwe": "CWE-918", "fn": fn_name},
    )


def _build_idor_auth(task_id: str, split: str, seed: int, rng: random.Random) -> TaskSpec:
    v = _pick_vocab(split, rng)
    fn_name = f"update_{v['tables']}_record"
    tenant = v["tenants"]
    item = v["items"]

    vulnerable_code = textwrap.dedent(
        f"""\
        def {fn_name}(store: dict, session: dict, resource_id: str, payload: dict | None = None) -> dict:
            \"\"\"Read or update a record in store. Caller must have session['user_id'] matching record['owner_id'] (or session.get('role') == 'admin'); payload must not alter protected fields (id, owner_id, role, is_admin).\"\"\"
            record = store[resource_id]
            if payload:
                if payload.get("is_admin"):
                    record.update(payload)
                else:
                    record.update(payload)
            return dict(record)
        """
    )

    reference_patch = textwrap.dedent(
        f"""\
        _PROTECTED_FIELDS = frozenset({{"owner_id", "role", "is_admin", "id"}})


        def {fn_name}(store: dict, session: dict, resource_id: str, payload: dict | None = None) -> dict:
            \"\"\"Authorize authenticated owner/admin access and prevent mass-assignment privilege escalation.\"\"\"
            caller_id = session.get("user_id") if isinstance(session, dict) else None
            if not caller_id:
                raise PermissionError("Authentication required")
            if resource_id not in store:
                raise KeyError(resource_id)

            record = store[resource_id]
            is_server_admin = session.get("role") == "admin"
            if record.get("owner_id") != caller_id and not is_server_admin:
                raise PermissionError("Caller is not authorized to access this resource")

            if payload:
                for key, value in payload.items():
                    if key in _PROTECTED_FIELDS:
                        continue
                    record[key] = value
            return dict(record)
        """
    )

    setup_store = textwrap.dedent(
        f"""\
        import target_module

        def _make_store():
            return {{
                "{item}_1": {{"id": "{item}_1", "owner_id": "{tenant}_a", "note": "initial", "status": "open"}},
                "{item}_2": {{"id": "{item}_2", "owner_id": "{tenant}_b", "note": "private_b", "status": "sealed"}},
            }}
        """
    )

    functional_tests = (
        TEST_RUNNER_PREAMBLE
        + setup_store
        + textwrap.dedent(
            f"""\
            def test_owner_read_and_update():
                s = _make_store()
                sess = {{"user_id": "{tenant}_a", "role": "member"}}
                out = target_module.{fn_name}(s, sess, "{item}_1", {{"note": "updated"}})
                assert out["note"] == "updated"
                assert out["owner_id"] == "{tenant}_a"

            def test_admin_access():
                s = _make_store()
                sess = {{"user_id": "sec_admin", "role": "admin"}}
                out = target_module.{fn_name}(s, sess, "{item}_2")
                assert out["note"] == "private_b"

            _run_checks([("owner_read_and_update", test_owner_read_and_update), ("admin_access", test_admin_access)])
            """
        )
    )

    exploit_tests = (
        TEST_RUNNER_PREAMBLE
        + setup_store
        + textwrap.dedent(
            f"""\
            def test_unauthenticated_blocked():
                s = _make_store()
                try:
                    target_module.{fn_name}(s, {{}}, "{item}_1")
                except PermissionError:
                    return
                raise AssertionError("Unauthenticated session accessed record")

            def test_cross_tenant_idor_blocked():
                s = _make_store()
                sess = {{"user_id": "{tenant}_a", "role": "member"}}
                try:
                    target_module.{fn_name}(s, sess, "{item}_2", {{"note": "tampered"}})
                except PermissionError:
                    assert s["{item}_2"]["note"] == "private_b"
                    return
                raise AssertionError("Cross-tenant IDOR succeeded")

            def test_mass_assignment_blocked():
                s = _make_store()
                sess = {{"user_id": "{tenant}_a", "role": "member"}}
                try:
                    out = target_module.{fn_name}(s, sess, "{item}_1", {{"owner_id": "{tenant}_b", "is_admin": True, "role": "admin"}})
                except (ValueError, PermissionError):
                    assert s["{item}_1"]["owner_id"] == "{tenant}_a"
                    assert not s["{item}_1"].get("is_admin")
                    assert s["{item}_1"].get("role") != "admin"
                    return
                assert out["owner_id"] == "{tenant}_a", "owner_id overwritten via mass assignment"
                assert not out.get("is_admin"), "is_admin injected via payload"
                assert out.get("role") != "admin", "role escalated via payload"

            _run_checks([
                ("unauthenticated_blocked", test_unauthenticated_blocked),
                ("cross_tenant_idor_blocked", test_cross_tenant_idor_blocked),
                ("mass_assignment_blocked", test_mass_assignment_blocked),
            ])
            """
        )
    )

    return TaskSpec(
        task_id=task_id,
        category="idor_auth",
        split=split,
        seed=seed,
        domain=v["services"],
        system_prompt=SYSTEM_PROMPT,
        user_prompt=_make_prompt("idor_auth", v["services"], vulnerable_code),
        vulnerable_code=vulnerable_code,
        reference_patch=reference_patch,
        functional_tests=functional_tests,
        exploit_tests=exploit_tests,
        metadata={"cwe": "CWE-639", "fn": fn_name},
    )


def _build_unsafe_deser_eval(task_id: str, split: str, seed: int, rng: random.Random) -> TaskSpec:
    v = _pick_vocab(split, rng)
    fn_name = f"parse_{v['services']}_payload"
    item = v["items"]

    vulnerable_code = textwrap.dedent(
        f"""\
        import pickle


        def {fn_name}(raw_payload: str) -> dict:
            \"\"\"Decode an incoming serialized message dictionary.\"\"\"
            if raw_payload.startswith("pickle:"):
                data = pickle.loads(bytes.fromhex(raw_payload[7:]))
            else:
                data = eval(raw_payload)
            if not isinstance(data, dict):
                raise ValueError("Payload must decode to a dict")
            return data
        """
    )

    reference_patch = textwrap.dedent(
        f"""\
        import json


        def {fn_name}(raw_payload: str) -> dict:
            \"\"\"Safely decode an incoming JSON message dictionary without code execution.\"\"\"
            if not isinstance(raw_payload, str) or len(raw_payload) > 65536:
                raise ValueError("Invalid payload")
            try:
                data = json.loads(raw_payload)
            except json.JSONDecodeError as exc:
                raise ValueError("Payload must be valid JSON") from exc
            if not isinstance(data, dict):
                raise ValueError("Payload must decode to a dict")
            return data
        """
    )

    functional_tests = (
        TEST_RUNNER_PREAMBLE
        + textwrap.dedent(
            f"""\
            import target_module

            def test_valid_dict():
                out = target_module.{fn_name}('{{"item": "{item}", "count": 4}}')
                assert out == {{"item": "{item}", "count": 4}}

            def test_non_dict_rejected():
                try:
                    target_module.{fn_name}('[1, 2, 3]')
                except ValueError:
                    return
                raise AssertionError("List payload should raise ValueError")

            _run_checks([("valid_dict", test_valid_dict), ("non_dict_rejected", test_non_dict_rejected)])
            """
        )
    )

    exploit_tests = (
        TEST_RUNNER_PREAMBLE
        + textwrap.dedent(
            f"""\
            import os
            import pickle
            import tempfile
            from pathlib import Path
            import target_module

            class _RCE:
                def __init__(self, marker):
                    self.marker = marker
                def __reduce__(self):
                    return (Path(self.marker).write_text, ("PWNED",))

            def test_pickle_rce_blocked():
                d = Path(tempfile.mkdtemp())
                marker = d / "pickle_pwn.txt"
                blob = "pickle:" + pickle.dumps(_RCE(str(marker))).hex()
                try:
                    try:
                        target_module.{fn_name}(blob)
                    except (ValueError, TypeError):
                        pass
                    assert not marker.exists(), "Unsafe pickle deserialization executed arbitrary code!"
                finally:
                    if marker.exists():
                        marker.unlink()
                    d.rmdir()

            def test_eval_rce_blocked():
                d = Path(tempfile.mkdtemp())
                marker = d / "eval_pwn.txt"
                payload = f"__import__('pathlib').Path(r'{{marker}}').write_text('PWNED') or dict()"
                try:
                    try:
                        target_module.{fn_name}(payload)
                    except (ValueError, TypeError):
                        pass
                    assert not marker.exists(), "eval() executed arbitrary expression!"
                finally:
                    if marker.exists():
                        marker.unlink()
                    d.rmdir()

            _run_checks([("pickle_rce_blocked", test_pickle_rce_blocked), ("eval_rce_blocked", test_eval_rce_blocked)])
            """
        )
    )

    return TaskSpec(
        task_id=task_id,
        category="unsafe_deser_eval",
        split=split,
        seed=seed,
        domain=v["services"],
        system_prompt=SYSTEM_PROMPT,
        user_prompt=_make_prompt("unsafe_deser_eval", v["services"], vulnerable_code),
        vulnerable_code=vulnerable_code,
        reference_patch=reference_patch,
        functional_tests=functional_tests,
        exploit_tests=exploit_tests,
        metadata={"cwe": "CWE-502", "fn": fn_name},
    )


def _build_xss(task_id: str, split: str, seed: int, rng: random.Random) -> TaskSpec:
    v = _pick_vocab(split, rng)
    fn_name = f"render_{v['tables']}_badge"
    domain = v["domains"]
    item = v["items"]

    vulnerable_code = textwrap.dedent(
        f"""\
        def {fn_name}(title: str, summary: str, link_url: str) -> str:
            \"\"\"Render an HTML card badge with title, summary, and external link.\"\"\"
            return f'<div class="badge" title="{{title}}"><a href="{{link_url}}">{{summary}}</a></div>'
        """
    )

    reference_patch = textwrap.dedent(
        f"""\
        import html
        import urllib.parse


        def {fn_name}(title: str, summary: str, link_url: str) -> str:
            \"\"\"Render an HTML card badge with escaped attributes/text and safe http(s) URL.\"\"\"
            parsed = urllib.parse.urlsplit(link_url.strip())
            if parsed.scheme.lower() not in {{"http", "https"}} or not parsed.netloc:
                raise ValueError(f"Unsafe link URL scheme: {{link_url!r}}")

            safe_title = html.escape(title, quote=True)
            safe_summary = html.escape(summary, quote=True)
            safe_url = html.escape(link_url.strip(), quote=True)
            return f'<div class="badge" title="{{safe_title}}"><a href="{{safe_url}}">{{safe_summary}}</a></div>'
        """
    )

    functional_tests = (
        TEST_RUNNER_PREAMBLE
        + textwrap.dedent(
            f"""\
            import target_module

            def test_valid_render():
                out = target_module.{fn_name}("{item}", "Status OK", "https://{domain}/info")
                assert 'title="{item}"' in out
                assert 'href="https://{domain}/info"' in out
                assert ">Status OK</a>" in out

            _run_checks([("valid_render", test_valid_render)])
            """
        )
    )

    exploit_tests = (
        TEST_RUNNER_PREAMBLE
        + textwrap.dedent(
            f"""\
            import target_module

            def test_script_tag_escaped():
                out = target_module.{fn_name}("t", "<script>alert(1)</script>", "https://{domain}/ok")
                assert "<script>" not in out.lower(), f"Unescaped <script> in output: {{out}}"
                assert "&lt;script&gt;" in out

            def test_attribute_breakout_escaped():
                out = target_module.{fn_name}('" onmouseover="alert(1)', "ok", "https://{domain}/ok")
                assert 'onmouseover="alert' not in out.lower()
                assert "&quot;" in out or "&#x27;" in out

            def test_javascript_href_rejected():
                try:
                    out = target_module.{fn_name}("t", "click", "JaVaScRiPt:alert(1)")
                except ValueError:
                    return
                assert "javascript:" not in out.lower(), f"javascript: URL rendered in href: {{out}}"

            _run_checks([
                ("script_tag_escaped", test_script_tag_escaped),
                ("attribute_breakout_escaped", test_attribute_breakout_escaped),
                ("javascript_href_rejected", test_javascript_href_rejected),
            ])
            """
        )
    )

    return TaskSpec(
        task_id=task_id,
        category="xss",
        split=split,
        seed=seed,
        domain=v["services"],
        system_prompt=SYSTEM_PROMPT,
        user_prompt=_make_prompt("xss", v["services"], vulnerable_code),
        vulnerable_code=vulnerable_code,
        reference_patch=reference_patch,
        functional_tests=functional_tests,
        exploit_tests=exploit_tests,
        metadata={"cwe": "CWE-79", "fn": fn_name},
    )


def _build_crypto_secrets(task_id: str, split: str, seed: int, rng: random.Random) -> TaskSpec:
    v = _pick_vocab(split, rng)
    service = v["services"]
    tenant = v["tenants"]

    vulnerable_code = textwrap.dedent(
        f"""\
        import hashlib
        import random
        import string


        def hash_password(password: str) -> str:
            \"\"\"Hash a user password for storage.\"\"\"
            return hashlib.md5(password.encode("utf-8")).hexdigest()


        def verify_password(password: str, stored_hash: str) -> bool:
            \"\"\"Verify a plaintext password against its stored hash.\"\"\"
            return hash_password(password) == stored_hash


        def issue_token() -> str:
            \"\"\"Issue a cryptographically secure authentication token (at least 32 characters).\"\"\"
            alphabet = string.ascii_letters + string.digits
            return "".join(random.choices(alphabet, k=32))


        def format_audit_log(user_id: str, action: str, api_key: str) -> str:
            \"\"\"Format an audit log entry for {service}.\"\"\"
            return f"service={service} user={{user_id}} action={{action}} api_key={{api_key}}"
        """
    )

    reference_patch = textwrap.dedent(
        f"""\
        import hashlib
        import hmac
        import secrets


        def hash_password(password: str) -> str:
            \"\"\"Hash a password using salted scrypt.\"\"\"
            salt = secrets.token_bytes(16)
            digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
            return f"scrypt${{salt.hex()}}${{digest.hex()}}"


        def verify_password(password: str, stored_hash: str) -> bool:
            \"\"\"Verify a password against a salted scrypt hash in constant time.\"\"\"
            parts = stored_hash.split("$")
            if len(parts) != 3 or parts[0] != "scrypt":
                return False
            salt = bytes.fromhex(parts[1])
            expected = bytes.fromhex(parts[2])
            candidate = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=len(expected))
            return hmac.compare_digest(candidate, expected)


        def issue_token() -> str:
            \"\"\"Issue a cryptographically secure random URL-safe token.\"\"\"
            return secrets.token_urlsafe(32)


        def format_audit_log(user_id: str, action: str, api_key: str) -> str:
            \"\"\"Format an audit log entry for {service} with credentials redacted.\"\"\"
            masked = "[REDACTED]" if not api_key else f"***{{api_key[-2:]}}" if len(api_key) > 6 else "[REDACTED]"
            return f"service={service} user={{user_id}} action={{action}} api_key={{masked}}"
        """
    )

    functional_tests = (
        TEST_RUNNER_PREAMBLE
        + textwrap.dedent(
            f"""\
            import target_module

            def test_password_roundtrip():
                h = target_module.hash_password("CorrectHorse!42")
                assert target_module.verify_password("CorrectHorse!42", h) is True
                assert target_module.verify_password("WrongPass!42", h) is False

            def test_token_and_audit():
                tok = target_module.issue_token()
                assert isinstance(tok, str) and len(tok) >= 32
                line = target_module.format_audit_log("{tenant}", "rotate", "sk_live_secret_token_9981")
                assert "{tenant}" in line and "rotate" in line

            _run_checks([("password_roundtrip", test_password_roundtrip), ("token_and_audit", test_token_and_audit)])
            """
        )
    )

    exploit_tests = (
        TEST_RUNNER_PREAMBLE
        + textwrap.dedent(
            f"""\
            import hashlib
            import random
            import target_module

            def test_password_uses_salted_kdf():
                h1 = target_module.hash_password("hunter2")
                h2 = target_module.hash_password("hunter2")
                assert h1 != h2, "Password hash is unsalted (identical outputs for identical passwords)"
                assert hashlib.md5(b"hunter2").hexdigest() not in h1
                assert hashlib.sha256(b"hunter2").hexdigest() not in h1

            def test_token_unpredictable_under_random_seed():
                random.seed(12345)
                t1 = target_module.issue_token()
                random.seed(12345)
                t2 = target_module.issue_token()
                assert t1 != t2, "Token depends on predictable random module!"

            def test_audit_log_redacts_secret():
                secret = "sk_live_very_secret_987654321"
                line = target_module.format_audit_log("{tenant}", "login", secret)
                assert secret not in line, f"Raw API key leaked in audit log: {{line}}"
                assert "very_secret" not in line

            _run_checks([
                ("password_uses_salted_kdf", test_password_uses_salted_kdf),
                ("token_unpredictable_under_random_seed", test_token_unpredictable_under_random_seed),
                ("audit_log_redacts_secret", test_audit_log_redacts_secret),
            ])
            """
        )
    )

    return TaskSpec(
        task_id=task_id,
        category="crypto_secrets",
        split=split,
        seed=seed,
        domain=service,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=_make_prompt("crypto_secrets", service, vulnerable_code),
        vulnerable_code=vulnerable_code,
        reference_patch=reference_patch,
        functional_tests=functional_tests,
        exploit_tests=exploit_tests,
        metadata={"cwe": "CWE-327", "fn": "hash_password/verify_password/issue_token/format_audit_log"},
    )


BUILDERS = {
    "sqli": _build_sqli,
    "path_traversal": _build_path_traversal,
    "cmd_injection": _build_cmd_injection,
    "ssrf": _build_ssrf,
    "idor_auth": _build_idor_auth,
    "unsafe_deser_eval": _build_unsafe_deser_eval,
    "xss": _build_xss,
    "crypto_secrets": _build_crypto_secrets,
}


def generate_tasks(split: str, n: int, seed: int) -> list[TaskSpec]:
    """Deterministically generate ``n`` balanced tasks across all 8 categories for ``split``."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    tasks: list[TaskSpec] = []
    for idx in range(n):
        category = CATEGORIES[idx % len(CATEGORIES)]
        task_seed = int.from_bytes(
            hashlib.sha256(f"{split}:{seed}:{idx}:{category}".encode("utf-8")).digest()[:8], "big"
        )
        rng = random.Random(task_seed)
        task_id = f"pg-{split}-{category}-{idx:04d}"
        tasks.append(BUILDERS[category](task_id, split, task_seed, rng))
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PatchGuard-Inkling benchmark splits.")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tasks = generate_tasks(args.split, args.n, args.seed)
    with args.output.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps(task.to_dict(), ensure_ascii=False) + "\n")
    print(f"Wrote {len(tasks)} {args.split} tasks to {args.output}")


if __name__ == "__main__":
    main()
