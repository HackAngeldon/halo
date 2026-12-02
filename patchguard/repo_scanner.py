"""Static AST security triage scanner for public Python GitHub repositories."""

from __future__ import annotations

import ast
import json
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

_GITHUB_REPO_RE = re.compile(
    r"^(?:https?://github\.com/)?([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?:/.*)?$"
)
_SKIP_DIR_PARTS = ("test", "tests", "migrations", "venv", ".venv", "node_modules", "site-packages", "dist", "build")
_MAX_FILE_BYTES = 35_000
_MAX_SNIPPET_CHARS = 2400


def parse_github_repo(repo_url: str) -> tuple[str, str]:
    """Validate and extract (owner, repo) from a public GitHub repository URL or slug."""
    raw = repo_url.strip().rstrip("/")
    if raw.startswith(("http://", "https://")) and not raw.lower().startswith("https://github.com/"):
        raise ValueError("Only public https://github.com/<owner>/<repo> URLs or owner/repo slugs are allowed.")
    match = _GITHUB_REPO_RE.match(raw)
    if not match:
        raise ValueError("Enter a valid GitHub repository URL (e.g., https://github.com/owner/repo) or owner/repo.")
    owner, repo = match.group(1), match.group(2)
    if owner.lower() in {"http:", "https:", "127.0.0.1", "localhost"}:
        raise ValueError("Invalid GitHub repository owner.")
    return owner, repo


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        parts = [node.func.attr]
        cur = node.func.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _is_dynamic_sql_or_html(expr: ast.expr) -> bool:
    if isinstance(expr, ast.JoinedStr):
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Mod, ast.Add)):
        return True
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == "format":
        return True
    return False


def _extract_imports_and_function(lines: list[str], fn_node: ast.AST | None, target_line: int) -> str:
    import_lines: list[str] = []
    for ln in lines[:60]:
        stripped = ln.strip()
        if stripped.startswith(("import ", "from ")) and len("\n".join(import_lines)) < 400:
            import_lines.append(ln)

    if fn_node is not None and hasattr(fn_node, "lineno") and hasattr(fn_node, "end_lineno"):
        start = max(1, int(fn_node.lineno))
        end = min(len(lines), int(fn_node.end_lineno or start))
        body_lines = lines[start - 1 : end]
    else:
        lo = max(0, target_line - 10)
        hi = min(len(lines), target_line + 15)
        body_lines = lines[lo:hi]

    header = "\n".join(import_lines).strip()
    body = "\n".join(body_lines).rstrip()
    combined = f"{header}\n\n{body}".strip() if header else body
    if len(combined) > _MAX_SNIPPET_CHARS:
        combined = combined[: _MAX_SNIPPET_CHARS - 20].rstrip() + "\n# ... trimmed ..."
    return combined


def scan_python_source(source: str, file_path: str) -> list[dict[str, Any]]:
    """Run deterministic AST vulnerability triage on a single Python source file."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    lines = source.splitlines()
    findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    parent_map: dict[ast.AST, ast.FunctionDef | ast.AsyncFunctionDef | None] = {}

    def _visit(node: ast.AST, cur_fn: ast.FunctionDef | ast.AsyncFunctionDef | None) -> None:
        parent_map[node] = cur_fn
        next_fn = node if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else cur_fn
        for child in ast.iter_child_nodes(node):
            _visit(child, next_fn)

    _visit(tree, None)

    def _add(node: ast.AST, category: str, severity: str, title: str, reason: str) -> None:
        fn = parent_map.get(node)
        fn_name = fn.name if fn is not None else "<module>"
        key = (file_path, fn_name, category)
        if key in seen_keys:
            return
        seen_keys.add(key)
        line_no = int(getattr(node, "lineno", 1))
        snippet = _extract_imports_and_function(lines, fn, line_no)
        if not snippet.strip():
            return
        findings.append(
            {
                "id": f"{file_path}:{line_no}:{category}",
                "file_path": file_path,
                "line": line_no,
                "function_name": fn_name,
                "category": category,
                "severity": severity,
                "title": title,
                "reason": reason,
                "snippet": snippet,
            }
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node)

            # 1. Command injection
            if name in {"os.system", "os.popen"}:
                _add(node, "cmd_injection", "HIGH", "OS Command Injection", f"Unsafe shell execution via `{name}(...)`.")
            elif name.startswith("subprocess.") and any(
                kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            ):
                _add(node, "cmd_injection", "HIGH", "Subprocess shell=True", f"`{name}(..., shell=True)` allows command injection.")

            # 2. Unsafe deserialization / eval
            elif name in {"eval", "exec", "pickle.loads", "pickle.load", "marshal.loads"}:
                _add(node, "unsafe_deser_eval", "HIGH", "Unsafe Eval / Deserialization", f"Arbitrary code execution sink `{name}(...)`.")
            elif name == "yaml.load" and not any(
                kw.arg == "Loader" and isinstance(kw.value, ast.Attribute | ast.Name) and "SafeLoader" in ast.dump(kw.value)
                for kw in node.keywords
            ):
                _add(node, "unsafe_deser_eval", "HIGH", "Unsafe YAML Loader", "`yaml.load(...)` without `SafeLoader` enables object execution.")

            # 3. SQL injection
            elif name.endswith(".execute") and node.args and _is_dynamic_sql_or_html(node.args[0]):
                _add(node, "sqli", "HIGH", "SQL Injection", "Dynamic string formatting inside `.execute(...)` instead of bound parameters.")

            # 4. SSRF
            elif name in {"requests.get", "requests.post", "requests.request", "urllib.request.urlopen", "urlopen", "httpx.get"}:
                fn = parent_map.get(node)
                fn_src = ast.get_source_segment(source, fn) if fn is not None else source
                has_const_url = bool(node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str))
                if not has_const_url and fn_src and "ipaddress" not in fn_src:
                    _add(node, "ssrf", "MEDIUM", "Potential SSRF Sink", f"Outbound HTTP request via `{name}(...)` without IP/host allowlist guard.")

            # 5. Path traversal
            elif name in {"open", "send_file", "send_from_directory"} and node.args:
                arg0 = node.args[0]
                is_joined = isinstance(arg0, ast.Call) and _call_name(arg0) == "os.path.join"
                if (is_joined or _is_dynamic_sql_or_html(arg0)):
                    fn = parent_map.get(node)
                    fn_src = ast.get_source_segment(source, fn) if fn is not None else source
                    if fn_src and "resolve(" not in fn_src:
                        _add(node, "path_traversal", "MEDIUM", "Path Traversal Risk", f"`{name}(...)` reads dynamic path without `.resolve()` boundary check.")

            # 6. XSS
            elif name in {"render_template_string", "Markup", "markupsafe.Markup"} and node.args and _is_dynamic_sql_or_html(node.args[0]):
                _add(node, "xss", "MEDIUM", "Template / XSS Injection", f"Unescaped dynamic content passed to `{name}(...)`.")

            # 7. Weak crypto
            elif name in {"hashlib.md5", "hashlib.sha1"}:
                _add(node, "crypto_secrets", "MEDIUM", "Weak Cryptographic Hash", f"Broken/weak digest `{name}(...)` used.")

    return findings


def _fetch_json(url: str, timeout: float = 12.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "patchguard-repo-scanner/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_text(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "patchguard-repo-scanner/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(_MAX_FILE_BYTES + 1)
    if len(raw) > _MAX_FILE_BYTES:
        return ""
    return raw.decode("utf-8", errors="ignore")


def scan_github_repo(repo_url: str, max_files: int = 12) -> dict[str, Any]:
    """Fetch up to `max_files` Python files from a public GitHub repo and run AST triage."""
    owner, repo = parse_github_repo(repo_url)
    meta = _fetch_json(f"https://api.github.com/repos/{owner}/{repo}")
    branch = str(meta.get("default_branch") or "main")
    tree_resp = _fetch_json(f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1")

    py_blobs = [
        item for item in (tree_resp.get("tree") or [])
        if item.get("type") == "blob"
        and str(item.get("path", "")).endswith(".py")
        and int(item.get("size") or 0) <= _MAX_FILE_BYTES
    ]

    def _priority(item: dict[str, Any]) -> tuple[int, int, int, str]:
        p = str(item.get("path", ""))
        lower_parts = [part.lower() for part in p.split("/")]
        fname = lower_parts[-1] if lower_parts else p.lower()
        is_noise = any(any(skip == part or part.startswith("test_") or part == "tests.py" for skip in _SKIP_DIR_PARTS) for part in lower_parts)
        is_init = fname == "__init__.py"
        is_entrypoint = fname in {"app.py", "main.py", "views.py", "routes.py", "api.py", "auth.py", "db.py", "handlers.py", "server.py"}
        return (1 if is_noise else 0, 1 if is_init else 0, 0 if is_entrypoint else 1, p)

    py_blobs.sort(key=_priority)
    selected = py_blobs[: min(max(1, max_files), 15)]

    findings: list[dict[str, Any]] = []
    files_scanned = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(
                _fetch_text,
                f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{item['path']}",
            ): str(item["path"])
            for item in selected
        }
        for fut in as_completed(futs):
            path = futs[fut]
            try:
                src = fut.result()
            except Exception:
                continue
            if not src.strip():
                continue
            files_scanned += 1
            findings.extend(scan_python_source(src, path))

    sev_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    findings.sort(key=lambda f: (sev_rank.get(f["severity"], 9), f["file_path"], f["line"]))
    return {
        "repo": f"{owner}/{repo}",
        "branch": branch,
        "total_python_files": len(py_blobs),
        "files_scanned": files_scanned,
        "findings_count": len(findings[:15]),
        "findings": findings[:15],
    }
