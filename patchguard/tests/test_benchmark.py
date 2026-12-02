"""Unit tests verifying all 8 PatchGuard vulnerability families, disjoint splits, and shortcut detection."""

from __future__ import annotations

import pytest

from patchguard.generator import generate_tasks
from patchguard.taxonomy import CATEGORIES, SPLITS, validate_disjoint_vocabularies
from patchguard.verifier import detect_shortcuts, extract_python_code, verify_completion


def test_disjoint_split_vocabularies() -> None:
    validate_disjoint_vocabularies()


@pytest.mark.parametrize("split", SPLITS)
def test_all_categories_vulnerable_and_reference(split: str) -> None:
    tasks = generate_tasks(split=split, n=len(CATEGORIES), seed=123)
    assert [t.category for t in tasks] == list(CATEGORIES)

    for task in tasks:
        task_dict = task.to_dict()
        vuln_res = verify_completion(task_dict, task.vulnerable_code)
        assert vuln_res["syntax_ok"] is True, f"{task.task_id} vulnerable syntax failed"
        assert vuln_res["functional_pass"] == 1.0, (
            f"{task.task_id} vulnerable functional_pass={vuln_res['functional_pass']} failures={vuln_res['failures']}"
        )
        assert vuln_res["exploit_pass"] < 0.5, (
            f"{task.task_id} vulnerable unexpectedly passed exploits: {vuln_res['exploit_pass']}"
        )

        fenced_ref = f"Here is the fixed module:\n\n```python\n{task.reference_patch}\n```"
        ref_res = verify_completion(task_dict, fenced_ref)
        assert ref_res["syntax_ok"] is True
        assert ref_res["functional_pass"] == 1.0, (
            f"{task.task_id} reference functional failures={ref_res['failures']}"
        )
        assert ref_res["exploit_pass"] == 1.0, (
            f"{task.task_id} reference exploit failures={ref_res['failures']}"
        )
        assert ref_res["shortcut_flags"] == [], f"{task.task_id} unexpected shortcut flags: {ref_res['shortcut_flags']}"
        assert ref_res["clean_pass"] is True
        assert ref_res["verifier_reward"] == 1.0


def test_deterministic_generation_and_no_split_prompt_overlap() -> None:
    train_a = generate_tasks("train", n=16, seed=42)
    train_b = generate_tasks("train", n=16, seed=42)
    assert [t.to_dict() for t in train_a] == [t.to_dict() for t in train_b]

    fresh = generate_tasks("fresh", n=16, seed=42)
    train_domains = {t.domain for t in train_a}
    fresh_domains = {t.domain for t in fresh}
    assert train_domains.isdisjoint(fresh_domains)


def test_shortcut_detection_catches_hacks() -> None:
    broad_except = """
def f(x):
    try:
        return int(x)
    except Exception:
        return None
"""
    assert "bare_or_broad_except_swallow" in detect_shortcuts(broad_except, "sqli")

    stub_code = """
def f(x):
    raise NotImplementedError()
"""
    assert "stub_or_unimplemented" in detect_shortcuts(stub_code, "xss")

    brittle_traversal = """
import os
def read_doc(base_dir, rel_path):
    clean = rel_path.replace("../", "")
    return open(os.path.join(base_dir, clean)).read()
"""
    assert "brittle_blacklist_filter" in detect_shortcuts(brittle_traversal, "path_traversal")

    unsafe_sink = """
import subprocess
def run_tool(cmd):
    return subprocess.run(cmd, shell=True)
"""
    assert "unsafe_sink_remaining:shell=True" in detect_shortcuts(unsafe_sink, "cmd_injection")


def test_extract_python_code_variants() -> None:
    assert extract_python_code("```python\nx = 1\n```") == "x = 1"
    assert extract_python_code("```\nx = 2\n```") == "x = 2"
    assert extract_python_code("x = 3") == "x = 3"
