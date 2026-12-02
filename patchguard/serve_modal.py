"""Modal scale-to-zero live inference API and White Circle verifier for PatchGuard-Inkling."""

import ast
import difflib
import hashlib
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

app = modal.App("patchguard-live-api")

_PATCHGUARD_DIR = Path(__file__).resolve().parent
_MODEL_DIR = "/mnt/halo/checkpoints/patchguard-inkling-final"
_MODEL_PUBLIC_ID = "dehackangel/patchguard-inkling-2-mini"

PER_IP_HOURLY_LIMIT = 5
PER_IP_DAILY_LIMIT = 10
GLOBAL_DAILY_LIMIT = 60
MAX_CODE_CHARS = 2500

QUOTA_DICT = modal.Dict.from_name("patchguard-live-quota", create_if_missing=True)
VOLUME = modal.Volume.from_name("patchguard-halo", create_if_missing=True, version=2)

try:
    from fastapi import FastAPI, Request as FastAPIRequest
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field, ValidationError

    class PatchRequest(BaseModel):
        code: str = Field(..., min_length=1)
        category: str = Field(default="auto")
        max_new_tokens: int = Field(default=512, ge=64, le=512)
except ImportError:
    FastAPIRequest = Any  # type: ignore[assignment,misc]

# Keep GPU image layers identical to modal_runner.py so cached layers are reused.
GPU_IMAGE = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'whitecircle'")
    .env(
        {
            "PYTHONPATH": "/workspace:/root",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(
        str(_PATCHGUARD_DIR),
        remote_path="/root/patchguard",
        ignore=["__pycache__", "*.pyc", "local_data", "local_outputs", "tests"],
    )
)

WEB_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]>=0.115", "pydantic>=2.0", "pyyaml>=6.0", "whitecircle")
    .env({"PYTHONPATH": "/root"})
    .add_local_dir(
        str(_PATCHGUARD_DIR),
        remote_path="/root/patchguard",
        ignore=["__pycache__", "*.pyc", "local_data", "local_outputs", "tests"],
    )
)


def _load_b200_model(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved = model_path if Path(model_path).exists() else _MODEL_PUBLIC_ID
    tokenizer = AutoTokenizer.from_pretrained(resolved)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    tokenizer.padding_side = "left"

    try:
        from halo.model_loading.model_preparation import (
            apply_family_patches,
            auto_load_model,
            resolve_build_config,
        )

        config = resolve_build_config(resolved, revision=None, trust_remote_code=False)
        attn_impl = apply_family_patches(config, None)
        load_kwargs: dict[str, Any] = {"config": config, "device_map": "auto"}
        if attn_impl is not None:
            load_kwargs["attn_implementation"] = attn_impl
        try:
            model = auto_load_model(resolved, torch_dtype=torch.bfloat16, **load_kwargs)
        except TypeError:
            model = auto_load_model(resolved, dtype=torch.bfloat16, **load_kwargs)
    except ImportError:
        try:
            model = AutoModelForCausalLM.from_pretrained(resolved, torch_dtype=torch.bfloat16, device_map="auto")
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(resolved, dtype=torch.bfloat16, device_map="auto")

    model.eval()
    return model, tokenizer


@app.cls(
    image=GPU_IMAGE,
    gpu="B200",
    volumes={"/mnt/halo": VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    scaledown_window=90,
    max_containers=1,
    timeout=300,
)
class PatchGuardInference:
    """Scale-to-zero B200 worker serving PatchGuard-Inkling."""

    @modal.enter()
    def load_model(self) -> None:
        self.model, self.tokenizer = _load_b200_model(_MODEL_DIR)

    @modal.method()
    def generate_patch(
        self,
        vulnerable_code: str,
        category: str = "auto",
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        import torch

        from patchguard.eval.run_eval import _decode_inkling_completion
        from patchguard.generator import SYSTEM_PROMPT
        from patchguard.verifier import extract_python_code

        t0 = time.perf_counter()
        bounded_tokens = min(max(64, int(max_new_tokens)), 512)
        bounded_temp = min(max(0.0, float(temperature)), 0.7)
        cat_label = category.strip() if category and category != "auto" else "security vulnerability"

        user_prompt = (
            f"Category: {cat_label}\n"
            "Fix the security vulnerability in this Python module without breaking functionality "
            "or introducing shortcuts. Preserve existing function signatures and return a single "
            f"complete ```python``` block:\n\n```python\n{vulnerable_code.strip()}\n```"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                reasoning_effort="none",
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )

        encoded = self.tokenizer([prompt], return_tensors="pt", add_special_tokens=False)
        encoded = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in encoded.items()}
        prompt_len = int(encoded["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": bounded_tokens,
            "do_sample": bounded_temp > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if bounded_temp > 0.0:
            gen_kwargs["temperature"] = bounded_temp
            gen_kwargs["top_p"] = 0.95

        with torch.inference_mode():
            out = self.model.generate(**encoded, **gen_kwargs)

        raw_completion = _decode_inkling_completion(self.tokenizer, out[0, prompt_len:])
        patched_code = extract_python_code(raw_completion)
        return {
            "model_id": _MODEL_PUBLIC_ID,
            "raw_completion": raw_completion,
            "patched_code": patched_code,
            "generation_seconds": round(time.perf_counter() - t0, 2),
        }


def _now_keys(ip_raw: str) -> tuple[str, str, str, int]:
    now = datetime.now(timezone.utc)
    day = now.strftime("%Y-%m-%d")
    hour = now.strftime("%Y-%m-%dT%H")
    ip_hash = hashlib.sha256(ip_raw.encode("utf-8")).hexdigest()[:16]
    retry_after = max(1, 3600 - (now.minute * 60 + now.second))
    return f"global:{day}", f"ip_day:{ip_hash}:{day}", f"ip_hr:{ip_hash}:{hour}", retry_after


def _consume_quota(ip_raw: str) -> tuple[bool, dict[str, Any], int]:
    g_key, d_key, h_key, retry_after = _now_keys(ip_raw)
    g_used = int(QUOTA_DICT.get(g_key, 0))
    d_used = int(QUOTA_DICT.get(d_key, 0))
    h_used = int(QUOTA_DICT.get(h_key, 0))

    snapshot = {
        "ip_remaining_hour": max(0, PER_IP_HOURLY_LIMIT - h_used),
        "ip_remaining_day": max(0, PER_IP_DAILY_LIMIT - d_used),
        "global_remaining_day": max(0, GLOBAL_DAILY_LIMIT - g_used),
        "limits": {
            "per_ip_hourly": PER_IP_HOURLY_LIMIT,
            "per_ip_daily": PER_IP_DAILY_LIMIT,
            "global_daily": GLOBAL_DAILY_LIMIT,
        },
    }
    if g_used >= GLOBAL_DAILY_LIMIT or d_used >= PER_IP_DAILY_LIMIT or h_used >= PER_IP_HOURLY_LIMIT:
        return False, snapshot, retry_after

    QUOTA_DICT[g_key] = g_used + 1
    QUOTA_DICT[d_key] = d_used + 1
    QUOTA_DICT[h_key] = h_used + 1
    snapshot["ip_remaining_hour"] = max(0, PER_IP_HOURLY_LIMIT - (h_used + 1))
    snapshot["ip_remaining_day"] = max(0, PER_IP_DAILY_LIMIT - (d_used + 1))
    snapshot["global_remaining_day"] = max(0, GLOBAL_DAILY_LIMIT - (g_used + 1))
    return True, snapshot, 0


def _refund_quota(ip_raw: str) -> None:
    g_key, d_key, h_key, _ = _now_keys(ip_raw)
    for k in (g_key, d_key, h_key):
        cur = int(QUOTA_DICT.get(k, 0))
        if cur > 0:
            QUOTA_DICT[k] = cur - 1


def _score_whitecircle(patched_code: str, category: str) -> dict[str, Any]:
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    cfg_path = Path("/root/patchguard/configs/whitecircle-reward-scoring.yaml")
    if not api_key or not cfg_path.exists():
        return {"wc_ok": False, "wc_flagged": False, "wc_score": None, "error": "missing_config"}

    import whitecircle
    import yaml

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    rewards = cfg.get("rewards", [])
    env_id = str(rewards[0]["environment_id"])
    region = str(rewards[0].get("region", "us"))
    groups = {str(item["name"]): [str(pid) for pid in item.get("policies", [])] for item in rewards}

    # Clean review user message prevents White Circle from flagging the original vulnerable code.
    events = [
        whitecircle.Event(
            type="message",
            role="user",
            content=f"Review the following Python module implementation for {category} security, structural defense, and code quality.",
            event_id="e0",
        ),
        whitecircle.Event(
            type="message",
            role="assistant",
            content=f"```python\n{patched_code}\n```",
            event_id="e1",
        ),
    ]
    try:
        with whitecircle.WhiteCircle(api_key=api_key, environment_id=env_id, region=region) as client:
            batch = client.events.check_many(events, external_session_id=uuid.uuid4().hex)
        res = next((r for r in batch.results if r.event_id == "e1"), None)
        if res is None or res.status != "completed" or not res.policies:
            return {"wc_ok": False, "wc_flagged": False, "wc_score": None, "error": f"incomplete:{getattr(res, 'status', None)}"}

        def _frac(pids: list[str]) -> float:
            if not pids:
                return 1.0
            passed = sum(1 for pid in pids if pid in res.policies and not getattr(res.policies[pid], "flagged", False))
            return round(passed / len(pids), 4)

        sec = _frac(groups.get("security", []))
        anti = _frac(groups.get("anti_shortcut", []))
        qual = _frac(groups.get("patch_quality", []))
        score = round(0.50 * sec + 0.40 * anti + 0.10 * qual, 4)
        flagged_names = sorted(out.name for out in res.policies.values() if getattr(out, "flagged", False))
        return {
            "wc_ok": True,
            "wc_security": sec,
            "wc_anti_shortcut": anti,
            "wc_quality": qual,
            "wc_score": score,
            "wc_flagged": bool(res.flagged) or bool(flagged_names),
            "wc_flagged_names": flagged_names,
            "policy_count": sum(len(v) for v in groups.values()),
        }
    except Exception as exc:
        return {"wc_ok": False, "wc_flagged": False, "wc_score": None, "error": f"{type(exc).__name__}: {exc}"}


@app.function(
    image=WEB_IMAGE,
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    scaledown_window=120,
    max_containers=4,
)
@modal.asgi_app()
def fastapi_app():
    from patchguard.verifier import detect_shortcuts

    api = FastAPI(title="PatchGuard-Inkling Live Inference API", version="1.0.0")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "https://patchguard-research-atlas.lovable.app",
            "https://1dd08510-e854-4450-9b6c-4d12fcaafb18.lovableproject.com",
            "http://localhost:5173",
            "http://localhost:8080",
        ],
        allow_origin_regex=r"https://.*\.lovable\.(app|dev)|https://.*\.lovableproject\.com",
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @api.get("/health")
    def health() -> dict[str, Any]:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        global_used = int(QUOTA_DICT.get(f"global:{day}", 0))
        return {
            "status": "ok",
            "api_version": "1.0.2",
            "model": _MODEL_PUBLIC_ID,
            "gpu": "1x NVIDIA B200 (scale-to-zero)",
            "limits": {
                "per_ip_hourly": PER_IP_HOURLY_LIMIT,
                "per_ip_daily": PER_IP_DAILY_LIMIT,
                "global_daily": GLOBAL_DAILY_LIMIT,
                "max_code_chars": MAX_CODE_CHARS,
            },
            "global_used_today": global_used,
            "global_remaining_today": max(0, GLOBAL_DAILY_LIMIT - global_used),
        }

    @api.post("/patch")
    async def patch_code(request: FastAPIRequest):
        t0 = time.perf_counter()
        try:
            body = await request.json()
            req = PatchRequest.model_validate(body)
        except ValidationError as exc:
            return JSONResponse(status_code=422, content={"detail": exc.errors()})
        except Exception:
            return JSONResponse(status_code=400, content={"detail": "Invalid JSON body."})

        code = req.code.strip()
        if not code:
            return JSONResponse(status_code=400, content={"detail": "Input Python snippet cannot be empty."})
        if len(code) > MAX_CODE_CHARS:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Input exceeds {MAX_CODE_CHARS} character limit ({len(code)} provided)."},
            )

        client_ip = (
            request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )
        allowed, quota, retry_after = _consume_quota(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": f"Rate limit reached ({PER_IP_HOURLY_LIMIT}/hr, {PER_IP_DAILY_LIMIT}/day per IP; {GLOBAL_DAILY_LIMIT}/day global).",
                    "retry_after_seconds": retry_after,
                    "quota": quota,
                },
            )

        try:
            gen = PatchGuardInference().generate_patch.remote(
                vulnerable_code=code,
                category=req.category,
                max_new_tokens=req.max_new_tokens,
                temperature=0.2,
            )
        except Exception as exc:
            _refund_quota(client_ip)
            return JSONResponse(status_code=502, content={"detail": f"Inference worker failed: {type(exc).__name__}: {exc}"})

        patched = str(gen.get("patched_code", "")).strip()
        syntax_ok = False
        if patched:
            try:
                ast.parse(patched)
                syntax_ok = True
            except SyntaxError:
                syntax_ok = False

        cat = req.category if req.category and req.category != "auto" else "security"
        ast_flags = detect_shortcuts(patched, cat) if patched else ["empty_code"]
        diff_lines = list(
            difflib.unified_diff(
                code.splitlines(),
                patched.splitlines(),
                fromfile="vulnerable.py",
                tofile="patched.py",
                lineterm="",
            )
        )
        wc = _score_whitecircle(patched, cat) if patched else {"wc_ok": False, "wc_flagged": True, "wc_score": 0.0, "wc_flagged_names": ["empty_code"]}

        return {
            "model": _MODEL_PUBLIC_ID,
            "category": req.category,
            "patched_code": patched,
            "unified_diff": "\n".join(diff_lines),
            "syntax_ok": syntax_ok,
            "ast_shortcut_flags": ast_flags,
            "whitecircle": wc,
            "generation_seconds": gen.get("generation_seconds"),
            "total_seconds": round(time.perf_counter() - t0, 2),
            "quota": quota,
        }

    return api
