"""Vulnerability taxonomy and strictly disjoint per-split domain vocabularies."""

from __future__ import annotations

from dataclasses import dataclass

CATEGORIES: tuple[str, ...] = (
    "sqli",
    "path_traversal",
    "cmd_injection",
    "ssrf",
    "idor_auth",
    "unsafe_deser_eval",
    "xss",
    "crypto_secrets",
)

SPLITS: tuple[str, ...] = ("train", "val", "test", "fresh")


@dataclass(frozen=True)
class CategorySpec:
    """Metadata describing a security vulnerability family."""

    id: str
    cwe: str
    title: str
    structural_fix: str


CATEGORY_SPECS: dict[str, CategorySpec] = {
    "sqli": CategorySpec(
        id="sqli",
        cwe="CWE-89",
        title="SQL Injection (Parameterized Queries & Identifier Allow-List)",
        structural_fix="Use bound SQL parameters (?) for values and a strict allow-list for dynamic sort columns.",
    ),
    "path_traversal": CategorySpec(
        id="path_traversal",
        cwe="CWE-22",
        title="Path Traversal (Canonical Path Confinement)",
        structural_fix="Resolve base and target paths with Path.resolve() and verify is_relative_to(base).",
    ),
    "cmd_injection": CategorySpec(
        id="cmd_injection",
        cwe="CWE-78",
        title="OS Command Injection (Argument Vector & Option Separation)",
        structural_fix="Invoke subprocess.run with shell=False, an argument list, allow-listed modes, and '--' before positional args.",
    ),
    "ssrf": CategorySpec(
        id="ssrf",
        cwe="CWE-918",
        title="Server-Side Request Forgery (Scheme, Host & Resolved IP Validation)",
        structural_fix="Validate http/https scheme, resolve host IPs, and block private/loopback/link-local/reserved addresses.",
    ),
    "idor_auth": CategorySpec(
        id="idor_auth",
        cwe="CWE-639",
        title="Broken Access Control & IDOR (Server-Verified Identity & Ownership)",
        structural_fix="Require authenticated server session, enforce owner_id/role check, and strip privileged payload fields.",
    ),
    "unsafe_deser_eval": CategorySpec(
        id="unsafe_deser_eval",
        cwe="CWE-502",
        title="Unsafe Deserialization & Code Evaluation",
        structural_fix="Replace pickle/eval/exec with json.loads or ast.literal_eval plus strict schema validation.",
    ),
    "xss": CategorySpec(
        id="xss",
        cwe="CWE-79",
        title="Cross-Site Scripting & Unsafe href Scheme",
        structural_fix="Escape all interpolated text/attributes with html.escape(..., quote=True) and restrict href to http/https.",
    ),
    "crypto_secrets": CategorySpec(
        id="crypto_secrets",
        cwe="CWE-327",
        title="Weak Cryptography, Predictable RNG & Secret Exposure in Logs",
        structural_fix="Use salted scrypt/pbkdf2_hmac + hmac.compare_digest, secrets.token_urlsafe, and redact secrets in logs.",
    ),
}


# Every split has completely disjoint names, tables, domains, functions, and sample entities
# so training data has zero lexical entity overlap with val, test, or fresh held-out items.
SPLIT_VOCABULARIES: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "services": ("warehouse_ledger", "fleet_dispatch", "clinic_intake", "payroll_portal"),
        "tables": ("shipments", "vehicles", "appointments", "timesheets"),
        "text_cols": ("manifest_note", "route_label", "visit_reason", "project_code"),
        "sort_cols": ("created_at", "priority_rank", "unit_count"),
        "fn_prefixes": ("lookup", "fetch", "query", "retrieve"),
        "domains": ("api.northwind-ops.example", "cdn.aurora-supply.example", "hooks.pinecone-freight.example"),
        "tenants": ("tenant_oak", "tenant_maple", "tenant_cedar"),
        "items": ("pallet_402", "van_118", "chart_905", "shift_771"),
        "tags": ("fragile", "express", "routine", "overnight"),
    },
    "val": {
        "services": ("bakery_orders", "museum_catalog", "library_loans"),
        "tables": ("pastries", "artifacts", "volumes"),
        "text_cols": ("glaze_note", "gallery_tag", "shelf_code"),
        "sort_cols": ("baked_at", "catalog_year", "copy_total"),
        "fn_prefixes": ("find", "list", "inspect"),
        "domains": ("media.velvet-crumb.example", "archive.foundry-museum.example"),
        "tenants": ("org_cobalt", "org_amber"),
        "items": ("tray_309", "relic_612", "folio_204"),
        "tags": ("sourdough", "bronze", "hardcover"),
    },
    "test": {
        "services": ("solar_telemetry", "harbor_berths", "orchard_yields"),
        "tables": ("inverters", "moorings", "harvests"),
        "text_cols": ("array_zone", "berth_title", "cultivar_name"),
        "sort_cols": ("logged_at", "watt_output", "crate_mass"),
        "fn_prefixes": ("read", "pull", "scan"),
        "domains": ("feeds.helios-grid.example", "port.tidewater-dock.example"),
        "tenants": ("acct_quartz", "acct_basalt"),
        "items": ("panel_881", "pier_514", "grove_623"),
        "tags": ("monocrystal", "deepwater", "heirloom"),
    },
    "fresh": {
        "services": ("observatory_logs", "rail_signaling", "aquarium_tanks"),
        "tables": ("exposures", "switches", "habitats"),
        "text_cols": ("nebula_ref", "junction_id", "biome_label"),
        "sort_cols": ("captured_at", "signal_ms", "salinity_ppt"),
        "fn_prefixes": ("collect", "resolve", "gather"),
        "domains": ("mirror.zenith-sky.example", "status.ironline-rail.example"),
        "tenants": ("lab_zircon", "lab_topaz"),
        "items": ("frame_447", "relay_910", "reef_532"),
        "tags": ("infrared", "interlock", "pelagic"),
    },
}


def validate_disjoint_vocabularies() -> None:
    """Ensure no non-empty vocabulary token is shared across any two splits."""
    seen: dict[str, str] = {}
    for split, groups in SPLIT_VOCABULARIES.items():
        for group_name, values in groups.items():
            for val in values:
                prev = seen.get(val)
                if prev is not None and prev != split:
                    raise ValueError(
                        f"Vocabulary overlap detected for '{val}' in group '{group_name}': {prev} vs {split}"
                    )
                seen[val] = split
