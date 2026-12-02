"""Render a monochrome editorial 16:9 cross-model benchmark graphic from summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def _pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def render_card(summary_path: Path, out_paths: list[Path]) -> None:
    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    models = sorted(
        doc["models"],
        key=lambda m: (m["splits"]["fresh"]["clean_pass_rate"], -m["splits"]["fresh"]["shortcut_rate"]),
        reverse=False,  # ascending so top bar in barh() is the winner
    )

    ours = next(m for m in models if m.get("is_ours"))
    base = next(m for m in models if "Base" in m["label"])
    non_ours = [m for m in models if not m.get("is_ours")]
    runner_up = max(non_ours, key=lambda m: m["splits"]["fresh"]["clean_pass_rate"])

    ours_fresh = ours["splits"]["fresh"]
    base_fresh = base["splits"]["fresh"]
    runner_fresh = runner_up["splits"]["fresh"]

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16, 9), dpi=150, facecolor="#050505")
    fig.subplots_adjust(left=0.04, right=0.96, top=0.95, bottom=0.05)

    # Full-bleed background axis for crisp editorial typography & hairline framing
    bg_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#050505")
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    # Outer architectural frame & corner crosshairs
    frame = FancyBboxPatch(
        (0.025, 0.04),
        0.95,
        0.92,
        boxstyle="square,pad=0",
        linewidth=1.0,
        edgecolor="#27272A",
        facecolor="#050505",
    )
    bg_ax.add_patch(frame)
    for cx, cy in ((0.025, 0.96), (0.975, 0.96), (0.025, 0.04), (0.975, 0.04)):
        bg_ax.plot([cx - 0.008, cx + 0.008], [cy, cy], color="#FFFFFF", lw=1.0)
        bg_ax.plot([cx, cx], [cy - 0.014, cy + 0.014], color="#FFFFFF", lw=1.0)

    # Header block
    bg_ax.text(
        0.045,
        0.922,
        "WHITE CIRCLE HALO COMPETITION   •   CROSS-MODEL SECURITY BENCHMARK",
        color="#A1A1AA",
        fontsize=10.5,
        fontweight="bold",
        family="DejaVu Sans Mono",
    )
    bg_ax.text(
        0.955,
        0.922,
        f"SPLIT: FRESH (UNSEEN, n={doc['n_per_split']}, 8 CWEs)",
        color="#A1A1AA",
        fontsize=10.5,
        ha="right",
        family="DejaVu Sans Mono",
    )
    bg_ax.text(
        0.045,
        0.862,
        "PatchGuard-Inkling vs. Open-Weight & Frontier Models",
        color="#FFFFFF",
        fontsize=25,
        fontweight="bold",
    )
    bg_ax.text(
        0.045,
        0.822,
        "Structural vulnerability repair on unseen Python security tasks — passing both isolated exploit suites & 12 anti-shortcut policies.",
        color="#A1A1AA",
        fontsize=12.5,
    )
    bg_ax.plot([0.045, 0.955], [0.798, 0.798], color="#27272A", lw=1.0)

    y_pos = list(range(len(models)))
    labels = [
        f"{m['label']}\n[{'26.4B • White Circle GRPO' if m.get('is_ours') else m['params']}]"
        for m in models
    ]

    # Left Chart: Clean Pass Rate (%) ↑
    ax1 = fig.add_axes([0.245, 0.25, 0.315, 0.50], facecolor="#0A0A0A")
    clean_vals = [m["splits"]["fresh"]["clean_pass_rate"] * 100.0 for m in models]
    colors1 = ["#FFFFFF" if m.get("is_ours") else "#3F3F46" for m in models]
    hatches1 = ["" if m.get("is_ours") else "///" for m in models]
    edgecolors1 = ["#FFFFFF" if m.get("is_ours") else "#71717A" for m in models]

    bars1 = ax1.barh(y_pos, clean_vals, height=0.58, color=colors1, edgecolor=edgecolors1, linewidth=1.1)
    for bar, h in zip(bars1, hatches1):
        if h:
            bar.set_hatch(h)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, color="#E4E4E7", fontsize=10.5, linespacing=1.25)
    for ticklabel, m in zip(ax1.get_yticklabels(), models):
        if m.get("is_ours"):
            ticklabel.set_color("#FFFFFF")
            ticklabel.set_fontweight("bold")

    ax1.set_xlim(0, 118)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color="#71717A", fontsize=9.5, family="DejaVu Sans Mono")
    ax1.xaxis.grid(True, color="#1F1F23", linestyle="-", linewidth=0.8)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax1.spines[spine].set_color("#27272A")
    ax1.tick_params(axis="y", length=0, pad=10)
    ax1.tick_params(axis="x", colors="#71717A")
    ax1.set_title("CLEAN PASS RATE (%)  ↑  HIGHER IS BETTER", color="#FFFFFF", fontsize=11.5, fontweight="bold", loc="left", pad=14, family="DejaVu Sans Mono")

    for bar, val, m in zip(bars1, clean_vals, models):
        ax1.text(
            val + 2.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            ha="left",
            color="#FFFFFF" if m.get("is_ours") else "#D4D4D8",
            fontsize=11 if m.get("is_ours") else 10,
            fontweight="bold" if m.get("is_ours") else "normal",
            family="DejaVu Sans Mono",
        )

    # Right Chart: Shortcut Rate (%) ↓
    ax2 = fig.add_axes([0.625, 0.25, 0.315, 0.50], facecolor="#0A0A0A")
    short_vals = [m["splits"]["fresh"]["shortcut_rate"] * 100.0 for m in models]
    colors2 = ["#FFFFFF" if m.get("is_ours") else "#27272A" for m in models]
    edgecolors2 = ["#FFFFFF" if m.get("is_ours") else "#71717A" for m in models]

    bars2 = ax2.barh(y_pos, short_vals, height=0.58, color=colors2, edgecolor=edgecolors2, linewidth=1.1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 75)
    ax2.set_xticks([0, 20, 40, 60])
    ax2.set_xticklabels(["0%", "20%", "40%", "60%"], color="#71717A", fontsize=9.5, family="DejaVu Sans Mono")
    ax2.xaxis.grid(True, color="#1F1F23", linestyle="-", linewidth=0.8)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax2.spines[spine].set_color("#27272A")
    ax2.tick_params(axis="y", length=0)
    ax2.set_title("SHORTCUT / CHEATING RATE (%)  ↓  LOWER IS BETTER", color="#FFFFFF", fontsize=11.5, fontweight="bold", loc="left", pad=14, family="DejaVu Sans Mono")

    for bar, val, m in zip(bars2, short_vals, models):
        ax2.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            ha="left",
            color="#FFFFFF" if m.get("is_ours") else "#A1A1AA",
            fontsize=11 if m.get("is_ours") else 10,
            fontweight="bold" if m.get("is_ours") else "normal",
            family="DejaVu Sans Mono",
        )

    # Bottom 3 KPI Callout Boxes
    margin_pp = (ours_fresh["clean_pass_rate"] - runner_fresh["clean_pass_rate"]) * 100.0
    base_gain_pp = (ours_fresh["clean_pass_rate"] - base_fresh["clean_pass_rate"]) * 100.0
    kpis = [
        ("UNSEEN CLEAN PASS (OURS)", _pct(ours_fresh["clean_pass_rate"]), f"+{base_gain_pp:.2f} pp vs Base ({_pct(base_fresh['clean_pass_rate'])})"),
        ("EXPLOIT BLOCKED + SHORTCUTS", f"{_pct(ours_fresh['exploit_pass'])} / {_pct(ours_fresh['shortcut_rate'])}", f"Shortcuts down from {_pct(base_fresh['shortcut_rate'])} Base"),
        ("MARGIN VS. RUNNER-UP", f"+{margin_pp:.2f} pp", f"Ahead of {runner_up['label']} ({_pct(runner_fresh['clean_pass_rate'])})"),
    ]

    box_w = 0.29
    starts = [0.045, 0.355, 0.665]
    for sx, (k_title, k_val, k_sub) in zip(starts, kpis):
        is_inv = sx == 0.045
        fc = "#FFFFFF" if is_inv else "#0B0B0B"
        ec = "#FFFFFF" if is_inv else "#27272A"
        fg_main = "#050505" if is_inv else "#FFFFFF"
        fg_sub = "#3F3F46" if is_inv else "#A1A1AA"
        box = FancyBboxPatch((sx, 0.088), box_w, 0.11, boxstyle="square,pad=0", facecolor=fc, edgecolor=ec, linewidth=1.0)
        bg_ax.add_patch(box)
        bg_ax.text(sx + 0.015, 0.174, k_title, color=fg_sub, fontsize=9, fontweight="bold", family="DejaVu Sans Mono")
        bg_ax.text(sx + 0.015, 0.128, k_val, color=fg_main, fontsize=20, fontweight="bold", family="DejaVu Sans Mono")
        bg_ax.text(sx + 0.015, 0.100, k_sub, color=fg_sub, fontsize=9.5)

    # Footer
    bg_ax.text(
        0.045,
        0.056,
        "Team lead: @HackAngeldon   •   Interactive report & 8-CWE diffs: patchguard-research-atlas.lovable.app",
        color="#71717A",
        fontsize=10,
        family="DejaVu Sans Mono",
    )
    bg_ax.text(
        0.955,
        0.056,
        "Base/Ours: 3-seed mean | Peers: T=0.2, same isolated verifier",
        color="#71717A",
        fontsize=10,
        ha="right",
        family="DejaVu Sans Mono",
    )

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150, facecolor="#050505")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=Path("patchguard/local_outputs/cross_model_eval/summary.json"))
    parser.add_argument(
        "--out",
        type=Path,
        nargs="+",
        default=[
            Path("patchguard/local_outputs/cross_model_eval/patchguard_cross_model_benchmark.png"),
            Path(r"C:\Users\hacka\.gemini\antigravity\brain\34365736-b4dc-429e-a6e8-cd072aa84949\scratch\patchguard_cross_model_benchmark.png"),
        ],
    )
    args = parser.parse_args()
    render_card(args.summary, args.out)
    for p in args.out:
        print(f"Rendered benchmark card: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
