#!/usr/bin/env python3
"""Reproduce the 4-panel ButterflyRes vs. Official LoopRes Qwen3-4B Master Figure.

Usage (from repo root):
    python figures/plot_master_figure.py \
        --results-dir results \
        --curves-json archives/live_curves_20261219.json \
        --output figures/butterfly_loop_master_20261219.png

`live_curves_20261219.json` is archived in `archives/training_curves_archive.tar.gz` on ModelScope
(`torushy/butterfly-loop`). If `--curves-json` is omitted or absent, Panel A falls back to the 50-step
windowed curve summaries stored directly in `results/bc10_scaling_curves.json`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#E2E8F0",
    "legend.framealpha": 0.95,
})


def paired_delta_xy(
    run_dict: dict[str, list[float]],
    base_dict: dict[str, list[float]],
    min_step: int = 60,
    max_step: int | None = 2000,
    win: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    common = sorted(
        int(k) for k in run_dict.keys()
        if k in base_dict and int(k) >= min_step and (max_step is None or int(k) <= max_step)
    )
    deltas = np.array([run_dict[str(s)][0] - base_dict[str(s)][0] for s in common], dtype=float)
    steps_arr = np.array(common, dtype=float)
    if len(deltas) < win:
        return steps_arr, deltas
    cs = np.cumsum(np.insert(deltas, 0, 0.0))
    sm = (cs[win:] - cs[:-win]) / win
    return steps_arr[win - 1:], sm


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=repo_root / "results")
    parser.add_argument("--curves-json", type=Path, default=repo_root / "archives" / "live_curves_20261219.json")
    parser.add_argument("--output", type=Path, default=repo_root / "figures" / "butterfly_loop_master_20261219.png")
    args = parser.parse_args()

    res_dir = args.results_dir
    bc10_json = json.loads((res_dir / "bc10_scaling_curves.json").read_text(encoding="utf-8"))
    audit_3way = json.loads((res_dir / "bc90_vs_bc82_vs_off_4b_ckpt2000_5math_paired_audit.json").read_text(encoding="utf-8"))
    audit_2x2 = json.loads((res_dir / "bc90_4b_2x2_ckpt2000_5math_paired_audit.json").read_text(encoding="utf-8"))
    el_all = json.loads((res_dir / "elastic_depth_4b_L2345_results.json").read_text(encoding="utf-8"))
    el_bc90 = el_all["elastic_depth_bc90_4b_L2345_math500_rows100"]
    serv = json.loads((res_dir / "serving_4b_matched2k_unconfounded.json").read_text(encoding="utf-8"))

    curves = json.loads(args.curves_json.read_text(encoding="utf-8")) if args.curves_json.exists() else None
    bc10h_4b_steps = bc10_json["bc10h_4b"].get("per_step_ce_gradnorm") or (curves.get("bc10h_4b") if curves else None)

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.0), dpi=220)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.895, bottom=0.068, wspace=0.20, hspace=0.31)

    fig.suptitle(
        "ButterflyRes (BC-8.2 / BC-9.0 / BC-10H) vs. Official LoopRes (Block AttnRes) — Qwen3-4B Pure-SFT (L=3)",
        fontsize=15.5, fontweight="bold", color="#0F172A", y=0.967,
    )
    fig.text(
        0.5, 0.930,
        "Strict 1:1 Pure-SFT (Same Qwen3-4B-Base, Qwen3-235B-16k Data, 262k tok/step, Seed=42, Zero RL) · 0.54× Params (BC-9.0) & 0.06× Params (BC-10H)",
        ha="center", va="center", fontsize=10.4, color="#475569",
    )

    C_OFF = "#475569"
    C_OFF_SL = "#3B82F6"
    C_BC82 = "#0D9488"
    C_BC90 = "#DC2626"
    C_BC90_SL = "#7C3AED"
    C_BC10H = "#EA580C"

    # =====================================================================
    # PANEL A: 4B Paired ΔCE vs Official 4B PS (incl. BC-10H 4B +42K)
    # =====================================================================
    ax = axes[0, 0]
    ax.axhline(0.0, color=C_OFF, lw=1.6, ls="--", zorder=2, label="Official LoopRes 4B PS (686K params, 0.000)")
    ax.axhspan(-0.016, 0.0, color="#ECFDF5", alpha=0.55, zorder=0)
    ax.text(1990, -0.0012, "▼ Lower CE (better than Official 4B)", ha="right", va="top", fontsize=8.4, color="#047857", style="italic")

    if curves is not None:
        x, y = paired_delta_xy(curves["sl_4b"], curves["off_4b"], 100, 2000, win=60)
        ax.plot(x, y, color=C_OFF_SL, lw=1.7, ls=":", label="Official 4B SL (1×KV, 36L)", zorder=2)

        x, y = paired_delta_xy(curves["bc82_4b"], curves["off_4b"], 100, 2000, win=60)
        ax.plot(x, y, color=C_BC82, lw=2.1, label="BC-8.2 4B PS (369K = 0.54×)  [+5.13 pp]", zorder=3)

        x, y = paired_delta_xy(curves["bc90_4b_sl"], curves["off_4b"], 100, 2000, win=60)
        ax.plot(x, y, color=C_BC90_SL, lw=2.2, label="BC-9.0 4B SL (1×KV, clip 0.5%) [+4.05 pp]", zorder=4)

        x, y = paired_delta_xy(curves["bc90_4b_ps"], curves["off_4b"], 100, 2000, win=60)
        ax.plot(x, y, color=C_BC90, lw=2.6, label="BC-9.0 4B PS (369K = 0.54×)  [+7.47 pp, 6.8σ]", zorder=5)

        if bc10h_4b_steps is not None:
            max_10h = max(int(k) for k in bc10h_4b_steps.keys())
            x10, y10 = paired_delta_xy(bc10h_4b_steps, curves["off_4b"], 80, max_10h, win=30)
            ax.plot(x10, y10, color=C_BC10H, lw=2.8, label=f"BC-10H 4B (+42K = 16.3× smaller, 1..{max_10h}, 100% > Off)", zorder=6)
            ax.scatter([x10[-1]], [y10[-1]], color=C_BC10H, s=46, edgecolor="white", lw=0.9, zorder=7)
            ax.annotate(
                f"BC-10H 4B (+42K, 16.3× smaller)\n101..{max_10h}: 100% win vs Official!",
                xy=(x10[-1], y10[-1]), xytext=(520, -0.0135),
                fontsize=8.3, fontweight="bold", color=C_BC10H,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.9),
                arrowprops=dict(arrowstyle="->", color=C_BC10H, lw=1.2, connectionstyle="arc3,rad=-0.12"),
            )
        ax.annotate(
            "BC-9.0 4B PS @2k:\n-0.0041 vs Off (100% win)\n-0.0011 vs BC-8.2 (99% win)",
            xy=(2000, y[-1]), xytext=(1320, -0.0098),
            fontsize=8.3, fontweight="bold", color=C_BC90,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.9),
            arrowprops=dict(arrowstyle="->", color=C_BC90, lw=1.2),
        )
    else:
        wins_off = bc10_json["bc10h_4b"]["vs_official_4b"]
        xs, ys = [], []
        for k, v in wins_off.items():
            if k.startswith("steps_"):
                lo, hi = v["window"]
                xs.append(0.5 * (lo + hi))
                ys.append(v["mean_delta_ce"])
        ax.plot(xs, ys, marker="o", color=C_BC10H, lw=2.6, label="BC-10H 4B 50-step windows vs Official 4B")

    ax.set_title("A. Qwen3-4B Paired ΔCE vs. Official LoopRes (ckpt-2000 + BC-10H 4B)", loc="left", pad=8)
    ax.set_xlabel("Training Step (262,144 tokens / step)")
    ax.set_ylabel("Paired ΔCE = CE(Method) − CE(Official 4B)")
    ax.set_xlim(90, 2060)
    ax.set_ylim(-0.0155, 0.0052)
    ax.grid(True, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.0, handlelength=2.1)

    # =====================================================================
    # PANEL B: Verified 4B ckpt-2000 5-Math Strict Pass@1 (N=2,774 Paired)
    # =====================================================================
    ax = axes[0, 1]
    benches = [
        ("AIME25", "aime25"),
        ("AIME26", "aime26"),
        ("AMC23", "amc23"),
        ("Olympiad", "olympiadbench"),
        ("MATH-500", "math500"),
        ("5-Math\nMacro", None),
    ]
    off_m = audit_3way["models"]["official_4b_ps_ckpt2000"]["summary"]
    bc82_m = audit_3way["models"]["bc82_4b_ps_ckpt2000"]["summary"]
    bc90_m = audit_3way["models"]["bc90_4b_ps_ckpt2000"]["summary"]
    bc90_sl_m = audit_2x2["models"]["bc90_4b_sl_ckpt2000"]["summary"]

    off_s = [off_m["per_benchmark"][k]["strict_post_think_pass1"] if k else off_m["macro_strict_post_think_pass1"] for _, k in benches]
    bc82_s = [bc82_m["per_benchmark"][k]["strict_post_think_pass1"] if k else bc82_m["macro_strict_post_think_pass1"] for _, k in benches]
    bc90_s = [bc90_m["per_benchmark"][k]["strict_post_think_pass1"] if k else bc90_m["macro_strict_post_think_pass1"] for _, k in benches]
    bc90_sl_strict = [
        bc90_sl_m["per_benchmark"][k]["strict_post_think_pass1"] if k else bc90_sl_m["macro_strict_post_think_pass1"]
        for _, k in benches
    ]

    idx = np.arange(len(benches))
    w = 0.20
    ax.axvspan(4.52, 5.48, color="#FEF2F2", alpha=0.75, zorder=0)
    ax.axvline(4.52, color="#94A3B8", ls=":", lw=1.0, zorder=1)

    ax.bar(idx - 1.5 * w, off_s, width=w, color="#94A3B8", edgecolor="#475569", lw=0.7, label="Official 4B PS (72L 2×KV, 362 pre)", zorder=3)
    ax.bar(idx - 0.5 * w, bc90_sl_strict, width=w, color=C_BC90_SL, edgecolor="#5B21B6", lw=0.7, label="BC-9.0 4B SL (36L 1×KV, 0 pre!)", zorder=3)
    ax.bar(idx + 0.5 * w, bc82_s, width=w, color=C_BC82, edgecolor="#0F766E", lw=0.7, label="BC-8.2 4B PS (72L 2×KV, 270 pre)", zorder=3)
    ax.bar(idx + 1.5 * w, bc90_s, width=w, color=C_BC90, edgecolor="#991B1B", lw=0.7, label="BC-9.0 4B PS (72L 2×KV, 122 pre)", zorder=3)

    for i in range(len(benches)):
        d90 = bc90_s[i] - off_s[i]
        top_y = max(off_s[i], bc90_sl_strict[i], bc82_s[i], bc90_s[i])
        is_macro = i == 5
        txt = f"+{d90:.2f} pp" + ("\n(6.8σ, p=7.9e-12)" if is_macro else "")
        ax.text(
            idx[i], top_y + (2.0 if not is_macro else 2.2),
            txt, ha="center", va="bottom",
            fontsize=8.3 if not is_macro else 8.6, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8) if is_macro else None,
        )
        ax.text(idx[i] + 1.5 * w, bc90_s[i] - 3.5, f"{bc90_s[i]:.1f}", ha="center", va="top", fontsize=6.7, color="white", fontweight="bold", rotation=90, zorder=6)

    ax.text(
        0.015, 0.68,
        "5/5 Benchmarks Won (p < 0.05):\n• BC-9.0 PS: 55.56% Off / 51.78% Str (+7.47 pp)\n• BC-9.0 SL (1×KV): 52.95% / 48.35% (+4.05 pp, 0 pre!)\n• Macro Unclosed: 39.5% → 28.7% (−10.8 pp, 9.0σ)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.9, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.85),
    )

    ax.set_title("B. Verified 4B ckpt-2000 5-Math Strict </think> Pass@1 (N=2,774 Paired)", loc="left", pad=8)
    ax.set_xticks(idx)
    ax.set_xticklabels([b[0] for b in benches], fontsize=9.3, fontweight="bold")
    ax.set_ylabel("Strict Post-</think> Pass@1 (%)")
    ax.set_ylim(0, 108)
    ax.grid(True, axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=7.9, ncol=1)

    # =====================================================================
    # PANEL C: 4B Zero-Shot Elastic Depth L=2, 3, 4, 5 (MATH-500 N=100)
    # =====================================================================
    ax = axes[1, 0]
    Ls = np.array([2, 3, 4, 5])
    el_runs = el_all["elastic_depth_bc82_off_bc90_1.7b_L2345_math500_rows100"]
    off_el = [el_runs[f"official_4b_L{L}"]["strict_post_think_pass1"] for L in Ls]
    bc82_el = [el_runs[f"bc82_4b_L{L}"]["strict_post_think_pass1"] for L in Ls]
    bc90_ps_el = [el_bc90[f"bc90_4b_ps_L{L}"]["strict_post_think_pass1"] for L in Ls]
    bc90_sl_el = [el_bc90[f"bc90_4b_sl_L{L}"]["strict_post_think_pass1"] for L in Ls]

    ax.axvline(3, color="#CBD5E1", ls=":", lw=1.6, zorder=1)
    ax.text(3.04, 24, "Trained Depth (L=3)", fontsize=8.4, color="#64748B", style="italic")

    ax.plot(Ls, off_el, marker="s", ms=7.5, lw=2.2, ls="--", color=C_OFF, label="Official 4B PS (L>3 crashes natively; cloned keys degrade)", zorder=3)
    ax.plot(Ls, bc82_el, marker="o", ms=7.5, lw=2.4, color=C_BC82, label="BC-8.2 4B PS (native 0-edit: 89% at L=5, +23 pp!)", zorder=4)
    ax.plot(Ls, bc90_ps_el, marker="^", ms=8.0, lw=2.5, color=C_BC90, label="BC-9.0 4B PS (native 0-edit: 87% L=3, 85% L=5)", zorder=5)
    ax.plot(Ls, bc90_sl_el, marker="D", ms=7.5, lw=2.6, color=C_BC90_SL, label="BC-9.0 4B SL (CONSTANT 36L 1×KV: 82–84% all L!)", zorder=6)

    ax.annotate("+50 pp vs Off\n(1,337 tok/s, 36L!)", xy=(2, 82.0), xytext=(2.18, 92.0),
                fontsize=8.3, fontweight="bold", color=C_BC90_SL,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F5F3FF", edgecolor="#C4B5FD", lw=0.85),
                arrowprops=dict(arrowstyle="->", color=C_BC90_SL, lw=1.1))
    ax.annotate("Official L=2\ncollapse (32%)", xy=(2, 32.0), xytext=(2.25, 36.0),
                fontsize=8.2, fontweight="bold", color=C_OFF,
                arrowprops=dict(arrowstyle="->", color=C_OFF, lw=1.0))
    ax.annotate("89% (+23 pp)\n0 weight edits!", xy=(5, 89.0), xytext=(4.25, 95.5),
                fontsize=8.3, fontweight="bold", color=C_BC82,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#5EEAD4", lw=0.85),
                arrowprops=dict(arrowstyle="->", color=C_BC82, lw=1.1))
    ax.annotate("66% (cloned\nkeys degrade)", xy=(5, 66.0), xytext=(4.15, 53.0),
                fontsize=8.2, fontweight="bold", color=C_OFF,
                arrowprops=dict(arrowstyle="->", color=C_OFF, lw=1.0))

    ax.set_title("C. 4B Zero-Shot Elastic Depth L=2,3,4,5 (Trained L=3, MATH-500 N=100)", loc="left", pad=8)
    ax.set_xlabel("Inference Loop Depth L (Zero Weight Edits for ButterflyRes)")
    ax.set_ylabel("Strict Post-</think> Pass@1 (%)")
    ax.set_xticks([2, 3, 4, 5])
    ax.set_xticklabels(["L=2\n(0.67× loop)", "L=3\n(Trained)", "L=4\n(1.33× loop)", "L=5\n(1.67× loop)"], fontweight="bold")
    ax.set_xlim(1.75, 5.25)
    ax.set_ylim(20, 106)
    ax.grid(True, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", fontsize=7.9, bbox_to_anchor=(0.56, 0.02))

    # =====================================================================
    # PANEL D: 100% Unconfounded Matched-2k 4B Serving Pareto (80G & 24G)
    # =====================================================================
    ax = axes[1, 1]
    sruns = serv["runs"]
    pts_80 = [
        ("Official 4B PS", sruns["official_4b_ps_2k_cap80g_n150"]["correct_per_min_strict"], sruns["official_4b_ps_2k_cap80g_n150"]["strict_post_think_pass1"], C_OFF, "s"),
        ("Official 4B SL", sruns["official_4b_sl_2k_cap80g_n150"]["correct_per_min_strict"], sruns["official_4b_sl_2k_cap80g_n150"]["strict_post_think_pass1"], C_OFF_SL, "s"),
        ("BC-9.0 4B PS", sruns["bc90_4b_ps_2k_cap80g_n150"]["correct_per_min_strict"], sruns["bc90_4b_ps_2k_cap80g_n150"]["strict_post_think_pass1"], C_BC90, "o"),
        ("BC-9.0 4B SL (1×KV)", sruns["bc90_4b_sl_2k_cap80g_n150"]["correct_per_min_strict"], sruns["bc90_4b_sl_2k_cap80g_n150"]["strict_post_think_pass1"], C_BC90_SL, "*"),
    ]
    pts_24 = [
        ("Official 4B PS", sruns["official_4b_ps_2k_cap24g_n80"]["correct_per_min_strict"], sruns["official_4b_ps_2k_cap24g_n80"]["strict_post_think_pass1"], C_OFF, "s"),
        ("Official 4B SL", sruns["official_4b_sl_2k_cap24g_n80"]["correct_per_min_strict"], sruns["official_4b_sl_2k_cap24g_n80"]["strict_post_think_pass1"], C_OFF_SL, "s"),
        ("BC-9.0 4B PS", sruns["bc90_4b_ps_2k_cap24g_n80"]["correct_per_min_strict"], sruns["bc90_4b_ps_2k_cap24g_n80"]["strict_post_think_pass1"], C_BC90, "o"),
        ("BC-9.0 4B SL (1×KV)", sruns["bc90_4b_sl_2k_cap24g_n80"]["correct_per_min_strict"], sruns["bc90_4b_sl_2k_cap24g_n80"]["strict_post_think_pass1"], C_BC90_SL, "*"),
    ]

    ax.axvspan(2.2, 4.95, color="#F8FAFC", alpha=0.8, zorder=0)
    ax.axvspan(4.95, 7.15, color="#F0FDFA", alpha=0.45, zorder=0)
    ax.axvline(4.95, color="#CBD5E1", ls=":", lw=1.1, zorder=1)
    ax.text(2.35, 92.2, "24 GiB KV-Cap Tier (N=80)", fontsize=8.6, fontweight="bold", color="#475569")
    ax.text(5.10, 92.2, "80 GiB KV-Cap Tier (N=150)", fontsize=8.6, fontweight="bold", color="#0F766E")

    ax.annotate("", xy=(6.35, 83.1), xytext=(4.42, 78.9),
                arrowprops=dict(arrowstyle="->", color=C_BC90_SL, lw=1.8, ls="-"))
    ax.text(5.55, 79.4, "+47.5% corr/min\n+4.66 pp Strict\n2× KV pool", fontsize=8.0, fontweight="bold", color=C_BC90_SL, ha="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F5F3FF", edgecolor="#C4B5FD", lw=0.8))

    ax.annotate("", xy=(4.45, 88.7), xytext=(3.10, 87.55),
                arrowprops=dict(arrowstyle="->", color=C_BC90_SL, lw=1.8, ls="-"))
    ax.text(3.78, 89.6, "+50.5% vs Off PS\n(+74.9% vs Off SL!)", fontsize=8.0, fontweight="bold", color=C_BC90_SL, ha="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F5F3FF", edgecolor="#C4B5FD", lw=0.8))

    for tier_pts, filled in [(pts_24, False), (pts_80, True)]:
        for _, x_v, y_v, col, mk in tier_pts:
            sz = 200 if mk == "*" else 95
            ax.scatter([x_v], [y_v], s=sz, marker=mk,
                       facecolor=col if filled else "white",
                       edgecolor=col, linewidth=2.0, zorder=6)

    ax.text(4.34, 79.6, "Off PS\n(80G)", ha="center", va="bottom", fontsize=7.8, color=C_OFF, fontweight="bold")
    ax.text(4.38, 74.9, "Off SL\n(80G)", ha="center", va="top", fontsize=7.8, color=C_OFF_SL, fontweight="bold")
    ax.text(6.32, 86.2, "BC-9.0 PS (80G)\n6.32 / 85.3%", ha="center", va="bottom", fontsize=8.0, color=C_BC90, fontweight="bold")
    ax.text(6.40, 82.3, "BC-9.0 SL (80G)\n6.40 / 83.3%", ha="center", va="top", fontsize=8.0, color=C_BC90_SL, fontweight="bold")

    ax.text(3.01, 86.4, "Off PS\n(24G)", ha="center", va="top", fontsize=7.8, color=C_OFF, fontweight="bold")
    ax.text(2.59, 76.5, "Off SL (24G)\n2.59 / 77.5%", ha="center", va="top", fontsize=7.8, color=C_OFF_SL, fontweight="bold")
    ax.text(2.67, 84.9, "BC-9.0 PS\n(24G)", ha="center", va="top", fontsize=7.8, color=C_BC90, fontweight="bold")
    ax.text(4.53, 87.3, "BC-9.0 SL (24G)\n4.53 / 88.8%", ha="center", va="top", fontsize=8.0, color=C_BC90_SL, fontweight="bold")

    ax.scatter([], [], s=85, marker="o", facecolor="#0F172A", edgecolor="#0F172A", label="Filled = 80 GiB Cap (N=150)")
    ax.scatter([], [], s=85, marker="o", facecolor="white", edgecolor="#0F172A", lw=2.0, label="Hollow = 24 GiB Cap (N=80)")
    ax.scatter([], [], s=140, marker="*", facecolor=C_BC90_SL, edgecolor=C_BC90_SL, label="Star = BC-9.0 + 1×KV (36L, Pareto Optimal)")

    ax.set_title("D. Unconfounded Matched-2k 4B Serving Pareto (KV-Cap B300)", loc="left", pad=8)
    ax.set_xlabel("Strict Correct Problems / Min (Higher & Right = Better)")
    ax.set_ylabel("Strict Post-</think> Pass@1 (%)")
    ax.set_xlim(2.2, 7.15)
    ax.set_ylim(72.5, 93.6)
    ax.grid(True, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.8)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=220)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
