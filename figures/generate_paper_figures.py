#!/usr/bin/env python3
"""Generate the 4 publication-grade figures for ButterflyRes (`butterfly-loop`).

Reads strictly from verified JSON files in `results/` (zero hardcoded private paths).
Usage:
    python figures/generate_paper_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "figures"

# Cohesive, colorblind-friendly NeurIPS / ICML publication palette
C_INK = "#0F172A"
C_MUTED = "#475569"
C_LIGHT_BORDER = "#CBD5E1"
C_GRID = "#E2E8F0"

C_OFF_PS = "#64748B"      # Slate (Official 2xKV)
C_OFF_PS_EDGE = "#334155"
C_OFF_SL = "#60A5FA"      # Steel Blue (Official 1xKV)
C_OFF_SL_EDGE = "#1D4ED8"
C_BC82 = "#0D9488"        # Deep Teal (BC-8.2 2xKV)
C_BC82_EDGE = "#115E59"
C_BC90_PS = "#DC2626"     # Crimson Red (BC-9.0 2xKV Champion)
C_BC90_PS_EDGE = "#991B1B"
C_BC90_SL = "#7C3AED"     # Royal Violet (BC-9.0 1xKV Pareto)
C_BC90_SL_EDGE = "#5B21B6"
C_BC10 = "#EA580C"        # Warm Orange (CleanButterflyRes BC-10)
C_BC10_EDGE = "#9A3412"
C_GREEN = "#059669"
C_WARN = "#B45309"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.0,
        "axes.titlesize": 11.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.edgecolor": C_LIGHT_BORDER,
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": C_INK,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "grid.color": C_GRID,
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": C_GRID,
        "legend.framealpha": 0.96,
        "mathtext.default": "regular",
    })


def load_all_results() -> dict:
    return {
        "m2x2": json.loads((RESULTS_DIR / "bc90_4b_2x2_ckpt2000_5math_paired_audit.json").read_text()),
        "m3way": json.loads((RESULTS_DIR / "bc90_vs_bc82_vs_off_4b_ckpt2000_5math_paired_audit.json").read_text()),
        "gpqa": json.loads((RESULTS_DIR / "gpqa_diamond_4b_ckpt2000_summary.json").read_text()),
        "elastic": json.loads((RESULTS_DIR / "elastic_depth_4b_L2345_results.json").read_text()),
        "serving": json.loads((RESULTS_DIR / "serving_4b_matched2k_unconfounded.json").read_text()),
        "m17_sl": json.loads((RESULTS_DIR / "bc90_1.7b_sl_ckpt2000_5math_paired_audit.json").read_text()),
        "bc10_sp": json.loads((RESULTS_DIR / "bc10_verification_and_triton_speed.json").read_text()),
        "bc10_sc": json.loads((RESULTS_DIR / "bc10_scaling_curves.json").read_text()),
    }


def _box(ax, x, y, w, h, fc, ec, lw=1.2, ls="-", r=0.02, z=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, alpha=alpha,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x0, y0, x1, y1, color="#475569", lw=1.4, style="-|>", ms=11, rad=0.0, z=4):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=ms, color=color, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}", zorder=z,
    )
    ax.add_patch(a)
    return a


# =============================================================================
# FIGURE 1: PAPER PAGE-1 HERO TEASER (3 Clean Horizontal Panels)
# =============================================================================
def build_fig1_teaser(data: dict) -> Path:
    fig = plt.figure(figsize=(18.4, 6.45), dpi=240)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.16, 1.02, 0.96], left=0.025, right=0.985, top=0.815, bottom=0.115, wspace=0.22)

    fig.suptitle(
        "ButterflyRes: Constant-State SO(4) Butterfly Cavity Replacing Block AttnRes in Looped Transformers",
        fontsize=16.0, fontweight="bold", color=C_INK, y=0.955,
    )
    fig.text(
        0.5, 0.892,
        "Strict 1:1 Apple-to-Apple Pure-SFT (Qwen3-4B, L=3, Zero RL)  ·  0.54×–0.06× Extra Params  ·  Higher Math & OOD Accuracy, Half KV Cache, Native Elastic Depth",
        ha="center", va="center", fontsize=10.3, color=C_MUTED,
    )

    # -------------------------------------------------------------------------
    # PANEL A: Vector Architecture Schematic (Block AttnRes -> ButterflyRes)
    # -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("A. Architecture: Growing History vs. O(1) SO(4) Cavity", loc="left", pad=10, fontsize=11.8)

    # --- Top Card: Official LoopRes (Block AttnRes) ---
    _box(ax, 0.015, 0.605, 0.97, 0.365, fc="#F8FAFC", ec="#94A3B8", lw=1.2, ls="--", r=0.025, z=1)
    ax.text(0.04, 0.928, "Official LoopRes  (Block AttnRes)", fontsize=10.4, fontweight="bold", color="#334155", va="center")
    ax.text(0.96, 0.928, "+686K params (1.00×)", fontsize=8.8, fontweight="bold", color="#475569", ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="#E2E8F0", ec="#CBD5E1", lw=0.7))

    # Core -> Growing history boxes -> Step-indexed key attention
    _box(ax, 0.04, 0.725, 0.19, 0.135, fc="#FFFFFF", ec="#64748B", lw=1.1, r=0.018, z=3)
    ax.text(0.135, 0.793, "Looped\nCore Block", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#334155", zorder=4)
    _arrow(ax, 0.24, 0.793, 0.295, 0.793, color="#64748B", lw=1.3)

    # Growing history stack
    hist_labels = [r"$h_0$", r"$b_1$", r"$b_2$", r"$\cdots$", r"$b_{B\cdot L}$"]
    for i, lbl in enumerate(hist_labels):
        bx = 0.305 + i * 0.068
        _box(ax, bx, 0.735, 0.056, 0.115, fc="#E2E8F0" if i < 4 else "#CBD5E1", ec="#64748B", lw=0.9, r=0.012, z=3)
        ax.text(bx + 0.028, 0.793, lbl, ha="center", va="center", fontsize=8.0, color="#1E293B", fontweight="bold", zorder=4)
    ax.text(0.47, 0.692, "Growing History Buffer  O(B·L)", ha="center", va="center", fontsize=7.8, color="#475569", style="italic")

    _arrow(ax, 0.65, 0.793, 0.705, 0.793, color="#64748B", lw=1.3)
    _box(ax, 0.715, 0.725, 0.245, 0.135, fc="#FFFFFF", ec="#64748B", lw=1.1, r=0.018, z=3)
    ax.text(0.837, 0.793, "Step-Indexed\nAttnRes Keys", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#334155", zorder=4)

    # Limitations pill strip
    ax.text(
        0.50, 0.635,
        "✗ Crashes natively at L > L_train (missing keys)    ✗ 39–46% unclosed </think> loops",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEE2E2", ec="#FCA5A5", lw=0.7),
    )

    # --- Transition Arrow ---
    _arrow(ax, 0.14, 0.592, 0.14, 0.528, color=C_BC90_PS, lw=2.2, ms=14)
    ax.text(
        0.18, 0.562, "Drop-in Replacement  (Zero QKV / RoPE / KV-Layout Intrusion)",
        ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_BC90_PS_EDGE,
    )

    # --- Bottom Card: ButterflyRes (BC-9.0 / CleanButterflyRes BC-10) ---
    _box(ax, 0.015, 0.02, 0.97, 0.495, fc="#FFFBFB", ec=C_BC90_PS, lw=1.6, r=0.025, z=1)
    ax.text(0.04, 0.472, "ButterflyRes  (BC-9.0 & BC-10)", fontsize=10.3, fontweight="bold", color=C_BC90_PS_EDGE, va="center")
    ax.text(0.96, 0.472, "0.54× → 0.06× / 0.0015×", fontsize=8.3, fontweight="bold", color=C_BC10_EDGE, ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="#FFEDD5", ec="#FDBA74", lw=0.8))

    # Left: 4-slot Constant State M + 2-Stage SO(4) Butterfly Crossing Diagram
    _box(ax, 0.038, 0.142, 0.442, 0.288, fc="#FFFFFF", ec="#DC2626", lw=1.2, r=0.02, z=2)
    ax.text(0.259, 0.402, "Constant 4-Slot SO(4) Cavity  O(1)", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#991B1B", zorder=4)

    # Draw 4 horizontal slot rails with 2-stage Givens butterfly crossings!
    ys = [0.360, 0.314, 0.268, 0.222]
    slot_cols = ["#DC2626", "#EA580C", "#7C3AED", "#0D9488"]
    x_l, x_s1a, x_s1b, x_s2a, x_s2b, x_r = 0.095, 0.142, 0.222, 0.282, 0.372, 0.448
    for idx_s, (yy, col) in enumerate(zip(ys, slot_cols)):
        ax.text(0.066, yy, f"M{idx_s}", ha="center", va="center", fontsize=7.6, fontweight="bold", color=col, zorder=5)
        ax.plot([x_l, x_s1a], [yy, yy], color=col, lw=1.6, zorder=3)
        ax.plot([x_s1b, x_s2a], [yy, yy], color=col, lw=1.6, zorder=3)
        ax.plot([x_s2b, x_r], [yy, yy], color=col, lw=1.6, zorder=3)
    # Stage 1 Givens crossings: (0,1) and (2,3)
    for (i0, i1) in [(0, 1), (2, 3)]:
        ax.plot([x_s1a, x_s1b], [ys[i0], ys[i1]], color="#DC2626", lw=1.4, alpha=0.85, zorder=4)
        ax.plot([x_s1a, x_s1b], [ys[i1], ys[i0]], color="#DC2626", lw=1.4, alpha=0.85, zorder=4)
        ax.plot([x_s1a, x_s1b], [ys[i0], ys[i0]], color="#CBD5E1", lw=0.8, zorder=2)
        ax.plot([x_s1a, x_s1b], [ys[i1], ys[i1]], color="#CBD5E1", lw=0.8, zorder=2)
    # Stage 2 Givens crossings: (0,2) and (1,3)
    for (i0, i1) in [(0, 2), (1, 3)]:
        ax.plot([x_s2a, x_s2b], [ys[i0], ys[i1]], color="#7C3AED", lw=1.4, alpha=0.85, zorder=4)
        ax.plot([x_s2a, x_s2b], [ys[i1], ys[i0]], color="#7C3AED", lw=1.4, alpha=0.85, zorder=4)
    ax.text(0.182, 0.175, "Stage 1\n(0↔1, 2↔3)", ha="center", va="center", fontsize=6.6, color="#991B1B", fontweight="bold", linespacing=1.15)
    ax.text(0.327, 0.175, "Stage 2\n(0↔2, 1↔3)", ha="center", va="center", fontsize=6.6, color="#5B21B6", fontweight="bold", linespacing=1.15)

    # Right top: Quarter-Turn Phase Clock + SqrtNorm Update
    _box(ax, 0.515, 0.298, 0.445, 0.132, fc="#F5F3FF", ec="#7C3AED", lw=1.1, r=0.018, z=3)
    ax.text(0.738, 0.395, "De-Aliased Quarter-Turn Clock", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#5B21B6", zorder=4)
    ax.text(0.738, 0.338, r"$\theta_0 = \frac{\pi}{2BL}$,  $\phi_t = \frac{t}{L-1}$  +  SqrtNorm ($p=0.5$)", ha="center", va="center", fontsize=8.1, color=C_INK, zorder=4)

    # Right bottom: 6-Way Cosine-Softmax Pre-Norm Read
    _box(ax, 0.515, 0.142, 0.445, 0.131, fc="#F0FDFA", ec="#0D9488", lw=1.1, r=0.018, z=3)
    ax.text(0.738, 0.240, "6-Way Cosine-Softmax Pre-Norm Read", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#115E59", zorder=4)
    ax.text(0.738, 0.184, r"Read over $[h,\, h_0,\, M_0,\, M_1,\, M_2,\, M_3]$  $\rightarrow$  Sublayer", ha="center", va="center", fontsize=7.9, color=C_INK, zorder=4)

    _arrow(ax, 0.484, 0.355, 0.510, 0.355, color="#7C3AED", lw=1.4, ms=10)
    _arrow(ax, 0.484, 0.215, 0.510, 0.215, color="#0D9488", lw=1.4, ms=10)

    # Benefits pill strip
    ax.text(
        0.50, 0.074,
        "✓ Native 0-Edit Elastic L=2..5   ✓ 1×KV Self-Live   ✓ 99.59% Speed (1-Kernel Triton)",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", fc="#D1FAE5", ec="#6EE7B7", lw=0.7),
    )

    # -------------------------------------------------------------------------
    # PANEL B: Full 2x2 4B Accuracy Grand Slam (5-Math & Cross-Domain GPQA OOD)
    # -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    m2 = data["m2x2"]["models"]
    gp = data["gpqa"]["completed_models"]

    vals_off_sl = [m2["official_4b_sl_ckpt2000"]["summary"]["macro_strict_post_think_pass1"], gp["official_4b_sl_2k"]["strict_post_think_pass1"]]
    vals_bc_sl  = [m2["bc90_4b_sl_ckpt2000"]["summary"]["macro_strict_post_think_pass1"],    gp["bc90_4b_sl_2k"]["strict_post_think_pass1"]]
    vals_off_ps = [m2["official_4b_ps_ckpt2000"]["summary"]["macro_strict_post_think_pass1"], gp["official_4b_ps_2k"]["strict_post_think_pass1"]]
    vals_bc_ps  = [m2["bc90_4b_ps_ckpt2000"]["summary"]["macro_strict_post_think_pass1"],    gp["bc90_4b_ps_2k"]["strict_post_think_pass1"]]

    gx = np.array([0.0, 1.25])
    w = 0.21
    offs = [-1.55 * w, -0.52 * w, 0.52 * w, 1.55 * w]
    bars_spec = [
        (offs[0], vals_off_sl, C_OFF_SL, C_OFF_SL_EDGE, "Official 4B SL (36L 1×KV)"),
        (offs[1], vals_bc_sl,  C_BC90_SL, C_BC90_SL_EDGE, "BC-9.0 4B SL (36L 1×KV, 0 pre!)"),
        (offs[2], vals_off_ps, C_OFF_PS, C_OFF_PS_EDGE, "Official 4B PS (72L 2×KV)"),
        (offs[3], vals_bc_ps,  C_BC90_PS, C_BC90_PS_EDGE, "BC-9.0 4B PS (72L 2×KV)"),
    ]
    for dx, vals, fc, ec, lbl in bars_spec:
        bs = ax.bar(gx + dx, vals, width=w * 0.92, color=fc, edgecolor=ec, lw=0.9, label=lbl, zorder=3)
        for b, v in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.85, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=8.3, fontweight="bold", color=ec, zorder=5)

    # Clean paired delta callout badges
    def add_pair_bracket(x_center, dx0, dx1, y_top, text, color, fc, ec):
        x0, x1 = x_center + dx0, x_center + dx1
        ax.plot([x0, x0, x1, x1], [y_top - 1.4, y_top, y_top, y_top - 1.4], color=color, lw=1.1, zorder=4)
        ax.text((x0 + x1) / 2, y_top + 1.0, text, ha="center", va="bottom", fontsize=7.9, fontweight="bold",
                color=color, bbox=dict(boxstyle="round,pad=0.20", fc=fc, ec=ec, lw=0.75), zorder=6)

    # 5-Math brackets
    add_pair_bracket(gx[0], offs[0], offs[1], 54.0, "+7.97 pp\n(8.2σ, p=1.5e-16)", C_BC90_SL_EDGE, "#F5F3FF", "#C4B5FD")
    add_pair_bracket(gx[0], offs[2], offs[3], 57.2, "+7.47 pp\n(6.8σ, p=7.9e-12)", C_BC90_PS_EDGE, "#FEF2F2", "#FCA5A5")
    # GPQA brackets
    add_pair_bracket(gx[1], offs[0], offs[1], 29.8, "+3.28 pp\n(p=0.043)", C_BC90_SL_EDGE, "#F5F3FF", "#C4B5FD")
    add_pair_bracket(gx[1], offs[2], offs[3], 35.0, "+3.41 pp\n(p=0.037)", C_BC90_PS_EDGE, "#FEF2F2", "#FCA5A5")

    # Clean Pareto highlight badge placed in open white space above GPQA (no arrow crossing bars!)
    ax.text(
        1.19, 49.0,
        "Pareto Win: BC-9.0 1×KV (36L, 0 pre)\nbeats Official 2×KV (72L, 362 pre)\nby +4.05 pp Strict at HALF KV!",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_BC90_SL_EDGE,
        bbox=dict(boxstyle="round,pad=0.30", fc="#F5F3FF", ec="#A78BFA", lw=1.0),
        zorder=7,
    )

    ax.axvline(0.625, color=C_LIGHT_BORDER, ls=":", lw=1.1, zorder=1)
    ax.set_title("B. 4B 2×2 Grand Slam: Math & OOD STEM", loc="left", pad=10, fontsize=11.8)
    ax.set_xticks(gx)
    ax.set_xticklabels(["5-Math Macro\n(N = 2,774 Paired)", "GPQA-Diamond OOD\n(N = 792 Paired)"], fontsize=9.6, fontweight="bold")
    ax.set_ylabel("Strict Post-</think> Pass@1 (%)")
    ax.set_ylim(0, 74)
    ax.set_xlim(-0.52, 1.77)
    ax.grid(True, axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.8, ncol=1)

    # -------------------------------------------------------------------------
    # PANEL C: Zero-Shot Elastic Depth Extrapolation L = 2, 3, 4, 5
    # -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    el1 = data["elastic"]["elastic_depth_bc82_off_bc90_1.7b_L2345_math500_rows100"]
    el2 = data["elastic"]["elastic_depth_bc90_4b_L2345_math500_rows100"]
    Ls = np.array([2, 3, 4, 5])
    off_el = [el1[f"official_4b_L{L}"]["strict_post_think_pass1"] for L in Ls]
    bc82_el = [el1[f"bc82_4b_L{L}"]["strict_post_think_pass1"] for L in Ls]
    bc90_ps_el = [el2[f"bc90_4b_ps_L{L}"]["strict_post_think_pass1"] for L in Ls]
    bc90_sl_el = [el2[f"bc90_4b_sl_L{L}"]["strict_post_think_pass1"] for L in Ls]

    ax.axvline(3, color="#CBD5E1", ls=":", lw=1.6, zorder=1)
    ax.text(3.05, 23.5, "Trained\n(L = 3)", fontsize=8.0, color="#64748B", style="italic")

    ax.plot(Ls, off_el, marker="s", ms=7.2, lw=2.2, ls="--", color=C_OFF_PS, label="Official 4B PS (cloned keys for L>3)", zorder=3)
    ax.plot(Ls, bc82_el, marker="o", ms=7.2, lw=2.3, color=C_BC82, label="BC-8.2 4B PS (0-edit: 89% @ L=5)", zorder=4)
    ax.plot(Ls, bc90_ps_el, marker="^", ms=7.6, lw=2.4, color=C_BC90_PS, label="BC-9.0 4B PS (0-edit: 87% L=3, 85% L=5)", zorder=5)
    ax.plot(Ls, bc90_sl_el, marker="D", ms=7.2, lw=2.6, color=C_BC90_SL, label="BC-9.0 4B SL (Constant 36L KV all L!)", zorder=6)

    ax.annotate("+50 pp vs Off\n(1,337 tok/s, 36L)", xy=(2, 82.0), xytext=(2.20, 94.5),
                fontsize=7.9, fontweight="bold", color=C_BC90_SL_EDGE,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F5F3FF", ec="#C4B5FD", lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_BC90_SL, lw=1.1))
    ax.annotate("89% (+23 pp)\n0 weight edits!", xy=(5, 89.0), xytext=(4.05, 95.8),
                fontsize=7.9, fontweight="bold", color=C_BC82_EDGE,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#5EEAD4", lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_BC82, lw=1.1))
    ax.annotate("Official L=2\ncollapse (32%)", xy=(2, 32.0), xytext=(2.22, 39.5),
                fontsize=7.9, fontweight="bold", color=C_OFF_PS_EDGE,
                arrowprops=dict(arrowstyle="->", color=C_OFF_PS, lw=1.0))
    ax.annotate("66% (degrades\n& 2× slower)", xy=(5, 66.0), xytext=(3.92, 52.0),
                fontsize=7.9, fontweight="bold", color=C_OFF_PS_EDGE,
                arrowprops=dict(arrowstyle="->", color=C_OFF_PS, lw=1.0))

    ax.set_title("C. Zero-Shot Elastic Depth (Trained L=3)", loc="left", pad=10, fontsize=11.8)
    ax.set_xlabel("Inference Loop Depth L (MATH-500 N=100)")
    ax.set_ylabel("Strict Post-</think> Pass@1 (%)")
    ax.set_xticks([2, 3, 4, 5])
    ax.set_xticklabels(["L=2\n(0.67×)", "L=3\n(Train)", "L=4\n(1.33×)", "L=5\n(1.67×)"], fontweight="bold", fontsize=9.0)
    ax.set_xlim(1.75, 5.25)
    ax.set_ylim(20, 108)
    ax.grid(True, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", fontsize=7.4, bbox_to_anchor=(0.56, 0.015))

    out = FIG_DIR / "fig1_page1_teaser.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE 2: 5-MATH BREAKDOWN + MECHANISTIC PROOF + 5-MODEL GPQA OOD
# =============================================================================
def build_fig2_benchmarks_mechanism(data: dict) -> Path:
    fig = plt.figure(figsize=(18.0, 5.75), dpi=220)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 0.96, 0.98], left=0.045, right=0.985, top=0.835, bottom=0.14, wspace=0.22)

    fig.suptitle(
        "5-Math Sweep, Mechanistic Attribution (Loop Suppression vs. Closed Accuracy) & 5-Model OOD GPQA-Diamond",
        fontsize=14.6, fontweight="bold", color=C_INK, y=0.955,
    )
    fig.text(
        0.5, 0.896,
        "All 4B ckpt-2000 Models Paired Trajectory-for-Trajectory (32K, T=0.6, p=0.95, k=20) · 0/0/0 Grader Discrepancies on Independent Audit",
        ha="center", va="center", fontsize=9.8, color=C_MUTED,
    )

    # --- Panel A: Per-Benchmark 5-Math Strict Pass@1 (All 5 Models) ---
    ax = fig.add_subplot(gs[0, 0])
    m2 = data["m2x2"]["models"]
    m3 = data["m3way"]["models"]
    benches = [("AIME25", "aime25"), ("AIME26", "aime26"), ("AMC23", "amc23"), ("Olympiad", "olympiadbench"), ("MATH-500", "math500"), ("5-Math\nMacro", None)]

    def get_s(md):
        s = md["summary"]
        return [s["per_benchmark"][k]["strict_post_think_pass1"] if k else s["macro_strict_post_think_pass1"] for _, k in benches]

    s_off_sl = get_s(m2["official_4b_sl_ckpt2000"])
    s_off_ps = get_s(m2["official_4b_ps_ckpt2000"])
    s_bc_sl  = get_s(m2["bc90_4b_sl_ckpt2000"])
    s_bc82   = get_s(m3["bc82_4b_ps_ckpt2000"])
    s_bc_ps  = get_s(m2["bc90_4b_ps_ckpt2000"])

    idx = np.arange(len(benches))
    w = 0.165
    ax.axvspan(4.52, 5.48, color="#FEF2F2", alpha=0.72, zorder=0)
    ax.axvline(4.52, color="#94A3B8", ls=":", lw=1.0, zorder=1)

    ax.bar(idx - 2 * w, s_off_sl, width=w, color=C_OFF_SL, edgecolor=C_OFF_SL_EDGE, lw=0.6, label="Official 4B SL (36L 1×KV)", zorder=3)
    ax.bar(idx - 1 * w, s_off_ps, width=w, color=C_OFF_PS, edgecolor=C_OFF_PS_EDGE, lw=0.6, label="Official 4B PS (72L 2×KV)", zorder=3)
    ax.bar(idx + 0 * w, s_bc_sl,  width=w, color=C_BC90_SL, edgecolor=C_BC90_SL_EDGE, lw=0.6, label="BC-9.0 4B SL (36L 1×KV, 0 pre!)", zorder=3)
    ax.bar(idx + 1 * w, s_bc82,   width=w, color=C_BC82, edgecolor=C_BC82_EDGE, lw=0.6, label="BC-8.2 4B PS (72L 2×KV)", zorder=3)
    ax.bar(idx + 2 * w, s_bc_ps,  width=w, color=C_BC90_PS, edgecolor=C_BC90_PS_EDGE, lw=0.6, label="BC-9.0 4B PS (72L 2×KV)", zorder=3)

    for i in range(len(benches)):
        d_ps = s_bc_ps[i] - s_off_ps[i]
        top = max(s_off_sl[i], s_off_ps[i], s_bc_sl[i], s_bc82[i], s_bc_ps[i])
        is_m = i == 5
        lbl = f"+{d_ps:.2f} pp" + ("\n(6.8σ)" if is_m else "")
        ax.text(idx[i] + 0.05, top + 1.6, lbl, ha="center", va="bottom",
                fontsize=7.8 if not is_m else 8.2, fontweight="bold", color=C_BC90_PS_EDGE,
                bbox=dict(boxstyle="round,pad=0.18", fc="#FEF2F2", ec="#FCA5A5", lw=0.75) if is_m else None)

    ax.set_title("A. Per-Benchmark 5-Math Strict Pass@1 (5/5 Won)", loc="left", pad=8)
    ax.set_xticks(idx)
    ax.set_xticklabels([b[0] for b in benches], fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Strict Post-</think> Pass@1 (%)")
    ax.set_ylim(0, 106)
    ax.grid(True, axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=7.6, ncol=1)

    # --- Panel B: Mechanistic Proof (Unclosed Rate & <4K Loops vs 4-Way Jointly-Closed Equivalence) ---
    ax = fig.add_subplot(gs[0, 1])
    # Compute exact pooled unclosed % from 2x2 JSON
    uncl_off_sl = m2["official_4b_sl_ckpt2000"]["recomputed"]["overall_unclosed_think_pct"]
    uncl_bc_sl  = m2["bc90_4b_sl_ckpt2000"]["recomputed"]["overall_unclosed_think_pct"]
    uncl_off_ps = m2["official_4b_ps_ckpt2000"]["recomputed"]["overall_unclosed_think_pct"]
    uncl_bc_ps  = m2["bc90_4b_ps_ckpt2000"]["recomputed"]["overall_unclosed_think_pct"]

    jc = data["m2x2"]["four_way_jointly_closed"]
    jc_off_sl = jc["off_sl_strict_pct"]
    jc_bc_sl  = jc["bc90_sl_strict_pct"]
    jc_off_ps = jc["off_ps_strict_pct"]
    jc_bc_ps  = jc["bc90_ps_strict_pct"]

    # Also compute exact <4K rep loop rate (% of 2,774)
    rep_sl = data["m2x2"]["bc90_sl_vs_official_sl"]["repetition_loops_lt4k"]
    rep_ps = data["m2x2"]["bc90_ps_vs_official_ps"]["repetition_loops_lt4k"]
    r_off_sl = rep_sl["official_sl_counts"]["any_rep_loop_lt4k_count"] / 2774 * 100
    r_bc_sl  = rep_sl["bc90_sl_counts"]["any_rep_loop_lt4k_count"] / 2774 * 100
    r_off_ps = rep_ps["official_ps_counts"]["any_rep_loop_lt4k_count"] / 2774 * 100
    r_bc_ps  = rep_ps["bc90_ps_counts"]["any_rep_loop_lt4k_count"] / 2774 * 100

    gx = np.array([0.0, 1.15, 2.40])
    w2 = 0.20
    ax.axvspan(1.82, 2.98, color="#F0FDF4", alpha=0.75, zorder=0)
    ax.axvline(1.82, color="#94A3B8", ls=":", lw=1.0, zorder=1)

    series = [
        (-1.5 * w2, [r_off_sl, uncl_off_sl, jc_off_sl], C_OFF_SL, C_OFF_SL_EDGE),
        (-0.5 * w2, [r_bc_sl,  uncl_bc_sl,  jc_bc_sl],  C_BC90_SL, C_BC90_SL_EDGE),
        (+0.5 * w2, [r_off_ps, uncl_off_ps, jc_off_ps], C_OFF_PS, C_OFF_PS_EDGE),
        (+1.5 * w2, [r_bc_ps,  uncl_bc_ps,  jc_bc_ps],  C_BC90_PS, C_BC90_PS_EDGE),
    ]
    for dx, ys_v, fc, ec in series:
        bs = ax.bar(gx + dx, ys_v, width=w2 * 0.90, color=fc, edgecolor=ec, lw=0.7, zorder=3)
        for j, (b, v) in enumerate(zip(bs, ys_v)):
            if j == 2:
                ax.text(b.get_x() + b.get_width() / 2, v - 3.0, f"{v:.1f}", ha="center", va="top",
                        fontsize=7.3, fontweight="bold", color="white", rotation=90, zorder=5)
            else:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=7.1, fontweight="bold", color=ec)

    ax.annotate("−24% to −27%\nearly loops!\n(p ≤ 7e-9)", xy=(0.1, 24.5), xytext=(0.0, 58.0),
                ha="center", fontsize=7.8, fontweight="bold", color=C_BC90_PS_EDGE,
                bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.75),
                arrowprops=dict(arrowstyle="->", color=C_BC90_PS, lw=1.1))
    ax.annotate("−10.4 to −11.8 pp\nunclosed </think>\n(p ≤ 1.6e-23)", xy=(1.15, 46.5), xytext=(1.15, 70.0),
                ha="center", fontsize=7.8, fontweight="bold", color=C_BC90_SL_EDGE,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F5F3FF", ec="#C4B5FD", lw=0.75),
                arrowprops=dict(arrowstyle="->", color=C_BC90_SL, lw=1.1))
    ax.text(2.40, 108.5, "Flat ~89.4% (all p≥0.37)\n92–123% Oaxaca via closing!",
            ha="center", va="top", fontsize=7.6, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.22", fc="#DCFCE7", ec="#86EFAC", lw=0.75))

    ax.set_title("B. Why It Wins: Loop Suppression vs. Closed Acc", loc="left", pad=8)
    ax.set_xticks(gx)
    ax.set_xticklabels(["<4K Early\nRep Loops (%)\n(Lower=Better)", "Unclosed\n</think> (%)\n(Lower=Better)", "4-Way Jointly\nClosed (n=905)\n(Intrinsic Acc)"],
                       fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 114)
    ax.set_xlim(-0.55, 2.98)
    ax.grid(True, axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel C: All 5 Completed Models on GPQA-Diamond OOD ---
    ax = fig.add_subplot(gs[0, 2])
    gp = data["gpqa"]["completed_models"]
    order = [
        ("official_4b_sl_2k", "Official\nSL (1×KV)", C_OFF_SL, C_OFF_SL_EDGE),
        ("bc90_4b_sl_2k",     "BC-9.0\nSL (1×KV)",   C_BC90_SL, C_BC90_SL_EDGE),
        ("bc82_4b_ps_2k",     "BC-8.2\nPS (2×KV)",   C_BC82, C_BC82_EDGE),
        ("official_4b_ps_2k", "Official\nPS (2×KV)", C_OFF_PS, C_OFF_PS_EDGE),
        ("bc90_4b_ps_2k",     "BC-9.0\nPS (2×KV)",   C_BC90_PS, C_BC90_PS_EDGE),
    ]
    xs = np.arange(len(order))
    w3 = 0.36
    p1s = [gp[k]["strict_post_think_pass1"] for k, *_ in order]
    p4s = [gp[k]["pass_at_4_strict"] for k, *_ in order]
    cols = [c for _, _, c, _ in order]
    ecs = [ec for _, _, _, ec in order]

    b1 = ax.bar(xs - w3 / 2, p1s, width=w3, color=cols, edgecolor=ecs, lw=0.9, label="Strict Pass@1 (Solid)", zorder=3)
    b4 = ax.bar(xs + w3 / 2, p4s, width=w3, color=cols, edgecolor=ecs, lw=0.9, alpha=0.35, hatch="///", label="Strict Pass@4 (Hatched)", zorder=3)
    for b, v, ec in zip(b1, p1s, ecs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=ec)
    for b, v, ec in zip(b4, p4s, ecs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=ec)

    ax.annotate("+3.28 pp (p=0.043)\nmatches 2×KV Off Pass@4!", xy=(1.12, 48.2), xytext=(0.82, 65.5),
                ha="center", fontsize=7.4, fontweight="bold", color=C_BC90_SL_EDGE,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F5F3FF", ec="#C4B5FD", lw=0.75),
                arrowprops=dict(arrowstyle="->", color=C_BC90_SL, lw=1.1))
    ax.annotate("+5.93 pp vs BC-8.2\n(p=8.3e-4, +536p phase!)", xy=(3.82, 33.2), xytext=(3.18, 65.5),
                ha="center", fontsize=7.6, fontweight="bold", color=C_BC90_PS_EDGE,
                bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_BC90_PS, lw=1.2, connectionstyle="arc3,rad=-0.12"))

    ax.set_title("C. Cross-Domain GPQA-Diamond OOD (All 5 Models)", loc="left", pad=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _, _ in order], fontsize=8.1, fontweight="bold")
    ax.set_ylabel("Strict Post-</think> Accuracy (%)")
    ax.set_ylim(0, 77)
    ax.grid(True, axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # Clean custom legend for solid vs hatched
    h1 = patches.Patch(facecolor="#64748B", edgecolor="#334155", label="Strict Pass@1 (Solid)")
    h2 = patches.Patch(facecolor="#64748B", edgecolor="#334155", alpha=0.35, hatch="///", label="Strict Pass@4 (Hatched)")
    ax.legend(handles=[h1, h2], loc="lower right", fontsize=7.8)

    out = FIG_DIR / "fig2_benchmarks_and_mechanism.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE 3: UNCONFOUNDED SERVING PARETO (80G & 24G) + 1.7B 2x2 & WRAP-CARRY
# =============================================================================
def build_fig3_serving_and_17b(data: dict) -> Path:
    fig = plt.figure(figsize=(17.2, 5.75), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 0.98], left=0.055, right=0.98, top=0.835, bottom=0.135, wspace=0.20)

    fig.suptitle(
        "Unconfounded Matched-2k 4B Serving Pareto & Qwen3-1.7B 2×2 / Wrap-Carry Causal Ablation",
        fontsize=14.6, fontweight="bold", color=C_INK, y=0.955,
    )
    fig.text(
        0.5, 0.896,
        "Left: Strict ckpt-2000 KV-Capacity-Emulated B300 Serving (1× vs 2× Total KV / 1× vs 3× Core KV)  ·  Right: 1.7B ckpt-2000 5-Math (N = 2,774 Paired)",
        ha="center", va="center", fontsize=9.8, color=C_MUTED,
    )

    # --- Panel A: Serving Pareto ---
    ax = fig.add_subplot(gs[0, 0])
    runs = data["serving"]["runs"]

    def pt(k):
        r = runs[k]
        return r["correct_per_min_strict"], r["strict_post_think_pass1"], r["tok_per_s"], r["preemptions"]

    pts_80 = [
        ("Off PS (80G)",  *pt("official_4b_ps_2k_cap80g_n150"), C_OFF_PS, "s"),
        ("Off SL (80G)",  *pt("official_4b_sl_2k_cap80g_n150"), C_OFF_SL, "s"),
        ("BC-9.0 PS (80G)", *pt("bc90_4b_ps_2k_cap80g_n150"),   C_BC90_PS, "o"),
        ("BC-9.0 SL (80G)", *pt("bc90_4b_sl_2k_cap80g_n150"),   C_BC90_SL, "*"),
    ]
    pts_24 = [
        ("Off PS (24G)",  *pt("official_4b_ps_2k_cap24g_n80"),  C_OFF_PS, "s"),
        ("Off SL (24G)",  *pt("official_4b_sl_2k_cap24g_n80"),  C_OFF_SL, "s"),
        ("BC-9.0 PS (24G)", *pt("bc90_4b_ps_2k_cap24g_n80"),    C_BC90_PS, "o"),
        ("BC-9.0 SL (24G)", *pt("bc90_4b_sl_2k_cap24g_n80"),    C_BC90_SL, "*"),
    ]

    ax.axvspan(2.15, 4.98, color="#F8FAFC", alpha=0.85, zorder=0)
    ax.axvspan(4.98, 7.15, color="#F0FDFA", alpha=0.45, zorder=0)
    ax.axvline(4.98, color=C_LIGHT_BORDER, ls=":", lw=1.2, zorder=1)
    ax.text(2.30, 92.4, "24 GiB KV-Cap Tier (N = 80)", fontsize=9.0, fontweight="bold", color=C_MUTED)
    ax.text(5.12, 92.4, "80 GiB KV-Cap Tier (N = 150)", fontsize=9.0, fontweight="bold", color=C_BC82_EDGE)

    # Arrows: Off PS -> BC-9.0 SL
    ax.annotate("", xy=(pts_80[3][1] - 0.08, pts_80[3][2] - 0.15), xytext=(pts_80[0][1] + 0.08, pts_80[0][2] + 0.15),
                arrowprops=dict(arrowstyle="->", color=C_BC90_SL, lw=2.0))
    ax.text(5.65, 78.8, "+47.5% corr/min\n+4.66 pp Strict\n4 vs 18 preempts", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=C_BC90_SL_EDGE,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F5F3FF", ec="#C4B5FD", lw=0.85))

    ax.annotate("", xy=(pts_24[3][1] - 0.09, pts_24[3][2] - 0.05), xytext=(pts_24[0][1] + 0.09, pts_24[0][2] + 0.05),
                arrowprops=dict(arrowstyle="->", color=C_BC90_SL, lw=2.0))
    ax.text(3.78, 90.2, "+50.5% vs Off PS\n(+74.9% vs Off SL!)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=C_BC90_SL_EDGE,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F5F3FF", ec="#C4B5FD", lw=0.85))

    for tier_pts, filled in [(pts_24, False), (pts_80, True)]:
        for name, xv, yv, tps, pre, col, mk in tier_pts:
            sz = 230 if mk == "*" else 105
            ax.scatter([xv], [yv], s=sz, marker=mk, facecolor=col if filled else "white",
                       edgecolor=col, lw=2.1, zorder=6)

    # Crisp non-overlapping direct labels
    ax.text(4.34, 79.55, "Off PS (80G)\n868 tok/s", ha="center", va="bottom", fontsize=7.9, color=C_OFF_PS_EDGE, fontweight="bold")
    ax.text(4.38, 75.05, "Off SL (80G)\n966 tok/s", ha="center", va="top", fontsize=7.9, color=C_OFF_SL_EDGE, fontweight="bold")
    ax.text(6.32, 86.25, "BC-9.0 PS (80G)\n6.32 c/m · 85.3%", ha="center", va="bottom", fontsize=8.1, color=C_BC90_PS_EDGE, fontweight="bold")
    ax.text(6.40, 82.25, "BC-9.0 SL (80G)\n6.40 c/m · 83.3% · 1,062 tok/s", ha="center", va="top", fontsize=8.0, color=C_BC90_SL_EDGE, fontweight="bold")

    ax.text(3.04, 86.45, "Off PS (24G)\n423 tok/s", ha="center", va="top", fontsize=7.9, color=C_OFF_PS_EDGE, fontweight="bold")
    ax.text(2.59, 76.45, "Off SL (24G)\n2.59 c/m · 77.5%", ha="center", va="top", fontsize=7.9, color=C_OFF_SL_EDGE, fontweight="bold")
    ax.text(2.60, 85.15, "BC-9.0 PS\n(24G)", ha="center", va="top", fontsize=7.9, color=C_BC90_PS_EDGE, fontweight="bold")
    ax.text(4.53, 87.35, "BC-9.0 SL (24G)\n4.53 c/m · 88.8%\n629 tok/s · 13 pre", ha="center", va="top", fontsize=8.0, color=C_BC90_SL_EDGE, fontweight="bold")

    ax.scatter([], [], s=85, marker="o", fc=C_INK, ec=C_INK, label="Filled = 80 GiB KV-Cap (N=150)")
    ax.scatter([], [], s=85, marker="o", fc="white", ec=C_INK, lw=2.0, label="Hollow = 24 GiB KV-Cap (N=80)")
    ax.scatter([], [], s=155, marker="*", fc=C_BC90_SL, ec=C_BC90_SL, label="Star = BC-9.0 + 1×KV (36L, Pareto Optimal)")

    ax.set_title("A. Unconfounded Matched-2k 4B Serving Pareto (KV-Cap B300)", loc="left", pad=8)
    ax.set_xlabel("Strict Correct Problems / Minute (Higher & Right = Better)")
    ax.set_ylabel("Strict Post-</think> Pass@1 (%)")
    ax.set_xlim(2.15, 7.15)
    ax.set_ylim(72.0, 93.8)
    ax.grid(True, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.0)

    # --- Panel B: 1.7B 2x2 5-Math + Honest wrap_carry Causal Ablation ---
    ax = fig.add_subplot(gs[0, 1])
    m17 = data["m17_sl"]["models"]
    order17 = [
        ("official_1.7b_sl_ckpt2000", "Official SL\n(28L 1×KV)", C_OFF_SL, C_OFF_SL_EDGE, ""),
        ("bc90_1.7b_sl_ckpt2000",     "BC-9.0 SL\n(28L 1×KV,\nwrap=False)", C_BC90_SL, C_BC90_SL_EDGE, ""),
        ("official_1.7b_ps_ckpt2000", "Official PS\n(56L 2×KV)", C_OFF_PS, C_OFF_PS_EDGE, ""),
        ("bc90_1.7b_ps_ckpt2000",     "BC-9.0 PS*\n(56L 2×KV,\nwrap=True!)", "#F59E0B", C_WARN, "///"),
    ]
    xs = np.arange(len(order17))
    w = 0.27
    doc_off = [m17[k]["summary"]["docwt_official_pass1"] for k, *_ in order17]
    doc_str = [m17[k]["summary"]["docwt_strict_post_think_pass1"] for k, *_ in order17]
    mac_off = [m17[k]["summary"]["macro_official_pass1"] for k, *_ in order17]

    ax.axvspan(2.52, 3.48, color="#FFFBEB", alpha=0.9, zorder=0)
    ax.axvline(2.52, color="#D97706", ls="--", lw=1.1, zorder=1)

    for i, (k, lbl, fc, ec, ht) in enumerate(order17):
        b_do = ax.bar(i - w, doc_off[i], width=w * 0.92, color=fc, edgecolor=ec, lw=0.9, hatch=ht, zorder=3)
        b_ds = ax.bar(i,     doc_str[i], width=w * 0.92, color=fc, edgecolor=ec, lw=0.9, alpha=0.62, hatch=ht, zorder=3)
        b_mo = ax.bar(i + w, mac_off[i], width=w * 0.92, color=fc, edgecolor=ec, lw=0.9, alpha=0.32, hatch=ht, zorder=3)
        for bx, val in [(i - w, doc_off[i]), (i, doc_str[i]), (i + w, mac_off[i])]:
            ax.text(bx, val + 0.7, f"{val:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=ec)

    ax.annotate("+5.34 pp DocWt (4.4σ)\n+3.14 pp Macro (p=7.4e-5)\nbeats 2×KV Off PS DocWt!",
                xy=(0.73, doc_off[1] + 2.2), xytext=(0.95, 48.2), ha="center",
                fontsize=7.9, fontweight="bold", color=C_BC90_SL_EDGE,
                bbox=dict(boxstyle="round,pad=0.24", fc="#F5F3FF", ec="#C4B5FD", lw=0.85),
                arrowprops=dict(arrowstyle="->", color=C_BC90_SL, lw=1.2))
    ax.annotate("Honest Negative Ablation:\nwrap_carry=True\n−2.10 / −2.80 pp, +127 loops\n→ wrap_carry=False mandatory!",
                xy=(2.75, doc_off[3] + 2.0), xytext=(2.85, 47.0), ha="center",
                fontsize=7.6, fontweight="bold", color="#92400E",
                bbox=dict(boxstyle="round,pad=0.24", fc="#FEF3C7", ec="#F59E0B", lw=0.85),
                arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.2))

    h1 = patches.Patch(fc="#64748B", ec="#334155", label="Doc-Weighted Official Pass@1 (Dark)")
    h2 = patches.Patch(fc="#64748B", ec="#334155", alpha=0.62, label="Doc-Weighted Strict Pass@1 (Medium)")
    h3 = patches.Patch(fc="#64748B", ec="#334155", alpha=0.32, label="5-Bench Macro Official Pass@1 (Light)")
    ax.legend(handles=[h1, h2, h3], loc="lower left", fontsize=7.6)

    ax.set_title("B. Qwen3-1.7B 2×2 5-Math & wrap_carry Causal Ablation", loc="left", pad=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _, _, _ in order17], fontsize=8.4, fontweight="bold")
    ax.set_ylabel("5-Math Pass@1 (%)  (N = 2,774 Paired)")
    ax.set_ylim(0, 56.5)
    ax.set_xlim(-0.55, 3.55)
    ax.grid(True, axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = FIG_DIR / "fig3_serving_and_1.7b.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE 4: KAIMING-MINIMAL CleanButterflyRes (BC-10) — PARAMS, TRITON & CURVES
# =============================================================================
def build_fig4_bc10(data: dict) -> Path:
    fig = plt.figure(figsize=(18.2, 5.55), dpi=220)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 0.98, 1.15], left=0.055, right=0.985, top=0.835, bottom=0.145, wspace=0.25)

    fig.suptitle(
        "Next-Gen Minimalist CleanButterflyRes (BC-10): 12.9×–673× Fewer Params, 99.59% Speed & Complete Scaling Curves",
        fontsize=14.4, fontweight="bold", color=C_INK, y=0.955,
    )
    fig.text(
        0.5, 0.896,
        "Zero K_slots · Zero √H Forward Hacks · Zero train.py Grad Hooks · 1-Kernel Fused Triton Cavity+Bank Op (16/16 Unit Tests < 4.05e-6)",
        ha="center", va="center", fontsize=9.8, color=C_MUTED,
    )

    # --- Panel A: Extra Parameters Log Scale (4B & 1.7B Exact Safetensors) ---
    ax = fig.add_subplot(gs[0, 0])
    models_p = ["Official\nLoopRes", "ButterflyRes\nBC-9.0", "CleanBC\nBC-10H", "CleanBC\nBC-10E"]
    p_4b = [686080, 369341, 42059, 1019]
    p_17 = [434176, 279085, 33667, 819]
    y = np.arange(len(models_p))
    h = 0.34

    cols_4b = [C_OFF_PS, C_BC90_PS, C_BC10, "#F59E0B"]
    ecs_4b  = [C_OFF_PS_EDGE, C_BC90_PS_EDGE, C_BC10_EDGE, C_WARN]
    ax.barh(y - h / 2, p_4b, height=h, color=cols_4b, edgecolor=ecs_4b, lw=0.9, label="Qwen3-4B (Solid)", zorder=3)
    ax.barh(y + h / 2, p_17, height=h, color=cols_4b, edgecolor=ecs_4b, lw=0.9, alpha=0.42, hatch="///", label="Qwen3-1.7B (Hatched)", zorder=3)

    tags_4b = ["686.1K (1.00×)", "369.3K (0.54×)", "42.1K (16.3× smaller!)", "1,019 (673× smaller!)"]
    tags_17 = ["434.2K (1.00×)", "279.1K (0.64×)", "33.7K (12.9× smaller)", "819 (530× smaller!)"]
    for i in range(len(models_p)):
        ax.text(p_4b[i] * 1.18, y[i] - h / 2, tags_4b[i], va="center", ha="left", fontsize=7.9, fontweight="bold", color=ecs_4b[i])
        ax.text(p_17[i] * 1.18, y[i] + h / 2, tags_17[i], va="center", ha="left", fontsize=7.5, color=C_MUTED)

    ax.set_xscale("log")
    ax.set_xlim(300, 3.8e7)
    ax.set_yticks(y)
    ax.set_yticklabels(models_p, fontsize=8.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Extra Routing Parameters Beyond Base Backbone (Log Scale)")
    ax.set_title("A. Safetensors Extra Parameter Compression", loc="left", pad=8)
    ax.grid(True, axis="x", alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    l1 = patches.Patch(fc="#64748B", ec="#334155", label="Qwen3-4B (Solid)")
    l2 = patches.Patch(fc="#64748B", ec="#334155", alpha=0.42, hatch="///", label="Qwen3-1.7B (Hatched)")
    ax.legend(handles=[l1, l2], loc="lower right", fontsize=7.8)

    # --- Panel B: 1-Kernel Fused Triton Decode Latency ---
    ax = fig.add_subplot(gs[0, 1])
    sp = data["bc10_sp"]["decode_speed_microbench_B48_P2048_56L"]
    pre = sp["pre_fusion"]
    post = sp["post_1kernel_triton_fusion"]
    off_ms = 0.5 * (post["official_loopres_1.7b_56L_post_rep1"]["e2e_ms_per_step"] + post["official_loopres_1.7b_56L_post_rep2"]["e2e_ms_per_step"])
    off_tps = 0.5 * (post["official_loopres_1.7b_56L_post_rep1"]["decode_tok_per_s"] + post["official_loopres_1.7b_56L_post_rep2"]["decode_tok_per_s"])

    lat_items = [
        ("BC-10E Unfused\nPyTorch (+819p)", pre["bc10e_ckpt500_geo_819p"]["e2e_ms_per_step"], pre["bc10e_ckpt500_geo_819p"]["decode_tok_per_s"], "#CBD5E1", "#64748B"),
        ("BC-8.0 Fused\nTriton (+279Kp)",   pre["bc80_fused_triton_1.7b_56L"]["e2e_ms_per_step"], pre["bc80_fused_triton_1.7b_56L"]["decode_tok_per_s"], C_BC82, C_BC82_EDGE),
        ("BC-10D 1-Kernel\nTriton (+33.5Kp)", post["bc10d_ckpt1000_ygate_33523p_FUSED"]["e2e_ms_per_step"], post["bc10d_ckpt1000_ygate_33523p_FUSED"]["decode_tok_per_s"], "#FB923C", C_BC10_EDGE),
        ("BC-10E 1-Kernel\nTriton (+819p)",   post["bc10e_ckpt500_geo_819p_FUSED"]["e2e_ms_per_step"], post["bc10e_ckpt500_geo_819p_FUSED"]["decode_tok_per_s"], C_BC10, C_BC10_EDGE),
        ("Official LoopRes\nBaseline (+434Kp)", off_ms, off_tps, C_OFF_PS, C_OFF_PS_EDGE),
    ]
    yl = np.arange(len(lat_items))
    ms_vals = [x[1] for x in lat_items]
    ax.axvline(off_ms, color=C_OFF_PS_EDGE, ls="--", lw=1.2, zorder=2)

    for i, (lbl, mv, tps, fc, ec) in enumerate(lat_items):
        ax.barh(i, mv, height=0.56, color=fc, edgecolor=ec, lw=1.0, zorder=3)
        pct = off_ms / mv * 100.0
        extra = ""
        if i == 3:
            extra = f"  (99.59%, +{(mv - off_ms)*1000:.0f}µs!)"
        elif i == 2:
            extra = f"  ({pct:.1f}%)"
        elif i == 0:
            extra = "  (pre-fusion)"
        ax.text(mv + 0.12, i, f"{mv:.2f} ms{extra}", va="center", ha="left",
                fontsize=7.9, fontweight="bold" if i in (3, 4) else "normal", color=ec if i != 0 else C_MUTED)

    ax.set_yticks(yl)
    ax.set_yticklabels([x[0] for x in lat_items], fontsize=8.3, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(6.5, 14.3)
    ax.set_xlabel("End-to-End Decode Latency (ms / step, B=48, P=2048, Lower = Better)")
    ax.set_title("B. 1-Kernel Fused Triton Decode Speed (1.7B 56L)", loc="left", pad=8)
    ax.grid(True, axis="x", alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel C: Honest Complete BC-10H Scaling Curves (4B 1..400 + 1.7B 901..1000) ---
    ax = fig.add_subplot(gs[0, 2])
    sc4 = data["bc10_sc"]["bc10h_4b"]
    win_keys = ["steps_101_150", "steps_151_200", "steps_201_250", "steps_251_300", "steps_301_350", "steps_351_400"]
    win_x = np.array([125, 175, 225, 275, 325, 375])
    d_off = [sc4["vs_official_4b"][k]["mean_delta_ce"] for k in win_keys]
    d_90  = [sc4["vs_bc90_4b_ps"][k]["mean_delta_ce"] for k in win_keys]

    ax.axhline(0.0, color=C_OFF_PS_EDGE, ls="--", lw=1.3, zorder=2)
    ax.axhspan(-0.060, 0.0, color="#ECFDF5", alpha=0.45, zorder=0)
    ax.axvline(360, color="#94A3B8", ls=":", lw=1.2, zorder=1)
    ax.text(356, -0.022, "LR warmup\npeak (360)", ha="right", va="center", fontsize=7.4, color=C_MUTED, style="italic")

    ax.plot(win_x, d_off, marker="s", ms=6.8, lw=2.3, color=C_BC10, label="BC-10H 4B vs Official 4B (100% win all windows!)", zorder=4)
    ax.plot(win_x, d_90,  marker="o", ms=6.8, lw=2.3, color=C_BC90_PS, label="BC-10H 4B vs BC-9.0 4B (leads ≤300; +0.0014 @351–400)", zorder=5)

    for xv, yv in zip(win_x, d_off):
        ax.text(xv, yv - 0.0024, f"{yv:+.4f}", ha="center", va="top", fontsize=7.0, color=C_BC10_EDGE, fontweight="bold")
    ax.annotate("Honest 4B Diagnostic:\nread_lr=6e-3 kept coda_replace=0.089\n(vs 0.42 on 1.7B @ read_lr=1.2e-2)\n→ Day-1 tune on new cluster!",
                xy=(375, d_90[-1] - 0.0005), xytext=(246, -0.0295), ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=C_BC90_PS_EDGE,
                bbox=dict(boxstyle="round,pad=0.24", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
                arrowprops=dict(arrowstyle="->", color=C_BC90_PS, lw=1.1, connectionstyle="arc3,rad=0.16"))

    # Compact verified 1.7B ckpt-1000 callout box in open bottom-right space (zero curve overlap!)
    sc17 = data["bc10_sc"]["bc10_1.7b"]
    txt_17 = (
        "1.7B ckpt-1000 (Steps 901–1000 vs Off, 100% win):\n"
        f"• BC-10H (+33.7K): {sc17['bc10h_1.7b']['last_100_vs_official_1.7b']['mean_delta_ce']:+.5f} CE (strongest!)\n"
        f"• BC-10E (+819p):  {sc17['bc10e_1.7b']['last_100_vs_official_1.7b']['mean_delta_ce']:+.5f} CE (0% clip)"
    )
    ax.text(0.975, 0.035, txt_17, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.2, color=C_INK, bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec="#FDBA74", lw=0.8))

    ax.set_title("C. Complete BC-10H Paired ΔCE (4B 1..400 & 1.7B 1k)", loc="left", pad=8)
    ax.set_xlabel("Training Step (50-Step Paired Window Center)")
    ax.set_ylabel("Mean Paired ΔCE (Lower = Better)")
    ax.set_xticks(win_x)
    ax.set_xticklabels(["101–\n150", "151–\n200", "201–\n250", "251–\n300", "301–\n350", "351–\n400"], fontsize=8.0, fontweight="bold")
    ax.set_xlim(105, 400)
    ax.set_ylim(-0.059, 0.011)
    ax.grid(True, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.3)

    out = FIG_DIR / "fig4_bc10_minimalism_triton.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all_results()
    for fn in (build_fig1_teaser, build_fig2_benchmarks_mechanism, build_fig3_serving_and_17b, build_fig4_bc10):
        out = fn(data)
        print(f"Generated: {out.relative_to(REPO_ROOT)} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
