# ButterflyRes (`butterfly-loop`)

**Constant-State $\mathrm{SO}(4)$ Butterfly Cavity Replacing Block AttnRes in Looped Transformers (`BC-8.2`, `BC-9.0`, and `CleanButterflyRes BC-10`)**

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Checkpoints](https://img.shields.io/badge/ModelScope-torushy%2Fbutterfly--loop-624aff.svg)](https://modelscope.cn/models/torushy/butterfly-loop)

<p align="center">
  <img src="figures/fig1_page1_teaser.png" alt="Figure 1: ButterflyRes Page-1 Teaser — Architecture, 4B 2x2 Grand Slam & Zero-Shot Elastic Depth" width="100%"/>
</p>
<p align="center">
  <em><strong>Figure 1.</strong> <strong>(A)</strong> ButterflyRes replaces Block AttnRes's growing O(B·L) history and step-indexed keys with a constant 4-slot SO(4) butterfly cavity and quarter-turn phase clock (0.54× → 0.06× / 0.0015× params). <strong>(B)</strong> On Qwen3-4B Pure-SFT (zero RL), BC-9.0 wins +7.47 / +7.97 pp Strict on 5-Math and +3.28 / +3.41 pp Strict on cross-domain GPQA-Diamond, with 1×KV (36L) beating 2×KV (72L) Official LoopRes at half KV. <strong>(C)</strong> Zero-shot elastic depth L=2..5 with zero weight edits (+50 pp at L=2, +23 pp at L=5).</em>
</p>

---

## Core Idea

Looped Transformers repeat a shared core of decoder layers $L$ times to scale test-time reasoning depth without adding backbone parameters. Standard **LoopRes** (`arXiv:2611.31094`) uses **Block AttnRes**, which stores a growing history of inter-block hidden states and step-indexed routing keys across loop steps (`+686,080` extra parameters on Qwen3-4B at $L=3$, and crashes natively if evaluated at $L > L_{\text{train}}$ without checkpoint key expansion).

**ButterflyRes (`BC-8.2` / `BC-9.0`)** and its next-generation minimal successor **`CleanButterflyRes (BC-10)`** replace Block AttnRes completely with a **constant-state 4-slot contractive $\mathrm{SO}(4)$ Butterfly Cavity** paired with a zero-intrusion **Cosine-Softmax Pre-Norm Readout**:

- **Constant 4-Slot Depth State ($O(1)$)**: A shared $\mathrm{SO}(4)$ Givens-butterfly cavity evolves $M \in \mathbb{R}^{4 \times D}$ across macro-blocks and loop steps via bounded damping $\gamma \in (0, 1)$, orthogonal $\mathrm{SO}(4)$ rotation, and $p=0.5$ SqrtNorm residual writes — preventing norm drift across arbitrary depth $L \in \{2, 3, 4, 5, \dots\}$.
- **Phase-Dealiased Quarter-Turn Clock (`BC-9.0` & `BC-10`)**: Initializing cavity rotation at $\theta_0 = \frac{\pi}{2 B L}$ (`pi/54` on 4B, `pi/42` on 1.7B) with a continuous zero-mean quadratic step-phase basis $\psi_1(t) = \phi_t - \frac{1}{2},\; \psi_2(t) = (\phi_t - \frac{1}{2})^2 - \frac{1}{6}$ ($\phi_t = \frac{t}{L-1}$) eliminates loop-step aliasing while remaining natively continuous in $L$.
- **Zero Attention QKV Intrusion & Native Elastic Depth**: Readout operates strictly at pre-norm sublayer inputs via a 6-way softmax over $[h, h_0, M_0, M_1, M_2, M_3]$, leaving attention projections, RoPE, and KV layouts untouched. Checkpoints extrapolate zero-shot to $L \in \{2, 3, 4, 5\}$ with **zero weight edits**.
- **Orthogonal to Self-Live (`share_last` KV Compression)**: Works identically under both official `per_step` KV (`72L` on 4B / `56L` on 1.7B) and `share_last` Self-Live KV (`36L` on 4B / `28L` on 1.7B — **`1×` vs `2×` total KV cache / `1×` vs `3×` looped-core KV** across all $L \ge 1$).
- **Minimalist `CleanButterflyRes (BC-10)` + 1-Kernel Fused Triton**: Stripping historical key/projection bloat cuts extra parameters **`12.9×–673×`** (`+819` to `+33,667` on 1.7B; `+1,019` to `+42,059` on 4B) and achieves **`99.59%` of Official LoopRes decode speed** (`8.788 ms/step` vs `8.753 ms/step`, `+36 µs/step`) via a single fused Triton cavity+bank kernel.

### Exact Architecture & Safetensors Parameter Comparison

*(Exact `total_params - base_params` verified directly from BF16 safetensors: `Qwen3-4B-Base = 4,022,468,096`, `Qwen3-1.7B-Base = 1,720,574,976`.)*

| Architecture (`L=3`, middle 50% core looped) | 4B Extra Params (`ratio`) | 1.7B Extra Params (`ratio`) | Depth State | Native Elastic $L$ | Total KV (`per_step` / `share_last`) |
| --- | ---: | ---: | --- | :---: | --- |
| **Official LoopRes** (Block AttnRes) | `+686,080` (`1.00×`) | `+434,176` (`1.00×`) | Growing block history | No (key clone needed) | `72L` / `36L` (4B) · `56L` / `28L` (1.7B) |
| **ButterflyRes `BC-8.2`** (Macro-Shared1 + Cosine Atom) | `+368,805` (`0.54×`) | `+278,661` (`0.64×`) | Constant 4-slot $\mathrm{SO}(4)$ | **Yes (0 edits)** | `72L` / `36L` (4B) · `56L` / `28L` (1.7B) |
| **ButterflyRes `BC-9.0`** (`BC-8.2` + Phase-Dealiased $\theta_0, \phi_t$) | `+369,341` (`0.54×`) | `+279,085` (`0.64×`) | Constant 4-slot $\mathrm{SO}(4)$ | **Yes (0 edits)** | `72L` / `36L` (4B) · `56L` / `28L` (1.7B) |
| **CleanButterflyRes `BC-10H`** (Shared-Bank $[y, M] + \cos(y, M)$) | **`+42,059`** (`0.06×`, **16.3× smaller**) | **`+33,667`** (`0.08×`, **12.9× smaller**) | Constant 4-slot $\mathrm{SO}(4)$ | **Yes (0 edits)** | `72L` / `36L` (4B) · `56L` / `28L` (1.7B) |
| **CleanButterflyRes `BC-10E`** (Zero-$H$ GEMM Geo-$\mathrm{SO}(4)$) | **`+1,019`** (`0.0015×`, **673× smaller**) | **`+819`** (`0.0019×`, **530× smaller**) | Constant 4-slot $\mathrm{SO}(4)$ | **Yes (0 edits)** | `72L` / `36L` (4B) · `56L` / `28L` (1.7B) |

---

## 1. Headline Verified Results: Full `2×2` Qwen3-4B `ckpt-2000` Paired 5-Math (`N = 2,774`)

<p align="center">
  <img src="figures/fig2_benchmarks_and_mechanism.png" alt="Figure 2: Per-Benchmark 5-Math Sweep, Mechanistic Loop-Suppression Proof & 5-Model OOD GPQA-Diamond" width="100%"/>
</p>

Strict 1:1 Apple-to-Apple Pure-SFT (identical `Qwen3-4B-Base`, identical `Qwen3-235B-A22B-16k` data stream with `seed=42`, `262,144 tok/step`, **zero RL**, `bc9_wrap_carry=False`, CUDA-graph HF↔Mini-SGLang parity verified on every checkpoint) evaluated paired trajectory-for-trajectory at 32K (`T=0.6, p=0.95, k=20`, `N = 2,774` trajectories across `1,274` unique problems; independent `math_verify` audit with **`0/0/0` grader discrepancies** — see [results/bc90_vs_bc82_vs_off_4b_ckpt2000_5math_paired_audit.json](results/bc90_vs_bc82_vs_off_4b_ckpt2000_5math_paired_audit.json) and [results/bc90_4b_2x2_ckpt2000_5math_paired_audit.json](results/bc90_4b_2x2_ckpt2000_5math_paired_audit.json)).

| Benchmark (32K) | Samples | Official 4B SL (`36L 1×KV`) | Official 4B PS (`72L 2×KV`) | **BC-9.0 4B SL (`36L 1×KV`, 0 pre!)** | **BC-8.2 4B PS (`72L 2×KV`)** | **BC-9.0 4B PS (`72L 2×KV`)** | **$\Delta$ Strict (`BC-9.0` vs Off: `1×KV` / `2×KV`)** |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AIME 25** (30 $\times$ 16) | 480 | 25.62 / 19.79 | 25.21 / 21.04 | **30.21 / 26.46** | **32.29 / 27.29** | **31.67 / 29.38** | **+6.67 / +8.34 pp** |
| **AIME 26** (30 $\times$ 16) | 480 | 23.54 / 17.08 | 24.17 / 20.21 | **26.04 / 22.71** | **28.12 / 25.21** | **27.71 / 26.04** | **+5.62 / +5.83 pp** |
| **AMC 23** (40 $\times$ 16) | 640 | 61.88 / 50.62 | 64.53 / 56.41 | **67.81 / 61.72** | **69.22 / 63.59** | **72.34 / 65.31** | **+11.09 / +8.90 pp** |
| **OlympiadBench** (674 $\times$ 1) | 674 | 49.70 / 40.21 | 56.08 / 48.07 | **56.68 / 51.48** | 54.90 / **49.70** | **59.50 / 54.75** | **+11.28 / +6.68 pp** |
| **MATH-500** (500 $\times$ 1) | 500 | 82.60 / 74.20 | 82.00 / 75.80 | **84.00 / 79.40** | **85.00 / 81.40** | **86.60 / 83.40** | **+5.20 / +7.60 pp** |
| **5-Bench Macro (Off / Strict)** | **2,774** | 48.67 / 40.38 | 50.40 / 44.31 | **52.95 / 48.35** | **53.91 / 49.44** | **55.56 / 51.78** | **+7.97 (`8.2σ`) / +7.47 (`6.8σ`) pp** |
| **Doc-Weighted (Off / Strict)** | **1,274** | 61.81 / 52.85 | 65.04 / 57.92 | **66.41 / 61.49** | **66.00 / 61.47** | **69.14 / 65.05** | **+8.64 / +7.13 pp** |
| **4×B300 Wall / tok/s / Preempts** | — | 16,563s / 3,483 / 0 | 15,660s / 3,531 / 362 | **14,006s / 3,601 / 0** | 13,977s / 3,594 / 270 | **13,140s / 3,684 / 122** | **−15.4% / −16.1% wall** |

### Statistical Significance & Mechanistic Breakdown (`2×2` Factorial Audit)

- **BC-9.0 4B PS vs Official 4B PS (`2×KV` vs `2×KV`, 5/5 benchmarks won at $p < 0.05$ on both Official & Strict)**:
  - **Strict Macro Pass@1**: **`+7.47 pp`** (50K doc-cluster bootstrap 95% CI `[+5.36, +9.64]`, **`z = +6.84`**, **`p = 7.94e-12`**); **Official Macro**: **`+5.17 pp`** (95% CI `[+3.41, +6.95]`, **`z = +5.74`**, **`p = 9.49e-9`**).
  - **Doc-Weighted**: **`+7.13 pp` Strict** (`z = +5.73, p = 1.02e-8`) / **`+4.09 pp` Official** (`z = +3.55, p = 3.80e-4`).
  - **Thought Closing & Repetition Suppression**: 5-bench Macro unclosed `</think>` drops **`-10.77 pp`** (`39.48% -> 28.71%`, **`z = 8.99, p = 2.45e-19`**; pooled `38.82% -> 28.41%`), average generation shortens by **`-2,424` tokens** (`z = -9.67, p = 4.24e-22`), and early `<4K` repetition loops drop **`-152` trajectories (`-26.8%`**, `568 -> 416`, `p = 3.2e-9`).
- **BC-9.0 4B SL vs Official 4B SL (`1×KV` vs `1×KV`, 5/5 benchmarks won at $p < 0.01$ on Strict)**:
  - **Strict Macro Pass@1**: **`+7.97 pp`** (`SE = 0.97`, **`p = 1.5e-16`**); **Official Macro**: **`+4.28 pp`** (`p = 1.9e-6`); **Doc-Weighted**: **`+8.64 pp` Strict** (`p = 3.1e-11`) / **`+4.59 pp` Official** (`p = 6.8e-5`).
  - Cuts pooled unclosed `</think>` **`-11.75 pp`** (`45.82% -> 34.07%`, `p = 7.5e-26`), `<4K` early repetition loops **`-161` (`-24.1%`**, `668 -> 507`, `p = 7.0e-9`), DocWt length **`-2,632` tokens** (`p = 1.3e-15`), and wall-clock **`-2,557 s` (`-15.4%` faster)**.
- **BC-9.0 4B PS vs BC-8.2 4B PS (Causal Proof of Phase-Dealiased $\theta_0$ + Step-Phase $\phi_t$, `+536` params)**:
  - **Strict Macro**: **`+2.34 pp`** (`p = 0.0126`); **Official Macro**: **`+1.66 pp`** (`p = 0.0384`); **Doc-Weighted**: **`+3.58 pp` Strict** (`p = 0.0019`) / **`+3.13 pp` Official** (`p = 0.0043`), completely repairing BC-8.2's OlympiadBench dip (`54.90 -> 59.50%` Official, `49.70 -> 54.75%` Strict).
- **Pareto Dominance: BC-9.0 4B SL (`36L 1×KV`) Beats `2×KV (72L)` Official 4B PS Across All 5/5 Benchmarks**:
  - At **half the total KV cache** (`1×` vs `3×` looped-core KV) and **`0` vs `362` KV preemptions**, `BC-9.0 4B SL` beats `Official 4B PS` by **`+4.05 pp` Strict Macro** (`z = 3.81, p = 1.37e-4`), **`+2.55 pp` Official Macro** (`p = 0.0068`), and **`+3.57 pp` Strict Doc-Weighted** (`p = 0.0055`, DocWt Off `+1.36 pp` n.s. `p = 0.233`), while finishing **`-27.6 min` faster**.
- **Honest `2×2` Factorial & Mechanistic Findings**:
  - **Real `share_last` KV-Compression Tax**: Compressing `72L -> 36L` incurs a statistically significant **`-3.42 pp`** Strict Macro tax on `BC-9.0` (`p = 1.9e-4`) and **`-3.92 pp`** on `Official` (`p = 9.8e-6`); the `2×2` DiD interaction is non-significant (`p >= 0.13` across all metrics). `BC-9.0` dominates at `1×KV` via a large **`+7.5` to `+8.0 pp`** additive stability margin rather than immunity to KV compression.
  - **Jointly-Closed Reasoning Equivalence**: Restricted to trajectories closed by all 3 `per_step` models (`n = 1,215`), accuracy is **`85.35%` (`BC-9.0 PS`) vs `85.76%` (`BC-8.2 PS`) vs `85.35%` (`Official PS`)** (`p = 1.000`); across all 4 models in the `2×2` (`n = 905`), accuracy is **`89.83%` (`BC-9.0 SL`), `89.61%` (`Official SL`), `89.39%` (`BC-9.0 PS`), `88.84%` (`Official PS`)** (all pairwise `p >= 0.37`). Oaxaca-Blinder decomposition confirms ~`92%–123%` of every gap is driven by suppressing/inducing degenerate `<4K`-onset repetition loops that block `</think>` closure.

*(For reference, our 12K-step 4B Self-Live `1×KV` reference reaches `66.69%` Official / `64.48%` Strict Macro Pass@1 — see [results/official_selflive_4b_12k_5math.json](results/official_selflive_4b_12k_5math.json).)*

### Cross-Domain Graduate STEM OOD Results: `GPQA-Diamond` (`ckpt-2000`, All 5 Models Complete, `N = 792`)

Evaluated zero-shot out-of-distribution on `GPQA-Diamond` (`198 × 4 = 792` paired 32K trajectories, `T=0.6, p=0.95, k=20`, independent MC re-scorer **`0` discrepancies** across all 5 completed models — see [results/gpqa_diamond_4b_ckpt2000_summary.json](results/gpqa_diamond_4b_ckpt2000_summary.json)):

| 4B `ckpt-2000` Model (`GPQA-Diamond`) | KV Cache | Official / **Strict Pass@1** | Strict Pass@4 | Unclosed `</think>` | Avg Gen Tokens | Paired $\Delta$ Strict vs Matched-KV Official |
| --- | :---: | :---: | :---: | :---: | ---: | :---: |
| **Official 4B SL** | `36L (1×KV)` | 41.92 / 20.58% | 42.93% | 65.15% | 23,922 | Baseline (`1×KV`) |
| **BC-9.0 4B SL** | **`36L (1×KV)`** | 41.92 / **23.86%** | **46.46%** | **60.23%** (`−4.92 pp`) | **22,297** | **`+3.28 pp` (`p = 0.043`, matches `2×KV` Off PS Pass@4!)** |
| **BC-8.2 4B PS** | `72L (2×KV)` | 42.42 / 23.11% | 44.95% | 60.73% (`+4.92 pp`) | 22,852 | `−2.53 pp` (`p = 0.112` n.s.; **BC-9.0 beats BC-8.2 `+5.93 pp, p = 8.3e-4`!**) |
| **Official 4B PS** | `72L (2×KV)` | 42.55 / 25.63% | 46.46% | 55.81% | 21,239 | Baseline (`2×KV`) |
| **BC-9.0 4B PS** | **`72L (2×KV)`** | **44.07 / 29.04%** | **52.53%** | **49.24%** (`−6.57 pp`) | **19,849** | **`+3.41 pp` (`p = 0.037`, `+6.07 pp` Strict Pass@4)** |

*(Pure-math SFT transfers `BC-9.0`'s loop-suppression and `</think>`-closing gain directly to graduate-level physics, chemistry, and biology OOD reasoning under both `2×KV` and `1×KV`; notably, `BC-8.2` trails Official PS by `−2.53 pp` Strict on OOD STEM, whereas `BC-9.0`'s `+536` phase-dealiased step-phase parameters lift Strict Pass@1 by **`+5.93 pp` (`p = 8.3e-4`)** and cut unclosed chains **`−11.49 pp` (`p = 1.2e-7`)**.)*

---

## 2. Qwen3-1.7B `ckpt-2000` Paired 5-Math & Honest `wrap_carry` Ablation (`N = 2,774`)

Evaluated under the exact same paired 32K 5-Math harness ([results/bc90_1.7b_sl_ckpt2000_5math_paired_audit.json](results/bc90_1.7b_sl_ckpt2000_5math_paired_audit.json), [results/bc90_1.7b_ps_ckpt2000_5math_paired_audit.json](results/bc90_1.7b_ps_ckpt2000_5math_paired_audit.json)):

| 1.7B `ckpt-2000` Model (`N = 2,774`) | KV | `wrap_carry` | Macro (Off / Strict) | Doc-Wt (Off / Strict) | Preempts / Wall | Key Verdict |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Official 1.7B PS** | `56L (2×)` | — | 27.29 / 20.67 | 38.97 / 30.30 | 466 / 16,015s | Baseline (`2×KV`) |
| **Official 1.7B SL** | `28L (1×)` | — | 23.59 / 17.45 | 34.39 / 25.82 | 0 / 17,124s | **Collapses −3.70 pp (`5σ`) under `1×KV`** |
| **BC-9.0 1.7B SL** | `28L (1×)` | `False` | **26.73 / 20.22** | **39.73 / 30.78** | **0 / 16,338s** | **+3.14 pp Macro (`p=7.4e-5`), +5.34 pp DocWt (`4.4σ`) vs Off SL; beats `2×KV` Off PS DocWt!** |
| *BC-9.0 1.7B PS (ablation)* | `56L (2×)` | **`True`** | *25.19 / 17.87* | *36.62 / 27.49* | *531 / 17,472s* | **Honest negative ablation (−2.10/−2.80 pp, +127 `<4K` loops): `bc9_wrap_carry=False` is mandatory!** |

---

## 3. 4B Zero-Shot Elastic Depth Extrapolation (`L = 2, 3, 4, 5`, Trained ONLY at `L = 3`)

Evaluated on `MATH-500 rows[:100]` (`32K`, `T=0.6`, [results/elastic_depth_4b_L2345_results.json](results/elastic_depth_4b_L2345_results.json)). Official LoopRes **crashes natively** at $L > 3$ (`AssertionError` / 76 missing step-key tensors) and must clone keys via `scripts/expand_loop_depth.py`; every ButterflyRes checkpoint runs at **all $L \in \{2, 3, 4, 5\}$ with zero weight edits**:

| 4B `ckpt-2000` Model | `L = 2` (0.67×) | `L = 3` (Trained) | `L = 4` (1.33×) | `L = 5` (1.67×) | KV Layers (`L=2..5`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Official 4B PS** *(cloned keys for $L>3$)* | 37.0 / 32.0% (`1877s`) | 86.0 / 83.0% (`778s`) | 83.0 / 75.0% (`1263s`) | 77.0 / 66.0% (`1945s`) | `72L / 72L / 90L / 108L` |
| **BC-8.2 4B PS** *(native 0-edit)* | **83.0 / 77.0%** (`794s`) | **89.0 / 84.0%** (`670s`) | **88.0 / 84.0%** (`907s`) | **91.0 / 89.0%** (`970s`, **2.01× faster**) | `54L / 72L / 90L / 108L` |
| **BC-9.0 4B PS** *(native 0-edit)* | 80.0 / 68.0% (`867s`) | **90.0 / 87.0%** (`725s`) | **86.0 / 84.0%** (`821s`) | **87.0 / 85.0%** (`1140s`) | `54L / 72L / 90L / 108L` |
| **BC-9.0 4B SL** *(native 0-edit, **constant `36L` KV**)* | **86.0 / 82.0%** (`661s`, **+50 pp Str!**) | **89.0 / 83.0%** (`813s`) | **88.0 / 82.0%** (`922s`) | **85.0 / 84.0%** (`1213s`, **3× less KV**) | **`36L / 36L / 36L / 36L`** |

---

## 4. 100% Unconfounded Matched-2k 4B Serving Pareto (KV-Capacity-Emulated B300)

<p align="center">
  <img src="figures/fig3_serving_and_1.7b.png" alt="Figure 3: Unconfounded Matched-2k 4B Serving Pareto & Qwen3-1.7B 2x2 / Wrap-Carry Ablation" width="100%"/>
</p>

All 4 checkpoints strictly matched at `ckpt-2000` on identical `MATH-500` subsets (`max_running_req=48`, `32K`, `naive` cache, single exclusive B300 GPU with HBM KV-capacity cap emulating `80 GiB` and `24 GiB` KV budgets — see [results/serving_4b_matched2k_unconfounded.json](results/serving_4b_matched2k_unconfounded.json)):

| KV-Cap Tier | 4B `ckpt-2000` Model | KV Layers (`pool`) | Preempts | Wall (s) | Throughput (`tok/s`) | Official / Strict | **Strict Correct / Min** |
| --- | --- | :---: | ---: | ---: | ---: | :---: | ---: |
| **80 GiB (`N=150`)** | Official 4B PS | `72L` (`253k`) | 18 | 1,632.7 | 868.3 | 84.00 / 78.67% | 4.34 |
| **80 GiB (`N=150`)** | Official 4B SL (`1×KV`) | `36L` (`506k`) | 18 | 1,562.6 | 965.9 | 84.00 / 76.00% | 4.38 |
| **80 GiB (`N=150`)** | **BC-9.0 4B PS** | `72L` (`253k`) | 9 | 1,215.9 | 956.0 | **89.33 / 85.33%** | **6.32 (`+45.6%`)** |
| **80 GiB (`N=150`)** | **BC-9.0 4B SL (`1×KV`)** | **`36L` (`506k`)** | **4** | **1,171.2** | **1,061.9 (`+22.3%`)** | 86.00 / 83.33% | **6.40 (`+47.5%`)** |
| **24 GiB (`N=80`)** | Official 4B PS | `72L` (`50k`) | 20 | 1,396.8 | 423.3 | 88.75 / 87.50% | 3.01 |
| **24 GiB (`N=80`)** | Official 4B SL (`1×KV`) | `36L` (`101k`) | 28 | 1,438.5 | 586.2 | 85.00 / 77.50% | 2.59 |
| **24 GiB (`N=80`)** | BC-9.0 4B PS | `72L` (`50k`) | 23 | 1,551.4 | 395.2 | 88.75 / 86.25% | 2.67 |
| **24 GiB (`N=80`)** | **BC-9.0 4B SL (`1×KV`)** | **`36L` (`101k`)** | **13** | **940.2** | **628.8 (`+48.5%`)** | **91.25 / 88.75%** | **4.53 (`+50.5%` vs Off PS / `+74.9%` vs Off SL!)** |

---

## 5. Next-Gen Minimalist `CleanButterflyRes (BC-10)` & 1-Kernel Fused Triton

<p align="center">
  <img src="figures/fig4_bc10_minimalism_triton.png" alt="Figure 4: CleanButterflyRes BC-10 Parameter Compression, 1-Kernel Fused Triton Speed & Complete Scaling Curves" width="100%"/>
</p>

Forensics of trained `BC-9.0 @2000` weights revealed that `K_slots` and the `5H` controller projection carried massive historical redundancy and caused `√H` gradient-clip inflation. **`CleanButterflyRes` (`loopres/clean_butterfly_res.py`)** reduces the entire cavity+readout controller to one clean self-contained module with **zero `K_slots`, zero `√H` forward hacks, and zero `train.py` backward hooks** (using clean split zero-WD scalar LR groups + `theta_scale=0.25`):

- **1-Kernel Fused Triton Decode (`loopres/clean_butterfly_triton_infer.py`)** — verified on 1.7B `56L` (`B=48, P=2048`, 16/16 Triton unit tests max abs err `<4.05e-6`, [results/bc10_verification_and_triton_speed.json](results/bc10_verification_and_triton_speed.json)):
  - **Official LoopRes 1.7B**: `8.7526 ms/step` (`5,484.1 tok/s`)
  - **`BC-10E` (`+819` params, `530×` smaller, 1-kernel fused Triton)**: **`8.7884 ms/step` (`5,461.7 tok/s`) = `99.59%` of Official speed (`+36 µs/step`!)** — `+5.48%` faster than fused `BC-8.0` (`9.2704 ms/step`); `cos_min=0.999566`, `100.0%` greedy `[31, 31, 31, 31]` (`127/128` top-1 with 1 BF16 tie-flip).
  - **`BC-10D` (`+33,523` params, `13.0×` smaller, 1-kernel fused Triton)**: **`8.9883 ms/step` (`5,340.3 tok/s`) = `97.38%` of Official speed**, strict `PASS` parity (`128/128` top-1, `100.0%` greedy `[31, 31, 31, 31]`).
- **Complete 400-Step 4B & 1,000-Step 1.7B Scaling Proof (`BC-10H`, [results/bc10_scaling_curves.json](results/bc10_scaling_curves.json))**:
  - **`BC-10H 4B` (`+42,059` params = `16.3×` smaller than Official 4B, complete steps `1..400`, `seed=42`)**: Achieves a **`100.0%` step win rate over `Official 4B` across every 50-step window `101..400`** (`-0.05167` in `101..150`, `-0.02116` in `151..200`, `-0.01357` in `201..250`, `-0.00959` in `251..300`, `-0.00795` in `301..350`, `-0.00628` in `351..400`; **`-0.01837` CE overall across `101..400`**) while cutting gradient-clip rate to **`18.7%`** (vs `50.0%` Official 4B and `31.0%` `BC-9.0 4B`). Against `BC-9.0 4B PS` (`+369,341` params), `BC-10H 4B` **leads through step `300`** (`70%–88%` step win rate; `-0.00066` in `201..250`, `-0.00085` in `251..300`), crosses near even at `301..350` (`+0.00039` CE; overall `101..400` `-0.00008` CE, `59.7%` win), and trails by `+0.00142` CE in `351..400` post-warmup because conservative `clean_butterfly_read_lr=6e-3` kept `bc10_coda_replace` at `0.0887` at step `400` — making `clean_butterfly_read_lr=1.2e-2` the primary Day-1 tuning target on the next cluster.
  - **`BC-10H 1.7B` (`+33,667` params = `12.9×` smaller than Official 1.7B, complete steps `1..1000` with `read_lr=1.2e-2`)**: Reaches `bc10_coda_replace = 0.42`, beating `Official 1.7B` across `901..1000` by **`-0.00320` CE (`100.0%` win rate, `0.0%` clip)** — the strongest of all 1.7B `BC-10` variants — and closing within `+0.00039` CE of `BC-9.0 1.7B`.

---

## Repository Layout

```text
butterfly-loop/
├── loopres/
│   ├── model.py                       # LoopResConfig, LoopResModel, LoopResForCausalLM (AttnRes, Self-Live, BC-8.2/9.0/10)
│   ├── clean_butterfly_res.py         # Minimalist CleanButterflyRes (BC-10E / 10H) module
│   ├── clean_butterfly_triton_infer.py# 1-kernel fused Triton decode cavity+bank op (99.59% Official speed)
│   ├── butterfly_cavity_50.py         # Core SO(4) Butterfly Cavity & P0/P1 fused Triton kernels
│   ├── butterfly_cavity_80.py         # BC-8.2 / BC-9.0 Cosine Atom readout & pre-folded inference kernel
│   ├── self_live_fa2.py               # Exact strict-past + live-diagonal varlen FlashAttention-2 (1x KV share_last)
│   ├── kernels.py                     # Official LoopRes Triton readout kernel
│   └── data.py                        # Packed 16K SFT dataset & collator
├── minisgl/                           # Mini-SGLang inference engine with fused ButterflyRes, BC-10 & Self-Live
├── scripts/
│   ├── train.py                       # FSDP2 (ZeRO-2) training (split BC-10 LR groups, ${VAR} expansion, safe --resume)
│   ├── eval_official_minisgl.py       # Multi-GPU DP Mini-SGLang 32K 5-Math/GPQA evaluator, elastic --active-steps & parity gate
│   ├── expand_loop_depth.py           # Step-key depth expansion utility for Block AttnRes checkpoints (L > L_train)
│   ├── infer.py                       # Lightweight single-prompt HuggingFace CLI smoke test
│   ├── download_data.py               # Download LoopRes-Qwen3-SFT JSONL subsets from HuggingFace
│   ├── prepare_data.py                # Multi-process chat-template tokenization into packed SFT binary shards
│   └── prepare_benchmarks.py          # Prepare 5-Math (+ optional GPQA-Diamond) benchmark JSONLs
├── configs/                           # 13 standardized 4-GPU YAML configs (Official, BC-8.2, BC-9.0, BC-10E/H) + eval.yaml
├── figures/
│   ├── fig1_page1_teaser.png          # Paper Page-1 hero figure (Architecture, 4B 2x2 Grand Slam, Elastic Depth)
│   ├── fig2_benchmarks_and_mechanism.png # 5-Math sweep, loop-suppression mechanism & 5-model OOD GPQA-Diamond
│   ├── fig3_serving_and_1.7b.png      # Unconfounded 80G/24G serving Pareto & 1.7B 2x2 / wrap_carry ablation
│   ├── fig4_bc10_minimalism_triton.png# CleanButterflyRes BC-10 param compression, 1-kernel Triton speed & scaling
│   └── generate_paper_figures.py      # One-command reproduction script reading directly from results/*.json
├── results/                           # Sanitized, independently audited JSON results (5-Math, GPQA, Elastic, Serving, BC-10)
├── requirements.txt                   # Pinned Python & CUDA/C++20 dependency manifest for Day-1 cluster bootstrap
├── verify_bc82_gates.py               # FP64 autograd, zero cross-doc leakage, FSDP2 & minisgl parity suite (BC-8/9)
└── verify_bc10_gates.py               # CleanButterflyRes BC-10 CPU & CUDA (--gpu) autograd/Triton parity verification suite
```

---

## Quick Start & New-Cluster Bootstrap Guide

### 0. Environment & Dependencies
Requires an NVIDIA GPU with CUDA Toolkit (`nvcc >= 12.4` on `PATH`), a C++20 host compiler (`g++ >= 11` or `clang++ >= 14`, used by `minisgl` / `flashinfer` JIT), `torch>=2.6`, and `transformers>=5.0` (Qwen3 `rope_parameters` v5+ API):
```bash
pip install -r requirements.txt
pip install "flash-attn>=2.7.0" --no-build-isolation
```

### 1. Prepare Data & Benchmarks
```bash
# Download only the Qwen3-235B-A22B reasoning split and tokenize in parallel (32 workers, offline-safe local tokenizer)
python -m scripts.download_data --subsets Qwen3-235B-A22B --output data/raw
python -m scripts.prepare_data \
  --source data/raw/Qwen3-235B-A22B \
  --output data/Qwen3-235B-A22B-16k \
  --tokenizer <MODEL_DIR>/Qwen3-4B-Base \
  --max-length 16384 \
  --procs 32

# Download & normalize the 5-Math (+ optional gated GPQA-Diamond) benchmarks
python -m scripts.prepare_benchmarks --output data/benchmarks
# Or on air-gapped clusters, extract the pre-packaged 6-benchmark archive from ModelScope (torushy/butterfly-loop):
# mkdir -p data/benchmarks && tar -xzf archives/benchmarks_canonical_6.tar.gz -C data/benchmarks
```

### 2. FSDP2 Training (`BC-9.0`, `CleanButterflyRes BC-10H`, or `Official`, `per_step` / `share_last 1×KV`)
Either replace `<MODEL_DIR>`, `<DATA_DIR>`, and `<OUTPUT_DIR>` in a config under `configs/` (e.g., [configs/bc90_4b_L3_perstep.yaml](configs/bc90_4b_L3_perstep.yaml), [configs/bc90_4b_L3_sharelast.yaml](configs/bc90_4b_L3_sharelast.yaml), [configs/bc10h_sharedbank_so4_4b_L3_perstep.yaml](configs/bc10h_sharedbank_so4_4b_L3_perstep.yaml), or [configs/bc10h_sharedbank_so4_4b_L3_sharelast.yaml](configs/bc10h_sharedbank_so4_4b_L3_sharelast.yaml)), or substitute `${MODEL_DIR}` / `${DATA_DIR}` / `${OUTPUT_DIR}` (`scripts/train.py` expands environment variables automatically via `os.path.expandvars`):
```bash
torchrun --nproc_per_node=4 -m scripts.train --config configs/bc90_4b_L3_perstep.yaml
```
Resume seamlessly from the latest complete checkpoint (portable across cluster mount-path changes) with `--resume`.

### 3. Verify Numerical, Triton & Serving Parity Gates
```bash
# CleanButterflyRes BC-10 CPU gates (A-D) and full CUDA Triton + share_last gates (A-E)
CUDA_VISIBLE_DEVICES="" BASE_17B=<MODEL_DIR>/Qwen3-1.7B-Base BASE_4B=<MODEL_DIR>/Qwen3-4B-Base python verify_bc10_gates.py
BASE_17B=<MODEL_DIR>/Qwen3-1.7B-Base BASE_4B=<MODEL_DIR>/Qwen3-4B-Base python verify_bc10_gates.py --gpu

# BC-8.2 / BC-9.0 FP64 autograd, zero future leakage, 2-GPU FSDP2 & Mini-SGLang CUDA-graph parity suite
BASE_17B=<MODEL_DIR>/Qwen3-1.7B-Base BASE_4B=<MODEL_DIR>/Qwen3-4B-Base \
DATA_TRAIN=<DATA_DIR>/Qwen3-235B-A22B-16k/train python verify_bc82_gates.py

# Standalone HF vs Mini-SGLang CUDA-graph parity on any trained checkpoint
python -m scripts.eval_official_minisgl parity_hf --checkpoint <CKPT_DIR> --ref-pt /tmp/parity_ref.pt
python -m scripts.eval_official_minisgl parity_minisgl --checkpoint <CKPT_DIR> --ref-pt /tmp/parity_ref.pt --out-json /tmp/parity_out.json
```

### 4. Official 32K 5-Math, `GPQA-Diamond` OOD & Zero-Edit Elastic Depth Evaluation
```bash
# Full 5-Math evaluation (AIME25, AIME26, AMC23, OlympiadBench, MATH-500; N = 2,774 trajectories)
LOOPRES_BENCH_DIR=data/benchmarks \
python -m scripts.eval_official_minisgl eval \
  --checkpoint <CKPT_DIR> \
  --output outputs/eval_bc90_4b \
  --gpus 0 1 2 3 \
  --max-new-tokens 32768 \
  --cache-type naive

# Cross-domain OOD GPQA-Diamond (N = 792) or zero-edit Elastic Depth override (e.g. L = 5 via --active-steps)
LOOPRES_BENCH_DIR=data/benchmarks \
python -m scripts.eval_official_minisgl eval \
  --checkpoint <CKPT_DIR> \
  --output outputs/eval_bc90_4b_L5 \
  --benchmarks math500 \
  --active-steps 5 \
  --gpus 0 1 2 3 \
  --cache-type naive
```

---

## Public Checkpoints (ModelScope)

All 7 verified BF16 checkpoints (ready for HuggingFace `LoopResForCausalLM` and fused `minisgl`) are hosted publicly on ModelScope (`https://modelscope.cn/models/torushy/butterfly-loop`):

| Checkpoint Directory | Backbone | KV Mode | Extra Params | Verified Headline Result |
| --- | --- | :---: | ---: | :---: |
| **`bc90_4b_L3_perstep_ckpt2000/`** | Qwen3-4B | `per_step` (`72L`) | `+369,341` (`0.54×`) | **55.56% / 51.78%** 5-Math (**`+7.47 pp Str, 6.84σ`**) · **29.04%** GPQA Str (`+3.41 pp`) |
| **`bc90_4b_L3_sharelast_ckpt2000/`** | Qwen3-4B | `share_last` (`36L 1×KV`) | `+369,341` (`0.54×`) | **52.95% / 48.35%** 5-Math (**`+4.05 pp` vs `2×KV` Off, `0` pre!**) · **23.86%** GPQA Str (`+3.28 pp`) |
| `bc82_4b_L3_perstep_ckpt2000/` | Qwen3-4B | `per_step` (`72L`) | `+368,805` (`0.54×`) | **53.91% / 49.44%** 5-Math (`+5.13 pp Str, 5.07σ`) |
| `bc90_1.7b_L3_sharelast_ckpt2000/` | Qwen3-1.7B | `share_last` (`28L 1×KV`) | `+279,085` (`0.64×`) | **26.73% / 20.22%** 5-Math (`+3.14 pp` vs Off SL, `0` pre!) |
| `bc90_1.7b_L3_perstep_ckpt2000/` | Qwen3-1.7B | `per_step` (`56L`) | `+279,087` (`0.64×`) | 25.19% / 17.87% 5-Math *(negative `wrap_carry=True` ablation)* |
| **`bc10h_1.7b_L3_perstep_ckpt1000/`** | Qwen3-1.7B | `per_step` (`56L`) | **`+33,667` (`12.9×` smaller)** | **Strongest 1.7B `BC-10`**: `-0.00320` CE vs Off (`100%` win, `0%` clip, steps `901..1000`) |
| **`bc10e_1.7b_L3_perstep_ckpt1000/`** | Qwen3-1.7B | `per_step` (`56L`) | **`+819` (`530×` smaller)** | **`99.59%` Official decode speed** (`8.788 ms/step`, 1-kernel Triton) |

ModelScope also hosts `archives/benchmarks_canonical_6.tar.gz` (all 6 canonical benchmark JSONLs including `GPQA-Diamond.jsonl`) and `archives/training_curves_archive.tar.gz` (sanitized per-step training curves for all 20 runs). All 4 README figures regenerate directly from `results/*.json` via `python figures/generate_paper_figures.py` ([figures/generate_paper_figures.py](figures/generate_paper_figures.py)).

---

## Acknowledgements & License

- Built on top of [LoopRes](https://github.com/NUS-HPC-AI-Lab/LoopRes) and [Mini-SGLang](https://github.com/sgl-project/mini-sglang) (see `minisgl/LICENSE`, MIT License).
- Original ButterflyRes (`BC-8.2`, `BC-9.0`), `CleanButterflyRes` (`BC-10`), Self-Live (`share_last`), and fused Triton kernels are released under the **Apache-2.0 License** ([LICENSE](LICENSE)).
