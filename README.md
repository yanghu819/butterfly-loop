# ButterflyRes (`butterfly-loop`)

**Constant-State $\mathrm{SO}(4)$ Butterfly Cavity Replacing Block AttnRes in Looped Transformers (`BC-8.2` & `BC-9.0`)**

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Checkpoints](https://img.shields.io/badge/ModelScope-torushy%2Fbutterfly--loop-624aff.svg)](https://modelscope.cn/models/torushy/butterfly-loop)

---

## Core Idea

Looped Transformers repeat a shared core of $K$ decoder layers $L$ times to scale test-time reasoning depth without adding backbone parameters. Standard **LoopRes** uses **Block AttnRes**, which stores a growing history of inter-block hidden states and step-indexed routing keys across loop steps (`+686,080` extra parameters on Qwen3-4B at $L=3$).

**ButterflyRes (`BC-8.2` / `BC-9.0`)** replaces Block AttnRes with a **constant-state 4-slot contractive $\mathrm{SO}(4)$ Butterfly Cavity** paired with a zero-intrusion **Cosine Atom Sublayer Readout**:

- **Constant 4-Slot Memory ($O(1)$ depth state)**: A single shared $\mathrm{SO}(4)$ Cayley/Givens-butterfly cavity evolves $M \in \mathbb{R}^{4 \times D}$ across macro-blocks and loop steps via bounded damping $\gamma \in (0, 1)$ and orthogonal rotation, preventing norm drift at arbitrary depth $L \in \{1, 3, 5, 9, \dots\}$.
- **$0.51\times$ Extra Parameters**: On Qwen3-4B ($D=2560$, 18 core layers, $L=3$), `BC-8.2` uses **`+350,885`** extra parameters and `BC-9.0` uses **`+351,421`** — **51.1% / 51.2%** of Official LoopRes (`+686,080`). On Qwen3-1.7B, `BC-9.0` uses **`+264,749`** (`61.0%` of Official `+434,176`).
- **Zero Attention QKV Intrusion**: Readout operates strictly at pre-norm sublayer inputs via a 6-way softmax over the current residual, prelude $h_0$, and the 4 cavity slots — leaving attention projections, RoPE, and KV layouts completely untouched.
- **Native Elastic Depth**: Because cavity dynamics and step-phase modulation ($\phi_t = t / (L - 1)$) are continuous functions of depth rather than step-indexed tables, checkpoints run cleanly at arbitrary test-time loop depth $L$.
- **Orthogonal to Self-Live (`share_last` $1\times$ KV)**: Works identically under both official `per_step` KV and constant $1\times$ `share_last` Self-Live KV (`36` KV layers on 4B / `28` on 1.7B for all $L \ge 1$) with exact two-stage prefill and in-place decode overwrite.

| Architecture (`Qwen3-4B-Base`, `loop_layers=[9, 27]`, $L=3$) | Extra Params | Ratio vs Official | Depth State | Native Elastic $L$ | KV Cache (`per_step` / `share_last`) |
| --- | ---: | ---: | --- | :---: | --- |
| **Official LoopRes** (Block AttnRes) | `+686,080` | `1.00×` | Growing block history | Requires key expansion | `72L` / `36L` |
| **ButterflyRes `BC-8.2`** (Macro-Shared1 + Cosine Atom + $\sqrt{D}$ DepthBias) | `+350,885` | **`0.51×`** | Constant 4-slot $\mathrm{SO}(4)$ | Yes | `72L` / `36L` |
| **ButterflyRes `BC-9.0`** (`BC-8.2` + Phase-Dealiased $\theta_0$ + Step-Phase $\phi_t$) | `+351,421` | **`0.51×`** | Constant 4-slot $\mathrm{SO}(4)$ | Yes | `72L` / `36L` |

---

## Headline Verified Results: 4B `BC-8.2` vs Official LoopRes (`ckpt-2000`)

Identical base model (`Qwen3-4B-Base`), identical data order (`seed=42`, `Qwen3-235B-A22B-16k`, global batch 16 $\times$ 16K), identical `per_step` $L=3$ KV, and **paired trajectory-for-trajectory 32K Mini-SGLang evaluation** (`N = 2,774` trajectories across `1,274` unique problems; exact `math_verify` grader with `0` discrepancies on independent audit — see [results/bc82_vs_official_4b_ckpt2000_5math.json](results/bc82_vs_official_4b_ckpt2000_5math.json)).

| Benchmark (32K, `T=0.6, p=0.95, k=20`) | Samples | Official 4B (Official / Strict) | **BC-8.2 4B (Official / Strict)** | **$\Delta$ Strict** | **$\Delta$ Unclosed `</think>`** |
| --- | ---: | :---: | :---: | :---: | :---: |
| **AIME 25** (30 $\times$ 16) | 480 | 25.21 / 21.04 | **32.29 / 27.29** | **+6.25 pp** | **-10.00 pp** |
| **AIME 26** (30 $\times$ 16) | 480 | 24.17 / 20.21 | **28.12 / 25.21** | **+5.00 pp** | **-5.83 pp** |
| **AMC 23** (40 $\times$ 16) | 640 | 64.53 / 56.41 | **69.22 / 63.59** | **+7.19 pp** | **-6.56 pp** |
| **OlympiadBench** (674 $\times$ 1) | 674 | 56.08 / 48.07 | 54.90 / **49.70** | **+1.63 pp** | -0.45 pp |
| **MATH-500** (500 $\times$ 1) | 500 | 82.00 / 75.80 | **85.00 / 81.40** | **+5.60 pp** | **-5.60 pp** |
| **5-Bench Macro Average** | **2,774** | 50.40 / 44.31 | **53.91 / 49.44** | **+5.13 pp** | **-5.69 pp** |

### Statistical Significance & Serving Efficiency (4B Paired Audit, `N = 2,774`)

- **Strict post-`</think>` Macro Pass@1**: **`+5.13 pp`** (paired cluster bootstrap 95% CI `[+3.21, +7.18]`, **`z = +5.07`**, **`p = 4.01e-7`**; matched-trajectory McNemar `360` vs `221`, `z = +5.73`, `p = 1.03e-8`).
- **Official Macro Pass@1**: **`+3.51 pp`** (95% CI `[+1.84, +5.20]`, **`z = +4.10`**, **`p = 4.16e-5`**).
- **Thought Closing & Repetition Loops**: Unclosed `</think>` drops **`-5.37 pp`** pooled (`38.82% -> 33.45%`, McNemar `p = 1.89e-7`), and early `<4K` repetition loops drop by **`-101` trajectories** (`568 -> 467`, McNemar `p = 1.77e-4`).
- **Faster End-to-End Serving**: **`+1.8%` aggregate throughput** (`3,593.7` vs `3,530.9` tok/s on 4 GPUs), **`-25.4%` KV preemptions** (`270` vs `362`), and **`-28.0 min` wall-clock** (`13,977 s` vs `15,660 s`).

*(For reference, full 12K-step 4B **Self-Live `1×KV`** (`36` KV layers, `0` preemptions) reaches `66.69%` Official / `64.48%` Strict Macro Pass@1 — see [results/official_selflive_4b_12k_5math.json](results/official_selflive_4b_12k_5math.json).)*

---

## Mechanistic Insights: From `BC-7.0` to Phase-Dealiased `BC-9.0` & Fused Inference

1. **Honest `BC-7.0` 1.7B Closing-Rate Diagnosis (`2k -> 4k`)**:
   - In our earlier `BC-7.0` 1.7B paired audit ([results/bc70_vs_official_1.7b_ckpt4000_5math.json](results/bc70_vs_official_1.7b_ckpt4000_5math.json)), `BC-7.0` trailed Official in closing rate at `ckpt-2000` (`-3.68 pp`, `p = 2.9e-5`) even though conditional accuracy among closed chains was higher (`+6.30 pp`). By `ckpt-4000`, the closing-rate gap shrank in half to non-significant (`-1.80 pp`, `p = 0.089`) and `BC-7.0` overtook Official (`+0.93 pp` Official / `+0.19 pp` Strict, with `+3.45 pp` conditional accuracy).
   - **Root cause (Phase Aliasing & Step Blindness)**: Initializing cavity rotation at $\theta_0 = \pi/8$ caused the cavity phase to wrap multiple times across $B \cdot L$ blocks, aliasing loop steps $t = 0, 1, 2$ and forcing the model to learn step differentiation slowly through data.
2. **`BC-9.0` Phase-Dealiased Cavity + Continuous Step-Phase Basis**:
   - **Phase-dealiased initialization**: $\theta_0 = \frac{\pi}{2 \cdot B \cdot L}$ (`pi/54` for 4B $B=9, L=3$; `pi/42` for 1.7B $B=7, L=3$), placing the entire $L$-step trajectory inside a single alias-free quarter-turn $[0, \pi/2]$.
   - **Continuous zero-mean quadratic step-phase basis**: $\psi_1(t) = \phi_t - \frac{1}{2}$, $\psi_2(t) = (\phi_t - \frac{1}{2})^2 - \frac{1}{6}$ where $\phi_t = \frac{t}{L - 1} \in [0, 1]$, adding only `+536` parameters on 4B (`+424` on 1.7B) while preserving native elastic depth for arbitrary $L$.
   - **4B `@1000` Training Dynamics**: Against `BC-8.2 4B` on identical batches, `BC-9.0 4B` achieves a paired CE reduction of **`-0.00169` (`t = -31.5`)** (reaching **`-0.00208`, `t = -32.2`** over steps 801–1000) while sharply reducing gradient clipping (`~0.5×–0.65×` clip rate).
3. **P0 + P1 Pre-Folded Fused Mini-SGLang Inference**:
   - At load time (`after_load()`), per-layer readout projections $K_{\text{slots}} p$, step-phase biases, and depth biases are pre-folded once into compact per-step tensors, and cavity transitions execute via fused Triton kernels (`bc50_fused_step_infer_bank`, `bc80_cos_sm6_prefolded`).
   - Result: **12.34 ms/step** decode latency on 4B = **`97.4%` of Official LoopRes 4B speed**, while delivering higher real-world batch throughput (`+1.8%` tok/s) due to shorter, cleaner reasoning chains and `-25.4%` fewer KV preemptions.

---

## Repository Layout

```text
butterfly-loop/
├── loopres/
│   ├── model.py                 # LoopResConfig, LoopResModel, LoopResForCausalLM (AttnRes, Self-Live, BC-5.0/7.0/8.2/9.0)
│   ├── butterfly_cavity_50.py   # Core SO(4) Butterfly Cavity & P0/P1 fused Triton training/inference kernels
│   ├── butterfly_cavity_70.py   # BC-7.0 6-way softmax readout & pre-folded inference kernel
│   ├── butterfly_cavity_80.py   # BC-8.2 / BC-9.0 Cosine Atom readout & pre-folded inference kernel
│   ├── self_live_fa2.py         # Exact strict-past + live-diagonal varlen FlashAttention-2 (1x KV share_last)
│   ├── kernels.py               # Official LoopRes Triton readout kernel
│   └── data.py                  # Packed 16K SFT dataset & collator
├── minisgl/                     # Mini-SGLang inference engine with fused ButterflyRes & Self-Live support
├── scripts/
│   ├── train.py                 # FSDP2 (ZeRO-2) training with exact cavity gradient normalization
│   ├── eval_official_minisgl.py # Multi-GPU DP Mini-SGLang 32K 5-Math evaluator & HF<->minisgl parity gate
│   ├── expand_loop_depth.py     # Step-key depth expansion utility for Block AttnRes checkpoints
│   └── ...                      # Data prep, serving, and benchmark utilities
├── configs/                     # 6 clean reproducible training YAML configs + eval.yaml
├── results/                     # Sanitized, independently verified 5-Math paired audit JSONs
└── verify_bc82_gates.py         # FP64 autograd, zero cross-doc leakage, FSDP2 & minisgl parity smoke suite
```

---

## Quick Start

### 1. Prepare Data & Benchmarks
```bash
python -m scripts.download_data --output data/raw
python -m scripts.prepare_data --source data/raw/Qwen3-235B-A22B --output data/Qwen3-235B-A22B-16k --max-length 16384
python -m scripts.prepare_benchmarks --output data/benchmarks
```

### 2. FSDP2 Training (`BC-8.2` or `BC-9.0`, `per_step` or `share_last 1x KV`)
Edit `<MODEL_DIR>`, `<DATA_DIR>`, and `<OUTPUT_DIR>` in one of the configs in `configs/` (e.g., `configs/bc90_4b_L3_perstep.yaml` or `configs/bc90_4b_L3_sharelast.yaml`), then launch:
```bash
torchrun --nproc_per_node=4 -m scripts.train --config configs/bc90_4b_L3_perstep.yaml
```
Resume from the latest complete checkpoint with `--resume`.

### 3. Verify Numerical & Serving Parity Gate
```bash
# Full FP64 autograd + zero-leakage + 2-GPU FSDP2 + HF<->Mini-SGLang parity suite
BASE_17B=<MODEL_DIR>/Qwen3-1.7B-Base \
BASE_4B=<MODEL_DIR>/Qwen3-4B-Base \
DATA_TRAIN=<DATA_DIR>/Qwen3-235B-A22B-16k/train \
python verify_bc82_gates.py

# Or run standalone HF vs Mini-SGLang parity on any trained checkpoint
python -m scripts.eval_official_minisgl parity_hf --checkpoint <CKPT_DIR> --ref-pt /tmp/parity_ref.pt
python -m scripts.eval_official_minisgl parity_minisgl --checkpoint <CKPT_DIR> --ref-pt /tmp/parity_ref.pt --out-json /tmp/parity_out.json
```

### 4. Official 32K 5-Math Evaluation (`AIME25, AIME26, AMC23, OlympiadBench, MATH-500`)
```bash
LOOPRES_BENCH_DIR=data/benchmarks \
python -m scripts.eval_official_minisgl eval \
  --checkpoint <CKPT_DIR> \
  --output outputs/eval_bc82_4b \
  --gpus 0 1 2 3 \
  --max-new-tokens 32768 \
  --cache-type naive
```

---

## Checkpoints (ModelScope)

Verified BF16 weights and configs (ready for HuggingFace `LoopResForCausalLM` and fused `minisgl`) are hosted publicly on ModelScope:

- **ModelScope Repository**: [https://modelscope.cn/models/torushy/butterfly-loop](https://modelscope.cn/models/torushy/butterfly-loop)
  - `bc82_4b_L3_perstep_ckpt2000/` (`Qwen3-4B`, `per_step`, `+350,885` params) — the verified **`+5.13 pp Strict (5.07σ)`** 4B checkpoint
  - `bc90_1.7b_L3_perstep_ckpt2000/` (`Qwen3-1.7B`, `per_step`, phase-dealiased `BC-9.0`)
  - `bc90_1.7b_L3_sharelast_ckpt2000/` (`Qwen3-1.7B`, `share_last 1×KV`, phase-dealiased `BC-9.0`)

---

## Acknowledgements & License

- Built on top of [LoopRes](https://github.com/NUS-HPC-AI-Lab/LoopRes) and [Mini-SGLang](https://github.com/sgl-project/mini-sglang) (see `minisgl/LICENSE`, MIT License).
- Original ButterflyRes (`BC-5.0`, `BC-7.0`, `BC-8.2`, `BC-9.0`), Self-Live (`share_last`), and fused Triton kernels are released under the **Apache-2.0 License** ([LICENSE](LICENSE)).
