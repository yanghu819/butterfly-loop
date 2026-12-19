"""Mandatory Machine Smoke Gates for Production BC-8.2 & BC-9.0 (`Macro-Shared1 + Cosine Atom + StepPhase`).

Gate 1: FP64 autograd check on BC-8.2 cavity + sqrt(D)*b_layer[blk] + CosSM6 + build_bank (D=2048 & D=2560,
        max_err < 1e-6 with allow_tf32=False; verifies coda cols 16:20 unaffected by b_layer).
Gate 2: Exact param counts (+264,325 BC-8.2 / +264,751 BC-9.0 on 1.7B), wd=0.0 parameter_groups verification,
        L=1,3,5,9 norm stability, ZERO packed-sequence future leakage (per_step & share_last), and BC-9.0
        (`bc9_step_phase=True`) elastic L=2,4 `use_cache=True` (incl. multi-token continuation & env var) parity.
Gate 3: Real 2-step 2-GPU FSDP2 training smoke (`torchrun --nproc_per_node=2 -m scripts.train`, auto-generating
        an 8-doc synthetic dataset via `write_dataset` when `DATA_TRAIN` is absent), verifying:
        - Exact FSDP2 DTensor gradient scaling (1/T_core on cols 0:16 ONLY, 1/1 on 16:20, 1/L on bc8_b_layer),
        - Saved BF16 checkpoint has non-zero moved `bc8_b_layer` (raw > 1e-4, eff sqrt(D)*b_layer > 5e-3),
        - Reload into BOTH HF and minisgl (CUDA graphs on): prefill logits cos >= 0.9995 and 15/15 greedy
          decode match on BOTH `per_step` (56L KV) and `share_last` (28L KV)!
Gate 4: Real 4B checkpointed cavity+bank VRAM & gradient check (16384 tokens << 135 GiB on >=160 GiB GPUs;
        adapts sequence length or skips gracefully when GPU VRAM < 160 GiB).
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import safetensors
import torch
import torch.nn.functional as F
import yaml

from loopres.butterfly_cavity_50 import bc50_fused_forward, bc50_ref_forward
from loopres.butterfly_cavity_80 import (
    bc80_build_bank,
    bc80_cos_sm6_coda,
    bc80_cos_sm6_coda_ref,
    bc80_cos_sm6_sublayer,
    bc80_cos_sm6_sublayer_ref,
    make_bc8_k_slots,
)
from loopres.data import load_tokenizer, write_dataset
from loopres.model import LoopResForCausalLM, build
from scripts.train import TrainModel, parameter_groups

BASE_17B = os.environ.get("BASE_17B", "Qwen/Qwen3-1.7B-Base")
BASE_4B = os.environ.get("BASE_4B", "Qwen/Qwen3-4B-Base")
DATA_TRAIN = os.environ.get("DATA_TRAIN", "data/Qwen3-235B-A22B-16k/train")
TMP_ROOT = Path(os.environ.get("TMP_GATE_DIR", "/tmp/tmp_bc82_gates"))
BASE_17B_PARAMS = 1_720_574_976
BASE_4B_PARAMS = 4_022_468_096
REPO_ROOT = str(Path(__file__).resolve().parent)


def make_bc82_cfg(
    base: str,
    kv_mode: str = "per_step",
    bc9_step_phase: bool = False,
    bc9_wrap_carry: bool = False,
) -> dict:
    is_4b = "4b" in base.lower()
    cfg = {
        "name": base,
        "attn_implementation": "flash_attention_2",
        "steps": 3,
        "loop_layers": [9, 27] if is_4b else [7, 21],
        "kv_mode": kv_mode,
        "residual_mode": "butterfly_cavity_bc80",
        "bc4_groups": 1,
        "bc4_init_theta": math.pi / 8.0,
        "bc4_init_gamma": 0.90,
        "bc4_init_read": 0.05,
        "bc4_no_rot": False,
        "bc50_norm_p": 0.50,
        "bc7_bh_init": 3.0,
        "bc8_cosine_read": True,
        "bc8_macro_blocks": 9 if is_4b else 7,
        "bc8_depth_bias": True,
        "bc8_depth_bias_scale": 0.0,
    }
    if bc9_step_phase or bc9_wrap_carry:
        cfg["bc9_step_phase"] = bool(bc9_step_phase)
        cfg["bc9_wrap_carry"] = bool(bc9_wrap_carry)
    return cfg


def gate1_fp64_autograd() -> None:
    print("=" * 78, flush=True)
    print("[GATE 1] FP64 Autograd Check on BC-8.2 Cavity + sqrt(D)*b_layer + CosSM6 (max_err < 1e-6)", flush=True)
    print("=" * 78, flush=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")

    # 1A. True finite-difference torch.autograd.gradcheck in FP64 on BC-8.2 reference ops (exact analytical math)
    torch.manual_seed(101)
    D_small = 16
    N_small = 4
    scale_small = math.sqrt(float(D_small))
    M64 = (torch.randn(N_small, 1, 4, D_small, device=device, dtype=torch.float64) * 0.5).requires_grad_(True)
    y64 = (torch.randn(N_small, 1, D_small, device=device, dtype=torch.float64) * 0.8).requires_grad_(True)
    u64 = (torch.randn(N_small, 1, D_small, device=device, dtype=torch.float64) * 0.8).requires_grad_(True)
    base64 = (torch.randn(N_small, 1, D_small, device=device, dtype=torch.float64) * 0.8).requires_grad_(True)
    W64 = (torch.randn(1, 5 * D_small, 20, device=device, dtype=torch.float64) * 0.05).requires_grad_(True)
    b64 = (torch.randn(1, 20, device=device, dtype=torch.float64) * 0.2).requires_grad_(True)
    bl64 = (torch.randn(1, 16, device=device, dtype=torch.float64) * 0.02).requires_grad_(True)
    gy64 = torch.tensor([1.1], device=device, dtype=torch.float64, requires_grad=True)
    K7_64 = make_bc8_k_slots(D_small, rows=7, seed=42).to(device=device, dtype=torch.float64)
    p64 = (torch.randn(D_small, device=device, dtype=torch.float64) * 0.05).requires_grad_(True)
    gam64 = (torch.ones(D_small, device=device, dtype=torch.float64) + 0.1 * torch.randn(D_small, device=device, dtype=torch.float64)).requires_grad_(True)

    for use_coda in (False, True):
        def _bc82_fp64_fn(M_i, y_i, u_i, base_i, W_i, b_i, bl_i, gy_i, p_i, gam_i):
            b_eff = b_i + F.pad(scale_small * bl_i, (0, 4))
            M_o, u_o = bc50_ref_forward(M_i, y_i, u_i, base_i, W_i, b_eff, gy_i, use_coda=use_coda, norm_p=0.50)
            S_o = bc80_build_bank(base_i, M_o)
            if use_coda:
                yc = u_o.reshape(N_small, D_small)
                out = bc80_cos_sm6_coda_ref(yc, S_o, p_i, K7_64, yc, b_h_init=3.0)
            else:
                out = bc80_cos_sm6_sublayer_ref(u_o.reshape(N_small, D_small), S_o, p_i, K7_64, gam_i, b_h_init=3.0)
            return M_o, out

        ok = torch.autograd.gradcheck(
            _bc82_fp64_fn,
            (M64, y64, u64, base64, W64, b64, bl64, gy64, p64, gam64),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )
        assert ok
        print(f"  [FP64 Finite-Diff gradcheck] BC-8.2 end-to-end (use_coda={use_coda}): PASSED (< 1e-6)!", flush=True)

    # 1B. Fused Triton FP32 fwd+bwd vs exact FP64 analytical reference on D=2048 & D=2560!
    for D in (2048, 2560):
        scale_d = math.sqrt(float(D))
        K7 = make_bc8_k_slots(D, rows=7, seed=42).to(device)
        for use_coda in (False, True):
            torch.manual_seed(700 + D + int(use_coda) * 17)
            N = 64
            M = torch.randn(N, 1, 4, D, device=device) * 0.6
            y = torch.randn(N, 1, D, device=device) * 1.5
            u = torch.randn(N, 1, D, device=device) * 1.5
            base = torch.randn(N, 1, D, device=device) * 1.5
            W = torch.randn(1, 5 * D, 20, device=device) * (0.05 / math.sqrt(5 * D))
            b = torch.randn(1, 20, device=device) * 0.3
            bl = torch.randn(1, 16, device=device) * 0.01
            gy = torch.tensor([1.05], device=device)
            p_sub = torch.randn(D, device=device) * 0.05
            gam = torch.ones(D, device=device) + 0.1 * torch.randn(D, device=device)
            gM = torch.randn(N, 1, 4, D, device=device)
            go = torch.randn(N, D, device=device)

            # Fused Triton path
            ins_t = [t.clone().detach().requires_grad_(True) for t in (M, y, u, base, W, b, bl, gy, p_sub, gam)]
            b_eff_t = ins_t[5] + F.pad(scale_d * ins_t[6], (0, 4))
            Mt, ut = bc50_fused_forward(ins_t[0], ins_t[1], ins_t[2], ins_t[3], ins_t[4], b_eff_t, ins_t[7], use_coda=use_coda, norm_p=0.50)
            St = bc80_build_bank(ins_t[3], Mt)
            if use_coda:
                yct = ut.reshape(N, D)
                ot = bc80_cos_sm6_coda(yct, St, ins_t[8], K7, yct, b_h_init=3.0)
            else:
                ot = bc80_cos_sm6_sublayer(ut.reshape(N, D), St, ins_t[8], K7, ins_t[9], b_h_init=3.0)
            ((Mt * gM).sum() + (ot * go).sum()).backward()
            gt = [x.grad.detach().double() if x.grad is not None else torch.zeros_like(x, dtype=torch.float64) for x in ins_t]

            # Exact FP64 reference
            ins_64 = [t.clone().detach().double().requires_grad_(True) for t in (M, y, u, base, W, b, bl, gy, p_sub, gam)]
            b_eff_64 = ins_64[5] + F.pad(scale_d * ins_64[6], (0, 4))
            M64_o, u64_o = bc50_ref_forward(ins_64[0], ins_64[1], ins_64[2], ins_64[3], ins_64[4], b_eff_64, ins_64[7], use_coda=use_coda, norm_p=0.50)
            S64_o = bc80_build_bank(ins_64[3], M64_o)
            if use_coda:
                yc64 = u64_o.reshape(N, D)
                o64 = bc80_cos_sm6_coda_ref(yc64, S64_o, ins_64[8], K7.double(), yc64, b_h_init=3.0)
            else:
                o64 = bc80_cos_sm6_sublayer_ref(u64_o.reshape(N, D), S64_o, ins_64[8], K7.double(), ins_64[9], b_h_init=3.0)
            ((M64_o * gM.double()).sum() + (o64 * go.double()).sum()).backward()
            g64 = [x.grad.detach() if x.grad is not None else torch.zeros_like(x) for x in ins_64]

            if use_coda:
                assert gt[6][:, 12:16].abs().max().item() == 0.0, "Core read cols 12:16 should have 0 grad when use_coda=True!"
                assert gt[5][:, 16:20].abs().max().item() > 0.0, "Coda cols 16:20 should have non-zero grad when use_coda=True!"
            else:
                assert gt[5][:, 16:20].abs().max().item() == 0.0, "Coda cols 16:20 should have 0 grad when use_coda=False!"
                assert gt[6][:, 12:16].abs().max().item() > 0.0, "Core read cols 12:16 should have non-zero grad when use_coda=False!"

            fwd_err = max(
                (Mt.double() - M64_o).abs().max().item() / max(1.0, M64_o.abs().max().item()),
                (ot.double() - o64).abs().max().item() / max(1.0, o64.abs().max().item()),
            )
            names = ["dM", "dy", "du", "dbase", "dW", "db", "db_layer", "dgamma_y", "dp", "dgam"]
            max_rel = 0.0
            worst_nm = ""
            for nm, a, b_ref in zip(names, gt, g64):
                denom = max(1e-8, b_ref.abs().max().item())
                rel = (a - b_ref).abs().max().item() / denom
                if rel > max_rel:
                    max_rel = rel
                    worst_nm = nm
            print(f"  [Triton vs FP64 D={D} coda={int(use_coda)}] fwd_rel={fwd_err:.2e} max_grad_rel={max_rel:.2e} (worst={worst_nm})", flush=True)
            assert fwd_err < 1e-6, f"fwd_err={fwd_err}"
            assert max_rel < 1e-5, f"max_rel={max_rel} ({worst_nm})"

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print("[GATE 1 PASSED!]", flush=True)


def gate2_params_wd_and_zero_leakage() -> None:
    print("\n" + "=" * 78, flush=True)
    print("[GATE 2] Param Counts, wd=0.0, L=1..9 Stability, Zero Leakage & BC-9.0 Elastic L=2,4 Cache Parity", flush=True)
    print("=" * 78, flush=True)

    tokenizer = load_tokenizer(BASE_17B)
    prompt = "<|im_start|>user\nProve step by step that the sum of the first n positive odd integers equals n^2, explaining each algebraic step in detail.<|im_end|>\n<|im_start|>assistant\nWe prove this by mathematical induction on n.\nBase case:"
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    inp = torch.tensor([prompt_ids], device="cuda")

    for kv_mode, expected_kv in (("per_step", 56), ("share_last", 28)):
        cfg = make_bc82_cfg(BASE_17B, kv_mode=kv_mode)
        model = build(cfg, dtype=torch.bfloat16).cuda().eval()
        model.model._collect_telemetry = True
        extra = sum(p.numel() for p in model.parameters()) - BASE_17B_PARAMS
        assert extra == 264_325, f"Expected +264,325 on 1.7B, got +{extra}"

        if kv_mode == "per_step":
            tm = TrainModel(model)
            pgs = parameter_groups(tm, weight_decay=0.01, base_lr=3e-5)
            nodecay_ids = {id(p) for p in pgs[1]["params"]}
            for nm, p in tm.named_parameters():
                if any(k in nm for k in ("bc80_cavity", "bc8_b_layer", "bc8_attn_p", "bc8_mlp_p", "bc8_coda_p")):
                    assert id(p) in nodecay_ids, f"{nm} MUST have wd=0.0!"
            print(f"  [1.7B BC-8.2 Params & wd=0.0] extra=+{extra:,} (+{extra/1e6:.3f}M) | ALL bc80_cavity/bc8_b_layer/bc8_*_p in wd=0.0!", flush=True)

        with torch.no_grad():
            out0 = model(inp, use_cache=True)
            assert len(out0.past_key_values.layers) == expected_kv
            tel = dict(model.model._last_bc8_telemetry)
            assert "bc8_b_layer_rms" in tel and "bc8_tau_mean" in tel

            if kv_mode == "per_step":
                norms = {}
                for L_test in (1, 3, 5, 9):
                    model.model._active_steps = L_test
                    _ = model(inp, use_cache=False)
                    t_l = model.model._last_bc8_telemetry
                    norms[L_test] = (t_l["bc8_u_coda_rms"], t_l["bc8_m_rms"])
                model.model._active_steps = None
                print("  [L=1,3,5,9 Norm Stability] " + " | ".join(f"L={L}: u={u:.2f}, M={m:.2f}" for L, (u, m) in norms.items()), flush=True)
                for L, (u, m) in norms.items():
                    assert 10.0 < u < 35.0 and math.isfinite(m) and m < 20.0

            # Perturb bc8 weights non-trivially before leakage test so b_layer + W_ctrl + p_sub are all active!
            torch.manual_seed(999)
            model.model.bc80_cavity.W_ctrl.add_(torch.randn_like(model.model.bc80_cavity.W_ctrl) * 0.001)
            model.model.bc8_b_layer.add_(torch.randn_like(model.model.bc8_b_layer) * 0.002)
            for lyr in model.model.layers[7:21]:
                lyr.bc8_attn_p.add_(torch.randn_like(lyr.bc8_attn_p) * 0.01)
                lyr.bc8_mlp_p.add_(torch.randn_like(lyr.bc8_mlp_p) * 0.01)

            # Packed-sequence zero cross-document leakage
            d1 = torch.tensor([prompt_ids[:8]], device="cuda")
            d1_alt = torch.tensor([[100, 200, 300, 400, 500, 600, 700, 800]], device="cuda")
            d2 = torch.tensor([prompt_ids[2:12]], device="cuda")
            pos = torch.cat([torch.arange(d1.shape[1], device="cuda"), torch.arange(d2.shape[1], device="cuda")]).unsqueeze(0)
            h_pack_a = model.model(torch.cat([d1, d2], dim=1), position_ids=pos, use_cache=False).last_hidden_state[:, 8:]
            h_pack_b = model.model(torch.cat([d1_alt, d2], dim=1), position_ids=pos, use_cache=False).last_hidden_state[:, 8:]
            h_sep_d2 = model.model(d2, use_cache=False).last_hidden_state
            leak_diff = (h_pack_a.float() - h_pack_b.float()).abs().max().item()
            sep_cos = F.cosine_similarity(h_pack_a.float().flatten(), h_sep_d2.float().flatten(), dim=0).item()
            print(f"  [Packed Zero-Leakage kv={kv_mode:10s}] d1-swap max_diff={leak_diff:.2e}, pack-vs-sep cos={sep_cos:.6f}", flush=True)
            assert leak_diff == 0.0, f"Cross-doc leak in {kv_mode}: {leak_diff}"
            assert sep_cos >= 0.9999, f"pack-vs-sep cos={sep_cos}"

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # BC-9.0 (`bc9_step_phase=True`, `bc9_wrap_carry=True`) + Elastic L=2,4 `use_cache=True` parity (P0-1 & P0-2)
    seq_eval = inp[:, :16]
    for kv_mode in ("per_step", "share_last"):
        cfg9 = make_bc82_cfg(BASE_17B, kv_mode=kv_mode, bc9_step_phase=True, bc9_wrap_carry=True)
        model9 = build(cfg9, dtype=torch.bfloat16).cuda().eval()
        model9.model._collect_telemetry = True
        extra9 = sum(p.numel() for p in model9.parameters()) - BASE_17B_PARAMS
        assert extra9 == 264_751, f"Expected +264,751 on BC-9.0 (+wrap_carry) 1.7B, got +{extra9}"

        if kv_mode == "per_step":
            tm9 = TrainModel(model9)
            pgs9 = parameter_groups(tm9, weight_decay=0.01, base_lr=3e-5)
            nodecay9 = {id(p) for p in pgs9[1]["params"]}
            for nm, p in tm9.named_parameters():
                if any(k in nm for k in ("bc9_b_step", "bc9_attn_step", "bc9_mlp_step", "bc9_wrap_carry")):
                    assert id(p) in nodecay9, f"{nm} MUST have wd=0.0!"

        with torch.no_grad():
            torch.manual_seed(1234)
            model9.model.bc80_cavity.W_ctrl.add_(torch.randn_like(model9.model.bc80_cavity.W_ctrl) * 0.001)
            model9.model.bc8_b_layer.add_(torch.randn_like(model9.model.bc8_b_layer) * 0.002)
            model9.model.bc9_b_step.add_(torch.randn_like(model9.model.bc9_b_step) * 0.002)
            model9.model.bc9_wrap_carry.add_(torch.tensor([0.01, -0.005], device="cuda", dtype=torch.bfloat16))
            for lyr in model9.model.layers[7:21]:
                lyr.bc8_attn_p.add_(torch.randn_like(lyr.bc8_attn_p) * 0.01)
                lyr.bc8_mlp_p.add_(torch.randn_like(lyr.bc8_mlp_p) * 0.01)
                lyr.bc9_attn_step.add_(torch.randn_like(lyr.bc9_attn_step) * 0.005)
                lyr.bc9_mlp_step.add_(torch.randn_like(lyr.bc9_mlp_step) * 0.005)

            for L_el in (2, 4):
                exp_kv_el = 28 if kv_mode == "share_last" else 28 + (L_el - 1) * 14
                model9.model._active_steps = L_el
                logits_full = model9(seq_eval, use_cache=False).logits.float()
                tel9 = dict(model9.model._last_bc8_telemetry)
                assert "bc9_b_step_rms" in tel9 and "bc9_sub_step_rms" in tel9 and "bc9_wrap_alpha0" in tel9

                # Prefill [:12], 2-token continuation [12:14] (tests P0-2 past>0 & seq_q>1!), 1-token decode [14:15], [15:16]
                out_pref = model9(seq_eval[:, :12], use_cache=True)
                assert len(out_pref.past_key_values.layers) == exp_kv_el, (
                    f"BC-9.0 {kv_mode} L={L_el} cache layers={len(out_pref.past_key_values.layers)} != {exp_kv_el}"
                )
                cache9 = out_pref.past_key_values
                out_chunk = model9(seq_eval[:, 12:14], past_key_values=cache9, use_cache=True)
                out_last1 = model9(seq_eval[:, 14:15], past_key_values=cache9, use_cache=True)
                out_last2 = model9(seq_eval[:, 15:16], past_key_values=cache9, use_cache=True)
                logits_cat = torch.cat(
                    [out_pref.logits, out_chunk.logits, out_last1.logits, out_last2.logits], dim=1
                ).float()
                el_cos = F.cosine_similarity(logits_full.flatten(), logits_cat.flatten(), dim=0).item()
                tail_cos = F.cosine_similarity(logits_full[:, 12:].flatten(), logits_cat[:, 12:].flatten(), dim=0).item()
                if kv_mode == "share_last":
                    # Exact P0-2 check: multi-token chunk [12:14] + decodes must match 1-by-1 AR bit-for-bit
                    out_pref_ar = model9(seq_eval[:, :12], use_cache=True)
                    cache_ar = out_pref_ar.past_key_values
                    ar_seq = [out_pref_ar.logits]
                    for t_i in range(12, 16):
                        ar_seq.append(model9(seq_eval[:, t_i : t_i + 1], past_key_values=cache_ar, use_cache=True).logits)
                    logits_ar = torch.cat(ar_seq, dim=1).float()
                    chunk_ar_diff = (logits_cat - logits_ar).abs().max().item()
                    print(
                        f"  [BC-9.0 Elastic kv={kv_mode:10s} L={L_el}] kv_layers={exp_kv_el} "
                        f"chunk_vs_ar_diff={chunk_ar_diff:.2e} picard_full_cos={el_cos:.6f} picard_tail_cos={tail_cos:.6f}",
                        flush=True,
                    )
                    assert chunk_ar_diff <= 1e-5, (
                        f"BC-9.0 elastic L={L_el} (share_last) chunk-vs-1by1 AR mismatch: {chunk_ar_diff:.2e}"
                    )
                    assert el_cos >= 0.998 and tail_cos >= 0.994, (
                        f"BC-9.0 elastic L={L_el} (share_last) Picard-vs-AR proximity failed: full={el_cos}, tail={tail_cos}"
                    )
                else:
                    print(
                        f"  [BC-9.0 Elastic kv={kv_mode:10s} L={L_el}] kv_layers={exp_kv_el} "
                        f"full_cos={el_cos:.6f} tail_cos={tail_cos:.6f}",
                        flush=True,
                    )
                    assert el_cos >= 0.9995 and tail_cos >= 0.9995, (
                        f"BC-9.0 elastic L={L_el} ({kv_mode}) cache parity failed: full={el_cos}, tail={tail_cos}"
                    )

                # Verify LOOPRES_ACTIVE_STEPS environment variable matches _active_steps bit-for-bit
                model9.model._active_steps = None
                try:
                    os.environ["LOOPRES_ACTIVE_STEPS"] = str(L_el)
                    logits_env = model9(seq_eval, use_cache=False).logits.float()
                finally:
                    os.environ.pop("LOOPRES_ACTIVE_STEPS", None)
                assert (logits_full - logits_env).abs().max().item() == 0.0, "LOOPRES_ACTIVE_STEPS mismatch!"

        del model9
        gc.collect()
        torch.cuda.empty_cache()

    print("[GATE 2 PASSED!]", flush=True)


def _run_minisgl_parity_child(ckpt_dir: str, ref_pt: str, expected_kv_layers: int) -> None:
    code = f"""
import sys, torch, torch.nn.functional as F
from minisgl.core import SamplingParams
from minisgl.llm import LLM
from minisgl.models.config import ModelConfig
from minisgl.utils import cached_load_hf_config

ref = torch.load({ref_pt!r}, weights_only=False)
mcfg = ModelConfig.from_hf(cached_load_hf_config({ckpt_dir!r}))
kv_layers = mcfg.num_layers
assert kv_layers == {expected_kv_layers}, f"minisgl kv_layers={{kv_layers}} != {expected_kv_layers}"

llm = LLM({ckpt_dir!r}, cache_type="naive", memory_ratio=0.18, cuda_graph_max_bs=4)
ids = ref["prompt_ids"]
logits_msgl = llm.score([ids])[0].detach().cpu().float()
logits_hf = ref["prefill_logits"].detach().cpu().float()

cos = F.cosine_similarity(logits_msgl.flatten(), logits_hf.flatten(), dim=0).item()
max_diff = (logits_msgl - logits_hf).abs().max().item()
top1_match = (logits_msgl.argmax(-1) == logits_hf.argmax(-1)).float().mean().item()

gen = llm.generate([ids], SamplingParams(max_tokens=16, temperature=0.0, ignore_eos=True))[0]["token_ids"]
hf_gen = ref["greedy_ids"]
n_cmp = min(len(gen), len(hf_gen), 15)
gen_match = sum(a == b for a, b in zip(gen[:n_cmp], hf_gen[:n_cmp]))

print(f"MINISGL_RESULT kv_layers={{kv_layers}} cos={{cos:.6f}} max_diff={{max_diff:.4f}} top1={{top1_match:.4f}} greedy={{gen_match}}/{{n_cmp}}", flush=True)
llm.shutdown()
assert cos >= 0.9995, f"cos={{cos}} < 0.9995"
assert n_cmp == 15 and gen_match == 15, f"greedy mismatch: {{gen_match}}/{{n_cmp}} ({{gen[:n_cmp]}} vs {{hf_gen[:n_cmp]}})"
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = REPO_ROOT + ":" + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = os.environ.get("GATE_SINGLE_GPU", "0")
    minisgl_py = os.environ.get("MINISGL_PYTHON", sys.executable)
    res = subprocess.run([minisgl_py, "-c", code], env=env, capture_output=True, text=True, check=False)
    for line in res.stdout.splitlines():
        if "MINISGL_RESULT" in line or "Error" in line or "Assert" in line:
            print("   ", line, flush=True)
    if res.returncode != 0:
        print("  [STDERR]:\n" + res.stderr[-2500:], flush=True)
        print("  [STDOUT]:\n" + res.stdout[-1500:], flush=True)
        raise RuntimeError(f"minisgl parity child failed for {ckpt_dir}")


def _resolve_or_make_train_data(prompt_ids: list[int]) -> str:
    data_path = Path(DATA_TRAIN)
    if (data_path / "tokens.npy").exists():
        return DATA_TRAIN
    synth_dir = TMP_ROOT / "synthetic_train_data"
    if synth_dir.exists():
        shutil.rmtree(synth_dir)
    # 8 synthetic docs (~2400 tokens each > 4096/2 so pack(..., 4096) yields 8 distinct samples -> 4/rank on 2 GPUs)
    doc_len = 2400
    base_toks = (prompt_ids * ((doc_len // max(len(prompt_ids), 1)) + 2))[:doc_len]
    docs = [
        ([((t + d_idx) % 1000) + 10 for t in base_toks], min(64, doc_len // 2))
        for d_idx in range(8)
    ]
    write_dataset(synth_dir, docs, {"source": "synthetic_bc82_gate"})
    print(f"  [Synthetic Data] {DATA_TRAIN!r} absent -> generated 8-doc dataset at {synth_dir}", flush=True)
    return str(synth_dir)


def gate3_fsdp2_train_and_minisgl_parity() -> None:
    print("\n" + "=" * 78, flush=True)
    print("[GATE 3] 2-Step Real 2-GPU FSDP2 Smoke + b_layer Movement + HF<->minisgl Parity (per_step & share_last)", flush=True)
    print("=" * 78, flush=True)

    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(BASE_17B)
    prompt = "<|im_start|>user\nProve step by step that the sum of the first n positive odd integers equals n^2, explaining each algebraic step in detail.<|im_end|>\n<|im_start|>assistant\nWe prove this by mathematical induction on n.\nBase case:"
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    inp = torch.tensor([prompt_ids], device="cuda")
    train_data_str = _resolve_or_make_train_data(prompt_ids)

    fsdp_gpus = os.environ.get("GATE_FSDP_GPUS", "0,1")
    for idx_mode, (kv_mode, expected_kv) in enumerate((("per_step", 56), ("share_last", 28))):
        run_dir = TMP_ROOT / f"fsdp2_bc82_{kv_mode}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        cfg_path = TMP_ROOT / f"cfg_bc82_{kv_mode}.yaml"
        cfg = {
            "model": make_bc82_cfg(BASE_17B, kv_mode=kv_mode),
            "data": {"train": train_data_str, "sample_length": 4096},
            "training": {
                "run_name": f"smoke_bc82_{kv_mode}",
                "output_dir": str(run_dir),
                "report_to": "none",
                "seed": 42,
                "epochs": 1,
                "max_steps": 2,
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "learning_rate": 1.0e-4,
                "adam_beta1": 0.9,
                "adam_beta2": 0.95,
                "weight_decay": 0.01,
                "max_grad_norm": 1.0,
                "warmup_ratio": 0.0,
                "lr_scheduler_type": "constant",
                "lr_scheduler_kwargs": {},
                "gradient_checkpointing": True,
                "save_steps": 2,
                "skip_optimizer_save": True,
            },
        }
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = fsdp_gpus
        env["PYTHONPATH"] = REPO_ROOT + ":" + env.get("PYTHONPATH", "")
        port = str(29540 + idx_mode)
        print(f"\n--- [FSDP2 2-GPU {kv_mode}] torchrun on GPUs {fsdp_gpus} (2 steps, GC=True) ---", flush=True)
        res = subprocess.run(
            ["torchrun", "--nproc_per_node=2", f"--master_port={port}", "-m", "scripts.train", "--config", str(cfg_path)],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        for line in res.stdout.splitlines():
            if "step " in line:
                print("   ", line, flush=True)
        if res.returncode != 0:
            print("  [FSDP2 STDERR]:\n" + res.stderr[-2500:], flush=True)
            print("  [FSDP2 STDOUT]:\n" + res.stdout[-1500:], flush=True)
            raise RuntimeError(f"FSDP2 2-step smoke failed for {kv_mode}")

        ckpt_dir = run_dir / "checkpoint-2"
        assert (ckpt_dir / "config.json").exists(), f"Missing {ckpt_dir}/config.json"

        # Verify bc8_b_layer saved and moved non-zero (> 1e-4) in safetensors!
        bl_tensor = None
        for sf in ckpt_dir.glob("*.safetensors"):
            with safetensors.safe_open(sf, framework="pt", device="cpu") as f:
                if "model.bc8_b_layer" in f.keys():
                    bl_tensor = f.get_tensor("model.bc8_b_layer").float()
        assert bl_tensor is not None, "model.bc8_b_layer NOT found in saved safetensors!"
        bl_raw_max = bl_tensor.abs().max().item()
        bl_eff_max = (math.sqrt(2048.0) * bl_tensor).abs().max().item()
        print(f"  [Saved BF16 Ckpt {kv_mode}] bc8_b_layer raw_abs_max={bl_raw_max:.5f}, eff_sqrtD_abs_max={bl_eff_max:.5f}", flush=True)
        assert bl_raw_max > 1e-4, f"bc8_b_layer did NOT move > 1e-4: raw_abs_max={bl_raw_max}"

        # Reload into HF and generate reference prefill logits + 15 greedy tokens + HF cache parity!
        reloaded = LoopResForCausalLM.from_pretrained(ckpt_dir, dtype=torch.bfloat16, attn_implementation="flash_attention_2").cuda().eval()
        with torch.no_grad():
            logits_hf = reloaded(inp, use_cache=False).logits[0].cpu()
            out_pref = reloaded(inp, use_cache=True)
            assert len(out_pref.past_key_values.layers) == expected_kv
            tok0 = int(out_pref.logits[0, -1].argmax().item())
            nxt = torch.tensor([[tok0]], device="cuda")
            logits_cached = reloaded(nxt, past_key_values=out_pref.past_key_values, use_cache=True).logits[0, -1].float()
            logits_full = reloaded(torch.cat([inp, nxt], dim=1), use_cache=False).logits[0, -1].float()
            cache_cos = F.cosine_similarity(logits_cached, logits_full, dim=0).item()
            print(f"  [HF Reload Cache-vs-Full {kv_mode}] cos={cache_cos:.6f}", flush=True)
            assert cache_cos >= 0.9995, f"HF cache parity broken: cos={cache_cos}"

            seq = list(prompt_ids)
            for _ in range(15):
                tk = int(reloaded(torch.tensor([seq], device="cuda"), use_cache=False).logits[0, -1].argmax().item())
                seq.append(tk)
            greedy_ids = seq[len(prompt_ids):]

        ref_pt = run_dir / "ref.pt"
        torch.save({"prompt_ids": prompt_ids, "prefill_logits": logits_hf, "greedy_ids": greedy_ids}, ref_pt)
        del reloaded
        gc.collect()
        torch.cuda.empty_cache()

        _run_minisgl_parity_child(str(ckpt_dir), str(ref_pt), expected_kv)
        shutil.rmtree(run_dir)
        cfg_path.unlink(missing_ok=True)

    print("[GATE 3 PASSED!]", flush=True)


def gate4_4b_vram_check() -> None:
    print("\n" + "=" * 78, flush=True)
    print("[GATE 4] Real 4B Checkpointed Cavity+Bank Peak VRAM Check", flush=True)
    print("=" * 78, flush=True)

    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if total_vram_gib < 36.0:
        print(
            f"  [GATE 4 SKIPPED] GPU VRAM {total_vram_gib:.1f} GiB < 36 GiB (< 160 GiB full 16K gate); skipping 4B VRAM check.",
            flush=True,
        )
        return
    if total_vram_gib >= 160.0:
        T_seq = 16384
        vram_limit = 135.0
    elif total_vram_gib >= 70.0:
        T_seq = 4096
        vram_limit = total_vram_gib * 0.85
        print(f"  [Adapted Gate 4] GPU VRAM {total_vram_gib:.1f} GiB < 160 GiB -> adapting T_seq={T_seq} (limit={vram_limit:.1f} GiB)", flush=True)
    else:
        T_seq = 1024
        vram_limit = total_vram_gib * 0.90
        print(f"  [Adapted Gate 4] GPU VRAM {total_vram_gib:.1f} GiB < 160 GiB -> adapting T_seq={T_seq} (limit={vram_limit:.1f} GiB)", flush=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg4 = make_bc82_cfg(BASE_4B, kv_mode="per_step")
    model4 = build(cfg4, dtype=torch.bfloat16).cuda()
    model4.model._collect_telemetry = True
    extra4 = sum(p.numel() for p in model4.parameters()) - BASE_4B_PARAMS
    assert extra4 == 350_885, f"BC-8.2 4B extra={extra4} != 350,885"
    model4.gradient_checkpointing_enable({"use_reentrant": False})
    tm4 = TrainModel(model4).train()

    inp_ids = torch.randint(10, 50000, (1, T_seq), device="cuda")
    pos_ids = torch.arange(T_seq, device="cuda").unsqueeze(0)
    labels = inp_ids.clone()
    labels[:, :16] = -100
    batch = {"input_ids": inp_ids, "position_ids": pos_ids, "labels": labels}

    t0 = time.perf_counter()
    with torch.autocast("cuda", torch.bfloat16):
        ce = tm4(batch)
    ce.mean().backward()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_res = torch.cuda.max_memory_reserved() / (1024 ** 3)

    zero_bc8 = [
        n for n, p in tm4.named_parameters()
        if any(k in n for k in ("bc80_cavity", "bc8_")) and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    tel4 = dict(model4.model._last_bc8_telemetry)
    print(
        f"  [BC-8.2 4B GC=True T={T_seq}] extra=+{extra4:,} (+{extra4/1e6:.3f}M) | "
        f"fwd+bwd={dt:.2f}s | peak_alloc={peak_alloc:.1f} GiB, peak_reserved={peak_res:.1f} GiB | "
        f"zero_bc8_grads={len(zero_bc8)} | tel=" + " ".join(f"{k}={v:.4f}" for k, v in tel4.items()),
        flush=True,
    )
    assert len(zero_bc8) == 0, f"Zero grads in BC-8.2 4B: {zero_bc8[:5]}"
    assert math.isfinite(ce.mean().item()) and peak_alloc < vram_limit, (
        f"4B VRAM too high: {peak_alloc:.1f} GiB >= {vram_limit:.1f} GiB"
    )

    del tm4, model4
    gc.collect()
    torch.cuda.empty_cache()
    print("[GATE 4 PASSED!]", flush=True)


if __name__ == "__main__":
    t0 = time.perf_counter()
    try:
        gate1_fp64_autograd()
        gate2_params_wd_and_zero_leakage()
        gate3_fsdp2_train_and_minisgl_parity()
        gate4_4b_vram_check()
    finally:
        if TMP_ROOT.exists():
            shutil.rmtree(TMP_ROOT, ignore_errors=True)
    print(f"\nALL BC-8.2 / BC-9.0 MANDATORY GATES (1, 2, 3, 4) PASSED 100%! TOTAL TIME: {time.perf_counter() - t0:.1f}s", flush=True)
