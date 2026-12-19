"""Verification Suite for BC-10 SO(4) Family (10A, 10D, 10E, 10F, 10G, 10H).

- Default (`python verify_bc10_gates.py`): strict CPU-only FP64/FP32 gates (A, B, C, D) with offline Qwen3 fallback.
- `--gpu` (`python verify_bc10_gates.py --gpu`): runs CPU gates (A, B, C, D) PLUS Gate E on CUDA testing
  `_CleanCosRead4Fn` (fwd+bwd), `clean_butterfly_triton_infer.py` (all modes incl. batched `BC-10H` & `W_y_dt`),
  and end-to-end `kv_mode="share_last"` (packed zero-leakage, autocast BF16 bwd, and elastic + multi-token cache parity).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

if "--gpu" not in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn.functional as F
import yaml
from transformers import AutoConfig, Qwen3Config, Qwen3ForCausalLM, get_scheduler

from loopres.butterfly_cavity_50 import bc50_init_bank_infer
from loopres.clean_butterfly_res import (
    CleanButterflyRes,
    _CleanCosRead4Fn,
    bc10_step_phase,
    clean_butterfly_build_bank,
    clean_butterfly_cavity_step,
    clean_butterfly_cavity_step_prefolded,
    clean_butterfly_read,
    clean_butterfly_read_infer,
    clean_butterfly_read_ref,
)
from loopres.clean_butterfly_triton_infer import clean_butterfly_cavity_infer_bank
from loopres.model import LoopResConfig, LoopResForCausalLM
from minisgl.models.config import ModelConfig
from minisgl.models.loop.loopres import CleanButterflyOP, Model as MiniSGLModel
from scripts.train import TrainModel, _bc10_param_kind, parameter_groups

BASE_17B = os.environ.get("BASE_17B", "Qwen/Qwen3-1.7B-Base")
BASE_4B = os.environ.get("BASE_4B", "Qwen/Qwen3-4B-Base")
CFG_DIR = Path(__file__).resolve().parent / "configs"

_OFFLINE_QWEN3_SPECS: dict[str, dict] = {
    "1.7b": dict(
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    ),
    "4b": dict(
        vocab_size=151936,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    ),
}

# (name, yaml, dyn_y, geo_gate, shared_bank, theta_scale, bh_init, coda_bh_init, cav_lr, read_lr, exp_17b, exp_4b, exp_cav_17b, exp_read_17b)
VARIANTS = [
    ("10A", None, False, False, False, 1.0, 4.0, -1.0, 4.0e-4, 4.0e-3, 755, 955, 160, 595),
    ("10D", None, True, False, False, 1.0, 4.0, -1.0, 4.0e-4, 4.0e-3, 33523, 41915, 160, 595),
    ("10E", "bc10e_geo_so4_1.7b_L3_perstep.yaml", False, True, False, 0.25, 3.5, 3.0, 1.2e-3, 1.2e-2, 819, 1019, 224, 595),
    ("10F", None, True, False, False, 0.25, 3.5, 3.0, 1.2e-3, 1.2e-2, 33523, 41915, 160, 595),
    ("10G", None, False, False, False, 0.25, 3.5, 3.0, 1.2e-3, 1.2e-2, 755, 955, 160, 595),
    ("10H", "bc10h_sharedbank_so4_1.7b_L3_perstep.yaml", True, True, True, 0.25, 3.5, 3.0, 1.2e-3, 1.2e-2, 33667, 42059, 304, 595),
]


def _load_qwen3_cfg_or_fallback(base_name: str, spec_key: str) -> Qwen3Config:
    try:
        return AutoConfig.from_pretrained(base_name, local_files_only=True)
    except Exception:
        print(f"  [Offline Fallback] {base_name!r} not cached locally -> using in-memory Qwen3-{spec_key.upper()} config", flush=True)
        return Qwen3Config(**_OFFLINE_QWEN3_SPECS[spec_key])


def _load_loopres_cfg_or_fallback(base_name: str, spec_key: str, **m_opts) -> LoopResConfig:
    try:
        return LoopResConfig.from_pretrained(base_name, local_files_only=True, **m_opts)
    except Exception:
        return LoopResConfig(**_OFFLINE_QWEN3_SPECS[spec_key], **m_opts)


def make_tiny_config(
    dyn_y: bool,
    geo_gate: bool = False,
    shared_bank: bool = False,
    theta_scale: float = 1.0,
    bh_init: float = 4.0,
    coda_bh_init: float = -1.0,
    cav_lr: float = 4.0e-4,
    read_lr: float = 4.0e-3,
    kv_mode: str = "per_step",
    steps: int = 3,
    slots: int = 4,
    unified: bool = False,
) -> LoopResConfig:
    return LoopResConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
        steps=steps,
        loop_layers=(2, 6),
        kv_mode=kv_mode,
        residual_mode="clean_butterfly_res",
        macro_blocks=2,
        clean_butterfly_slots=slots,
        clean_butterfly_unified_read=unified,
        clean_butterfly_dynamic_y=dyn_y,
        clean_butterfly_geo_gate=geo_gate,
        clean_butterfly_shared_bank_gate=shared_bank,
        clean_butterfly_theta_scale=theta_scale,
        clean_butterfly_init_gamma=0.90,
        clean_butterfly_init_read=0.0,
        clean_butterfly_bh_init=bh_init,
        clean_butterfly_coda_bh_init=coda_bh_init,
        clean_butterfly_cavity_lr=cav_lr,
        clean_butterfly_read_lr=read_lr,
    )


def gate_a_param_audit() -> None:
    print("=" * 78, flush=True)
    print("[GATE A] Exact Extra Param & Buffer Audit (1.7B & 4B) + Split LR Groups", flush=True)
    print("=" * 78, flush=True)

    # Guardrail checks: shared_bank_gate requires dynamic_y, and dead slots!=4 / unified_read=True cleanly raise ValueError
    for bad_ctor in (
        lambda: make_tiny_config(False, True, True),
        lambda: make_tiny_config(False, slots=2),
        lambda: make_tiny_config(False, unified=True),
        lambda: CleanButterflyRes(64, 2, dynamic_y=False, shared_bank_gate=True),
        lambda: CleanButterflyRes(64, 2, slots=2),
        lambda: CleanButterflyRes(64, 2, unified_read=True),
        lambda: CleanButterflyOP(64, 2, dynamic_y=False, shared_bank_gate=True),
    ):
        try:
            bad_ctor()
            raise AssertionError("Expected ValueError for invalid BC-10 configuration!")
        except ValueError:
            pass

    base_17b_cfg = _load_qwen3_cfg_or_fallback(BASE_17B, "1.7b")
    base_4b_cfg = _load_qwen3_cfg_or_fallback(BASE_4B, "4b")
    with torch.device("meta"):
        base_17b_m = Qwen3ForCausalLM(base_17b_cfg)
        base_17b_params = sum(p.numel() for p in base_17b_m.parameters())
        base_17b_bufs = sum(b.numel() for b in base_17b_m.buffers())

        base_4b_m = Qwen3ForCausalLM(base_4b_cfg)
        base_4b_params = sum(p.numel() for p in base_4b_m.parameters())
        base_4b_bufs = sum(b.numel() for b in base_4b_m.buffers())

    assert base_17b_params == 1_720_574_976, f"Unexpected 1.7B base params: {base_17b_params}"
    assert base_4b_params == 4_022_468_096, f"Unexpected 4B base params: {base_4b_params}"
    print(f"Base 1.7B: {base_17b_params:,} params, {base_17b_bufs:,} buffers", flush=True)
    print(f"Base 4B:   {base_4b_params:,} params, {base_4b_bufs:,} buffers", flush=True)

    for (
        vname, yaml_name, dyn_y, geo_gate, shared_bank, theta_scale,
        bh_init, coda_bh_init, cav_lr, read_lr, exp_17b, exp_4b, exp_cav_17b, exp_read_17b,
    ) in VARIANTS:
        yaml_path = (CFG_DIR / yaml_name) if yaml_name else None
        if yaml_path is not None and yaml_path.exists():
            cfg_dict = yaml.safe_load(yaml_path.read_text())
            m_opts = dict(cfg_dict["model"])
            m_opts.pop("name")
            m_opts.pop("attn_implementation")
            t_opts = cfg_dict["training"]
            assert abs(float(t_opts["clean_butterfly_cavity_lr"]) - cav_lr) < 1e-12
            assert abs(float(t_opts["clean_butterfly_read_lr"]) - read_lr) < 1e-12
            assert abs(float(t_opts["learning_rate"]) - 3.0e-5) < 1e-12
            assert int(t_opts["max_steps"]) == 12000
            assert int(t_opts["gradient_accumulation_steps"]) == 4
            assert bool(t_opts["skip_optimizer_save"]) is False
            assert int(t_opts["seed"]) == 42
        else:
            m_opts = {
                "steps": 3,
                "loop_layers": [7, 21],
                "kv_mode": "per_step",
                "residual_mode": "clean_butterfly_res",
                "macro_blocks": 7,
                "clean_butterfly_dynamic_y": dyn_y,
                "clean_butterfly_geo_gate": geo_gate,
                "clean_butterfly_shared_bank_gate": shared_bank,
                "clean_butterfly_theta_scale": theta_scale,
                "clean_butterfly_init_theta": math.pi / 42.0,
                "clean_butterfly_init_gamma": 0.90,
                "clean_butterfly_init_read": 0.0,
                "clean_butterfly_bh_init": bh_init,
                "clean_butterfly_coda_bh_init": coda_bh_init,
            }

        cfg17 = _load_loopres_cfg_or_fallback(BASE_17B, "1.7b", **m_opts)
        cfg4 = _load_loopres_cfg_or_fallback(
            BASE_4B,
            "4b",
            steps=3,
            loop_layers=[9, 27],
            kv_mode="per_step",
            residual_mode="clean_butterfly_res",
            macro_blocks=9,
            clean_butterfly_dynamic_y=dyn_y,
            clean_butterfly_geo_gate=geo_gate,
            clean_butterfly_shared_bank_gate=shared_bank,
            clean_butterfly_theta_scale=theta_scale,
            clean_butterfly_init_theta=math.pi / 54.0,
            clean_butterfly_init_gamma=0.90,
            clean_butterfly_init_read=0.0,
            clean_butterfly_bh_init=bh_init,
            clean_butterfly_coda_bh_init=coda_bh_init,
        )
        with torch.device("meta"):
            m17 = LoopResForCausalLM(cfg17)
            tot17 = sum(p.numel() for p in m17.parameters())
            buf17 = sum(b.numel() for b in m17.buffers())

            m4 = LoopResForCausalLM(cfg4)
            tot4 = sum(p.numel() for p in m4.parameters())
            buf4 = sum(b.numel() for b in m4.buffers())

        extra17 = tot17 - base_17b_params
        extra4 = tot4 - base_4b_params
        extra_buf17 = buf17 - base_17b_bufs
        extra_buf4 = buf4 - base_4b_bufs
        assert extra17 == exp_17b, f"{vname} 1.7B extra params {extra17} != expected {exp_17b}"
        assert extra4 == exp_4b, f"{vname} 4B extra params {extra4} != expected {exp_4b}"
        assert extra_buf17 == 0 and extra_buf4 == 0, f"{vname} unexpected extra buffers: {extra_buf17}, {extra_buf4}"

        tm17 = TrainModel(m17)
        pgs = parameter_groups(
            tm17,
            weight_decay=1e-2,
            base_lr=3.0e-5,
            clean_butterfly_cavity_lr=cav_lr,
            clean_butterfly_read_lr=read_lr,
        )
        assert len(pgs) == 4, f"{vname} expected 4 param groups, got {len(pgs)}"
        g_decay, g_nodecay, g_cav, g_read = pgs
        assert g_decay["lr"] == 3.0e-5 and g_decay["weight_decay"] == 1e-2
        assert g_nodecay["lr"] == 3.0e-5 and g_nodecay["weight_decay"] == 0.0
        assert abs(g_cav["lr"] - cav_lr) < 1e-12 and g_cav["weight_decay"] == 0.0
        assert abs(g_read["lr"] - read_lr) < 1e-12 and g_read["weight_decay"] == 0.0

        cav_n = sum(p.numel() for p in g_cav["params"])
        read_n = sum(p.numel() for p in g_read["params"])
        assert cav_n == exp_cav_17b, f"{vname} cavity group {cav_n} != {exp_cav_17b}"
        assert read_n == exp_read_17b, f"{vname} read group {read_n} != {exp_read_17b}"
        all_grouped_ids = [id(p) for g in pgs for p in g["params"]]
        assert len(all_grouped_ids) == len(set(all_grouped_ids))
        assert sum(p.numel() for g in pgs for p in g["params"]) == tot17

        if dyn_y:
            wy_id = id(m17.model.bc10_cavity.W_y)
            assert wy_id in {id(p) for p in g_nodecay["params"]}, f"{vname} W_y must be in base_lr wd=0!"
            assert m17.model.bc10_cavity.W_y.shape == (2048, 16)
        else:
            assert not hasattr(m17.model.bc10_cavity, "W_y")
        if geo_gate:
            wgeo_id = id(m17.model.bc10_cavity.W_geo)
            assert wgeo_id in {id(p) for p in g_cav["params"]}, f"{vname} W_geo must be in cavity_scalars!"
            assert m17.model.bc10_cavity.W_geo.shape == (4, 16)
        else:
            assert not hasattr(m17.model.bc10_cavity, "W_geo")
        if shared_bank:
            aslot_id = id(m17.model.bc10_cavity.A_slot)
            assert aslot_id in {id(p) for p in g_cav["params"]}, f"{vname} A_slot must be in cavity_scalars!"
            assert m17.model.bc10_cavity.A_slot.shape == (5, 16)
        else:
            assert not hasattr(m17.model.bc10_cavity, "A_slot")

        tiny_m = LoopResForCausalLM(
            make_tiny_config(dyn_y, geo_gate, shared_bank, theta_scale, bh_init, coda_bh_init, cav_lr, read_lr)
        )
        tiny_tm = TrainModel(tiny_m)
        tiny_pgs = parameter_groups(
            tiny_tm, weight_decay=1e-2, base_lr=3.0e-5,
            clean_butterfly_cavity_lr=cav_lr, clean_butterfly_read_lr=read_lr,
        )
        opt = torch.optim.AdamW(tiny_pgs, lr=3.0e-5, betas=(0.9, 0.95))
        sched = get_scheduler(
            "cosine_with_min_lr", opt, num_warmup_steps=360, num_training_steps=12000,
            scheduler_specific_kwargs={"min_lr_rate": 0.1},
        )
        for st in range(1, 1001):
            sched.step()
            lrs = sched.get_last_lr()
            if st in (180, 360, 1000):
                assert abs(lrs[2] / lrs[0] - (cav_lr / 3.0e-5)) < 1e-8
                assert abs(lrs[3] / lrs[0] - (read_lr / 3.0e-5)) < 1e-8

        cav = tiny_m.model.bc10_cavity
        exp_theta = math.pi / (2.0 * 2.0 * 3.0)
        exp_coda_bh = coda_bh_init if coda_bh_init >= 0.0 else bh_init
        assert torch.allclose(cav.b_base[:4], torch.full((4,), exp_theta), atol=1e-6)
        assert torch.allclose(torch.sigmoid(cav.b_base[4:8]), torch.full((4,), 0.90), atol=1e-6)
        assert torch.allclose(cav.b_base[8:12], torch.ones(4), atol=1e-6)
        assert torch.allclose(cav.b_base[12:16], torch.zeros(4), atol=1e-6)
        assert abs(float(cav.p_coda[0].item()) - exp_coda_bh) < 1e-6
        assert float(cav.p_coda[1:].abs().max().item()) == 0.0
        if dyn_y:
            assert float(cav.W_y.abs().max().item()) == 0.0
        if geo_gate:
            assert float(cav.W_geo.abs().max().item()) == 0.0
        if shared_bank:
            assert torch.allclose(cav.A_slot[0], torch.ones(16), atol=0.0)
            assert torch.allclose(cav.A_slot[1:], torch.full((4, 16), 0.25), atol=0.0)
        for idx in range(2, 6):
            lyr = tiny_m.model.layers[idx]
            assert abs(float(lyr.bc10_attn_p[0, 0].item()) - bh_init) < 1e-6
            assert abs(float(lyr.bc10_mlp_p[0, 0].item()) - bh_init) < 1e-6

        print(
            f"  PASS {vname}: 1.7B=+{extra17:,} (cav={cav_n}, read={read_n}, Wy={extra17 - cav_n - read_n:,}), "
            f"4B=+{extra4:,}, extra_bufs=0, bh={bh_init}/coda={exp_coda_bh}, th_scale={theta_scale}",
            flush=True,
        )


def gate_b_fp64_gradcheck() -> None:
    print("=" * 78, flush=True)
    print("[GATE B] FP64 torch.autograd.gradcheck (M=0 & M!=0) + Z_hat Equiv + Step-0 Identity", flush=True)
    print("=" * 78, flush=True)

    torch.manual_seed(2026)
    N, D = 3, 8

    for vname, _, dyn_y, geo_gate, shared_bank, theta_scale, bh_init, coda_bh_init, *_ in VARIANTS:
        C, R = 16, 7
        init_theta = math.pi / 42.0
        exp_coda_bh = coda_bh_init if coda_bh_init >= 0.0 else bh_init

        for m_mode in ("M=0", "M!=0"):
            if m_mode == "M=0":
                M64 = torch.zeros(N, 4, D, dtype=torch.float64, requires_grad=True)
            else:
                M64 = (torch.randn(N, 4, D, dtype=torch.float64) * 0.4).requires_grad_(True)
            h0_64 = (torch.randn(N, D, dtype=torch.float64) * 0.7).requires_grad_(True)
            y64 = (torch.randn(N, D, dtype=torch.float64) * 0.7).requires_grad_(True)
            u64 = (torch.randn(N, D, dtype=torch.float64) * 0.7).requires_grad_(True)
            c64 = (torch.randn(C, dtype=torch.float64) * 0.3).requires_grad_(True)
            p_sub64 = torch.randn(R, dtype=torch.float64) * 0.2
            p_sub64[0] += bh_init
            p_sub64.requires_grad_(True)
            p_coda64 = torch.randn(R, dtype=torch.float64) * 0.2
            p_coda64[0] += exp_coda_bh
            p_coda64.requires_grad_(True)
            gam64 = (torch.ones(D, dtype=torch.float64) + 0.1 * torch.randn(D, dtype=torch.float64)).requires_grad_(True)

            if shared_bank:
                Wy64 = (torch.randn(D, C, dtype=torch.float64) * 0.1).requires_grad_(True)
                Aslot64 = (torch.randn(5, C, dtype=torch.float64) * 0.2 + 0.3).requires_grad_(True)
                Wgeo64 = (torch.randn(4, C, dtype=torch.float64) * 0.2).requires_grad_(True) if geo_gate else None
                for use_s0_mhat in (True, False):
                    if geo_gate:
                        def fn_sb(M_i, h0_i, y_i, u_i, c_i, ps_i, pc_i, g_i, wy_i, a_i, wg_i):
                            S0 = clean_butterfly_build_bank(h0_i, M_i)
                            r_sub = clean_butterfly_read(y_i, S0, ps_i, g_i, eps=1e-6, is_coda=False)
                            M_o, u_o = clean_butterfly_cavity_step(
                                M_i, r_sub, u_i, h0_i, c_i,
                                W_y=wy_i, wy_grad_scale=1.0,
                                W_geo=wg_i, m_hat=S0[:, 1:] if use_s0_mhat else None,
                                A_slot=a_i, theta_scale=theta_scale, init_theta=init_theta,
                            )
                            S1 = clean_butterfly_build_bank(h0_i, M_o)
                            out = clean_butterfly_read(u_o, S1, pc_i, u_o, eps=1e-6, is_coda=True)
                            return M_o, out

                        ok = torch.autograd.gradcheck(
                            fn_sb, (M64, h0_64, y64, u64, c64, p_sub64, p_coda64, gam64, Wy64, Aslot64, Wgeo64),
                            eps=1e-6, atol=1e-6, rtol=1e-5,
                        )
                    else:
                        def fn_sb_nogeo(M_i, h0_i, y_i, u_i, c_i, ps_i, pc_i, g_i, wy_i, a_i):
                            S0 = clean_butterfly_build_bank(h0_i, M_i)
                            r_sub = clean_butterfly_read(y_i, S0, ps_i, g_i, eps=1e-6, is_coda=False)
                            M_o, u_o = clean_butterfly_cavity_step(
                                M_i, r_sub, u_i, h0_i, c_i,
                                W_y=wy_i, wy_grad_scale=1.0,
                                W_geo=None, m_hat=S0[:, 1:] if use_s0_mhat else None,
                                A_slot=a_i, theta_scale=theta_scale, init_theta=init_theta,
                            )
                            S1 = clean_butterfly_build_bank(h0_i, M_o)
                            out = clean_butterfly_read(u_o, S1, pc_i, u_o, eps=1e-6, is_coda=True)
                            return M_o, out

                        ok = torch.autograd.gradcheck(
                            fn_sb_nogeo, (M64, h0_64, y64, u64, c64, p_sub64, p_coda64, gam64, Wy64, Aslot64),
                            eps=1e-6, atol=1e-6, rtol=1e-5,
                        )
                    assert ok, f"Gradcheck failed for {vname} ({m_mode}, use_s0_mhat={use_s0_mhat})"
            elif geo_gate:
                Wgeo64 = (torch.randn(4, C, dtype=torch.float64) * 0.2).requires_grad_(True)
                for use_s0_mhat in (True, False):
                    def fn_geo(M_i, h0_i, y_i, u_i, c_i, ps_i, pc_i, g_i, wg_i):
                        S0 = clean_butterfly_build_bank(h0_i, M_i)
                        r_sub = clean_butterfly_read(y_i, S0, ps_i, g_i, eps=1e-6, is_coda=False)
                        M_o, u_o = clean_butterfly_cavity_step(
                            M_i, r_sub, u_i, h0_i, c_i,
                            W_geo=wg_i,
                            m_hat=S0[:, 1:] if use_s0_mhat else None,
                            theta_scale=theta_scale, init_theta=init_theta,
                        )
                        S1 = clean_butterfly_build_bank(h0_i, M_o)
                        out = clean_butterfly_read(u_o, S1, pc_i, u_o, eps=1e-6, is_coda=True)
                        return M_o, out

                    ok = torch.autograd.gradcheck(
                        fn_geo, (M64, h0_64, y64, u64, c64, p_sub64, p_coda64, gam64, Wgeo64),
                        eps=1e-6, atol=1e-6, rtol=1e-5,
                    )
                    assert ok, f"Gradcheck failed for {vname} ({m_mode}, use_s0_mhat={use_s0_mhat})"
            elif dyn_y:
                Wy64 = (torch.randn(D, C, dtype=torch.float64) * 0.1).requires_grad_(True)
                def fn_y(M_i, h0_i, y_i, u_i, c_i, ps_i, pc_i, g_i, wy_i):
                    S0 = clean_butterfly_build_bank(h0_i, M_i)
                    r_sub = clean_butterfly_read(y_i, S0, ps_i, g_i, eps=1e-6, is_coda=False)
                    M_o, u_o = clean_butterfly_cavity_step(
                        M_i, r_sub, u_i, h0_i, c_i, W_y=wy_i, wy_grad_scale=1.0,
                        theta_scale=theta_scale, init_theta=init_theta,
                    )
                    S1 = clean_butterfly_build_bank(h0_i, M_o)
                    out = clean_butterfly_read(u_o, S1, pc_i, u_o, eps=1e-6, is_coda=True)
                    return M_o, out

                assert torch.autograd.gradcheck(
                    fn_y, (M64, h0_64, y64, u64, c64, p_sub64, p_coda64, gam64, Wy64),
                    eps=1e-6, atol=1e-6, rtol=1e-5,
                )
            else:
                def fn_s(M_i, h0_i, y_i, u_i, c_i, ps_i, pc_i, g_i):
                    S0 = clean_butterfly_build_bank(h0_i, M_i)
                    r_sub = clean_butterfly_read(y_i, S0, ps_i, g_i, eps=1e-6, is_coda=False)
                    M_o, u_o = clean_butterfly_cavity_step(
                        M_i, r_sub, u_i, h0_i, c_i,
                        theta_scale=theta_scale, init_theta=init_theta,
                    )
                    S1 = clean_butterfly_build_bank(h0_i, M_o)
                    out = clean_butterfly_read(u_o, S1, pc_i, u_o, eps=1e-6, is_coda=True)
                    return M_o, out

                assert torch.autograd.gradcheck(
                    fn_s, (M64, h0_64, y64, u64, c64, p_sub64, p_coda64, gam64),
                    eps=1e-6, atol=1e-6, rtol=1e-5,
                )

        print(f"  PASS {vname}: FP64 gradcheck PASSED (atol=1e-6, rtol=1e-5) at BOTH M=0 and M!=0", flush=True)

    # Verify exact Z_hat einsum mathematical equivalence + step-0 identity + theta_scale=0.25 grad shrink
    M64 = torch.randn(5, 4, D, dtype=torch.float64)
    h0_64 = torch.randn(5, D, dtype=torch.float64)
    y64 = torch.randn(5, D, dtype=torch.float64)
    u64 = torch.randn(5, D, dtype=torch.float64)
    S0 = clean_butterfly_build_bank(h0_64, M64)
    init_th = math.pi / 42.0
    c0 = torch.zeros(16, dtype=torch.float64)
    c0[:4] = init_th
    c0[4:8] = math.log(9.0)
    c0[8:12] = 1.0

    # 1) Step-0 identity: W_y=0, W_geo=0, A_slot=[1, 0.25..0.25] == static BC-10G
    A_init = torch.full((5, 16), 0.25, dtype=torch.float64)
    A_init[0] = 1.0
    M_static, o_static = clean_butterfly_cavity_step(M64, y64, u64, y64, c0, theta_scale=0.25, init_theta=init_th)
    M_10h0, o_10h0 = clean_butterfly_cavity_step(
        M64, y64, u64, y64, c0,
        W_y=torch.zeros(D, 16, dtype=torch.float64),
        W_geo=torch.zeros(4, 16, dtype=torch.float64),
        m_hat=S0[:, 1:],
        A_slot=A_init,
        theta_scale=0.25,
        init_theta=init_th,
    )
    assert float((M_static - M_10h0).abs().max().item()) == 0.0
    assert float((o_static - o_10h0).abs().max().item()) == 0.0

    # 2) Mathematical equivalence to explicit Z_hat = [y_hat, M_hat], einsum("nsd,dc->nsc") * A_slot
    Wy_r = torch.randn(D, 16, dtype=torch.float64) * 0.2
    A_r = torch.randn(5, 16, dtype=torch.float64) * 0.5
    Wg_r = torch.randn(4, 16, dtype=torch.float64) * 0.3
    y_hat = y64 * torch.rsqrt(y64.square().mean(dim=-1, keepdim=True) + 1e-5)
    Z_hat = torch.cat([y_hat.unsqueeze(1), S0[:, 1:]], dim=1)
    ctrl_ref_dyn = (torch.einsum("nsd,dc->nsc", Z_hat, Wy_r) * A_r.unsqueeze(0)).sum(dim=1)
    g_match_ref = torch.bmm(S0[:, 1:], y_hat.unsqueeze(-1)).squeeze(-1) / float(D)
    ctrl_ref = c0.unsqueeze(0) + ctrl_ref_dyn + g_match_ref @ Wg_r
    M_10h, o_10h = clean_butterfly_cavity_step(
        M64, y64, u64, y64, c0, W_y=Wy_r, W_geo=Wg_r, m_hat=S0[:, 1:], A_slot=A_r, theta_scale=0.25, init_theta=init_th
    )
    max_eq_err = 0.0
    for n in range(5):
        Mn_ref, on_ref = clean_butterfly_cavity_step(
            M64[n : n + 1], y64[n : n + 1], u64[n : n + 1], y64[n : n + 1], ctrl_ref[n], theta_scale=0.25, init_theta=init_th
        )
        max_eq_err = max(
            max_eq_err,
            float((M_10h[n : n + 1] - Mn_ref).abs().max().item()),
            float((o_10h[n : n + 1] - on_ref).abs().max().item()),
        )
    assert max_eq_err < 1e-13, f"Z_hat einsum equivalence error = {max_eq_err}"

    # 3) Exact 0.25x theta grad shrink on W_y[:, :4] and W_geo[:, :4]
    Wy1z = torch.zeros(D, 16, dtype=torch.float64, requires_grad=True)
    Wy2z = torch.zeros(D, 16, dtype=torch.float64, requires_grad=True)
    Wg1z = torch.zeros(4, 16, dtype=torch.float64, requires_grad=True)
    Wg2z = torch.zeros(4, 16, dtype=torch.float64, requires_grad=True)
    M1, o1 = clean_butterfly_cavity_step(M64, y64, u64, y64, c0, W_y=Wy1z, W_geo=Wg1z, m_hat=S0[:, 1:], A_slot=A_init, theta_scale=1.0, init_theta=init_th)
    M2, o2 = clean_butterfly_cavity_step(M64, y64, u64, y64, c0, W_y=Wy2z, W_geo=Wg2z, m_hat=S0[:, 1:], A_slot=A_init, theta_scale=0.25, init_theta=init_th)
    (M1.square().sum() + o1.square().sum()).backward()
    (M2.square().sum() + o2.square().sum()).backward()
    assert float((Wy2z.grad[:, :4] - 0.25 * Wy1z.grad[:, :4]).abs().max().item()) < 1e-13
    assert float((Wy2z.grad[:, 4:] - Wy1z.grad[:, 4:]).abs().max().item()) == 0.0
    assert float((Wg2z.grad[:, :4] - 0.25 * Wg1z.grad[:, :4]).abs().max().item()) < 1e-13
    assert float((Wg2z.grad[:, 4:] - Wg1z.grad[:, 4:]).abs().max().item()) == 0.0
    print(
        f"  PASS 10H math checks: step-0 identity=0.00e+00, Z_hat einsum equiv={max_eq_err:.2e}, theta_scale=0.25 grad shrink exact",
        flush=True,
    )


def gate_c_leak_and_step1_grads() -> None:
    print("=" * 78, flush=True)
    print("[GATE C] Zero Packed-Doc Cross-Token Leak + Step-1 & Step-2 Gradients (ALL params)", flush=True)
    print("=" * 78, flush=True)

    torch.manual_seed(77)
    for vname, _, dyn_y, geo_gate, shared_bank, theta_scale, bh_init, coda_bh_init, cav_lr, read_lr, *_ in VARIANTS:
        cav = CleanButterflyRes(
            32, n_blocks=2, dynamic_y=dyn_y,
            geo_gate=geo_gate, shared_bank_gate=shared_bank, theta_scale=theta_scale,
            bh_init=bh_init, coda_bh_init=coda_bh_init,
        )
        with torch.no_grad():
            cav.b_blk.normal_(0, 0.1)
            cav.b_step.normal_(0, 0.1)
            if dyn_y:
                cav.W_y.normal_(0, 0.1)
            if geo_gate:
                cav.W_geo.normal_(0, 0.1)
            if shared_bank:
                cav.A_slot.add_(torch.randn_like(cav.A_slot) * 0.1)
        M0 = torch.randn(16, 4, 32)
        h0 = torch.randn(16, 32)
        y0 = torch.randn(16, 32)
        u0 = torch.randn(16, 32)
        S0_a = clean_butterfly_build_bank(h0, M0)
        M1_a, u1_a = cav(M0, y0, u0, y0, 0, -0.5, 1.0 / 12.0, m_hat=S0_a[:, 1:] if (geo_gate or shared_bank) else None)
        S1_a = clean_butterfly_build_bank(h0, M1_a)
        o1_a = clean_butterfly_read(u1_a, S1_a, cav.p_coda, u1_a, eps=1e-6, is_coda=True)

        M0_p, h0_p, y0_p, u0_p = M0.clone(), h0.clone(), y0.clone(), u0.clone()
        M0_p[8:] += 100.0
        h0_p[8:] += 100.0
        y0_p[8:] += 100.0
        u0_p[8:] += 100.0
        S0_b = clean_butterfly_build_bank(h0_p, M0_p)
        M1_b, u1_b = cav(M0_p, y0_p, u0_p, y0_p, 0, -0.5, 1.0 / 12.0, m_hat=S0_b[:, 1:] if (geo_gate or shared_bank) else None)
        S1_b = clean_butterfly_build_bank(h0_p, M1_b)
        o1_b = clean_butterfly_read(u1_b, S1_b, cav.p_coda, u1_b, eps=1e-6, is_coda=True)
        tok_leak = max(
            float((M1_a[:8] - M1_b[:8]).abs().max().item()),
            float((u1_a[:8] - u1_b[:8]).abs().max().item()),
            float((o1_a[:8] - o1_b[:8]).abs().max().item()),
        )
        assert tok_leak == 0.0, f"{vname} pointwise cross-token leak = {tok_leak}"

        m = LoopResForCausalLM(
            make_tiny_config(
                dyn_y, geo_gate, shared_bank, theta_scale,
                bh_init, coda_bh_init, cav_lr, read_lr, kv_mode="per_step", steps=3,
            )
        ).eval()
        ids_a = torch.randint(0, 256, (1, 16))
        ids_b = ids_a.clone()
        ids_b[:, 8:] = (ids_b[:, 8:] + 37) % 256
        pos = torch.cat([torch.arange(8), torch.arange(8)]).unsqueeze(0)
        with torch.no_grad():
            out_a = m(ids_a, position_ids=pos, use_cache=False).logits
            out_b = m(ids_b, position_ids=pos, use_cache=False).logits
        doc_leak = float((out_a[:, :8] - out_b[:, :8]).abs().max().item())
        assert doc_leak == 0.0, f"{vname} packed-doc leak = {doc_leak}"

        # Step 1 forward+backward
        m.train()
        m.zero_grad()
        logits = m(ids_a, position_ids=pos, use_cache=False).logits
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids_a[:, 1:].reshape(-1))
        assert torch.isfinite(loss), f"{vname} non-finite step-0 loss: {loss}"
        loss.backward()

        cav_m = m.model.bc10_cavity
        bc10_params = [(n, p) for n, p in m.named_parameters() if _bc10_param_kind(f"model.{n}") != "backbone"]
        for pname, p in bc10_params:
            assert p.grad is not None, f"{vname} {pname}.grad is None!"
            assert torch.isfinite(p.grad).all(), f"{vname} {pname}.grad non-finite!"
            if pname.endswith(".bc10_cavity.A_slot"):
                assert float(p.grad.abs().max().item()) == 0.0, f"{vname} expected step-1 A_slot.grad==0 when W_y==0!"
            else:
                assert float(p.grad.abs().max().item()) > 0.0, f"{vname} {pname}.grad is all zero!"

        g_bb = cav_m.b_base.grad
        assert float(g_bb[:4].abs().min().item()) > 0.0
        assert float(g_bb[4:8].abs().min().item()) > 0.0
        assert float(g_bb[8:12].abs().min().item()) > 0.0
        assert float(g_bb[12:16].abs().min().item()) > 0.0
        assert float(cav_m.p_coda.grad[-1].abs().item()) > 0.0

        extra_msg = ""
        if geo_gate:
            wg_min = float(cav_m.W_geo.grad.abs().min().item())
            wg_norm = float(cav_m.W_geo.grad.norm().item())
            assert wg_min > 0.0, f"{vname} dead W_geo entry! min={wg_min}"
            extra_msg += f" W_geo_g(min={wg_min:.2e},norm={wg_norm:.4f})"

        if shared_bank:
            wy_grad_both = cav_m.W_y.grad.detach().clone()
            with torch.no_grad():
                cav_m.A_slot[1:].zero_()
            m.zero_grad()
            logits_yonly = m(ids_a, position_ids=pos, use_cache=False).logits
            loss_yonly = F.cross_entropy(logits_yonly[:, :-1].reshape(-1, logits_yonly.shape[-1]), ids_a[:, 1:].reshape(-1))
            loss_yonly.backward()
            wy_grad_yonly = cav_m.W_y.grad.detach().clone()
            m_grad_contrib = float((wy_grad_both - wy_grad_yonly).norm().item())
            assert m_grad_contrib > 0.0, f"{vname} M_0..3 contributed 0 grad to W_y at step 1!"
            with torch.no_grad():
                cav_m.A_slot[1:].fill_(0.25)
            tm_step = TrainModel(m)
            opt = torch.optim.AdamW(
                parameter_groups(
                    tm_step, weight_decay=1e-2, base_lr=3.0e-5,
                    clean_butterfly_cavity_lr=cav_lr, clean_butterfly_read_lr=read_lr,
                ),
                lr=3.0e-5, betas=(0.9, 0.95),
            )
            m.zero_grad()
            logits1 = m(ids_a, position_ids=pos, use_cache=False).logits
            F.cross_entropy(logits1[:, :-1].reshape(-1, logits1.shape[-1]), ids_a[:, 1:].reshape(-1)).backward()
            opt.step()
            assert float(cav_m.W_y.abs().max().item()) > 0.0, f"{vname} W_y stayed 0 after step 1!"

            m.zero_grad()
            logits2 = m(ids_a, position_ids=pos, use_cache=False).logits
            loss2 = F.cross_entropy(logits2[:, :-1].reshape(-1, logits2.shape[-1]), ids_a[:, 1:].reshape(-1))
            assert torch.isfinite(loss2), f"{vname} non-finite step-2 loss!"
            loss2.backward()
            assert cav_m.A_slot.grad is not None and torch.isfinite(cav_m.A_slot.grad).all()
            as_min = float(cav_m.A_slot.grad.abs().min().item())
            as_max = float(cav_m.A_slot.grad.abs().max().item())
            as_norm = float(cav_m.A_slot.grad.norm().item())
            assert as_min > 0.0, f"{vname} step-2 A_slot.grad has dead entry! min={as_min}"
            extra_msg += f" M->Wy_s1={m_grad_contrib:.4f} A_slot_s2(min={as_min:.2e},max={as_max:.2e},norm={as_norm:.4f})"

        tm = TrainModel(m)
        by_kind = {"backbone": [], "cavity": [], "read": [], "wy": []}
        for pname, p in tm.named_parameters():
            if p.grad is not None:
                by_kind[_bc10_param_kind(pname)].append(p.grad)
        gn = {k: float(torch.nn.utils.get_total_norm(v).item()) for k, v in by_kind.items() if v}
        assert gn["backbone"] > 0 and gn["cavity"] > 0 and gn["read"] > 0
        if dyn_y:
            assert gn["wy"] > 0
        else:
            assert "wy" not in gn

        tel = m.model._last_bc10_telemetry
        if shared_bank:
            assert "bc10_aslot_y_rms" in tel and "bc10_aslot_m_rms" in tel
        print(
            f"  PASS {vname}: tok_leak={tok_leak:.2e} doc_leak={doc_leak:.2e} | "
            f"gnorm_bb={gn['backbone']:.3f} gnorm_cav={gn['cavity']:.4f} gnorm_read={gn['read']:.4f}"
            + (f" gnorm_wy={gn['wy']:.4f}" if dyn_y else "")
            + extra_msg
            + f" | attn_rep={tel['bc10_attn_replace']:.4f} coda_rep={tel['bc10_coda_replace']:.4f}",
            flush=True,
        )


def _minisgl_after_load_and_core_cpu(hf_model: LoopResForCausalLM, prelude: torch.Tensor, attention: dict, L: int) -> torch.Tensor:
    cfg = hf_model.config
    first, last = cfg.loop_layers
    core_len = last - first
    n_blocks = int(cfg.macro_blocks)
    bsize = core_len // n_blocks
    dyn_y = bool(cfg.clean_butterfly_dynamic_y)
    geo_gate = bool(getattr(cfg, "clean_butterfly_geo_gate", False))
    shared_bank = bool(getattr(cfg, "clean_butterfly_shared_bank_gate", False))
    theta_scale = float(getattr(cfg, "clean_butterfly_theta_scale", 1.0))
    init_theta = getattr(cfg, "clean_butterfly_init_theta", None)
    if init_theta is None:
        init_theta = math.pi / (2.0 * float(n_blocks) * float(max(int(cfg.steps), 1)))
    init_theta = float(init_theta)
    eps = float(cfg.rms_norm_eps)

    sd = hf_model.state_dict()
    cav_op = CleanButterflyOP(
        cfg.hidden_size, n_blocks, dynamic_y=dyn_y,
        geo_gate=geo_gate, shared_bank_gate=shared_bank, theta_scale=theta_scale, init_theta=init_theta,
    )
    cav_op.b_base = sd["model.bc10_cavity.b_base"].clone()
    cav_op.b_blk = sd["model.bc10_cavity.b_blk"].clone()
    cav_op.b_step = sd["model.bc10_cavity.b_step"].clone()
    cav_op.p_coda = sd["model.bc10_cavity.p_coda"].clone()
    if dyn_y:
        cav_op.W_y = sd["model.bc10_cavity.W_y"].clone()
    if geo_gate:
        cav_op.W_geo = sd["model.bc10_cavity.W_geo"].clone()
    if shared_bank:
        cav_op.A_slot = sd["model.bc10_cavity.A_slot"].clone()

    core_shells = []
    for idx in range(first, last):
        core_shells.append(SimpleNamespace(
            bc10_attn_p=sd[f"model.layers.{idx}.bc10_attn_p"].clone(),
            bc10_mlp_p=sd[f"model.layers.{idx}.bc10_mlp_p"].clone(),
        ))

    proxy = SimpleNamespace(
        _residual_mode="clean_butterfly_res",
        _first=first,
        _last=last,
        _active_steps=L,
        _dtype=prelude.dtype,
        _bc10_macro_blocks=n_blocks,
        _bc10_bsize=bsize,
        _bc10_slots=4,
        _bc10_unified_read=False,
        _bc10_dynamic_y=dyn_y,
        _bc10_geo_gate=geo_gate,
        _bc10_shared_bank_gate=shared_bank,
        _bc10_theta_scale=theta_scale,
        _bc10_init_theta=init_theta,
        _rms_norm_eps=eps,
        model=SimpleNamespace(
            layers=SimpleNamespace(op_list=[None] * first + core_shells),
            bc10_cavity=cav_op,
        ),
    )
    MiniSGLModel.after_load(proxy)
    assert proxy._bc10_folded_steps == L

    bsz, seq_q, H = prelude.shape
    T = bsz * seq_q
    h0 = prelude.reshape(T, H)
    M = torch.zeros((T, 4, H), device=prelude.device, dtype=prelude.dtype)
    u = prelude
    S_hat = clean_butterfly_build_bank(h0, M)
    W_y = getattr(proxy, "_bc10_W_y", None) if dyn_y else None
    W_geo = getattr(proxy, "_bc10_W_geo", None) if geo_gate else None
    A_slot = getattr(proxy, "_bc10_A_slot", None) if shared_bank else None

    for step in range(L):
        is_last = step == L - 1
        for blk in range(n_blocks):
            h = u
            for offset in range(blk * bsize, (blk + 1) * bsize):
                layer = hf_model.model.layers[first + offset]
                p_attn, p_mlp = proxy._bc10_layer_reads_by_step[step][offset]
                x_attn = clean_butterfly_read_infer(
                    h, S_hat, p_attn, layer.input_layernorm.weight, eps=layer.input_layernorm.variance_epsilon, is_coda=False
                )
                attn_out = layer.self_attn(hidden_states=x_attn, **attention)[0]
                h = h + attn_out
                x_mlp = clean_butterfly_read_infer(
                    h, S_hat, p_mlp, layer.post_attention_layernorm.weight, eps=layer.post_attention_layernorm.variance_epsilon, is_coda=False
                )
                h = h + layer.mlp(x_mlp)

            is_wrap = (blk == n_blocks - 1) and (not is_last)
            use_coda = (blk == n_blocks - 1) and is_last
            h_2d = h.reshape(T, H)
            u_2d = u.reshape(T, H)
            base_next = h0 if is_wrap else h_2d
            if dyn_y or geo_gate or shared_bank:
                M, u_mid = clean_butterfly_cavity_step(
                    M, h_2d, u_2d, base_next, proxy._bc10_c_static_by_step[step][blk],
                    W_y=W_y, wy_grad_scale=1.0,
                    W_geo=W_geo, m_hat=S_hat[:, 1:] if (geo_gate or shared_bank) else None,
                    A_slot=A_slot,
                    theta_scale=theta_scale, init_theta=init_theta,
                )
            else:
                M, u_mid = clean_butterfly_cavity_step_prefolded(
                    M, h_2d, u_2d, base_next, proxy._bc10_folded_ctrl_by_step[step][blk],
                )
            S_hat = clean_butterfly_build_bank(h0, M)
            if use_coda:
                u = clean_butterfly_read_infer(u_mid, S_hat, proxy._bc10_coda_p, u_mid, eps=eps, is_coda=True).reshape(bsz, seq_q, H)
            else:
                u = u_mid.reshape(bsz, seq_q, H)
    return u


def gate_d_elastic_and_minisgl_parity() -> None:
    print("=" * 78, flush=True)
    print("[GATE D] Elastic L=1,2,3,4,5 + MiniSGL after_load() Parity (<1e-5) + Save/Reload", flush=True)
    print("=" * 78, flush=True)

    torch.manual_seed(999)
    ids = torch.randint(0, 256, (1, 12))
    pos = torch.arange(12).unsqueeze(0)

    for vname, _, dyn_y, geo_gate, shared_bank, theta_scale, bh_init, coda_bh_init, cav_lr, read_lr, *_ in VARIANTS:
        cfg = make_tiny_config(
            dyn_y, geo_gate, shared_bank, theta_scale,
            bh_init, coda_bh_init, cav_lr, read_lr, kv_mode="per_step", steps=3,
        )
        mc = ModelConfig.from_hf(cfg)
        assert mc.loop is not None
        assert mc.loop["clean_butterfly_geo_gate"] == geo_gate
        assert mc.loop["clean_butterfly_shared_bank_gate"] == shared_bank
        assert abs(mc.loop["clean_butterfly_theta_scale"] - theta_scale) < 1e-12

        m = LoopResForCausalLM(cfg).float().eval()
        m.model._collect_telemetry = True
        with torch.no_grad():
            cav = m.model.bc10_cavity
            cav.b_base.add_(torch.randn_like(cav.b_base) * 0.15)
            cav.b_blk.normal_(0.0, 0.20)
            cav.b_step.normal_(0.0, 0.25)
            cav.p_coda.add_(torch.randn_like(cav.p_coda) * 0.40)
            if dyn_y:
                cav.W_y.normal_(0.0, 0.08)
            if geo_gate:
                cav.W_geo.normal_(0.0, 0.30)
            if shared_bank:
                cav.A_slot.add_(torch.randn_like(cav.A_slot) * 0.25)
            for idx in range(2, 6):
                m.model.layers[idx].bc10_attn_p.add_(torch.randn_like(m.model.layers[idx].bc10_attn_p) * 0.40)
                m.model.layers[idx].bc10_mlp_p.add_(torch.randn_like(m.model.layers[idx].bc10_mlp_p) * 0.40)

        max_parity_err = 0.0
        norms = []
        with torch.no_grad():
            prelude = m.model.embed_tokens(ids)
            from transformers.masking_utils import create_causal_mask
            from loopres.model import _ATTN_CACHE_KW, _CCM_CACHE_KW
            attn_dict = {
                "position_ids": pos,
                "position_embeddings": m.model.rotary_emb(prelude, pos),
                "attention_mask": create_causal_mask(
                    config=cfg, inputs_embeds=prelude, attention_mask=None, position_ids=pos, **{_CCM_CACHE_KW: None}
                ),
                _ATTN_CACHE_KW: None,
            }
            for lyr in m.model.layers[:2]:
                prelude = lyr(prelude, **attn_dict)

            for L in (1, 2, 3, 4, 5):
                m.model._active_steps = L
                hf_full = m(ids, position_ids=pos, use_cache=False).logits
                assert torch.isfinite(hf_full).all(), f"{vname} L={L} non-finite logits!"
                norms.append(round(float(m.model._last_bc10_telemetry["bc10_u_coda_rms"]), 2))

                hf_core = m.model._forward_bc10_core(prelude, attn_dict, None, pos)
                msgl_core = _minisgl_after_load_and_core_cpu(m, prelude, attn_dict, L)
                err = float((hf_core - msgl_core).abs().max().item())
                assert err < 1e-5, f"{vname} L={L} HF vs MiniSGL diff={err:.2e} >= 1e-5!"
                max_parity_err = max(max_parity_err, err)

                # Elastic L=2,4 KV-cache parity check (exercises P0-1 dynamic coda layer_idx!)
                if L in (2, 4):
                    pref_l = m(ids[:, :8], position_ids=pos[:, :8], use_cache=True)
                    cache_l = pref_l.past_key_values
                    assert len(cache_l.layers) == 8 + (L - 1) * 4
                    dec_l = [pref_l.logits]
                    for t in range(8, 12):
                        dec_l.append(m(ids[:, t : t + 1], position_ids=pos[:, t : t + 1], past_key_values=cache_l, use_cache=True).logits)
                    el_cache_err = float((hf_full - torch.cat(dec_l, dim=1)).abs().max().item())
                    assert el_cache_err < 1e-5, f"{vname} elastic L={L} KV-cache diff={el_cache_err:.2e} >= 1e-5!"

            m.model._active_steps = None

            full_logits = m(ids, position_ids=pos, use_cache=False).logits
            prefill = m(ids[:, :8], position_ids=pos[:, :8], use_cache=True)
            cache = prefill.past_key_values
            dec_logits = [prefill.logits]
            for t in range(8, 12):
                out_t = m(ids[:, t : t + 1], position_ids=pos[:, t : t + 1], past_key_values=cache, use_cache=True)
                dec_logits.append(out_t.logits)
            cat_logits = torch.cat(dec_logits, dim=1)
            cache_err = float((full_logits - cat_logits).abs().max().item())
            assert cache_err < 1e-5, f"{vname} HF KV-cache parity diff={cache_err:.2e} >= 1e-5!"

        with tempfile.TemporaryDirectory() as td:
            m.save_pretrained(td)
            m_reloaded = LoopResForCausalLM.from_pretrained(td, dtype=torch.float32, attn_implementation="sdpa").eval()
            assert m_reloaded.config.clean_butterfly_geo_gate == geo_gate
            assert m_reloaded.config.clean_butterfly_shared_bank_gate == shared_bank
            assert abs(m_reloaded.config.clean_butterfly_theta_scale - theta_scale) < 1e-12
            assert abs(m_reloaded.config.clean_butterfly_coda_bh_init - coda_bh_init) < 1e-12
            for k, v in m.state_dict().items():
                diff_k = float((v - m_reloaded.state_dict()[k]).abs().max().item())
                assert diff_k == 0.0, f"{vname} reload mismatch on {k}: {diff_k}"
            with torch.no_grad():
                rel_logits = m_reloaded(ids, position_ids=pos, use_cache=False).logits
                assert float((full_logits - rel_logits).abs().max().item()) < 1e-6

        print(
            f"  PASS {vname}: Elastic L=1..5 OK (u_rms={norms}), "
            f"MiniSGL max_diff={max_parity_err:.2e} (<1e-5), "
            f"HF KV-cache diff={cache_err:.2e}, reload diff=0.00e+00",
            flush=True,
        )


def gate_e_cuda_triton_and_share_last() -> None:
    print("=" * 78, flush=True)
    print("[GATE E (CUDA)] _CleanCosRead4Fn + clean_butterfly_triton_infer (ALL modes) + share_last", flush=True)
    print("=" * 78, flush=True)

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # E1. Fused _CleanCosRead4Fn & clean_butterfly_build_bank fwd+bwd vs FP64 reference
    for D in (64, 2048):
        for is_coda in (False, True):
            torch.manual_seed(3100 + D + int(is_coda))
            N = 48
            h0 = (torch.randn(N, D, device=dev, dtype=torch.float32) * 0.9).requires_grad_(True)
            M_in = (torch.randn(N, 4, D, device=dev, dtype=torch.float32) * 0.5).requires_grad_(True)
            h_in = (torch.randn(N, D, device=dev, dtype=torch.float32) * 1.1).requires_grad_(True)
            p_in = (torch.tensor([3.5, 0.2, -0.1, 0.3, -0.2, 0.15, 2.4], device=dev, dtype=torch.float32)).requires_grad_(True)
            sc_in = (
                (torch.randn(N, D, device=dev, dtype=torch.float32) * 0.8)
                if is_coda
                else (torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev, dtype=torch.float32))
            ).requires_grad_(True)
            g_out = torch.randn(N, D, device=dev, dtype=torch.float32)

            stats_tri: list[torch.Tensor] = []
            bank_tri = clean_butterfly_build_bank(h0, M_in)
            out_tri = _CleanCosRead4Fn.apply(h_in, bank_tri, p_in, sc_in, 1e-6, is_coda, stats_tri)
            (out_tri * g_out).sum().backward()
            assert len(stats_tri) == 1 and stats_tri[0].shape == (3,)

            h0_64 = h0.detach().double().requires_grad_(True)
            M_64 = M_in.detach().double().requires_grad_(True)
            h_64 = h_in.detach().double().requires_grad_(True)
            p_64 = p_in.detach().double().requires_grad_(True)
            sc_64 = sc_in.detach().double().requires_grad_(True)
            bank_64 = clean_butterfly_build_bank(h0_64, M_64)
            out_64 = clean_butterfly_read_ref(h_64, bank_64, p_64, sc_64, eps=1e-6, is_coda=is_coda)
            (out_64 * g_out.double()).sum().backward()

            fwd_err = (out_tri.double() - out_64).abs().max().item()
            infer_out = clean_butterfly_read_infer(h_in.detach(), bank_tri.detach(), p_in.detach(), sc_in.detach(), eps=1e-6, is_coda=is_coda)
            infer_err = (infer_out.double() - out_64.detach()).abs().max().item()
            grad_err = max(
                (a.grad.double() - b.grad).abs().max().item() / max(1.0, b.grad.abs().max().item())
                for a, b in ((h0, h0_64), (M_in, M_64), (h_in, h_64), (p_in, p_64), (sc_in, sc_64))
            )
            assert fwd_err < 1e-5 and infer_err < 1e-5 and grad_err < 1e-5, (
                f"_CleanCosRead4Fn D={D} coda={is_coda} err: fwd={fwd_err:.2e}, infer={infer_err:.2e}, grad={grad_err:.2e}"
            )
    print("  PASS [E1] _CleanCosRead4Fn + _BC50NormPackFn + read_infer fwd/bwd vs FP64 (< 1e-5)", flush=True)

    # E2. clean_butterfly_triton_infer.py across ALL modes (0=static, 1=geo, 3=inline Wy_T, 2=large Wy, 2=Wy+geo, 2=batched BC-10H + W_y_dt)
    D_inf = 256
    init_th = math.pi / 42.0
    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        for N_inf in (16, 200):
            for th_scale in (1.0, 0.25):
                torch.manual_seed(4200 + N_inf + int(th_scale * 100))
                h0_i = (torch.randn(N_inf, D_inf, device=dev, dtype=dt) * 0.8).contiguous()
                M_i = (torch.randn(N_inf, 4, D_inf, device=dev, dtype=dt) * 0.4).contiguous()
                y_i = (torch.randn(N_inf, D_inf, device=dev, dtype=dt) * 0.9).contiguous()
                u_i = (torch.randn(N_inf, D_inf, device=dev, dtype=dt) * 0.9).contiguous()
                base_i = (torch.randn(N_inf, D_inf, device=dev, dtype=dt) * 0.8).contiguous()
                c_f32 = (torch.randn(16, device=dev, dtype=torch.float32) * 0.25).contiguous()
                Wy_f32 = (torch.randn(D_inf, 16, device=dev, dtype=torch.float32) * (0.3 / math.sqrt(D_inf))).contiguous()
                Wy_T_f32 = Wy_f32.t().contiguous()
                Wy_dt = Wy_f32.to(dt).contiguous()
                Wgeo_f32 = (torch.randn(4, 16, device=dev, dtype=torch.float32) * 0.2).contiguous()
                Aslot_f32 = (torch.randn(5, 16, device=dev, dtype=torch.float32) * 0.25 + 0.25).contiguous()

                S_init = clean_butterfly_build_bank(h0_i, M_i)
                _, S_h0_only = bc50_init_bank_infer(h0_i)

                cases = [
                    ("static_10A_10G", None, None, None, None, None),
                    ("geo_10E", None, None, None, Wgeo_f32, None),
                    ("dyny_10D_10F", Wy_f32, Wy_T_f32, None, None, None),
                    ("dyny_geo", Wy_f32, Wy_T_f32, None, Wgeo_f32, None),
                    ("sharedbank_10H_f32", Wy_f32, Wy_T_f32, None, Wgeo_f32, Aslot_f32),
                    ("sharedbank_10H_precast_dt", Wy_f32, Wy_T_f32, Wy_dt, Wgeo_f32, Aslot_f32),
                ]
                for cname, wy_arg, wyt_arg, wydt_arg, wgeo_arg, aslot_arg in cases:
                    S_tri = S_h0_only.clone()
                    S_tri[:, 1:5].copy_(S_init[:, 1:5])
                    h0_slot_before = S_tri[:, 0].clone()
                    M_tri, u_tri = clean_butterfly_cavity_infer_bank(
                        M_i, y_i, u_i, base_i, S_tri, c_f32,
                        W_y_f32=wy_arg,
                        W_y_T_f32=wyt_arg,
                        W_y_dt=wydt_arg,
                        W_geo_f32=wgeo_arg,
                        A_slot_f32=aslot_arg,
                        theta_scale=th_scale,
                        init_theta=init_th,
                    )
                    wy_for_ref = wydt_arg if wydt_arg is not None else wy_arg
                    M_ref, u_ref = clean_butterfly_cavity_step(
                        M_i, y_i, u_i, base_i, c_f32,
                        W_y=wy_for_ref,
                        W_geo=wgeo_arg,
                        m_hat=S_init[:, 1:5] if (wgeo_arg is not None or aslot_arg is not None) else None,
                        A_slot=aslot_arg,
                        theta_scale=th_scale,
                        init_theta=init_th,
                    )
                    S_ref = clean_butterfly_build_bank(h0_i, M_ref)
                    assert (S_tri[:, 0] - h0_slot_before).abs().max().item() == 0.0, f"{cname}: S_hat[:, 0] mutated!"
                    err_m = (M_tri.float() - M_ref.float()).abs().max().item()
                    err_u = (u_tri.float() - u_ref.float()).abs().max().item()
                    err_s = (S_tri[:, 1:5].float() - S_ref[:, 1:5].float()).abs().max().item()
                    assert max(err_m, err_u, err_s) < tol, (
                        f"Triton infer mismatch [{cname}, dt={dt}, N={N_inf}, th={th_scale}]: "
                        f"M={err_m:.2e}, u={err_u:.2e}, S={err_s:.2e} >= {tol}"
                    )
    print("  PASS [E2] clean_butterfly_triton_infer (modes 0/1/2/3 + batched BC-10H + W_y_dt) < 2e-2 BF16 (<=1 ULP) / < 1e-5 FP32", flush=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # E3. End-to-end CUDA kv_mode="share_last" across all BC-10 variants (packed zero-leak, autocast BF16 bwd, multi-token cache parity)
    ids_a = torch.randint(0, 256, (1, 16), device=dev)
    ids_b = ids_a.clone()
    ids_b[:, 8:] = (ids_b[:, 8:] + 41) % 256
    pos_pack = torch.cat([torch.arange(8, device=dev), torch.arange(8, device=dev)]).unsqueeze(0)
    pos_seq = torch.arange(16, device=dev).unsqueeze(0)

    for vname, _, dyn_y, geo_gate, shared_bank, theta_scale, bh_init, coda_bh_init, cav_lr, read_lr, *_ in VARIANTS:
        cfg_sl = make_tiny_config(
            dyn_y, geo_gate, shared_bank, theta_scale,
            bh_init, coda_bh_init, cav_lr, read_lr, kv_mode="share_last", steps=3,
        )
        m_sl = LoopResForCausalLM(cfg_sl).to(device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            cav = m_sl.model.bc10_cavity
            cav.b_blk.normal_(0.0, 0.15)
            cav.b_step.normal_(0.0, 0.15)
            if dyn_y:
                cav.W_y.normal_(0.0, 0.05)
            if geo_gate:
                cav.W_geo.normal_(0.0, 0.20)
            if shared_bank:
                cav.A_slot.add_(torch.randn_like(cav.A_slot) * 0.15)

        # 1) Packed-doc zero cross-document leakage on CUDA Self-Live FA2
        m_sl.eval()
        with torch.no_grad():
            la = m_sl(ids_a, position_ids=pos_pack, use_cache=False).logits
            lb = m_sl(ids_b, position_ids=pos_pack, use_cache=False).logits
        sl_leak = float((la[:, :8].float() - lb[:, :8].float()).abs().max().item())
        assert sl_leak == 0.0, f"{vname} CUDA share_last packed-doc leak = {sl_leak}"

        # 2) FP32 master weights + autocast(bfloat16) training forward+backward (verifies P0-3 mixed-dtype fix!)
        m_train = LoopResForCausalLM(cfg_sl).to(device=dev, dtype=torch.float32).train()
        with torch.no_grad():
            if dyn_y:
                m_train.model.bc10_cavity.W_y.normal_(0.0, 0.05)
        with torch.autocast("cuda", torch.bfloat16):
            logits_tr = m_train(ids_a, position_ids=pos_pack, use_cache=False).logits
            loss_tr = F.cross_entropy(logits_tr[:, :-1].float().reshape(-1, logits_tr.shape[-1]), ids_a[:, 1:].reshape(-1))
        loss_tr.backward()
        for pname, p in m_train.named_parameters():
            if _bc10_param_kind(f"model.{pname}") != "backbone":
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0.0, (
                    f"{vname} CUDA share_last autocast bad grad on {pname}"
                )

        # 3) Elastic L=2,3,4 share_last KV-cache parity (1x constant 8 KV layers + exact P0-2 multi-token chunk vs 1-by-1 AR!)
        with torch.no_grad():
            for L_el in (2, 3, 4):
                m_sl.model._active_steps = L_el
                pref_sl = m_sl(ids_a[:, :10], position_ids=pos_seq[:, :10], use_cache=True)
                cache_sl = pref_sl.past_key_values
                assert len(cache_sl.layers) == 8, f"{vname} share_last L={L_el} expected 8 KV layers, got {len(cache_sl.layers)}"
                chunk_sl = m_sl(ids_a[:, 10:14], position_ids=pos_seq[:, 10:14], past_key_values=cache_sl, use_cache=True)
                dec1_sl = m_sl(ids_a[:, 14:15], position_ids=pos_seq[:, 14:15], past_key_values=cache_sl, use_cache=True)
                dec2_sl = m_sl(ids_a[:, 15:16], position_ids=pos_seq[:, 15:16], past_key_values=cache_sl, use_cache=True)
                cat_sl = torch.cat([pref_sl.logits, chunk_sl.logits, dec1_sl.logits, dec2_sl.logits], dim=1).float()

                # Exact 1-by-1 autoregressive reference from identical prefill [:10]
                pref_ref = m_sl(ids_a[:, :10], position_ids=pos_seq[:, :10], use_cache=True)
                cache_ref = pref_ref.past_key_values
                ar_parts = [pref_ref.logits]
                for t_idx in range(10, 16):
                    ar_parts.append(
                        m_sl(ids_a[:, t_idx : t_idx + 1], position_ids=pos_seq[:, t_idx : t_idx + 1], past_key_values=cache_ref, use_cache=True).logits
                    )
                ar_ref = torch.cat(ar_parts, dim=1).float()
                max_diff = (cat_sl - ar_ref).abs().max().item()
                cos_sl = F.cosine_similarity(ar_ref.flatten(), cat_sl.flatten(), dim=0).item()
                assert max_diff < 1e-2 and cos_sl >= 0.9999, (
                    f"{vname} CUDA share_last L={L_el} chunked-vs-AR mismatch: max_diff={max_diff:.2e}, cos={cos_sl:.6f}"
                )
            m_sl.model._active_steps = None
        print(f"  PASS [E3] {vname} CUDA share_last: leak=0.00e+00, autocast BF16 bwd OK, L=2,3,4 1x-KV chunked-cache parity OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Also run CUDA Triton & share_last verification gates")
    args = parser.parse_args()
    if not args.gpu:
        assert not torch.cuda.is_available(), "CUDA must be disabled (CUDA_VISIBLE_DEVICES='') for default CPU gates!"
    gate_a_param_audit()
    gate_b_fp64_gradcheck()
    gate_c_leak_and_step1_grads()
    gate_d_elastic_and_minisgl_parity()
    if args.gpu:
        assert torch.cuda.is_available(), "--gpu requested, but torch.cuda.is_available() is False!"
        gate_e_cuda_triton_and_share_last()
    print("=" * 78, flush=True)
    mode_tag = "CPU + CUDA (--gpu) GATES (A, B, C, D, E)" if args.gpu else "CPU VERIFICATION GATES (A, B, C, D)"
    print(f"ALL BC-10 {mode_tag} PASSED 100%!", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
