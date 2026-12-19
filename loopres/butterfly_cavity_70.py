"""BC-7.0 (`Hc2`, primary) & BC-7.0-Pure (minimalist ablation): Fused Triton 6-Slot Softmax Sublayer Read + SO(4) Cavity.

Unified fused Triton primitive `_BC7SM6Fn` (forward + exact analytical backward):
    h_hat  = h * rsqrt(mean(h^2, dim=-1) + eps)                     [N, D]
    all6   = [h_hat, S_hat_0, S_hat_1, S_hat_2, S_hat_3, S_hat_4]   [N, 6, D]
    bias   = K_slots @ p_sub + [b_h_init, 0, 0, 0, 0, 0]            [6]
    logits = einsum("nkd,d->nk", all6, q_sub) + bias                [N, 6]
    w      = softmax(logits, dim=-1)                                [N, 6]
    u_mix  = sum_k w_k * all6_k                                     [N, D]
    u_hat  = u_mix * rsqrt(clamp_min(mean(u_mix^2, dim=-1), 1e-6))  [N, D]

    - Sublayer mode (`is_coda=False`): out = gamma_ln * u_hat       (replaces Qwen3RMSNorm completely)
    - Coda/Wrap mode (`is_coda=True`): out = rms(u_ref) * u_hat     (exact RMS preservation, grad flows into u_ref)

Also implements `ButterflyCavity70PureBlock` (12-output SO(4) cavity `[theta(4), a(4), w(4)]` ONLY,
`ctrl_scale=1.0`, uniform `g_init=0.90`, zero additive `r*M` highway write) with fused Triton fwd+bwd.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from loopres.butterfly_cavity_50 import _BC50NormPackFn, _norm_pack_z

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def make_bc7_k_slots(hidden_size: int, seed: int = 0) -> torch.Tensor:
    """Deterministic QR-orthonormal 6-slot key basis in R^{6 x D}, scaled by sqrt(D) (row RMS = 1.0)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    mat = torch.randn((int(hidden_size), 6), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat)
    return (q.T * math.sqrt(int(hidden_size))).contiguous()


if HAS_TRITON:

    @triton.jit
    def _bc7_sm6_fwd_kernel(
        h_ptr,
        S_ptr,
        q_ptr,
        bias_ptr,
        scale_ptr,
        out_ptr,
        w_out_ptr,
        N,
        b_h_init,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EPS: tl.constexpr,
        IS_CODA: tl.constexpr,
        SAVE_W: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid >= N:
            return
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < D
        base_d = pid * D
        base_s = pid * (5 * D)
        out_dtype = out_ptr.dtype.element_ty

        qv = tl.load(q_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        hv = tl.load(h_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        ms_h = tl.sum(hv * hv, axis=0) / D + EPS
        h_hat = hv * tl.math.rsqrt(ms_h)

        s0 = tl.load(S_ptr + base_s + 0 * D + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(S_ptr + base_s + 1 * D + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(S_ptr + base_s + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(S_ptr + base_s + 3 * D + offs, mask=mask, other=0.0).to(tl.float32)
        s4 = tl.load(S_ptr + base_s + 4 * D + offs, mask=mask, other=0.0).to(tl.float32)

        l0 = tl.sum(h_hat * qv, axis=0) + tl.load(bias_ptr + 0).to(tl.float32) + b_h_init
        l1 = tl.sum(s0 * qv, axis=0) + tl.load(bias_ptr + 1).to(tl.float32)
        l2 = tl.sum(s1 * qv, axis=0) + tl.load(bias_ptr + 2).to(tl.float32)
        l3 = tl.sum(s2 * qv, axis=0) + tl.load(bias_ptr + 3).to(tl.float32)
        l4 = tl.sum(s3 * qv, axis=0) + tl.load(bias_ptr + 4).to(tl.float32)
        l5 = tl.sum(s4 * qv, axis=0) + tl.load(bias_ptr + 5).to(tl.float32)

        mx = tl.maximum(tl.maximum(tl.maximum(l0, l1), tl.maximum(l2, l3)), tl.maximum(l4, l5))
        e0 = tl.exp(l0 - mx)
        e1 = tl.exp(l1 - mx)
        e2 = tl.exp(l2 - mx)
        e3 = tl.exp(l3 - mx)
        e4 = tl.exp(l4 - mx)
        e5 = tl.exp(l5 - mx)
        inv_z = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5)
        w0 = e0 * inv_z
        w1 = e1 * inv_z
        w2 = e2 * inv_z
        w3 = e3 * inv_z
        w4 = e4 * inv_z
        w5 = e5 * inv_z

        if SAVE_W:
            tl.store(w_out_ptr + pid * 2 + 0, w0)
            tl.store(w_out_ptr + pid * 2 + 1, w1)

        u_mix = w0 * h_hat + w1 * s0 + w2 * s1 + w3 * s2 + w4 * s3 + w5 * s4
        ms_u = tl.maximum(tl.sum(u_mix * u_mix, axis=0) / D, 1e-6)
        u_hat = u_mix * tl.math.rsqrt(ms_u)

        if IS_CODA:
            ref = tl.load(scale_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
            rms_r = tl.sqrt(tl.sum(ref * ref, axis=0) / D + EPS)
            out = (u_hat * rms_r).to(out_dtype)
        else:
            gam = tl.load(scale_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            out = (u_hat * gam).to(out_dtype)
        tl.store(out_ptr + base_d + offs, out, mask=mask)

    @triton.jit
    def _bc7_sm6_bwd_kernel(
        h_ptr,
        S_ptr,
        q_ptr,
        bias_ptr,
        scale_ptr,
        dout_ptr,
        dh_ptr,
        dS_ptr,
        dbias_part_ptr,
        dq_part_ptr,
        dscale_ptr,
        N,
        grid_stride,
        b_h_init,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EPS: tl.constexpr,
        IS_CODA: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < D

        qv = tl.load(q_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b0 = tl.load(bias_ptr + 0).to(tl.float32) + b_h_init
        b1 = tl.load(bias_ptr + 1).to(tl.float32)
        b2 = tl.load(bias_ptr + 2).to(tl.float32)
        b3 = tl.load(bias_ptr + 3).to(tl.float32)
        b4 = tl.load(bias_ptr + 4).to(tl.float32)
        b5 = tl.load(bias_ptr + 5).to(tl.float32)
        if not IS_CODA:
            gam = tl.load(scale_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        dq_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        dgam_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        db0 = 0.0
        db1 = 0.0
        db2 = 0.0
        db3 = 0.0
        db4 = 0.0
        db5 = 0.0

        for pid in range(bid, N, grid_stride):
            base_d = pid * D
            base_s = pid * (5 * D)

            hv = tl.load(h_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
            ms_h = tl.sum(hv * hv, axis=0) / D + EPS
            inv_h = tl.math.rsqrt(ms_h)
            h_hat = hv * inv_h

            s0 = tl.load(S_ptr + base_s + 0 * D + offs, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(S_ptr + base_s + 1 * D + offs, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(S_ptr + base_s + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
            s3 = tl.load(S_ptr + base_s + 3 * D + offs, mask=mask, other=0.0).to(tl.float32)
            s4 = tl.load(S_ptr + base_s + 4 * D + offs, mask=mask, other=0.0).to(tl.float32)

            l0 = tl.sum(h_hat * qv, axis=0) + b0
            l1 = tl.sum(s0 * qv, axis=0) + b1
            l2 = tl.sum(s1 * qv, axis=0) + b2
            l3 = tl.sum(s2 * qv, axis=0) + b3
            l4 = tl.sum(s3 * qv, axis=0) + b4
            l5 = tl.sum(s4 * qv, axis=0) + b5

            mx = tl.maximum(tl.maximum(tl.maximum(l0, l1), tl.maximum(l2, l3)), tl.maximum(l4, l5))
            e0 = tl.exp(l0 - mx)
            e1 = tl.exp(l1 - mx)
            e2 = tl.exp(l2 - mx)
            e3 = tl.exp(l3 - mx)
            e4 = tl.exp(l4 - mx)
            e5 = tl.exp(l5 - mx)
            inv_z = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5)
            w0 = e0 * inv_z
            w1 = e1 * inv_z
            w2 = e2 * inv_z
            w3 = e3 * inv_z
            w4 = e4 * inv_z
            w5 = e5 * inv_z

            u_mix = w0 * h_hat + w1 * s0 + w2 * s1 + w3 * s2 + w4 * s3 + w5 * s4
            ms_u_raw = tl.sum(u_mix * u_mix, axis=0) / D
            ms_u = tl.maximum(ms_u_raw, 1e-6)
            inv_u = tl.math.rsqrt(ms_u)
            u_hat = u_mix * inv_u

            do = tl.load(dout_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
            if IS_CODA:
                ref = tl.load(scale_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
                ms_r = tl.sum(ref * ref, axis=0) / D + EPS
                rms_r = tl.sqrt(ms_r)
                inv_r = 1.0 / rms_r
                du_hat = do * rms_r
                dr = tl.sum(do * u_hat, axis=0)
                du_ref = (dr * inv_r / D) * ref
                tl.store(dscale_ptr + base_d + offs, du_ref, mask=mask)
            else:
                du_hat = do * gam
                dgam_acc += do * u_hat

            dot_u = tl.sum(du_hat * u_mix, axis=0) / D
            c_u = tl.where(ms_u_raw > 1e-6, dot_u / ms_u, 0.0)
            du_mix = inv_u * (du_hat - c_u * u_mix)

            dw0 = tl.sum(du_mix * h_hat, axis=0)
            dw1 = tl.sum(du_mix * s0, axis=0)
            dw2 = tl.sum(du_mix * s1, axis=0)
            dw3 = tl.sum(du_mix * s2, axis=0)
            dw4 = tl.sum(du_mix * s3, axis=0)
            dw5 = tl.sum(du_mix * s4, axis=0)

            sw = w0 * dw0 + w1 * dw1 + w2 * dw2 + w3 * dw3 + w4 * dw4 + w5 * dw5
            dl0 = w0 * (dw0 - sw)
            dl1 = w1 * (dw1 - sw)
            dl2 = w2 * (dw2 - sw)
            dl3 = w3 * (dw3 - sw)
            dl4 = w4 * (dw4 - sw)
            dl5 = w5 * (dw5 - sw)

            db0 += dl0
            db1 += dl1
            db2 += dl2
            db3 += dl3
            db4 += dl4
            db5 += dl5

            tl.store(dS_ptr + base_s + 0 * D + offs, w1 * du_mix + dl1 * qv, mask=mask)
            tl.store(dS_ptr + base_s + 1 * D + offs, w2 * du_mix + dl2 * qv, mask=mask)
            tl.store(dS_ptr + base_s + 2 * D + offs, w3 * du_mix + dl3 * qv, mask=mask)
            tl.store(dS_ptr + base_s + 3 * D + offs, w4 * du_mix + dl4 * qv, mask=mask)
            tl.store(dS_ptr + base_s + 4 * D + offs, w5 * du_mix + dl5 * qv, mask=mask)

            dh_hat = w0 * du_mix + dl0 * qv
            dot_h = tl.sum(dh_hat * hv, axis=0) / D
            dh = inv_h * (dh_hat - (dot_h / ms_h) * hv)
            tl.store(dh_ptr + base_d + offs, dh, mask=mask)

            dq_acc += dl0 * h_hat + dl1 * s0 + dl2 * s1 + dl3 * s2 + dl4 * s3 + dl5 * s4

        tl.store(dq_part_ptr + bid * D + offs, dq_acc, mask=mask)
        if not IS_CODA:
            tl.store(dscale_ptr + bid * D + offs, dgam_acc, mask=mask)
        base_b = bid * 6
        tl.store(dbias_part_ptr + base_b + 0, db0)
        tl.store(dbias_part_ptr + base_b + 1, db1)
        tl.store(dbias_part_ptr + base_b + 2, db2)
        tl.store(dbias_part_ptr + base_b + 3, db3)
        tl.store(dbias_part_ptr + base_b + 4, db4)
        tl.store(dbias_part_ptr + base_b + 5, db5)

    @triton.jit
    def _bc70_pure_step_fwd_kernel(
        M_in_ptr,
        y_ptr,
        u_in_ptr,
        ctrl_g_ptr,
        b_ctrl_ptr,
        gamma_ptr,
        M_out_ptr,
        N,
        G,
        DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NORM_P: tl.constexpr,
        NO_ROT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid >= N * G:
            return
        n = pid // G
        g = pid % G
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < DH

        base_m = pid * (4 * DH)
        base_d = pid * DH
        base_c = (g * N + n) * 12
        base_b = g * 12

        m0 = tl.load(M_in_ptr + base_m + 0 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(M_in_ptr + base_m + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(M_in_ptr + base_m + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m3 = tl.load(M_in_ptr + base_m + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32)

        yv = tl.load(y_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        uv = tl.load(u_in_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        dl = yv - uv

        gamma_y = tl.load(gamma_ptr).to(tl.float32)
        v_ms = tl.sum(dl * dl, axis=0) / DH + 1e-5
        scale = gamma_y * tl.exp(-0.5 * NORM_P * tl.log(v_ms))
        dl_eff = scale * dl

        if NO_ROT:
            b0, b1, b2, b3 = m0, m1, m2, m3
        else:
            t0 = tl.load(ctrl_g_ptr + base_c + 0).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 0).to(tl.float32)
            t1 = tl.load(ctrl_g_ptr + base_c + 1).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 1).to(tl.float32)
            t2 = tl.load(ctrl_g_ptr + base_c + 2).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 2).to(tl.float32)
            t3 = tl.load(ctrl_g_ptr + base_c + 3).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 3).to(tl.float32)
            c0, s0 = tl.cos(t0), tl.sin(t0)
            c1, s1 = tl.cos(t1), tl.sin(t1)
            a0 = c0 * m0 - s0 * m1
            a1 = s0 * m0 + c0 * m1
            a2 = c1 * m2 - s1 * m3
            a3 = s1 * m2 + c1 * m3
            c2, s2 = tl.cos(t2), tl.sin(t2)
            c3, s3 = tl.cos(t3), tl.sin(t3)
            b0 = c2 * a0 - s2 * a2
            b2 = s2 * a0 + c2 * a2
            b1 = c3 * a1 - s3 * a3
            b3 = s3 * a1 + c3 * a3

        g0 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 4).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 4).to(tl.float32))
        g1 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 5).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 5).to(tl.float32))
        g2 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 6).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 6).to(tl.float32))
        g3 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 7).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 7).to(tl.float32))

        w0 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 8).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 8).to(tl.float32))
        w1 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 9).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 9).to(tl.float32))
        w2 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 10).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 10).to(tl.float32))
        w3 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 11).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 11).to(tl.float32))

        tl.store(M_out_ptr + base_m + 0 * DH + offs, g0 * b0 + w0 * dl_eff, mask=mask)
        tl.store(M_out_ptr + base_m + 1 * DH + offs, g1 * b1 + w1 * dl_eff, mask=mask)
        tl.store(M_out_ptr + base_m + 2 * DH + offs, g2 * b2 + w2 * dl_eff, mask=mask)
        tl.store(M_out_ptr + base_m + 3 * DH + offs, g3 * b3 + w3 * dl_eff, mask=mask)

    @triton.jit
    def _bc70_pure_step_bwd_kernel(
        M_in_ptr,
        y_ptr,
        u_in_ptr,
        ctrl_g_ptr,
        b_ctrl_ptr,
        gamma_ptr,
        dM_out_ptr,
        dM_in_ptr,
        ddelta_ptr,
        dctrl_g_ptr,
        dgamma_buf_ptr,
        N,
        G,
        DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NORM_P: tl.constexpr,
        NO_ROT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid >= N * G:
            return
        n = pid // G
        g = pid % G
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < DH

        base_m = pid * (4 * DH)
        base_d = pid * DH
        base_c = (g * N + n) * 12
        base_b = g * 12

        m0 = tl.load(M_in_ptr + base_m + 0 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(M_in_ptr + base_m + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(M_in_ptr + base_m + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m3 = tl.load(M_in_ptr + base_m + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32)

        dl = (
            tl.load(y_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
            - tl.load(u_in_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        )

        gamma_y = tl.load(gamma_ptr).to(tl.float32)
        v_ms = tl.sum(dl * dl, axis=0) / DH + 1e-5
        s_pow = tl.exp(-0.5 * NORM_P * tl.log(v_ms))
        scale = gamma_y * s_pow
        dl_eff = scale * dl

        if NO_ROT:
            b0, b1, b2, b3 = m0, m1, m2, m3
        else:
            t0 = tl.load(ctrl_g_ptr + base_c + 0).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 0).to(tl.float32)
            t1 = tl.load(ctrl_g_ptr + base_c + 1).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 1).to(tl.float32)
            t2 = tl.load(ctrl_g_ptr + base_c + 2).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 2).to(tl.float32)
            t3 = tl.load(ctrl_g_ptr + base_c + 3).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 3).to(tl.float32)
            c0, s0 = tl.cos(t0), tl.sin(t0)
            c1, s1 = tl.cos(t1), tl.sin(t1)
            a0 = c0 * m0 - s0 * m1
            a1 = s0 * m0 + c0 * m1
            a2 = c1 * m2 - s1 * m3
            a3 = s1 * m2 + c1 * m3
            c2, s2 = tl.cos(t2), tl.sin(t2)
            c3, s3 = tl.cos(t3), tl.sin(t3)
            b0 = c2 * a0 - s2 * a2
            b2 = s2 * a0 + c2 * a2
            b1 = c3 * a1 - s3 * a3
            b3 = s3 * a1 + c3 * a3

        g0 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 4).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 4).to(tl.float32))
        g1 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 5).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 5).to(tl.float32))
        g2 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 6).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 6).to(tl.float32))
        g3 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 7).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 7).to(tl.float32))

        w0 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 8).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 8).to(tl.float32))
        w1 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 9).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 9).to(tl.float32))
        w2 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 10).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 10).to(tl.float32))
        w3 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 11).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + 11).to(tl.float32))

        gn0 = tl.load(dM_out_ptr + base_m + 0 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        gn1 = tl.load(dM_out_ptr + base_m + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        gn2 = tl.load(dM_out_ptr + base_m + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        gn3 = tl.load(dM_out_ptr + base_m + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32)

        tl.store(dctrl_g_ptr + base_c + 8, 0.5 * tl.sum(gn0 * dl_eff, axis=0))
        tl.store(dctrl_g_ptr + base_c + 9, 0.5 * tl.sum(gn1 * dl_eff, axis=0))
        tl.store(dctrl_g_ptr + base_c + 10, 0.5 * tl.sum(gn2 * dl_eff, axis=0))
        tl.store(dctrl_g_ptr + base_c + 11, 0.5 * tl.sum(gn3 * dl_eff, axis=0))

        g_dleff = w0 * gn0 + w1 * gn1 + w2 * gn2 + w3 * gn3
        dot_g_dl = tl.sum(g_dleff * dl, axis=0)
        tl.store(dgamma_buf_ptr + pid, s_pow * dot_g_dl)
        coeff = (NORM_P * scale / (DH * v_ms)) * dot_g_dl
        ddelta = scale * g_dleff - coeff * dl
        tl.store(ddelta_ptr + base_d + offs, ddelta, mask=mask)

        tl.store(dctrl_g_ptr + base_c + 4, g0 * (1.0 - g0) * tl.sum(gn0 * b0, axis=0))
        tl.store(dctrl_g_ptr + base_c + 5, g1 * (1.0 - g1) * tl.sum(gn1 * b1, axis=0))
        tl.store(dctrl_g_ptr + base_c + 6, g2 * (1.0 - g2) * tl.sum(gn2 * b2, axis=0))
        tl.store(dctrl_g_ptr + base_c + 7, g3 * (1.0 - g3) * tl.sum(gn3 * b3, axis=0))

        gb0, gb1, gb2, gb3 = g0 * gn0, g1 * gn1, g2 * gn2, g3 * gn3
        if NO_ROT:
            dt0, dt1, dt2, dt3 = 0.0, 0.0, 0.0, 0.0
            gm0, gm1, gm2, gm3 = gb0, gb1, gb2, gb3
        else:
            dt2 = tl.sum(gb0 * (-s2 * a0 - c2 * a2) + gb2 * (c2 * a0 - s2 * a2), axis=0)
            dt3 = tl.sum(gb1 * (-s3 * a1 - c3 * a3) + gb3 * (c3 * a1 - s3 * a3), axis=0)
            ga0 = c2 * gb0 + s2 * gb2
            ga2 = -s2 * gb0 + c2 * gb2
            ga1 = c3 * gb1 + s3 * gb3
            ga3 = -s3 * gb1 + c3 * gb3
            dt0 = tl.sum(ga0 * (-s0 * m0 - c0 * m1) + ga1 * (c0 * m0 - s0 * m1), axis=0)
            dt1 = tl.sum(ga2 * (-s1 * m2 - c1 * m3) + ga3 * (c1 * m2 - s1 * m3), axis=0)
            gm0 = c0 * ga0 + s0 * ga1
            gm1 = -s0 * ga0 + c0 * ga1
            gm2 = c1 * ga2 + s1 * ga3
            gm3 = -s1 * ga2 + c1 * ga3

        tl.store(dctrl_g_ptr + base_c + 0, dt0)
        tl.store(dctrl_g_ptr + base_c + 1, dt1)
        tl.store(dctrl_g_ptr + base_c + 2, dt2)
        tl.store(dctrl_g_ptr + base_c + 3, dt3)

        tl.store(dM_in_ptr + base_m + 0 * DH + offs, gm0, mask=mask)
        tl.store(dM_in_ptr + base_m + 1 * DH + offs, gm1, mask=mask)
        tl.store(dM_in_ptr + base_m + 2 * DH + offs, gm2, mask=mask)
        tl.store(dM_in_ptr + base_m + 3 * DH + offs, gm3, mask=mask)


class _BC7SM6Fn(torch.autograd.Function):
    """Fused Triton 6-Slot Softmax Sublayer / Coda Read (1 kernel fwd, 1 kernel bwd, 100% CUDA-graph safe)."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        S_hat: torch.Tensor,
        p_sub: torch.Tensor,
        q_sub: torch.Tensor,
        K_slots: torch.Tensor,
        scale_or_ref: torch.Tensor,
        b_h_init: float,
        eps: float,
        is_coda: bool,
        stats_out: Optional[list],
        proj_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = h.contiguous()
        S_hat = S_hat.contiguous()
        p_sub = p_sub.contiguous()
        q_sub = q_sub.contiguous()
        K_slots = K_slots.contiguous()
        scale_or_ref = scale_or_ref.contiguous()

        N, D = h.shape
        out = torch.empty_like(h)
        has_pb = proj_bias is not None
        pb_dtype = proj_bias.dtype if has_pb else None
        if N == 0:
            ctx.save_for_backward(h, S_hat, p_sub, q_sub, K_slots, scale_or_ref, torch.empty(6, device=h.device, dtype=torch.float32))
            ctx.meta = (D, 1, float(b_h_init), float(eps), bool(is_coda), has_pb, pb_dtype)
            return out

        bias_raw = torch.matmul(K_slots.float(), p_sub.float())  # [6] FP32, pure GPU (CUDA-graph safe!)
        if has_pb:
            bias_raw = bias_raw + proj_bias.float()
        bias_raw = bias_raw.contiguous()
        BLOCK_D = triton.next_power_of_2(D)
        save_w = stats_out is not None
        w_out = torch.empty((N, 2), device=h.device, dtype=torch.float32) if save_w else bias_raw
        _bc7_sm6_fwd_kernel[(N,)](
            h, S_hat, q_sub, bias_raw, scale_or_ref, out, w_out,
            N, float(b_h_init),
            D=D, BLOCK_D=BLOCK_D, EPS=float(eps), IS_CODA=bool(is_coda), SAVE_W=bool(save_w),
        )
        if save_w:
            stats_out.append(w_out.mean(dim=0).detach())
        ctx.save_for_backward(h, S_hat, p_sub, q_sub, K_slots, scale_or_ref, bias_raw)
        ctx.meta = (D, BLOCK_D, float(b_h_init), float(eps), bool(is_coda), has_pb, pb_dtype)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        h, S_hat, p_sub, q_sub, K_slots, scale_or_ref, bias_raw = ctx.saved_tensors
        D, BLOCK_D, b_h_init, eps, is_coda, has_pb, pb_dtype = ctx.meta
        N = h.shape[0]
        if N == 0:
            return (
                torch.zeros_like(h),
                torch.zeros_like(S_hat),
                torch.zeros_like(p_sub),
                torch.zeros_like(q_sub),
                None,
                torch.zeros_like(scale_or_ref),
                None, None, None, None,
                torch.zeros(6, device=h.device, dtype=pb_dtype) if (has_pb and ctx.needs_input_grad[10]) else None,
            )

        dout = dout.contiguous()
        dh = torch.empty_like(h)
        dS_hat = torch.empty_like(S_hat)
        grid = min(N, 512)
        dbias_part = torch.empty((grid, 6), device=h.device, dtype=torch.float32)
        dq_part = torch.empty((grid, D), device=h.device, dtype=torch.float32)
        if is_coda:
            dscale_buf = torch.empty_like(scale_or_ref)
        else:
            dscale_buf = torch.empty((grid, D), device=h.device, dtype=torch.float32)

        _bc7_sm6_bwd_kernel[(grid,)](
            h, S_hat, q_sub, bias_raw, scale_or_ref, dout,
            dh, dS_hat, dbias_part, dq_part, dscale_buf,
            N, grid, b_h_init,
            D=D, BLOCK_D=BLOCK_D, EPS=eps, IS_CODA=is_coda,
            num_warps=4,
        )

        dbias = dbias_part.sum(dim=0)  # [6] FP32
        dp_sub = torch.matmul(K_slots.float().t(), dbias).to(p_sub.dtype)
        dq_sub = dq_part.sum(dim=0).to(q_sub.dtype)
        dscale = dscale_buf if is_coda else dscale_buf.sum(dim=0).to(scale_or_ref.dtype)
        dK = torch.outer(dbias, p_sub.float()).to(K_slots.dtype) if ctx.needs_input_grad[4] else None
        dproj_bias = dbias.to(pb_dtype) if (has_pb and ctx.needs_input_grad[10]) else None
        return dh, dS_hat, dp_sub, dq_sub, dK, dscale, None, None, None, None, dproj_bias


def bc70_build_bank(h0: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """Build differentiable 5-slot bank S_hat = [RMSNorm(h_0), CavityRMSNorm(M)] in R^{N x 5 x D} (NOT detached!)."""
    N, G, S, DH = M.shape
    assert G == 1 and S == 4
    D = DH
    h0_g = h0.contiguous().view(N, 1, D)
    if HAS_TRITON and h0.is_cuda and h0.dtype != torch.float64 and M.dtype != torch.float64:
        Z = _BC50NormPackFn.apply(h0_g, M)  # (1, N, 5*D)
    else:
        acc_dt = torch.float64 if (h0.dtype == torch.float64 or M.dtype == torch.float64) else torch.float32
        yf = h0_g.to(acc_dt)
        y_norm = yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 1e-5)
        mf = M.to(acc_dt)
        m_norm = mf * torch.rsqrt(mf.square().mean(dim=(-2, -1), keepdim=True) + 1e-2)
        Z = torch.cat([y_norm.unsqueeze(2), m_norm], dim=2).reshape(N, G, 5 * D).transpose(0, 1).to(h0.dtype)
    return Z.view(N, 5, D)


def bc70_sm6_sublayer(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    p_sub: torch.Tensor,
    q_sub: torch.Tensor,
    K_slots: torch.Tensor,
    gamma_ln: torch.Tensor,
    b_h_init: float = 3.0,
    eps: float = 1e-6,
    stats_out: Optional[list] = None,
    proj_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused 6-slot Softmax Sublayer Read replacing Qwen3RMSNorm completely."""
    orig_shape = h.shape
    D = orig_shape[-1]
    h_2d = h.reshape(-1, D)
    if HAS_TRITON and h_2d.is_cuda and h_2d.dtype != torch.float64:
        out = _BC7SM6Fn.apply(
            h_2d, S_hat, p_sub, q_sub, K_slots, gamma_ln,
            float(b_h_init), float(eps), False, stats_out, proj_bias,
        )
        return out.view(orig_shape)
    return bc70_sm6_sublayer_ref(h, S_hat, p_sub, q_sub, K_slots, gamma_ln, b_h_init=b_h_init, eps=eps, stats_out=stats_out, proj_bias=proj_bias)


def bc70_sm6_coda(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    p_sub: torch.Tensor,
    q_sub: torch.Tensor,
    K_slots: torch.Tensor,
    u_ref: torch.Tensor,
    b_h_init: float = 3.0,
    eps: float = 1e-6,
    stats_out: Optional[list] = None,
) -> torch.Tensor:
    """Fused 6-slot Softmax Coda/Wrap Read with exact RMS preservation: out = rms(u_ref) * u_hat."""
    orig_shape = h.shape
    D = orig_shape[-1]
    h_2d = h.reshape(-1, D)
    ref_2d = u_ref.reshape(-1, D)
    if HAS_TRITON and h_2d.is_cuda and h_2d.dtype != torch.float64:
        out = _BC7SM6Fn.apply(
            h_2d, S_hat, p_sub, q_sub, K_slots, ref_2d,
            float(b_h_init), float(eps), True, stats_out, None,
        )
        return out.view(orig_shape)
    return bc70_sm6_coda_ref(h, S_hat, p_sub, q_sub, K_slots, u_ref, b_h_init=b_h_init, eps=eps, stats_out=stats_out)


def bc70_sm6_prefolded(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    bias_fp32: torch.Tensor,
    q_sub: torch.Tensor,
    scale_or_ref: torch.Tensor,
    b_h_init: float = 0.0,
    eps: float = 1e-6,
    is_coda: bool = False,
) -> torch.Tensor:
    """Inference-only pre-folded 6-slot Softmax read (ZERO K_slots@p matmul, ZERO autograd.Function, CUDA-graph safe)."""
    orig_shape = h.shape
    D = orig_shape[-1]
    h_2d = h.reshape(-1, D)
    if not h_2d.is_contiguous():
        h_2d = h_2d.contiguous()
    if not S_hat.is_contiguous():
        S_hat = S_hat.contiguous()
    if not q_sub.is_contiguous():
        q_sub = q_sub.contiguous()
    scale_2d = scale_or_ref.reshape(-1, D) if is_coda else scale_or_ref
    if not scale_2d.is_contiguous():
        scale_2d = scale_2d.contiguous()
    N = h_2d.shape[0]
    out = torch.empty_like(h_2d)
    if N == 0:
        return out.view(orig_shape)
    if HAS_TRITON and h_2d.is_cuda and h_2d.dtype != torch.float64:
        BLOCK_D = triton.next_power_of_2(D)
        _bc7_sm6_fwd_kernel[(N,)](
            h_2d, S_hat, q_sub, bias_fp32, scale_2d, out, bias_fp32,
            N, float(b_h_init),
            D=D, BLOCK_D=BLOCK_D, EPS=float(eps), IS_CODA=bool(is_coda), SAVE_W=False,
        )
        return out.view(orig_shape)
    dt = h_2d.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    hf = h_2d.to(acc_dt)
    h_hat = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + float(eps))
    all6 = torch.cat([h_hat.unsqueeze(1), S_hat.to(acc_dt)], dim=1)
    b = bias_fp32.to(acc_dt)
    bias = torch.cat([(b[0] + float(b_h_init)).unsqueeze(0), b[1:6]], dim=0)
    logits = torch.einsum("nkd,d->nk", all6, q_sub.to(acc_dt)) + bias.unsqueeze(0)
    w = F.softmax(logits, dim=-1)
    u_mix = torch.einsum("nk,nkd->nd", w, all6)
    u_hat = u_mix * torch.rsqrt(u_mix.square().mean(dim=-1, keepdim=True).clamp_min(1e-6))
    if is_coda:
        ref_f = scale_2d.to(acc_dt)
        rms_ref = torch.sqrt(ref_f.square().mean(dim=-1, keepdim=True) + float(eps))
        res = (u_hat * rms_ref).to(dt)
    else:
        res = (u_hat * scale_2d.to(acc_dt)).to(dt)
    return res.view(orig_shape)


def bc70_sm6_sublayer_ref(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    p_sub: torch.Tensor,
    q_sub: torch.Tensor,
    K_slots: torch.Tensor,
    gamma_ln: torch.Tensor,
    b_h_init: float = 3.0,
    eps: float = 1e-6,
    stats_out: Optional[list] = None,
    proj_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure-PyTorch reference for `_BC7SM6Fn` (Sublayer mode). Preserves FP64 when inputs are FP64."""
    dt = h.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    orig_shape = h.shape
    D = orig_shape[-1]
    hf = h.reshape(-1, D).to(acc_dt)
    h_hat = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + float(eps))
    all6 = torch.cat([h_hat.unsqueeze(1), S_hat.to(acc_dt)], dim=1)  # [N, 6, D]
    b_init = torch.tensor([float(b_h_init), 0.0, 0.0, 0.0, 0.0, 0.0], device=h.device, dtype=acc_dt)
    bias = torch.matmul(K_slots.to(acc_dt), p_sub.to(acc_dt)) + b_init  # [6]
    if proj_bias is not None:
        bias = bias + proj_bias.to(acc_dt)
    logits = torch.einsum("nkd,d->nk", all6, q_sub.to(acc_dt)) + bias.unsqueeze(0)
    w = F.softmax(logits, dim=-1)
    if stats_out is not None:
        stats_out.append(w[:, :2].float().mean(dim=0).detach())
    u_mix = torch.einsum("nk,nkd->nd", w, all6)
    u_hat = u_mix * torch.rsqrt(u_mix.square().mean(dim=-1, keepdim=True).clamp_min(1e-6))
    out = (u_hat * gamma_ln.to(acc_dt)).to(dt)
    return out.view(orig_shape)


def bc70_sm6_coda_ref(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    p_sub: torch.Tensor,
    q_sub: torch.Tensor,
    K_slots: torch.Tensor,
    u_ref: torch.Tensor,
    b_h_init: float = 3.0,
    eps: float = 1e-6,
    stats_out: Optional[list] = None,
) -> torch.Tensor:
    """Pure-PyTorch reference for `_BC7SM6Fn` (Coda/Wrap mode). Preserves FP64 when inputs are FP64."""
    dt = h.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    orig_shape = h.shape
    D = orig_shape[-1]
    hf = h.reshape(-1, D).to(acc_dt)
    h_hat = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + float(eps))
    all6 = torch.cat([h_hat.unsqueeze(1), S_hat.to(acc_dt)], dim=1)  # [N, 6, D]
    b_init = torch.tensor([float(b_h_init), 0.0, 0.0, 0.0, 0.0, 0.0], device=h.device, dtype=acc_dt)
    bias = torch.matmul(K_slots.to(acc_dt), p_sub.to(acc_dt)) + b_init  # [6]
    logits = torch.einsum("nkd,d->nk", all6, q_sub.to(acc_dt)) + bias.unsqueeze(0)
    w = F.softmax(logits, dim=-1)
    if stats_out is not None:
        stats_out.append(w[:, :2].float().mean(dim=0).detach())
    u_mix = torch.einsum("nk,nkd->nd", w, all6)
    u_hat = u_mix * torch.rsqrt(u_mix.square().mean(dim=-1, keepdim=True).clamp_min(1e-6))
    ref_f = u_ref.reshape(-1, D).to(acc_dt)
    rms_ref = torch.sqrt(ref_f.square().mean(dim=-1, keepdim=True) + float(eps))
    out = (u_hat * rms_ref).to(dt)
    return out.view(orig_shape)


class _BC70PureStepFn(torch.autograd.Function):
    """Fused Triton 12-output SO(4) Cavity Update (NO additive r*M highway write)."""

    @staticmethod
    def forward(ctx, M_in, y, u_in, ctrl_g, b_ctrl, gamma_y, norm_p, no_rot):
        M_in = M_in.contiguous()
        y = y.contiguous()
        u_in = u_in.contiguous()
        ctrl_g = ctrl_g.contiguous()
        b_ctrl = b_ctrl.contiguous()
        gamma_y = gamma_y.contiguous()
        N, G, S, DH = M_in.shape
        assert S == 4 and ctrl_g.shape[-1] == 12
        BLOCK_D = triton.next_power_of_2(DH)
        M_out = torch.empty_like(M_in)
        _bc70_pure_step_fwd_kernel[(N * G,)](
            M_in, y, u_in, ctrl_g, b_ctrl, gamma_y, M_out,
            N, G, DH=DH, BLOCK_D=BLOCK_D, NORM_P=float(norm_p), NO_ROT=bool(no_rot),
        )
        ctx.save_for_backward(M_in, y, u_in, ctrl_g, b_ctrl, gamma_y)
        ctx.meta = (DH, BLOCK_D, float(norm_p), bool(no_rot))
        return M_out

    @staticmethod
    def backward(ctx, dM_out):
        M_in, y, u_in, ctrl_g, b_ctrl, gamma_y = ctx.saved_tensors
        DH, BLOCK_D, norm_p, no_rot = ctx.meta
        N, G, _, _ = M_in.shape
        dM_out = dM_out.contiguous()
        dM_in = torch.empty_like(M_in)
        ddelta = torch.empty_like(y)
        dctrl_g = torch.empty((G, N, 12), device=M_in.device, dtype=torch.float32)
        dgamma_buf = torch.empty((N * G,), device=M_in.device, dtype=torch.float32)
        _bc70_pure_step_bwd_kernel[(N * G,)](
            M_in, y, u_in, ctrl_g, b_ctrl, gamma_y, dM_out,
            dM_in, ddelta, dctrl_g, dgamma_buf,
            N, G, DH=DH, BLOCK_D=BLOCK_D, NORM_P=norm_p, NO_ROT=no_rot,
        )
        db_ctrl = dctrl_g.sum(dim=1).to(b_ctrl.dtype)
        dgamma_y = dgamma_buf.sum().view(1).to(gamma_y.dtype)
        return dM_in, ddelta, -ddelta, dctrl_g.to(ctrl_g.dtype), db_ctrl, dgamma_y, None, None


def bc70_pure_fused_forward(
    M: torch.Tensor,
    y: torch.Tensor,
    u_in: torch.Tensor,
    W_ctrl: torch.Tensor,
    b_ctrl: torch.Tensor,
    gamma_y: torch.Tensor,
    norm_p: float = 0.50,
    no_rot: bool = False,
) -> torch.Tensor:
    Z = _BC50NormPackFn.apply(y, M)  # (G, N, 5*DH)
    if Z.shape[0] == 1:
        ctrl_g = torch.matmul(Z[0], W_ctrl[0].to(Z.dtype)).unsqueeze(0)
    else:
        ctrl_g = torch.bmm(Z, W_ctrl.to(Z.dtype))
    return _BC70PureStepFn.apply(M, y, u_in, ctrl_g, b_ctrl, gamma_y, float(norm_p), bool(no_rot))


def bc70_pure_ref_forward(
    M: torch.Tensor,
    y: torch.Tensor,
    u_in: torch.Tensor,
    W_ctrl: torch.Tensor,
    b_ctrl: torch.Tensor,
    gamma_y: torch.Tensor,
    norm_p: float = 0.50,
    no_rot: bool = False,
) -> torch.Tensor:
    dt = y.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    N, G, DH = y.shape
    yf = y.to(acc_dt)
    y_norm = yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 1e-5)
    mf = M.to(acc_dt)
    m_norm = mf * torch.rsqrt(mf.square().mean(dim=(-2, -1), keepdim=True) + 1e-2)
    Z = torch.cat([y_norm.unsqueeze(2), m_norm], dim=2).reshape(N, G, 5 * DH).transpose(0, 1).to(dt)
    ctrl = torch.bmm(Z, W_ctrl.to(dt)).transpose(0, 1).to(acc_dt) + b_ctrl.to(acc_dt).unsqueeze(0)
    if no_rot:
        rot = mf
    else:
        t = ctrl[..., 0:4]
        m0, m1, m2, m3 = mf.unbind(dim=2)
        c0, s0 = torch.cos(t[..., 0:1]), torch.sin(t[..., 0:1])
        c1, s1 = torch.cos(t[..., 1:2]), torch.sin(t[..., 1:2])
        a0, a1 = c0 * m0 - s0 * m1, s0 * m0 + c0 * m1
        a2, a3 = c1 * m2 - s1 * m3, s1 * m2 + c1 * m3
        c2, s2 = torch.cos(t[..., 2:3]), torch.sin(t[..., 2:3])
        c3, s3 = torch.cos(t[..., 3:4]), torch.sin(t[..., 3:4])
        rot = torch.stack((c2 * a0 - s2 * a2, c3 * a1 - s3 * a3, s2 * a0 + c2 * a2, s3 * a1 + c3 * a3), dim=2)
    g = torch.sigmoid(ctrl[..., 4:8])
    w = 0.5 * ctrl[..., 8:12]
    dl = y.to(acc_dt) - u_in.to(acc_dt)
    rms_dl = dl.square().mean(dim=-1, keepdim=True).add(1e-5).sqrt()
    dl_eff = gamma_y.to(acc_dt) * dl / rms_dl.pow(float(norm_p))
    M_out = g.unsqueeze(-1) * rot + w.unsqueeze(-1) * dl_eff.unsqueeze(2)
    return M_out.to(dt)


class ButterflyCavity70PureBlock(nn.Module):
    """BC-7.0-Pure: 12-output SO(4) Butterfly Cavity Block (`[theta(4), a(4), w(4)]` ONLY, zero highway write)."""

    def __init__(
        self,
        hidden_size: int,
        groups: int = 1,
        init_theta: float = math.pi / 8.0,
        init_gamma: float = 0.90,
        norm_p: float = 0.50,
        no_rot: bool = False,
    ) -> None:
        super().__init__()
        assert hidden_size % groups == 0
        self.hidden_size = int(hidden_size)
        self.groups = int(groups)
        self.dh = self.hidden_size // self.groups
        self.ctrl_dim = 12
        self.init_theta = float(init_theta)
        self.init_gamma = float(init_gamma)
        self.norm_p = float(norm_p)
        self.no_rot = bool(no_rot)

        self.W_ctrl = nn.Parameter(torch.zeros(self.groups, 5 * self.dh, 12))
        self.b_ctrl = nn.Parameter(torch.zeros(self.groups, 12))
        self.gamma_y = nn.Parameter(torch.ones(1))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.W_ctrl.zero_()
        self.b_ctrl.zero_()
        self.gamma_y.fill_(1.0)
        self.b_ctrl[:, 0:4] = 0.0 if self.no_rot else self.init_theta
        self.b_ctrl[:, 4:8] = math.log(self.init_gamma / (1.0 - self.init_gamma))
        self.b_ctrl[:, 8:12] = 1.0

    def forward(self, M: torch.Tensor, y: torch.Tensor, u_in: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON and M.is_cuda and M.shape[2] == 4 and M.dtype != torch.float64:
            return bc70_pure_fused_forward(
                M, y, u_in, self.W_ctrl, self.b_ctrl, self.gamma_y,
                norm_p=self.norm_p, no_rot=self.no_rot,
            )
        return bc70_pure_ref_forward(
            M, y, u_in, self.W_ctrl, self.b_ctrl, self.gamma_y,
            norm_p=self.norm_p, no_rot=self.no_rot,
        )
