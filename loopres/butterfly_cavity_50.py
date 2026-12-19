"""BC-5.0: Minimal Zero-Group Power-Norm Contractive SO(4) Butterfly Cavity (Fused Triton).

Proven minimal nucleus via 10-round parallel subtraction on Qwen3-1.7B-Base LoopRes (Self-Live 1x KV):
    Delta_{t,b}     = y_{t,b} - u_{t,b}
    Delta_eff_{t,b} = gamma_b * Delta_{t,b} / (RMS(Delta_{t,b}) ** p)     (p = 0.50 SqrtNorm or 0.75)
    (Theta, a, w, r)= W_ctrl_b @ [RMSNorm(y_{t,b}), CavityRMSNorm(M_{t,b})] + b_ctrl_b
    M_{t,b+1}       = sigmoid(a) * B_4(Theta) M_{t,b} + 0.5 * w * Delta_eff_{t,b}
    u_{next}        = base_next + 0.5 * sum_{s=0..3} r[s] * M_{t,b+1}[s]

Default G = 1 (zero group hyperparameter!), S = 4 streams, +1.188M params (+0.069% of 1.72B),
100% shared across arbitrary loop depths L=1..9, exact constant 1x KV under Self-Live,
< 0.08 ms fused Triton latency per block (works for any D including 2048, 2560, 4096).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _bc50_norm_pack_fwd_kernel(
        y_ptr,
        M_ptr,
        Z_ptr,
        N,
        G,
        DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= N * G:
            return
        n = pid // G
        g = pid % G
        offs = tl.arange(0, BLOCK_D)
        mask = offs < DH

        base_d = pid * DH
        base_m = pid * (4 * DH)
        base_z = (g * N + n) * (5 * DH)

        yv = tl.load(y_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        y_inv = tl.math.rsqrt(tl.sum(yv * yv, axis=0) / DH + 1e-5)
        tl.store(Z_ptr + base_z + 0 * DH + offs, yv * y_inv, mask=mask)

        m0 = tl.load(M_ptr + base_m + 0 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(M_ptr + base_m + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(M_ptr + base_m + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m3 = tl.load(M_ptr + base_m + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        ms = (tl.sum(m0 * m0, axis=0) + tl.sum(m1 * m1, axis=0) + tl.sum(m2 * m2, axis=0) + tl.sum(m3 * m3, axis=0)) / (4.0 * DH)
        m_inv = tl.math.rsqrt(ms + 1e-2)
        tl.store(Z_ptr + base_z + 1 * DH + offs, m0 * m_inv, mask=mask)
        tl.store(Z_ptr + base_z + 2 * DH + offs, m1 * m_inv, mask=mask)
        tl.store(Z_ptr + base_z + 3 * DH + offs, m2 * m_inv, mask=mask)
        tl.store(Z_ptr + base_z + 4 * DH + offs, m3 * m_inv, mask=mask)

    @triton.jit
    def _bc50_norm_pack_bwd_kernel(
        y_ptr,
        M_ptr,
        dZ_ptr,
        dy_ptr,
        dM_ptr,
        N,
        G,
        DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= N * G:
            return
        n = pid // G
        g = pid % G
        offs = tl.arange(0, BLOCK_D)
        mask = offs < DH

        base_d = pid * DH
        base_m = pid * (4 * DH)
        base_z = (g * N + n) * (5 * DH)

        yv = tl.load(y_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        dyz = tl.load(dZ_ptr + base_z + 0 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        y_ms = tl.sum(yv * yv, axis=0) / DH + 1e-5
        y_inv = tl.math.rsqrt(y_ms)
        y_dot = tl.sum(dyz * yv, axis=0) / DH
        dy = y_inv * (dyz - (y_dot / y_ms) * yv)
        tl.store(dy_ptr + base_d + offs, dy, mask=mask)

        m0 = tl.load(M_ptr + base_m + 0 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(M_ptr + base_m + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(M_ptr + base_m + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m3 = tl.load(M_ptr + base_m + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        dm0 = tl.load(dZ_ptr + base_z + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        dm1 = tl.load(dZ_ptr + base_z + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        dm2 = tl.load(dZ_ptr + base_z + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        dm3 = tl.load(dZ_ptr + base_z + 4 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        ms = (tl.sum(m0 * m0, axis=0) + tl.sum(m1 * m1, axis=0) + tl.sum(m2 * m2, axis=0) + tl.sum(m3 * m3, axis=0)) / (4.0 * DH) + 1e-2
        m_inv = tl.math.rsqrt(ms)
        m_dot = (tl.sum(dm0 * m0, axis=0) + tl.sum(dm1 * m1, axis=0) + tl.sum(dm2 * m2, axis=0) + tl.sum(dm3 * m3, axis=0)) / (4.0 * DH)
        c = m_dot / ms
        tl.store(dM_ptr + base_m + 0 * DH + offs, m_inv * (dm0 - c * m0), mask=mask)
        tl.store(dM_ptr + base_m + 1 * DH + offs, m_inv * (dm1 - c * m1), mask=mask)
        tl.store(dM_ptr + base_m + 2 * DH + offs, m_inv * (dm2 - c * m2), mask=mask)
        tl.store(dM_ptr + base_m + 3 * DH + offs, m_inv * (dm3 - c * m3), mask=mask)

    @triton.jit
    def _bc50_step_fwd_kernel(
        M_in_ptr,
        y_ptr,
        u_in_ptr,
        base_ptr,
        ctrl_g_ptr,
        b_ctrl_ptr,
        gamma_ptr,
        M_out_ptr,
        u_out_ptr,
        N,
        G,
        DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
        CTRL_STRIDE: tl.constexpr,
        R_OFFSET: tl.constexpr,
        NORM_P: tl.constexpr,
        NO_ROT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= N * G:
            return
        n = pid // G
        g = pid % G
        offs = tl.arange(0, BLOCK_D)
        mask = offs < DH

        base_m = pid * (4 * DH)
        base_d = pid * DH
        base_c = (g * N + n) * CTRL_STRIDE
        base_b = g * CTRL_STRIDE

        m0 = tl.load(M_in_ptr + base_m + 0 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(M_in_ptr + base_m + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(M_in_ptr + base_m + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m3 = tl.load(M_in_ptr + base_m + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32)

        yv = tl.load(y_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        uv = tl.load(u_in_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        bv = tl.load(base_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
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

        r0 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 0).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + R_OFFSET + 0).to(tl.float32))
        r1 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 1).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + R_OFFSET + 1).to(tl.float32))
        r2 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 2).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + R_OFFSET + 2).to(tl.float32))
        r3 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 3).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + R_OFFSET + 3).to(tl.float32))

        n0 = g0 * b0 + w0 * dl_eff
        n1 = g1 * b1 + w1 * dl_eff
        n2 = g2 * b2 + w2 * dl_eff
        n3 = g3 * b3 + w3 * dl_eff

        tl.store(M_out_ptr + base_m + 0 * DH + offs, n0, mask=mask)
        tl.store(M_out_ptr + base_m + 1 * DH + offs, n1, mask=mask)
        tl.store(M_out_ptr + base_m + 2 * DH + offs, n2, mask=mask)
        tl.store(M_out_ptr + base_m + 3 * DH + offs, n3, mask=mask)

        u_out = bv + r0 * n0 + r1 * n1 + r2 * n2 + r3 * n3
        tl.store(u_out_ptr + base_d + offs, u_out, mask=mask)

    @triton.jit
    def _bc50_step_bwd_kernel(
        M_in_ptr,
        y_ptr,
        u_in_ptr,
        ctrl_g_ptr,
        b_ctrl_ptr,
        gamma_ptr,
        dM_out_ptr,
        du_out_ptr,
        dM_in_ptr,
        ddelta_ptr,
        dctrl_g_ptr,
        dgamma_buf_ptr,
        N,
        G,
        DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
        CTRL_STRIDE: tl.constexpr,
        R_OFFSET: tl.constexpr,
        NORM_P: tl.constexpr,
        NO_ROT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= N * G:
            return
        n = pid // G
        g = pid % G
        offs = tl.arange(0, BLOCK_D)
        mask = offs < DH

        base_m = pid * (4 * DH)
        base_d = pid * DH
        base_c = (g * N + n) * CTRL_STRIDE
        base_b = g * CTRL_STRIDE

        m0 = tl.load(M_in_ptr + base_m + 0 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(M_in_ptr + base_m + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(M_in_ptr + base_m + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m3 = tl.load(M_in_ptr + base_m + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32)

        dl = (tl.load(y_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
              - tl.load(u_in_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32))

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

        r0 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 0).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + R_OFFSET + 0).to(tl.float32))
        r1 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 1).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + R_OFFSET + 1).to(tl.float32))
        r2 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 2).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + R_OFFSET + 2).to(tl.float32))
        r3 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 3).to(tl.float32) + tl.load(b_ctrl_ptr + base_b + R_OFFSET + 3).to(tl.float32))

        n0 = g0 * b0 + w0 * dl_eff
        n1 = g1 * b1 + w1 * dl_eff
        n2 = g2 * b2 + w2 * dl_eff
        n3 = g3 * b3 + w3 * dl_eff

        du = tl.load(du_out_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        gn0 = tl.load(dM_out_ptr + base_m + 0 * DH + offs, mask=mask, other=0.0).to(tl.float32) + r0 * du
        gn1 = tl.load(dM_out_ptr + base_m + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32) + r1 * du
        gn2 = tl.load(dM_out_ptr + base_m + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32) + r2 * du
        gn3 = tl.load(dM_out_ptr + base_m + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32) + r3 * du

        # Zero unused read-head slice if CTRL_STRIDE == 20
        if CTRL_STRIDE == 20:
            other_off = 12 if R_OFFSET == 16 else 16
            tl.store(dctrl_g_ptr + base_c + other_off + 0, 0.0)
            tl.store(dctrl_g_ptr + base_c + other_off + 1, 0.0)
            tl.store(dctrl_g_ptr + base_c + other_off + 2, 0.0)
            tl.store(dctrl_g_ptr + base_c + other_off + 3, 0.0)

        tl.store(dctrl_g_ptr + base_c + R_OFFSET + 0, 0.5 * tl.sum(du * n0, axis=0))
        tl.store(dctrl_g_ptr + base_c + R_OFFSET + 1, 0.5 * tl.sum(du * n1, axis=0))
        tl.store(dctrl_g_ptr + base_c + R_OFFSET + 2, 0.5 * tl.sum(du * n2, axis=0))
        tl.store(dctrl_g_ptr + base_c + R_OFFSET + 3, 0.5 * tl.sum(du * n3, axis=0))

        tl.store(dctrl_g_ptr + base_c + 8,  0.5 * tl.sum(gn0 * dl_eff, axis=0))
        tl.store(dctrl_g_ptr + base_c + 9,  0.5 * tl.sum(gn1 * dl_eff, axis=0))
        tl.store(dctrl_g_ptr + base_c + 10, 0.5 * tl.sum(gn2 * dl_eff, axis=0))
        tl.store(dctrl_g_ptr + base_c + 11, 0.5 * tl.sum(gn3 * dl_eff, axis=0))

        # Exact Power-Norm backward for dl_eff = gamma_y * v_ms^(-p/2) * dl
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

    @triton.jit
    def _bc50_init_bank_kernel(
        h0_ptr,
        h0_hat_ptr,
        S_hat_ptr,
        N,
        DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid >= N:
            return
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < DH
        base_d = pid * DH
        base_s = pid * (5 * DH)

        hv = tl.load(h0_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        h_inv = tl.math.rsqrt(tl.sum(hv * hv, axis=0) / DH + 1e-5)
        h_norm = hv * h_inv
        tl.store(h0_hat_ptr + base_d + offs, h_norm, mask=mask)
        tl.store(S_hat_ptr + base_s + 0 * DH + offs, h_norm, mask=mask)
        zeros = tl.zeros([BLOCK_D], dtype=tl.float32)
        tl.store(S_hat_ptr + base_s + 1 * DH + offs, zeros, mask=mask)
        tl.store(S_hat_ptr + base_s + 2 * DH + offs, zeros, mask=mask)
        tl.store(S_hat_ptr + base_s + 3 * DH + offs, zeros, mask=mask)
        tl.store(S_hat_ptr + base_s + 4 * DH + offs, zeros, mask=mask)

    @triton.jit
    def _bc50_write_y_norm_kernel(
        y_ptr,
        S_hat_ptr,
        N,
        DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid >= N:
            return
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < DH
        base_d = pid * DH
        base_s = pid * (5 * DH)

        yv = tl.load(y_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        y_inv = tl.math.rsqrt(tl.sum(yv * yv, axis=0) / DH + 1e-5)
        tl.store(S_hat_ptr + base_s + 0 * DH + offs, yv * y_inv, mask=mask)

    @triton.jit
    def _bc50_step_infer_bank_kernel(
        M_in_ptr,
        y_ptr,
        u_in_ptr,
        base_ptr,
        ctrl_g_ptr,
        b_ctrl_ptr,
        gamma_ptr,
        h0_hat_ptr,
        M_out_ptr,
        u_out_ptr,
        S_hat_ptr,
        N,
        wrap_alpha,
        DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
        CTRL_STRIDE: tl.constexpr,
        R_OFFSET: tl.constexpr,
        NORM_P: tl.constexpr,
        NO_ROT: tl.constexpr,
        RESTORE_H0: tl.constexpr,
        HAS_WRAP_ALPHA: tl.constexpr,
    ):
        """G=1 inference-only fused cavity step + in-register CavityRMSNorm(M_out) bank update."""
        pid = tl.program_id(0).to(tl.int64)
        if pid >= N:
            return
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < DH

        base_m = pid * (4 * DH)
        base_d = pid * DH
        base_s = pid * (5 * DH)
        base_c = pid * CTRL_STRIDE

        m0 = tl.load(M_in_ptr + base_m + 0 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(M_in_ptr + base_m + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(M_in_ptr + base_m + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m3 = tl.load(M_in_ptr + base_m + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32)

        yv = tl.load(y_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        uv = tl.load(u_in_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        bv = tl.load(base_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_WRAP_ALPHA:
            bv = (bv + wrap_alpha * (yv - bv)).to(base_ptr.dtype.element_ty).to(tl.float32)
        dl = yv - uv

        gamma_y = tl.load(gamma_ptr).to(tl.float32)
        v_ms = tl.sum(dl * dl, axis=0) / DH + 1e-5
        scale = gamma_y * tl.exp(-0.5 * NORM_P * tl.log(v_ms))
        dl_eff = scale * dl

        if NO_ROT:
            b0, b1, b2, b3 = m0, m1, m2, m3
        else:
            t0 = tl.load(ctrl_g_ptr + base_c + 0).to(tl.float32) + tl.load(b_ctrl_ptr + 0).to(tl.float32)
            t1 = tl.load(ctrl_g_ptr + base_c + 1).to(tl.float32) + tl.load(b_ctrl_ptr + 1).to(tl.float32)
            t2 = tl.load(ctrl_g_ptr + base_c + 2).to(tl.float32) + tl.load(b_ctrl_ptr + 2).to(tl.float32)
            t3 = tl.load(ctrl_g_ptr + base_c + 3).to(tl.float32) + tl.load(b_ctrl_ptr + 3).to(tl.float32)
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

        g0 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 4).to(tl.float32) + tl.load(b_ctrl_ptr + 4).to(tl.float32))
        g1 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 5).to(tl.float32) + tl.load(b_ctrl_ptr + 5).to(tl.float32))
        g2 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 6).to(tl.float32) + tl.load(b_ctrl_ptr + 6).to(tl.float32))
        g3 = tl.sigmoid(tl.load(ctrl_g_ptr + base_c + 7).to(tl.float32) + tl.load(b_ctrl_ptr + 7).to(tl.float32))

        w0 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 8).to(tl.float32) + tl.load(b_ctrl_ptr + 8).to(tl.float32))
        w1 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 9).to(tl.float32) + tl.load(b_ctrl_ptr + 9).to(tl.float32))
        w2 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 10).to(tl.float32) + tl.load(b_ctrl_ptr + 10).to(tl.float32))
        w3 = 0.5 * (tl.load(ctrl_g_ptr + base_c + 11).to(tl.float32) + tl.load(b_ctrl_ptr + 11).to(tl.float32))

        r0 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 0).to(tl.float32) + tl.load(b_ctrl_ptr + R_OFFSET + 0).to(tl.float32))
        r1 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 1).to(tl.float32) + tl.load(b_ctrl_ptr + R_OFFSET + 1).to(tl.float32))
        r2 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 2).to(tl.float32) + tl.load(b_ctrl_ptr + R_OFFSET + 2).to(tl.float32))
        r3 = 0.5 * (tl.load(ctrl_g_ptr + base_c + R_OFFSET + 3).to(tl.float32) + tl.load(b_ctrl_ptr + R_OFFSET + 3).to(tl.float32))

        n0 = g0 * b0 + w0 * dl_eff
        n1 = g1 * b1 + w1 * dl_eff
        n2 = g2 * b2 + w2 * dl_eff
        n3 = g3 * b3 + w3 * dl_eff

        tl.store(M_out_ptr + base_m + 0 * DH + offs, n0, mask=mask)
        tl.store(M_out_ptr + base_m + 1 * DH + offs, n1, mask=mask)
        tl.store(M_out_ptr + base_m + 2 * DH + offs, n2, mask=mask)
        tl.store(M_out_ptr + base_m + 3 * DH + offs, n3, mask=mask)

        u_out = bv + r0 * n0 + r1 * n1 + r2 * n2 + r3 * n3
        tl.store(u_out_ptr + base_d + offs, u_out, mask=mask)

        # In-register CavityRMSNorm(M_out) matching post-store BF16/FP16 quantization bit-for-bit!
        m_dtype = M_out_ptr.dtype.element_ty
        m0_q = n0.to(m_dtype).to(tl.float32)
        m1_q = n1.to(m_dtype).to(tl.float32)
        m2_q = n2.to(m_dtype).to(tl.float32)
        m3_q = n3.to(m_dtype).to(tl.float32)
        ms = (
            tl.sum(m0_q * m0_q, axis=0)
            + tl.sum(m1_q * m1_q, axis=0)
            + tl.sum(m2_q * m2_q, axis=0)
            + tl.sum(m3_q * m3_q, axis=0)
        ) / (4.0 * DH)
        m_inv = tl.math.rsqrt(ms + 1e-2)
        tl.store(S_hat_ptr + base_s + 1 * DH + offs, m0_q * m_inv, mask=mask)
        tl.store(S_hat_ptr + base_s + 2 * DH + offs, m1_q * m_inv, mask=mask)
        tl.store(S_hat_ptr + base_s + 3 * DH + offs, m2_q * m_inv, mask=mask)
        tl.store(S_hat_ptr + base_s + 4 * DH + offs, m3_q * m_inv, mask=mask)
        if RESTORE_H0:
            h0v = tl.load(h0_hat_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(S_hat_ptr + base_s + 0 * DH + offs, h0v, mask=mask)



class _BC50NormPackFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, M):
        y = y.contiguous()
        M = M.contiguous()
        N, G, DH = y.shape
        BLOCK_D = triton.next_power_of_2(DH)
        Z = torch.empty((G, N, 5 * DH), device=y.device, dtype=y.dtype)
        _bc50_norm_pack_fwd_kernel[(N * G,)](y, M, Z, N, G, DH=DH, BLOCK_D=BLOCK_D)
        ctx.save_for_backward(y, M)
        ctx.meta = (DH, BLOCK_D)
        return Z

    @staticmethod
    def backward(ctx, dZ):
        y, M = ctx.saved_tensors
        DH, BLOCK_D = ctx.meta
        N, G, _ = y.shape
        dZ = dZ.contiguous()
        dy = torch.empty_like(y)
        dM = torch.empty_like(M)
        _bc50_norm_pack_bwd_kernel[(N * G,)](y, M, dZ, dy, dM, N, G, DH=DH, BLOCK_D=BLOCK_D)
        return dy, dM


class _BC50StepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M_in, y, u_in, base_next, ctrl_g, b_ctrl, gamma_y, use_coda, norm_p, no_rot):
        M_in = M_in.contiguous()
        y = y.contiguous()
        u_in = u_in.contiguous()
        base_next = base_next.contiguous()
        ctrl_g = ctrl_g.contiguous()
        b_ctrl = b_ctrl.contiguous()
        gamma_y = gamma_y.contiguous()
        N, G, S, DH = M_in.shape
        assert S == 4
        BLOCK_D = triton.next_power_of_2(DH)
        ctrl_stride = ctrl_g.shape[-1]
        r_offset = 16 if use_coda else 12
        M_out = torch.empty_like(M_in)
        u_out = torch.empty_like(y)
        _bc50_step_fwd_kernel[(N * G,)](
            M_in, y, u_in, base_next, ctrl_g, b_ctrl, gamma_y, M_out, u_out,
            N, G, DH=DH, BLOCK_D=BLOCK_D, CTRL_STRIDE=ctrl_stride, R_OFFSET=r_offset,
            NORM_P=float(norm_p), NO_ROT=bool(no_rot),
        )
        ctx.save_for_backward(M_in, y, u_in, ctrl_g, b_ctrl, gamma_y)
        ctx.meta = (BLOCK_D, ctrl_stride, r_offset, float(norm_p), bool(no_rot))
        return M_out, u_out

    @staticmethod
    def backward(ctx, dM_out, du_out):
        M_in, y, u_in, ctrl_g, b_ctrl, gamma_y = ctx.saved_tensors
        BLOCK_D, ctrl_stride, r_offset, norm_p, no_rot = ctx.meta
        N, G, _, DH = M_in.shape
        dM_out = dM_out.contiguous()
        du_out = du_out.contiguous()
        dM_in = torch.empty_like(M_in)
        ddelta = torch.empty_like(y)
        dctrl_g = torch.empty_like(ctrl_g)
        dgamma_buf = torch.empty((N * G,), device=y.device, dtype=torch.float32)
        _bc50_step_bwd_kernel[(N * G,)](
            M_in, y, u_in, ctrl_g, b_ctrl, gamma_y, dM_out, du_out,
            dM_in, ddelta, dctrl_g, dgamma_buf,
            N, G, DH=DH, BLOCK_D=BLOCK_D, CTRL_STRIDE=ctrl_stride, R_OFFSET=r_offset,
            NORM_P=norm_p, NO_ROT=no_rot,
        )
        db_ctrl = dctrl_g.float().sum(dim=1).to(b_ctrl.dtype)
        dgamma_y = dgamma_buf.sum().view_as(gamma_y).to(gamma_y.dtype)
        return dM_in, ddelta, -ddelta, du_out, dctrl_g, db_ctrl, dgamma_y, None, None, None


def _norm_pack_z(y: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """Pack [RMSNorm(y), CavityRMSNorm(M)] into (G, N, 5*DH) matching y.dtype."""
    N, G, DH = y.shape
    acc_dt = torch.float64 if y.dtype == torch.float64 else torch.float32
    yf = y.to(acc_dt)
    y_norm = yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 1e-5)
    mf = M.to(acc_dt)
    m_norm = mf * torch.rsqrt(mf.square().mean(dim=(-2, -1), keepdim=True) + 1e-2)
    Z = torch.cat([y_norm.unsqueeze(2), m_norm], dim=2).reshape(N, G, 5 * DH).transpose(0, 1).to(y.dtype)
    return Z


def bc50_fused_forward(
    M: torch.Tensor,
    y: torch.Tensor,
    u_in: torch.Tensor,
    base_next: torch.Tensor,
    W_ctrl: torch.Tensor,
    b_ctrl: torch.Tensor,
    gamma_y: torch.Tensor,
    use_coda: bool = False,
    norm_p: float = 0.50,
    no_rot: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    Z = _BC50NormPackFn.apply(y, M)  # (G, N, 5*DH) single fused Triton kernel!
    if Z.shape[0] == 1:
        ctrl_g = torch.matmul(Z[0], W_ctrl[0].to(Z.dtype)).unsqueeze(0)  # Single cuBLAS GEMM!
    else:
        ctrl_g = torch.bmm(Z, W_ctrl.to(Z.dtype))
    return _BC50StepFn.apply(M, y, u_in, base_next, ctrl_g, b_ctrl, gamma_y, use_coda, float(norm_p), bool(no_rot))


def bc50_init_bank_infer(h0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inference-only P1 bank init: computes RMSNorm(h0) ONCE into `h0_hat` & `S_hat[:, 0]`, zeros `S_hat[:, 1:5]`."""
    DH = h0.shape[-1]
    h0_2d = h0.reshape(-1, DH)
    if not h0_2d.is_contiguous():
        h0_2d = h0_2d.contiguous()
    N = h0_2d.shape[0]
    h0_hat = torch.empty((N, DH), device=h0.device, dtype=h0.dtype)
    S_hat = torch.empty((N, 5, DH), device=h0.device, dtype=h0.dtype)
    if N == 0:
        return h0_hat, S_hat
    if HAS_TRITON and h0_2d.is_cuda and h0_2d.dtype != torch.float64:
        BLOCK_D = triton.next_power_of_2(DH)
        _bc50_init_bank_kernel[(N,)](h0_2d, h0_hat, S_hat, N, DH=DH, BLOCK_D=BLOCK_D)
        return h0_hat, S_hat
    acc_dt = torch.float64 if h0_2d.dtype == torch.float64 else torch.float32
    hf = h0_2d.to(acc_dt)
    h_norm = (hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + 1e-5)).to(h0.dtype)
    h0_hat.copy_(h_norm)
    S_hat[:, 0].copy_(h_norm)
    S_hat[:, 1:5].zero_()
    return h0_hat, S_hat


def bc50_fused_step_infer_bank(
    M: torch.Tensor,
    y: torch.Tensor,
    u_in: torch.Tensor,
    base_next: torch.Tensor,
    W_ctrl_0: torch.Tensor,
    b_eff: torch.Tensor,
    gamma_y: torch.Tensor,
    h0_hat: torch.Tensor,
    S_hat: torch.Tensor,
    use_coda: bool = False,
    norm_p: float = 0.50,
    no_rot: bool = False,
    wrap_alpha: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inference-only G=1 P0+P1 fused cavity step + in-place `S_hat` update (ZERO redundant M norm, ZERO build_bank).

    Expects `S_hat[:, 1:5] == CavityRMSNorm(M)` on entry; temporarily writes `RMSNorm(y)` into `S_hat[:, 0]`
    for the single `S_hat.view(N, 5*DH) @ W_ctrl_0` GEMM, then updates `S_hat[:, 1:5] = CavityRMSNorm(M_out)`
    in-register and restores `S_hat[:, 0] = h0_hat`. 100% CUDA-graph safe, zero autograd overhead.
    """
    N, G, S, DH = M.shape
    assert G == 1 and S == 4
    if N == 0:
        return torch.empty_like(M), torch.empty_like(y)
    if HAS_TRITON and M.is_cuda and M.dtype != torch.float64:
        if not M.is_contiguous():
            M = M.contiguous()
        if not y.is_contiguous():
            y = y.contiguous()
        if not u_in.is_contiguous():
            u_in = u_in.contiguous()
        if not base_next.is_contiguous():
            base_next = base_next.contiguous()
        if not S_hat.is_contiguous():
            S_hat = S_hat.contiguous()
        if not h0_hat.is_contiguous():
            h0_hat = h0_hat.contiguous()
        BLOCK_D = triton.next_power_of_2(DH)
        _bc50_write_y_norm_kernel[(N,)](y, S_hat, N, DH=DH, BLOCK_D=BLOCK_D)
        w0 = W_ctrl_0 if W_ctrl_0.dtype == S_hat.dtype else W_ctrl_0.to(S_hat.dtype)
        ctrl_g = torch.matmul(S_hat.view(N, 5 * DH), w0)  # (N, ctrl_dim)
        ctrl_stride = ctrl_g.shape[-1]
        r_offset = 16 if use_coda else 12
        M_out = torch.empty_like(M)
        u_out = torch.empty_like(y)
        _bc50_step_infer_bank_kernel[(N,)](
            M, y, u_in, base_next, ctrl_g, b_eff, gamma_y, h0_hat,
            M_out, u_out, S_hat,
            N, float(wrap_alpha), DH=DH, BLOCK_D=BLOCK_D, CTRL_STRIDE=ctrl_stride, R_OFFSET=r_offset,
            NORM_P=float(norm_p), NO_ROT=bool(no_rot), RESTORE_H0=True,
            HAS_WRAP_ALPHA=(float(wrap_alpha) != 0.0),
        )
        return M_out, u_out
    if float(wrap_alpha) != 0.0:
        acc_w = torch.float64 if base_next.dtype == torch.float64 else torch.float32
        base_next = (base_next.to(acc_w) + float(wrap_alpha) * (y.to(acc_w) - base_next.to(acc_w))).to(base_next.dtype)
    M_out, u_out = bc50_ref_forward(
        M, y, u_in, base_next, W_ctrl_0.unsqueeze(0), b_eff, gamma_y,
        use_coda=use_coda, norm_p=norm_p, no_rot=no_rot,
    )
    acc_dt = torch.float64 if M_out.dtype == torch.float64 else torch.float32
    mf = M_out.to(acc_dt)
    m_norm = (mf * torch.rsqrt(mf.square().mean(dim=(-2, -1), keepdim=True) + 1e-2)).to(S_hat.dtype)
    S_hat[:, 0].copy_(h0_hat)
    S_hat[:, 1:5].copy_(m_norm.view(N, 4, DH))
    return M_out, u_out


def bc50_ref_forward(
    M: torch.Tensor,
    y: torch.Tensor,
    u_in: torch.Tensor,
    base_next: torch.Tensor,
    W_ctrl: torch.Tensor,
    b_ctrl: torch.Tensor,
    gamma_y: torch.Tensor,
    use_coda: bool = False,
    norm_p: float = 0.50,
    no_rot: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dt = y.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    Z = _norm_pack_z(y, M)
    ctrl = torch.bmm(Z, W_ctrl.to(dt)).transpose(0, 1).to(acc_dt) + b_ctrl.to(acc_dt).unsqueeze(0)
    if no_rot:
        rot = M.to(acc_dt)
    else:
        t = ctrl[..., 0:4]
        m0, m1, m2, m3 = M.to(acc_dt).unbind(dim=2)
        c0, s0 = torch.cos(t[..., 0:1]), torch.sin(t[..., 0:1])
        c1, s1 = torch.cos(t[..., 1:2]), torch.sin(t[..., 1:2])
        a0, a1 = c0 * m0 - s0 * m1, s0 * m0 + c0 * m1
        a2, a3 = c1 * m2 - s1 * m3, s1 * m2 + c1 * m3
        c2, s2 = torch.cos(t[..., 2:3]), torch.sin(t[..., 2:3])
        c3, s3 = torch.cos(t[..., 3:4]), torch.sin(t[..., 3:4])
        rot = torch.stack((c2 * a0 - s2 * a2, c3 * a1 - s3 * a3, s2 * a0 + c2 * a2, s3 * a1 + c3 * a3), dim=2)
    g = torch.sigmoid(ctrl[..., 4:8])
    w = 0.5 * ctrl[..., 8:12]
    r = 0.5 * (ctrl[..., 16:20] if use_coda else ctrl[..., 12:16])
    dl = y.to(acc_dt) - u_in.to(acc_dt)
    rms_dl = dl.square().mean(dim=-1, keepdim=True).add(1e-5).sqrt()
    dl_eff = gamma_y.to(acc_dt) * dl / rms_dl.pow(float(norm_p))
    M_out = g.unsqueeze(-1) * rot + w.unsqueeze(-1) * dl_eff.unsqueeze(2)
    u_out = base_next.to(acc_dt) + (r.unsqueeze(-1) * M_out).sum(dim=2)
    return M_out.to(dt), u_out.to(dt)


class ButterflyCavity50Block(nn.Module):
    """BC-5.0: Zero-Group (G=1) Power-Norm Contractive SO(4) Butterfly Cavity Block."""

    def __init__(
        self,
        hidden_size: int,
        groups: int = 1,
        has_coda: bool = False,
        init_theta: float = math.pi / 8.0,
        init_gamma: float = 0.90,
        init_read: float = 0.05,
        norm_p: float = 0.50,
        no_rot: bool = False,
    ) -> None:
        super().__init__()
        assert hidden_size % groups == 0
        self.hidden_size = int(hidden_size)
        self.groups = int(groups)
        self.dh = self.hidden_size // self.groups
        self.has_coda = bool(has_coda)
        self.ctrl_dim = 20 if self.has_coda else 16
        self.init_theta = float(init_theta)
        self.init_gamma = float(init_gamma)
        self.init_read = float(init_read)
        self.norm_p = float(norm_p)
        self.no_rot = bool(no_rot)

        self.W_ctrl = nn.Parameter(torch.zeros(self.groups, 5 * self.dh, self.ctrl_dim))
        self.b_ctrl = nn.Parameter(torch.zeros(self.groups, self.ctrl_dim))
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
        self.b_ctrl[:, 12:16] = self.init_read
        if self.has_coda:
            self.b_ctrl[:, 16:20] = self.init_read

    def forward(
        self,
        M: torch.Tensor,
        y: torch.Tensor,
        u_in: torch.Tensor,
        base_next: torch.Tensor,
        use_coda: bool = False,
        b_offset: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b_eff = self.b_ctrl
        if b_offset is not None:
            if b_offset.shape[-1] < b_eff.shape[-1]:
                b_offset = torch.nn.functional.pad(b_offset, (0, b_eff.shape[-1] - b_offset.shape[-1]))
            acc_dt = torch.float64 if M.dtype == torch.float64 else torch.float32
            b_eff = b_eff.to(acc_dt) + b_offset.to(acc_dt)
        if HAS_TRITON and M.is_cuda and M.shape[2] == 4 and M.dtype != torch.float64:
            return bc50_fused_forward(
                M, y, u_in, base_next, self.W_ctrl, b_eff, self.gamma_y,
                use_coda=use_coda, norm_p=self.norm_p, no_rot=self.no_rot,
            )
        return bc50_ref_forward(
            M, y, u_in, base_next, self.W_ctrl, b_eff, self.gamma_y,
            use_coda=use_coda, norm_p=self.norm_p, no_rot=self.no_rot,
        )
