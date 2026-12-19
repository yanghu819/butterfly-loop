"""Fused 1-kernel Triton inference cavity + in-register CavityRMSNorm(M_out) bank update for BC-10 CleanButterflyRes.

Eliminates ~1,200 unfused eager PyTorch CUDA kernel launches/step in MiniSGL decode by fusing:
  - Static (`MODE=0`), Geo-Gate (`MODE=1`, BC-10E, ZERO H-dim GEMM!), Dynamic-Y (`MODE=3` small-N / `MODE=2` large-N, BC-10D/F),
    and Shared-Bank (`MODE=2`, BC-10H) controller evaluation
  - Optional `theta_scale` around `init_theta`
  - Exact 2-stage SO(4) Givens butterfly rotation
  - Exact SqrtNorm (p=0.5) write delta `delta * (mean(delta^2) + 1e-5)^(-0.25)`
  - Cavity update `M_out = sigmoid(a) * rot + 0.5 * w * delta_eff`
  - Readout `u_out = base_next + sum_s (0.5 * r_s * M_out_s)` (or pass-through when `UNIFIED_READ=True`)
  - In-register post-quantization `CavityRMSNorm(M_out)` written directly into `S_hat[:, 1:5]`

100% CUDA-Graph safe (zero host-device syncs, static shapes per graph capture).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _bc10_rmsnorm_f32_kernel(
        x_ptr,
        out_ptr,
        N,
        DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid >= N:
            return
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < DH
        base = pid * DH
        xv = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(xv * xv, axis=0) / DH + 1e-5
        tl.store(out_ptr + base + offs, xv * tl.math.rsqrt(ms), mask=mask)

    @triton.jit
    def _geo_ctrl_j(c_ptr, w_ptr, gm0, gm1, gm2, gm3, j: tl.constexpr, C: tl.constexpr):
        return (
            tl.load(c_ptr + j).to(tl.float32)
            + gm0 * tl.load(w_ptr + 0 * C + j).to(tl.float32)
            + gm1 * tl.load(w_ptr + 1 * C + j).to(tl.float32)
            + gm2 * tl.load(w_ptr + 2 * C + j).to(tl.float32)
            + gm3 * tl.load(w_ptr + 3 * C + j).to(tl.float32)
        )

    @triton.jit
    def _wy_ctrl_j(c_ptr, wy_t_ptr, y_hat, offs, mask, j: tl.constexpr, DH: tl.constexpr):
        wj = tl.load(wy_t_ptr + j * DH + offs, mask=mask, other=0.0).to(tl.float32)
        return tl.load(c_ptr + j).to(tl.float32) + tl.sum(y_hat * wj, axis=0)

    @triton.jit
    def _bc10_cavity_infer_bank_kernel(
        M_in_ptr,
        y_ptr,
        u_in_ptr,
        base_ptr,
        c_static_ptr,
        aux_ptr,  # MODE=1: W_geo [4, C] f32 | MODE=2: ctrl_dyn [N, C] f32 | MODE=3: W_y_T [C, D] f32 | MODE=0: dummy
        M_out_ptr,
        u_out_ptr,
        S_hat_ptr,
        N,
        theta_scale,
        init_theta,
        DH: tl.constexpr,
        BLOCK_D: tl.constexpr,
        CTRL_DIM: tl.constexpr,  # 16 (standard) or 12 (unified_read)
        MODE: tl.constexpr,  # 0=static, 1=geo_gate, 2=ext_ctrl_dyn, 3=inline_W_y_T
        UNIFIED_READ: tl.constexpr,
        USE_THETA_SCALE: tl.constexpr,
    ):
        """1-kernel fused BC-10 SO(4) cavity update + in-register CavityRMSNorm(M_out) bank update."""
        pid = tl.program_id(0).to(tl.int64)
        if pid >= N:
            return
        offs = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = offs < DH

        base_m = pid * (4 * DH)
        base_d = pid * DH
        base_s = pid * (5 * DH)

        yv = tl.load(y_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        uv = tl.load(u_in_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)

        r0_c = 0.0
        r1_c = 0.0
        r2_c = 0.0
        r3_c = 0.0

        # Evaluate 16 (or 12) controller scalars
        if MODE == 1:
            # BC-10E geo_gate: match BF16/FP16 y_hat_t and torch.bmm(m_hat_t, y_hat_t) quantization
            y_dtype = y_ptr.dtype.element_ty
            y_ms = tl.sum(yv * yv, axis=0) / DH + 1e-5
            y_hat_q = (yv * tl.math.rsqrt(y_ms)).to(y_dtype).to(tl.float32)
            mh0 = tl.load(S_hat_ptr + base_s + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32)
            mh1 = tl.load(S_hat_ptr + base_s + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32)
            mh2 = tl.load(S_hat_ptr + base_s + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32)
            mh3 = tl.load(S_hat_ptr + base_s + 4 * DH + offs, mask=mask, other=0.0).to(tl.float32)
            inv_d = 1.0 / DH
            gm0 = tl.sum(mh0 * y_hat_q, axis=0).to(y_dtype).to(tl.float32) * inv_d
            gm1 = tl.sum(mh1 * y_hat_q, axis=0).to(y_dtype).to(tl.float32) * inv_d
            gm2 = tl.sum(mh2 * y_hat_q, axis=0).to(y_dtype).to(tl.float32) * inv_d
            gm3 = tl.sum(mh3 * y_hat_q, axis=0).to(y_dtype).to(tl.float32) * inv_d

            t0 = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 0, CTRL_DIM)
            t1 = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 1, CTRL_DIM)
            t2 = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 2, CTRL_DIM)
            t3 = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 3, CTRL_DIM)
            a0_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 4, CTRL_DIM)
            a1_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 5, CTRL_DIM)
            a2_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 6, CTRL_DIM)
            a3_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 7, CTRL_DIM)
            w0_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 8, CTRL_DIM)
            w1_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 9, CTRL_DIM)
            w2_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 10, CTRL_DIM)
            w3_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 11, CTRL_DIM)
            if not UNIFIED_READ:
                r0_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 12, CTRL_DIM)
                r1_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 13, CTRL_DIM)
                r2_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 14, CTRL_DIM)
                r3_c = _geo_ctrl_j(c_static_ptr, aux_ptr, gm0, gm1, gm2, gm3, 15, CTRL_DIM)
        elif MODE == 3:
            # BC-10D/F dynamic_y small-N inline W_y_T: 1 single kernel, zero cuBLAS launch, W_y_T in L2!
            y_ms = tl.sum(yv * yv, axis=0) / DH + 1e-5
            y_hat = yv * tl.math.rsqrt(y_ms)
            t0 = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 0, DH)
            t1 = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 1, DH)
            t2 = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 2, DH)
            t3 = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 3, DH)
            a0_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 4, DH)
            a1_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 5, DH)
            a2_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 6, DH)
            a3_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 7, DH)
            w0_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 8, DH)
            w1_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 9, DH)
            w2_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 10, DH)
            w3_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 11, DH)
            if not UNIFIED_READ:
                r0_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 12, DH)
                r1_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 13, DH)
                r2_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 14, DH)
                r3_c = _wy_ctrl_j(c_static_ptr, aux_ptr, y_hat, offs, mask, 15, DH)
        elif MODE == 2:
            # External precomputed ctrl_dyn [N, C] (large-N dynamic_y prefill or BC-10H shared_bank_gate)
            base_c = pid * CTRL_DIM
            t0 = tl.load(c_static_ptr + 0).to(tl.float32) + tl.load(aux_ptr + base_c + 0).to(tl.float32)
            t1 = tl.load(c_static_ptr + 1).to(tl.float32) + tl.load(aux_ptr + base_c + 1).to(tl.float32)
            t2 = tl.load(c_static_ptr + 2).to(tl.float32) + tl.load(aux_ptr + base_c + 2).to(tl.float32)
            t3 = tl.load(c_static_ptr + 3).to(tl.float32) + tl.load(aux_ptr + base_c + 3).to(tl.float32)
            a0_c = tl.load(c_static_ptr + 4).to(tl.float32) + tl.load(aux_ptr + base_c + 4).to(tl.float32)
            a1_c = tl.load(c_static_ptr + 5).to(tl.float32) + tl.load(aux_ptr + base_c + 5).to(tl.float32)
            a2_c = tl.load(c_static_ptr + 6).to(tl.float32) + tl.load(aux_ptr + base_c + 6).to(tl.float32)
            a3_c = tl.load(c_static_ptr + 7).to(tl.float32) + tl.load(aux_ptr + base_c + 7).to(tl.float32)
            w0_c = tl.load(c_static_ptr + 8).to(tl.float32) + tl.load(aux_ptr + base_c + 8).to(tl.float32)
            w1_c = tl.load(c_static_ptr + 9).to(tl.float32) + tl.load(aux_ptr + base_c + 9).to(tl.float32)
            w2_c = tl.load(c_static_ptr + 10).to(tl.float32) + tl.load(aux_ptr + base_c + 10).to(tl.float32)
            w3_c = tl.load(c_static_ptr + 11).to(tl.float32) + tl.load(aux_ptr + base_c + 11).to(tl.float32)
            if not UNIFIED_READ:
                r0_c = tl.load(c_static_ptr + 12).to(tl.float32) + tl.load(aux_ptr + base_c + 12).to(tl.float32)
                r1_c = tl.load(c_static_ptr + 13).to(tl.float32) + tl.load(aux_ptr + base_c + 13).to(tl.float32)
                r2_c = tl.load(c_static_ptr + 14).to(tl.float32) + tl.load(aux_ptr + base_c + 14).to(tl.float32)
                r3_c = tl.load(c_static_ptr + 15).to(tl.float32) + tl.load(aux_ptr + base_c + 15).to(tl.float32)
        else:
            # MODE == 0: Static BC-10A/B/C/G
            t0 = tl.load(c_static_ptr + 0).to(tl.float32)
            t1 = tl.load(c_static_ptr + 1).to(tl.float32)
            t2 = tl.load(c_static_ptr + 2).to(tl.float32)
            t3 = tl.load(c_static_ptr + 3).to(tl.float32)
            a0_c = tl.load(c_static_ptr + 4).to(tl.float32)
            a1_c = tl.load(c_static_ptr + 5).to(tl.float32)
            a2_c = tl.load(c_static_ptr + 6).to(tl.float32)
            a3_c = tl.load(c_static_ptr + 7).to(tl.float32)
            w0_c = tl.load(c_static_ptr + 8).to(tl.float32)
            w1_c = tl.load(c_static_ptr + 9).to(tl.float32)
            w2_c = tl.load(c_static_ptr + 10).to(tl.float32)
            w3_c = tl.load(c_static_ptr + 11).to(tl.float32)
            if not UNIFIED_READ:
                r0_c = tl.load(c_static_ptr + 12).to(tl.float32)
                r1_c = tl.load(c_static_ptr + 13).to(tl.float32)
                r2_c = tl.load(c_static_ptr + 14).to(tl.float32)
                r3_c = tl.load(c_static_ptr + 15).to(tl.float32)

        if USE_THETA_SCALE:
            t0 = init_theta + theta_scale * (t0 - init_theta)
            t1 = init_theta + theta_scale * (t1 - init_theta)
            t2 = init_theta + theta_scale * (t2 - init_theta)
            t3 = init_theta + theta_scale * (t3 - init_theta)

        # Load cavity state M_in [4, DH]
        m0 = tl.load(M_in_ptr + base_m + 0 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m1 = tl.load(M_in_ptr + base_m + 1 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(M_in_ptr + base_m + 2 * DH + offs, mask=mask, other=0.0).to(tl.float32)
        m3 = tl.load(M_in_ptr + base_m + 3 * DH + offs, mask=mask, other=0.0).to(tl.float32)

        # Exact 2-stage SO(4) Givens butterfly rotation
        c0, s0 = tl.cos(t0), tl.sin(t0)
        c1, s1 = tl.cos(t1), tl.sin(t1)
        a0 = c0 * m0 - s0 * m1
        a1 = s0 * m0 + c0 * m1
        a2 = c1 * m2 - s1 * m3
        a3 = s1 * m2 + c1 * m3
        c2, s2 = tl.cos(t2), tl.sin(t2)
        c3, s3 = tl.cos(t3), tl.sin(t3)
        b0 = c2 * a0 - s2 * a2
        b1 = c3 * a1 - s3 * a3
        b2 = s2 * a0 + c2 * a2
        b3 = s3 * a1 + c3 * a3

        # Exact SqrtNorm (p=0.5) write delta: delta * (mean(delta^2) + 1e-5)^(-0.25)
        dl = yv - uv
        v_ms = tl.sum(dl * dl, axis=0) / DH + 1e-5
        dl_eff = dl * tl.math.rsqrt(tl.sqrt(v_ms))

        g0 = tl.sigmoid(a0_c)
        g1 = tl.sigmoid(a1_c)
        g2 = tl.sigmoid(a2_c)
        g3 = tl.sigmoid(a3_c)
        w0 = 0.5 * w0_c
        w1 = 0.5 * w1_c
        w2 = 0.5 * w2_c
        w3 = 0.5 * w3_c

        n0 = g0 * b0 + w0 * dl_eff
        n1 = g1 * b1 + w1 * dl_eff
        n2 = g2 * b2 + w2 * dl_eff
        n3 = g3 * b3 + w3 * dl_eff

        tl.store(M_out_ptr + base_m + 0 * DH + offs, n0, mask=mask)
        tl.store(M_out_ptr + base_m + 1 * DH + offs, n1, mask=mask)
        tl.store(M_out_ptr + base_m + 2 * DH + offs, n2, mask=mask)
        tl.store(M_out_ptr + base_m + 3 * DH + offs, n3, mask=mask)

        if not UNIFIED_READ:
            bv = tl.load(base_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
            u_out = bv + (0.5 * r0_c) * n0 + (0.5 * r1_c) * n1 + (0.5 * r2_c) * n2 + (0.5 * r3_c) * n3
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


def clean_butterfly_cavity_infer_bank(
    M_in: torch.Tensor,
    y: torch.Tensor,
    u_in: torch.Tensor,
    base_next: torch.Tensor,
    S_hat: torch.Tensor,
    c_static_f32: torch.Tensor,
    *,
    unified_read: bool = False,
    W_y_f32: Optional[torch.Tensor] = None,
    W_y_T_f32: Optional[torch.Tensor] = None,
    W_geo_f32: Optional[torch.Tensor] = None,
    A_slot_f32: Optional[torch.Tensor] = None,
    theta_scale: float = 1.0,
    init_theta: float = 0.0,
    M_out: Optional[torch.Tensor] = None,
    u_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-kernel Triton BC-10 SO(4) cavity step + in-place S_hat[:, 1:5] bank update.

    Updates `S_hat[:, 1:5]` in-place (`S_hat[:, 0]` is preserved untouched from `bc50_init_bank_infer`).
    Returns `(M_out, u_out)`.
    """
    N, S, D = M_in.shape
    assert S == 4, f"Fused BC-10 Triton kernel requires S=4, got {S}"
    assert HAS_TRITON and M_in.is_cuda and M_in.dtype != torch.float64 and y.dtype != torch.float64

    if not M_in.is_contiguous():
        M_in = M_in.contiguous()
    if not y.is_contiguous():
        y = y.contiguous()
    if not u_in.is_contiguous():
        u_in = u_in.contiguous()
    if not base_next.is_contiguous():
        base_next = base_next.contiguous()
    if not S_hat.is_contiguous():
        S_hat = S_hat.contiguous()

    if M_out is None:
        M_out = torch.empty_like(M_in)
    if unified_read:
        u_out_t = base_next
    else:
        u_out_t = torch.empty_like(y) if u_out is None else u_out

    if N == 0:
        return M_out, u_out_t

    BLOCK_D = triton.next_power_of_2(D)
    ctrl_dim = 12 if unified_read else 16
    use_theta_scale = float(theta_scale) != 1.0

    if W_geo_f32 is not None and W_y_f32 is None:
        # BC-10E: pure 1-kernel geo_gate, zero H-dim GEMM!
        mode = 1
        aux = W_geo_f32
    elif W_y_f32 is not None and A_slot_f32 is None and W_geo_f32 is None:
        # BC-10D/F: dynamic_y
        if N <= 128 and W_y_T_f32 is not None:
            # Small-N decode: 1 single kernel with inline W_y_T in L2 cache!
            mode = 3
            aux = W_y_T_f32
        else:
            # Large-N prefill: 1 Triton RMSNorm + 1 cuBLAS GEMM + 1 fused cavity+bank kernel
            y_hat_f32 = torch.empty((N, D), device=y.device, dtype=torch.float32)
            _bc10_rmsnorm_f32_kernel[(N,)](y, y_hat_f32, N, DH=D, BLOCK_D=BLOCK_D)
            aux = torch.mm(y_hat_f32, W_y_f32)
            mode = 2
    elif W_y_f32 is not None and A_slot_f32 is not None:
        # BC-10H: shared_bank_gate (W_y + A_slot, optional W_geo)
        dt = y.dtype
        y_hat_f32 = torch.empty((N, D), device=y.device, dtype=torch.float32)
        _bc10_rmsnorm_f32_kernel[(N,)](y, y_hat_f32, N, DH=D, BLOCK_D=BLOCK_D)
        y_hat_t = y_hat_f32.to(dt)
        w_t = W_y_f32.to(dt)
        ctrl_dyn = torch.mm(y_hat_t, w_t).float() * A_slot_f32[0]
        m_hat_t = S_hat[:, 1:5]
        for s_i in range(4):
            ctrl_dyn = ctrl_dyn + torch.mm(m_hat_t[:, s_i, :], w_t).float() * A_slot_f32[s_i + 1]
        if W_geo_f32 is not None:
            g_match = torch.bmm(m_hat_t, y_hat_t.unsqueeze(-1)).squeeze(-1).float() * (1.0 / float(D))
            ctrl_dyn = ctrl_dyn + torch.mm(g_match, W_geo_f32)
        aux = ctrl_dyn.contiguous()
        mode = 2
    elif W_y_f32 is not None and W_geo_f32 is not None:
        # Combined dynamic_y + geo_gate
        dt = y.dtype
        y_hat_f32 = torch.empty((N, D), device=y.device, dtype=torch.float32)
        _bc10_rmsnorm_f32_kernel[(N,)](y, y_hat_f32, N, DH=D, BLOCK_D=BLOCK_D)
        ctrl_dyn = torch.mm(y_hat_f32, W_y_f32)
        g_match = torch.bmm(S_hat[:, 1:5], y_hat_f32.to(dt).unsqueeze(-1)).squeeze(-1).float() * (1.0 / float(D))
        aux = (ctrl_dyn + torch.mm(g_match, W_geo_f32)).contiguous()
        mode = 2
    else:
        # Static BC-10A/B/C/G
        mode = 0
        aux = c_static_f32

    _bc10_cavity_infer_bank_kernel[(N,)](
        M_in,
        y,
        u_in,
        base_next,
        c_static_f32,
        aux,
        M_out,
        u_out_t,
        S_hat,
        N,
        float(theta_scale),
        float(init_theta),
        DH=D,
        BLOCK_D=BLOCK_D,
        CTRL_DIM=ctrl_dim,
        MODE=mode,
        UNIFIED_READ=bool(unified_read),
        USE_THETA_SCALE=use_theta_scale,
    )
    return M_out, u_out_t
