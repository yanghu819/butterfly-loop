"""BC-8.0 Family (`BC-8.0`, `BC-8.0-Lite`, `BC-8.0-Atom`): Single Shared Every-Layer SO(4) Cavity + Fused Triton 6-Slot Reads.

Supports both verified 6-slot Softmax read primitives:
  - Mode A (`bc8_cosine_read = False`, `BC-8.0`): reuses exact verified `_BC7SM6Fn` (1D `p_sub, q_sub`, `K_slots [6, D]`).
  - Mode B (`bc8_cosine_read = True`, `BC-8.0-Lite` & `BC-8.0-Atom`): Parameter-Free Cosine Cross-Attention
    (ZERO `q_sub`! Only ONE 1D zero-init zero-WD vector `p_sub in R^D`, shared orthonormal `K_slots [7, D]`):
      h_hat      = h * rsqrt(mean(h^2, dim=-1) + eps)                     [N, D]
      all6       = [h_hat, S_hat_0, S_hat_1, S_hat_2, S_hat_3, S_hat_4]   [N, 6, D]
      proj       = K_slots @ p_sub                                        [7]
      bias       = proj[:6] + [b_h_init, 0, 0, 0, 0, 0]                   [6]
      tau        = proj[6]                                                scalar
      cos_sim_k  = mean(h_hat * all6_k, dim=-1)                           [N, 6]
      logits_k   = bias_k + tau * cos_sim_k                               [N, 6]
      w          = softmax(logits, dim=-1)                                [N, 6]
      u_mix      = sum_k w_k * all6_k                                     [N, D]
      u_hat      = u_mix * rsqrt(clamp_min(mean(u_mix^2, dim=-1), 1e-6))  [N, D]

      - Sublayer mode (`is_coda=False`): out = gamma_ln * u_hat           (replaces Qwen3RMSNorm completely)
      - Coda mode     (`is_coda=True`):  out = rms(u_ref) * u_hat         (exact RMS preservation, grad flows into u_ref)

`_BC8CosSM6Fn` uses a single fused Triton forward kernel and a single zero-atomic analytical backward kernel,
100% CUDA-graph safe, supporting arbitrary `D` (2048, 2560, 4096, ...).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from loopres.butterfly_cavity_70 import (
    bc70_build_bank,
    bc70_sm6_coda,
    bc70_sm6_sublayer,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def make_bc8_k_slots(hidden_size: int, rows: int = 6, seed: int = 42) -> torch.Tensor:
    """Deterministic QR-orthonormal key basis in R^{rows x D}, scaled by sqrt(D) (row RMS = 1.0)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    mat = torch.randn((int(hidden_size), int(rows)), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat)
    return (q.T * math.sqrt(int(hidden_size))).contiguous()


bc80_build_bank = bc70_build_bank


if HAS_TRITON:

    @triton.jit
    def _bc8_cos_sm6_fwd_kernel(
        h_ptr,
        S_ptr,
        proj_ptr,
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

        b0 = tl.load(proj_ptr + 0).to(tl.float32) + b_h_init
        b1 = tl.load(proj_ptr + 1).to(tl.float32)
        b2 = tl.load(proj_ptr + 2).to(tl.float32)
        b3 = tl.load(proj_ptr + 3).to(tl.float32)
        b4 = tl.load(proj_ptr + 4).to(tl.float32)
        b5 = tl.load(proj_ptr + 5).to(tl.float32)
        tau = tl.load(proj_ptr + 6).to(tl.float32)

        hv = tl.load(h_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
        ms_h = tl.sum(hv * hv, axis=0) / D + EPS
        h_hat = hv * tl.math.rsqrt(ms_h)

        s0 = tl.load(S_ptr + base_s + 0 * D + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(S_ptr + base_s + 1 * D + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(S_ptr + base_s + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(S_ptr + base_s + 3 * D + offs, mask=mask, other=0.0).to(tl.float32)
        s4 = tl.load(S_ptr + base_s + 4 * D + offs, mask=mask, other=0.0).to(tl.float32)

        inv_d = 1.0 / D
        c0 = tl.sum(h_hat * h_hat, axis=0) * inv_d
        c1 = tl.sum(h_hat * s0, axis=0) * inv_d
        c2 = tl.sum(h_hat * s1, axis=0) * inv_d
        c3 = tl.sum(h_hat * s2, axis=0) * inv_d
        c4 = tl.sum(h_hat * s3, axis=0) * inv_d
        c5 = tl.sum(h_hat * s4, axis=0) * inv_d

        l0 = b0 + tau * c0
        l1 = b1 + tau * c1
        l2 = b2 + tau * c2
        l3 = b3 + tau * c3
        l4 = b4 + tau * c4
        l5 = b5 + tau * c5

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
        ms_u = tl.maximum(tl.sum(u_mix * u_mix, axis=0) * inv_d, 1e-6)
        u_hat = u_mix * tl.math.rsqrt(ms_u)

        if IS_CODA:
            ref = tl.load(scale_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
            rms_r = tl.sqrt(tl.sum(ref * ref, axis=0) * inv_d + EPS)
            out = (u_hat * rms_r).to(out_dtype)
        else:
            gam = tl.load(scale_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            out = (u_hat * gam).to(out_dtype)
        tl.store(out_ptr + base_d + offs, out, mask=mask)

    @triton.jit
    def _bc8_cos_sm6_bwd_kernel(
        h_ptr,
        S_ptr,
        proj_ptr,
        scale_ptr,
        dout_ptr,
        dh_ptr,
        dS_ptr,
        dproj_part_ptr,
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
        inv_d = 1.0 / D

        b0 = tl.load(proj_ptr + 0).to(tl.float32) + b_h_init
        b1 = tl.load(proj_ptr + 1).to(tl.float32)
        b2 = tl.load(proj_ptr + 2).to(tl.float32)
        b3 = tl.load(proj_ptr + 3).to(tl.float32)
        b4 = tl.load(proj_ptr + 4).to(tl.float32)
        b5 = tl.load(proj_ptr + 5).to(tl.float32)
        tau = tl.load(proj_ptr + 6).to(tl.float32)
        tau_inv_d = tau * inv_d

        if not IS_CODA:
            gam = tl.load(scale_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        dgam_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        db0 = 0.0
        db1 = 0.0
        db2 = 0.0
        db3 = 0.0
        db4 = 0.0
        db5 = 0.0
        dtau = 0.0

        for pid in range(bid, N, grid_stride):
            base_d = pid * D
            base_s = pid * (5 * D)

            hv = tl.load(h_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
            ms_h = tl.sum(hv * hv, axis=0) * inv_d + EPS
            inv_h = tl.math.rsqrt(ms_h)
            h_hat = hv * inv_h

            s0 = tl.load(S_ptr + base_s + 0 * D + offs, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(S_ptr + base_s + 1 * D + offs, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(S_ptr + base_s + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
            s3 = tl.load(S_ptr + base_s + 3 * D + offs, mask=mask, other=0.0).to(tl.float32)
            s4 = tl.load(S_ptr + base_s + 4 * D + offs, mask=mask, other=0.0).to(tl.float32)

            c0 = tl.sum(h_hat * h_hat, axis=0) * inv_d
            c1 = tl.sum(h_hat * s0, axis=0) * inv_d
            c2 = tl.sum(h_hat * s1, axis=0) * inv_d
            c3 = tl.sum(h_hat * s2, axis=0) * inv_d
            c4 = tl.sum(h_hat * s3, axis=0) * inv_d
            c5 = tl.sum(h_hat * s4, axis=0) * inv_d

            l0 = b0 + tau * c0
            l1 = b1 + tau * c1
            l2 = b2 + tau * c2
            l3 = b3 + tau * c3
            l4 = b4 + tau * c4
            l5 = b5 + tau * c5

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
            ms_u_raw = tl.sum(u_mix * u_mix, axis=0) * inv_d
            ms_u = tl.maximum(ms_u_raw, 1e-6)
            inv_u = tl.math.rsqrt(ms_u)
            u_hat = u_mix * inv_u

            do = tl.load(dout_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
            if IS_CODA:
                ref = tl.load(scale_ptr + base_d + offs, mask=mask, other=0.0).to(tl.float32)
                ms_r = tl.sum(ref * ref, axis=0) * inv_d + EPS
                rms_r = tl.sqrt(ms_r)
                inv_r = 1.0 / rms_r
                du_hat = do * rms_r
                dr = tl.sum(do * u_hat, axis=0)
                du_ref = (dr * inv_r * inv_d) * ref
                tl.store(dscale_ptr + base_d + offs, du_ref, mask=mask)
            else:
                du_hat = do * gam
                dgam_acc += do * u_hat

            dot_u = tl.sum(du_hat * u_mix, axis=0) * inv_d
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
            dtau += dl0 * c0 + dl1 * c1 + dl2 * c2 + dl3 * c3 + dl4 * c4 + dl5 * c5

            tl.store(dS_ptr + base_s + 0 * D + offs, w1 * du_mix + (dl1 * tau_inv_d) * h_hat, mask=mask)
            tl.store(dS_ptr + base_s + 1 * D + offs, w2 * du_mix + (dl2 * tau_inv_d) * h_hat, mask=mask)
            tl.store(dS_ptr + base_s + 2 * D + offs, w3 * du_mix + (dl3 * tau_inv_d) * h_hat, mask=mask)
            tl.store(dS_ptr + base_s + 3 * D + offs, w4 * du_mix + (dl4 * tau_inv_d) * h_hat, mask=mask)
            tl.store(dS_ptr + base_s + 4 * D + offs, w5 * du_mix + (dl5 * tau_inv_d) * h_hat, mask=mask)

            dh_hat = (
                w0 * du_mix
                + (2.0 * dl0 * tau_inv_d) * h_hat
                + (dl1 * tau_inv_d) * s0
                + (dl2 * tau_inv_d) * s1
                + (dl3 * tau_inv_d) * s2
                + (dl4 * tau_inv_d) * s3
                + (dl5 * tau_inv_d) * s4
            )
            dot_h = tl.sum(dh_hat * hv, axis=0) * inv_d
            dh = inv_h * (dh_hat - (dot_h / ms_h) * hv)
            tl.store(dh_ptr + base_d + offs, dh, mask=mask)

        if not IS_CODA:
            tl.store(dscale_ptr + bid * D + offs, dgam_acc, mask=mask)
        base_p = bid * 7
        tl.store(dproj_part_ptr + base_p + 0, db0)
        tl.store(dproj_part_ptr + base_p + 1, db1)
        tl.store(dproj_part_ptr + base_p + 2, db2)
        tl.store(dproj_part_ptr + base_p + 3, db3)
        tl.store(dproj_part_ptr + base_p + 4, db4)
        tl.store(dproj_part_ptr + base_p + 5, db5)
        tl.store(dproj_part_ptr + base_p + 6, dtau)


class _BC8CosSM6Fn(torch.autograd.Function):
    """Fused Triton Parameter-Free Cosine 6-Slot Softmax Sublayer / Coda Read (ZERO q_sub, CUDA-graph safe)."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        S_hat: torch.Tensor,
        p_sub: torch.Tensor,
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
        K_slots = K_slots.contiguous()
        scale_or_ref = scale_or_ref.contiguous()

        N, D = h.shape
        out = torch.empty_like(h)
        has_pb = proj_bias is not None
        pb_dtype = proj_bias.dtype if has_pb else None
        if N == 0:
            ctx.save_for_backward(
                h, S_hat, p_sub, K_slots, scale_or_ref,
                torch.empty(7, device=h.device, dtype=torch.float32),
            )
            ctx.meta = (D, 1, float(b_h_init), float(eps), bool(is_coda), has_pb, pb_dtype)
            return out

        proj = torch.matmul(K_slots.float(), p_sub.float())  # [7] FP32, pure GPU
        if has_pb:
            proj = proj + proj_bias.float()
        proj = proj.contiguous()
        BLOCK_D = triton.next_power_of_2(D)
        save_w = stats_out is not None
        w_out = torch.empty((N, 2), device=h.device, dtype=torch.float32) if save_w else proj
        _bc8_cos_sm6_fwd_kernel[(N,)](
            h, S_hat, proj, scale_or_ref, out, w_out,
            N, float(b_h_init),
            D=D, BLOCK_D=BLOCK_D, EPS=float(eps), IS_CODA=bool(is_coda), SAVE_W=bool(save_w),
        )
        if save_w:
            # Store [w0_mean, w1_mean, tau] as a 3-elem detached GPU tensor (FSDP2-safe!)
            stats_out.append(torch.cat([w_out.mean(dim=0).detach(), proj[6:7].detach()]))
        ctx.save_for_backward(h, S_hat, p_sub, K_slots, scale_or_ref, proj)
        ctx.meta = (D, BLOCK_D, float(b_h_init), float(eps), bool(is_coda), has_pb, pb_dtype)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        h, S_hat, p_sub, K_slots, scale_or_ref, proj = ctx.saved_tensors
        D, BLOCK_D, b_h_init, eps, is_coda, has_pb, pb_dtype = ctx.meta
        N = h.shape[0]
        if N == 0:
            return (
                torch.zeros_like(h),
                torch.zeros_like(S_hat),
                torch.zeros_like(p_sub),
                None,
                torch.zeros_like(scale_or_ref),
                None, None, None, None,
                torch.zeros(7, device=h.device, dtype=pb_dtype) if (has_pb and ctx.needs_input_grad[9]) else None,
            )

        dout = dout.contiguous()
        dh = torch.empty_like(h)
        dS_hat = torch.empty_like(S_hat)
        grid = min(N, 512)
        dproj_part = torch.empty((grid, 7), device=h.device, dtype=torch.float32)
        if is_coda:
            dscale_buf = torch.empty_like(scale_or_ref)
        else:
            dscale_buf = torch.empty((grid, D), device=h.device, dtype=torch.float32)

        _bc8_cos_sm6_bwd_kernel[(grid,)](
            h, S_hat, proj, scale_or_ref, dout,
            dh, dS_hat, dproj_part, dscale_buf,
            N, grid, b_h_init,
            D=D, BLOCK_D=BLOCK_D, EPS=eps, IS_CODA=is_coda,
            num_warps=4,
        )

        dproj = dproj_part.sum(dim=0)  # [7] FP32
        dp_sub = torch.matmul(K_slots.float().t(), dproj).to(p_sub.dtype)
        dscale = dscale_buf if is_coda else dscale_buf.sum(dim=0).to(scale_or_ref.dtype)
        dK = torch.outer(dproj, p_sub.float()).to(K_slots.dtype) if ctx.needs_input_grad[3] else None
        dproj_bias = dproj.to(pb_dtype) if (has_pb and ctx.needs_input_grad[9]) else None
        return dh, dS_hat, dp_sub, dK, dscale, None, None, None, None, dproj_bias


def bc80_cos_sm6_sublayer(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    p_sub: torch.Tensor,
    K_slots: torch.Tensor,
    gamma_ln: torch.Tensor,
    b_h_init: float = 4.0,
    eps: float = 1e-6,
    stats_out: Optional[list] = None,
    proj_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Parameter-Free Cosine 6-slot Softmax Sublayer Read replacing Qwen3RMSNorm completely."""
    orig_shape = h.shape
    D = orig_shape[-1]
    h_2d = h.reshape(-1, D)
    if HAS_TRITON and h_2d.is_cuda and h_2d.dtype != torch.float64:
        out = _BC8CosSM6Fn.apply(
            h_2d, S_hat, p_sub, K_slots, gamma_ln,
            float(b_h_init), float(eps), False, stats_out, proj_bias,
        )
        return out.view(orig_shape)
    return bc80_cos_sm6_sublayer_ref(
        h, S_hat, p_sub, K_slots, gamma_ln, b_h_init=b_h_init, eps=eps, stats_out=stats_out, proj_bias=proj_bias
    )


def bc80_cos_sm6_coda(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    p_sub: torch.Tensor,
    K_slots: torch.Tensor,
    u_ref: torch.Tensor,
    b_h_init: float = 4.0,
    eps: float = 1e-6,
    stats_out: Optional[list] = None,
) -> torch.Tensor:
    """Fused Parameter-Free Cosine 6-slot Softmax Coda Read with exact RMS preservation."""
    orig_shape = h.shape
    D = orig_shape[-1]
    h_2d = h.reshape(-1, D)
    ref_2d = u_ref.reshape(-1, D)
    if HAS_TRITON and h_2d.is_cuda and h_2d.dtype != torch.float64:
        out = _BC8CosSM6Fn.apply(
            h_2d, S_hat, p_sub, K_slots, ref_2d,
            float(b_h_init), float(eps), True, stats_out, None,
        )
        return out.view(orig_shape)
    return bc80_cos_sm6_coda_ref(
        h, S_hat, p_sub, K_slots, u_ref, b_h_init=b_h_init, eps=eps, stats_out=stats_out
    )


def bc80_cos_sm6_prefolded(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    proj_fp32: torch.Tensor,
    scale_or_ref: torch.Tensor,
    b_h_init: float = 0.0,
    eps: float = 1e-6,
    is_coda: bool = False,
) -> torch.Tensor:
    """Inference-only pre-folded Cosine 6-slot Softmax read (ZERO matmul, ZERO autograd.Function, CUDA-graph safe).

    `proj_fp32` is pre-computed FP32 `[7]` = `K_slots.float() @ p_sub.float()` (with `b_h_init` already
    folded into `proj_fp32[0]` when caller passes `b_h_init=0.0`).
    """
    orig_shape = h.shape
    D = orig_shape[-1]
    h_2d = h.reshape(-1, D)
    if not h_2d.is_contiguous():
        h_2d = h_2d.contiguous()
    if not S_hat.is_contiguous():
        S_hat = S_hat.contiguous()
    scale_2d = scale_or_ref.reshape(-1, D) if is_coda else scale_or_ref
    if not scale_2d.is_contiguous():
        scale_2d = scale_2d.contiguous()
    N = h_2d.shape[0]
    out = torch.empty_like(h_2d)
    if N == 0:
        return out.view(orig_shape)
    if HAS_TRITON and h_2d.is_cuda and h_2d.dtype != torch.float64:
        BLOCK_D = triton.next_power_of_2(D)
        _bc8_cos_sm6_fwd_kernel[(N,)](
            h_2d, S_hat, proj_fp32, scale_2d, out, proj_fp32,
            N, float(b_h_init),
            D=D, BLOCK_D=BLOCK_D, EPS=float(eps), IS_CODA=bool(is_coda), SAVE_W=False,
        )
        return out.view(orig_shape)
    dt = h_2d.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    hf = h_2d.to(acc_dt)
    h_hat = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + float(eps))
    all6 = torch.cat([h_hat.unsqueeze(1), S_hat.to(acc_dt)], dim=1)
    p = proj_fp32.to(acc_dt)
    bias = torch.cat([(p[0] + float(b_h_init)).unsqueeze(0), p[1:6]], dim=0)
    tau = p[6]
    cos_sim = (all6 * h_hat.unsqueeze(1)).mean(dim=-1)
    w = F.softmax(bias.unsqueeze(0) + tau * cos_sim, dim=-1)
    u_mix = torch.einsum("nk,nkd->nd", w, all6)
    u_hat = u_mix * torch.rsqrt(u_mix.square().mean(dim=-1, keepdim=True).clamp_min(1e-6))
    if is_coda:
        ref_f = scale_2d.to(acc_dt)
        rms_ref = torch.sqrt(ref_f.square().mean(dim=-1, keepdim=True) + float(eps))
        res = (u_hat * rms_ref).to(dt)
    else:
        res = (u_hat * scale_2d.to(acc_dt)).to(dt)
    return res.view(orig_shape)


def bc80_cos_sm6_sublayer_ref(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    p_sub: torch.Tensor,
    K_slots: torch.Tensor,
    gamma_ln: torch.Tensor,
    b_h_init: float = 4.0,
    eps: float = 1e-6,
    stats_out: Optional[list] = None,
    proj_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure-PyTorch reference for `_BC8CosSM6Fn` (Sublayer mode). Preserves FP64 when inputs are FP64."""
    dt = h.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    orig_shape = h.shape
    D = orig_shape[-1]
    hf = h.reshape(-1, D).to(acc_dt)
    h_hat = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + float(eps))
    all6 = torch.cat([h_hat.unsqueeze(1), S_hat.to(acc_dt)], dim=1)  # [N, 6, D]
    proj = torch.matmul(K_slots.to(acc_dt), p_sub.to(acc_dt))  # [7]
    if proj_bias is not None:
        proj = proj + proj_bias.to(acc_dt)
    b_init = torch.tensor([float(b_h_init), 0.0, 0.0, 0.0, 0.0, 0.0], device=h.device, dtype=acc_dt)
    bias = proj[:6] + b_init
    tau = proj[6]
    cos_sim = (all6 * h_hat.unsqueeze(1)).mean(dim=-1)  # [N, 6]
    logits = bias.unsqueeze(0) + tau * cos_sim
    w = F.softmax(logits, dim=-1)
    if stats_out is not None:
        stats_out.append(torch.cat([w[:, :2].float().mean(dim=0).detach(), proj[6:7].float().detach()]))
    u_mix = torch.einsum("nk,nkd->nd", w, all6)
    u_hat = u_mix * torch.rsqrt(u_mix.square().mean(dim=-1, keepdim=True).clamp_min(1e-6))
    out = (u_hat * gamma_ln.to(acc_dt)).to(dt)
    return out.view(orig_shape)


def bc80_cos_sm6_coda_ref(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    p_sub: torch.Tensor,
    K_slots: torch.Tensor,
    u_ref: torch.Tensor,
    b_h_init: float = 4.0,
    eps: float = 1e-6,
    stats_out: Optional[list] = None,
) -> torch.Tensor:
    """Pure-PyTorch reference for `_BC8CosSM6Fn` (Coda mode). Preserves FP64 when inputs are FP64."""
    dt = h.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    orig_shape = h.shape
    D = orig_shape[-1]
    hf = h.reshape(-1, D).to(acc_dt)
    h_hat = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + float(eps))
    all6 = torch.cat([h_hat.unsqueeze(1), S_hat.to(acc_dt)], dim=1)  # [N, 6, D]
    proj = torch.matmul(K_slots.to(acc_dt), p_sub.to(acc_dt))  # [7]
    b_init = torch.tensor([float(b_h_init), 0.0, 0.0, 0.0, 0.0, 0.0], device=h.device, dtype=acc_dt)
    bias = proj[:6] + b_init
    tau = proj[6]
    cos_sim = (all6 * h_hat.unsqueeze(1)).mean(dim=-1)  # [N, 6]
    logits = bias.unsqueeze(0) + tau * cos_sim
    w = F.softmax(logits, dim=-1)
    if stats_out is not None:
        stats_out.append(torch.cat([w[:, :2].float().mean(dim=0).detach(), proj[6:7].float().detach()]))
    u_mix = torch.einsum("nk,nkd->nd", w, all6)
    u_hat = u_mix * torch.rsqrt(u_mix.square().mean(dim=-1, keepdim=True).clamp_min(1e-6))
    ref_f = u_ref.reshape(-1, D).to(acc_dt)
    rms_ref = torch.sqrt(ref_f.square().mean(dim=-1, keepdim=True) + float(eps))
    out = (u_hat * rms_ref).to(dt)
    return out.view(orig_shape)


def bc80_read_sublayer(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    p_sub: torch.Tensor,
    q_sub: Optional[torch.Tensor],
    K_slots: torch.Tensor,
    gamma_ln: torch.Tensor,
    cosine_read: bool = False,
    b_h_init: float = 4.0,
    eps: float = 1e-6,
    stats_out: Optional[list] = None,
    proj_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if cosine_read:
        return bc80_cos_sm6_sublayer(
            h, S_hat, p_sub, K_slots, gamma_ln, b_h_init=b_h_init, eps=eps, stats_out=stats_out, proj_bias=proj_bias
        )
    assert q_sub is not None
    return bc70_sm6_sublayer(
        h, S_hat, p_sub, q_sub, K_slots, gamma_ln, b_h_init=b_h_init, eps=eps, stats_out=stats_out, proj_bias=proj_bias
    )


def bc80_read_coda(
    h: torch.Tensor,
    S_hat: torch.Tensor,
    p_sub: torch.Tensor,
    q_sub: Optional[torch.Tensor],
    K_slots: torch.Tensor,
    u_ref: torch.Tensor,
    cosine_read: bool = False,
    b_h_init: float = 4.0,
    eps: float = 1e-6,
    stats_out: Optional[list] = None,
) -> torch.Tensor:
    if cosine_read:
        return bc80_cos_sm6_coda(
            h, S_hat, p_sub, K_slots, u_ref, b_h_init=b_h_init, eps=eps, stats_out=stats_out
        )
    assert q_sub is not None
    return bc70_sm6_coda(
        h, S_hat, p_sub, q_sub, K_slots, u_ref, b_h_init=b_h_init, eps=eps, stats_out=stats_out
    )
