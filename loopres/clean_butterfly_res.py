"""CleanButterflyRes (BC-10): Minimal Orthogonal Butterfly Cavity + Cosine-Softmax Pre-Norm Read.

One self-contained textbook module supporting all 4 Wave-1 variants via 3 orthogonal switches
(zero K_slots, zero p_sub in R^H, zero sqrt(H) forward multipliers, zero train.py backward hooks):
  - BC-10A (slots=4, unified_read=False, dynamic_y=False): Static SO(4) cavity + signed r_core
  - BC-10B (slots=4, unified_read=True,  dynamic_y=False): Unified SO(4) read-only cavity (intra y, wrap Read)
  - BC-10C (slots=2, unified_read=False, dynamic_y=False): Static Euler SO(2) cavity + signed r_core
  - BC-10D (slots=4, unified_read=False, dynamic_y=True):  Dynamic y-gated SO(4) cavity (+W_y in R^{H x C})
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    import triton
    from loopres.butterfly_cavity_50 import _BC50NormPackFn
    from loopres.butterfly_cavity_80 import (
        _bc8_cos_sm6_bwd_kernel,
        _bc8_cos_sm6_fwd_kernel,
        bc80_cos_sm6_prefolded,
    )

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def bc10_step_phase(step: int, steps: int) -> Tuple[float, float]:
    """Continuous zero-mean orthogonal quadratic step-phase basis on phi = s / (L - 1) in [0, 1]."""
    if steps <= 1:
        return 0.0, 0.0
    phi = float(step) / float(steps - 1)
    d = phi - 0.5
    return d, d * d - (1.0 / 6.0)


class _GradScaleFn(torch.autograd.Function):
    """Identity in forward, multiplies backward gradient by a constant scale (self-contained 1/(B*L) scaler)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.scale, None


def clean_butterfly_build_bank(h0: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """Build differentiable bank S_hat = [RMSNorm(h_0), CavityRMSNorm(M)] in R^{N x (S+1) x D}.

    CavityRMSNorm(M) = M * rsqrt(mean(M^2, dim=(-2, -1)) + 1e-2) is C-infinity smooth at M = 0
    (exact 0 forward, finite Jacobian 10*I backward — zero NaN/Inf at step 0!).
    """
    N, S, D = M.shape
    h0_2d = h0.contiguous().view(N, D)
    if HAS_TRITON and h0_2d.is_cuda and S == 4 and h0_2d.dtype != torch.float64 and M.dtype != torch.float64:
        return _BC50NormPackFn.apply(h0_2d.view(N, 1, D), M.contiguous().view(N, 1, 4, D)).view(N, 5, D)
    acc_dt = torch.float64 if (h0_2d.dtype == torch.float64 or M.dtype == torch.float64) else torch.float32
    h0_f = h0_2d.to(acc_dt)
    h0_hat = h0_f * torch.rsqrt(h0_f.square().mean(dim=-1, keepdim=True) + 1e-5)
    mf = M.to(acc_dt)
    m_hat = mf * torch.rsqrt(mf.square().mean(dim=(-2, -1), keepdim=True) + 1e-2)
    return torch.cat([h0_hat.unsqueeze(1), m_hat], dim=1).to(h0_2d.dtype)


class _CleanCosRead4Fn(torch.autograd.Function):
    """Fused Triton 6-slot Cosine-Softmax Read taking direct scalar p in R^7 (reuses verified BC-8 kernels)."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        bank: torch.Tensor,
        p: torch.Tensor,
        scale_or_ref: torch.Tensor,
        eps: float,
        is_coda: bool,
        stats_out: Optional[Any],
    ) -> torch.Tensor:
        h = h.contiguous()
        bank = bank.contiguous()
        proj = p.float().contiguous()
        scale_or_ref = scale_or_ref.contiguous()
        N, D = h.shape
        out = torch.empty_like(h)
        if N == 0:
            ctx.save_for_backward(h, bank, proj, scale_or_ref)
            ctx.meta = (D, 1, float(eps), bool(is_coda), p.dtype)
            return out
        BLOCK_D = triton.next_power_of_2(D)
        save_w = stats_out is not None
        w_out = torch.empty((N, 2), device=h.device, dtype=torch.float32) if save_w else proj
        _bc8_cos_sm6_fwd_kernel[(N,)](
            h, bank, proj, scale_or_ref, out, w_out,
            N, 0.0, D=D, BLOCK_D=BLOCK_D, EPS=float(eps), IS_CODA=bool(is_coda), SAVE_W=bool(save_w),
        )
        if save_w:
            stats_out.append(torch.cat([w_out.mean(dim=0).detach(), proj[6:7].detach()]))
        ctx.save_for_backward(h, bank, proj, scale_or_ref)
        ctx.meta = (D, BLOCK_D, float(eps), bool(is_coda), p.dtype)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        h, bank, proj, scale_or_ref = ctx.saved_tensors
        D, BLOCK_D, eps, is_coda, p_dtype = ctx.meta
        N = h.shape[0]
        if N == 0:
            return torch.zeros_like(h), torch.zeros_like(bank), torch.zeros(7, device=h.device, dtype=p_dtype), torch.zeros_like(scale_or_ref), None, None, None
        dout = dout.contiguous()
        dh = torch.empty_like(h)
        dbank = torch.empty_like(bank)
        grid = min(N, 512)
        dproj_part = torch.empty((grid, 7), device=h.device, dtype=torch.float32)
        dscale_buf = torch.empty_like(scale_or_ref) if is_coda else torch.empty((grid, D), device=h.device, dtype=torch.float32)
        _bc8_cos_sm6_bwd_kernel[(grid,)](
            h, bank, proj, scale_or_ref, dout, dh, dbank, dproj_part, dscale_buf,
            N, grid, 0.0, D=D, BLOCK_D=BLOCK_D, EPS=eps, IS_CODA=is_coda, num_warps=4,
        )
        dp = dproj_part.sum(dim=0).to(p_dtype)
        dscale = dscale_buf if is_coda else dscale_buf.sum(dim=0).to(scale_or_ref.dtype)
        return dh, dbank, dp, dscale, None, None, None


def clean_butterfly_read_ref(
    h: torch.Tensor,
    bank: torch.Tensor,
    p: torch.Tensor,
    scale_or_ref: torch.Tensor,
    eps: float = 1e-6,
    is_coda: bool = False,
    stats_out: Optional[Any] = None,
) -> torch.Tensor:
    """Exact pure-PyTorch Unified Cosine-Softmax Pre-Norm Read (FP64-safe, supports arbitrary S)."""
    dt = h.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    orig_shape = h.shape
    D = orig_shape[-1]
    n_slots = bank.shape[1] + 1  # S + 2
    hf = h.reshape(-1, D).to(acc_dt)
    h_hat = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + float(eps))
    bf = bank.to(acc_dt)
    c0 = h_hat.square().mean(dim=-1, keepdim=True)
    cs = torch.einsum("nkd,nd->nk", bf, h_hat) * (1.0 / float(D))
    cos_sim = torch.cat([c0, cs], dim=-1)
    pf = p.to(acc_dt)
    w = F.softmax(pf[:n_slots].unsqueeze(0) + pf[n_slots] * cos_sim, dim=-1)
    if stats_out is not None:
        stats_out.append(torch.cat([w[:, :2].float().mean(dim=0).detach(), pf[n_slots : n_slots + 1].float().detach()]))
    u_mix = w[:, :1] * h_hat + torch.einsum("nk,nkd->nd", w[:, 1:], bf)
    u_hat = u_mix * torch.rsqrt(u_mix.square().mean(dim=-1, keepdim=True).clamp_min(1e-6))
    if is_coda:
        ref_f = scale_or_ref.reshape(-1, D).to(acc_dt)
        out = (u_hat * torch.sqrt(ref_f.square().mean(dim=-1, keepdim=True) + float(eps))).to(dt)
    else:
        out = (u_hat * scale_or_ref.to(acc_dt)).to(dt)
    return out.view(orig_shape)


def clean_butterfly_read(
    h: torch.Tensor,
    bank: torch.Tensor,
    p: torch.Tensor,
    scale_or_ref: torch.Tensor,
    eps: float = 1e-6,
    is_coda: bool = False,
    stats_out: Optional[Any] = None,
) -> torch.Tensor:
    """Unified Cosine-Softmax Pre-Norm Read (dispatches S=4 CUDA to fused Triton, S=2/CPU/FP64 to ref)."""
    orig_shape = h.shape
    D = orig_shape[-1]
    h_2d = h.reshape(-1, D)
    scale_2d = scale_or_ref.reshape(-1, D) if is_coda else scale_or_ref
    if HAS_TRITON and h_2d.is_cuda and h_2d.dtype != torch.float64 and bank.shape[1] == 5:
        return _CleanCosRead4Fn.apply(h_2d, bank, p, scale_2d, float(eps), bool(is_coda), stats_out).view(orig_shape)
    if h_2d.is_cuda and torch.is_grad_enabled() and h_2d.dtype != torch.float64:
        recorded = [False]
        def _run(h_i, b_i, p_i, s_i):
            st = stats_out if (stats_out is not None and not recorded[0]) else None
            if st is not None:
                recorded[0] = True
            return clean_butterfly_read_ref(h_i, b_i, p_i, s_i, eps=eps, is_coda=is_coda, stats_out=st)
        return grad_checkpoint(_run, h_2d, bank, p, scale_2d, use_reentrant=False).view(orig_shape)
    return clean_butterfly_read_ref(h, bank, p, scale_or_ref, eps=eps, is_coda=is_coda, stats_out=stats_out)


def clean_butterfly_read_infer(
    h: torch.Tensor,
    bank: torch.Tensor,
    p_f32: torch.Tensor,
    scale_or_ref: torch.Tensor,
    eps: float = 1e-6,
    is_coda: bool = False,
) -> torch.Tensor:
    """Inference-only pre-folded Cosine-Softmax Read (100% CUDA-graph safe for MiniSGL)."""
    if HAS_TRITON and h.is_cuda and h.dtype != torch.float64 and bank.shape[1] == 5:
        return bc80_cos_sm6_prefolded(h, bank, p_f32, scale_or_ref, b_h_init=0.0, eps=eps, is_coda=is_coda)
    return clean_butterfly_read_ref(h, bank, p_f32, scale_or_ref, eps=eps, is_coda=is_coda)


def _rotate_slots(M: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal SO(4) 2-stage Givens butterfly or SO(2) Euler complex rotation."""
    S = M.shape[1]
    if S == 4:
        m0, m1, m2, m3 = M.unbind(dim=1)
        c0, s0 = torch.cos(theta[:, 0:1]), torch.sin(theta[:, 0:1])
        c1, s1 = torch.cos(theta[:, 1:2]), torch.sin(theta[:, 1:2])
        a0, a1 = c0 * m0 - s0 * m1, s0 * m0 + c0 * m1
        a2, a3 = c1 * m2 - s1 * m3, s1 * m2 + c1 * m3
        c2, s2 = torch.cos(theta[:, 2:3]), torch.sin(theta[:, 2:3])
        c3, s3 = torch.cos(theta[:, 3:4]), torch.sin(theta[:, 3:4])
        return torch.stack(
            (c2 * a0 - s2 * a2, c3 * a1 - s3 * a3, s2 * a0 + c2 * a2, s3 * a1 + c3 * a3), dim=1
        )
    if S == 2:
        m0, m1 = M.unbind(dim=1)
        c0, s0 = torch.cos(theta[:, 0:1]), torch.sin(theta[:, 0:1])
        return torch.stack((c0 * m0 - s0 * m1, s0 * m0 + c0 * m1), dim=1)
    raise ValueError(f"Unsupported clean_butterfly_slots={S}; expected 2 or 4")


def clean_butterfly_cavity_step(
    M: torch.Tensor,
    y: torch.Tensor,
    u_in: torch.Tensor,
    base_next: torch.Tensor,
    c_static: torch.Tensor,
    unified_read: bool = False,
    W_y: Optional[torch.Tensor] = None,
    wy_grad_scale: float = 1.0,
    W_geo: Optional[torch.Tensor] = None,
    m_hat: Optional[torch.Tensor] = None,
    A_slot: Optional[torch.Tensor] = None,
    theta_scale: float = 1.0,
    init_theta: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Core CleanButterflyRes cavity update (~20 lines of pure math, exact SqrtNorm p=0.5)."""
    dt = y.dtype
    acc_dt = torch.float64 if (dt == torch.float64 or M.dtype == torch.float64) else torch.float32
    S = M.shape[1]
    n_theta = 4 if S == 4 else 1
    yf = y.to(acc_dt)
    ctrl = c_static.to(acc_dt).unsqueeze(0)
    if W_y is not None or W_geo is not None:
        y_hat = yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 1e-5)
        need_m_hat = (W_geo is not None) or (W_y is not None and A_slot is not None)
        m_hat_t: Optional[torch.Tensor] = None
        y_hat_t: Optional[torch.Tensor] = None
        if need_m_hat:
            if m_hat is None:
                mf = M.to(acc_dt)
                m_hat_t = (mf * torch.rsqrt(mf.square().mean(dim=(-2, -1), keepdim=True) + 1e-2)).to(dt)
            else:
                m_hat_t = m_hat if m_hat.dtype == dt else m_hat.to(dt)
            y_hat_t = y_hat.to(dt)
        if W_y is not None:
            w_eff = _GradScaleFn.apply(W_y, wy_grad_scale) if (wy_grad_scale != 1.0 and torch.is_grad_enabled()) else W_y
            if A_slot is not None:
                assert m_hat_t is not None and y_hat_t is not None
                a_f = A_slot.to(acc_dt)
                w_t = w_eff.to(dt)
                ctrl_dyn = torch.mm(y_hat_t, w_t).to(acc_dt) * a_f[0]
                for s in range(S):
                    ctrl_dyn = ctrl_dyn + torch.mm(m_hat_t[:, s, :], w_t).to(acc_dt) * a_f[s + 1]
                ctrl = ctrl + ctrl_dyn
            else:
                ctrl = ctrl + torch.matmul(y_hat, w_eff.to(acc_dt))
        if W_geo is not None:
            assert m_hat_t is not None and y_hat_t is not None
            g_match = torch.bmm(m_hat_t, y_hat_t.unsqueeze(-1)).squeeze(-1).to(acc_dt) * (
                1.0 / float(yf.shape[-1])
            )
            ctrl = ctrl + torch.matmul(g_match, W_geo.to(acc_dt))
    theta = ctrl[:, :n_theta]
    if theta_scale != 1.0:
        theta = float(init_theta) + float(theta_scale) * (theta - float(init_theta))
    rot = _rotate_slots(M.to(acc_dt), theta)
    g = torch.sigmoid(ctrl[:, n_theta : n_theta + S])
    w = 0.5 * ctrl[:, n_theta + S : n_theta + 2 * S]
    delta = yf - u_in.to(acc_dt)
    delta_eff = delta * (delta.square().mean(dim=-1, keepdim=True) + 1e-5).pow(-0.25)
    M_out = g.unsqueeze(-1) * rot + w.unsqueeze(-1) * delta_eff.unsqueeze(1)
    if unified_read:
        u_out = base_next.to(acc_dt)
    else:
        r = 0.5 * ctrl[:, n_theta + 2 * S : n_theta + 3 * S]
        u_out = base_next.to(acc_dt) + (r.unsqueeze(-1) * M_out).sum(dim=1)
    return M_out.to(dt), u_out.to(dt)


def clean_butterfly_cavity_step_prefolded(
    M: torch.Tensor,
    y: torch.Tensor,
    u_in: torch.Tensor,
    base_next: torch.Tensor,
    folded_ctrl: Tuple[torch.Tensor, ...],
    unified_read: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inference-only zero-trig static cavity update using pre-folded (cos_t, sin_t, g, half_w[, half_r])."""
    dt = y.dtype
    acc_dt = torch.float64 if (dt == torch.float64 or M.dtype == torch.float64) else torch.float32
    S = M.shape[1]
    mf = M.to(acc_dt)
    cos_t, sin_t, g, half_w = folded_ctrl[0].to(acc_dt), folded_ctrl[1].to(acc_dt), folded_ctrl[2].to(acc_dt), folded_ctrl[3].to(acc_dt)
    if S == 4:
        m0, m1, m2, m3 = mf.unbind(dim=1)
        a0, a1 = cos_t[0] * m0 - sin_t[0] * m1, sin_t[0] * m0 + cos_t[0] * m1
        a2, a3 = cos_t[1] * m2 - sin_t[1] * m3, sin_t[1] * m2 + cos_t[1] * m3
        rot = torch.stack(
            (cos_t[2] * a0 - sin_t[2] * a2, cos_t[3] * a1 - sin_t[3] * a3,
             sin_t[2] * a0 + cos_t[2] * a2, sin_t[3] * a1 + cos_t[3] * a3),
            dim=1,
        )
    else:
        m0, m1 = mf.unbind(dim=1)
        rot = torch.stack((cos_t[0] * m0 - sin_t[0] * m1, sin_t[0] * m0 + cos_t[0] * m1), dim=1)
    delta = y.to(acc_dt) - u_in.to(acc_dt)
    delta_eff = delta * (delta.square().mean(dim=-1, keepdim=True) + 1e-5).pow(-0.25)
    M_out = g.view(1, S, 1) * rot + half_w.view(1, S, 1) * delta_eff.unsqueeze(1)
    if unified_read:
        u_out = base_next.to(acc_dt)
    else:
        half_r = folded_ctrl[4].to(acc_dt)
        u_out = base_next.to(acc_dt) + (half_r.view(1, S, 1) * M_out).sum(dim=1)
    return M_out.to(dt), u_out.to(dt)


def fold_static_cavity_ctrl(
    c_f32: torch.Tensor,
    slots: int,
    unified_read: bool,
    theta_scale: float = 1.0,
    init_theta: float = 0.0,
) -> Tuple[torch.Tensor, ...]:
    """Pre-fold a static FP32 controller vector c(k, s) into (cos_t, sin_t, sigmoid(a), 0.5*w[, 0.5*r])."""
    n_theta = 4 if slots == 4 else 1
    theta = c_f32[:n_theta]
    if theta_scale != 1.0:
        theta = float(init_theta) + float(theta_scale) * (theta - float(init_theta))
    g = torch.sigmoid(c_f32[n_theta : n_theta + slots])
    half_w = 0.5 * c_f32[n_theta + slots : n_theta + 2 * slots]
    if unified_read:
        return (torch.cos(theta).contiguous(), torch.sin(theta).contiguous(), g.contiguous(), half_w.contiguous())
    half_r = 0.5 * c_f32[n_theta + 2 * slots : n_theta + 3 * slots]
    return (torch.cos(theta).contiguous(), torch.sin(theta).contiguous(), g.contiguous(), half_w.contiguous(), half_r.contiguous())


class CleanButterflyRes(nn.Module):
    """Self-contained BC-10 Orthogonal Butterfly Cavity + Coda/Wrap Read Controller (zero buffers)."""

    def __init__(
        self,
        hidden_size: int,
        n_blocks: int,
        slots: int = 4,
        unified_read: bool = False,
        dynamic_y: bool = False,
        geo_gate: bool = False,
        shared_bank_gate: bool = False,
        theta_scale: float = 1.0,
        init_theta: float = math.pi / 42.0,
        init_gamma: float = 0.90,
        init_read: float = 0.0,
        bh_init: float = 4.0,
        coda_bh_init: float = -1.0,
    ) -> None:
        super().__init__()
        if slots not in (2, 4):
            raise ValueError(f"clean_butterfly_slots must be 2 or 4, got {slots}")
        self.hidden_size = int(hidden_size)
        self.n_blocks = int(n_blocks)
        self.slots = int(slots)
        self.n_theta = 4 if self.slots == 4 else 1
        self.unified_read = bool(unified_read)
        self.dynamic_y = bool(dynamic_y)
        self.geo_gate = bool(geo_gate)
        self.shared_bank_gate = bool(shared_bank_gate)
        if self.shared_bank_gate and not self.dynamic_y:
            raise ValueError("clean_butterfly_shared_bank_gate=True requires clean_butterfly_dynamic_y=True")
        self.theta_scale = float(theta_scale)
        self.ctrl_dim = self.n_theta + (2 if self.unified_read else 3) * self.slots
        self.read_dim = self.slots + 3
        self.init_theta = float(init_theta)
        self.init_gamma = float(init_gamma)
        self.init_read = float(init_read)
        self.bh_init = float(bh_init)
        self.coda_bh_init = float(coda_bh_init) if float(coda_bh_init) >= 0.0 else self.bh_init

        self.b_base = nn.Parameter(torch.empty(self.ctrl_dim))
        self.b_blk = nn.Parameter(torch.zeros(self.n_blocks, self.ctrl_dim))
        self.b_step = nn.Parameter(torch.zeros(2, self.ctrl_dim))
        self.p_coda = nn.Parameter(torch.zeros(self.read_dim))
        if self.unified_read:
            self.p_wrap = nn.Parameter(torch.zeros(2, self.read_dim))
        if self.dynamic_y:
            self.W_y = nn.Parameter(torch.zeros(self.hidden_size, self.ctrl_dim))
        if self.geo_gate:
            self.W_geo = nn.Parameter(torch.zeros(self.slots, self.ctrl_dim))
        if self.shared_bank_gate:
            self.A_slot = nn.Parameter(torch.empty(self.slots + 1, self.ctrl_dim))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.b_base.zero_()
        self.b_base[: self.n_theta] = self.init_theta
        self.b_base[self.n_theta : self.n_theta + self.slots] = math.log(
            self.init_gamma / (1.0 - self.init_gamma)
        )
        self.b_base[self.n_theta + self.slots : self.n_theta + 2 * self.slots] = 1.0
        if not self.unified_read:
            self.b_base[self.n_theta + 2 * self.slots : self.n_theta + 3 * self.slots] = self.init_read
        self.b_blk.zero_()
        self.b_step.zero_()
        self.p_coda.zero_()
        self.p_coda[0] = self.coda_bh_init
        if self.unified_read:
            self.p_wrap.zero_()
            self.p_wrap[0, 0] = self.bh_init
        if self.dynamic_y:
            self.W_y.zero_()
        if self.geo_gate:
            self.W_geo.zero_()
        if self.shared_bank_gate:
            self.A_slot.fill_(0.25)
            self.A_slot[0] = 1.0

    def eval_c_static(self, blk_i: int, psi1: float, psi2: float, acc_dt: torch.dtype) -> torch.Tensor:
        return (
            self.b_base.to(acc_dt)
            + self.b_blk[blk_i].to(acc_dt)
            + psi1 * self.b_step[0].to(acc_dt)
            + psi2 * self.b_step[1].to(acc_dt)
        )

    def eval_wrap_p(self, psi1: float, acc_dt: torch.dtype) -> torch.Tensor:
        return self.p_wrap[0].to(acc_dt) + psi1 * self.p_wrap[1].to(acc_dt)

    def forward(
        self,
        M: torch.Tensor,
        y: torch.Tensor,
        u_in: torch.Tensor,
        base_next: torch.Tensor,
        blk_i: int,
        psi1: float,
        psi2: float,
        wy_grad_scale: float = 1.0,
        m_hat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        acc_dt = torch.float64 if (y.dtype == torch.float64 or M.dtype == torch.float64) else torch.float32
        c_static = self.eval_c_static(blk_i, psi1, psi2, acc_dt)
        return clean_butterfly_cavity_step(
            M, y, u_in, base_next, c_static,
            unified_read=self.unified_read,
            W_y=self.W_y if self.dynamic_y else None,
            wy_grad_scale=wy_grad_scale,
            W_geo=self.W_geo if self.geo_gate else None,
            m_hat=m_hat if (self.geo_gate or self.shared_bank_gate) else None,
            A_slot=self.A_slot if self.shared_bank_gate else None,
            theta_scale=self.theta_scale,
            init_theta=self.init_theta,
        )
