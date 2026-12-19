"""Exact O(S) Native Varlen FlashAttention-2 (`torch.ops.aten._flash_attention_{forward,backward}`)
& 1-Pass Stop-Grad `Self-Live` (`kv_mode="share_last"`) Custom Autograd.

Zero silent eager fallback on CUDA BF16/FP16:
- CUDA BF16/FP16 ALWAYS uses PyTorch 2.14+cu130 native compiled Blackwell SM103 varlen FlashAttention-2
  (`torch.ops.aten._flash_attention_forward` + `torch.ops.aten._flash_attention_backward`).
- Eager FP64/FP32 path is restricted strictly to CPU / FP64 Gate-3 analytical gradient checks.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch

HAS_ATEN_FA2 = (
    hasattr(torch.ops.aten, "_flash_attention_forward")
    and hasattr(torch.ops.aten, "_flash_attention_backward")
)
HAS_TRAIN_FA2 = HAS_ATEN_FA2


@dataclass
class PackedDocMeta:
    bsz: int
    seq_len: int
    total_tokens: int
    cu_full: torch.Tensor          # int32 [num_docs + 1]
    max_seqlen_full: int
    q_flat: torch.Tensor           # int64 [num_past_queries]
    k_flat: torch.Tensor           # int64 [num_past_queries] (= q_flat - 1)
    cu_past: torch.Tensor          # int32 [num_docs_ge2 + 1]
    max_seqlen_past: int


def build_packed_doc_meta(position_ids: torch.Tensor) -> PackedDocMeta:
    """Construct full-doc and strict-past (`j < i`) varlen int32 indices from `[B, S]` `position_ids`."""
    assert position_ids.ndim == 2, f"Expected [B, S] position_ids, got {position_ids.shape}"
    bsz, seq_len = position_ids.shape
    total = bsz * seq_len
    dev = position_ids.device

    pos_flat = position_ids.reshape(-1)
    is_cont = torch.zeros((total,), dtype=torch.bool, device=dev)
    if total > 1:
        same_row = (torch.arange(1, total, device=dev) % seq_len) != 0
        is_cont[1:] = same_row & (pos_flat[1:] == (pos_flat[:-1] + 1))

    doc_starts = torch.nonzero(~is_cont, as_tuple=False).flatten()
    doc_ends = torch.cat([doc_starts[1:], torch.tensor([total], dtype=doc_starts.dtype, device=dev)], dim=0)
    doc_lens = doc_ends - doc_starts
    max_full = int(doc_lens.max().item()) if doc_lens.numel() > 0 else 0
    cu_full = torch.cat(
        [torch.zeros((1,), dtype=torch.int32, device=dev), doc_lens.to(torch.int32).cumsum(dim=0, dtype=torch.int32)],
        dim=0,
    ).to(torch.int32)

    q_flat = torch.nonzero(is_cont, as_tuple=False).flatten()
    k_flat = q_flat - 1
    past_lens = doc_lens[doc_lens >= 2] - 1
    if past_lens.numel() > 0:
        max_past = int(past_lens.max().item())
        cu_past = torch.cat(
            [torch.zeros((1,), dtype=torch.int32, device=dev), past_lens.to(torch.int32).cumsum(dim=0, dtype=torch.int32)],
            dim=0,
        ).to(torch.int32)
    else:
        max_past = 0
        cu_past = torch.zeros((1,), dtype=torch.int32, device=dev)

    return PackedDocMeta(
        bsz=bsz,
        seq_len=seq_len,
        total_tokens=total,
        cu_full=cu_full,
        max_seqlen_full=max_full,
        q_flat=q_flat,
        k_flat=k_flat,
        cu_past=cu_past,
        max_seqlen_past=max_past,
    )


def repeat_kv_3d(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat `[N, H_kv, D]` -> `[N, H_kv * n_rep, D]` matching HuggingFace `repeat_kv` head ordering."""
    if n_rep == 1:
        return x
    n_tok, h_kv, head_dim = x.shape
    return x[:, :, None, :].expand(n_tok, h_kv, n_rep, head_dim).reshape(n_tok, h_kv * n_rep, head_dim)


def _eager_varlen_causal_fwd_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32/FP64 varlen causal forward returning `(o_past [N, H_q, D], lse_ln [H_q, N])` for Gate-3 FP64 tests."""
    work_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf = q.to(work_dt)
    n_rep = q.shape[1] // k.shape[1]
    kf = repeat_kv_3d(k.to(work_dt), n_rep)
    vf = repeat_kv_3d(v.to(work_dt), n_rep)

    n_tok, h_q, head_dim = qf.shape
    out = torch.empty_like(qf)
    lse = torch.empty((h_q, n_tok), dtype=work_dt, device=q.device)
    cu_cpu = cu_seqlens.tolist()
    for d_idx in range(len(cu_cpu) - 1):
        s, e = int(cu_cpu[d_idx]), int(cu_cpu[d_idx + 1])
        L = e - s
        if L <= 0:
            continue
        qd = qf[s:e].transpose(0, 1)
        kd = kf[s:e].transpose(0, 1)
        vd = vf[s:e].transpose(0, 1)
        scores = torch.matmul(qd, kd.transpose(-1, -2)) * scale
        causal_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
        lse_d = torch.logsumexp(scores, dim=-1)
        probs = torch.exp(scores - lse_d.unsqueeze(-1))
        od = torch.matmul(probs, vd)
        out[s:e] = od.transpose(0, 1)
        lse[:, s:e] = lse_d
    return out.to(q.dtype), lse


def _eager_varlen_causal_bwd_like_fa2(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out_combined: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact FP32/FP64 mathematical twin of FA2 backward using `D_i = <dout_i, out_combined_i>` (`O_eff = o`)."""
    work_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf = q.to(work_dt)
    n_rep = q.shape[1] // k.shape[1]
    kf = repeat_kv_3d(k.to(work_dt), n_rep)
    vf = repeat_kv_3d(v.to(work_dt), n_rep)
    df = dout.to(work_dt)
    of = out_combined.to(work_dt)
    lsef = softmax_lse.to(work_dt)

    dq = torch.zeros_like(qf)
    cu_cpu = cu_seqlens.tolist()
    for d_idx in range(len(cu_cpu) - 1):
        s, e = int(cu_cpu[d_idx]), int(cu_cpu[d_idx + 1])
        L = e - s
        if L <= 0:
            continue
        qd = qf[s:e].transpose(0, 1)
        kd = kf[s:e].transpose(0, 1)
        vd = vf[s:e].transpose(0, 1)
        dd = df[s:e].transpose(0, 1)
        od = of[s:e].transpose(0, 1)
        lse_d = lsef[:, s:e]

        scores = torch.matmul(qd, kd.transpose(-1, -2)) * scale
        causal_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
        probs = torch.exp(scores - lse_d.unsqueeze(-1))

        D_vec = (dd * od).sum(dim=-1, keepdim=True)
        dp = torch.matmul(dd, vd.transpose(-1, -2))
        ds = probs * (dp - D_vec)
        dq_d = torch.matmul(ds, kd) * scale
        dq[s:e] = dq_d.transpose(0, 1)
    return dq.to(q.dtype)


class _AtenVarlenFA2Fn(torch.autograd.Function):
    """O(S) CUDA BF16/FP16 standard causal varlen FA2 via `torch.ops.aten._flash_attention_{forward,backward}`."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_full: torch.Tensor,
        max_full: int,
        scale: float,
    ) -> torch.Tensor:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        cu_i32 = cu_full.to(torch.int32).contiguous()
        out, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
            q_c, k_c, v_c, cu_i32, cu_i32, int(max_full), int(max_full), 0.0, True, False, scale=float(scale)
        )
        ctx.save_for_backward(q_c, k_c, v_c, out, lse, cu_i32, rng_state, unused)
        ctx.max_full = int(max_full)
        ctx.scale = float(scale)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_c, k_c, v_c, out, lse, cu_i32, rng_state, unused = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(),
            q_c,
            k_c,
            v_c,
            out,
            lse,
            cu_i32,
            cu_i32,
            ctx.max_full,
            ctx.max_full,
            0.0,
            True,
            rng_state,
            unused,
            scale=ctx.scale,
        )
        return dq, dk, dv, None, None, None


def standard_varlen_fa2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    doc_meta: PackedDocMeta,
    scale: float | None = None,
) -> torch.Tensor:
    """Standard causal varlen FA2 on `[B, S, H_q, D]` / `[B, S, H_kv, D]` for `per_step`, `plain_l1`, & Stage A."""
    bsz, seq_len, h_q, head_dim = q.shape
    h_kv = k.shape[2]
    if scale is None:
        scale = head_dim ** -0.5

    q_flat = q.reshape(bsz * seq_len, h_q, head_dim)
    k_flat = k.reshape(bsz * seq_len, h_kv, head_dim)
    v_flat = v.reshape(bsz * seq_len, h_kv, head_dim)

    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        assert HAS_ATEN_FA2, "FATAL: Native aten._flash_attention_forward missing — refusing silent eager O(S^2) fallback!"
        out = _AtenVarlenFA2Fn.apply(
            q_flat, k_flat, v_flat, doc_meta.cu_full, doc_meta.max_seqlen_full, float(scale)
        )
        return out.reshape(bsz, seq_len, h_q, head_dim)

    # Strictly CPU / FP32 / FP64 unit-test reference path
    n_rep = h_q // h_kv
    kf = repeat_kv_3d(k_flat, n_rep)
    vf = repeat_kv_3d(v_flat, n_rep)
    out = torch.empty_like(q_flat)
    cu_cpu = doc_meta.cu_full.tolist()
    for d_idx in range(len(cu_cpu) - 1):
        s, e = int(cu_cpu[d_idx]), int(cu_cpu[d_idx + 1])
        L = e - s
        if L <= 0:
            continue
        qd = q_flat[s:e].transpose(0, 1).float()
        kd = kf[s:e].transpose(0, 1).float()
        vd = vf[s:e].transpose(0, 1).float()
        sc = torch.matmul(qd, kd.transpose(-1, -2)) * scale
        cm = torch.triu(torch.ones((L, L), dtype=torch.bool, device=q.device), diagonal=1)
        sc = sc.masked_fill(cm.unsqueeze(0), float("-inf"))
        pr = torch.softmax(sc, dim=-1)
        out[s:e] = torch.matmul(pr, vd).transpose(0, 1).to(q.dtype)
    return out.reshape(bsz, seq_len, h_q, head_dim)


class SelfLiveVarlenAttnFn(torch.autograd.Function):
    """1-Pass Stop-Grad `Self-Live` (`kv_mode="share_last"`) O(S) Native Varlen FA2 + Live Self-Token Fusion."""

    @staticmethod
    def forward(
        ctx,
        q_t: torch.Tensor,          # [N, H_q, D]
        k_t: torch.Tensor,          # [N, H_kv, D]
        v_t: torch.Tensor,          # [N, H_kv, D]
        k_past: torch.Tensor,       # [N, H_kv, D] (detached C^(0))
        v_past: torch.Tensor,       # [N, H_kv, D] (detached C^(0))
        q_flat: torch.Tensor,       # int64 [N_q]
        k_flat: torch.Tensor,       # int64 [N_q]
        cu_past: torch.Tensor,      # int32 [N_docs_ge2 + 1]
        max_past: int,
        scale: float,
    ) -> torch.Tensor:
        n_tok, h_q, head_dim = q_t.shape
        h_kv = k_t.shape[1]
        n_rep = h_q // h_kv
        orig_dt = q_t.dtype
        work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32

        o_comb = repeat_kv_3d(v_t, n_rep).clone()
        has_past = (q_flat.numel() > 0) and (int(max_past) > 0)
        assert not (q_t.is_cuda and orig_dt == torch.float32 and n_tok > 512), "Refusing eager O(S^2) FP32 fallback on long CUDA sequence!"
        is_cuda_lowp = q_t.is_cuda and orig_dt in (torch.bfloat16, torch.float16)
        if is_cuda_lowp:
            assert HAS_ATEN_FA2, "FATAL: Native aten._flash_attention_forward missing — refusing silent eager O(S^2) fallback!"
        use_fa2 = is_cuda_lowp and HAS_ATEN_FA2

        q_sub = kp_sub = vp_sub = kt_sub = vt_sub = o_past = o_sub = lse_past = w = rng_state = unused = None
        cu_i32 = cu_past.to(torch.int32).contiguous()

        if has_past:
            q_sub = q_t.index_select(0, q_flat).contiguous()
            kp_sub = k_past.index_select(0, k_flat).contiguous()
            vp_sub = v_past.index_select(0, k_flat).contiguous()
            kt_sub = k_t.index_select(0, q_flat).contiguous()
            vt_sub = v_t.index_select(0, q_flat).contiguous()

            if use_fa2:
                o_past, lse_past, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
                    q_sub, kp_sub, vp_sub, cu_i32, cu_i32,
                    int(max_past), int(max_past), 0.0, True, False, scale=float(scale),
                )
            else:
                o_past, lse_past = _eager_varlen_causal_fwd_with_lse(
                    q_sub, kp_sub, vp_sub, cu_i32, float(scale)
                )

            kt_rep_f = repeat_kv_3d(kt_sub, n_rep).to(work_dt)
            vt_rep_f = repeat_kv_3d(vt_sub, n_rep).to(work_dt)
            s_self = (q_sub.to(work_dt) * kt_rep_f).sum(dim=-1) * float(scale)  # [N_q, H_q]
            lse_t = lse_past.transpose(0, 1).to(work_dt)                        # [N_q, H_q] (natural-log ln)
            w = torch.sigmoid(s_self - lse_t).unsqueeze(-1)                     # [N_q, H_q, 1]
            o_sub = ((1.0 - w) * o_past.to(work_dt) + w * vt_rep_f).to(orig_dt).contiguous()
            o_comb.index_copy_(0, q_flat, o_sub.to(o_comb.dtype))

        ctx.save_for_backward(
            q_sub, kp_sub, vp_sub, kt_sub, vt_sub,
            o_past, o_sub, lse_past, w, q_flat, cu_i32, rng_state, unused,
        )
        ctx.n_tok = n_tok
        ctx.h_q = h_q
        ctx.h_kv = h_kv
        ctx.head_dim = head_dim
        ctx.max_past = int(max_past)
        ctx.scale = float(scale)
        ctx.has_past = has_past
        ctx.use_fa2 = use_fa2
        ctx.orig_dt = orig_dt
        return o_comb

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            q_sub, kp_sub, vp_sub, kt_sub, vt_sub,
            o_past, o_sub, lse_past, w, q_idx, cu_i32, rng_state, unused,
        ) = ctx.saved_tensors

        n_tok = ctx.n_tok
        h_q = ctx.h_q
        h_kv = ctx.h_kv
        head_dim = ctx.head_dim
        n_rep = h_q // h_kv
        orig_dt = ctx.orig_dt
        work_dt = torch.float64 if orig_dt == torch.float64 else torch.float32

        dq = torch.zeros((n_tok, h_q, head_dim), dtype=orig_dt, device=grad_out.device)
        dk_live = torch.zeros((n_tok, h_kv, head_dim), dtype=orig_dt, device=grad_out.device)
        dv_live = grad_out.to(work_dt).view(n_tok, h_kv, n_rep, head_dim).sum(dim=2).to(orig_dt)

        if ctx.has_past:
            n_q = q_idx.shape[0]
            g_sub_f = grad_out.index_select(0, q_idx).to(work_dt)
            q_sub_f = q_sub.to(work_dt)
            kt_rep_f = repeat_kv_3d(kt_sub, n_rep).to(work_dt)
            vt_rep_f = repeat_kv_3d(vt_sub, n_rep).to(work_dt)
            o_past_f = o_past.to(work_dt)
            wf = w.to(work_dt)

            dv_sub = (wf * g_sub_f).view(n_q, h_kv, n_rep, head_dim).sum(dim=2).to(orig_dt)
            dv_live.index_copy_(0, q_idx, dv_sub)

            gs = wf * (1.0 - wf) * (g_sub_f * (vt_rep_f - o_past_f)).sum(dim=-1, keepdim=True)
            gs_scaled = gs * ctx.scale
            dq_self_f = gs_scaled * kt_rep_f
            dk_sub = (gs_scaled * q_sub_f).view(n_q, h_kv, n_rep, head_dim).sum(dim=2).to(orig_dt)
            dk_live.index_copy_(0, q_idx, dk_sub)

            dO_eff = ((1.0 - wf) * g_sub_f).to(orig_dt).contiguous()
            if ctx.use_fa2:
                # CRITICAL: pass `o_sub` (COMBINED output `o`, NOT `o_past`!) so FA2 backward computes exact D_i = <dO_eff, o>!
                dq_past, _, _ = torch.ops.aten._flash_attention_backward(
                    dO_eff,
                    q_sub,
                    kp_sub,
                    vp_sub,
                    o_sub,
                    lse_past,
                    cu_i32,
                    cu_i32,
                    ctx.max_past,
                    ctx.max_past,
                    0.0,
                    True,
                    rng_state,
                    unused,
                    scale=ctx.scale,
                )
            else:
                dq_past = _eager_varlen_causal_bwd_like_fa2(
                    dO_eff, q_sub, kp_sub, vp_sub, o_sub, lse_past, cu_i32, ctx.scale
                )

            dq_tot = (dq_past.to(work_dt) + dq_self_f).to(orig_dt)
            dq.index_copy_(0, q_idx, dq_tot)

        return dq, dk_live, dv_live, None, None, None, None, None, None, None


def self_live_varlen_fa2(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    k_past: torch.Tensor,
    v_past: torch.Tensor,
    doc_meta: PackedDocMeta,
    scale: float | None = None,
) -> torch.Tensor:
    """Apply `Self-Live` (`kv_mode="share_last"`) attention on `[B, S, H_q, D]` / `[B, S, H_kv, D]`."""
    bsz, seq_len, h_q, head_dim = q_t.shape
    h_kv = k_t.shape[2]
    if scale is None:
        scale = head_dim ** -0.5
    n_tok = bsz * seq_len
    out_flat = SelfLiveVarlenAttnFn.apply(
        q_t.reshape(n_tok, h_q, head_dim),
        k_t.reshape(n_tok, h_kv, head_dim),
        v_t.reshape(n_tok, h_kv, head_dim),
        k_past.reshape(n_tok, h_kv, head_dim).detach(),
        v_past.reshape(n_tok, h_kv, head_dim).detach(),
        doc_meta.q_flat,
        doc_meta.k_flat,
        doc_meta.cu_past,
        doc_meta.max_seqlen_past,
        scale,
    )
    return out_flat.reshape(bsz, seq_len, h_q, head_dim)
