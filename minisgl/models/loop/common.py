"""What the looped model is built from: the decoder layer that writes one KV-cache layer per step it runs, the model
shell around its `hidden`, and the AttnRes mixture as one Triton kernel."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Sequence

import torch
import triton
import triton.language as tl
from minisgl.core import get_global_ctx
from minisgl.layers import (
    AttentionLayer,
    BaseOP,
    OPList,
    ParallelLMHead,
    RMSNormFused,
    VocabParallelEmbedding,
)

from ..base import BaseLLMModel
from ..utils import GatedMLP, RopeAttn

if TYPE_CHECKING:
    from ..config import ModelConfig


class Vectors(BaseOP):
    """A loopres `ParameterList` of vectors, under the same names."""

    def __init__(self, count: int, size: int):
        for index in range(count):
            setattr(self, str(index), torch.empty(size))

    def __getitem__(self, index: int) -> torch.Tensor:
        return getattr(self, str(index))


class LoopLayer(BaseOP):
    """A decoder layer whose attention, at the `slot`-th step it runs, writes KV-cache layer `cache_ids[slot]`."""

    def __init__(self, config: ModelConfig, cache_ids: Sequence[int]):
        self.self_attn = RopeAttn(config, cache_ids[0], has_qk_norm=True)
        self.mlp = GatedMLP(config)
        self.input_layernorm = RMSNormFused(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormFused(config.hidden_size, config.rms_norm_eps)
        first = self.self_attn.attn
        if len(set(cache_ids)) == 1:
            self._attn = [first] * len(cache_ids)
        else:
            self._attn = [first] + [
                AttentionLayer(
                    layer_id=cache_id, num_qo_heads=config.num_qo_heads, num_kv_heads=config.num_kv_heads,
                    head_dim=config.head_dim, rotary_config=config.rotary_config, q_norm=first.q_norm, k_norm=first.k_norm,
                )
                for cache_id in cache_ids[1:]
            ]

    def _project_qkv(self, x: torch.Tensor, slot: int = 0, x_q: torch.Tensor | None = None) -> torch.Tensor:
        if x_q is None:
            return self.self_attn.qkv_proj.forward(x)
        qkv_proj = self.self_attn.qkv_proj
        q_dim = self._attn[slot].qo_attn_dim
        w = qkv_proj.weight
        b = getattr(qkv_proj, "bias", None)
        q = torch.nn.functional.linear(x_q, w[:q_dim], None if b is None else b[:q_dim])
        kv = torch.nn.functional.linear(x, w[q_dim:], None if b is None else b[q_dim:])
        return torch.cat([q, kv], dim=-1)

    def attention(self, x: torch.Tensor, slot: int = 0, x_q: torch.Tensor | None = None) -> torch.Tensor:
        """The attention update of `x`, the normed input (with optional decoupled `x_q` for MUDD-Q)."""
        return self.self_attn.o_proj.forward(self._attn[slot].forward(self._project_qkv(x, slot, x_q=x_q)))

    def _qkv_post_rope(self, x: torch.Tensor, slot: int = 0, x_q: torch.Tensor | None = None):
        from minisgl.core import get_global_ctx

        ctx = get_global_ctx()
        attn = self._attn[slot]
        qkv = self._project_qkv(x, slot, x_q=x_q)
        q, k, v = qkv.split([attn.qo_attn_dim, attn.kv_attn_dim, attn.kv_attn_dim], dim=-1)
        if attn.q_norm is not None:
            attn.q_norm.forward_inplace(q.view(-1, attn.num_qo_heads, attn.head_dim))
        if attn.k_norm is not None:
            attn.k_norm.forward_inplace(k.view(-1, attn.num_kv_heads, attn.head_dim))
        q, k = attn.rotary.forward(ctx.batch.positions, q, k)
        return (
            q.view(-1, attn.num_qo_heads, attn.head_dim),
            k.view(-1, attn.num_kv_heads, attn.head_dim),
            v.view(-1, attn.num_kv_heads, attn.head_dim),
            attn,
            ctx,
        )

    def attention_capture_kv(self, x: torch.Tensor, slot: int = 0, x_q: torch.Tensor | None = None):
        q, k, v, attn, ctx = self._qkv_post_rope(x, slot, x_q=x_q)
        o = ctx.attn_backend.forward(
            q, k.reshape(-1, attn.kv_attn_dim), v.reshape(-1, attn.kv_attn_dim), attn.layer_id, ctx.batch
        )
        return self.self_attn.o_proj.forward(o.view(-1, attn.qo_attn_dim)), (k.detach().clone(), v.detach().clone())

    def attention_self_live_prefill(
        self,
        x: torch.Tensor,
        k_last: torch.Tensor,
        v_last: torch.Tensor,
        slot: int = 0,
        x_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact Self-Live prefill attention for steps 0..L-2:
        each token m attends strictly to committed past final-step KV (`[cached_prefix, k_last[0..m-1]]`)
        fused online with live self-diagonal `(k_live[m], v_live[m])`.
        Supports both fresh prefill (`cached_len == 0`) and radix/chunked prefill (`cached_len > 0`).
        """
        import math
        from flashinfer.prefill import single_prefill_with_kv_cache

        q, k_live, v_live, attn, ctx = self._qkv_post_rope(x, slot, x_q=x_q)
        scale = attn.head_dim**-0.5
        ln2 = math.log(2.0)
        n_rep = attn.num_qo_heads // attn.num_kv_heads
        v_live_rep = v_live.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_live
        k_live_rep = k_live.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_live
        out = v_live_rep.clone()

        k_pool = ctx.kv_cache.k_cache(attn.layer_id).view(-1, attn.num_kv_heads, attn.head_dim)
        v_pool = ctx.kv_cache.v_cache(attn.layer_id).view(-1, attn.num_kv_heads, attn.head_dim)

        off = 0
        for req in ctx.batch.reqs:
            C = int(req.cached_len)
            E = int(req.extend_len)
            if E <= 0:
                continue
            q_r = q[off : off + E]
            kl_r = k_live_rep[off : off + E]
            vl_r = v_live_rep[off : off + E]
            kL_r = k_last[off : off + E]
            vL_r = v_last[off : off + E]

            if C > 0:
                slots = ctx.page_table[req.table_idx, :C].to(torch.long)
                k_pref = k_pool.index_select(0, slots)
                v_pref = v_pool.index_select(0, slots)
                if E > 1:
                    k_past = torch.cat([k_pref, kL_r[:-1]], dim=0).contiguous()
                    v_past = torch.cat([v_pref, vL_r[:-1]], dim=0).contiguous()
                else:
                    k_past = k_pref.contiguous()
                    v_past = v_pref.contiguous()
                o_past, lse_log2 = single_prefill_with_kv_cache(
                    q_r.contiguous(), k_past, v_past, causal=True, kv_layout="NHD", sm_scale=scale, return_lse=True
                )
                lse_ln = lse_log2.float() * ln2
                s_self = (q_r.float() * kl_r.float()).sum(dim=-1) * scale
                w = torch.sigmoid(s_self - lse_ln).unsqueeze(-1)
                out[off : off + E] = ((1.0 - w) * o_past.float() + w * vl_r.float()).to(q.dtype)
            elif E > 1:
                # Token 0 has no past (out[off] already holds vl_r[0]); tokens 1..E-1 attend strictly to 0..E-2
                q_sub = q_r[1:].contiguous()
                k_sub = kL_r[:-1].contiguous()
                v_sub = vL_r[:-1].contiguous()
                o_past, lse_log2 = single_prefill_with_kv_cache(
                    q_sub, k_sub, v_sub, causal=True, kv_layout="NHD", sm_scale=scale, return_lse=True
                )
                lse_ln = lse_log2.float() * ln2
                s_self = (q_sub.float() * kl_r[1:].float()).sum(dim=-1) * scale
                w = torch.sigmoid(s_self - lse_ln).unsqueeze(-1)
                out[off + 1 : off + E] = ((1.0 - w) * o_past.float() + w * vl_r[1:].float()).to(q.dtype)
            off += E
        assert off == q.shape[0], f"Self-Live prefill token count mismatch: {off} != {q.shape[0]}"
        return self.self_attn.o_proj.forward(out.reshape(-1, attn.qo_attn_dim))

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None, slot: int = 0):
        """The stock layer: `x` and `residual` as `Qwen3DecoderLayer` takes and returns them."""
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.attention(x, slot)
        x, residual = self.post_attention_layernorm.forward(x, residual)
        return self.mlp.forward(x), residual


class LoopModel(BaseLLMModel):
    """The served model: `hidden` maps the batch's token ids to the final normed hidden state the LM head reads,
    under the training-side checkpoint names."""

    def __init__(self, config: ModelConfig, layers: List[BaseOP]):
        self.model = _Stack(config, layers)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
        )
        super().__init__()

    @abstractmethod
    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor: ...

    def forward(self) -> torch.Tensor:
        return self.lm_head.forward(self.hidden(get_global_ctx().batch.input_ids))

    def normed(self, x: torch.Tensor) -> torch.Tensor:
        """`x` under the final norm."""
        return self.model.norm.forward(x)[0]


class _Stack(BaseOP):
    def __init__(self, config: ModelConfig, layers: List[BaseOP]):
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = OPList(layers)
        self.norm = RMSNormFused(config.hidden_size, config.rms_norm_eps)


def layers(config: ModelConfig, first: int, last: int, steps: int) -> List[BaseOP]:
    """The base stack with layers `[first, last)` run `steps` times and the others once, in `stack_ids`'s layout."""
    kv_mode = config.loop.get("kv_mode", "per_step")
    return [LoopLayer(config, ids) for ids in stack_ids(config.loop["base_layers"], first, last, steps, kv_mode=kv_mode)]


def run(layers: Sequence[LoopLayer], x: torch.Tensor) -> torch.Tensor:
    """The stock residual stream through `layers` from `x`. `x` is left as it is, which the fused norms, adding
    into the stream in place, would not."""
    x, residual = x.clone(), None
    for layer in layers:
        x, residual = layer.forward(x, residual)
    return x if residual is None else x + residual


def cache_layers(loop: Dict[str, Any]) -> int:
    """The KV-cache layers: exact constant 1x (`base_layers`) under `share_last`, else Lx under `per_step`."""
    if loop.get("kv_mode", "per_step") == "share_last":
        return loop["base_layers"]
    first, last = loop["loop_layers"]
    return loop["base_layers"] + (loop["steps"] - 1) * (last - first)


def stack_ids(layers: int, first: int, last: int, steps: int, kv_mode: str = "per_step") -> List[List[int]]:
    """Each layer's physical KV-cache layer IDs."""
    if kv_mode == "share_last":
        return [[i] * (steps if first <= i < last else 1) for i in range(layers)]
    ids: List[List[int]] = [[] for _ in range(layers)]
    count = 0
    for layer in [*range(first), *(index for _ in range(steps) for index in range(first, last)), *range(last, layers)]:
        ids[layer].append(count)
        count += 1
    return ids


@triton.jit
def _mix_kernel(
    out_ptr, sources, biases, key_ptr, norm_ptr, key_eps, norm_eps,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr, SOURCES: tl.constexpr, NORM: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    mask = col < HIDDEN
    row = tl.program_id(0).to(tl.int64)
    offsets = row * HIDDEN + col
    dtype = out_ptr.dtype.element_ty
    key = tl.load(key_ptr + col, mask=mask, other=0.0)
    peak = float("-inf")
    total = 0.0
    acc = tl.zeros([BLOCK], tl.float32)
    # Online softmax over the sources, each read once.
    for index in tl.static_range(SOURCES):
        source = tl.load(sources[index] + offsets, mask=mask, other=0.0).to(tl.float32)
        logit = biases[index]
        logit += tl.sum(source * key, 0) * tl.rsqrt(tl.sum(source * source, 0) / HIDDEN + key_eps)
        new_peak = tl.maximum(peak, logit)
        scale = tl.exp(peak - new_peak)
        weight = tl.exp(logit - new_peak)
        total = total * scale + weight
        acc = acc * scale + weight * source
        peak = new_peak
    out = (acc / total).to(dtype)
    if NORM:
        # As HF's RMSNorm: normalised in float32, cast, then scaled.
        x = out.to(tl.float32)
        x = (x * tl.rsqrt(tl.sum(x * x, 0) / HIDDEN + norm_eps)).to(dtype).to(tl.float32)
        out = (x * tl.load(norm_ptr + col, mask=mask, other=0.0).to(tl.float32)).to(dtype)
    tl.store(out_ptr + offsets, out, mask=mask)


def mix(
    sources: List[torch.Tensor], bias: List[float], key: torch.Tensor, key_eps: float, norm: RMSNormFused | None = None
) -> torch.Tensor:
    """loopres's AttnRes mixture of `sources`: their average under the softmax of `bias` plus each source's dot
    product with `key` over its root mean square; then under `norm` that RMS norm. One kernel, one program per
    row."""
    rows, hidden = sources[0].shape
    out = torch.empty_like(sources[0])
    _mix_kernel[(rows,)](
        out, tuple(sources), tuple(bias), key, sources[0] if norm is None else norm.weight, key_eps,
        0.0 if norm is None else norm.eps,
        HIDDEN=hidden, BLOCK=triton.next_power_of_2(hidden), SOURCES=len(sources), NORM=norm is not None,
    )
    return out
