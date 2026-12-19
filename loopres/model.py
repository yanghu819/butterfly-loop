"""A Qwen3 causal LM under LoopRes (`kv_mode="per_step"`) or Pure Self-Live (`kv_mode="share_last"`, constant 1x KV).

Minimal 1-primitive extension of official `NUS-HPC-AI-Lab/LoopRes` (`loopres/model.py`):
  - `kv_mode == "per_step"` (default): 100% byte-for-byte identical to official NUS LoopRes (`L*core` extra KV layers).
  - `kv_mode == "share_last"` (Ours — Pure Self-Live): exact constant `1x` physical KV cache (`num_hidden_layers` total
    for ALL loop depths `L >= 1`). During parallel training:
      * Stage A (`torch.no_grad()`, gradient checkpointing off): captures final-step (`t = L-1`) post-RoPE `(K_{L-1}, V_{L-1})`.
      * Stage B (1 differentiable pass): steps `0..L-2` attend strictly to past final-step `(K_{L-1}[0..i-1], V_{L-1}[0..i-1])`
        fused online with live self-diagonal `(k_t[i], v_t[i])` via exact `O_eff = o` varlen FA2 analytical backward;
        final step `t = L-1` runs live causal FA2 (`[K_{L-1}[0..i-1], k_{L-1}[i]] == K_{L-1}[0..i]`), preserving full
        past-token `W_k / W_v` gradients with zero future or cross-document leakage.
    During autoregressive cached decoding, every core layer overwrites its single physical KV slot `layer_idx = index`
    in place across loop steps `t = 0..L-1`.
"""

from __future__ import annotations

from collections.abc import Mapping
import inspect
import math
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3Model,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

_CCM_CACHE_KW = "cache" if "cache" in inspect.signature(create_causal_mask).parameters else "past_key_values"
_ATTN_CACHE_KW = "cache" if "cache" in inspect.signature(Qwen3Attention.forward).parameters else "past_key_values"

from loopres.kernels import loopres_read
from loopres.butterfly_cavity_50 import ButterflyCavity50Block
from loopres.butterfly_cavity_70 import (
    ButterflyCavity70PureBlock,
    bc70_build_bank,
    bc70_sm6_coda,
    bc70_sm6_sublayer,
    make_bc7_k_slots,
)
from loopres.butterfly_cavity_80 import (
    bc80_build_bank,
    bc80_read_coda,
    bc80_read_sublayer,
    make_bc8_k_slots,
)
from loopres.clean_butterfly_res import (
    CleanButterflyRes,
    bc10_step_phase,
    clean_butterfly_build_bank,
    clean_butterfly_read,
)
from loopres.self_live_fa2 import PackedDocMeta, build_packed_doc_meta, self_live_varlen_fa2


class _StatsSink:
    """Opaque non-pytree container so FSDP2 pre-forward tree_map never copies the list."""

    __slots__ = ("items",)

    def __init__(self) -> None:
        self.items: list[torch.Tensor] = []

    def append(self, item: torch.Tensor) -> None:
        self.items.append(item)


def _bc9_step_phase(step: int, steps: int) -> tuple[float, float]:
    """Zero-mean orthogonal quadratic step-phase basis on normalized depth phi = step / (L - 1) in [0, 1]."""
    if steps <= 1:
        return 0.0, 0.0
    phi = float(step) / float(steps - 1)
    d = phi - 0.5
    return d, d * d - (1.0 / 6.0)


class LoopResConfig(Qwen3Config):
    """`Qwen3Config` plus LoopRes (`kv_mode="per_step"`) or Pure Self-Live (`kv_mode="share_last"`, 1x KV)."""

    model_type = "loopres"

    def __init__(
        self,
        steps: int = 3,
        loop_layers: tuple[int, int] = (7, 21),
        attn_res_blocks: int = 2,
        previous_step: int = 1,
        kv_mode: str = "per_step",
        residual_mode: str = "attn_res",
        macro_blocks: int = 7,
        bc4_groups: int = 16,
        bc4_init_theta: float = 0.39269908169872414,
        bc4_init_gamma: float = 0.88,
        bc4_init_read: float = 0.05,
        bc4_no_rot: bool = False,
        bc4_no_damp: bool = False,
        bc4_no_channel: bool = False,
        bc4_softmax_read: bool = False,
        bc50_norm_p: float = 0.50,
        bc7_bh_init: float = 3.0,
        bc8_cosine_read: bool = False,
        bc8_mudd_q: bool = True,
        bc8_macro_blocks: int = 0,
        bc8_depth_bias: bool = False,
        bc8_depth_bias_scale: float = 0.0,
        bc9_step_phase: bool = False,
        bc9_wrap_carry: bool = False,
        clean_butterfly_slots: int = 4,
        clean_butterfly_unified_read: bool = False,
        clean_butterfly_dynamic_y: bool = False,
        clean_butterfly_geo_gate: bool = False,
        clean_butterfly_shared_bank_gate: bool = False,
        clean_butterfly_theta_scale: float = 1.0,
        clean_butterfly_init_theta: float | None = None,
        clean_butterfly_init_gamma: float = 0.90,
        clean_butterfly_init_read: float = 0.0,
        clean_butterfly_bh_init: float = 4.0,
        clean_butterfly_coda_bh_init: float = -1.0,
        clean_butterfly_cavity_lr: float = 4.0e-4,
        clean_butterfly_read_lr: float = 4.0e-3,
        **kwargs: Any,
    ) -> None:
        first, last = loop_layers
        if attn_res_blocks < 1 or (last - first) % attn_res_blocks:
            raise ValueError("attn_res_blocks must be positive and divide the core layers")
        if kv_mode not in ("per_step", "share_last"):
            raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected 'per_step' or 'share_last'")
        _bc_modes = (
            "butterfly_cavity_bc50",
            "butterfly_cavity_bc70", "butterfly_cavity_bc70_pure",
            "butterfly_cavity_bc80",
            "clean_butterfly_res",
        )
        if residual_mode not in ("attn_res", *_bc_modes):
            raise ValueError(f"Unsupported residual_mode={residual_mode!r}")
        if residual_mode in _bc_modes and residual_mode != "butterfly_cavity_bc80" and (last - first) % macro_blocks:
            raise ValueError("macro_blocks must divide core layers")
        if residual_mode == "butterfly_cavity_bc80" and int(bc8_macro_blocks) > 0 and (last - first) % int(bc8_macro_blocks):
            raise ValueError("bc8_macro_blocks must divide core layers")
        self.steps = int(steps)
        self.loop_layers = list(loop_layers)
        self.attn_res_blocks = int(attn_res_blocks)
        self.previous_step = int(previous_step)
        self.kv_mode = str(kv_mode)
        self.residual_mode = str(residual_mode)
        self.macro_blocks = int(macro_blocks)
        self.bc4_groups = int(bc4_groups)
        self.bc4_init_theta = float(bc4_init_theta)
        self.bc4_init_gamma = float(bc4_init_gamma)
        self.bc4_init_read = float(bc4_init_read)
        self.bc4_no_rot = bool(bc4_no_rot)
        self.bc4_no_damp = bool(bc4_no_damp)
        self.bc4_no_channel = bool(bc4_no_channel)
        self.bc4_softmax_read = bool(bc4_softmax_read)
        self.bc50_norm_p = float(bc50_norm_p)
        self.bc7_bh_init = float(bc7_bh_init)
        self.bc8_cosine_read = bool(bc8_cosine_read)
        self.bc8_mudd_q = bool(bc8_mudd_q)
        self.bc8_macro_blocks = int(bc8_macro_blocks)
        self.bc8_depth_bias = bool(bc8_depth_bias)
        self.bc8_depth_bias_scale = float(bc8_depth_bias_scale)
        self.bc9_step_phase = bool(bc9_step_phase)
        self.bc9_wrap_carry = bool(bc9_wrap_carry)
        if int(clean_butterfly_slots) not in (2, 4):
            raise ValueError(f"clean_butterfly_slots must be 2 or 4, got {clean_butterfly_slots}")
        self.clean_butterfly_slots = int(clean_butterfly_slots)
        self.clean_butterfly_unified_read = bool(clean_butterfly_unified_read)
        self.clean_butterfly_dynamic_y = bool(clean_butterfly_dynamic_y)
        self.clean_butterfly_geo_gate = bool(clean_butterfly_geo_gate)
        self.clean_butterfly_shared_bank_gate = bool(clean_butterfly_shared_bank_gate)
        if self.clean_butterfly_shared_bank_gate and not self.clean_butterfly_dynamic_y:
            raise ValueError("clean_butterfly_shared_bank_gate=True requires clean_butterfly_dynamic_y=True")
        self.clean_butterfly_theta_scale = float(clean_butterfly_theta_scale)
        self.clean_butterfly_init_theta = None if clean_butterfly_init_theta is None else float(clean_butterfly_init_theta)
        self.clean_butterfly_init_gamma = float(clean_butterfly_init_gamma)
        self.clean_butterfly_init_read = float(clean_butterfly_init_read)
        self.clean_butterfly_bh_init = float(clean_butterfly_bh_init)
        self.clean_butterfly_coda_bh_init = float(clean_butterfly_coda_bh_init)
        self.clean_butterfly_cavity_lr = float(clean_butterfly_cavity_lr)
        self.clean_butterfly_read_lr = float(clean_butterfly_read_lr)
        super().__init__(**kwargs)


class LoopLayer(Qwen3DecoderLayer):
    """`Qwen3DecoderLayer` extended with LoopRes read and optional Self-Live (`share_last`) attention."""

    def _run_self_live_attention(
        self,
        normed_x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: DynamicCache | None,
        doc_meta: PackedDocMeta | None,
        past_k: torch.Tensor | None,
        past_v: torch.Tensor | None,
        capture_kv: bool,
        overwrite_cache: bool,
        extra_kwargs: dict[str, Any],
        normed_q: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn = self.self_attn
        x_q = normed_x if normed_q is None else normed_q
        input_shape = x_q.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)

        q = attn.q_norm(attn.q_proj(x_q).view(hidden_shape)).transpose(1, 2)  # [B, Hq, S, D]
        k = attn.k_norm(attn.k_proj(normed_x).view(hidden_shape)).transpose(1, 2)  # [B, Hkv, S, D]
        v = attn.v_proj(normed_x).view(hidden_shape).transpose(1, 2)  # [B, Hkv, S, D]
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        captured: tuple[torch.Tensor, torch.Tensor] | None = (
            (k.transpose(1, 2).detach(), v.transpose(1, 2).detach()) if capture_kv else None
        )

        # Parallel Self-Live strict-past + live-diagonal exact FA2 path (Stage B, steps 0..L-2)
        if past_k is not None and past_v is not None and doc_meta is not None:
            o = self_live_varlen_fa2(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                past_k,
                past_v,
                doc_meta,
                scale=attn.scaling,
            )  # [B, S, Hq, D]
            return attn.o_proj(o.reshape(*input_shape, -1).contiguous()), captured

        # Autoregressive cached decode/prefill path with 1x in-place KV overwrite across loop steps
        if past_key_values is not None:
            if overwrite_cache:
                seq_q = k.shape[2]
                layer_cache = past_key_values.layers[attn.layer_idx]
                layer_cache.keys[:, :, -seq_q:, :] = k
                layer_cache.values[:, :, -seq_q:, :] = v
                k, v = layer_cache.keys, layer_cache.values
            else:
                k, v = past_key_values.update(k, v, attn.layer_idx, kwargs=extra_kwargs)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            attn.config._attn_implementation, eager_attention_forward
        )
        attn_output, _ = attention_interface(
            attn,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0 if not attn.training else attn.attention_dropout,
            scaling=attn.scaling,
            sliding_window=attn.sliding_window,
            **extra_kwargs,
        )
        return attn.o_proj(attn_output.reshape(*input_shape, -1).contiguous()), captured

    def forward(
        self,
        hidden_states,
        sources=None,
        step: int = 0,
        update_key=None,
        doc_meta: PackedDocMeta | None = None,
        past_k: torch.Tensor | None = None,
        past_v: torch.Tensor | None = None,
        capture_kv: bool = False,
        overwrite_cache: bool = False,
        s_hat: torch.Tensor | None = None,
        bc7_k_slots: torch.Tensor | None = None,
        bc7_bh_init: float = 3.0,
        bc7_attn_stats: list | None = None,
        bc7_mlp_stats: list | None = None,
        bc8_k_slots: torch.Tensor | None = None,
        bc8_bh_init: float = 4.0,
        bc8_cosine_read: bool = False,
        bc8_mudd_q: bool = False,
        bc8_q_stats: Any = None,
        bc8_kv_stats: Any = None,
        bc8_mlp_stats: Any = None,
        bc9_step_psi1: float = 0.0,
        bc9_step_psi2: float = 0.0,
        bc9_read_scale: float = 0.0,
        bc10_read: bool = False,
        bc10_psi1: float = 0.0,
        bc10_psi2: float = 0.0,
        bc10_attn_stats: Any = None,
        bc10_mlp_stats: Any = None,
        **attention,
    ):
        # 1. Attention: read sources, add attention output to block update sum
        read = hidden_states
        if sources is not None:
            pairs = [*sources] if hidden_states is None else [*sources, (hidden_states, update_key)]
            read = loopres_read(pairs, self.attn_loop_key[step], self.attn_content_key[step], self.attn_content_norm)

        normed_q = None
        if s_hat is not None and bc10_read:
            _acc_dt = torch.float64 if read.dtype == torch.float64 else torch.float32
            _p_attn = (
                self.bc10_attn_p[0].to(_acc_dt)
                + bc10_psi1 * self.bc10_attn_p[1].to(_acc_dt)
                + bc10_psi2 * self.bc10_attn_p[2].to(_acc_dt)
            )
            normed_read = clean_butterfly_read(
                read, s_hat, _p_attn, self.input_layernorm.weight,
                eps=self.input_layernorm.variance_epsilon, is_coda=False, stats_out=bc10_attn_stats,
            )
        elif s_hat is not None and bc8_k_slots is not None:
            _acc_dt = torch.float64 if read.dtype == torch.float64 else torch.float32
            _has_sp = (bc9_read_scale != 0.0) and hasattr(self, "bc9_mlp_step")
            if bc8_mudd_q:
                _q_pb = (
                    bc9_read_scale * (bc9_step_psi1 * self.bc9_q_step[0].to(_acc_dt) + bc9_step_psi2 * self.bc9_q_step[1].to(_acc_dt))
                    if _has_sp else None
                )
                _kv_pb = (
                    bc9_read_scale * (bc9_step_psi1 * self.bc9_kv_step[0].to(_acc_dt) + bc9_step_psi2 * self.bc9_kv_step[1].to(_acc_dt))
                    if _has_sp else None
                )
                normed_q = bc80_read_sublayer(
                    read, s_hat, self.bc8_q_p, getattr(self, "bc8_q_q", None), bc8_k_slots,
                    self.input_layernorm.weight, cosine_read=bc8_cosine_read, b_h_init=bc8_bh_init,
                    eps=self.input_layernorm.variance_epsilon, stats_out=bc8_q_stats,
                    proj_bias=_q_pb,
                )
                normed_read = bc80_read_sublayer(
                    read, s_hat, self.bc8_kv_p, getattr(self, "bc8_kv_q", None), bc8_k_slots,
                    self.input_layernorm.weight, cosine_read=bc8_cosine_read, b_h_init=bc8_bh_init,
                    eps=self.input_layernorm.variance_epsilon, stats_out=bc8_kv_stats,
                    proj_bias=_kv_pb,
                )
            else:
                _attn_pb = (
                    bc9_read_scale * (bc9_step_psi1 * self.bc9_attn_step[0].to(_acc_dt) + bc9_step_psi2 * self.bc9_attn_step[1].to(_acc_dt))
                    if _has_sp else None
                )
                normed_read = bc80_read_sublayer(
                    read, s_hat, self.bc8_attn_p, getattr(self, "bc8_attn_q", None), bc8_k_slots,
                    self.input_layernorm.weight, cosine_read=bc8_cosine_read, b_h_init=bc8_bh_init,
                    eps=self.input_layernorm.variance_epsilon, stats_out=bc8_kv_stats,
                    proj_bias=_attn_pb,
                )
        elif s_hat is not None and bc7_k_slots is not None:
            normed_read = bc70_sm6_sublayer(
                read, s_hat, self.bc7_attn_p, self.bc7_attn_q, bc7_k_slots,
                self.input_layernorm.weight, b_h_init=bc7_bh_init,
                eps=self.input_layernorm.variance_epsilon, stats_out=bc7_attn_stats,
            )
        else:
            normed_read = self.input_layernorm(read)
        captured = None
        if normed_q is not None or past_k is not None or capture_kv or overwrite_cache:
            extra_kw = {
                k: v
                for k, v in attention.items()
                if k not in ("position_embeddings", "attention_mask", "cache", "past_key_values")
            }
            update, captured = self._run_self_live_attention(
                normed_x=normed_read,
                position_embeddings=attention["position_embeddings"],
                attention_mask=attention.get("attention_mask"),
                past_key_values=attention.get("cache", attention.get("past_key_values")),
                doc_meta=doc_meta,
                past_k=past_k,
                past_v=past_v,
                capture_kv=capture_kv,
                overwrite_cache=overwrite_cache,
                extra_kwargs=extra_kw,
                normed_q=normed_q,
            )
        else:
            update = self.self_attn(hidden_states=normed_read, **attention)[0]
        hidden_states = update if hidden_states is None else hidden_states + update

        # 2. MLP: read again with updated sum, add MLP output
        read = hidden_states
        if sources is not None:
            pairs = [*sources, (hidden_states, update_key)]
            read = loopres_read(pairs, self.mlp_loop_key[step], self.mlp_content_key[step], self.mlp_content_norm)
        if s_hat is not None and bc10_read:
            _mlp_acc_dt = torch.float64 if read.dtype == torch.float64 else torch.float32
            _p_mlp = (
                self.bc10_mlp_p[0].to(_mlp_acc_dt)
                + bc10_psi1 * self.bc10_mlp_p[1].to(_mlp_acc_dt)
                + bc10_psi2 * self.bc10_mlp_p[2].to(_mlp_acc_dt)
            )
            normed_mlp = clean_butterfly_read(
                read, s_hat, _p_mlp, self.post_attention_layernorm.weight,
                eps=self.post_attention_layernorm.variance_epsilon, is_coda=False, stats_out=bc10_mlp_stats,
            )
            out = hidden_states + self.mlp(normed_mlp)
        elif s_hat is not None and bc8_k_slots is not None:
            _mlp_acc_dt = torch.float64 if read.dtype == torch.float64 else torch.float32
            _mlp_pb = (
                bc9_read_scale * (bc9_step_psi1 * self.bc9_mlp_step[0].to(_mlp_acc_dt) + bc9_step_psi2 * self.bc9_mlp_step[1].to(_mlp_acc_dt))
                if ((bc9_read_scale != 0.0) and hasattr(self, "bc9_mlp_step")) else None
            )
            normed_mlp = bc80_read_sublayer(
                read, s_hat, self.bc8_mlp_p, getattr(self, "bc8_mlp_q", None), bc8_k_slots,
                self.post_attention_layernorm.weight, cosine_read=bc8_cosine_read, b_h_init=bc8_bh_init,
                eps=self.post_attention_layernorm.variance_epsilon, stats_out=bc8_mlp_stats,
                proj_bias=_mlp_pb,
            )
            out = hidden_states + self.mlp(normed_mlp)
        elif s_hat is not None and bc7_k_slots is not None:
            normed_mlp = bc70_sm6_sublayer(
                read, s_hat, self.bc7_mlp_p, self.bc7_mlp_q, bc7_k_slots,
                self.post_attention_layernorm.weight, b_h_init=bc7_bh_init,
                eps=self.post_attention_layernorm.variance_epsilon, stats_out=bc7_mlp_stats,
            )
            out = hidden_states + self.mlp(normed_mlp)
        else:
            out = hidden_states + self.mlp(self.post_attention_layernorm(read))
        if self.training and sources is not None and step == 0 and hasattr(self, "attn_loop_key") and len(self.attn_loop_key) > 1:
            z = sum(k.sum() for k in (*self.attn_loop_key, *self.mlp_loop_key, *self.attn_content_key, *self.mlp_content_key))
            out = out + 0.0 * z.to(out.dtype)
        return (out, captured) if capture_kv else out


class LoopResModel(Qwen3Model):
    """The LoopRes / Self-Live decoder stack."""

    config_class = LoopResConfig

    def __init__(self, config: LoopResConfig) -> None:
        super().__init__(config)
        first, last = config.loop_layers
        hidden, eps = config.hidden_size, config.rms_norm_eps
        share_last = getattr(config, "kv_mode", "per_step") == "share_last"
        residual_mode = getattr(config, "residual_mode", "attn_res")

        for index, layer in enumerate(self.layers):
            layer.__class__ = LoopLayer
            if first <= index < last and residual_mode == "attn_res":
                for name in ("attn_loop_key", "mlp_loop_key", "attn_content_key", "mlp_content_key"):
                    setattr(
                        layer, name, nn.ParameterList(nn.Parameter(torch.zeros(hidden)) for _ in range(config.steps))
                    )
                layer.attn_content_norm = Qwen3RMSNorm(hidden, eps=eps)
                layer.mlp_content_norm = Qwen3RMSNorm(hidden, eps=eps)
            elif first <= index < last and residual_mode in ("butterfly_cavity_bc70", "butterfly_cavity_bc70_pure"):
                layer.bc7_attn_p = nn.Parameter(torch.zeros(hidden))
                layer.bc7_attn_q = nn.Parameter(torch.zeros(hidden))
                layer.bc7_mlp_p = nn.Parameter(torch.zeros(hidden))
                layer.bc7_mlp_q = nn.Parameter(torch.zeros(hidden))
            elif first <= index < last and residual_mode == "clean_butterfly_res":
                _slots = int(getattr(config, "clean_butterfly_slots", 4))
                _bh = float(getattr(config, "clean_butterfly_bh_init", 4.0))
                layer.bc10_attn_p = nn.Parameter(torch.zeros(3, _slots + 3))
                layer.bc10_mlp_p = nn.Parameter(torch.zeros(3, _slots + 3))
                with torch.no_grad():
                    layer.bc10_attn_p[0, 0] = _bh
                    layer.bc10_mlp_p[0, 0] = _bh
            elif first <= index < last and residual_mode == "butterfly_cavity_bc80":
                _cos = bool(getattr(config, "bc8_cosine_read", False))
                _mq = bool(getattr(config, "bc8_mudd_q", True))
                _sp = bool(getattr(config, "bc9_step_phase", False))
                _sdim = 7 if _cos else 6
                if _mq:
                    layer.bc8_q_p = nn.Parameter(torch.zeros(hidden))
                    layer.bc8_kv_p = nn.Parameter(torch.zeros(hidden))
                    if not _cos:
                        layer.bc8_q_q = nn.Parameter(torch.zeros(hidden))
                        layer.bc8_kv_q = nn.Parameter(torch.zeros(hidden))
                    if _sp:
                        layer.bc9_q_step = nn.Parameter(torch.zeros(2, _sdim))
                        layer.bc9_kv_step = nn.Parameter(torch.zeros(2, _sdim))
                else:
                    layer.bc8_attn_p = nn.Parameter(torch.zeros(hidden))
                    if not _cos:
                        layer.bc8_attn_q = nn.Parameter(torch.zeros(hidden))
                    if _sp:
                        layer.bc9_attn_step = nn.Parameter(torch.zeros(2, _sdim))
                layer.bc8_mlp_p = nn.Parameter(torch.zeros(hidden))
                if not _cos:
                    layer.bc8_mlp_q = nn.Parameter(torch.zeros(hidden))
                if _sp:
                    layer.bc9_mlp_step = nn.Parameter(torch.zeros(2, _sdim))
            elif index >= last:
                layer.self_attn.layer_idx = index if share_last else index + (config.steps - 1) * (last - first)

        if residual_mode == "clean_butterfly_res":
            _n_blocks = int(getattr(config, "macro_blocks", 7))
            _slots = int(getattr(config, "clean_butterfly_slots", 4))
            _unified = bool(getattr(config, "clean_butterfly_unified_read", False))
            _dyn_y = bool(getattr(config, "clean_butterfly_dynamic_y", False))
            _theta = getattr(config, "clean_butterfly_init_theta", None)
            if _theta is None:
                _theta = math.pi / (2.0 * float(_n_blocks) * float(max(int(config.steps), 1)))
            self.bc10_cavity = CleanButterflyRes(
                hidden_size=hidden,
                n_blocks=_n_blocks,
                slots=_slots,
                unified_read=_unified,
                dynamic_y=_dyn_y,
                geo_gate=bool(getattr(config, "clean_butterfly_geo_gate", False)),
                shared_bank_gate=bool(getattr(config, "clean_butterfly_shared_bank_gate", False)),
                theta_scale=float(getattr(config, "clean_butterfly_theta_scale", 1.0)),
                init_theta=float(_theta),
                init_gamma=float(getattr(config, "clean_butterfly_init_gamma", 0.90)),
                init_read=float(getattr(config, "clean_butterfly_init_read", 0.0)),
                bh_init=float(getattr(config, "clean_butterfly_bh_init", 4.0)),
                coda_bh_init=float(getattr(config, "clean_butterfly_coda_bh_init", -1.0)),
            )
            self._last_bc10_telemetry = None
        elif residual_mode == "butterfly_cavity_bc80":
            _cos = bool(getattr(config, "bc8_cosine_read", False))
            _core_len = last - first
            _bc8_mb = int(getattr(config, "bc8_macro_blocks", 0))
            _n_blocks = _bc8_mb if _bc8_mb > 0 else _core_len
            self.register_buffer("bc8_k_slots", make_bc8_k_slots(hidden, rows=7 if _cos else 6, seed=42), persistent=True)
            self.bc80_cavity = ButterflyCavity50Block(
                hidden_size=hidden,
                groups=int(getattr(config, "bc4_groups", 1)),
                has_coda=True,
                init_theta=float(getattr(config, "bc4_init_theta", math.pi / 16.0)),
                init_gamma=float(getattr(config, "bc4_init_gamma", math.sqrt(0.90))),
                init_read=float(getattr(config, "bc4_init_read", 0.025)),
                norm_p=float(getattr(config, "bc50_norm_p", 0.50)),
                no_rot=bool(getattr(config, "bc4_no_rot", False) or getattr(config, "no_rot", False)),
            )
            if bool(getattr(config, "bc8_depth_bias", False)):
                self.bc8_b_layer = nn.Parameter(torch.zeros(_n_blocks, 16))
            if bool(getattr(config, "bc9_step_phase", False)):
                self.bc9_b_step = nn.Parameter(torch.zeros(2, 16))
            if bool(getattr(config, "bc9_wrap_carry", False)):
                self.bc9_wrap_carry = nn.Parameter(torch.zeros(2))
            self.bc8_coda_p = nn.Parameter(torch.zeros(hidden))
            if not _cos:
                self.bc8_coda_q = nn.Parameter(torch.zeros(hidden))
            self._last_bc4_telemetry = None
            self._last_bc8_telemetry = None
        elif residual_mode == "butterfly_cavity_bc70":
            n_blocks = int(getattr(config, "macro_blocks", 7))
            self.register_buffer("bc7_k_slots", make_bc7_k_slots(hidden, seed=0), persistent=True)
            self.bc50_blocks = nn.ModuleList([
                ButterflyCavity50Block(
                    hidden_size=hidden,
                    groups=int(getattr(config, "bc4_groups", 1)),
                    has_coda=(bi == n_blocks - 1),
                    init_theta=float(getattr(config, "bc4_init_theta", 0.39269908169872414)),
                    init_gamma=float(getattr(config, "bc4_init_gamma", 0.90)),
                    init_read=float(getattr(config, "bc4_init_read", 0.05)),
                    norm_p=float(getattr(config, "bc50_norm_p", 0.50)),
                    no_rot=bool(getattr(config, "bc4_no_rot", False) or getattr(config, "no_rot", False)),
                )
                for bi in range(n_blocks)
            ])
            self.bc7_coda_p = nn.Parameter(torch.zeros(hidden))
            self.bc7_coda_q = nn.Parameter(torch.zeros(hidden))
            self._last_bc4_telemetry = None
            self._last_bc7_telemetry = None
        elif residual_mode == "butterfly_cavity_bc70_pure":
            n_blocks = int(getattr(config, "macro_blocks", 7))
            self.register_buffer("bc7_k_slots", make_bc7_k_slots(hidden, seed=0), persistent=True)
            self.bc70_pure_blocks = nn.ModuleList([
                ButterflyCavity70PureBlock(
                    hidden_size=hidden,
                    groups=int(getattr(config, "bc4_groups", 1)),
                    init_theta=float(getattr(config, "bc4_init_theta", 0.39269908169872414)),
                    init_gamma=float(getattr(config, "bc4_init_gamma", 0.90)),
                    norm_p=float(getattr(config, "bc50_norm_p", 0.50)),
                    no_rot=bool(getattr(config, "bc4_no_rot", False) or getattr(config, "no_rot", False)),
                )
                for _ in range(n_blocks)
            ])
            self.bc7_wrap_p = nn.Parameter(torch.zeros(hidden))
            self.bc7_wrap_q = nn.Parameter(torch.zeros(hidden))
            self.bc7_coda_p = nn.Parameter(torch.zeros(hidden))
            self.bc7_coda_q = nn.Parameter(torch.zeros(hidden))
            self._last_bc4_telemetry = None
            self._last_bc7_telemetry = None
        elif residual_mode == "butterfly_cavity_bc50":
            n_blocks = int(getattr(config, "macro_blocks", 7))
            self.bc50_blocks = nn.ModuleList([
                ButterflyCavity50Block(
                    hidden_size=hidden,
                    groups=int(getattr(config, "bc4_groups", 1)),
                    has_coda=(bi == n_blocks - 1),
                    init_theta=float(getattr(config, "bc4_init_theta", 0.39269908169872414)),
                    init_gamma=float(getattr(config, "bc4_init_gamma", 0.90)),
                    init_read=float(getattr(config, "bc4_init_read", 0.05)),
                    norm_p=float(getattr(config, "bc50_norm_p", 0.50)),
                    no_rot=bool(getattr(config, "bc4_no_rot", False) or getattr(config, "no_rot", False)),
                )
                for bi in range(n_blocks)
            ])
            self._last_bc4_telemetry = None
        else:
            self.output_loop_key = nn.Parameter(torch.zeros(hidden))
            self.output_content_key = nn.Parameter(torch.zeros(hidden))
            self.output_content_norm = Qwen3RMSNorm(hidden, eps=eps)

            self.prelude_key = nn.Parameter(torch.randn(hidden))
            self.block_keys = nn.ModuleList(
                nn.ParameterList(nn.Parameter(torch.randn(hidden)) for _ in range(config.attn_res_blocks))
                for _ in range(config.steps)
            )
            self.update_keys = nn.ModuleList(
                nn.ParameterList(nn.Parameter(torch.randn(hidden)) for _ in range(config.attn_res_blocks))
                for _ in range(config.steps)
            )

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, CleanButterflyRes):
            if not getattr(module.b_base, "_is_hf_initialized", False):
                module.reset_parameters()
            return
        if isinstance(module, (ButterflyCavity50Block, ButterflyCavity70PureBlock)):
            if not getattr(module.b_ctrl, "_is_hf_initialized", False):
                module.reset_parameters()
            return
        super()._init_weights(module)

        def fill(parameter: nn.Parameter, random: bool = False) -> None:
            if getattr(parameter, "_is_hf_initialized", False):
                return
            if random:
                parameter.data.normal_()
            else:
                parameter.data.zero_()

        if module is self and hasattr(module, "output_loop_key"):
            fill(module.output_loop_key)
            fill(module.output_content_key)
            fill(module.prelude_key, random=True)
            for keys in (*module.block_keys, *module.update_keys):
                for key in keys:
                    fill(key, random=True)
        elif module is self and hasattr(module, "bc8_k_slots"):
            if not getattr(module.bc8_k_slots, "_is_hf_initialized", False) and module.bc8_k_slots.device.type != "meta":
                with torch.no_grad():
                    module.bc8_k_slots.copy_(
                        make_bc8_k_slots(
                            module.bc8_k_slots.shape[-1], rows=module.bc8_k_slots.shape[0], seed=42
                        ).to(device=module.bc8_k_slots.device, dtype=module.bc8_k_slots.dtype)
                    )
            for name in ("bc8_coda_p", "bc8_coda_q", "bc8_b_layer", "bc9_b_step", "bc9_wrap_carry"):
                if hasattr(module, name):
                    fill(getattr(module, name))
        elif module is self and hasattr(module, "bc7_k_slots"):
            if not getattr(module.bc7_k_slots, "_is_hf_initialized", False) and module.bc7_k_slots.device.type != "meta":
                with torch.no_grad():
                    module.bc7_k_slots.copy_(
                        make_bc7_k_slots(module.bc7_k_slots.shape[-1], seed=0).to(
                            device=module.bc7_k_slots.device, dtype=module.bc7_k_slots.dtype
                        )
                    )
            for name in ("bc7_wrap_p", "bc7_wrap_q", "bc7_coda_p", "bc7_coda_q"):
                if hasattr(module, name):
                    fill(getattr(module, name))
        elif isinstance(module, LoopLayer) and hasattr(module, "attn_loop_key"):
            for name in ("attn_loop_key", "mlp_loop_key", "attn_content_key", "mlp_content_key"):
                for key in getattr(module, name):
                    fill(key)
        elif isinstance(module, LoopLayer) and hasattr(module, "bc7_attn_p"):
            for name in ("bc7_attn_p", "bc7_attn_q", "bc7_mlp_p", "bc7_mlp_q"):
                fill(getattr(module, name))
        elif isinstance(module, LoopLayer) and hasattr(module, "bc10_mlp_p"):
            _bh = float(getattr(self.config, "clean_butterfly_bh_init", 4.0))
            for name in ("bc10_attn_p", "bc10_mlp_p"):
                param = getattr(module, name)
                if not getattr(param, "_is_hf_initialized", False):
                    param.data.zero_()
                    param.data[0, 0] = _bh
        elif isinstance(module, LoopLayer) and hasattr(module, "bc8_mlp_p"):
            for name in (
                "bc8_q_p", "bc8_q_q", "bc8_kv_p", "bc8_kv_q",
                "bc8_attn_p", "bc8_attn_q", "bc8_mlp_p", "bc8_mlp_q",
                "bc9_q_step", "bc9_kv_step", "bc9_attn_step", "bc9_mlp_step",
            ):
                if hasattr(module, name):
                    fill(getattr(module, name))


    def _forward_bc10_core(
        self,
        prelude: torch.Tensor,
        attention: dict[str, Any],
        past_key_values: DynamicCache | None,
        position_ids: torch.LongTensor,
    ) -> torch.Tensor:
        first, last = self.config.loop_layers
        core_len = last - first
        n_blocks = int(getattr(self.config, "macro_blocks", 7))
        bsize = core_len // n_blocks
        steps = int(getattr(self, "_active_steps", None) or self.config.steps)
        share_last = getattr(self.config, "kv_mode", "per_step") == "share_last"
        eps = float(self.config.rms_norm_eps)
        cav = self.bc10_cavity
        slots = cav.slots
        unified_read = cav.unified_read
        wy_grad_scale = 1.0 / float(n_blocks * max(steps, 1))

        bsz, seq_q, hidden = prelude.shape
        N = bsz * seq_q
        h0 = prelude.reshape(N, hidden)
        attn_stats = _StatsSink()
        mlp_stats = _StatsSink()
        coda_stats: list[torch.Tensor] = []
        wrap_stats: list[torch.Tensor] = []

        gc_cavity = (
            self.training
            and torch.is_grad_enabled()
            and (
                getattr(self, "gradient_checkpointing", False)
                or any(getattr(self.layers[i], "gradient_checkpointing", False) for i in range(first, last))
            )
        )

        def _cavity_and_bank(
            M_in: torch.Tensor,
            h_out: torch.Tensor,
            u_in: torch.Tensor,
            h0_in: torch.Tensor,
            S_in: torch.Tensor,
            step_i: int,
            blk_i: int,
            is_wrap: bool,
            use_coda: bool,
            record_stats: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            y_2d = h_out.reshape(N, hidden)
            u_2d = u_in.reshape(N, hidden)
            psi1, psi2 = bc10_step_phase(step_i, steps)
            base_next = h0_in if (is_wrap and not unified_read) else y_2d
            M_out, u_mid = cav(
                M_in, y_2d, u_2d, base_next, blk_i, psi1, psi2,
                wy_grad_scale=wy_grad_scale,
                m_hat=S_in[:, 1:] if (cav.geo_gate or cav.shared_bank_gate) else None,
            )
            S_out = clean_butterfly_build_bank(h0_in, M_out)
            if unified_read and is_wrap:
                acc_dt = torch.float64 if h0_in.dtype == torch.float64 else torch.float32
                p_wrap_s = cav.eval_wrap_p(psi1, acc_dt)
                u_out = clean_butterfly_read(
                    h0_in, S_out, p_wrap_s, h0_in, eps=eps, is_coda=True,
                    stats_out=wrap_stats if record_stats else None,
                ).reshape(bsz, seq_q, hidden)
            elif use_coda:
                u_out = clean_butterfly_read(
                    u_mid, S_out, cav.p_coda, u_mid, eps=eps, is_coda=True,
                    stats_out=coda_stats if record_stats else None,
                ).reshape(bsz, seq_q, hidden)
            else:
                u_out = u_mid.reshape(bsz, seq_q, hidden)
            return u_out, M_out, S_out

        if share_last and steps > 1 and (past_key_values is None or seq_q > 1):
            doc_meta = build_packed_doc_meta(position_ids)
            captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            attn_no_cache = dict(attention)
            attn_no_cache[_ATTN_CACHE_KW] = None

            saved_gc = [getattr(self.layers[i], "gradient_checkpointing", False) for i in range(first, last)]
            try:
                for i in range(first, last):
                    self.layers[i].gradient_checkpointing = False
                with torch.no_grad():
                    h0_a = h0.detach()
                    M_a = torch.zeros((N, slots, hidden), device=prelude.device, dtype=prelude.dtype)
                    u_a = prelude.detach()
                    S_hat_a = clean_butterfly_build_bank(h0_a, M_a)
                    for step in range(steps):
                        do_cap = step == steps - 1
                        psi1, psi2 = bc10_step_phase(step, steps)
                        for blk_i in range(n_blocks):
                            h_a = u_a
                            for offset in range(blk_i * bsize, (blk_i + 1) * bsize):
                                idx = first + offset
                                self.layers[idx].self_attn.layer_idx = idx
                                res_l = self.layers[idx](
                                    h_a,
                                    capture_kv=do_cap,
                                    s_hat=S_hat_a,
                                    bc10_read=True,
                                    bc10_psi1=psi1,
                                    bc10_psi2=psi2,
                                    **attn_no_cache,
                                )
                                if do_cap:
                                    h_a, captured_kv[idx] = res_l
                                else:
                                    h_a = res_l
                            is_wrap = (blk_i == n_blocks - 1) and (step < steps - 1)
                            use_coda = (blk_i == n_blocks - 1) and (step == steps - 1)
                            u_a, M_a, S_hat_a = _cavity_and_bank(M_a, h_a, u_a, h0_a, S_hat_a, step, blk_i, is_wrap, use_coda, False)
            finally:
                for i, flag in zip(range(first, last), saved_gc):
                    self.layers[i].gradient_checkpointing = flag

            M = torch.zeros((N, slots, hidden), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            S_hat = clean_butterfly_build_bank(h0, M)
            for step in range(steps):
                is_final = step == steps - 1
                psi1, psi2 = bc10_step_phase(step, steps)
                step_attn = attention if (is_final and past_key_values is not None) else attn_no_cache
                for blk_i in range(n_blocks):
                    h = u
                    for offset in range(blk_i * bsize, (blk_i + 1) * bsize):
                        idx = first + offset
                        layer = self.layers[idx]
                        layer.self_attn.layer_idx = idx
                        pk, pv = (None, None) if is_final else captured_kv[idx]
                        h = layer(
                            h,
                            doc_meta=None if is_final else doc_meta,
                            past_k=pk,
                            past_v=pv,
                            s_hat=S_hat,
                            bc10_read=True,
                            bc10_psi1=psi1,
                            bc10_psi2=psi2,
                            bc10_attn_stats=attn_stats,
                            bc10_mlp_stats=mlp_stats,
                            **step_attn,
                        )
                    is_wrap = (blk_i == n_blocks - 1) and (step < steps - 1)
                    use_coda = (blk_i == n_blocks - 1) and (step == steps - 1)
                    if gc_cavity:
                        u, M, S_hat = grad_checkpoint(
                            _cavity_and_bank, M, h, u, h0, S_hat, step, blk_i, is_wrap, use_coda, True, use_reentrant=False
                        )
                    else:
                        u, M, S_hat = _cavity_and_bank(M, h, u, h0, S_hat, step, blk_i, is_wrap, use_coda, True)
        else:
            M = torch.zeros((N, slots, hidden), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            S_hat = clean_butterfly_build_bank(h0, M)
            for step in range(steps):
                overwrite = share_last and (step > 0) and (past_key_values is not None)
                psi1, psi2 = bc10_step_phase(step, steps)
                for blk_i in range(n_blocks):
                    h = u
                    for offset in range(blk_i * bsize, (blk_i + 1) * bsize):
                        idx = first + offset
                        layer = self.layers[idx]
                        layer.self_attn.layer_idx = idx if share_last else idx + step * core_len
                        h = layer(
                            h,
                            overwrite_cache=overwrite,
                            s_hat=S_hat,
                            bc10_read=True,
                            bc10_psi1=psi1,
                            bc10_psi2=psi2,
                            bc10_attn_stats=attn_stats,
                            bc10_mlp_stats=mlp_stats,
                            **attention,
                        )
                    is_wrap = (blk_i == n_blocks - 1) and (step < steps - 1)
                    use_coda = (blk_i == n_blocks - 1) and (step == steps - 1)
                    if gc_cavity:
                        u, M, S_hat = grad_checkpoint(
                            _cavity_and_bank, M, h, u, h0, S_hat, step, blk_i, is_wrap, use_coda, True, use_reentrant=False
                        )
                    else:
                        u, M, S_hat = _cavity_and_bank(M, h, u, h0, S_hat, step, blk_i, is_wrap, use_coda, True)

        if self.training and unified_read and steps <= 1:
            u = u + 0.0 * cav.p_wrap.sum().to(u.dtype)

        with torch.no_grad():
            attn_stack = torch.stack(attn_stats.items) if attn_stats.items else None
            mlp_stack = torch.stack(mlp_stats.items) if mlp_stats.items else None
            coda_w = coda_stats[-1] if coda_stats else None
            wrap_stack = torch.stack(wrap_stats) if wrap_stats else None
            tel: dict[str, float] = {
                "bc10_attn_replace": (1.0 - float(attn_stack[:, 0].mean().item())) if attn_stack is not None else 0.0,
                "bc10_mlp_replace": (1.0 - float(mlp_stack[:, 0].mean().item())) if mlp_stack is not None else 0.0,
                "bc10_coda_replace": (1.0 - float(coda_w[0].item())) if coda_w is not None else 0.0,
                "bc10_coda_h0_w": float(coda_w[1].item()) if coda_w is not None else 0.0,
                "bc10_u_coda_rms": float(u.float().square().mean().sqrt().item()),
                "bc10_m_rms": float(M.float().square().mean().sqrt().item()),
            }
            if wrap_stack is not None:
                tel["bc10_wrap_replace"] = 1.0 - float(wrap_stack[:, 0].mean().item())
            tau_parts = []
            for st in (attn_stack, mlp_stack, wrap_stack):
                if st is not None and st.shape[-1] >= 3:
                    tau_parts.append(st[:, 2])
            if coda_w is not None and coda_w.numel() >= 3:
                tau_parts.append(coda_w[2:3])
            tel["bc10_tau_mean"] = float(torch.cat(tau_parts).mean().item()) if tau_parts else 0.0
            bb = cav.b_base.detach()
            if hasattr(bb, "full_tensor"):
                bb = bb.full_tensor()
            bb = bb.float()
            nt, ns = cav.n_theta, cav.slots
            th_base = bb[:nt]
            if cav.theta_scale != 1.0:
                th_base = cav.init_theta + cav.theta_scale * (th_base - cav.init_theta)
            tel["bc10_theta_rms"] = float(th_base.square().mean().sqrt().item())
            tel["bc10_damp_mean"] = float(torch.sigmoid(bb[nt : nt + ns]).mean().item())
            if not unified_read:
                tel["bc10_r_rms"] = float(bb[nt + 2 * ns : nt + 3 * ns].square().mean().sqrt().item())
            if cav.geo_gate:
                wg = cav.W_geo.detach()
                if hasattr(wg, "full_tensor"):
                    wg = wg.full_tensor()
                tel["bc10_wgeo_rms"] = float(wg.float().square().mean().sqrt().item())
            if cav.shared_bank_gate:
                aslot = cav.A_slot.detach()
                if hasattr(aslot, "full_tensor"):
                    aslot = aslot.full_tensor()
                aslot_f = aslot.float()
                tel["bc10_aslot_y_rms"] = float(aslot_f[0].square().mean().sqrt().item())
                tel["bc10_aslot_m_rms"] = float(aslot_f[1:].square().mean().sqrt().item())
            self._last_bc10_telemetry = tel
        return u

    def _forward_bc8_core(
        self,
        prelude: torch.Tensor,
        attention: dict[str, Any],
        past_key_values: DynamicCache | None,
        position_ids: torch.LongTensor,
    ) -> torch.Tensor:
        first, last = self.config.loop_layers
        core_len = last - first
        bc8_mb = int(getattr(self.config, "bc8_macro_blocks", 0))
        n_blocks = bc8_mb if bc8_mb > 0 else core_len
        bsize = core_len // n_blocks
        steps = int(getattr(self, "_active_steps", None) or self.config.steps)
        share_last = getattr(self.config, "kv_mode", "per_step") == "share_last"
        bh_init = float(getattr(self.config, "bc7_bh_init", 4.0))
        cosine_read = bool(getattr(self.config, "bc8_cosine_read", False))
        mudd_q = bool(getattr(self.config, "bc8_mudd_q", True))
        use_depth_bias = bool(getattr(self.config, "bc8_depth_bias", False)) and hasattr(self, "bc8_b_layer")
        use_step_phase = bool(getattr(self.config, "bc9_step_phase", False)) and hasattr(self, "bc9_b_step")
        use_wrap_carry = bool(getattr(self.config, "bc9_wrap_carry", False)) and hasattr(self, "bc9_wrap_carry")
        eps = float(self.config.rms_norm_eps)
        k_slots = self.bc8_k_slots.to(dtype=prelude.dtype)
        coda_q = getattr(self, "bc8_coda_q", None)

        bsz, seq_q, hidden = prelude.shape
        N = bsz * seq_q
        if use_depth_bias or use_step_phase:
            _raw_scale = float(getattr(self.config, "bc8_depth_bias_scale", 0.0))
            depth_scale = math.sqrt(float(hidden)) if _raw_scale <= 0.0 else _raw_scale
        else:
            depth_scale = 0.0
        read_scale = math.sqrt(float(hidden)) if use_step_phase else 0.0
        wrap_scale = math.sqrt(float(hidden)) if use_wrap_carry else 0.0

        h0 = prelude.reshape(N, 1, hidden)
        q_stats = _StatsSink()
        kv_stats = _StatsSink()
        mlp_stats = _StatsSink()
        coda_stats: list[torch.Tensor] = []

        gc_cavity = (
            self.training
            and torch.is_grad_enabled()
            and (
                getattr(self, "gradient_checkpointing", False)
                or any(getattr(self.layers[i], "gradient_checkpointing", False) for i in range(first, last))
            )
        )

        def _cavity_and_bank(
            M_in: torch.Tensor,
            h_out: torch.Tensor,
            u_in: torch.Tensor,
            h0_in: torch.Tensor,
            step_i: int,
            blk_i: int,
            is_wrap: bool,
            use_coda: bool,
            record_stats: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            y_g = h_out.reshape(N, 1, hidden)
            psi1, psi2 = _bc9_step_phase(step_i, steps)
            acc_dt = torch.float64 if y_g.dtype == torch.float64 else torch.float32
            if is_wrap:
                if use_wrap_carry:
                    alpha_w = torch.tanh(
                        wrap_scale * (self.bc9_wrap_carry[0].to(acc_dt) + psi1 * self.bc9_wrap_carry[1].to(acc_dt))
                    )
                    base_next = (h0_in.to(acc_dt) + alpha_w * (y_g.to(acc_dt) - h0_in.to(acc_dt))).to(h0_in.dtype)
                else:
                    base_next = h0_in
            else:
                base_next = y_g
            b_off = None
            if use_depth_bias and use_step_phase:
                b_off = (
                    depth_scale * (
                        self.bc8_b_layer[blk_i].to(acc_dt)
                        + psi1 * self.bc9_b_step[0].to(acc_dt)
                        + psi2 * self.bc9_b_step[1].to(acc_dt)
                    )
                ).unsqueeze(0)
            elif use_depth_bias:
                b_off = (depth_scale * self.bc8_b_layer[blk_i].to(acc_dt)).unsqueeze(0)
            elif use_step_phase:
                b_off = (
                    depth_scale * (
                        psi1 * self.bc9_b_step[0].to(acc_dt)
                        + psi2 * self.bc9_b_step[1].to(acc_dt)
                    )
                ).unsqueeze(0)
            M_out, u_g = self.bc80_cavity(
                M_in, y_g, u_in.reshape(N, 1, hidden), base_next, use_coda=use_coda, b_offset=b_off
            )
            S_out = bc80_build_bank(h0_in, M_out)
            if use_coda:
                y_c = u_g.reshape(N, hidden)
                u_out = bc80_read_coda(
                    y_c, S_out, self.bc8_coda_p, coda_q, k_slots, y_c,
                    cosine_read=cosine_read, b_h_init=bh_init, eps=eps,
                    stats_out=coda_stats if record_stats else None,
                ).reshape(bsz, seq_q, hidden)
            else:
                u_out = u_g.reshape(bsz, seq_q, hidden)
            return u_out, M_out, S_out

        if share_last and steps > 1 and (past_key_values is None or seq_q > 1):
            doc_meta = build_packed_doc_meta(position_ids)
            captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            attn_no_cache = dict(attention)
            attn_no_cache[_ATTN_CACHE_KW] = None

            saved_gc = [getattr(self.layers[i], "gradient_checkpointing", False) for i in range(first, last)]
            try:
                for i in range(first, last):
                    self.layers[i].gradient_checkpointing = False
                with torch.no_grad():
                    h0_a = h0.detach()
                    M_a = torch.zeros((N, 1, 4, hidden), device=prelude.device, dtype=prelude.dtype)
                    u_a = prelude.detach()
                    S_hat_a = bc80_build_bank(h0_a, M_a)
                    for step in range(steps):
                        do_cap = step == steps - 1
                        psi1, psi2 = _bc9_step_phase(step, steps)
                        for blk_i in range(n_blocks):
                            h_a = u_a
                            for offset in range(blk_i * bsize, (blk_i + 1) * bsize):
                                idx = first + offset
                                self.layers[idx].self_attn.layer_idx = idx
                                res_l = self.layers[idx](
                                    h_a,
                                    capture_kv=do_cap,
                                    s_hat=S_hat_a,
                                    bc8_k_slots=k_slots,
                                    bc8_bh_init=bh_init,
                                    bc8_cosine_read=cosine_read,
                                    bc8_mudd_q=mudd_q,
                                    bc9_step_psi1=psi1,
                                    bc9_step_psi2=psi2,
                                    bc9_read_scale=read_scale,
                                    **attn_no_cache,
                                )
                                if do_cap:
                                    h_a, captured_kv[idx] = res_l
                                else:
                                    h_a = res_l
                            is_wrap = (blk_i == n_blocks - 1) and (step < steps - 1)
                            use_coda = (blk_i == n_blocks - 1) and (step == steps - 1)
                            u_a, M_a, S_hat_a = _cavity_and_bank(M_a, h_a, u_a, h0_a, step, blk_i, is_wrap, use_coda, False)
            finally:
                for i, flag in zip(range(first, last), saved_gc):
                    self.layers[i].gradient_checkpointing = flag

            M = torch.zeros((N, 1, 4, hidden), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            S_hat = bc80_build_bank(h0, M)
            for step in range(steps):
                is_final = step == steps - 1
                psi1, psi2 = _bc9_step_phase(step, steps)
                step_attn = attention if (is_final and past_key_values is not None) else attn_no_cache
                for blk_i in range(n_blocks):
                    h = u
                    for offset in range(blk_i * bsize, (blk_i + 1) * bsize):
                        idx = first + offset
                        layer = self.layers[idx]
                        layer.self_attn.layer_idx = idx
                        pk, pv = (None, None) if is_final else captured_kv[idx]
                        h = layer(
                            h,
                            doc_meta=None if is_final else doc_meta,
                            past_k=pk,
                            past_v=pv,
                            s_hat=S_hat,
                            bc8_k_slots=k_slots,
                            bc8_bh_init=bh_init,
                            bc8_cosine_read=cosine_read,
                            bc8_mudd_q=mudd_q,
                            bc8_q_stats=q_stats if mudd_q else None,
                            bc8_kv_stats=kv_stats,
                            bc8_mlp_stats=mlp_stats,
                            bc9_step_psi1=psi1,
                            bc9_step_psi2=psi2,
                            bc9_read_scale=read_scale,
                            **step_attn,
                        )
                    is_wrap = (blk_i == n_blocks - 1) and (step < steps - 1)
                    use_coda = (blk_i == n_blocks - 1) and (step == steps - 1)
                    if gc_cavity:
                        u, M, S_hat = grad_checkpoint(
                            _cavity_and_bank, M, h, u, h0, step, blk_i, is_wrap, use_coda, True, use_reentrant=False
                        )
                    else:
                        u, M, S_hat = _cavity_and_bank(M, h, u, h0, step, blk_i, is_wrap, use_coda, True)
        else:
            M = torch.zeros((N, 1, 4, hidden), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            S_hat = bc80_build_bank(h0, M)
            for step in range(steps):
                overwrite = share_last and (step > 0) and (past_key_values is not None)
                psi1, psi2 = _bc9_step_phase(step, steps)
                for blk_i in range(n_blocks):
                    h = u
                    for offset in range(blk_i * bsize, (blk_i + 1) * bsize):
                        idx = first + offset
                        layer = self.layers[idx]
                        layer.self_attn.layer_idx = idx if share_last else idx + step * core_len
                        h = layer(
                            h,
                            overwrite_cache=overwrite,
                            s_hat=S_hat,
                            bc8_k_slots=k_slots,
                            bc8_bh_init=bh_init,
                            bc8_cosine_read=cosine_read,
                            bc8_mudd_q=mudd_q,
                            bc8_q_stats=q_stats if mudd_q else None,
                            bc8_kv_stats=kv_stats,
                            bc8_mlp_stats=mlp_stats,
                            bc9_step_psi1=psi1,
                            bc9_step_psi2=psi2,
                            bc9_read_scale=read_scale,
                            **attention,
                        )
                    is_wrap = (blk_i == n_blocks - 1) and (step < steps - 1)
                    use_coda = (blk_i == n_blocks - 1) and (step == steps - 1)
                    if gc_cavity:
                        u, M, S_hat = grad_checkpoint(
                            _cavity_and_bank, M, h, u, h0, step, blk_i, is_wrap, use_coda, True, use_reentrant=False
                        )
                    else:
                        u, M, S_hat = _cavity_and_bank(M, h, u, h0, step, blk_i, is_wrap, use_coda, True)

        if self.training and use_wrap_carry and steps <= 1:
            u = u + 0.0 * self.bc9_wrap_carry.sum().to(u.dtype)

        with torch.no_grad():
            kv_stack = torch.stack(kv_stats.items) if kv_stats.items else None
            mlp_stack = torch.stack(mlp_stats.items) if mlp_stats.items else None
            q_stack = torch.stack(q_stats.items) if q_stats.items else None
            coda_w = coda_stats[-1] if coda_stats else None
            tel: dict[str, float] = {}
            if mudd_q:
                tel["bc8_q_replace"] = (1.0 - float(q_stack[:, 0].mean().item())) if q_stack is not None else 0.0
                tel["bc8_kv_replace"] = (1.0 - float(kv_stack[:, 0].mean().item())) if kv_stack is not None else 0.0
            else:
                tel["bc8_attn_replace"] = (1.0 - float(kv_stack[:, 0].mean().item())) if kv_stack is not None else 0.0
            tel["bc8_mlp_replace"] = (1.0 - float(mlp_stack[:, 0].mean().item())) if mlp_stack is not None else 0.0
            tel["bc8_coda_replace"] = (1.0 - float(coda_w[0].item())) if coda_w is not None else 0.0
            tel["bc8_coda_h0_w"] = float(coda_w[1].item()) if coda_w is not None else 0.0
            tel["bc8_u_coda_rms"] = float(u.float().square().mean().sqrt().item())
            tel["bc8_m_rms"] = float(M.float().square().mean().sqrt().item())
            if use_depth_bias:
                _bl = (depth_scale * self.bc8_b_layer.detach()).float()
                tel["bc8_b_layer_rms"] = float(_bl.square().mean().sqrt().item())
            if use_step_phase:
                _bs = (depth_scale * self.bc9_b_step.detach()).float()
                tel["bc9_b_step_rms"] = float(_bs.square().mean().sqrt().item())
                _ss_sq = 0.0
                _ss_cnt = 0
                _sp_names = ("bc9_q_step", "bc9_kv_step", "bc9_mlp_step") if mudd_q else ("bc9_attn_step", "bc9_mlp_step")
                for idx in range(first, last):
                    _lyr = self.layers[idx]
                    for _sn in _sp_names:
                        if hasattr(_lyr, _sn):
                            _t = getattr(_lyr, _sn).detach()
                            if hasattr(_t, "to_local"):
                                _t = _t.to_local()
                            if _t.numel() > 0:
                                _tf = (read_scale * _t).float()
                                _ss_sq += float(_tf.square().sum().item())
                                _ss_cnt += int(_tf.numel())
                tel["bc9_sub_step_rms"] = (_ss_sq / max(_ss_cnt, 1)) ** 0.5
            if use_wrap_carry:
                _wc = self.bc9_wrap_carry.detach().float()
                _psi1_0, _ = _bc9_step_phase(0, max(steps, 2))
                _psi1_1, _ = _bc9_step_phase(1, max(steps, 3))
                tel["bc9_wrap_alpha0"] = float(torch.tanh(wrap_scale * (_wc[0] + _psi1_0 * _wc[1])).item())
                tel["bc9_wrap_alpha1"] = float(torch.tanh(wrap_scale * (_wc[0] + _psi1_1 * _wc[1])).item())
            if cosine_read:
                tau_parts = []
                if q_stack is not None and q_stack.shape[-1] >= 3:
                    tau_parts.append(q_stack[:, 2])
                if kv_stack is not None and kv_stack.shape[-1] >= 3:
                    tau_parts.append(kv_stack[:, 2])
                if mlp_stack is not None and mlp_stack.shape[-1] >= 3:
                    tau_parts.append(mlp_stack[:, 2])
                if coda_w is not None and coda_w.numel() >= 3:
                    tau_parts.append(coda_w[2:3])
                tel["bc8_tau_mean"] = float(torch.cat(tau_parts).mean().item()) if tau_parts else 0.0
            self._last_bc8_telemetry = tel
        return u


    def _forward_bc7_core(
        self,
        prelude: torch.Tensor,
        attention: dict[str, Any],
        past_key_values: DynamicCache | None,
        position_ids: torch.LongTensor,
    ) -> torch.Tensor:
        first, last = self.config.loop_layers
        core_len = last - first
        steps = int(getattr(self, "_active_steps", None) or self.config.steps)
        n_blocks = int(self.config.macro_blocks)
        bsize = core_len // n_blocks
        share_last = getattr(self.config, "kv_mode", "per_step") == "share_last"
        is_pure = getattr(self.config, "residual_mode", "") == "butterfly_cavity_bc70_pure"
        bh_init = float(getattr(self.config, "bc7_bh_init", 3.0))
        eps = float(self.config.rms_norm_eps)
        k_slots = self.bc7_k_slots

        bsz, seq_q, hidden = prelude.shape
        N = bsz * seq_q
        h0 = prelude.reshape(N, 1, hidden)
        h0_2d = prelude.reshape(N, hidden)
        attn_stats = _StatsSink()
        mlp_stats = _StatsSink()
        coda_stats: list[torch.Tensor] = []
        wrap_stats: list[torch.Tensor] = []

        if share_last and steps > 1 and (past_key_values is None or seq_q > 1):
            doc_meta = build_packed_doc_meta(position_ids)
            captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            attn_no_cache = dict(attention)
            attn_no_cache[_ATTN_CACHE_KW] = None

            saved_gc = [getattr(self.layers[i], "gradient_checkpointing", False) for i in range(first, last)]
            try:
                for i in range(first, last):
                    self.layers[i].gradient_checkpointing = False
                with torch.no_grad():
                    h0_a = h0.detach()
                    h0_a_2d = h0_2d.detach()
                    M_a = torch.zeros((N, 1, 4, hidden), device=prelude.device, dtype=prelude.dtype)
                    u_a = prelude.detach()
                    S_hat_a = bc70_build_bank(h0_a, M_a)
                    for step in range(steps):
                        do_cap = step == steps - 1
                        for blk in range(n_blocks):
                            h = u_a
                            for offset in range(blk * bsize, (blk + 1) * bsize):
                                idx = first + offset
                                self.layers[idx].self_attn.layer_idx = idx
                                res_l = self.layers[idx](
                                    h,
                                    capture_kv=do_cap,
                                    s_hat=S_hat_a,
                                    bc7_k_slots=k_slots,
                                    bc7_bh_init=bh_init,
                                    **attn_no_cache,
                                )
                                if do_cap:
                                    h, captured_kv[idx] = res_l
                                else:
                                    h = res_l
                            y_g = h.reshape(N, 1, hidden)
                            is_wrap = (blk == n_blocks - 1) and (step < steps - 1)
                            use_coda = (blk == n_blocks - 1) and (step == steps - 1)
                            if is_pure:
                                M_a = self.bc70_pure_blocks[blk](M_a, y_g, u_a.reshape(N, 1, hidden))
                                S_hat_a = bc70_build_bank(h0_a, M_a)
                                if is_wrap:
                                    u_a = bc70_sm6_coda(
                                        h0_a_2d, S_hat_a, self.bc7_wrap_p, self.bc7_wrap_q, k_slots, h0_a_2d,
                                        b_h_init=bh_init, eps=eps,
                                    ).reshape(bsz, seq_q, hidden)
                                elif use_coda:
                                    y_2d = h.reshape(N, hidden)
                                    u_a = bc70_sm6_coda(
                                        y_2d, S_hat_a, self.bc7_coda_p, self.bc7_coda_q, k_slots, y_2d,
                                        b_h_init=bh_init, eps=eps,
                                    ).reshape(bsz, seq_q, hidden)
                                else:
                                    u_a = h
                            else:
                                base_next = h0_a if is_wrap else y_g
                                M_a, u_g = self.bc50_blocks[blk](M_a, y_g, u_a.reshape(N, 1, hidden), base_next, use_coda=use_coda)
                                S_hat_a = bc70_build_bank(h0_a, M_a)
                                if use_coda:
                                    y_c = u_g.reshape(N, hidden)
                                    u_a = bc70_sm6_coda(
                                        y_c, S_hat_a, self.bc7_coda_p, self.bc7_coda_q, k_slots, y_c,
                                        b_h_init=bh_init, eps=eps,
                                    ).reshape(bsz, seq_q, hidden)
                                else:
                                    u_a = u_g.reshape(bsz, seq_q, hidden)
            finally:
                for i, flag in zip(range(first, last), saved_gc):
                    self.layers[i].gradient_checkpointing = flag

            M = torch.zeros((N, 1, 4, hidden), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            S_hat = bc70_build_bank(h0, M)
            for step in range(steps):
                is_final = step == steps - 1
                step_attn = attention if (is_final and past_key_values is not None) else attn_no_cache
                for blk in range(n_blocks):
                    h = u
                    for offset in range(blk * bsize, (blk + 1) * bsize):
                        idx = first + offset
                        layer = self.layers[idx]
                        layer.self_attn.layer_idx = idx
                        pk, pv = (None, None) if is_final else captured_kv[idx]
                        h = layer(
                            h,
                            doc_meta=None if is_final else doc_meta,
                            past_k=pk,
                            past_v=pv,
                            s_hat=S_hat,
                            bc7_k_slots=k_slots,
                            bc7_bh_init=bh_init,
                            bc7_attn_stats=attn_stats,
                            bc7_mlp_stats=mlp_stats,
                            **step_attn,
                        )
                    y_g = h.reshape(N, 1, hidden)
                    is_wrap = (blk == n_blocks - 1) and (step < steps - 1)
                    use_coda = (blk == n_blocks - 1) and (step == steps - 1)
                    if is_pure:
                        M = self.bc70_pure_blocks[blk](M, y_g, u.reshape(N, 1, hidden))
                        S_hat = bc70_build_bank(h0, M)
                        if is_wrap:
                            u = bc70_sm6_coda(
                                h0_2d, S_hat, self.bc7_wrap_p, self.bc7_wrap_q, k_slots, h0_2d,
                                b_h_init=bh_init, eps=eps, stats_out=wrap_stats,
                            ).reshape(bsz, seq_q, hidden)
                        elif use_coda:
                            y_2d = h.reshape(N, hidden)
                            u = bc70_sm6_coda(
                                y_2d, S_hat, self.bc7_coda_p, self.bc7_coda_q, k_slots, y_2d,
                                b_h_init=bh_init, eps=eps, stats_out=coda_stats,
                            ).reshape(bsz, seq_q, hidden)
                        else:
                            u = h
                    else:
                        base_next = h0 if is_wrap else y_g
                        M, u_g = self.bc50_blocks[blk](M, y_g, u.reshape(N, 1, hidden), base_next, use_coda=use_coda)
                        S_hat = bc70_build_bank(h0, M)
                        if use_coda:
                            y_c = u_g.reshape(N, hidden)
                            u = bc70_sm6_coda(
                                y_c, S_hat, self.bc7_coda_p, self.bc7_coda_q, k_slots, y_c,
                                b_h_init=bh_init, eps=eps, stats_out=coda_stats,
                            ).reshape(bsz, seq_q, hidden)
                        else:
                            u = u_g.reshape(bsz, seq_q, hidden)
        else:
            M = torch.zeros((N, 1, 4, hidden), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            S_hat = bc70_build_bank(h0, M)
            for step in range(steps):
                overwrite = share_last and (step > 0) and (past_key_values is not None)
                for blk in range(n_blocks):
                    h = u
                    for offset in range(blk * bsize, (blk + 1) * bsize):
                        idx = first + offset
                        layer = self.layers[idx]
                        layer.self_attn.layer_idx = idx if share_last else idx + step * core_len
                        h = layer(
                            h,
                            overwrite_cache=overwrite,
                            s_hat=S_hat,
                            bc7_k_slots=k_slots,
                            bc7_bh_init=bh_init,
                            bc7_attn_stats=attn_stats,
                            bc7_mlp_stats=mlp_stats,
                            **attention,
                        )
                    y_g = h.reshape(N, 1, hidden)
                    is_wrap = (blk == n_blocks - 1) and (step < steps - 1)
                    use_coda = (blk == n_blocks - 1) and (step == steps - 1)
                    if is_pure:
                        M = self.bc70_pure_blocks[blk](M, y_g, u.reshape(N, 1, hidden))
                        S_hat = bc70_build_bank(h0, M)
                        if is_wrap:
                            u = bc70_sm6_coda(
                                h0_2d, S_hat, self.bc7_wrap_p, self.bc7_wrap_q, k_slots, h0_2d,
                                b_h_init=bh_init, eps=eps, stats_out=wrap_stats,
                            ).reshape(bsz, seq_q, hidden)
                        elif use_coda:
                            y_2d = h.reshape(N, hidden)
                            u = bc70_sm6_coda(
                                y_2d, S_hat, self.bc7_coda_p, self.bc7_coda_q, k_slots, y_2d,
                                b_h_init=bh_init, eps=eps, stats_out=coda_stats,
                            ).reshape(bsz, seq_q, hidden)
                        else:
                            u = h
                    else:
                        base_next = h0 if is_wrap else y_g
                        M, u_g = self.bc50_blocks[blk](M, y_g, u.reshape(N, 1, hidden), base_next, use_coda=use_coda)
                        S_hat = bc70_build_bank(h0, M)
                        if use_coda:
                            y_c = u_g.reshape(N, hidden)
                            u = bc70_sm6_coda(
                                y_c, S_hat, self.bc7_coda_p, self.bc7_coda_q, k_slots, y_c,
                                b_h_init=bh_init, eps=eps, stats_out=coda_stats,
                            ).reshape(bsz, seq_q, hidden)
                        else:
                            u = u_g.reshape(bsz, seq_q, hidden)

        with torch.no_grad():
            attn_w0 = float(torch.stack(attn_stats.items)[:, 0].mean().item()) if attn_stats.items else 1.0
            mlp_w0 = float(torch.stack(mlp_stats.items)[:, 0].mean().item()) if mlp_stats.items else 1.0
            coda_w = coda_stats[-1] if coda_stats else None
            tel: dict[str, float] = {
                "bc7_attn_replace": 1.0 - attn_w0,
                "bc7_mlp_replace": 1.0 - mlp_w0,
                "bc7_coda_replace": (1.0 - float(coda_w[0].item())) if coda_w is not None else 0.0,
                "bc7_coda_h0_w": float(coda_w[1].item()) if coda_w is not None else 0.0,
                "bc7_u_coda_rms": float(u.float().square().mean().sqrt().item()),
                "bc7_m_rms": float(M.float().square().mean().sqrt().item()),
            }
            if wrap_stats:
                tel["bc7_wrap_replace"] = 1.0 - float(torch.stack(wrap_stats)[:, 0].mean().item())
            self._last_bc7_telemetry = tel
        return u

    def _forward_bc50_core(
        self,
        prelude: torch.Tensor,
        attention: dict[str, Any],
        past_key_values: DynamicCache | None,
        position_ids: torch.LongTensor,
    ) -> torch.Tensor:
        first, last = self.config.loop_layers
        core_len = last - first
        steps = int(getattr(self, "_active_steps", None) or self.config.steps)
        n_blocks = int(self.config.macro_blocks)
        bsize = core_len // n_blocks
        share_last = getattr(self.config, "kv_mode", "per_step") == "share_last"

        bsz, seq_q, hidden = prelude.shape
        G = int(self.config.bc4_groups)
        DH = hidden // G
        N = bsz * seq_q
        h0 = prelude.reshape(N, G, DH)
        u_wrap_ref = None

        if share_last and steps > 1 and (past_key_values is None or seq_q > 1):
            doc_meta = build_packed_doc_meta(position_ids)
            captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            attn_no_cache = dict(attention)
            attn_no_cache[_ATTN_CACHE_KW] = None

            saved_gc = [getattr(self.layers[i], "gradient_checkpointing", False) for i in range(first, last)]
            try:
                for i in range(first, last):
                    self.layers[i].gradient_checkpointing = False
                with torch.no_grad():
                    h0_a = h0.detach()
                    M_a = torch.zeros((N, G, 4, DH), device=prelude.device, dtype=prelude.dtype)
                    u_a = prelude.detach()
                    for step in range(steps):
                        do_cap = step == steps - 1
                        for blk in range(n_blocks):
                            h = u_a
                            for offset in range(blk * bsize, (blk + 1) * bsize):
                                idx = first + offset
                                self.layers[idx].self_attn.layer_idx = idx
                                res_l = self.layers[idx](h, capture_kv=do_cap, **attn_no_cache)
                                if do_cap:
                                    h, captured_kv[idx] = res_l
                                else:
                                    h = res_l
                            y_g = h.reshape(N, G, DH)
                            is_wrap = (blk == n_blocks - 1) and (step < steps - 1)
                            use_coda = (blk == n_blocks - 1) and (step == steps - 1)
                            base_next = h0_a if is_wrap else y_g
                            M_a, u_g = self.bc50_blocks[blk](M_a, y_g, u_a.reshape(N, G, DH), base_next, use_coda=use_coda)
                            u_a = u_g.reshape(bsz, seq_q, hidden)
            finally:
                for i, flag in zip(range(first, last), saved_gc):
                    self.layers[i].gradient_checkpointing = flag

            M = torch.zeros((N, G, 4, DH), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            for step in range(steps):
                is_final = step == steps - 1
                step_attn = attention if (is_final and past_key_values is not None) else attn_no_cache
                for blk in range(n_blocks):
                    h = u
                    for offset in range(blk * bsize, (blk + 1) * bsize):
                        idx = first + offset
                        layer = self.layers[idx]
                        layer.self_attn.layer_idx = idx
                        pk, pv = (None, None) if is_final else captured_kv[idx]
                        h = layer(
                            h,
                            doc_meta=None if is_final else doc_meta,
                            past_k=pk,
                            past_v=pv,
                            **step_attn,
                        )
                    y_g = h.reshape(N, G, DH)
                    is_wrap = (blk == n_blocks - 1) and (step < steps - 1)
                    use_coda = (blk == n_blocks - 1) and (step == steps - 1)
                    base_next = h0 if is_wrap else y_g
                    M, u_g = self.bc50_blocks[blk](M, y_g, u.reshape(N, G, DH), base_next, use_coda=use_coda)
                    u = u_g.reshape(bsz, seq_q, hidden)
                    if is_wrap:
                        u_wrap_ref = u.detach()
        else:
            M = torch.zeros((N, G, 4, DH), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            for step in range(steps):
                overwrite = share_last and (step > 0) and (past_key_values is not None)
                for blk in range(n_blocks):
                    h = u
                    for offset in range(blk * bsize, (blk + 1) * bsize):
                        idx = first + offset
                        layer = self.layers[idx]
                        layer.self_attn.layer_idx = idx if share_last else idx + step * core_len
                        h = layer(h, overwrite_cache=overwrite, **attention)
                    y_g = h.reshape(N, G, DH)
                    is_wrap = (blk == n_blocks - 1) and (step < steps - 1)
                    use_coda = (blk == n_blocks - 1) and (step == steps - 1)
                    base_next = h0 if is_wrap else y_g
                    M, u_g = self.bc50_blocks[blk](M, y_g, u.reshape(N, G, DH), base_next, use_coda=use_coda)
                    u = u_g.reshape(bsz, seq_q, hidden)
                    if is_wrap:
                        u_wrap_ref = u.detach()

        with torch.no_grad():
            mf = M.float()
            wrap_rms = float(u_wrap_ref.float().pow(2).mean().sqrt().item()) if u_wrap_ref is not None else 0.0
            self._last_bc4_telemetry = (
                float(prelude.float().pow(2).mean().sqrt().item()),
                float(mf.pow(2).mean().sqrt().item()),
                float(u.float().pow(2).mean().sqrt().item()),
                wrap_rms,
            )
        return u

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: DynamicCache | None = None,
        past_key_values: DynamicCache | None = None,
        use_cache: bool | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **_: Any,
    ) -> BaseModelOutputWithPast:
        prelude = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        if cache is None:
            cache = past_key_values
        if use_cache is None:
            use_cache = self.config.use_cache
        if use_cache and cache is None:
            cache = DynamicCache()
        if position_ids is None:
            past = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(prelude.shape[1], device=prelude.device) + past).unsqueeze(0)
        attention = {
            "position_ids": position_ids,
            "position_embeddings": self.rotary_emb(prelude, position_ids),
            "attention_mask": create_causal_mask(
                config=self.config,
                inputs_embeds=prelude,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **{_CCM_CACHE_KW: cache},
            ),
            _ATTN_CACHE_KW: cache,
        }
        past_key_values = cache

        first, last = self.config.loop_layers
        for layer in self.layers[:first]:
            prelude = layer(prelude, **attention)

        rmode = getattr(self.config, "residual_mode", "attn_res")
        if rmode == "clean_butterfly_res":
            hidden_states = self._forward_bc10_core(prelude, attention, past_key_values, position_ids)
            for layer in self.layers[last:]:
                hidden_states = layer(hidden_states, **attention)
            return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden_states), past_key_values=past_key_values)
        if rmode == "butterfly_cavity_bc80":
            hidden_states = self._forward_bc8_core(prelude, attention, past_key_values, position_ids)
            for layer in self.layers[last:]:
                hidden_states = layer(hidden_states, **attention)
            return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden_states), past_key_values=past_key_values)
        if rmode in ("butterfly_cavity_bc70", "butterfly_cavity_bc70_pure"):
            hidden_states = self._forward_bc7_core(prelude, attention, past_key_values, position_ids)
            for layer in self.layers[last:]:
                hidden_states = layer(hidden_states, **attention)
            return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden_states), past_key_values=past_key_values)
        if rmode == "butterfly_cavity_bc50":
            hidden_states = self._forward_bc50_core(prelude, attention, past_key_values, position_ids)
            for layer in self.layers[last:]:
                hidden_states = layer(hidden_states, **attention)
            return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden_states), past_key_values=past_key_values)

        share_last = getattr(self.config, "kv_mode", "per_step") == "share_last"
        size = (last - first) // self.config.attn_res_blocks
        seq_q = prelude.shape[1]

        # -----------------------------------------------------------------------
        # Pure Self-Live (`share_last`): 1-pass stop-grad Stage A + exact Stage B
        # -----------------------------------------------------------------------
        active_steps = int(getattr(self, "_active_steps", None) or self.config.steps)
        if share_last and active_steps > 1 and (past_key_values is None or seq_q > 1):
            doc_meta = build_packed_doc_meta(position_ids)
            captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            attn_no_cache = dict(attention)
            attn_no_cache[_ATTN_CACHE_KW] = None

            # Stage A: fast no-grad capture of final-step (t = L-1) post-RoPE KV C^(0)
            saved_gc = [getattr(self.layers[i], "gradient_checkpointing", False) for i in range(first, last)]
            try:
                for i in range(first, last):
                    self.layers[i].gradient_checkpointing = False
                with torch.no_grad():
                    win_a = [(prelude.detach(), self.prelude_key)]
                    for step in range(active_steps):
                        blks_a, h_a = [], None
                        do_cap = step == active_steps - 1
                        for index in range(first, last):
                            self.layers[index].self_attn.layer_idx = index
                            if not (index - first) % size:
                                h_a = None
                            res_a = self.layers[index](
                                h_a,
                                step=step,
                                sources=(*win_a, *blks_a),
                                update_key=self.update_keys[step][len(blks_a)],
                                capture_kv=do_cap,
                                **attn_no_cache,
                            )
                            if do_cap:
                                h_a, kv_cap = res_a
                                captured_kv[index] = kv_cap
                            else:
                                h_a = res_a
                            if not (index + 1 - first) % size:
                                blks_a.append((h_a, self.block_keys[step][len(blks_a)]))
                        if step + 1 < active_steps:
                            win_a += blks_a
                            if step >= self.config.previous_step:
                                del win_a[1 : 1 + self.config.attn_res_blocks]
            finally:
                for i, flag in zip(range(first, last), saved_gc):
                    self.layers[i].gradient_checkpointing = flag

            # Stage B: steps 0..L-2 use exact Self-Live FA2 against C^(0); final step L-1 uses live causal FA2
            window = [(prelude, self.prelude_key)]
            blocks: list[tuple[torch.Tensor, torch.Tensor]] = []
            for step in range(active_steps):
                blocks, hidden = [], None
                is_final = step == active_steps - 1
                step_attn = attention if (is_final and past_key_values is not None) else attn_no_cache
                for index in range(first, last):
                    self.layers[index].self_attn.layer_idx = index
                    if not (index - first) % size:
                        hidden = None
                    pk, pv = (None, None) if is_final else captured_kv[index]
                    hidden = self.layers[index](
                        hidden,
                        step=step,
                        sources=(*window, *blocks),
                        update_key=self.update_keys[step][len(blocks)],
                        doc_meta=None if is_final else doc_meta,
                        past_k=pk,
                        past_v=pv,
                        **step_attn,
                    )
                    if not (index + 1 - first) % size:
                        blocks.append((hidden, self.block_keys[step][len(blocks)]))
                if step + 1 < active_steps:
                    window += blocks
                    if step >= self.config.previous_step:
                        del window[1 : 1 + self.config.attn_res_blocks]
        else:
            # Official per_step path OR single-token cached Self-Live decode OR active_steps == 1
            window = [(prelude, self.prelude_key)]
            blocks = []
            for step in range(active_steps):
                blocks, hidden = [], None
                for index in range(first, last):
                    self.layers[index].self_attn.layer_idx = index if share_last else index + step * (last - first)
                    if not (index - first) % size:
                        hidden = None
                    hidden = self.layers[index](
                        hidden,
                        step=step,
                        sources=(*window, *blocks),
                        update_key=self.update_keys[step][len(blocks)],
                        overwrite_cache=(share_last and past_key_values is not None and step > 0),
                        **attention,
                    )
                    if not (index + 1 - first) % size:
                        blocks.append((hidden, self.block_keys[step][len(blocks)]))
                if step + 1 < active_steps:
                    window += blocks
                    if step >= self.config.previous_step:
                        del window[1 : 1 + self.config.attn_res_blocks]

        hidden = loopres_read(
            [*window, *blocks],
            self.output_loop_key,
            self.output_content_key,
            self.output_content_norm,
        )
        if self.training and hasattr(self, "block_keys"):
            z_root = sum(k.sum() for ks in (*self.block_keys, *self.update_keys) for k in ks)
            hidden = hidden + 0.0 * z_root.to(hidden.dtype)
        for layer in self.layers[last:]:
            hidden = layer(hidden, **attention)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), past_key_values=cache if use_cache else None)


class LoopResForCausalLM(Qwen3ForCausalLM):
    """`Qwen3ForCausalLM` with `LoopResModel` (`per_step` or `share_last` 1x KV)."""

    config_class = LoopResConfig

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, CleanButterflyRes):
            if not getattr(module.b_base, "_is_hf_initialized", False):
                module.reset_parameters()
            return
        if isinstance(module, (ButterflyCavity50Block, ButterflyCavity70PureBlock)):
            if not getattr(module.b_ctrl, "_is_hf_initialized", False):
                module.reset_parameters()
            return
        self.model._init_weights(module)

    def __init__(self, config: LoopResConfig) -> None:
        Qwen3PreTrainedModel.__init__(self, config)
        self.model = LoopResModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _prepare_cache_for_generation(self, generation_config, *args, **kwargs) -> bool:
        if getattr(self.config, "kv_mode", "per_step") != "share_last" and generation_config.cache_implementation is None:
            generation_config.cache_implementation = "dynamic_full"
        return super()._prepare_cache_for_generation(generation_config, *args, **kwargs)


AutoConfig.register("loopres", LoopResConfig)
AutoModelForCausalLM.register(LoopResConfig, LoopResForCausalLM)


def init_missing_loopres_params(model: nn.Module, missing_keys: list[str], seed: int = 42) -> None:
    """Deterministically materialize any missing LoopRes routing params (prevents transformers 5.4 ParameterList NaNs!)."""
    if missing_keys:
        missing_set = set(missing_keys)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            for pname, param in model.named_parameters():
                if pname not in missing_set:
                    continue
                if any(k in pname for k in ("prelude_key", "block_keys", "update_keys")):
                    param.normal_(0.0, 1.0, generator=gen)
                elif "norm" in pname and pname.endswith(".weight"):
                    param.fill_(1.0)
                else:
                    param.zero_()
            _bc10_bh = float(getattr(getattr(model, "config", None), "clean_butterfly_bh_init", 4.0))
            for pname, param in model.named_parameters():
                if pname in missing_set and pname.endswith((".bc10_attn_p", ".bc10_mlp_p")):
                    param.zero_()
                    param[0, 0] = _bc10_bh
            for mname, mod in model.named_modules():
                if isinstance(mod, CleanButterflyRes):
                    if f"{mname}.b_base" in missing_set:
                        mod.reset_parameters()
                    elif mod.shared_bank_gate and f"{mname}.A_slot" in missing_set:
                        mod.A_slot.fill_(0.25)
                        mod.A_slot[0] = 1.0
                elif isinstance(mod, (ButterflyCavity50Block, ButterflyCavity70PureBlock)):
                    if f"{mname}.b_ctrl" in missing_set:
                        mod.reset_parameters()
            for bname, buf in model.named_buffers():
                if bname in missing_set and bname.endswith("bc7_k_slots"):
                    buf.copy_(make_bc7_k_slots(buf.shape[-1], seed=0).to(device=buf.device, dtype=buf.dtype))
                elif bname in missing_set and bname.endswith("bc8_k_slots"):
                    buf.copy_(
                        make_bc8_k_slots(buf.shape[-1], rows=buf.shape[0], seed=42).to(device=buf.device, dtype=buf.dtype)
                    )
    for pname, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise RuntimeError(f"Non-finite parameter after load: {pname}")
    for bname, buf in model.named_buffers():
        if not torch.isfinite(buf).all():
            raise RuntimeError(f"Non-finite buffer after load: {bname}")


def build(config: Mapping[str, Any], dtype: torch.dtype = torch.bfloat16) -> Qwen3ForCausalLM:
    """Build stock Qwen3 (`Plain SFT L=1`) or `LoopResForCausalLM` (`per_step` or `share_last`)."""
    options = dict(config)
    name, attention = options.pop("name"), options.pop("attn_implementation")
    if not options:
        return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation=attention)
    loop = LoopResConfig.from_pretrained(name, **options)
    model, info = LoopResForCausalLM.from_pretrained(
        name, config=loop, dtype=dtype, attn_implementation=attention, output_loading_info=True
    )
    init_missing_loopres_params(model, list(info.get("missing_keys", [])), seed=42)
    return model
