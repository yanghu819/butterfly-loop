"""`loopres.model.LoopResModel`: Official Block AttnRes, Self-Live (`share_last`, 1x KV), and ButterflyRes (`BC-5.0`, `BC-7.0`, `BC-8.2`, `BC-9.0`, `BC-10`) with fused P0/P1 & 1-kernel Triton Mini-SGLang inference."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, List

import torch
import torch.nn.functional as F
from loopres.butterfly_cavity_50 import (
    bc50_fused_forward,
    bc50_fused_step_infer_bank,
    bc50_init_bank_infer,
)
from loopres.butterfly_cavity_70 import (
    bc70_build_bank,
    bc70_pure_fused_forward,
    bc70_sm6_coda,
    bc70_sm6_prefolded,
    bc70_sm6_sublayer,
)
from loopres.butterfly_cavity_80 import (
    bc80_build_bank,
    bc80_cos_sm6_prefolded,
    bc80_read_coda,
    bc80_read_sublayer,
)
from loopres.clean_butterfly_res import (
    bc10_step_phase,
    clean_butterfly_build_bank,
    clean_butterfly_cavity_step,
    clean_butterfly_cavity_step_prefolded,
    clean_butterfly_read_infer,
    fold_static_cavity_ctrl,
)
from loopres.clean_butterfly_triton_infer import (
    HAS_TRITON as _BC10_HAS_TRITON,
    clean_butterfly_cavity_infer_bank,
)
from minisgl.layers import BaseOP, OPList, RMSNormFused

from .common import LoopModel, Vectors, layers, mix, run

if TYPE_CHECKING:
    from ..config import ModelConfig


def _bc9_step_phase(step: int, steps: int) -> tuple[float, float]:
    """Zero-mean orthogonal quadratic step-phase basis on normalized depth phi = step / (L - 1) in [0, 1]."""
    if steps <= 1:
        return 0.0, 0.0
    phi = float(step) / float(steps - 1)
    d = phi - 0.5
    return d, d * d - (1.0 / 6.0)


class StepVectors(BaseOP):
    """Per step, a loopres `ParameterList` of vectors, under the same names."""

    def __init__(self, steps: int, count: int, size: int):
        for step in range(steps):
            setattr(self, str(step), Vectors(count, size))

    def __getitem__(self, step: int) -> Vectors:
        return getattr(self, str(step))


class CleanButterflyOP(BaseOP):
    """BC-10 CleanButterflyRes container matching HF CleanButterflyRes state_dict keys 1:1."""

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
        init_theta: float = 0.0,
    ):
        self._hidden = int(hidden_size)
        self._n_blocks = int(n_blocks)
        self._slots = int(slots)
        self._n_theta = 4 if self._slots == 4 else 1
        self._unified_read = bool(unified_read)
        self._dynamic_y = bool(dynamic_y)
        self._geo_gate = bool(geo_gate)
        self._shared_bank_gate = bool(shared_bank_gate)
        if self._shared_bank_gate and not self._dynamic_y:
            raise ValueError("clean_butterfly_shared_bank_gate=True requires clean_butterfly_dynamic_y=True")
        self._theta_scale = float(theta_scale)
        self._init_theta = float(init_theta)
        self._ctrl_dim = self._n_theta + (2 if self._unified_read else 3) * self._slots
        self._read_dim = self._slots + 3
        self.b_base = torch.empty(self._ctrl_dim)
        self.b_blk = torch.empty(self._n_blocks, self._ctrl_dim)
        self.b_step = torch.empty(2, self._ctrl_dim)
        self.p_coda = torch.empty(self._read_dim)
        if self._unified_read:
            self.p_wrap = torch.empty(2, self._read_dim)
        if self._dynamic_y:
            self.W_y = torch.empty(self._hidden, self._ctrl_dim)
        if self._geo_gate:
            self.W_geo = torch.empty(self._slots, self._ctrl_dim)
        if self._shared_bank_gate:
            self.A_slot = torch.empty(self._slots + 1, self._ctrl_dim)


class BC50BlockOP(BaseOP):
    """BC-5.0 block matching HF ButterflyCavity50Block keys 1:1 (W_ctrl, b_ctrl, gamma_y)."""

    def __init__(self, hidden_size: int, groups: int = 1, has_coda: bool = False, norm_p: float = 0.50, no_rot: bool = False):
        self._hidden = int(hidden_size)
        self._groups = int(groups)
        self._dh = self._hidden // self._groups
        self._has_coda = bool(has_coda)
        self._ctrl_dim = 20 if self._has_coda else 16
        self._norm_p = float(norm_p)
        self._no_rot = bool(no_rot)
        self.W_ctrl = torch.empty(self._groups, 5 * self._dh, self._ctrl_dim)
        self.b_ctrl = torch.empty(self._groups, self._ctrl_dim)
        self.gamma_y = torch.empty(1)

    def forward(
        self,
        M: torch.Tensor,
        y: torch.Tensor,
        u_in: torch.Tensor,
        base_next: torch.Tensor,
        use_coda: bool = False,
        b_offset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_eff = self.b_ctrl
        if b_offset is not None:
            if b_offset.shape[-1] < b_eff.shape[-1]:
                b_offset = F.pad(b_offset, (0, b_eff.shape[-1] - b_offset.shape[-1]))
            b_eff = b_eff.float() + b_offset.float()
        return bc50_fused_forward(
            M, y, u_in, base_next, self.W_ctrl, b_eff, self.gamma_y,
            use_coda=use_coda, norm_p=self._norm_p, no_rot=self._no_rot,
        )


class BC70PureBlockOP(BaseOP):
    """BC-7.0-Pure 12-output cavity block matching HF ButterflyCavity70PureBlock keys 1:1 (W_ctrl, b_ctrl, gamma_y)."""

    def __init__(self, hidden_size: int, groups: int = 1, norm_p: float = 0.50, no_rot: bool = False):
        self._hidden = int(hidden_size)
        self._groups = int(groups)
        self._dh = self._hidden // self._groups
        self._norm_p = float(norm_p)
        self._no_rot = bool(no_rot)
        self.W_ctrl = torch.empty(self._groups, 5 * self._dh, 12)
        self.b_ctrl = torch.empty(self._groups, 12)
        self.gamma_y = torch.empty(1)

    def forward(self, M: torch.Tensor, y: torch.Tensor, u_in: torch.Tensor) -> torch.Tensor:
        return bc70_pure_fused_forward(M, y, u_in, self.W_ctrl, self.b_ctrl, self.gamma_y, norm_p=self._norm_p, no_rot=self._no_rot)


class Model(LoopModel):
    def __init__(self, config: ModelConfig):
        loop = config.loop
        self._steps = int(loop["steps"])
        self._first, self._last = loop["loop_layers"]
        self._residual_mode = loop.get("residual_mode", "attn_res")
        self._share_last = loop.get("kv_mode", "per_step") == "share_last"
        _env_steps = int(os.environ.get("LOOPRES_ACTIVE_STEPS", "0") or 0)
        self._active_steps = _env_steps if _env_steps > 0 else self._steps
        if self._residual_mode == "attn_res":
            assert 1 <= self._active_steps <= self._steps, f"attn_res active_steps={self._active_steps} > weight steps={self._steps}"
        stack = layers(config, self._first, self._last, max(self._steps, self._active_steps))
        hidden = config.hidden_size

        if self._residual_mode == "clean_butterfly_res":
            core_len = self._last - self._first
            self._bc10_macro_blocks = int(loop.get("macro_blocks", 7))
            assert core_len % self._bc10_macro_blocks == 0, f"macro_blocks={self._bc10_macro_blocks} must divide core_len={core_len}"
            self._bc10_bsize = core_len // self._bc10_macro_blocks
            self._bc10_slots = int(loop.get("clean_butterfly_slots", 4))
            self._bc10_unified_read = bool(loop.get("clean_butterfly_unified_read", False))
            self._bc10_dynamic_y = bool(loop.get("clean_butterfly_dynamic_y", False))
            self._bc10_geo_gate = bool(loop.get("clean_butterfly_geo_gate", False))
            self._bc10_shared_bank_gate = bool(loop.get("clean_butterfly_shared_bank_gate", False))
            self._bc10_theta_scale = float(loop.get("clean_butterfly_theta_scale", 1.0))
            _bc10_init_theta = loop.get("clean_butterfly_init_theta", None)
            if _bc10_init_theta is None:
                _bc10_init_theta = math.pi / (2.0 * float(self._bc10_macro_blocks) * float(max(int(self._steps), 1)))
            self._bc10_init_theta = float(_bc10_init_theta)
            self._rms_norm_eps = float(config.rms_norm_eps)
            for layer in stack[self._first : self._last]:
                layer.bc10_attn_p = torch.empty(3, self._bc10_slots + 3)
                layer.bc10_mlp_p = torch.empty(3, self._bc10_slots + 3)
            super().__init__(config, stack)
            self.model.bc10_cavity = CleanButterflyOP(
                hidden_size=hidden,
                n_blocks=self._bc10_macro_blocks,
                slots=self._bc10_slots,
                unified_read=self._bc10_unified_read,
                dynamic_y=self._bc10_dynamic_y,
                geo_gate=self._bc10_geo_gate,
                shared_bank_gate=self._bc10_shared_bank_gate,
                theta_scale=self._bc10_theta_scale,
                init_theta=self._bc10_init_theta,
            )
        elif self._residual_mode == "butterfly_cavity_bc80":
            core_len = self._last - self._first
            self._bc4_groups = int(loop.get("bc4_groups", 1))
            self._bc7_bh_init = float(loop.get("bc7_bh_init", 4.0))
            self._bc8_cosine_read = bool(loop.get("bc8_cosine_read", False))
            self._bc8_mudd_q = bool(loop.get("bc8_mudd_q", True))
            _bc8_mb = int(loop.get("bc8_macro_blocks", 0))
            self._bc8_macro_blocks = _bc8_mb if _bc8_mb > 0 else core_len
            assert core_len % self._bc8_macro_blocks == 0, f"bc8_macro_blocks={self._bc8_macro_blocks} must divide core_len={core_len}"
            self._bc8_bsize = core_len // self._bc8_macro_blocks
            self._bc8_depth_bias = bool(loop.get("bc8_depth_bias", False))
            self._bc9_step_phase = bool(loop.get("bc9_step_phase", False))
            self._bc9_wrap_carry = bool(loop.get("bc9_wrap_carry", False))
            _raw_scale = float(loop.get("bc8_depth_bias_scale", 0.0))
            self._bc8_depth_bias_scale = (
                (math.sqrt(float(hidden)) if _raw_scale <= 0.0 else _raw_scale)
                if (self._bc8_depth_bias or self._bc9_step_phase)
                else 0.0
            )
            self._bc9_read_scale = math.sqrt(float(hidden)) if self._bc9_step_phase else 0.0
            self._bc9_wrap_scale = math.sqrt(float(hidden)) if self._bc9_wrap_carry else 0.0
            self._rms_norm_eps = float(config.rms_norm_eps)
            _sdim = 7 if self._bc8_cosine_read else 6
            for layer in stack[self._first : self._last]:
                if self._bc8_mudd_q:
                    layer.bc8_q_p = torch.empty(hidden)
                    layer.bc8_kv_p = torch.empty(hidden)
                    if not self._bc8_cosine_read:
                        layer.bc8_q_q = torch.empty(hidden)
                        layer.bc8_kv_q = torch.empty(hidden)
                    if self._bc9_step_phase:
                        layer.bc9_q_step = torch.empty(2, _sdim)
                        layer.bc9_kv_step = torch.empty(2, _sdim)
                else:
                    layer.bc8_attn_p = torch.empty(hidden)
                    if not self._bc8_cosine_read:
                        layer.bc8_attn_q = torch.empty(hidden)
                    if self._bc9_step_phase:
                        layer.bc9_attn_step = torch.empty(2, _sdim)
                layer.bc8_mlp_p = torch.empty(hidden)
                if not self._bc8_cosine_read:
                    layer.bc8_mlp_q = torch.empty(hidden)
                if self._bc9_step_phase:
                    layer.bc9_mlp_step = torch.empty(2, _sdim)
            super().__init__(config, stack)
            self.model.bc8_k_slots = torch.empty(7 if self._bc8_cosine_read else 6, hidden)
            self.model.bc8_coda_p = torch.empty(hidden)
            if not self._bc8_cosine_read:
                self.model.bc8_coda_q = torch.empty(hidden)
            self.model.bc80_cavity = BC50BlockOP(
                hidden_size=hidden,
                groups=self._bc4_groups,
                has_coda=True,
                norm_p=float(loop.get("bc50_norm_p", 0.50)),
                no_rot=bool(loop.get("bc4_no_rot", False)),
            )
            if self._bc8_depth_bias:
                self.model.bc8_b_layer = torch.empty(self._bc8_macro_blocks, 16)
            if self._bc9_step_phase:
                self.model.bc9_b_step = torch.empty(2, 16)
            if self._bc9_wrap_carry:
                self.model.bc9_wrap_carry = torch.empty(2)
        elif self._residual_mode in ("butterfly_cavity_bc70", "butterfly_cavity_bc70_pure"):
            self._macro_blocks = int(loop.get("macro_blocks", 7))
            self._bsize = (self._last - self._first) // self._macro_blocks
            self._bc4_groups = int(loop.get("bc4_groups", 1))
            self._bc4_dh = hidden // self._bc4_groups
            self._bc7_bh_init = float(loop.get("bc7_bh_init", 3.0))
            self._rms_norm_eps = float(config.rms_norm_eps)
            for layer in stack[self._first : self._last]:
                layer.bc7_attn_p = torch.empty(hidden)
                layer.bc7_attn_q = torch.empty(hidden)
                layer.bc7_mlp_p = torch.empty(hidden)
                layer.bc7_mlp_q = torch.empty(hidden)
            super().__init__(config, stack)
            self.model.bc7_k_slots = torch.empty(6, hidden)
            self.model.bc7_coda_p = torch.empty(hidden)
            self.model.bc7_coda_q = torch.empty(hidden)
            if self._residual_mode == "butterfly_cavity_bc70":
                self.model.bc50_blocks = OPList([
                    BC50BlockOP(
                        hidden_size=hidden,
                        groups=self._bc4_groups,
                        has_coda=(bi == self._macro_blocks - 1),
                        norm_p=float(loop.get("bc50_norm_p", 0.50)),
                        no_rot=bool(loop.get("bc4_no_rot", False)),
                    )
                    for bi in range(self._macro_blocks)
                ])
            else:
                self.model.bc7_wrap_p = torch.empty(hidden)
                self.model.bc7_wrap_q = torch.empty(hidden)
                self.model.bc70_pure_blocks = OPList([
                    BC70PureBlockOP(
                        hidden_size=hidden,
                        groups=self._bc4_groups,
                        norm_p=float(loop.get("bc50_norm_p", 0.50)),
                        no_rot=bool(loop.get("bc4_no_rot", False)),
                    )
                    for _ in range(self._macro_blocks)
                ])
        elif self._residual_mode == "butterfly_cavity_bc50":
            self._macro_blocks = int(loop.get("macro_blocks", 7))
            self._bsize = (self._last - self._first) // self._macro_blocks
            self._bc4_groups = int(loop.get("bc4_groups", 1))
            self._bc4_dh = hidden // self._bc4_groups
            super().__init__(config, stack)
            self.model.bc50_blocks = OPList([
                BC50BlockOP(
                    hidden_size=hidden,
                    groups=self._bc4_groups,
                    has_coda=(bi == self._macro_blocks - 1),
                    norm_p=float(loop.get("bc50_norm_p", 0.50)),
                    no_rot=bool(loop.get("bc4_no_rot", False)),
                )
                for bi in range(self._macro_blocks)
            ])
        else:
            self._blocks = loop["attn_res_blocks"]
            self._size = (self._last - self._first) // self._blocks
            self._previous = int(loop["previous_step"])
            for layer in stack[self._first : self._last]:
                for sub in ("attn", "mlp"):
                    setattr(layer, f"{sub}_loop_key", Vectors(self._steps, hidden))
                    setattr(layer, f"{sub}_content_key", Vectors(self._steps, hidden))
                    setattr(layer, f"{sub}_content_norm", RMSNormFused(hidden, config.rms_norm_eps))
            super().__init__(config, stack)
            self.model.output_loop_key = torch.empty(hidden)
            self.model.output_content_norm = RMSNormFused(hidden, config.rms_norm_eps)
            self.model.output_content_key = torch.empty(hidden)
            self.model.prelude_key = torch.empty(hidden)
            self.model.block_keys = StepVectors(self._steps, self._blocks, hidden)
            self.model.update_keys = StepVectors(self._steps, self._blocks, hidden)

    def _read(
        self, loop_key: torch.Tensor, content_key: torch.Tensor, norm: RMSNormFused, keys: List[torch.Tensor]
    ) -> tuple:
        bias = (torch.stack(keys).float() @ loop_key.float()).tolist()
        return bias, norm.weight.float() * content_key.float(), norm.eps

    def _layer_read(self, layer: BaseOP, sub: str, step: int, keys: List[torch.Tensor]) -> tuple:
        return self._read(
            getattr(layer, f"{sub}_loop_key")[step],
            getattr(layer, f"{sub}_content_key")[step],
            getattr(layer, f"{sub}_content_norm"),
            keys,
        )

    def after_load(self) -> None:
        if self._residual_mode == "clean_butterfly_res":
            core_layers = self.model.layers.op_list[self._first : self._last]
            cav = self.model.bc10_cavity
            n_steps = self._active_steps
            n_blocks = self._bc10_macro_blocks
            self._bc10_folded_steps = n_steps
            self._bc10_coda_p = cav.p_coda.float().contiguous()
            b_base_f32 = cav.b_base.float()
            b_blk_f32 = cav.b_blk.float()
            b_step_f32 = cav.b_step.float()

            self._bc10_layer_reads_by_step = []
            self._bc10_wrap_p_by_step = []
            self._bc10_c_static_by_step = []
            self._bc10_folded_ctrl_by_step = []
            for s in range(n_steps):
                psi1, psi2 = bc10_step_phase(s, n_steps)
                step_reads = []
                for layer in core_layers:
                    ap = layer.bc10_attn_p.float()
                    mp = layer.bc10_mlp_p.float()
                    step_reads.append((
                        (ap[0] + psi1 * ap[1] + psi2 * ap[2]).contiguous(),
                        (mp[0] + psi1 * mp[1] + psi2 * mp[2]).contiguous(),
                    ))
                self._bc10_layer_reads_by_step.append(step_reads)
                if self._bc10_unified_read:
                    wp = cav.p_wrap.float()
                    self._bc10_wrap_p_by_step.append((wp[0] + psi1 * wp[1]).contiguous())
                s_d0 = psi1 * b_step_f32[0]
                s_d1 = psi2 * b_step_f32[1]
                step_c = []
                step_folded = []
                _dyn_step = (
                    bool(self._bc10_dynamic_y)
                    or bool(getattr(self, "_bc10_geo_gate", False))
                    or bool(getattr(self, "_bc10_shared_bank_gate", False))
                )
                _th_scale = float(getattr(self, "_bc10_theta_scale", 1.0))
                _th_init = float(getattr(self, "_bc10_init_theta", 0.0))
                for blk in range(n_blocks):
                    c_sk = (b_base_f32 + b_blk_f32[blk] + s_d0 + s_d1).contiguous()
                    step_c.append(c_sk)
                    if not _dyn_step:
                        step_folded.append(
                            fold_static_cavity_ctrl(
                                c_sk, self._bc10_slots, self._bc10_unified_read,
                                theta_scale=_th_scale, init_theta=_th_init,
                            )
                        )
                self._bc10_c_static_by_step.append(step_c)
                if not _dyn_step:
                    self._bc10_folded_ctrl_by_step.append(step_folded)
            if self._bc10_dynamic_y:
                self._bc10_W_y = cav.W_y.float().contiguous()
                self._bc10_W_y_T = self._bc10_W_y.t().contiguous()
            if getattr(self, "_bc10_geo_gate", False):
                self._bc10_W_geo = cav.W_geo.float().contiguous()
            if getattr(self, "_bc10_shared_bank_gate", False):
                self._bc10_A_slot = cav.A_slot.float().contiguous()
            return
        if self._residual_mode == "butterfly_cavity_bc80":
            core_layers = self.model.layers.op_list[self._first : self._last]
            k_slots_f32 = self.model.bc8_k_slots.float().contiguous()
            bh_init = float(self._bc7_bh_init)
            cos_read = self._bc8_cosine_read
            mudd_q = self._bc8_mudd_q
            step_phase = self._bc9_step_phase
            read_scale = self._bc9_read_scale
            n_steps = self._active_steps

            def _fold_p(p: torch.Tensor, step_param: torch.Tensor | None = None, psi1: float = 0.0, psi2: float = 0.0) -> torch.Tensor:
                proj = torch.matmul(k_slots_f32, p.float())
                if step_param is not None:
                    sp = step_param.float()
                    proj = proj + read_scale * (psi1 * sp[0] + psi2 * sp[1])
                if cos_read:
                    proj = proj.clone()
                    proj[0] = proj[0] + bh_init
                return proj.contiguous()

            if step_phase:
                self._bc8_layer_reads_by_step = []
                for s in range(n_steps):
                    psi1, psi2 = _bc9_step_phase(s, n_steps)
                    step_reads = []
                    for layer in core_layers:
                        if mudd_q:
                            q_proj = _fold_p(layer.bc8_q_p, layer.bc9_q_step, psi1, psi2)
                            kv_proj = _fold_p(layer.bc8_kv_p, layer.bc9_kv_step, psi1, psi2)
                            mlp_proj = _fold_p(layer.bc8_mlp_p, layer.bc9_mlp_step, psi1, psi2)
                            if cos_read:
                                step_reads.append((q_proj, kv_proj, mlp_proj))
                            else:
                                step_reads.append((
                                    (q_proj, layer.bc8_q_q.contiguous()),
                                    (kv_proj, layer.bc8_kv_q.contiguous()),
                                    (mlp_proj, layer.bc8_mlp_q.contiguous()),
                                ))
                        else:
                            attn_proj = _fold_p(layer.bc8_attn_p, layer.bc9_attn_step, psi1, psi2)
                            mlp_proj = _fold_p(layer.bc8_mlp_p, layer.bc9_mlp_step, psi1, psi2)
                            if cos_read:
                                step_reads.append((attn_proj, mlp_proj))
                            else:
                                step_reads.append((
                                    (attn_proj, layer.bc8_attn_q.contiguous()),
                                    (mlp_proj, layer.bc8_mlp_q.contiguous()),
                                ))
                    self._bc8_layer_reads_by_step.append(step_reads)
            else:
                base_reads = []
                for layer in core_layers:
                    if mudd_q:
                        q_proj = _fold_p(layer.bc8_q_p)
                        kv_proj = _fold_p(layer.bc8_kv_p)
                        mlp_proj = _fold_p(layer.bc8_mlp_p)
                        if cos_read:
                            base_reads.append((q_proj, kv_proj, mlp_proj))
                        else:
                            base_reads.append((
                                (q_proj, layer.bc8_q_q.contiguous()),
                                (kv_proj, layer.bc8_kv_q.contiguous()),
                                (mlp_proj, layer.bc8_mlp_q.contiguous()),
                            ))
                    else:
                        attn_proj = _fold_p(layer.bc8_attn_p)
                        mlp_proj = _fold_p(layer.bc8_mlp_p)
                        if cos_read:
                            base_reads.append((attn_proj, mlp_proj))
                        else:
                            base_reads.append((
                                (attn_proj, layer.bc8_attn_q.contiguous()),
                                (mlp_proj, layer.bc8_mlp_q.contiguous()),
                            ))
                self._bc8_layer_reads_by_step = [base_reads] * n_steps

            coda_proj = _fold_p(self.model.bc8_coda_p)
            self._bc8_coda_read = coda_proj if cos_read else (coda_proj, self.model.bc8_coda_q.contiguous())

            cav_op = self.model.bc80_cavity
            self._bc8_W_ctrl_0 = cav_op.W_ctrl[0].contiguous() if self._bc4_groups == 1 else cav_op.W_ctrl.contiguous()
            self._bc8_gamma_y = cav_op.gamma_y.float().contiguous()
            b_ctrl_f32 = cav_op.b_ctrl.float().contiguous()
            depth_scale = self._bc8_depth_bias_scale
            pad_len = b_ctrl_f32.shape[-1] - 16
            if self._bc8_depth_bias or step_phase:
                b_layer_f32 = self.model.bc8_b_layer.float() if self._bc8_depth_bias else None
                b_step_f32 = self.model.bc9_b_step.float() if step_phase else None
                if step_phase:
                    self._bc8_b_eff_by_step = []
                    for s in range(n_steps):
                        psi1, psi2 = _bc9_step_phase(s, n_steps)
                        step_b = []
                        s_delta = psi1 * b_step_f32[0] + psi2 * b_step_f32[1]
                        for blk in range(self._bc8_macro_blocks):
                            raw_16 = (b_layer_f32[blk] + s_delta) if b_layer_f32 is not None else s_delta
                            b_off = (depth_scale * raw_16).unsqueeze(0)
                            if pad_len > 0:
                                b_off = F.pad(b_off, (0, pad_len))
                            step_b.append((b_ctrl_f32 + b_off).contiguous())
                        self._bc8_b_eff_by_step.append(step_b)
                else:
                    blk_b = []
                    for blk in range(self._bc8_macro_blocks):
                        b_off = (depth_scale * b_layer_f32[blk]).unsqueeze(0)
                        if pad_len > 0:
                            b_off = F.pad(b_off, (0, pad_len))
                        blk_b.append((b_ctrl_f32 + b_off).contiguous())
                    self._bc8_b_eff_by_step = [blk_b] * n_steps
            else:
                self._bc8_b_eff_by_step = [[b_ctrl_f32] * self._bc8_macro_blocks] * n_steps

            if self._bc9_wrap_carry:
                wc_f32 = self.model.bc9_wrap_carry.float()
                wrap_scale = self._bc9_wrap_scale
                self._bc9_wrap_alpha = [
                    float(torch.tanh(wrap_scale * (wc_f32[0] + _bc9_step_phase(s, n_steps)[0] * wc_f32[1])).item())
                    for s in range(n_steps)
                ]
            else:
                self._bc9_wrap_alpha = [0.0] * n_steps
            return
        if self._residual_mode in ("butterfly_cavity_bc70", "butterfly_cavity_bc70_pure"):
            core_layers = self.model.layers.op_list[self._first : self._last]
            k_slots_f32 = self.model.bc7_k_slots.float().contiguous()
            self._bc7_layer_reads = [
                (
                    (torch.matmul(k_slots_f32, layer.bc7_attn_p.float()).contiguous(), layer.bc7_attn_q.contiguous()),
                    (torch.matmul(k_slots_f32, layer.bc7_mlp_p.float()).contiguous(), layer.bc7_mlp_q.contiguous()),
                )
                for layer in core_layers
            ]
            self._bc7_coda_read = (
                torch.matmul(k_slots_f32, self.model.bc7_coda_p.float()).contiguous(),
                self.model.bc7_coda_q.contiguous(),
            )
            if self._residual_mode == "butterfly_cavity_bc70_pure":
                self._bc7_wrap_read = (
                    torch.matmul(k_slots_f32, self.model.bc7_wrap_p.float()).contiguous(),
                    self.model.bc7_wrap_q.contiguous(),
                )
            return
        if self._residual_mode == "butterfly_cavity_bc50":
            return
        core_layers = self.model.layers.op_list[self._first : self._last]
        self._reads = []
        for step in range(self._active_steps):
            window = [self.model.prelude_key]
            for earlier in range(max(step - self._previous, 0), step):
                window += [self.model.block_keys[earlier][block] for block in range(self._blocks)]
            reads = []
            for offset, layer in enumerate(core_layers):
                done = offset // self._size
                sourced = [*window, *(self.model.block_keys[step][block] for block in range(done))]
                update = self.model.update_keys[step][done]
                attn = [*sourced] + [update] * bool(offset % self._size)
                reads.append((
                    self._layer_read(layer, "attn", step, attn),
                    self._layer_read(layer, "mlp", step, [*sourced, update]),
                ))
            self._reads.append(reads)
        self._readout = self._read(
            self.model.output_loop_key, self.model.output_content_key, self.model.output_content_norm,
            [*window, *(self.model.block_keys[self._active_steps - 1][block] for block in range(self._blocks))],
        )


    def _hidden_bc10(self, prelude: torch.Tensor, layers_op: list, do_2stage_prefill: bool) -> torch.Tensor:
        if getattr(self, "_bc10_folded_steps", None) != self._active_steps:
            self.after_load()
        T, H = prelude.shape
        n_blocks = self._bc10_macro_blocks
        bsize = self._bc10_bsize
        slots = self._bc10_slots
        unified = self._bc10_unified_read
        dyn_y = self._bc10_dynamic_y
        geo_gate = bool(getattr(self, "_bc10_geo_gate", False))
        shared_bank = bool(getattr(self, "_bc10_shared_bank_gate", False))
        theta_scale = float(getattr(self, "_bc10_theta_scale", 1.0))
        init_theta = float(getattr(self, "_bc10_init_theta", 0.0))
        eps = self._rms_norm_eps
        reads_by_step = self._bc10_layer_reads_by_step
        coda_p = self._bc10_coda_p
        wrap_p_by_step = self._bc10_wrap_p_by_step
        c_static_by_step = self._bc10_c_static_by_step
        folded_ctrl_by_step = self._bc10_folded_ctrl_by_step
        W_y = getattr(self, "_bc10_W_y", None) if dyn_y else None
        W_y_T = getattr(self, "_bc10_W_y_T", None) if dyn_y else None
        W_geo = getattr(self, "_bc10_W_geo", None) if geo_gate else None
        A_slot = getattr(self, "_bc10_A_slot", None) if shared_bank else None
        h0 = prelude
        use_fused_triton = (
            _BC10_HAS_TRITON
            and prelude.is_cuda
            and slots == 4
            and prelude.dtype != torch.float64
        )

        def _attn_read(layer, step, offset, h, S_hat):
            p_attn = reads_by_step[step][offset][0]
            return clean_butterfly_read_infer(
                h, S_hat, p_attn, layer.input_layernorm.weight, eps=layer.input_layernorm.eps, is_coda=False
            )

        def _mlp_step(layer, step, offset, h, S_hat):
            p_mlp = reads_by_step[step][offset][1]
            x_mlp = clean_butterfly_read_infer(
                h, S_hat, p_mlp, layer.post_attention_layernorm.weight, eps=layer.post_attention_layernorm.eps, is_coda=False
            )
            return h + layer.mlp.forward(x_mlp)

        def _cav_step(M_in, h_out, u_in, S_in, step, blk, is_last):
            is_wrap = (blk == n_blocks - 1) and (not is_last)
            use_coda = (blk == n_blocks - 1) and is_last
            base_next = h0 if (is_wrap and not unified) else h_out
            if dyn_y or geo_gate or shared_bank:
                M_out, u_mid = clean_butterfly_cavity_step(
                    M_in, h_out, u_in, base_next, c_static_by_step[step][blk],
                    unified_read=unified, W_y=W_y, wy_grad_scale=1.0,
                    W_geo=W_geo, m_hat=S_in[:, 1:] if (geo_gate or shared_bank) else None,
                    A_slot=A_slot,
                    theta_scale=theta_scale, init_theta=init_theta,
                )
            else:
                M_out, u_mid = clean_butterfly_cavity_step_prefolded(
                    M_in, h_out, u_in, base_next, folded_ctrl_by_step[step][blk], unified_read=unified,
                )
            S_out = clean_butterfly_build_bank(h0, M_out)
            if unified and is_wrap:
                u_out = clean_butterfly_read_infer(h0, S_out, wrap_p_by_step[step], h0, eps=eps, is_coda=True)
            elif use_coda:
                u_out = clean_butterfly_read_infer(u_mid, S_out, coda_p, u_mid, eps=eps, is_coda=True)
            else:
                u_out = u_mid
            return u_out, M_out, S_out

        def _cav_step_fused(M_in, h_out, u_in, step, blk, is_last, M_out_buf, S_hat):
            is_wrap = (blk == n_blocks - 1) and (not is_last)
            use_coda = (blk == n_blocks - 1) and is_last
            base_next = h0 if (is_wrap and not unified) else h_out
            M_out, u_mid = clean_butterfly_cavity_infer_bank(
                M_in, h_out, u_in, base_next, S_hat, c_static_by_step[step][blk],
                unified_read=unified,
                W_y_f32=W_y,
                W_y_T_f32=W_y_T,
                W_geo_f32=W_geo,
                A_slot_f32=A_slot,
                theta_scale=theta_scale,
                init_theta=init_theta,
                M_out=M_out_buf,
            )
            if unified and is_wrap:
                u_out = clean_butterfly_read_infer(h0, S_hat, wrap_p_by_step[step], h0, eps=eps, is_coda=True)
            elif use_coda:
                u_out = clean_butterfly_read_infer(u_mid, S_hat, coda_p, u_mid, eps=eps, is_coda=True)
            else:
                u_out = u_mid
            return u_out, M_out

        if use_fused_triton:
            _, S_hat = bc50_init_bank_infer(h0)
            if do_2stage_prefill:
                captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                M_a = torch.zeros((T, slots, H), device=prelude.device, dtype=prelude.dtype)
                M_a_buf = torch.empty_like(M_a)
                u_a = prelude
                for step in range(self._active_steps):
                    is_last = step == self._active_steps - 1
                    for blk in range(n_blocks):
                        h = u_a
                        for offset in range(blk * bsize, (blk + 1) * bsize):
                            layer = layers_op[self._first + offset]
                            x_attn = _attn_read(layer, step, offset, h, S_hat)
                            if is_last:
                                attn_out, kv_c = layer.attention_capture_kv(x_attn, step)
                                captured_kv[offset] = kv_c
                            else:
                                attn_out = layer.attention(x_attn, step)
                            h = _mlp_step(layer, step, offset, h + attn_out, S_hat)
                        u_a, M_next = _cav_step_fused(M_a, h, u_a, step, blk, is_last, M_a_buf, S_hat)
                        M_a, M_a_buf = M_next, M_a

                M = torch.zeros((T, slots, H), device=prelude.device, dtype=prelude.dtype)
                M_buf = torch.empty_like(M)
                u = prelude
                S_hat[:, 1:5].zero_()
                for step in range(self._active_steps):
                    is_last = step == self._active_steps - 1
                    for blk in range(n_blocks):
                        h = u
                        for offset in range(blk * bsize, (blk + 1) * bsize):
                            layer = layers_op[self._first + offset]
                            x_attn = _attn_read(layer, step, offset, h, S_hat)
                            if not is_last:
                                kl, vl = captured_kv[offset]
                                attn_out = layer.attention_self_live_prefill(x_attn, kl, vl, step)
                            else:
                                attn_out = layer.attention(x_attn, step)
                            h = _mlp_step(layer, step, offset, h + attn_out, S_hat)
                        u, M_next = _cav_step_fused(M, h, u, step, blk, is_last, M_buf, S_hat)
                        M, M_buf = M_next, M
            else:
                M = torch.zeros((T, slots, H), device=prelude.device, dtype=prelude.dtype)
                M_buf = torch.empty_like(M)
                u = prelude
                for step in range(self._active_steps):
                    is_last = step == self._active_steps - 1
                    for blk in range(n_blocks):
                        h = u
                        for offset in range(blk * bsize, (blk + 1) * bsize):
                            layer = layers_op[self._first + offset]
                            x_attn = _attn_read(layer, step, offset, h, S_hat)
                            attn_out = layer.attention(x_attn, step)
                            h = _mlp_step(layer, step, offset, h + attn_out, S_hat)
                        u, M_next = _cav_step_fused(M, h, u, step, blk, is_last, M_buf, S_hat)
                        M, M_buf = M_next, M
        elif do_2stage_prefill:
            captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            M_a = torch.zeros((T, slots, H), device=prelude.device, dtype=prelude.dtype)
            u_a = prelude
            S_hat_a = clean_butterfly_build_bank(h0, M_a)
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(n_blocks):
                    h = u_a
                    for offset in range(blk * bsize, (blk + 1) * bsize):
                        layer = layers_op[self._first + offset]
                        x_attn = _attn_read(layer, step, offset, h, S_hat_a)
                        if is_last:
                            attn_out, kv_c = layer.attention_capture_kv(x_attn, step)
                            captured_kv[offset] = kv_c
                        else:
                            attn_out = layer.attention(x_attn, step)
                        h = _mlp_step(layer, step, offset, h + attn_out, S_hat_a)
                    u_a, M_a, S_hat_a = _cav_step(M_a, h, u_a, S_hat_a, step, blk, is_last)

            M = torch.zeros((T, slots, H), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            S_hat = clean_butterfly_build_bank(h0, M)
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(n_blocks):
                    h = u
                    for offset in range(blk * bsize, (blk + 1) * bsize):
                        layer = layers_op[self._first + offset]
                        x_attn = _attn_read(layer, step, offset, h, S_hat)
                        if not is_last:
                            kl, vl = captured_kv[offset]
                            attn_out = layer.attention_self_live_prefill(x_attn, kl, vl, step)
                        else:
                            attn_out = layer.attention(x_attn, step)
                        h = _mlp_step(layer, step, offset, h + attn_out, S_hat)
                    u, M, S_hat = _cav_step(M, h, u, S_hat, step, blk, is_last)
        else:
            M = torch.zeros((T, slots, H), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            S_hat = clean_butterfly_build_bank(h0, M)
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(n_blocks):
                    h = u
                    for offset in range(blk * bsize, (blk + 1) * bsize):
                        layer = layers_op[self._first + offset]
                        x_attn = _attn_read(layer, step, offset, h, S_hat)
                        attn_out = layer.attention(x_attn, step)
                        h = _mlp_step(layer, step, offset, h + attn_out, S_hat)
                    u, M, S_hat = _cav_step(M, h, u, S_hat, step, blk, is_last)

        return self.normed(run(layers_op[self._last :], u))

    def _hidden_bc8(self, prelude: torch.Tensor, layers_op: list, do_2stage_prefill: bool) -> torch.Tensor:
        if not hasattr(self, "_bc8_layer_reads_by_step"):
            self.after_load()
        T, H = prelude.shape
        n_blocks = self._bc8_macro_blocks
        bsize = self._bc8_bsize
        bh_init = self._bc7_bh_init
        cos_read = self._bc8_cosine_read
        mudd_q = self._bc8_mudd_q
        eps = self._rms_norm_eps
        cav_op = self.model.bc80_cavity
        layer_reads_by_step = self._bc8_layer_reads_by_step
        coda_read = self._bc8_coda_read
        b_eff_by_step = self._bc8_b_eff_by_step
        wrap_alpha_list = self._bc9_wrap_alpha
        w_ctrl_0 = self._bc8_W_ctrl_0
        gamma_y = self._bc8_gamma_y
        norm_p = cav_op._norm_p
        no_rot = cav_op._no_rot
        h0 = prelude.view(T, 1, H)

        def _attn_reads(layer, step, offset, h, S_hat):
            if mudd_q:
                r_q, r_kv, _ = layer_reads_by_step[step][offset]
                ln_w = layer.input_layernorm.weight
                ln_eps = layer.input_layernorm.eps
                if cos_read:
                    x_q = bc80_cos_sm6_prefolded(h, S_hat, r_q, ln_w, b_h_init=0.0, eps=ln_eps, is_coda=False)
                    x_kv = bc80_cos_sm6_prefolded(h, S_hat, r_kv, ln_w, b_h_init=0.0, eps=ln_eps, is_coda=False)
                else:
                    x_q = bc70_sm6_prefolded(h, S_hat, r_q[0], r_q[1], ln_w, b_h_init=bh_init, eps=ln_eps, is_coda=False)
                    x_kv = bc70_sm6_prefolded(h, S_hat, r_kv[0], r_kv[1], ln_w, b_h_init=bh_init, eps=ln_eps, is_coda=False)
                return x_kv, x_q
            r_attn, _ = layer_reads_by_step[step][offset]
            ln_w = layer.input_layernorm.weight
            ln_eps = layer.input_layernorm.eps
            if cos_read:
                x_attn = bc80_cos_sm6_prefolded(h, S_hat, r_attn, ln_w, b_h_init=0.0, eps=ln_eps, is_coda=False)
            else:
                x_attn = bc70_sm6_prefolded(h, S_hat, r_attn[0], r_attn[1], ln_w, b_h_init=bh_init, eps=ln_eps, is_coda=False)
            return x_attn, None

        def _mlp_step(layer, step, offset, h, S_hat):
            r_mlp = layer_reads_by_step[step][offset][-1]
            ln_w = layer.post_attention_layernorm.weight
            ln_eps = layer.post_attention_layernorm.eps
            if cos_read:
                x_mlp = bc80_cos_sm6_prefolded(h, S_hat, r_mlp, ln_w, b_h_init=0.0, eps=ln_eps, is_coda=False)
            else:
                x_mlp = bc70_sm6_prefolded(h, S_hat, r_mlp[0], r_mlp[1], ln_w, b_h_init=bh_init, eps=ln_eps, is_coda=False)
            return h + layer.mlp.forward(x_mlp)

        def _cav_step(M_in, h_out, u_in, step, blk, is_last, h0_hat, S_hat):
            y_g = h_out.view(T, 1, H)
            is_wrap = (blk == n_blocks - 1) and (not is_last)
            use_coda = (blk == n_blocks - 1) and is_last
            base_next = h0 if is_wrap else y_g
            w_alpha = wrap_alpha_list[step] if is_wrap else 0.0
            M_out, u_g = bc50_fused_step_infer_bank(
                M_in, y_g, u_in.view(T, 1, H), base_next,
                w_ctrl_0, b_eff_by_step[step][blk], gamma_y, h0_hat, S_hat,
                use_coda=use_coda, norm_p=norm_p, no_rot=no_rot, wrap_alpha=w_alpha,
            )
            if use_coda:
                y_c = u_g.view(T, H)
                if cos_read:
                    u_out = bc80_cos_sm6_prefolded(y_c, S_hat, coda_read, y_c, b_h_init=0.0, eps=eps, is_coda=True)
                else:
                    u_out = bc70_sm6_prefolded(y_c, S_hat, coda_read[0], coda_read[1], y_c, b_h_init=bh_init, eps=eps, is_coda=True)
            else:
                u_out = u_g.view(T, H)
            return u_out, M_out

        h0_hat, S_hat = bc50_init_bank_infer(h0)

        if do_2stage_prefill:
            captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            M_a = torch.zeros((T, 1, 4, H), device=prelude.device, dtype=prelude.dtype)
            u_a = prelude
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(n_blocks):
                    h = u_a
                    for offset in range(blk * bsize, (blk + 1) * bsize):
                        layer = layers_op[self._first + offset]
                        x_kv, x_q = _attn_reads(layer, step, offset, h, S_hat)
                        if is_last:
                            attn_out, kv_c = layer.attention_capture_kv(x_kv, step, x_q=x_q)
                            captured_kv[offset] = kv_c
                        else:
                            attn_out = layer.attention(x_kv, step, x_q=x_q)
                        h = _mlp_step(layer, step, offset, h + attn_out, S_hat)
                    u_a, M_a = _cav_step(M_a, h, u_a, step, blk, is_last, h0_hat, S_hat)

            M = torch.zeros((T, 1, 4, H), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            S_hat[:, 1:5].zero_()
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(n_blocks):
                    h = u
                    for offset in range(blk * bsize, (blk + 1) * bsize):
                        layer = layers_op[self._first + offset]
                        x_kv, x_q = _attn_reads(layer, step, offset, h, S_hat)
                        if not is_last:
                            kl, vl = captured_kv[offset]
                            attn_out = layer.attention_self_live_prefill(x_kv, kl, vl, step, x_q=x_q)
                        else:
                            attn_out = layer.attention(x_kv, step, x_q=x_q)
                        h = _mlp_step(layer, step, offset, h + attn_out, S_hat)
                    u, M = _cav_step(M, h, u, step, blk, is_last, h0_hat, S_hat)
        else:
            M = torch.zeros((T, 1, 4, H), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(n_blocks):
                    h = u
                    for offset in range(blk * bsize, (blk + 1) * bsize):
                        layer = layers_op[self._first + offset]
                        x_kv, x_q = _attn_reads(layer, step, offset, h, S_hat)
                        attn_out = layer.attention(x_kv, step, x_q=x_q)
                        h = _mlp_step(layer, step, offset, h + attn_out, S_hat)
                    u, M = _cav_step(M, h, u, step, blk, is_last, h0_hat, S_hat)

        return self.normed(run(layers_op[self._last :], u))

    def _hidden_bc7(self, prelude: torch.Tensor, layers_op: list, do_2stage_prefill: bool) -> torch.Tensor:
        if not hasattr(self, "_bc7_layer_reads"):
            self.after_load()
        T, H = prelude.shape
        is_pure = self._residual_mode == "butterfly_cavity_bc70_pure"
        bh_init = self._bc7_bh_init
        eps = self._rms_norm_eps
        layer_reads = self._bc7_layer_reads
        coda_b, coda_q = self._bc7_coda_read
        wrap_read = getattr(self, "_bc7_wrap_read", None)
        h0 = prelude.view(T, 1, H)
        h0_2d = prelude
        blk_ops = self.model.bc70_pure_blocks.op_list if is_pure else self.model.bc50_blocks.op_list

        if do_2stage_prefill:
            captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            M_a = torch.zeros((T, 1, 4, H), device=prelude.device, dtype=prelude.dtype)
            u_a = prelude
            S_hat_a = bc70_build_bank(h0, M_a)
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(self._macro_blocks):
                    h = u_a
                    for offset in range(blk * self._bsize, (blk + 1) * self._bsize):
                        layer = layers_op[self._first + offset]
                        (ab, aq), (mb, mq) = layer_reads[offset]
                        x_attn = bc70_sm6_prefolded(
                            h, S_hat_a, ab, aq, layer.input_layernorm.weight,
                            b_h_init=bh_init, eps=layer.input_layernorm.eps, is_coda=False,
                        )
                        if is_last:
                            attn_out, kv_c = layer.attention_capture_kv(x_attn, step)
                            captured_kv[offset] = kv_c
                        else:
                            attn_out = layer.attention(x_attn, step)
                        h = h + attn_out
                        x_mlp = bc70_sm6_prefolded(
                            h, S_hat_a, mb, mq, layer.post_attention_layernorm.weight,
                            b_h_init=bh_init, eps=layer.post_attention_layernorm.eps, is_coda=False,
                        )
                        h = h + layer.mlp.forward(x_mlp)
                    y_g = h.view(T, 1, H)
                    is_wrap = (blk == self._macro_blocks - 1) and (not is_last)
                    use_coda = (blk == self._macro_blocks - 1) and is_last
                    if is_pure:
                        M_a = blk_ops[blk].forward(M_a, y_g, u_a.view(T, 1, H))
                        S_hat_a = bc70_build_bank(h0, M_a)
                        if is_wrap:
                            u_a = bc70_sm6_prefolded(
                                h0_2d, S_hat_a, wrap_read[0], wrap_read[1], h0_2d,
                                b_h_init=bh_init, eps=eps, is_coda=True,
                            )
                        elif use_coda:
                            u_a = bc70_sm6_prefolded(
                                h, S_hat_a, coda_b, coda_q, h,
                                b_h_init=bh_init, eps=eps, is_coda=True,
                            )
                        else:
                            u_a = h
                    else:
                        base_next = h0 if is_wrap else y_g
                        M_a, u_g = blk_ops[blk].forward(M_a, y_g, u_a.view(T, 1, H), base_next, use_coda=use_coda)
                        S_hat_a = bc70_build_bank(h0, M_a)
                        if use_coda:
                            y_c = u_g.view(T, H)
                            u_a = bc70_sm6_prefolded(
                                y_c, S_hat_a, coda_b, coda_q, y_c,
                                b_h_init=bh_init, eps=eps, is_coda=True,
                            )
                        else:
                            u_a = u_g.view(T, H)

            M = torch.zeros((T, 1, 4, H), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            S_hat = bc70_build_bank(h0, M)
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(self._macro_blocks):
                    h = u
                    for offset in range(blk * self._bsize, (blk + 1) * self._bsize):
                        layer = layers_op[self._first + offset]
                        (ab, aq), (mb, mq) = layer_reads[offset]
                        x_attn = bc70_sm6_prefolded(
                            h, S_hat, ab, aq, layer.input_layernorm.weight,
                            b_h_init=bh_init, eps=layer.input_layernorm.eps, is_coda=False,
                        )
                        if not is_last:
                            kl, vl = captured_kv[offset]
                            attn_out = layer.attention_self_live_prefill(x_attn, kl, vl, step)
                        else:
                            attn_out = layer.attention(x_attn, step)
                        h = h + attn_out
                        x_mlp = bc70_sm6_prefolded(
                            h, S_hat, mb, mq, layer.post_attention_layernorm.weight,
                            b_h_init=bh_init, eps=layer.post_attention_layernorm.eps, is_coda=False,
                        )
                        h = h + layer.mlp.forward(x_mlp)
                    y_g = h.view(T, 1, H)
                    is_wrap = (blk == self._macro_blocks - 1) and (not is_last)
                    use_coda = (blk == self._macro_blocks - 1) and is_last
                    if is_pure:
                        M = blk_ops[blk].forward(M, y_g, u.view(T, 1, H))
                        S_hat = bc70_build_bank(h0, M)
                        if is_wrap:
                            u = bc70_sm6_prefolded(
                                h0_2d, S_hat, wrap_read[0], wrap_read[1], h0_2d,
                                b_h_init=bh_init, eps=eps, is_coda=True,
                            )
                        elif use_coda:
                            u = bc70_sm6_prefolded(
                                h, S_hat, coda_b, coda_q, h,
                                b_h_init=bh_init, eps=eps, is_coda=True,
                            )
                        else:
                            u = h
                    else:
                        base_next = h0 if is_wrap else y_g
                        M, u_g = blk_ops[blk].forward(M, y_g, u.view(T, 1, H), base_next, use_coda=use_coda)
                        S_hat = bc70_build_bank(h0, M)
                        if use_coda:
                            y_c = u_g.view(T, H)
                            u = bc70_sm6_prefolded(
                                y_c, S_hat, coda_b, coda_q, y_c,
                                b_h_init=bh_init, eps=eps, is_coda=True,
                            )
                        else:
                            u = u_g.view(T, H)
        else:
            M = torch.zeros((T, 1, 4, H), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            S_hat = bc70_build_bank(h0, M)
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(self._macro_blocks):
                    h = u
                    for offset in range(blk * self._bsize, (blk + 1) * self._bsize):
                        layer = layers_op[self._first + offset]
                        (ab, aq), (mb, mq) = layer_reads[offset]
                        x_attn = bc70_sm6_prefolded(
                            h, S_hat, ab, aq, layer.input_layernorm.weight,
                            b_h_init=bh_init, eps=layer.input_layernorm.eps, is_coda=False,
                        )
                        h = h + layer.attention(x_attn, step)
                        x_mlp = bc70_sm6_prefolded(
                            h, S_hat, mb, mq, layer.post_attention_layernorm.weight,
                            b_h_init=bh_init, eps=layer.post_attention_layernorm.eps, is_coda=False,
                        )
                        h = h + layer.mlp.forward(x_mlp)
                    y_g = h.view(T, 1, H)
                    is_wrap = (blk == self._macro_blocks - 1) and (not is_last)
                    use_coda = (blk == self._macro_blocks - 1) and is_last
                    if is_pure:
                        M = blk_ops[blk].forward(M, y_g, u.view(T, 1, H))
                        S_hat = bc70_build_bank(h0, M)
                        if is_wrap:
                            u = bc70_sm6_prefolded(
                                h0_2d, S_hat, wrap_read[0], wrap_read[1], h0_2d,
                                b_h_init=bh_init, eps=eps, is_coda=True,
                            )
                        elif use_coda:
                            u = bc70_sm6_prefolded(
                                h, S_hat, coda_b, coda_q, h,
                                b_h_init=bh_init, eps=eps, is_coda=True,
                            )
                        else:
                            u = h
                    else:
                        base_next = h0 if is_wrap else y_g
                        M, u_g = blk_ops[blk].forward(M, y_g, u.view(T, 1, H), base_next, use_coda=use_coda)
                        S_hat = bc70_build_bank(h0, M)
                        if use_coda:
                            y_c = u_g.view(T, H)
                            u = bc70_sm6_prefolded(
                                y_c, S_hat, coda_b, coda_q, y_c,
                                b_h_init=bh_init, eps=eps, is_coda=True,
                            )
                        else:
                            u = u_g.view(T, H)

        return self.normed(run(layers_op[self._last :], u))

    def _hidden_bc50(self, prelude: torch.Tensor, layers_op: list, do_2stage_prefill: bool) -> torch.Tensor:
        T, H = prelude.shape
        G, DH = self._bc4_groups, self._bc4_dh
        h0 = prelude.view(T, G, DH)
        blk_ops = self.model.bc50_blocks.op_list

        if do_2stage_prefill:
            captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            M_a = torch.zeros((T, G, 4, DH), device=prelude.device, dtype=prelude.dtype)
            u_a = prelude
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(self._macro_blocks):
                    h, res = u_a.clone(), None
                    for offset in range(blk * self._bsize, (blk + 1) * self._bsize):
                        layer = layers_op[self._first + offset]
                        x, res = layer.input_layernorm.forward(h, res)
                        if is_last:
                            x, kv_c = layer.attention_capture_kv(x, step)
                            captured_kv[offset] = kv_c
                        else:
                            x = layer.attention(x, step)
                        x, res = layer.post_attention_layernorm.forward(x, res)
                        h = layer.mlp.forward(x)
                    h_out = h if res is None else h + res
                    y_g = h_out.view(T, G, DH)
                    is_wrap = (blk == self._macro_blocks - 1) and (not is_last)
                    use_coda = (blk == self._macro_blocks - 1) and is_last
                    base_next = h0 if is_wrap else y_g
                    M_a, u_g = blk_ops[blk].forward(M_a, y_g, u_a.view(T, G, DH), base_next, use_coda=use_coda)
                    u_a = u_g.view(T, H)

            M = torch.zeros((T, G, 4, DH), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(self._macro_blocks):
                    h, res = u.clone(), None
                    for offset in range(blk * self._bsize, (blk + 1) * self._bsize):
                        layer = layers_op[self._first + offset]
                        x, res = layer.input_layernorm.forward(h, res)
                        if not is_last:
                            kl, vl = captured_kv[offset]
                            x = layer.attention_self_live_prefill(x, kl, vl, step)
                        else:
                            x = layer.attention(x, step)
                        x, res = layer.post_attention_layernorm.forward(x, res)
                        h = layer.mlp.forward(x)
                    h_out = h if res is None else h + res
                    y_g = h_out.view(T, G, DH)
                    is_wrap = (blk == self._macro_blocks - 1) and (not is_last)
                    use_coda = (blk == self._macro_blocks - 1) and is_last
                    base_next = h0 if is_wrap else y_g
                    M, u_g = blk_ops[blk].forward(M, y_g, u.view(T, G, DH), base_next, use_coda=use_coda)
                    u = u_g.view(T, H)
        else:
            M = torch.zeros((T, G, 4, DH), device=prelude.device, dtype=prelude.dtype)
            u = prelude
            for step in range(self._active_steps):
                is_last = step == self._active_steps - 1
                for blk in range(self._macro_blocks):
                    h, res = u.clone(), None
                    for offset in range(blk * self._bsize, (blk + 1) * self._bsize):
                        h, res = layers_op[self._first + offset].forward(h, res, slot=step)
                    h_out = h if res is None else h + res
                    y_g = h_out.view(T, G, DH)
                    is_wrap = (blk == self._macro_blocks - 1) and (not is_last)
                    use_coda = (blk == self._macro_blocks - 1) and is_last
                    base_next = h0 if is_wrap else y_g
                    M, u_g = blk_ops[blk].forward(M, y_g, u.view(T, G, DH), base_next, use_coda=use_coda)
                    u = u_g.view(T, H)

        return self.normed(run(layers_op[self._last :], u))

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        from minisgl.core import get_global_ctx

        layers_op = self.model.layers.op_list
        prelude = run(layers_op[: self._first], self.model.embed_tokens.forward(input_ids))
        batch = get_global_ctx().batch
        do_2stage_prefill = False
        if self._share_last and self._active_steps > 1 and batch.is_prefill:
            seqlens_q = [r.extend_len for r in batch.reqs]
            if seqlens_q and max(seqlens_q) > 1:
                do_2stage_prefill = True

        if self._residual_mode == "clean_butterfly_res":
            return self._hidden_bc10(prelude, layers_op, do_2stage_prefill)
        if self._residual_mode == "butterfly_cavity_bc80":
            return self._hidden_bc8(prelude, layers_op, do_2stage_prefill)
        if self._residual_mode in ("butterfly_cavity_bc70", "butterfly_cavity_bc70_pure"):
            return self._hidden_bc7(prelude, layers_op, do_2stage_prefill)
        if self._residual_mode == "butterfly_cavity_bc50":
            return self._hidden_bc50(prelude, layers_op, do_2stage_prefill)

        if do_2stage_prefill:
            captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            hist1 = []
            for step in range(self._active_steps):
                ins1 = [prelude]
                for kept in hist1:
                    ins1 += kept
                blks1, upd1 = [], None
                is_last = step == self._active_steps - 1
                for offset, layer in enumerate(layers_op[self._first : self._last]):
                    if not offset % self._size:
                        upd1 = None
                    if is_last:
                        upd1, kv_c = _sub_layers_capture(layer, [*ins1, *blks1], upd1, self._reads[step][offset], step)
                        captured_kv[offset] = kv_c
                    else:
                        upd1 = _sub_layers(layer, [*ins1, *blks1], upd1, self._reads[step][offset], step)
                    if not (offset + 1) % self._size:
                        blks1.append(upd1)
                if step + 1 < self._active_steps:
                    hist1.append(blks1)
                    if len(hist1) > self._previous:
                        del hist1[0]

            history = []
            for step in range(self._active_steps):
                inputs = [prelude]
                for kept in history:
                    inputs += kept
                blocks, update = [], None
                is_last = step == self._active_steps - 1
                for offset, layer in enumerate(layers_op[self._first : self._last]):
                    if not offset % self._size:
                        update = None
                    if not is_last:
                        kl, vl = captured_kv[offset]
                        update = _sub_layers_self_live_prefill(
                            layer, [*inputs, *blocks], update, self._reads[step][offset], kl, vl, step
                        )
                    else:
                        update = _sub_layers(layer, [*inputs, *blocks], update, self._reads[step][offset], step)
                    if not (offset + 1) % self._size:
                        blocks.append(update)
                if step + 1 < self._active_steps:
                    history.append(blocks)
                    if len(history) > self._previous:
                        del history[0]
        else:
            history = []
            for step in range(self._active_steps):
                inputs = [prelude]
                for kept in history:
                    inputs += kept
                blocks, update = [], None
                for offset, layer in enumerate(layers_op[self._first : self._last]):
                    if not offset % self._size:
                        update = None
                    update = _sub_layers(layer, [*inputs, *blocks], update, self._reads[step][offset], step)
                    if not (offset + 1) % self._size:
                        blocks.append(update)
                if step + 1 < self._active_steps:
                    history.append(blocks)
                    if len(history) > self._previous:
                        del history[0]
        state = mix([*inputs, *blocks], *self._readout)
        return self.normed(run(layers_op[self._last :], state))


def _sub_layers(layer: BaseOP, sources: List[torch.Tensor], update, reads: tuple, slot: int) -> torch.Tensor:
    attn, mlp = reads
    x = mix([*sources, *([] if update is None else [update])], *attn, norm=layer.input_layernorm)
    out = layer.attention(x, slot)
    update = out if update is None else update + out
    x = mix([*sources, update], *mlp, norm=layer.post_attention_layernorm)
    return update + layer.mlp.forward(x)


def _sub_layers_capture(layer: BaseOP, sources: List[torch.Tensor], update, reads: tuple, slot: int):
    attn, mlp = reads
    x = mix([*sources, *([] if update is None else [update])], *attn, norm=layer.input_layernorm)
    out, kv_c = layer.attention_capture_kv(x, slot)
    update = out if update is None else update + out
    x = mix([*sources, update], *mlp, norm=layer.post_attention_layernorm)
    return update + layer.mlp.forward(x), kv_c


def _sub_layers_self_live_prefill(
    layer: BaseOP,
    sources: List[torch.Tensor],
    update,
    reads: tuple,
    k_last: torch.Tensor,
    v_last: torch.Tensor,
    slot: int,
) -> torch.Tensor:
    attn, mlp = reads
    x = mix([*sources, *([] if update is None else [update])], *attn, norm=layer.input_layernorm)
    out = layer.attention_self_live_prefill(x, k_last, v_last, slot)
    update = out if update is None else update + out
    x = mix([*sources, update], *mlp, norm=layer.post_attention_layernorm)
    return update + layer.mlp.forward(x)
