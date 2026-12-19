from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict

from transformers import PretrainedConfig


@dataclass(frozen=True)
class RotaryConfig:
    head_dim: int
    rotary_dim: int
    max_position: int
    base: float
    scaling: Dict[str, Any] | None


@dataclass(frozen=True)
class ModelConfig:
    num_layers: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    rms_norm_eps: float
    rotary_config: RotaryConfig
    hidden_act: str
    tie_word_embeddings: bool
    architectures: list[str]
    # A loopres checkpoint's `LoopResConfig` keys, `base_layers` added; `num_layers` then counts its KV-cache
    # layers.
    loop: Dict[str, Any] | None = None

    @classmethod
    def from_hf(cls, config: PretrainedConfig) -> ModelConfig:
        num_kv_heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        tie_word_embeddings = getattr(config, "tie_word_embeddings", False)
        architectures = getattr(config, "architectures", ["Qwen3ForCausalLM"])
        rope = dict(getattr(config, "rope_parameters", None) or {})

        num_layers, loop = config.num_hidden_layers, None
        if getattr(config, "loop_layers", None):
            from .loop import cache_layers

            loop = {
                "steps": config.steps,
                "loop_layers": tuple(config.loop_layers),
                "attn_res_blocks": config.attn_res_blocks,
                "previous_step": config.previous_step,
                "base_layers": num_layers,
                "kv_mode": getattr(config, "kv_mode", "per_step"),
                "residual_mode": getattr(config, "residual_mode", "attn_res"),
                "macro_blocks": getattr(config, "macro_blocks", 7),
                "bc4_groups": getattr(config, "bc4_groups", 16),
                "bc4_no_rot": getattr(config, "bc4_no_rot", False),
                "bc4_no_damp": getattr(config, "bc4_no_damp", False),
                "bc4_softmax_read": getattr(config, "bc4_softmax_read", False),
                "bc50_norm_p": getattr(config, "bc50_norm_p", 0.50),
                "bc7_bh_init": getattr(config, "bc7_bh_init", 3.0),
                "bc8_cosine_read": getattr(config, "bc8_cosine_read", False),
                "bc8_mudd_q": getattr(config, "bc8_mudd_q", True),
                "bc8_macro_blocks": getattr(config, "bc8_macro_blocks", 0),
                "bc8_depth_bias": getattr(config, "bc8_depth_bias", False),
                "bc8_depth_bias_scale": getattr(config, "bc8_depth_bias_scale", 0.0),
                "bc9_step_phase": getattr(config, "bc9_step_phase", False),
                "bc9_wrap_carry": getattr(config, "bc9_wrap_carry", False),
                "clean_butterfly_slots": getattr(config, "clean_butterfly_slots", 4),
                "clean_butterfly_unified_read": getattr(config, "clean_butterfly_unified_read", False),
                "clean_butterfly_dynamic_y": getattr(config, "clean_butterfly_dynamic_y", False),
                "clean_butterfly_geo_gate": getattr(config, "clean_butterfly_geo_gate", False),
                "clean_butterfly_shared_bank_gate": getattr(config, "clean_butterfly_shared_bank_gate", False),
                "clean_butterfly_theta_scale": getattr(config, "clean_butterfly_theta_scale", 1.0),
                "clean_butterfly_init_theta": getattr(config, "clean_butterfly_init_theta", None),
            }
            num_layers = cache_layers(loop)
        return cls(
            num_layers=num_layers,
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            rms_norm_eps=config.rms_norm_eps,
            tie_word_embeddings=tie_word_embeddings,
            rotary_config=RotaryConfig(
                head_dim=head_dim,
                rotary_dim=head_dim,
                max_position=config.max_position_embeddings,
                # transformers v5 folds `rope_theta` and the scaling keys into one `rope_parameters` dict, whose
                # `rope_type` "default" means unscaled; earlier configs carry `rope_theta` and `rope_scaling`.
                base=rope.pop("rope_theta", getattr(config, "rope_theta", 10000.0)),
                scaling=(rope if rope.get("rope_type", "default") != "default"
                         else getattr(config, "rope_scaling", None)),
            ),
            architectures=architectures,
            loop=loop,
        )
