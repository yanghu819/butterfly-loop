"""Cleanly expand a trained LoopRes / Pure Self-Live checkpoint from `steps = L_src` (e.g., 3) to `L_dst` (e.g., 5 or 9).

Maps step 0 -> 0, middle step(s) -> 1..L_dst-2 (repeating the middle step cleanly), and final step -> L_dst-1
across all loop-indexed keys (`attn_loop_key`, `mlp_loop_key`, `attn_content_key`, `mlp_content_key`,
`block_keys`, `update_keys`), preserving `kv_mode` and asserting `torch.isfinite` on every tensor.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import loopres  # noqa: F401
from loopres.data import load_tokenizer
from loopres.model import LoopResConfig, LoopResForCausalLM


def map_step(dst_step: int, src_steps: int, dst_steps: int) -> int:
    if dst_step == 0:
        return 0
    if dst_step == dst_steps - 1:
        return src_steps - 1
    return min(src_steps - 2, max(1, (dst_step * (src_steps - 2)) // max(1, dst_steps - 2)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--target-steps", type=int, required=True)
    args = p.parse_args()

    src_cfg = LoopResConfig.from_pretrained(args.src)
    src_steps = int(src_cfg.steps)
    dst_steps = int(args.target_steps)
    assert dst_steps >= src_steps, f"target_steps={dst_steps} must be >= src_steps={src_steps}"

    src_model = LoopResForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16)
    src_sd = src_model.state_dict()

    dst_cfg = LoopResConfig.from_dict(src_cfg.to_dict())
    dst_cfg.steps = dst_steps
    dst_model = LoopResForCausalLM(dst_cfg).to(torch.bfloat16)
    dst_sd = dst_model.state_dict()

    new_sd = {}
    for k, v in dst_sd.items():
        # Always map loop-step-indexed keys FIRST (never short-circuit via `k in src_sd`!)
        parts = k.split(".")
        mapped_k = None
        if len(parts) == 5 and parts[1] == "layers" and parts[3] in (
            "attn_loop_key",
            "mlp_loop_key",
            "attn_content_key",
            "mlp_content_key",
        ):
            s_dst = int(parts[4])
            s_src = map_step(s_dst, src_steps, dst_steps)
            mapped_k = ".".join((*parts[:4], str(s_src)))
        elif len(parts) == 4 and parts[1] in ("block_keys", "update_keys"):
            s_dst = int(parts[2])
            s_src = map_step(s_dst, src_steps, dst_steps)
            mapped_k = ".".join((*parts[:2], str(s_src), parts[3]))

        if mapped_k is not None:
            if mapped_k not in src_sd:
                raise KeyError(f"Unmapped step key: {k} -> {mapped_k}")
            new_sd[k] = src_sd[mapped_k].clone()
        elif k in src_sd and src_sd[k].shape == v.shape:
            new_sd[k] = src_sd[k].clone()
        else:
            raise KeyError(f"Unmapped destination key: {k}")

    for k, v in new_sd.items():
        if not torch.isfinite(v).all():
            raise RuntimeError(f"Non-finite tensor after depth expansion: {k}")

    dst_model.load_state_dict(new_sd, strict=True)
    tok = load_tokenizer(str(args.src))
    end = tok.convert_tokens_to_ids("<|im_end|>")
    dst_model.generation_config.eos_token_id = [end, tok.eos_token_id]
    dst_model.generation_config.pad_token_id = tok.eos_token_id
    args.dst.mkdir(parents=True, exist_ok=True)
    dst_model.to(torch.bfloat16).save_pretrained(args.dst)
    tok.save_pretrained(args.dst)
    print(f"EXPANDED {args.src} (L={src_steps}, kv_mode={dst_cfg.kv_mode}) -> {args.dst} (L={dst_steps}) OK!", flush=True)


if __name__ == "__main__":
    main()
