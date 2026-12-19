"""Unified Official NUS LoopRes + ButterflyRes + Self-Live (1x KV) Evaluator, Parity Gate & Serving Bench.

Matches the official `NUS-HPC-AI-Lab/LoopRes` evaluation protocol:
  - Exact official prompt: `f"{problem.strip()}\\n\\nPlease reason step by step, and put your final answer within \\\\boxed{}."`
  - Exact official Qwen3 thinking chat template (`enable_thinking=True`, `add_generation_prompt=True`)
  - Exact official sampling: `temperature=0.6, top_p=0.95, top_k=20, max_tokens=32768`, deterministic per-(doc, sample) seeds
  - Exact official math grader (`math_verify`) + Strict post-`</think>` Pass@1
  - Exact `minisgl` physical KV layer count (`kv_cache._num_layers`), KV pool token capacity, and preemption tracking

Subcommands:
  1. `parity_hf` / `parity_minisgl`: HF (uncached + cached) vs `minisgl` (naive + radix) prefill & greedy decode parity.
  2. `eval`:  Multi-GPU Data-Parallel `minisgl` official 5-Math (+ optional GPQA-Diamond) evaluation with raw JSONL artifacts.
  3. `bench`: Single-GPU HBM-cap (`24 GiB` / `80 GiB` / full) `minisgl` 32K continuous-batching throughput bench on MATH-500.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

BENCH_DIR = Path(os.environ.get("LOOPRES_BENCH_DIR", "data/benchmarks"))
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
OFFICIAL_BENCHMARKS: dict[str, tuple[str, int]] = {
    "aime25": ("AIME25.jsonl", 16),
    "aime26": ("AIME26.jsonl", 16),
    "amc23": ("AMC23.jsonl", 16),
    "olympiadbench": ("OlympiadBench.jsonl", 1),
    "math500": ("MATH-500.jsonl", 1),
    "gpqa_diamond": ("GPQA-Diamond.jsonl", 4),
}


def format_official_prompt(tokenizer, row: dict[str, Any], bench: str) -> str:
    if bench == "gpqa_diamond":
        q = str(row.get("question") or row.get("problem") or "").strip()
        if "choices" in row and isinstance(row["choices"], list) and "A)" not in q and "(A)" not in q:
            letters = ["A", "B", "C", "D"]
            ch_txt = "\n".join(f"{l}) {c}" for l, c in zip(letters, row["choices"]))
            q = f"{q}\n\n{ch_txt}"
        user_msg = f"{q}\n\nPlease reason step by step, and put your final choice letter (A, B, C, or D) within \\boxed{{}}."
    else:
        prob = str(row.get("problem") or row.get("question") or "").strip()
        user_msg = f"{prob}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


def _get_math_verify_objects():
    from latex2sympy2_extended import NormalizationConfig
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    extraction = [
        LatexExtractionConfig(
            normalization_config=NormalizationConfig(
                nits=False, malformed_operators=False, basic_latex=True, boxed="all", units=True
            ),
            boxed_match_priority=0,
            try_extract_without_anchor=False,
        ),
        ExprExtractionConfig(),
    ]
    return parse, verify, LatexExtractionConfig, extraction


def grade_reply(row: dict[str, Any], reply: str, bench: str, mv_objs=None) -> tuple[int, int, int]:
    """Returns (official_correct, strict_post_think_correct, has_think_close)."""
    has_close = int("</think>" in reply)
    post = reply.split("</think>", 1)[1] if has_close else ""

    if bench == "gpqa_diamond":
        gold = str(row.get("answer", row.get("gold", ""))).strip().upper()
        if len(gold) > 1:
            m = re.search(r"\b([A-D])\b", gold)
            gold = m.group(1) if m else gold[0]

        def _extract_mc(text: str) -> str:
            boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
            if boxed:
                m = re.search(r"\b([A-D])\b", boxed[-1].upper())
                if m:
                    return m.group(1)
            m_ans = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-D])\)?", text, flags=re.I)
            if m_ans:
                return m_ans[-1].upper()
            m_last = re.findall(r"\b([A-D])\b", text.upper())
            return m_last[-1] if m_last else ""

        off_ok = int(_extract_mc(reply) == gold)
        strict_ok = int(has_close and (_extract_mc(post) == gold))
        return off_ok, strict_ok, has_close

    parse, verify, LatexExtractionConfig, extraction = mv_objs or _get_math_verify_objects()
    ans = str(row["answer"]).strip()
    ans_tex = ans if ans.startswith("$") else f"${ans}$"
    gold = parse(ans_tex, extraction_config=[LatexExtractionConfig()])

    def _check(text: str) -> int:
        if not text.strip():
            return 0
        try:
            pred = parse(text, extraction_config=extraction, extraction_mode="first_match")
            return int(bool(pred) and bool(verify(gold, pred)))
        except Exception:
            return 0

    off_ok = _check(reply)
    strict_ok = _check(post) if has_close else 0
    return off_ok, strict_ok, has_close


def _det_seed(bench: str, doc_idx: int, sample_idx: int, base_seed: int = 42) -> int:
    h = hashlib.sha1(f"official_loopres:{base_seed}:{bench}:{doc_idx}:{sample_idx}".encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def _cap_to_memory_ratio(cap_gib: float) -> tuple[float, float]:
    # Query total GPU memory via nvidia-smi (honoring CUDA_VISIBLE_DEVICES) so torch.cuda.is_initialized()
    # stays False before minisgl Engine.__init__!
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    first_gpu = cvd.split(",")[0].strip() if cvd else ""
    gpu_arg = ["-i", first_gpu] if first_gpu else []
    out = subprocess.check_output(
        ["nvidia-smi", *gpu_arg, "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True
    ).strip().splitlines()[0]
    total_gib = float(out.strip()) / 1024.0
    if cap_gib <= 0 or cap_gib >= total_gib * 0.92:
        return 0.85, total_gib
    # Leave ~1.5 GiB safety headroom inside the cap for PyTorch allocator/CUDA graphs
    ratio = max(0.04, min(0.90, (cap_gib - 1.5) / total_gib))
    return round(ratio, 4), total_gib


def _prewarm_minisgl_jit(checkpoint: str, gpu: int, cache_type: str) -> None:
    """Compile minisgl's tvm_ffi store/index(/radix) kernels once before spawning multi-GPU workers."""
    code = (
        "import sys; "
        "from minisgl.models.config import ModelConfig; "
        "from minisgl.utils import cached_load_hf_config; "
        "from minisgl.kernel.store import _jit_store_module; "
        "from minisgl.kernel.index import _jit_index_module; "
        "mc = ModelConfig.from_hf(cached_load_hf_config(sys.argv[1])); "
        "_jit_store_module(mc.num_kv_heads * mc.head_dim * 2); "
        "es = mc.hidden_size * 2; "
        "ns = 4 if es % 2048 == 0 else (2 if es % 1024 == 0 else 1); "
        "_jit_index_module(es, num_splits=ns); "
        + ("from minisgl.kernel.radix import _load_radix_module; _load_radix_module()" if cache_type == "radix" else "")
    )
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONPATH": REPO_ROOT + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
    }
    subprocess.run([sys.executable, "-c", code, str(checkpoint)], env=env, check=True)


# ---------------------------------------------------------------------------
# Subcommand 1: Worker for Multi-GPU DP `eval`
# ---------------------------------------------------------------------------
def cmd_eval_worker(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    tok.clean_up_tokenization_spaces = False

    jobs: list[dict[str, Any]] = []
    for bench in args.benchmarks:
        fname, default_samples = OFFICIAL_BENCHMARKS[bench]
        samples = args.samples_override if args.samples_override > 0 else default_samples
        rows = [json.loads(line) for line in (BENCH_DIR / fname).open(encoding="utf-8") if line.strip()]
        if args.limit > 0:
            step = max(1, len(rows) // args.limit)
            rows = rows[::step][: args.limit]
        for doc_idx, row in enumerate(rows):
            p_txt = format_official_prompt(tok, row, bench)
            p_ids = tok(p_txt, add_special_tokens=False).input_ids
            for s_idx in range(samples):
                jobs.append(
                    {
                        "bench": bench,
                        "doc_idx": doc_idx,
                        "doc_id": str(row.get("id", f"{bench}_{doc_idx}")),
                        "sample_idx": s_idx,
                        "seed": _det_seed(bench, doc_idx, s_idx, args.seed),
                        "prompt_ids": p_ids,
                        "raw": row,
                    }
                )

    my_jobs = jobs[args.dp_rank :: args.dp_world]
    if not my_jobs:
        return

    mem_ratio, total_gib = _cap_to_memory_ratio(args.cap_gib)
    llm = LLM(
        str(args.checkpoint),
        dtype=torch.bfloat16,
        cache_type=args.cache_type,
        memory_ratio=mem_ratio,
        max_running_req=args.max_running_req,
        cuda_graph_max_bs=min(args.max_running_req, 128),
    )
    kv_layers = int(llm.engine.kv_cache._num_layers)
    kv_pool_tokens = int(llm.engine.num_pages * llm.cache_manager.page_size)

    prompts_in = [jb["prompt_ids"] for jb in my_jobs]
    sparams = [
        SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_new_tokens,
            seed=jb["seed"],
        )
        for jb in my_jobs
    ]

    t0 = time.perf_counter()
    outs = llm.generate(prompts_in, sparams)
    wall_s = time.perf_counter() - t0
    preemptions = int(getattr(llm, "preemptions", 0))
    llm.shutdown()

    mv_objs = _get_math_verify_objects()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tot_gen = 0
    with (out_dir / f"raw_rank{args.dp_rank}.jsonl").open("w", encoding="utf-8") as wf:
        for jb, out in zip(my_jobs, outs):
            toks = list(out["token_ids"])
            text = str(out["text"])
            tot_gen += len(toks)
            off_ok, strict_ok, has_close = grade_reply(jb["raw"], text, jb["bench"], mv_objs=mv_objs)
            rec = {
                "bench": jb["bench"],
                "doc_idx": jb["doc_idx"],
                "doc_id": jb["doc_id"],
                "sample_idx": jb["sample_idx"],
                "seed": jb["seed"],
                "prompt_len": len(jb["prompt_ids"]),
                "gen_len": len(toks),
                "truncated": int(not out["finished_by_eos"]),
                "has_think_close": has_close,
                "official_correct": off_ok,
                "strict_correct": strict_ok,
                "answer": str(jb["raw"].get("answer", "")),
                "reply": text,
            }
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta = {
        "dp_rank": args.dp_rank,
        "num_trajs": len(my_jobs),
        "total_gen_tokens": tot_gen,
        "wall_sec": round(wall_s, 2),
        "tok_per_s": round(tot_gen / max(wall_s, 1e-6), 2),
        "kv_layers": kv_layers,
        "kv_pool_tokens": kv_pool_tokens,
        "preemptions": preemptions,
        "memory_ratio": mem_ratio,
        "gpu_total_gib": round(total_gib, 2),
    }
    (out_dir / f"meta_rank{args.dp_rank}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[rank {args.dp_rank}] done {len(my_jobs)} trajs in {wall_s:.1f}s "
        f"({meta['tok_per_s']} tok/s, kv_layers={kv_layers}, kv_pool={kv_pool_tokens}, pre={preemptions})",
        flush=True,
    )


def cmd_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpus = args.gpus
    if len(gpus) > 1:
        _prewarm_minisgl_jit(str(args.checkpoint), gpus[0], args.cache_type)
    procs = []
    t_all = time.perf_counter()
    for rank, gpu in enumerate(gpus):
        cmd = [
            sys.executable,
            __file__,
            "eval_worker",
            "--checkpoint",
            str(args.checkpoint),
            "--output",
            str(out_dir),
            "--benchmarks",
            *args.benchmarks,
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--temperature",
            str(args.temperature),
            "--top-p",
            str(args.top_p),
            "--top-k",
            str(args.top_k),
            "--seed",
            str(args.seed),
            "--samples-override",
            str(args.samples_override),
            "--limit",
            str(args.limit),
            "--cache-type",
            str(args.cache_type),
            "--cap-gib",
            str(args.cap_gib),
            "--max-running-req",
            str(args.max_running_req),
            "--active-steps",
            str(args.active_steps),
            "--dp-rank",
            str(rank),
            "--dp-world",
            str(len(gpus)),
        ]
        env = os.environ | {
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "PYTHONPATH": REPO_ROOT + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
        }
        log_f = (out_dir / f"worker_gpu{gpu}.log").open("w")
        procs.append((gpu, subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))

    failed = []
    for gpu, p, lf in procs:
        rc = p.wait()
        lf.close()
        if rc != 0:
            failed.append((gpu, rc))
    if failed:
        raise SystemExit(f"eval_worker failed on GPUs: {failed}")

    wall_total = time.perf_counter() - t_all
    all_rows: list[dict[str, Any]] = []
    for rank in range(len(gpus)):
        p = out_dir / f"raw_rank{rank}.jsonl"
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    all_rows.append(json.loads(line))
    metas = [
        json.loads((out_dir / f"meta_rank{r}.json").read_text())
        for r in range(len(gpus))
        if (out_dir / f"meta_rank{r}.json").exists()
    ]

    # Split per-benchmark raw files and compute exact summary
    by_bench: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        by_bench.setdefault(r["bench"], []).append(r)

    per_bench: dict[str, Any] = {}
    for bench in args.benchmarks:
        brows = sorted(by_bench.get(bench, []), key=lambda x: (x["doc_idx"], x["sample_idx"]))
        with (out_dir / f"{bench}_raw.jsonl").open("w", encoding="utf-8") as wf:
            for r in brows:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")
        # Average per-doc first (exact official protocol), then across docs
        by_doc: dict[int, list[dict[str, Any]]] = {}
        for r in brows:
            by_doc.setdefault(r["doc_idx"], []).append(r)
        n_docs = max(1, len(by_doc))
        n_trajs = max(1, len(brows))
        off_p1 = 100.0 * sum(sum(x["official_correct"] for x in g) / len(g) for g in by_doc.values()) / n_docs
        str_p1 = 100.0 * sum(sum(x["strict_correct"] for x in g) / len(g) for g in by_doc.values()) / n_docs
        unclosed = 100.0 * sum(1 - x["has_think_close"] for x in brows) / n_trajs
        trunc = 100.0 * sum(x["truncated"] for x in brows) / n_trajs
        avg_tok = sum(x["gen_len"] for x in brows) / n_trajs
        corr_lens = [x["gen_len"] for x in brows if x["strict_correct"] > 0]
        per_bench[bench] = {
            "n_docs": len(by_doc),
            "n_trajs": len(brows),
            "official_pass1": round(off_p1, 2),
            "strict_post_think_pass1": round(str_p1, 2),
            "unclosed_think_pct": round(unclosed, 2),
            "truncation_pct": round(trunc, 2),
            "avg_gen_tokens": round(avg_tok, 1),
            "avg_correct_gen_tokens": round(sum(corr_lens) / len(corr_lens), 1) if corr_lens else None,
        }

    macro_off = sum(v["official_pass1"] for v in per_bench.values()) / max(1, len(per_bench))
    macro_str = sum(v["strict_post_think_pass1"] for v in per_bench.values()) / max(1, len(per_bench))
    # Also compute Doc-Weighted across all unique documents
    tot_docs = sum(v["n_docs"] for v in per_bench.values())
    docwt_off = sum(v["official_pass1"] * v["n_docs"] for v in per_bench.values()) / max(1, tot_docs)
    docwt_str = sum(v["strict_post_think_pass1"] * v["n_docs"] for v in per_bench.values()) / max(1, tot_docs)

    summary = {
        "checkpoint": str(args.checkpoint),
        "tag": args.tag or Path(args.checkpoint).name,
        "active_steps": args.active_steps or None,
        "cache_type": args.cache_type,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "kv_layers": metas[0]["kv_layers"] if metas else None,
        "kv_pool_tokens_per_gpu": metas[0]["kv_pool_tokens"] if metas else None,
        "total_preemptions": sum(m["preemptions"] for m in metas),
        "wall_sec": round(wall_total, 2),
        "aggregate_tok_per_s": round(sum(m["tok_per_s"] for m in metas), 2),
        "macro_official_pass1": round(macro_off, 2),
        "macro_strict_post_think_pass1": round(macro_str, 2),
        "docwt_official_pass1": round(docwt_off, 2),
        "docwt_strict_post_think_pass1": round(docwt_str, 2),
        "per_benchmark": per_bench,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("=== OFFICIAL EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: Single-GPU Strict HBM-Cap `minisgl` 32K Continuous-Batching Bench
# ---------------------------------------------------------------------------
def cmd_bench(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    tok.clean_up_tokenization_spaces = False
    rows = [json.loads(line) for line in (BENCH_DIR / "MATH-500.jsonl").open(encoding="utf-8") if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    prompts_ids = [tok(format_official_prompt(tok, r, "math500"), add_special_tokens=False).input_ids for r in rows]
    sparams = [
        SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_new_tokens,
            seed=_det_seed("math500_bench", i, 0, args.seed),
        )
        for i in range(len(rows))
    ]

    mem_ratio, total_gib = _cap_to_memory_ratio(args.cap_gib)
    llm = LLM(
        str(args.checkpoint),
        dtype=torch.bfloat16,
        cache_type=args.cache_type,
        memory_ratio=mem_ratio,
        max_running_req=args.max_running_req,
        cuda_graph_max_bs=min(args.max_running_req, 128),
    )
    kv_layers = int(llm.engine.kv_cache._num_layers)
    kv_pool_tokens = int(llm.engine.num_pages * llm.cache_manager.page_size)

    # Warmup 4 prompts (excluded from timed bench)
    _ = llm.generate(prompts_ids[:4], [SamplingParams(temperature=0.6, max_tokens=32, seed=1)] * 4)
    pre_before = int(getattr(llm, "preemptions", 0))

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = llm.generate(prompts_ids, sparams)
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    preemptions = int(getattr(llm, "preemptions", 0)) - pre_before
    llm.shutdown()

    mv_objs = _get_math_verify_objects()
    tot_tok = off_c = str_c = unclosed = trunc = 0
    for r, o in zip(rows, outs):
        toks = o["token_ids"]
        tot_tok += len(toks)
        trunc += int(not o["finished_by_eos"])
        o_ok, s_ok, hc = grade_reply(r, str(o["text"]), "math500", mv_objs=mv_objs)
        off_c += o_ok
        str_c += s_ok
        unclosed += 1 - hc

    n = max(1, len(rows))
    res = {
        "checkpoint": str(args.checkpoint),
        "tag": args.tag or Path(args.checkpoint).name,
        "active_steps": args.active_steps or None,
        "cap_gib": args.cap_gib,
        "memory_ratio": mem_ratio,
        "gpu_total_gib": round(total_gib, 2),
        "cache_type": args.cache_type,
        "max_new_tokens": args.max_new_tokens,
        "n_problems": len(rows),
        "kv_layers": kv_layers,
        "kv_pool_tokens": kv_pool_tokens,
        "preemptions": preemptions,
        "wall_sec": round(wall_s, 2),
        "total_gen_tokens": tot_tok,
        "avg_gen_tokens": round(tot_tok / n, 1),
        "tok_per_s": round(tot_tok / max(wall_s, 1e-6), 2),
        "problems_per_min": round(60.0 * n / max(wall_s, 1e-6), 2),
        "official_pass1": round(100.0 * off_c / n, 2),
        "strict_post_think_pass1": round(100.0 * str_c / n, 2),
        "correct_per_min_strict": round(60.0 * str_c / max(wall_s, 1e-6), 2),
        "unclosed_think_pct": round(100.0 * unclosed / n, 2),
        "truncation_pct": round(100.0 * trunc / n, 2),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print("=== MINISGL SERVING BENCH ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Subcommand 3: End-to-End Parity Gate (HF Cached + Uncached vs minisgl naive & radix)
# ---------------------------------------------------------------------------
def cmd_parity_hf(args: argparse.Namespace) -> None:
    """Runs with `python3` to generate HF reference prefill logits & greedy replies."""
    import torch
    import loopres  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype="auto").cuda().eval()
    active_steps = args.active_steps or int(os.environ.get("LOOPRES_ACTIVE_STEPS", "0") or 0)
    if active_steps > 0 and hasattr(model, "model"):
        model.model._active_steps = active_steps
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    tok.clean_up_tokenization_spaces = False
    rows = [json.loads(line) for line in (BENCH_DIR / "MATH-500.jsonl").open(encoding="utf-8") if line.strip()][: args.n_prompts]
    prompts = [tok(format_official_prompt(tok, r, "math500"), add_special_tokens=False).input_ids for r in rows]

    vocab = tok.get_vocab()
    stops = {tok.eos_token_id, *(vocab[t] for t in ["<|im_end|>", "<|endoftext|>"] if t in vocab)}
    replies, prefill_top_ids, prefill_top_vals = [], [], []
    kv_layers_hf = 0
    with torch.no_grad():
        for p_ids in prompts:
            inp = torch.tensor([p_ids], device="cuda")
            out = model(inp, use_cache=True)
            past = out.past_key_values
            kv_layers_hf = len(past.layers) if hasattr(past, "layers") else len(past)
            # Cached step-by-step greedy decode
            gen: list[int] = []
            next_tok = int(out.logits[0, -1].argmax())
            for _ in range(args.reply_len):
                if next_tok in stops:
                    break
                gen.append(next_tok)
                out = model(torch.tensor([[next_tok]], device="cuda"), past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_tok = int(out.logits[0, -1].argmax())
            # Full sequence uncached logits for prefill score check (guarded for len(gen) == 0)
            if gen:
                full_ids = torch.tensor([p_ids + gen], device="cuda")
                full_lg = model(full_ids, use_cache=False).logits[0, len(p_ids) - 1 : -1].float().cpu()
                tv, ti = full_lg.topk(20)
            else:
                tv = torch.empty((0, 20), dtype=torch.float32)
                ti = torch.empty((0, 20), dtype=torch.int64)
            replies.append(gen)
            prefill_top_ids.append(ti)
            prefill_top_vals.append(tv)

    torch.save(
        {
            "checkpoint": str(args.checkpoint),
            "kv_mode": getattr(model.config, "kv_mode", "per_step"),
            "active_steps": active_steps or int(getattr(model.config, "steps", 1)),
            "base_layers": int(model.config.num_hidden_layers),
            "hf_cache_layers": int(kv_layers_hf),
            "prompts": prompts,
            "replies": replies,
            "ids": prefill_top_ids,
            "values": prefill_top_vals,
        },
        args.ref_pt,
    )
    print(
        f"[PARITY HF REF SAVED] kv_mode={getattr(model.config, 'kv_mode', 'per_step')} "
        f"hf_cache_layers={kv_layers_hf} n_prompts={len(prompts)}",
        flush=True,
    )


def cmd_parity_minisgl(args: argparse.Namespace) -> None:
    """Runs with `python3` (flashinfer & minisgl installed) to check naive/radix vs HF reference."""
    import torch
    from minisgl.core import SamplingParams
    from minisgl.llm import LLM

    ref = torch.load(args.ref_pt, weights_only=False)
    ctype = args.cache_type
    llm = LLM(str(args.checkpoint), dtype=torch.bfloat16, cache_type=ctype, memory_ratio=0.25, cuda_graph_max_bs=16)
    kv_layers = int(llm.engine.kv_cache._num_layers)
    kv_pool_tokens = int(llm.engine.num_pages * llm.cache_manager.page_size)
    expected_layers = ref["base_layers"] if ref["kv_mode"] == "share_last" else ref["hf_cache_layers"]
    assert kv_layers == expected_layers, f"KV layer count mismatch under {ctype}: got {kv_layers}, expected {expected_layers}"

    # 1. Prefill logit parity (under naive, scores every position)
    seqs = [p + r for p, r in zip(ref["prompts"], ref["replies"])]
    agree = total = 0
    diffs = []
    if ctype == "naive":
        for p, r, lg, ids, vals in zip(ref["prompts"], ref["replies"], llm.score(seqs), ref["ids"], ref["values"]):
            if not r:
                continue
            lg = lg[len(p) - 1 : len(p) - 1 + len(r)]
            same = lg.argmax(-1) == ids[:, 0]
            agree += int(same.sum().item())
            total += len(r)
            diffs.append((lg.gather(-1, ids) - vals).abs())
    diffs_t = torch.cat(diffs) if diffs else torch.empty(0)
    has_diffs = ctype == "naive" and diffs_t.numel() > 0

    # 2. Greedy decode parity (tests fresh prefill + radix prefix hit + 1x in-place decode overwrite)
    outs = llm.generate(ref["prompts"], SamplingParams(temperature=0.0, max_tokens=args.reply_len))
    mgl_replies = [o["token_ids"] for o in outs]
    exact_prefix = []
    exact_toks = 0
    tot_toks = 0
    for hf_r, mg_r in zip(ref["replies"], mgl_replies):
        k = min(len(hf_r), len(mg_r))
        same_pref = next((i for i in range(k) if hf_r[i] != mg_r[i]), k)
        exact_prefix.append(same_pref)
        exact_toks += sum(int(a == b) for a, b in zip(hf_r[:k], mg_r[:k]))
        tot_toks += max(1, len(hf_r))
    llm.shutdown()
    res = {
        "cache_type": ctype,
        "kv_mode": ref["kv_mode"],
        "active_steps": ref.get("active_steps"),
        "kv_layers": kv_layers,
        "expected_layers": expected_layers,
        "kv_pool_tokens": kv_pool_tokens,
        "prefill_top1_agree": f"{agree}/{total}" if ctype == "naive" else "n/a (radix skips shared prefix)",
        "prefill_top20_mae": round(float(diffs_t.mean().item()), 4) if has_diffs else (0.0 if ctype == "naive" else None),
        "prefill_top20_max": round(float(diffs_t.max().item()), 4) if has_diffs else (0.0 if ctype == "naive" else None),
        "greedy_exact_prefix_per_prompt": exact_prefix,
        "greedy_token_match_pct": round(100.0 * exact_toks / max(1, tot_toks), 2),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"=== MINISGL PARITY GATE RESULT ({ctype}) ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("eval", "eval_worker"):
        sp = sub.add_parser(name)
        sp.add_argument("--checkpoint", required=True)
        sp.add_argument("--output", required=True)
        sp.add_argument("--tag", default="")
        sp.add_argument("--benchmarks", nargs="+", default=["aime25", "aime26", "amc23", "olympiadbench", "math500"])
        sp.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
        sp.add_argument("--max-new-tokens", type=int, default=32768)
        sp.add_argument("--temperature", type=float, default=0.6)
        sp.add_argument("--top-p", type=float, default=0.95)
        sp.add_argument("--top-k", type=int, default=20)
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--samples-override", type=int, default=0)
        sp.add_argument("--limit", type=int, default=0)
        sp.add_argument("--cache-type", default="naive", choices=["naive", "radix"])
        sp.add_argument("--cap-gib", type=float, default=0.0)
        sp.add_argument("--max-running-req", type=int, default=48)
        sp.add_argument("--active-steps", type=int, default=0, help="Override loop depth L via LOOPRES_ACTIVE_STEPS.")
        if name == "eval_worker":
            sp.add_argument("--dp-rank", type=int, required=True)
            sp.add_argument("--dp-world", type=int, required=True)

    sb = sub.add_parser("bench")
    sb.add_argument("--checkpoint", required=True)
    sb.add_argument("--out-json", required=True)
    sb.add_argument("--tag", default="")
    sb.add_argument("--cap-gib", type=float, default=24.0)
    sb.add_argument("--cache-type", default="naive", choices=["naive", "radix"])
    sb.add_argument("--max-new-tokens", type=int, default=32768)
    sb.add_argument("--temperature", type=float, default=0.6)
    sb.add_argument("--top-p", type=float, default=0.95)
    sb.add_argument("--top-k", type=int, default=20)
    sb.add_argument("--seed", type=int, default=42)
    sb.add_argument("--limit", type=int, default=500)
    sb.add_argument("--max-running-req", type=int, default=256)
    sb.add_argument("--active-steps", type=int, default=0, help="Override loop depth L via LOOPRES_ACTIVE_STEPS.")

    shf = sub.add_parser("parity_hf")
    shf.add_argument("--checkpoint", required=True)
    shf.add_argument("--ref-pt", required=True)
    shf.add_argument("--n-prompts", type=int, default=6)
    shf.add_argument("--reply-len", type=int, default=64)
    shf.add_argument("--active-steps", type=int, default=0, help="Override loop depth L via LOOPRES_ACTIVE_STEPS.")

    smg = sub.add_parser("parity_minisgl")
    smg.add_argument("--checkpoint", required=True)
    smg.add_argument("--ref-pt", required=True)
    smg.add_argument("--out-json", required=True)
    smg.add_argument("--cache-type", default="naive", choices=["naive", "radix"])
    smg.add_argument("--reply-len", type=int, default=64)
    smg.add_argument("--active-steps", type=int, default=0, help="Override loop depth L via LOOPRES_ACTIVE_STEPS.")

    args = p.parse_args()
    if getattr(args, "active_steps", 0) and args.active_steps > 0:
        os.environ["LOOPRES_ACTIVE_STEPS"] = str(args.active_steps)
    {
        "eval": cmd_eval,
        "eval_worker": cmd_eval_worker,
        "bench": cmd_bench,
        "parity_hf": cmd_parity_hf,
        "parity_minisgl": cmd_parity_minisgl,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
