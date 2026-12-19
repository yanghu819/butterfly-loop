# minisgl

[mini-sglang](https://github.com/sgl-project/mini-sglang) (commit `9a91cfa`)
serving LoopRes and ButterflyRes checkpoints: paged KV cache, continuous
batching, overlap scheduling and CUDA graphs, on one GPU offline (`minisgl.llm.LLM`)
or behind an OpenAI-compatible HTTP server. MIT licensed ([LICENSE](LICENSE)).

Against upstream mini-sglang:

- `models/loop/` serves Official LoopRes (`attn_res`), ButterflyRes (`BC-8.2` /
  `BC-9.0`), and `CleanButterflyRes` (`BC-10`), under both `per_step` KV and
  Self-Live `share_last` (`1x` constant KV cache), with zero-shot elastic loop
  depth via `LOOPRES_ACTIVE_STEPS`. Static keys and controller biases fold once
  in `after_load()`. Stock Qwen3 checkpoints take the stock path.
- `SamplingParams.presence_penalty`, subtracted from the logit of every token a
  request has generated (`engine/sample.py`).
- Top-k sampling keeps each row's top k, then its head within top-p, in PyTorch
  and draws among them with FlashInfer's `sampling_from_probs` (avoiding
  FlashInfer top-k kernel hangs on degenerate distributions).
- Requests stop at any Qwen3 stop token (`eos_token_id`, `<|im_end|>`,
  `<|endoftext|>`), and optionally on detected suffix loops (`--repeat-check`).
- Admission reserves a decaying share of each request's remaining output
  (`new_token_ratio`); when KV headroom runs low, requests with the most output
  remaining are preempted and requeued.
- `LLM.score` returns every prompt position's prefill logits in float32.
- Both `--cache-type naive` (default) and `--cache-type radix` are supported
  (concurrent duplicate-prompt radix page-table remapping is fixed in
  `scheduler/cache.py`).
- Serving is one GPU per engine process (multi-GPU evaluation uses data-parallel
  workers in `scripts/eval_official_minisgl.py`).

## Environment

Install the repository dependencies from `requirements.txt` at the repository
root (`pip install -r requirements.txt`). Native C++20/CUDA kernels in
`minisgl/kernel/` compile on first use with `nvcc`.

## Usage

HF vs. Mini-SGLang numerical & CUDA-graph parity check:

```bash
python -m scripts.eval_official_minisgl parity_hf --checkpoint <CKPT_DIR> --ref-pt /tmp/parity_ref.pt
python -m scripts.eval_official_minisgl parity_minisgl --checkpoint <CKPT_DIR> --ref-pt /tmp/parity_ref.pt --out-json /tmp/parity_out.json
```

Offline Python generation:

```python
from minisgl.core import SamplingParams
from minisgl.llm import LLM

llm = LLM("<CKPT_DIR>")
outputs = llm.generate(prompt_ids, SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=32768))
llm.shutdown()
```

OpenAI-compatible HTTP server:

```bash
python -m minisgl --model-path <CKPT_DIR> --port 30080 --sampling '{"temperature": 0.6, "max_tokens": 32768}'
```
