"""Prepare `data/benchmarks` JSONL files for `scripts.eval_official_minisgl`.

    python -m scripts.prepare_benchmarks --output data/benchmarks

Downloads the 5 official math benchmarks (`AIME25`, `AIME26`, `AMC23`, `OlympiadBench`, `MATH-500`) with normalized
`problem` and `answer` columns, and optionally `GPQA-Diamond` (skipped cleanly with a note if the gated HF repo
`Idavidrein/gpqa` is not accessible under `HF_TOKEN`). Pass `--with-evalplus` to also download HumanEval+ / MBPP+
and build the Apptainer EvalPlus sandbox.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from datasets import load_dataset

# (dataset_id, revision_or_None, split)
BENCHMARKS: dict[str, tuple[str, str | None, str]] = {
    "AIME25": ("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b", "test"),
    "AIME26": ("math-ai/aime26", "79037aebdb6580008fb960d17cb21fd3099083e3", "test"),
    "AMC23": ("math-ai/amc23", "80815d37005feb82cd7f8fbc6901d5d3eff43057", "test"),
    "OlympiadBench": ("realtreetune/olympiadbench", None, "test"),
    "MATH-500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test"),
}

EVALPLUS = {
    "HumanEvalPlus-v0.1.10.jsonl":
        "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
    "MbppPlus-v0.2.0.jsonl":
        "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
}
IMAGE = "docker://ganler/evalplus:v0.3.1"


def _json_safe(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        elif isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) or x is None for x in v):
            out[k] = v
        elif isinstance(v, dict):
            out[k] = _json_safe(v)
    return out


def _normalize_math_row(row: dict[str, Any]) -> dict[str, Any]:
    item = _json_safe(dict(row))
    if not item.get("problem") and item.get("question"):
        item["problem"] = str(item["question"])
    ans = item.get("answer", item.get("final_answer"))
    if isinstance(ans, list):
        item["answer"] = str(ans[0]) if ans else ""
    elif ans is not None:
        item["answer"] = str(ans)
    return item


def _prepare_gpqa_diamond(output_dir: Path) -> None:
    try:
        rows = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    except Exception as exc:
        print(
            f"[NOTE] Skipping optional GPQA-Diamond (`Idavidrein/gpqa` is gated on HuggingFace; "
            f"accept dataset terms and set HF_TOKEN to include it: {type(exc).__name__}).",
            flush=True,
        )
        return
    path = output_dir / "GPQA-Diamond.jsonl"
    letters = ["A", "B", "C", "D"]
    with path.open("w", encoding="utf-8") as file:
        for idx, row in enumerate(rows):
            correct = str(row["Correct Answer"]).strip()
            choices = [
                correct,
                str(row["Incorrect Answer 1"]).strip(),
                str(row["Incorrect Answer 2"]).strip(),
                str(row["Incorrect Answer 3"]).strip(),
            ]
            rng = random.Random(42 + idx)
            order = [0, 1, 2, 3]
            rng.shuffle(order)
            shuffled = [choices[i] for i in order]
            gold_letter = letters[order.index(0)]
            rec = {
                "id": str(row.get("Record ID", f"gpqa_diamond_{idx}")),
                "question": str(row["Question"]).strip(),
                "choices": shuffled,
                "answer": gold_letter,
            }
            file.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} problems", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--skip-gpqa", action="store_true", help="Skip optional GPQA-Diamond download.")
    parser.add_argument(
        "--with-evalplus",
        action="store_true",
        help="Also download HumanEval+ / MBPP+ and build the Apptainer EvalPlus image.",
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    for name, (dataset, revision, split) in BENCHMARKS.items():
        rows = load_dataset(dataset, split=split, revision=revision)
        path = args.output / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(_normalize_math_row(row), ensure_ascii=False) + "\n")
        print(f"{path}: {len(rows)} problems", flush=True)

    if not args.skip_gpqa:
        _prepare_gpqa_diamond(args.output)

    if args.with_evalplus:
        for name, url in EVALPLUS.items():
            path = args.output / name
            if not path.exists():
                with urllib.request.urlopen(url) as response:
                    path.write_bytes(gzip.decompress(response.read()))
            print(f"{path}: {sum(1 for _ in path.open(encoding='utf-8'))} problems", flush=True)
        sandbox = args.output / "evalplus-v0.3.1"
        if not sandbox.exists():
            subprocess.run(["apptainer", "build", "--sandbox", str(sandbox), IMAGE], check=True)
        print(f"{sandbox}: the EvalPlus image", flush=True)


if __name__ == "__main__":
    main()
