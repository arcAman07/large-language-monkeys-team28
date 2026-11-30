"""Prepare compact per-problem counts from the paper's public releases."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

import aiohttp
import fsspec
import pyarrow.parquet as parquet
from tokenizers import Tokenizer

from common import sha256, write_gzip_json

DATA_DIR = Path(__file__).resolve().parent / "data"
HF_REPO = "ScalingIntelligence/monkey_business"
HF_PARQUET_REVISION = "5acc07474317fe5280a2618d2b6652cdb740d101"
SWE_REVISION = "17594ed2335d2b105914e95b65d7a1a96e36f1c1"
SWE_SOURCE = f"https://raw.githubusercontent.com/ScalingIntelligence/swe-bench-lite-samples/{SWE_REVISION}/summary.json"
TOKENIZER_SHA = "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7"

LLAMA = ("Llama-3-8B-Instruct", "Llama-3-70B-Instruct")
OTHER = ("Llama-3-8B", "Gemma-2B", "Gemma-7B")
PYTHIA = tuple(f"Pythia-{size}" for size in ("70M", "160M", "410M", "1B", "1.4B", "2.8B", "6.9B", "12B"))
MODELS = {
    "GSM8K": LLAMA,
    "MATH": LLAMA + OTHER + PYTHIA,
    "CodeContests": LLAMA + OTHER,
    "MiniF2F-MATH": LLAMA,
}
CONFIGS = {f"{task}_{model}": (task, model) for task, models in MODELS.items() for model in models}
PROBLEM_COUNTS = {"GSM8K": 127, "MATH": 128, "CodeContests": 140, "MiniF2F-MATH": 130}
TOKEN_LIMIT = {"GSM8K": 512, "MATH": 512, "CodeContests": 1024, "MiniF2F-MATH": 200}
LLAMA_ARCHITECTURES = {
    "Llama-3-8B-Instruct": (8_000_000_000, 32, 4096),
    "Llama-3-70B-Instruct": (70_000_000_000, 80, 8192),
}
PAYLOAD_FILES = {
    name for name, (task, model) in CONFIGS.items() if task in {"GSM8K", "MATH"} and model in LLAMA
}


def release_url(config: str) -> str:
    return f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_PARQUET_REVISION}/{config}/test/0000.parquet"


def open_release(config: str):
    url = release_url(config)
    filesystem = fsspec.filesystem(
        "http", client_kwargs={"timeout": aiohttp.ClientTimeout(total=180)}
    )
    return url, filesystem.open(url, "rb", block_size=65536, cache_type="readahead")


def count_samples(labels: list[bool]) -> dict:
    return {
        "samples": len(labels),
        "correct": sum(labels),
        "first100_correct": sum(labels[:100]),
    }


def estimate_flops(
    prompt: str, completions: list[str], tokenizer: Tokenizer, task: str, model: str,
    problem_id: int, length_samples: int,
) -> dict:
    parameters, layers, width = LLAMA_ARCHITECTURES[model]
    rng = random.Random(f"flops:28:{task}:{model}:{problem_id}")
    sampled = rng.sample(completions, min(length_samples, len(completions)))
    lengths = [
        min(len(encoding.ids) + 1, TOKEN_LIMIT[task])
        for encoding in tokenizer.encode_batch(sampled, add_special_tokens=False)
    ]
    prompt_tokens = len(tokenizer.encode(prompt).ids)
    attention = 4 * layers * width
    prefill = 2 * parameters * prompt_tokens + attention * prompt_tokens * (prompt_tokens + 1) / 2
    decode = mean(
        2 * parameters * length + attention * (prompt_tokens * length + length * (length + 1) / 2)
        for length in lengths
    )
    return {
        "prompt_tokens": prompt_tokens,
        "mean_decode_tokens": mean(lengths),
        "cost_sample_count": len(lengths),
        "prefill_flops": prefill,
        "mean_decode_flops": decode,
    }


def prepare_release(
    config: str, tokenizer: Tokenizer | None, length_samples: int, math_cache: Path | None
) -> dict:
    task, model = CONFIGS[config]
    price = tokenizer is not None and model in LLAMA_ARCHITECTURES
    cache = math_cache is not None and config in PAYLOAD_FILES
    columns = ["orig_dset_idx", "is_corrects"]
    if price or cache:
        columns += ["prompt", "samples"]
    if cache:
        columns += ["question", "gt_answer"]
    url, stream = open_release(config)
    with stream:
        table = parquet.ParquetFile(stream).read(columns=columns)
    if table.num_rows != PROBLEM_COUNTS[task]:
        raise ValueError(f"Unexpected problem count in {config}: {table.num_rows}")

    problems = []
    for idx in range(table.num_rows):
        problem_id = table["orig_dset_idx"][idx].as_py()
        labels = table["is_corrects"][idx].as_py()
        if len(labels) != 10_000:
            raise ValueError(f"{config} problem {problem_id} has {len(labels)} labels")
        record = {"id": problem_id, **count_samples(labels)}
        if price:
            record.update(estimate_flops(
                table["prompt"][idx].as_py(), table["samples"][idx].as_py(),
                tokenizer, task, model, problem_id, length_samples,
            ))
        problems.append(record)
    if cache:
        math_cache.mkdir(parents=True, exist_ok=True)
        target = math_cache / f"{config}.parquet"
        temporary = target.with_suffix(".tmp")
        parquet.write_table(table, temporary, compression="zstd")
        temporary.replace(target)
    return {"task": task, "model": model, "source": url, "source_revision": HF_PARQUET_REVISION,
            "problems": problems}


def prepare_swe(path: Path | None) -> dict:
    if path is None:
        with urlopen(SWE_SOURCE, timeout=120) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    summary = json.loads(raw)
    problems = []
    for flaky, section in enumerate(("instances_without_flaky_tests", "instances_with_flaky_tests")):
        for problem, results in sorted(summary[section].items()):
            if any(not 0 <= int(slot) < 250 for slot in results):
                raise ValueError(f"Unexpected SWE-bench attempt index for {problem}")
            labels = [results.get(str(slot), {}).get("resolved", False) for slot in range(250)]
            problems.append({"id": problem, "flaky": bool(flaky), **count_samples(labels)})
    if len(problems) != 300 or sum(problem["flaky"] for problem in problems) != 34:
        raise ValueError("Expected 300 SWE-bench issues including 34 flaky ones")
    return {
        "task": "SWE-bench Lite",
        "model": "DeepSeek-Coder-V2-Instruct",
        "source": SWE_SOURCE,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "problems": problems,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    parser.add_argument("--configs", nargs="*", choices=sorted(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--swe-summary", type=Path, help="Read an already downloaded summary.json")
    parser.add_argument("--skip-swe", action="store_true")
    parser.add_argument("--llama-tokenizer", type=Path, help="Estimate Figure 4 FLOPs with the pinned tokenizer")
    parser.add_argument("--length-samples", type=int, default=128)
    parser.add_argument("--math-cache", type=Path, help="Cache math completion text for selection and generation")
    parser.add_argument("--refresh", action="store_true", help="Rebuild existing compact files")
    args = parser.parse_args()
    if args.length_samples < 1:
        parser.error("--length-samples must be positive")
    tokenizer = None
    if args.llama_tokenizer is not None:
        if sha256(args.llama_tokenizer) != TOKENIZER_SHA:
            parser.error("the Llama 3 tokenizer does not match the pinned SHA-256")
        tokenizer = Tokenizer.from_file(str(args.llama_tokenizer))
    if not args.skip_swe:
        path = args.output / "SWE-bench_Lite.json.gz"
        if args.refresh or not path.exists():
            write_gzip_json(path, prepare_swe(args.swe_summary))
            print(f"Prepared {path.name}", flush=True)
    for config in args.configs:
        path = args.output / f"{config}.json.gz"
        if args.refresh or not path.exists():
            write_gzip_json(path, prepare_release(config, tokenizer, args.length_samples, args.math_cache))
            print(f"Prepared {path.name}", flush=True)


if __name__ == "__main__":
    main()
