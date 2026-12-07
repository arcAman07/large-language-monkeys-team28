"""Generate fresh math completions with paper prompts or a hosted allocation pilot."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import shlex
from statistics import mean
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from common import sha256, write_csv
from paper.answers import boxed, extract_answer, normalize_math

OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
OPENAI = "https://api.openai.com/v1/chat/completions"
HOSTED_ENDPOINTS = {"openrouter": OPENROUTER, "openai": OPENAI}
HOSTED_SYSTEM = "Solve the last problem using the same answer format shown in the examples."


def hosted_key(backend: str, path: Path | None) -> str:
    variable = {"openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY"}[backend]
    if path is None:
        key = os.environ.get(variable)
        if key:
            return key
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                name, equal, value = line.strip().removeprefix("export ").partition("=")
                if equal and name.strip() == variable:
                    values = shlex.split(value, comments=True)
                    if values:
                        return values[0]
    raise ValueError(f"Supply {variable} in the environment or a private --credentials-file.")


def generate(job: dict, model: str, endpoint: str, key: str | None, prices: dict) -> dict:
    task = job["task"]
    data = {
        "model": model,
        "temperature": 0.6,
        "top_p": 1.0,
        "max_tokens": job["max_tokens"],
        "seed": job["seed"],
        "stop": ["\nQuestion:", "\nQ:"] if task == "GSM8K" else ["\nProblem:"],
    }
    headers = {"Content-Type": "application/json"}
    if key is None:
        data["prompt"] = job["prompt"]
    else:
        headers["Authorization"] = f"Bearer {key}"
        data["messages"] = [
            {"role": "system", "content": HOSTED_SYSTEM},
            {"role": "user", "content": job["prompt"]},
        ]
        if endpoint == OPENROUTER:
            data["provider"] = {"max_price": prices, "sort": "price"}
            data["usage"] = {"include": True}
        else:
            data["max_completion_tokens"] = data.pop("max_tokens")
    trace = {field: value for field, value in job.items() if field != "prompt"}
    try:
        request = Request(endpoint, data=json.dumps(data).encode(), headers=headers, method="POST")
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
        choice = result["choices"][0]
        completion = (choice["text"] if key is None else choice["message"]["content"]) or ""
        usage = result["usage"]
        cost = usage.get("cost")
        if endpoint == OPENAI:
            cost = (usage["prompt_tokens"] * prices["prompt"] + usage["completion_tokens"] * prices["completion"]) / 1e6
        answer = extract_answer(task, completion)
        return {
            **trace,
            "answer": answer,
            "correct": answer is not None and answer == job["reference"],
            "completion": completion,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "cost_usd": cost,
            "provider": result.get("provider"),
            "error": None,
        }
    except HTTPError as exc:
        return {**trace, "error": f"HTTP {exc.code}"}
    except (URLError, TimeoutError, KeyError, IndexError, ValueError):
        return {**trace, "error": "unavailable or incomplete model response"}


def jobs_for_config(source: Path, limit: int, allocations: list[int], tokens: int, seed: int) -> list[dict]:
    import pyarrow.parquet as parquet

    task = source.stem.split("_", 1)[0]
    if task not in {"GSM8K", "MATH"}:
        raise ValueError("Fresh answer grading requires a GSM8K or MATH prompt file")
    columns = ["orig_dset_idx", "prompt", "gt_answer"]
    rows = sorted(parquet.read_table(source, columns=columns).to_pylist(), key=lambda row: row["orig_dset_idx"])
    chosen = random.Random(seed).sample(rows, min(limit, len(rows)))
    jobs = []
    for row in chosen:
        problem_id = row["orig_dset_idx"]
        gold = row["gt_answer"]
        reference = extract_answer(task, gold) if task == "GSM8K" else normalize_math(boxed(gold) or "")
        if reference is None:
            raise ValueError(f"Unparseable reference for {task} problem {problem_id}")
        for count in allocations:
            for repeat in range(count):
                jobs.append({
                    "task": task,
                    "problem_id": problem_id,
                    "allocations": count,
                    "attempt": repeat,
                    "seed": seed + int(problem_id) * max(allocations) + repeat,
                    "reference": reference,
                    "prompt": row["prompt"],
                    "max_tokens": tokens // count,
                })
    return jobs


def summarize(records: list[dict], allocations: list[int]) -> list[dict]:
    slots = {(count, attempt) for count in allocations for attempt in range(count)}
    by_problem = defaultdict(dict)
    for row in records:
        problem_id = row["problem_id"]
        slot = (row["allocations"], row["attempt"])
        if slot not in slots or slot in by_problem[problem_id]:
            raise ValueError(f"Unexpected or duplicate attempt {slot} for problem {problem_id}.")
        by_problem[problem_id][slot] = row
    eligible = [
        attempts for attempts in by_problem.values()
        if attempts.keys() == slots and all(row["error"] is None for row in attempts.values())
    ]
    if not eligible:
        return []

    output = []
    for count in allocations:
        groups = [[attempts[count, attempt] for attempt in range(count)] for attempts in eligible]
        results = []
        for rows in groups:
            votes = Counter(row["answer"] for row in rows if row["answer"] is not None)
            choice = votes.most_common(1)[0][0] if votes else None
            results.append(choice is not None and choice == rows[0]["reference"])
        flattened = [row for rows in groups for row in rows]
        known_cost = all(row["cost_usd"] is not None for row in flattened)
        output.append({
            "attempts": count,
            "max_tokens_per_attempt": flattened[0]["max_tokens"],
            "problems": len(groups),
            "oracle_coverage": mean(any(row["correct"] for row in rows) for rows in groups),
            "majority_accuracy": mean(results),
            "unparseable_rate": mean(row["answer"] is None for row in flattened),
            "mean_completion_tokens": mean(sum(row["completion_tokens"] for row in rows) for rows in groups),
            "mean_prompt_tokens": mean(sum(row["prompt_tokens"] for row in rows) for rows in groups),
            "cost_usd": sum(row["cost_usd"] for row in flattened) if known_cost else None,
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Released math prompts from paper.prepare")
    parser.add_argument("--model", default="meta-llama/llama-3.1-8b-instruct")
    parser.add_argument("--backend", choices=("openrouter", "openai", "vllm"), default="vllm")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--credentials-file", type=Path, help="Private env file for the chosen hosted provider")
    parser.add_argument("--attempts", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--decode-tokens", type=int, default=384)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget-usd", type=float)
    parser.add_argument("--max-prompt-price", type=float, default=0.05)
    parser.add_argument("--max-completion-price", type=float, default=0.08)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", action="store_true", help="Summarize saved completions without calling a model")
    args = parser.parse_args()
    if min(*args.attempts, args.limit, args.workers, args.decode_tokens) < 1:
        parser.error("attempts, limit, workers, and decode-tokens must be positive")
    allocations = sorted(set(args.attempts))
    records_path = args.output / "completions.jsonl"
    manifest_path = args.output / "run.json"
    if args.replay:
        if not manifest_path.is_file() or not records_path.is_file():
            parser.error("Replay requires both run.json and completions.jsonl in the output directory.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        allocations = sorted(manifest["allocations"])
        with records_path.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream]
    else:
        if args.source is None:
            parser.error("--source is required for generation")
        if any(args.decode_tokens % count for count in allocations):
            parser.error("the decode allowance must be divisible by every attempt count")
        if records_path.exists():
            parser.error("this run already has a log; choose a new output folder or use --replay")
        jobs = jobs_for_config(args.source, args.limit, allocations, args.decode_tokens, args.seed)
        prices = {"prompt": args.max_prompt_price, "completion": args.max_completion_price}
        key = None
        endpoint = args.endpoint
        if args.backend in HOSTED_ENDPOINTS:
            if args.budget_usd is None or args.budget_usd <= 0 or min(prices.values()) < 0:
                parser.error("hosted generation requires a positive --budget-usd and nonnegative prices")
            planned = sum(
                (len(job["prompt"].encode()) + 256) * prices["prompt"] + job["max_tokens"] * prices["completion"]
                for job in jobs
            ) / 1e6
            if planned > args.budget_usd:
                parser.error(f"estimated spend of {planned:.4f} USD exceeds the requested cap")
            print(f"Planned {len(jobs)} hosted requests, conservative estimate {planned:.4f} USD", flush=True)
            endpoint = HOSTED_ENDPOINTS[args.backend]
            key = hosted_key(args.backend, args.credentials_file)

        manifest = {
            "backend": args.backend, "model": args.model, "source_sha256": sha256(args.source),
            "seed": args.seed, "limit": args.limit, "allocations": allocations,
            "decode_tokens": args.decode_tokens, "prompt_style": "chat" if key else "raw authors' prompts",
            "price_usd_per_million": prices if key else None,
            "cost_basis": {"openai": "token usage at standard list rates", "openrouter": "provider-reported cost"}.get(args.backend),
        }
        args.output.mkdir(parents=True, exist_ok=True)
        records = []
        with records_path.open("x", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=args.workers) as executor:
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            for start in range(0, len(jobs), args.workers):
                batch = jobs[start:start + args.workers]
                completed = list(executor.map(
                    lambda job: generate(job, args.model, endpoint, key, prices), batch,
                ))
                for row in completed:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                records.extend(completed)
                if all(row["error"] is not None for row in completed):
                    print(f"Stopped after a failed batch. See {records_path.name}.", flush=True)
                    break
    try:
        summary = summarize(records, allocations)
    except ValueError as error:
        parser.error(str(error))
    if not summary:
        parser.error("no complete problem comparisons; check the saved request log")
    write_csv(args.output / "summary.csv", summary)
    for row in summary:
        print(f"{row['attempts']} attempts: {row['majority_accuracy']:.2%} accuracy, "
              f"{row['oracle_coverage']:.2%} coverage on {row['problems']} problems")


if __name__ == "__main__":
    main()
