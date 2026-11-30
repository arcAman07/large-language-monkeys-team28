"""Score released math answers with the paper's original ArmoRM checkpoint on CUDA."""

import argparse
from pathlib import Path
import random

import numpy as np
import pyarrow.parquet as parquet
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from paper.answers import extract_answer
from paper.selection import answer_groups

MODEL = "RLHFlow/ArmoRM-Llama3-8B-v0.1"
REVISION = "d88a0d92e2f816926aa4d09a60fce160313986fb"


def score(source: Path, output: Path, count: int, batch_size: int, limit: int | None) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("The pinned ArmoRM implementation requires CUDA")
    task = source.stem.split("_", 1)[0]
    if task not in {"GSM8K", "MATH"}:
        raise ValueError("The original reward-model comparison uses GSM8K and MATH")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="right")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=True, use_safetensors=True,
        device_map={"": "cuda"}, torch_dtype=torch.bfloat16,
    ).eval()
    if model.config.pad_token_id is not None:
        tokenizer.pad_token_id = model.config.pad_token_id
    elif tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    elif batch_size > 1:
        raise ValueError("The checkpoint has no padding token. Use --batch-size 1.")

    rng = random.Random(28)
    ids, groups, labels, rewards, indices = [], [], [], [], []
    file = parquet.ParquetFile(source)
    row_count = file.metadata.num_rows
    positions = set(rng.sample(range(row_count), min(limit, row_count))) if limit is not None else set(range(row_count))
    for index, record in enumerate(
        row for batch in file.iter_batches(batch_size=1, columns=["orig_dset_idx", "question", "samples", "is_corrects"])
        for row in batch.to_pylist()
    ):
        if index not in positions:
            continue
        idx = record["orig_dset_idx"]
        local_rng = random.Random(f"28:{idx}")
        slots = sorted(local_rng.sample(range(len(record["samples"])), count))
        solutions = [record["samples"][slot] for slot in slots]
        answers = [extract_answer(task, completion) for completion in solutions]
        values = np.zeros(count, dtype=np.float32)
        eligible = [i for i, answer in enumerate(answers) if answer is not None]
        with torch.inference_mode():
            for start in range(0, len(eligible), batch_size):
                batch_indices = eligible[start:start + batch_size]
                texts = [
                    tokenizer.apply_chat_template([
                        {"role": "user", "content": record["question"]},
                        {"role": "assistant", "content": solutions[i]},
                    ], tokenize=False)
                    for i in batch_indices
                ]
                tokens = tokenizer(texts, add_special_tokens=False, padding=len(texts) > 1, return_tensors="pt").to("cuda")
                result = model(**tokens, use_cache=False).score.float().reshape(-1).cpu().numpy()
                if not np.isfinite(result).all():
                    raise ValueError(f"ArmoRM returned a nonfinite score on problem {idx}")
                values[batch_indices] = result
        ids.append(idx)
        groups.append(answer_groups(answers))
        labels.append([record["is_corrects"][i] for i in slots])
        rewards.append(values)
        indices.append(slots)
        print(f"Scored {len(ids)}/{len(positions)} problems", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, ids=ids, groups=groups, correct=labels, reward=rewards, source_indices=indices,
                            model=MODEL, revision=REVISION)
    temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Optional number of sampled questions")
    args = parser.parse_args()
    if not 1 <= args.samples <= 10_000 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("samples must be 1–10000, and limit and batch-size must be positive")
    score(args.source, args.output, args.samples, args.batch_size, args.limit)


if __name__ == "__main__":
    main()
