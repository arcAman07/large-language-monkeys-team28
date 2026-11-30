"""Build the compact replay pool from the paper authors' public GSM8K file."""

import argparse
import json
import random
from pathlib import Path

from tokenizers import Tokenizer

from common import DEFAULT_POOL, final_answer, sha256, write_gzip_json

SOURCE = "ScalingIntelligence/monkey_business/GSM8K_Llama-3-8B-Instruct.json"
SOURCE_SHA = "0e334c7010a2eb39ab0aaf38cdd196da0b6219a95fd69f82d35b8f51e46ed765"
TOKENIZER_SHA = "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7"
POOL_SEED = 28
POOL_SIZE = 32
MAX_NEW_TOKENS = 512


def prepare(source: Path, tokenizer_path: Path, pool_size: int, seed: int) -> dict:
    if sha256(source) != SOURCE_SHA:
        raise ValueError("The source file does not match the published GSM8K sample file.")
    if sha256(tokenizer_path) != TOKENIZER_SHA:
        raise ValueError("The tokenizer file does not match the pinned Llama 3 tokenizer.")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    with source.open(encoding="utf-8") as stream:
        items = json.load(stream)

    problems = []
    for row in sorted(items, key=lambda item: item["orig_dset_idx"]):
        problem_id = row["orig_dset_idx"]
        reference = final_answer(row["gt_answer"])
        if reference is None:
            raise ValueError(f"Missing reference answer for GSM8K problem {problem_id}.")
        rng = random.Random(f"{seed}:{problem_id}")
        indices = sorted(rng.sample(range(len(row["samples"])), pool_size))
        texts = [row["samples"][idx] for idx in indices]
        encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
        samples = []
        for idx, text, encoding in zip(indices, texts, encodings, strict=True):
            samples.append({
                "source_index": idx,
                "text": text,
                "answer": final_answer(text),
                "gen_tokens": min(len(encoding.ids) + 1, MAX_NEW_TOKENS),
                "paper_correct": row["is_corrects"][idx],
            })
        problems.append({
            "id": problem_id,
            "question": row["question"],
            "reference": reference,
            "samples": samples,
        })
    return {
        "source": SOURCE,
        "source_sha256": SOURCE_SHA,
        "tokenizer_sha256": TOKENIZER_SHA,
        "pool_seed": seed,
        "pool_size": pool_size,
        "problems": problems,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--pool-size", type=int, default=POOL_SIZE)
    parser.add_argument("--seed", type=int, default=POOL_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_POOL)
    args = parser.parse_args()
    if not 1 <= args.pool_size <= 10_000:
        parser.error("--pool-size must be between 1 and 10,000")
    pool = prepare(args.source, args.tokenizer, args.pool_size, args.seed)
    write_gzip_json(args.output, pool)
    print(f"Wrote {len(pool['problems'])} problems × {args.pool_size} samples to {args.output}")


if __name__ == "__main__":
    main()
