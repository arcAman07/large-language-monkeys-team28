"""Score candidate solutions with a zero-shot Qwen verifier."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DEFAULT_POOL, DEFAULT_SCORES, read_gzip_json, sha256, write_gzip_json

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SYSTEM = "You verify solutions to grade-school math problems."
PROMPT = (
    "Problem:\n{question}\n\nCandidate solution:\n{solution}\n\n"
    "Does the solution correctly solve the problem, including its arithmetic and "
    "interpretation of the question? Answer with exactly Yes or No."
)


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def score_pool(
    pool: dict, device: str, batch_size: int, local_files_only: bool,
    system: str = SYSTEM, prompt: str = PROMPT,
) -> dict:
    use_bfloat16 = device == "mps" or (device == "cuda" and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if use_bfloat16 else torch.float32
    model_args = {"revision": REVISION, "local_files_only": local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="right", **model_args)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=dtype, use_safetensors=True, attn_implementation="eager", **model_args
    ).to(device).eval()
    [yes_id] = tokenizer.encode("Yes", add_special_tokens=False)
    [no_id] = tokenizer.encode("No", add_special_tokens=False)

    scores = {}
    keys = []
    prompts = []
    for problem in pool["problems"]:
        problem_id = str(problem["id"])
        scores[problem_id] = [None] * len(problem["samples"])
        for slot, candidate in enumerate(problem["samples"]):
            if candidate["answer"] is None:
                continue
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt.format(
                    question=problem["question"], solution=candidate["text"]
                )},
            ]
            keys.append((problem_id, slot))
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ))

    inputs = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    ordered = sorted(range(len(inputs)), key=lambda idx: len(inputs[idx]))
    started = perf_counter()
    print(f"Scoring {len(ordered)} candidates on {device} ({dtype})", flush=True)
    with torch.inference_mode():
        label_weights = model.get_output_embeddings().weight[[yes_id, no_id]]
        for start in range(0, len(ordered), batch_size):
            indices = ordered[start:start + batch_size]
            batch = tokenizer(
                [prompts[idx] for idx in indices],
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            ).to(device)
            hidden = model.model(**batch, use_cache=False).last_hidden_state
            last_token = batch.attention_mask.sum(dim=1) - 1
            rows = torch.arange(len(indices), device=device)
            logits = torch.nn.functional.linear(hidden[rows, last_token], label_weights).float()
            margins = (logits[:, 0] - logits[:, 1]).cpu().tolist()
            for idx, margin in zip(indices, margins, strict=True):
                if not math.isfinite(margin):
                    raise ValueError(f"Verifier returned a non-finite margin for {keys[idx]}.")
                problem_id, slot = keys[idx]
                scores[problem_id][slot] = {"tokens": len(inputs[idx]), "margin": margin}
            done = start + len(indices)
            if (start // batch_size + 1) % 20 == 0 or done == len(ordered):
                print(f"{done}/{len(ordered)} candidates in {perf_counter() - started:.1f}s", flush=True)

    return {
        "model": MODEL,
        "revision": REVISION,
        "system": system,
        "prompt": prompt,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": device,
        "dtype": str(dtype),
        "batch_size": batch_size,
        "scores": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    pool = read_gzip_json(args.pool)
    pool_hash = sha256(args.pool)
    scored = score_pool(pool, select_device(args.device), args.batch_size, args.local_files_only)
    write_gzip_json(args.output, {"pool_sha256": pool_hash, **scored})
    print(f"Wrote verifier scores to {args.output}")


if __name__ == "__main__":
    main()
