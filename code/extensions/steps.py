"""Compare final-answer and step-level checks on human-rated MATH solutions."""

import argparse
import json
import random
from pathlib import Path
from statistics import mean

from common import read_gzip_json, sha256, write_csv, write_gzip_json

ROOT = Path(__file__).resolve().parent
COHORT = ROOT / "data" / "prm800k_cohort.json.gz"
SCORES = ROOT / "data" / "prm800k_scores.json.gz"
SOURCE_REVISION = "7ecc794703b2877f63226f2477a49b34f9b25163"
SOURCE_SHA = "6b172efa884ac8341a946dd82e06947c135b7254109fb3f7aa907c715d98aaad"
STEP_SYSTEM = "You grade individual steps of mathematical reasoning."
STEP_PROMPT = (
    "Problem:\n{question}\n\nReasoning so far:\n{solution}\n\n"
    "Is the last step mathematically valid given the problem and earlier steps? "
    "A correct restatement is valid. Answer with exactly Yes or No."
)


def annotated_cohort(source: Path, per_class: int) -> dict:
    if sha256(source) != SOURCE_SHA:
        raise ValueError("Expected the pinned PRM800K phase2_test.jsonl release")
    candidates = {False: [], True: []}
    with source.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            question = row["question"]
            label = row["label"]
            answer = question["pre_generated_answer"]
            if row["is_quality_control_question"] or row["is_initial_screening_question"] or not answer:
                continue
            if answer.strip() != question["ground_truth_answer"].strip():
                continue

            chain = question["pre_generated_steps"]
            ratings = []
            for step, annotation in zip(chain, label["steps"]):
                matched = next(
                    (choice for choice in (annotation["completions"] or [])
                     if choice["text"].strip() == step.strip() and not choice.get("flagged")),
                    None,
                )
                if matched is None or matched["rating"] not in {-1, 0, 1}:
                    break
                ratings.append(matched["rating"])
                if matched["rating"] == -1:
                    break
            error = ratings.index(-1) if -1 in ratings else None
            fully_graded = len(ratings) == len(chain) and 1 in ratings and label["finish_reason"] == "solution"
            if error is not None or fully_graded:
                candidates[error is not None].append({
                    "id": index,
                    "question": question["problem"],
                    "final_answer": answer,
                    "steps": chain,
                    "ratings": ratings,
                    "first_error": error,
                })

    rng = random.Random(28)
    used_questions = set()
    examples = []
    for invalid in (True, False):
        group = candidates[invalid]
        rng.shuffle(group)
        picked = 0
        for row in group:
            if row["question"] in used_questions:
                continue
            examples.append(row)
            used_questions.add(row["question"])
            picked += 1
            if picked == per_class:
                break
        if picked < per_class:
            raise ValueError(f"Only {picked} distinct eligible questions with invalid={invalid}")
    return {
        "source": f"https://github.com/openai/prm800k/tree/{SOURCE_REVISION}",
        "source_sha256": SOURCE_SHA,
        "per_class": per_class,
        "seed": 28,
        "problems": sorted(examples, key=lambda row: row["id"]),
    }


def score_cohort(cohort: dict, device: str, batch_size: int, local_only: bool) -> dict:
    from score import score_pool

    full = {"problems": []}
    prefixes = {"problems": []}
    for row in cohort["problems"]:
        steps = [f"Step {i}. {step}" for i, step in enumerate(row["steps"], 1)]
        shared = {"id": row["id"], "question": row["question"]}
        full["problems"].append({
            **shared, "samples": [{"text": "\n".join(steps), "answer": row["final_answer"]}]
        })
        prefixes["problems"].append({
            **shared, "samples": [
                {"text": "\n".join(steps[:length]), "answer": row["final_answer"]}
                for length in range(1, len(steps) + 1)
            ]
        })
    return {
        "whole_solution": score_pool(full, device, batch_size, local_only),
        "step": score_pool(prefixes, device, batch_size, local_only, STEP_SYSTEM, STEP_PROMPT),
    }


def evaluate(cohort: dict, scores: dict) -> tuple[list[dict], list[dict]]:
    rows = []
    for row in cohort["problems"]:
        problem_id = str(row["id"])
        whole_scores = scores["whole_solution"]["scores"][problem_id]
        steps = scores["step"]["scores"][problem_id]
        if len(whole_scores) != 1 or len(steps) != len(row["steps"]) or not steps:
            raise ValueError(f"Verifier score counts do not match the solution for problem {problem_id}.")
        whole = whole_scores[0]
        margin = min(step["margin"] for step in steps)
        bad = [i for i, step in enumerate(steps) if step["margin"] < 0]
        rows.append({
            "source_line_index": row["id"],
            "steps": len(steps),
            "human_first_error": row["first_error"],
            "first_flagged_step": bad[0] if bad else None,
            "lowest_scored_step": min(range(len(steps)), key=lambda i: steps[i]["margin"]),
            "whole_margin": whole["margin"],
            "min_step_margin": margin,
            "whole_tokens": whole["tokens"],
            "step_tokens": sum(step["tokens"] for step in steps),
        })
    positive = [row for row in rows if row["human_first_error"] is not None]
    negative = [row for row in rows if row["human_first_error"] is None]
    summary = []
    for method, metric, cost in (("final_answer", None, None),
                                 ("whole_solution", "whole_margin", "whole_tokens"),
                                 ("step", "min_step_margin", "step_tokens")):
        recall = mean(metric is not None and row[metric] < 0 for row in positive)
        specificity = mean(metric is None or row[metric] >= 0 for row in negative)
        auc = mean(
            (1.0 if p[metric] < n[metric] else 0.5 if p[metric] == n[metric] else 0.0)
            for p in positive for n in negative
        ) if metric is not None else 0.5
        summary.append({
            "method": method,
            "n_invalid": len(positive),
            "n_valid": len(negative),
            "error_recall": recall,
            "valid_specificity": specificity,
            "balanced_accuracy": (recall + specificity) / 2,
            "error_ranking_auc": auc,
            "first_error_exact": mean(r["first_flagged_step"] == r["human_first_error"] for r in positive)
            if method == "step" else None,
            "mean_verifier_input_tokens": mean(r[cost] for r in rows) if cost else 0,
        })
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Build the cohort from PRM800K phase2_test.jsonl")
    parser.add_argument("--per-class", type=int, default=48)
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--scores", type=Path, default=SCORES)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "steps")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if min(args.per_class, args.batch_size) < 1:
        parser.error("per-class and batch-size must be positive")
    if args.source is not None:
        write_gzip_json(args.cohort, annotated_cohort(args.source, args.per_class))
    cohort = read_gzip_json(args.cohort)
    cohort_hash = sha256(args.cohort)
    if args.score:
        from score import select_device

        scored = score_cohort(cohort, select_device(args.device), args.batch_size, args.local_files_only)
        write_gzip_json(args.scores, {"cohort_sha256": cohort_hash, **scored})
    scores = read_gzip_json(args.scores)
    if cohort_hash != scores["cohort_sha256"]:
        parser.error("the saved scores belong to a different cohort")
    summary, outcomes = evaluate(cohort, scores)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "outcomes.csv", outcomes)
    for row in summary:
        print(f"{row['method']}: recall {row['error_recall']:.2%}, specificity {row['valid_specificity']:.2%}")


if __name__ == "__main__":
    main()
