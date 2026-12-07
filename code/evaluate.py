"""Replay paired sampling and verification policies at matched compute caps."""

import argparse
import json
import math
import platform
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

from common import DEFAULT_POOL, DEFAULT_SCORES, ROOT, read_gzip_json, sha256, write_csv

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

# Charge each model token its nominal parameter count in millions.
GENERATOR_COST = 8000
VERIFIER_COST = 1540
SEED = 2026
BOOTSTRAP_DRAWS = 5000


@dataclass(frozen=True)
class Candidate:
    source_index: int
    answer: str | None
    gen_tokens: int
    verifier_tokens: int
    margin: float | None


def combine_candidates(problem: dict, scores: list) -> list[Candidate]:
    candidates = []
    for sample, score in zip(problem["samples"], scores, strict=True):
        if (sample["answer"] is None) != (score is None):
            raise ValueError(f"Score and answer disagree for problem {problem['id']}.")
        tokens = 0 if score is None else score["tokens"]
        margin = None if score is None else score["margin"]
        if sample["gen_tokens"] < 1 or (score is not None and (tokens < 1 or not math.isfinite(margin))):
            raise ValueError(f"Invalid token count or score for problem {problem['id']}.")
        candidates.append(Candidate(
            sample["source_index"], sample["answer"], sample["gen_tokens"], tokens, margin
        ))
    return candidates


def majority_vote(candidates: list[Candidate]) -> str | None:
    votes = Counter(candidate.answer for candidate in candidates if candidate.answer is not None)
    winners = votes.most_common(1)
    return winners[0][0] if winners else None


def verifier_choice(candidates: list[Candidate]) -> Candidate | None:
    scored = (candidate for candidate in candidates if candidate.margin is not None)
    return max(scored, key=lambda candidate: candidate.margin, default=None)


def weighted_vote(candidates: list[Candidate]) -> str | None:
    votes = {}
    for candidate in candidates:
        if candidate.margin is None:
            continue
        tail = math.exp(-abs(candidate.margin))
        weight = (1 if candidate.margin >= 0 else tail) / (1 + tail)
        votes[candidate.answer] = votes.get(candidate.answer, 0.0) + weight
    return max(votes, key=votes.get, default=None)


def replay(
    pool: dict, scores: dict, budgets: list[int], repeats: int, seed: int, verifier_cost: int
) -> dict[int, list[dict]]:
    trials = {budget: [] for budget in budgets}
    for problem in pool["problems"]:
        reference = problem["reference"]
        candidates = combine_candidates(problem, scores[str(problem["id"])])
        rng = np.random.default_rng([seed, problem["id"]])
        for repeat in range(repeats):
            ordered = [candidates[idx] for idx in rng.permutation(len(candidates))]
            gen = list(accumulate((item.gen_tokens for item in ordered), initial=0))
            verifier = list(accumulate((item.verifier_tokens for item in ordered), initial=0))
            checked_work = [
                GENERATOR_COST * g + verifier_cost * v for g, v in zip(gen, verifier, strict=True)
            ]
            for budget in budgets:
                baseline_n = bisect_right(gen, budget) - 1
                checked_n = bisect_right(checked_work, budget * GENERATOR_COST) - 1
                baseline_pool = ordered[:baseline_n]
                checked_pool = ordered[:checked_n]
                baseline = majority_vote(baseline_pool)
                same_prefix = majority_vote(checked_pool)
                checked = verifier_choice(checked_pool)
                checker_answer = checked.answer if checked else None
                weighted_answer = weighted_vote(checked_pool)
                trials[budget].append({
                    "budget_tokens": budget,
                    "problem_id": problem["id"],
                    "repeat": repeat,
                    "reference": reference,
                    "baseline_samples": baseline_n,
                    "checked_samples": checked_n,
                    "baseline_gen_tokens": gen[baseline_n],
                    "checked_gen_tokens": gen[checked_n],
                    "verifier_input_tokens": verifier[checked_n],
                    "baseline_answer": baseline,
                    "checker_answer": checker_answer,
                    "same_prefix_vote_answer": same_prefix,
                    "weighted_vote_answer": weighted_answer,
                    "checker_source_index": checked.source_index if checked else None,
                    "baseline_correct": int(baseline == reference),
                    "checker_correct": int(checker_answer == reference),
                    "same_prefix_vote_correct": int(same_prefix == reference),
                    "weighted_vote_correct": int(weighted_answer == reference),
                    "baseline_oracle": int(any(item.answer == reference for item in baseline_pool)),
                    "checked_oracle": int(any(item.answer == reference for item in checked_pool)),
                    "baseline_pool_exhausted": int(baseline_n == len(ordered)),
                    "checked_pool_exhausted": int(checked_n == len(ordered)),
                })
    return trials


def summarize(trials: dict[int, list[dict]], repeats: int, seed: int, verifier_cost: int) -> list[dict]:
    problem_count = len(next(iter(trials.values()))) // repeats
    bootstrap_rng = np.random.default_rng(seed + 1)
    bootstrap_ids = bootstrap_rng.integers(problem_count, size=(BOOTSTRAP_DRAWS, problem_count))
    summary = []
    for budget, rows in trials.items():
        rates = {
            name: mean(row[metric] for row in rows)
            for name, metric in {
                "baseline_accuracy": "baseline_correct",
                "checker_accuracy": "checker_correct",
                "same_prefix_vote_accuracy": "same_prefix_vote_correct",
                "weighted_vote_accuracy": "weighted_vote_correct",
                "baseline_coverage": "baseline_oracle",
                "checker_coverage": "checked_oracle",
                "baseline_mean_samples": "baseline_samples",
                "checker_mean_samples": "checked_samples",
                "baseline_pool_exhaustion": "baseline_pool_exhausted",
                "checker_pool_exhaustion": "checked_pool_exhausted",
            }.items()
        }
        differences = np.array([row["checker_correct"] - row["baseline_correct"] for row in rows])
        by_problem = differences.reshape(problem_count, repeats).mean(axis=1)
        lower, upper = np.quantile(by_problem[bootstrap_ids].mean(axis=1), [0.025, 0.975])
        summary.append({
            "budget_tokens": budget,
            "problems": problem_count,
            "repeats": repeats,
            **rates,
            "checker_minus_baseline": float(by_problem.mean()),
            "delta_ci_low": float(lower),
            "delta_ci_high": float(upper),
            "baseline_mean_work_tokens": mean(row["baseline_gen_tokens"] for row in rows),
            "checker_mean_work_tokens": mean(
                row["checked_gen_tokens"] + row["verifier_input_tokens"] * verifier_cost / GENERATOR_COST
                for row in rows
            ),
        })
    return summary


def plot_results(summary: list[dict], output: Path) -> None:
    budgets = [row["budget_tokens"] for row in summary]
    fig, (accuracy, effect) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for metric, label, color, marker in [
        ("baseline_accuracy", "Plurality vote", "#225a9b", "o"),
        ("checker_accuracy", "Qwen best-of-N", "#ac4525", "s"),
        ("same_prefix_vote_accuracy", "Vote on checked prefix", "#667586", "^"),
    ]:
        accuracy.plot(budgets, [row[metric] for row in summary], label=label, color=color, marker=marker)
    accuracy.set_title("Selected-answer accuracy", loc="left", fontweight="bold")
    accuracy.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    accuracy.legend(frameon=False, loc="lower right")

    delta = np.array([row["checker_minus_baseline"] for row in summary]) * 100
    limits = np.array([[row["delta_ci_low"], row["delta_ci_high"]] for row in summary]).T * 100
    effect.axhline(0, color="#667586", linewidth=1, linestyle="--")
    effect.plot(budgets, delta, color="#ac4525", marker="s", label="Paired difference")
    effect.fill_between(budgets, limits[0], limits[1], color="#ac4525", alpha=0.15, label="95% bootstrap CI")
    effect.set_title("Qwen accuracy minus plurality vote", loc="left", fontweight="bold")
    effect.set_ylabel("Percentage points")
    effect.legend(frameon=False)

    for axis in (accuracy, effect):
        axis.set_xscale("log", base=2)
        axis.set_xticks(budgets, labels=[f"{budget:,}" for budget in budgets])
        axis.set_xlabel("Compute cap in Llama decode-token equivalents")
        axis.grid(axis="y", linewidth=0.6, alpha=0.3)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced")
    parser.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--verifier-cost", type=int, default=VERIFIER_COST)
    args = parser.parse_args()
    if min(*args.budgets, args.repeats, args.verifier_cost) < 1 or args.seed < 0:
        parser.error("budgets, repeats, and verifier cost must be positive and the seed nonnegative")

    pool = read_gzip_json(args.pool)
    score_file = read_gzip_json(args.scores)
    pool_hash = sha256(args.pool)
    if pool_hash != score_file["pool_sha256"]:
        parser.error("the verifier score file was generated for a different replay pool")
    budgets = sorted(set(args.budgets))
    trials = replay(pool, score_file["scores"], budgets, args.repeats, args.seed, args.verifier_cost)
    summary = summarize(trials, args.repeats, args.seed, args.verifier_cost)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "outcomes.csv", [row for rows in trials.values() for row in rows])
    plot_results(summary, args.output / "comparison.png")
    run = {
        "source_sha256": pool["source_sha256"],
        "pool_sha256": pool_hash,
        "pool_seed": pool["pool_seed"],
        "pool_size": pool["pool_size"],
        "scores_sha256": sha256(args.scores),
        "verifier": {key: value for key, value in score_file.items() if key not in {"scores", "pool_sha256"}},
        "budgets": budgets,
        "generator_cost_per_token": GENERATOR_COST,
        "verifier_cost_per_token": args.verifier_cost,
        "repeats": args.repeats,
        "replay_seed": args.seed,
        "bootstrap_seed": args.seed + 1,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(
            f"{row['budget_tokens']:>4} tokens   majority {row['baseline_accuracy']:.2%}   "
            f"checker {row['checker_accuracy']:.2%}   "
            f"difference {100 * row['checker_minus_baseline']:+.2f} pp"
        )
    print(f"Wrote results to {args.output}")


if __name__ == "__main__":
    main()
