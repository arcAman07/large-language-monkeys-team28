"""Test adaptive stopping, answer diversity, and the first-100 scaling forecast."""

import argparse
from math import floor
from pathlib import Path

import numpy as np

from common import write_csv
from paper.coverage import curve, fit_scaling, load_studies, log_grid, scaling_law
from paper.selection import GROUP_CACHE, plurality_pick

ROOT = Path(__file__).resolve().parent
CAP = 32
DIVERSITY_BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128)


def stop_at_agreement(answers: np.ndarray) -> int:
    """Inspect only answers seen so far and stop on strong agreement."""
    votes = {}
    for seen, answer in enumerate(answers, 1):
        if answer:
            votes[answer] = votes.get(answer, 0) + 1
        if seen < 4 or not votes:
            continue
        first, second = sorted([0, *votes.values()], reverse=True)[:2]
        if first - second >= 3 and 4 * first >= 3 * seen:
            return seen
    return len(answers)


def vote_success(answers: np.ndarray, correct: np.ndarray) -> float:
    winner = plurality_pick(answers)
    return float(winner is not None and correct[winner])


def adaptive_comparison(path: Path, repeats: int) -> tuple[dict, list[dict]]:
    with np.load(path, allow_pickle=False) as archive:
        ids, groups, correct = archive["ids"], archive["groups"], archive["correct"]
    budgets = [k for k in DIVERSITY_BUDGETS if k <= groups.shape[1]]
    cap = min(CAP, groups.shape[1])
    n_trials = len(ids) * repeats
    fixed_correct = np.zeros(cap)
    fixed_coverage = np.zeros(cap)
    diversity = np.zeros(len(budgets))
    counts, adaptive_correct, adaptive_coverage = [], [], []
    for i, problem in enumerate(ids):
        rng = np.random.default_rng([2026, int(problem)])
        for _ in range(repeats):
            order = rng.choice(groups.shape[1], size=max(cap, budgets[-1]), replace=False)
            answers = groups[i, order]
            labels = correct[i, order]
            n = stop_at_agreement(answers[:cap])
            counts.append(n)
            adaptive_correct.append(vote_success(answers[:n], labels[:n]))
            adaptive_coverage.append(labels[:n].any())
            fixed_coverage += np.logical_or.accumulate(labels[:cap])
            for k in range(1, cap + 1):
                fixed_correct[k - 1] += vote_success(answers[:k], labels[:k])
            for j, k in enumerate(budgets):
                subset = answers[:k]
                diversity[j] += np.unique(subset[subset != 0]).size

    # Choose a fixed randomized budget with the same expected count as the adaptive policy.
    # Its mixing probability is independent of the question and of correctness.
    mean_count = float(np.mean(counts))
    lower = floor(mean_count)
    fraction = mean_count - lower
    upper = min(lower + 1, cap)
    fixed_accuracy = ((1 - fraction) * fixed_correct[lower - 1] + fraction * fixed_correct[upper - 1]) / n_trials
    fixed_oracle = ((1 - fraction) * fixed_coverage[lower - 1] + fraction * fixed_coverage[upper - 1]) / n_trials
    early = np.array(counts) < cap
    summary = {
        "corpus": path.stem,
        "questions": len(ids),
        "repeats": repeats,
        "max_attempts": cap,
        "adaptive_mean_attempts": mean_count,
        "adaptive_accuracy": float(np.mean(adaptive_correct)),
        "adaptive_coverage": float(np.mean(adaptive_coverage)),
        "fixed_budget_low": lower,
        "fixed_budget_high": upper,
        "fixed_budget_high_probability": fraction,
        "matched_fixed_accuracy": float(fixed_accuracy),
        "matched_fixed_coverage": float(fixed_oracle),
        "full_cap_accuracy": float(fixed_correct[-1] / n_trials),
        "early_stop_rate": float(early.mean()),
        "early_stop_error_rate": float(1 - np.mean(np.array(adaptive_correct)[early])) if early.any() else None,
    }
    rows = [{"corpus": path.stem, "k": k, "mean_distinct_answers": float(diversity[j] / n_trials)}
            for j, k in enumerate(budgets)]
    return summary, rows


def forecast(data: Path) -> list[dict]:
    results = []
    for (task, model, split), problems in load_studies(data).items():
        cap = min(row["samples"] for row in problems)
        k_train = log_grid(100)
        observed = curve(problems, k_train, prefix_only=True)
        fit = fit_scaling(k_train, observed)
        for k in sorted({min(1000, cap), cap}):
            actual = curve(problems, np.array([k]))[0]
            predicted = scaling_law(np.array([k]), *fit)[0] if fit else None
            results.append({
                "task": task,
                "model": model,
                "split": split,
                "fit_prefix_size": 100,
                "prefix_pass_at_100": float(observed[-1]),
                "forecast_k": k,
                "forecast": float(predicted) if fit else None,
                "observed": float(actual),
                "forecast_error": float(predicted - actual) if fit else None,
            })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=Path, default=GROUP_CACHE)
    parser.add_argument("--paper-data", type=Path, default=ROOT.parent / "paper" / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "sampling")
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "scaling_forecast.csv", forecast(args.paper_data))
    summaries, diversity = [], []
    for path in sorted(args.groups.glob("*.npz")):
        summary, rows = adaptive_comparison(path, args.repeats)
        summaries.append(summary)
        diversity.extend(rows)
        print(f"{path.stem}: {summary['adaptive_mean_attempts']:.2f} attempts   "
              f"adaptive {summary['adaptive_accuracy']:.2%}   fixed {summary['matched_fixed_accuracy']:.2%}", flush=True)
    if not summaries:
        parser.error("no grouped math releases found; run paper.selection --math-cache first")
    write_csv(args.output / "adaptive.csv", summaries)
    write_csv(args.output / "diversity.csv", diversity)


if __name__ == "__main__":
    main()
