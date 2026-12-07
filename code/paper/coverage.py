"""Reproduce coverage, model-size, FLOP, and scaling-law comparisons."""

import argparse
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import gammaln

from common import read_gzip_json, write_csv

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
TASKS = ("GSM8K", "MATH", "MiniF2F-MATH", "CodeContests", "SWE-bench Lite")
SMALL = "Llama-3-8B-Instruct"
LARGE = "Llama-3-70B-Instruct"
SWE = "DeepSeek-Coder-V2-Instruct"
HEADLINE = {(task, SMALL, "full") for task in TASKS[:-1]} | {(TASKS[-1], SWE, "full")}
SAMPLE_BUDGETS = (1, 2, 4, 8, 16, 32, 64, 100, 128, 250, 256, 512, 1000, 1024, 2048, 4096, 8192, 10000)


def pass_at_k(samples: np.ndarray, correct: np.ndarray, budgets: np.ndarray) -> np.ndarray:
    """Mean probability of at least one success in a uniform subset without replacement."""
    n = np.asarray(samples, dtype=np.int64)
    c = np.asarray(correct, dtype=np.int64)
    k = np.asarray(budgets, dtype=np.int64)
    if n.ndim != 1 or c.shape != n.shape or k.ndim != 1 or not n.size or not k.size:
        raise ValueError("Supply one sample count and correct count per problem, and at least one budget.")
    n, c, k = n[:, None], c[:, None], k[None, :]
    if np.any((c < 0) | (c > n)) or np.any((k < 0) | (k > n)):
        raise ValueError("Each row requires 0 <= correct <= samples and 0 <= k <= samples")
    n_bad = n - c
    log_fail = (
        gammaln(n_bad + 1) - gammaln(np.maximum(n_bad - k, 0) + 1)
        - gammaln(n + 1) + gammaln(n - k + 1)
    )
    solved = np.where(k > n_bad, 1.0, -np.expm1(np.minimum(log_fail, 0)))
    return np.where((c == 0) | (k == 0), 0.0, solved).mean(axis=0)


def load_studies(data: Path) -> dict[tuple[str, str, str], list[dict]]:
    studies = {}
    for source in sorted(data.glob("*.json.gz")):
        record = read_gzip_json(source)
        task, model, problems = record["task"], record["model"], record["problems"]
        studies[task, model, "full"] = problems
        if task == "SWE-bench Lite":
            studies[task, model, "nonflaky"] = [p for p in problems if not p["flaky"]]
    if not studies:
        raise ValueError(f"No prepared release files found in {data}")
    return studies


def curve(problems: list[dict], k: np.ndarray, prefix_only: bool = False) -> np.ndarray:
    n = np.array([row["samples"] for row in problems])
    count_key = "first100_correct" if prefix_only else "correct"
    c = np.array([row[count_key] for row in problems])
    return pass_at_k(np.minimum(n, 100) if prefix_only else n, c, k)


def scaling_law(k: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.exp(a * np.power(k.astype(float), b))


def fit_scaling(k: np.ndarray, coverage: np.ndarray) -> tuple[float, float] | None:
    if not np.any(coverage > 0):
        return None
    estimate, _ = curve_fit(
        scaling_law,
        k,
        coverage,
        p0=(-max(0.01, -np.log(max(1e-6, coverage[0]))), -0.25),
        bounds=([-np.inf, -np.inf], [0.0, 0.0]),
        maxfev=20_000,
    )
    return float(estimate[0]), float(estimate[1])


def log_grid(cap: int, points: int = 40) -> np.ndarray:
    return np.unique(np.geomspace(1, cap, points).astype(int))


def report_coverage(studies: dict) -> tuple[list[dict], list[dict]]:
    rows, fits = [], []
    for (task, model, split), problems in studies.items():
        cap = min(row["samples"] for row in problems)
        budgets = np.unique([k for k in SAMPLE_BUDGETS if k <= cap] + [cap])
        has_cost = all("mean_decode_flops" in row for row in problems)
        prefill = mean(row["prefill_flops"] for row in problems) if has_cost else None
        decode = mean(row["mean_decode_flops"] for row in problems) if has_cost else None
        for k, coverage in zip(budgets, curve(problems, budgets), strict=True):
            rows.append({
                "task": task,
                "model": model,
                "split": split,
                "questions": len(problems),
                "k": int(k),
                "pass_at_k": float(coverage),
                "mean_flops": prefill + k * decode if has_cost else None,
            })
        train = log_grid(cap)
        params = fit_scaling(train, curve(problems, train))
        check = log_grid(cap, 100)
        err = np.abs(scaling_law(check, *params) - curve(problems, check)) if params else None
        fits.append({
            "task": task,
            "model": model,
            "split": split,
            "a": params[0] if params else None,
            "b": params[1] if params else None,
            "mean_absolute_error": float(err.mean()) if params else None,
            "std_absolute_error": float(err.std()) if params else None,
            "k_max": cap,
        })
    return rows, fits


def format_axis(axis, xlabel: str) -> None:
    axis.set_xscale("log")
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Oracle coverage")
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.set_ylim(0, 1.04)
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)


def save_plot(fig, path: Path) -> None:
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_comparisons(studies: dict, rows: list[dict], fits: list[dict], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for task in TASKS:
        key = (task, SMALL if task != TASKS[-1] else SWE, "full")
        if key not in studies:
            continue
        problems = studies[key]
        k = log_grid(min(p["samples"] for p in problems), 90)
        axis.plot(k, curve(problems, k), label=task)
    if (TASKS[-1], SWE, "nonflaky") in studies:
        k = log_grid(250, 60)
        axis.plot(k, curve(studies[TASKS[-1], SWE, "nonflaky"], k), "--", label="SWE-bench without flaky issues")
    format_axis(axis, "Sample budget k")
    axis.set_title("Repeated sampling across five benchmarks", loc="left", fontweight="bold")
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    save_plot(fig, output / "coverage.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
    for axis, task in zip(axes, ("MATH", "CodeContests"), strict=True):
        for (name, model, split), problems in studies.items():
            if name == task and split == "full":
                k = log_grid(min(p["samples"] for p in problems), 60)
                style = "--" if model.startswith("Pythia") else "-"
                axis.plot(k, curve(problems, k), style, label=model)
        format_axis(axis, "Sample budget k")
        axis.set_title(task, loc="left", fontweight="bold")
        axis.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    save_plot(fig, output / "model_comparison.png")

    if any(row["mean_flops"] is not None for row in rows):
        fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
        for axis, task in zip(axes.flat, TASKS[:-1], strict=True):
            for model in (SMALL, LARGE):
                points = [
                    r for r in rows if (r["task"], r["model"], r["split"]) == (task, model, "full")
                    and r["mean_flops"] is not None
                ]
                if points:
                    axis.plot([r["mean_flops"] for r in points], [r["pass_at_k"] for r in points],
                              marker=".", label=model)
            format_axis(axis, "Estimated FLOPs per problem")
            axis.set_title(task, loc="left", fontweight="bold")
            axis.legend(frameon=False, fontsize=8)
        save_plot(fig, output / "compute_comparison.png")

    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    by_key = {(r["task"], r["model"], r["split"]): r for r in fits}
    for axis, task in zip(axes.flat, TASKS[:-1], strict=True):
        key = (task, SMALL, "full")
        if key in studies:
            problems = studies[key]
            fit = by_key[key]
            k = log_grid(fit["k_max"], 100)
            axis.plot(k, curve(problems, k), label="Released-sample coverage")
            if fit["a"] is not None:
                axis.plot(k, scaling_law(k, fit["a"], fit["b"]), "--", label="Exponentiated power law")
            axis.legend(frameon=False, fontsize=8)
        format_axis(axis, "Sample budget k")
        axis.set_title(task, loc="left", fontweight="bold")
    save_plot(fig, output / "scaling_fits.png")


def plot_aligned_curves(studies: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.65), layout="constrained")
    aligned = []
    for axis, family in zip(axes, ("Llama", "Gemma", "Pythia"), strict=True):
        models = {model: problems for (task, model, split), problems in studies.items()
                  if task == "MATH" and split == "full" and model.startswith(family)}
        if not models:
            axis.set_visible(False)
            continue
        target = max(curve(problems, np.array([1]))[0] for problems in models.values())
        for model, problems in models.items():
            k = log_grid(min(p["samples"] for p in problems), 150)
            coverage = curve(problems, k)
            if coverage[-1] < target:
                continue
            crossing_index = np.searchsorted(coverage, target)
            lower = max(0, crossing_index - 1)
            crossing = np.exp(np.interp(
                target, coverage[lower:crossing_index + 1], np.log(k[lower:crossing_index + 1]),
            ))
            axis.plot(k / crossing, coverage, label=model.removeprefix(family + "-"))
            aligned.append({"task": "MATH", "family": family, "model": model,
                            "anchor_coverage": target, "anchor_k": crossing})
        axis.scatter([1], [target], color="black", marker="x", s=25)
        format_axis(axis, "Sample budget / anchor budget")
        axis.set_title(family, loc="left", fontweight="bold")
        axis.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
    if aligned:
        write_csv(output / "curve_alignment.csv", aligned)
        save_plot(fig, output / "curve_alignment.png")
    else:
        plt.close(fig)


def compute_at_shared_budgets(rows: list[dict]) -> list[dict]:
    comparison = []
    for task in TASKS[:-1]:
        points = [
            [r for r in rows if (r["task"], r["model"], r["split"]) == (task, model, "full")
             and r["mean_flops"] is not None]
            for model in (SMALL, LARGE)
        ]
        if not all(points):
            continue
        lower = max(group[0]["mean_flops"] for group in points)
        upper = min(group[-1]["mean_flops"] for group in points)
        for budget in (1e13, 3e13, 1e14, 3e14, 1e15, 3e15, 1e16, 3e16, 1e17):
            if not lower <= budget <= upper:
                continue
            smaller, larger = [
                float(np.interp(np.log(budget), np.log([r["mean_flops"] for r in group]),
                                [r["pass_at_k"] for r in group]))
                for group in points
            ]
            comparison.append({"task": task, "flops": budget, "llama_8b_coverage": smaller,
                               "llama_70b_coverage": larger, "eight_minus_seventy": smaller - larger})
    return comparison


def paper_api_costs() -> list[dict]:
    # Historical inputs reported in Table 1, with totals recomputed for 300 issues.
    return [
        {"model": model, "tries_per_issue": tries, "published_solve_rate": coverage, "usd_per_try": cost,
         "usd_for_300_issues": round(tries * 300 * cost, 2), "relative_total_cost": round(tries * 300 * cost / 10.8, 2)}
        for model, tries, coverage, cost in (
            ("DeepSeek-Coder-V2-Instruct", 5, 0.2962, 0.0072),
            ("GPT-4o", 1, 0.2400, 0.13),
            ("Claude 3.5 Sonnet", 1, 0.2670, 0.17),
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    studies = load_studies(args.data)
    rows, fits = report_coverage(studies)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "coverage.csv", rows)
    write_csv(args.output / "scaling_fits.csv", fits)
    write_csv(args.output / "historical_api_costs.csv", paper_api_costs())
    compute = compute_at_shared_budgets(rows)
    if compute:
        write_csv(args.output / "shared_flop_budgets.csv", compute)
    plot_comparisons(studies, rows, fits, args.output)
    plot_aligned_curves(studies, args.output)
    for task in TASKS:
        points = [r for r in rows if (r["task"], r["model"], r["split"]) in HEADLINE and r["task"] == task]
        if points:
            first, last = points[0], points[-1]
            print(f"{task:<15} pass@1 {first['pass_at_k']:.2%}   pass@{last['k']} {last['pass_at_k']:.2%}")


if __name__ == "__main__":
    main()
