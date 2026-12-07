"""Reproduce math plurality curves and compare reward-based selectors on shared samples."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from common import DEFAULT_POOL, DEFAULT_SCORES, read_gzip_json, sha256, write_csv
from paper.answers import extract_answer
from paper.coverage import pass_at_k, save_plot, format_axis

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
GROUP_CACHE = ROOT / "data" / "math_groups"
K_VALUES = (1, 2, 4, 8, 16, 32, 64, 100, 128, 256, 512, 1024, 2048, 4096, 8192, 10000)
METHODS = ("majority_vote", "reward_best_of_n", "reward_weighted_vote")


def answer_groups(answers: list[str | None]) -> np.ndarray:
    identifiers = {None: 0}
    return np.array(
        [identifiers.setdefault(answer, len(identifiers)) for answer in answers],
        dtype=np.uint16,
    )


def prepare_groups(path: Path, destination: Path) -> None:
    import pyarrow.parquet as parquet

    task = path.stem.split("_", maxsplit=1)[0]
    ids, group_ids, labels = [], [], []
    source = parquet.ParquetFile(path)
    for batch in source.iter_batches(batch_size=4, columns=["orig_dset_idx", "samples", "is_corrects"]):
        for row in batch.to_pylist():
            ids.append(row["orig_dset_idx"])
            group_ids.append(answer_groups([extract_answer(task, item) for item in row["samples"]]))
            labels.append(row["is_corrects"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, ids=np.array(ids), groups=np.array(group_ids), correct=np.array(labels))
    temporary.replace(destination)


def plurality_pick(groups: np.ndarray, weights: np.ndarray | None = None) -> int | None:
    vote = np.bincount(groups, weights=weights)
    if len(vote) < 2:
        return None
    # Skip invalid answers and break ties by the earliest candidate in this permutation.
    return int(np.where(groups != 0, vote[groups], -np.inf).argmax())


def sample_curves(
    groups: np.ndarray, correct: np.ndarray, ids: np.ndarray, repeats: int,
    reward: np.ndarray | None = None, vote_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    question_count, count = groups.shape
    budgets = np.unique([k for k in K_VALUES if k <= count] + [count])
    methods = METHODS if reward is not None else METHODS[:1]
    outcomes = {method: np.zeros((repeats, len(budgets))) for method in methods}
    for index, problem_id in enumerate(ids):
        rng = np.random.default_rng([2026, int(problem_id)])
        for repeat in range(repeats):
            order = rng.permutation(count)
            answers = groups[index, order]
            labels = correct[index, order]
            ranked = reward[index, order] if reward is not None else None
            weights = vote_weights[index, order] if vote_weights is not None else None
            for j, k in enumerate(budgets):
                subset = answers[:k]
                winner = plurality_pick(subset)
                if winner is not None:
                    outcomes["majority_vote"][repeat, j] += labels[winner]
                if ranked is not None and np.any(subset != 0):
                    scores = np.where(subset != 0, ranked[:k], -np.inf)
                    best = scores.argmax()
                    weighted = plurality_pick(subset, weights[:k])
                    outcomes["reward_best_of_n"][repeat, j] += labels[best]
                    outcomes["reward_weighted_vote"][repeat, j] += labels[weighted]
    return {
        "k": budgets,
        "oracle": pass_at_k(np.full(question_count, count), correct.sum(axis=1), budgets),
        **{method: values / question_count for method, values in outcomes.items()},
    }


def cached_qwen(pool_path: Path, score_path: Path) -> tuple[np.ndarray, ...]:
    pool = read_gzip_json(pool_path)
    scores = read_gzip_json(score_path)
    if scores["pool_sha256"] != sha256(pool_path):
        raise ValueError("Verifier scores do not match the replay pool")
    group_ids, labels, margins = [], [], []
    for problem in pool["problems"]:
        group_ids.append(answer_groups([sample["answer"] for sample in problem["samples"]]))
        labels.append([sample["paper_correct"] for sample in problem["samples"]])
        margins.append([0 if score is None else score["margin"] for score in scores["scores"][str(problem["id"])]])
    reward = np.array(margins)
    weights = 1 / (1 + np.exp(-reward))
    return np.array(group_ids), np.array(labels), np.array([p["id"] for p in pool["problems"]]), reward, weights


def rows_for_curve(curves: dict, name: str, questions: int, scores: str, repeats: int) -> list[dict]:
    rows = []
    for k_index, k in enumerate(curves["k"]):
        for method, values in curves.items():
            if method == "k":
                continue
            distribution = values[..., k_index]
            rows.append({
                "corpus": name,
                "reward_model": scores,
                "questions": questions,
                "repeats": repeats,
                "k": int(k),
                "method": method,
                "accuracy": float(distribution.mean()),
                "resample_sd": float(distribution.std()) if method != "oracle" else None,
            })
    return rows


def plot_selection(rows: list[dict], output: Path) -> None:
    corpora = list(dict.fromkeys(row["corpus"] for row in rows))
    cols = min(2, len(corpora))
    fig, axes = plt.subplots((len(corpora) + cols - 1) // cols, cols, figsize=(5.5 * cols, 3.3 * ((len(corpora) + cols - 1) // cols)),
                             squeeze=False, layout="constrained")
    labels = {
        "oracle": "Oracle coverage",
        "majority_vote": "Plurality vote",
        "reward_best_of_n": "Reward best-of-N",
        "reward_weighted_vote": "Reward-weighted vote",
    }
    for axis, name in zip(axes.flat, corpora):
        for method, label in labels.items():
            curve = [row for row in rows if row["corpus"] == name and row["method"] == method]
            if curve:
                axis.plot([row["k"] for row in curve], [row["accuracy"] for row in curve], label=label)
        format_axis(axis, "Sample budget k")
        axis.set_ylabel("Accuracy or coverage")
        axis.set_title(name.replace("_", "\n", 1), loc="left", fontweight="bold")
        axis.legend(frameon=False, fontsize=8, loc="lower right")
    for axis in list(axes.flat)[len(corpora):]:
        axis.set_visible(False)
    save_plot(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--math-cache", type=Path, help="Build group caches from prepared math Parquet files")
    parser.add_argument("--groups", type=Path, default=GROUP_CACHE)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--qwen-scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--armorm", type=Path, nargs="*", default=[], help="Optional ArmoRM score bundles")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.math_cache is not None:
        for path in sorted(args.math_cache.glob("*.parquet")):
            prepare_groups(path, args.groups / f"{path.stem}.npz")
            print(f"Grouped {path.stem}", flush=True)
    rows = []
    for path in sorted(args.groups.glob("*.npz")):
        with np.load(path, allow_pickle=False) as cases:
            curves = sample_curves(cases["groups"], cases["correct"], cases["ids"], args.repeats)
            rows.extend(rows_for_curve(curves, path.stem, len(cases["ids"]), "", args.repeats))
        print(f"Replayed {path.stem}", flush=True)
    groups, labels, ids, reward, weights = cached_qwen(args.pool, args.qwen_scores)
    curves = sample_curves(groups, labels, ids, args.repeats, reward, weights)
    rows.extend(rows_for_curve(curves, "GSM8K_Qwen judge (32 released attempts)", len(ids),
                               "Qwen2.5-1.5B-Instruct", args.repeats))
    for path in args.armorm:
        with np.load(path, allow_pickle=False) as cases:
            scores = cases["reward"]
            curves = sample_curves(cases["groups"], cases["correct"], cases["ids"], args.repeats, scores, scores)
            rows.extend(rows_for_curve(curves, path.stem, len(cases["ids"]), "ArmoRM-Llama3-8B-v0.1", args.repeats))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "selection.csv", rows)
    plot_selection(rows, args.output / "selection.png")


if __name__ == "__main__":
    main()
