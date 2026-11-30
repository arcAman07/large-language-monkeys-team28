"""Grade fresh patches with the official Docker harness and summarize logged costs."""

import argparse
from collections import defaultdict
from decimal import Decimal
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

from common import sha256, write_csv
from extensions.swe_equal_budget.accounting import read_requests, usd
from extensions.swe_equal_budget.live import KEYS, cohort, run_lock, write_json


DATASET = "princeton-nlp/SWE-bench_Lite"
DATASET_REVISION = "6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2"
DATASET_SHA256 = "7a21f37b8bc179c7db5beeb14e88ac538ba283455c776e6b2535bbfb6e3551b4"
GRADER_VERSION = "3.0.1"


def grader_dataset(directory: Path) -> Path:
    from huggingface_hub import hf_hub_download
    from pyarrow.parquet import read_table

    source = hf_hub_download(
        DATASET, "data/test-00000-of-00001.parquet", repo_type="dataset",
        revision=DATASET_REVISION, cache_dir=directory / "hf-cache", token=False,
    )
    if sha256(Path(source)) != DATASET_SHA256:
        raise ValueError("The grader dataset has an unexpected checksum.")
    rows = read_table(source).to_pylist()
    official = {row["instance_id"]: row["base_commit"] for row in rows}
    generation = {row["instance_id"]: row["base_commit"] for row in cohort(300, 28)}
    if official != generation:
        raise ValueError("The grader and generation task manifests differ.")
    path = directory / "dataset.json"
    write_json(path, rows)
    return path


def execute_grader(root: Path, predictions: list[dict], arm: str, slot: int, workers: int, execute: bool):
    directory = root / "grading"
    path = directory / f"{arm}-{slot}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(prediction) + "\n" for prediction in predictions))
    model = predictions[0]["model_name_or_path"]
    run_id = f"team28-{arm}-{slot}-{sha256(path)[:16]}"
    report = directory / f"{model}.{run_id}.json"
    if execute:
        dataset = directory / "dataset.json"
        # Full dataset construction and task-manifest validation happen once per command.
        env = {key: val for key, val in os.environ.items() if key not in KEYS | {"OPENROUTER_API_KEY"}}
        subprocess.run(
            [sys.executable, "-m", "swebench.harness.run_evaluation",
             "--dataset_name", str(dataset), "--split", "test", "--predictions_path", str(path),
             "--max_workers", str(workers), "--run_id", run_id, "--instance_ids",
             *(row["instance_id"] for row in predictions)],
            cwd=directory, env=env, check=True,
        )
    if not report.exists():
        return {}
    data = json.loads(report.read_text())
    groups = {"resolved": data["resolved_ids"], "unresolved": data["unresolved_ids"], "grader_error": data["error_ids"]}
    outcomes = {issue_id: result for result, ids in groups.items() for issue_id in ids}
    expected = {row["instance_id"] for row in predictions}
    if set(outcomes) != expected or sum(map(len, groups.values())) != len(expected):
        raise ValueError(f"Unexpected issue set in the official grader report {report.name}.")
    return outcomes


def summarize(root: Path, plan: dict, *, workers: int, execute: bool) -> None:
    requests = read_requests(root / "usage.sqlite3")
    groups = defaultdict(list)
    for row in requests:
        groups[row["arm"], row["issue_id"]].append(row)
    if requests:
        write_csv(root / "requests.csv", [
            {**row, "reserved_usd": usd(row["reserved"]),
             "metered_usd": usd(row["actual"]) if row["actual"] is not None else ""}
            for row in requests
        ])
    run_complete = (root / "generation_complete.json").exists()
    rows, stats = [], []
    for arm, model in plan["models"].items():
        results = defaultdict(list)
        for slot in range(1, plan["max_attempts"] + 1):
            attempts = []
            for issue_id in plan["issues"]:
                path = root / "attempts" / arm / issue_id / str(slot) / "result.json"
                if path.exists():
                    attempts.append(json.loads(path.read_text()))
            predictions = [
                {"instance_id": row["instance_id"], "model_name_or_path": model, "model_patch": row["model_patch"]}
                for row in attempts if row["model_patch"].strip()
            ]
            evaluation = execute_grader(root, predictions, arm, slot, workers, execute) if predictions else {}
            for attempt in attempts:
                status = evaluation.get(attempt["instance_id"])
                if status is None:
                    status = "pending_grade" if attempt["model_patch"].strip() else "no_patch"
                if attempt["status"] in {"running", "interrupted", "agent_error", "meter_error"} and status == "no_patch":
                    status = "generation_error"
                results[attempt["instance_id"]].append((slot, status))

        for issue_id in plan["issues"]:
            trials = results[issue_id]
            receipts = groups[arm, issue_id]
            rows.append({
                "arm": arm, "model": model, "issue_id": issue_id, "attempts_started": len(trials),
                "first_attempt_resolved": (1, "resolved") in trials,
                "any_attempt_resolved": any(status == "resolved" for _, status in trials),
                "evaluation_pending": not trials or any(status in {
                    "pending_grade", "grader_error", "generation_error",
                } for _, status in trials),
                "outcomes_by_attempt": json.dumps(dict(trials)),
                "metered_usd": usd(sum(row["actual"] or 0 for row in receipts)),
                "unreconciled_reserved_usd": usd(sum(row["reserved"] for row in receipts if row["actual"] is None)),
            })
        paired = [row for row in rows if row["arm"] == arm]
        any_resolved = sum(row["any_attempt_resolved"] for row in paired)
        first_resolved = sum(row["first_attempt_resolved"] for row in paired)
        stats.append({
            "arm": arm, "model": model, "planned_issues": len(paired), "any_attempt_resolved": any_resolved,
            "first_attempt_resolved": first_resolved, "observed_any_solve_rate": any_resolved / len(paired),
            "observed_first_solve_rate": first_resolved / len(paired),
            "issues_with_pending_or_failed_evaluation": sum(row["evaluation_pending"] for row in paired),
            "generation_complete": run_complete,
            "metered_usd": f"{sum(Decimal(row['metered_usd']) for row in paired):.9f}",
            "unreconciled_reserved_usd": f"{sum(Decimal(row['unreconciled_reserved_usd']) for row in paired):.9f}",
        })
    write_csv(root / "issue_results.csv", rows)
    write_csv(root / "summary.csv", stats)
    for row in stats:
        print(f"{row['arm']} resolved {row['any_attempt_resolved']}/{row['planned_issues']} planned issues "
              f"with ${row['metered_usd']} in usage-priced provider calls.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--summarize-only", action="store_true", help="Read any existing grader reports")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    root = args.run_dir.resolve()
    if not (root / "plan.json").is_file():
        parser.error("No fresh run plan exists in this directory.")
    with run_lock(root):
        if not args.summarize_only:
            if version("swebench") != GRADER_VERSION:
                parser.error(f"Install swebench=={GRADER_VERSION} in the grading environment.")
            subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], check=True)
            (root / "grading").mkdir(exist_ok=True)
            grader_dataset(root / "grading")
        plan = json.loads((root / "plan.json").read_text())
        summarize(root, plan, workers=args.workers, execute=not args.summarize_only)


if __name__ == "__main__":
    main()
