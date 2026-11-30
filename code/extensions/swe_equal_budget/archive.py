"""Recompute affordability and solve rates from the public Moatless run records."""

import argparse
from decimal import Decimal
import json
from pathlib import Path

from common import read_gzip_json, write_csv, write_gzip_json

ROOT = Path(__file__).resolve().parent
MOATLESS_REVISION = "a1017b78e3e69e7d205b1a3faa83a7d19fce3fa6"
ARMS = {
    "gpt4o": "20240617_moatless_gpt-4o-2024-05-13",
    "claude": "20240623_moatless_claude-3.5-sonnet",
}
CAPS = tuple(map(Decimal, ("0.05", "0.10", "0.15", "0.20", "0.25", "0.30", "0.40", "0.50")))


def prepare(repository: Path) -> dict:
    manifest = json.loads((repository / "moatless/benchmark/swebench_lite_all_evaluations.json").read_text())
    issue_ids = sorted(row["instance_id"] for row in manifest)
    if len(issue_ids) != 300 or len(set(issue_ids)) != 300:
        raise ValueError("Expected exactly the 300 official Lite issues.")

    arms = {}
    for arm, directory in ARMS.items():
        source = repository / "evaluations" / directory
        report = json.loads((source / "result.json").read_text())
        resolved = set(report["resolved"])
        if resolved - set(issue_ids):
            raise ValueError(f"Resolved issues outside the Lite manifest in {directory}.")
        trials = {}
        for issue_id in issue_ids:
            path = source / "trajs" / f"{issue_id}.json"
            if not path.exists():
                continue
            info = json.loads(path.read_text(), parse_float=Decimal)["info"]
            amount = info.get("total_cost")
            if amount is None:
                continue
            if info["instance_id"] != issue_id:
                raise ValueError(f"Mismatched trajectory ID in {path}.")
            if not Decimal(amount).is_finite() or amount < 0:
                raise ValueError(f"Invalid archived cost in {path}.")
            trials[issue_id] = {"recorded_usd": str(amount), "resolved": issue_id in resolved}
        arms[arm] = {"evaluation": directory, "published_resolved": len(resolved), "attempts": trials}
    return {
        "revision": MOATLESS_REVISION,
        "issues": issue_ids,
        "arms": arms,
    }


def issue_manifest(repository: Path) -> list[dict]:
    source = repository / "moatless/benchmark/swebench_lite_all_evaluations.json"
    fields = ("instance_id", "repo", "base_commit", "problem_statement")
    rows = json.loads(source.read_text())
    return [{field: row[field] for field in fields} for row in sorted(rows, key=lambda row: row["instance_id"])]


def analyze(data: dict) -> tuple[list[dict], list[dict], list[dict]]:
    arms = data["arms"]
    cohort = sorted(set.intersection(*(set(arm["attempts"]) for arm in arms.values())))
    if not cohort:
        raise ValueError("The archives contain no paired issues with recorded costs.")
    outcomes, caps, totals = [], [], []
    for label, arm in arms.items():
        attempts = arm["attempts"]
        for issue_id, row in attempts.items():
            outcomes.append({"arm": label, "issue_id": issue_id, "paired": issue_id in cohort, **row})
        totals.append({
            "arm": label, "evaluation": arm["evaluation"], "official_issues": len(data["issues"]),
            "published_resolved": arm["published_resolved"], "cost_records": len(attempts),
            "archived_cost_usd": f"{sum(Decimal(row['recorded_usd']) for row in attempts.values()):.6f}",
            "paired_issues": len(cohort),
        })
        for cap in CAPS:
            eligible = [attempts[issue] for issue in cohort if Decimal(attempts[issue]["recorded_usd"]) <= cap]
            solved = sum(row["resolved"] for row in eligible)
            caps.append({
                "arm": label, "cap_usd_per_issue": str(cap), "paired_issues": len(cohort),
                "affordable_attempts": len(eligible), "affordable_resolutions": solved,
                "affordable_solve_rate": solved / len(cohort),
                "recorded_cost_of_affordable_attempts_usd": f"{sum(Decimal(row['recorded_usd']) for row in eligible):.6f}",
            })
    return totals, caps, outcomes


def plot(caps: list[dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    fig, axis = plt.subplots(figsize=(6.4, 3.0), layout="constrained")
    for arm, label, color, marker in (
        ("gpt4o", "GPT-4o (May 2024)", "#19416A", "o"),
        ("claude", "Claude 3.5 Sonnet", "#B85928", "s"),
    ):
        rows = [row for row in caps if row["arm"] == arm]
        axis.plot([float(row["cap_usd_per_issue"]) for row in rows],
                  [row["affordable_solve_rate"] for row in rows],
                  marker=marker, markersize=4, linewidth=1.6, color=color, label=label)
    axis.set_xlabel("Cap per issue")
    axis.set_ylabel("Affordable solve rate")
    axis.set_title(f"Released single-attempt records on {caps[0]['paired_issues']} paired issues", loc="left")
    axis.xaxis.set_major_formatter(StrMethodFormatter("${x:.2f}"))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_ylim(0, 0.32)
    axis.grid(axis="y", alpha=0.22)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="Pinned checkout with the released Moatless trajectories")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "archive.json.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.upstream:
        data = prepare(args.upstream)
        write_gzip_json(args.data, data)
        write_gzip_json(args.data.with_name("issues.json.gz"), {
            "revision": MOATLESS_REVISION,
            "issues": issue_manifest(args.upstream),
        })
    totals, caps, outcomes = analyze(read_gzip_json(args.data))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "archive_totals.csv", totals)
    write_csv(args.output / "archive_caps.csv", caps)
    write_csv(args.output / "archive_attempts.csv", outcomes)
    plot(caps, args.output / "archive_caps.png")
    for row in caps:
        if row["cap_usd_per_issue"] in {"0.10", "0.25", "0.30"}:
            print(f"{row['arm']} at {row['cap_usd_per_issue']} USD: "
                  f"{row['affordable_resolutions']}/{row['paired_issues']} affordable archived solves")


if __name__ == "__main__":
    main()
