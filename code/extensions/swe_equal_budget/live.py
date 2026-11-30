"""Generate paired SWE-bench Lite patches with the paper's pinned Moatless workflow."""

import argparse
from contextlib import contextmanager
from decimal import Decimal
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unittest.mock import patch

from common import read_gzip_json, sha256
from extensions.swe_equal_budget.accounting import (
    EMBEDDINGS, MODELS, RATES, Ledger, meter_requests, nanodollars, read_requests, usd,
)
from extensions.swe_equal_budget.archive import MOATLESS_REVISION, ROOT


ISSUES = ROOT / "data" / "issues.json.gz"
KEYS = {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "VOYAGE_API_KEY"}
INDEX_FILES = (
    "settings.json", "vector_index.faiss", "vector_index.json", "docstore.json",
    "blocks_by_class_name.json", "blocks_by_function_name.json",
)
TEMPERATURE = 0.6
MAX_OUTPUT_TOKENS = 1000


def credentials(path: Path | None) -> dict[str, str]:
    if path is None:
        return {name: os.environ[name] for name in KEYS if os.environ.get(name)}
    values = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            name, equal, value = line.strip().removeprefix("export ").partition("=")
            if equal and name.strip() in KEYS:
                fields = shlex.split(value, comments=True)
                if fields:
                    values[name.strip()] = fields[0]
    return values


def cohort(limit: int, seed: int) -> list[dict]:
    data = read_gzip_json(ISSUES)
    rows = data["issues"]
    if data["revision"] != MOATLESS_REVISION or len({row["instance_id"] for row in rows}) != 300:
        raise ValueError("The bundled issue manifest does not match the paper's task set.")
    if not 1 <= limit <= len(rows):
        raise ValueError("The cohort size must be between 1 and 300.")
    return sorted(rows, key=lambda row: hashlib.sha256(
        f"{seed}:{row['instance_id']}".encode()
    ).digest())[:limit]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def run_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def index_signature(index_dir: Path) -> str:
    settings = json.loads((index_dir / "settings.json").read_text())
    if settings["embed_model"] != EMBEDDINGS:
        raise ValueError(f"{index_dir.name} uses a different embedding model.")
    files = [sha256(index_dir / name) for name in INDEX_FILES]
    return hashlib.sha256("".join(files).encode()).hexdigest()


def git(directory: Path, *arguments: str) -> str:
    # The repository and base commit come from the bundled SWE-bench manifest.
    return subprocess.run(
        ["git", "-C", str(directory), *arguments], text=True, check=True, capture_output=True,
        env={key: value for key, value in os.environ.items() if key not in KEYS}
        | {"GIT_TERMINAL_PROMPT": "0"},
    ).stdout


@contextmanager
def checkout(issue: dict, cache: Path):
    repo = issue["repo"].replace("/", "__")
    commit = issue["base_commit"]
    reference = f"refs/team28/{commit}"
    mirror = cache / repo
    mirror.mkdir(parents=True, exist_ok=True)
    if not (mirror / "HEAD").exists():
        git(mirror, "init", "--bare")
    try:
        git(mirror, "rev-parse", "--verify", reference)
    except subprocess.CalledProcessError:
        git(mirror, "fetch", "--depth=1", "--no-tags", f"https://github.com/swe-bench/{repo}.git", commit)
        git(mirror, "update-ref", reference, commit)
    with TemporaryDirectory(prefix="team28-checkout-") as temporary:
        worktree = Path(temporary) / "repo"
        git(mirror, "worktree", "add", "--detach", str(worktree), commit)
        try:
            yield worktree
        finally:
            git(mirror, "worktree", "remove", "--force", str(worktree))


def agent(arm: str, repo: Path, index: Path, trajectory: Path):
    from moatless.find.decide import DecideRelevance
    from moatless.find.identify import IdentifyCode
    from moatless.edit.edit import EditCode
    from moatless.edit.plan import PlanToCode
    from moatless.loop import AgenticLoop
    from moatless.transitions import search_and_code_transitions
    from moatless.workspace import Workspace

    model = MODELS[arm]
    workspace = Workspace.from_dirs(
        repo_dir=str(repo), index_dir=str(index), max_file_context_tokens=16000,
    )
    transitions = search_and_code_transitions(
        global_params={"model": model, "temperature": TEMPERATURE, "max_tokens": MAX_OUTPUT_TOKENS},
        state_params={
            IdentifyCode: {"max_prompt_file_tokens": 4000},
            DecideRelevance: {"max_prompt_file_tokens": 4000},
            PlanToCode: {"max_iterations": 8, "max_prompt_file_tokens": 4000},
            EditCode: {"max_iterations": 8, "max_prompt_file_tokens": 4000},
        },
    )
    return AgenticLoop(
        transitions, workspace, max_cost=float("inf"), trajectory_path=str(trajectory),
    ), workspace


def run_attempt(ledger: Ledger, arm: str, issue: dict, number: int, root: Path, index: Path) -> dict:
    issue_id = issue["instance_id"]
    directory = root / "attempts" / arm / issue_id / str(number)
    path = directory / "result.json"
    if path.is_file():
        result = json.loads(path.read_text())
        if result["status"] == "running":
            result["status"] = "interrupted"
            write_json(path, result)
        return result

    with checkout(issue, root / "repo_cache") as repo:
        directory.mkdir(parents=True, exist_ok=True)
        loop, workspace = agent(arm, repo, index, directory / "trajectory.json")
        result = {"arm": arm, "instance_id": issue_id, "attempt": number, "status": "running", "model_patch": ""}
        write_json(path, result)
        with meter_requests(ledger, arm, issue_id, number) as state:
            # The old loop prices GPT requests as Claude 3.5. The ledger handles costs for both arms.
            with patch("moatless.loop.cost_per_token", return_value=(0.0, 0.0)), patch(
                "moatless.loop.completion_cost", return_value=0.0,
            ):
                try:
                    result["status"] = loop.run(issue["problem_statement"]).status
                except Exception as error:
                    result["status"] = "agent_error"
                    result["error_type"] = type(error).__name__
        if state.budget_exhausted:
            result["status"] = "budget_exhausted"
        if state.invalid_usage:
            result["status"] = "meter_error"
        else:
            workspace.save()
            result["model_patch"] = git(repo, "diff", "--no-ext-diff", "HEAD")
        write_json(path, result)
    return result


def configure_providers() -> None:
    import litellm

    litellm.register_model({
        model: {
            "litellm_provider": provider, "mode": "chat",
            "max_input_tokens": context, "max_output_tokens": MAX_OUTPUT_TOKENS,
            "input_cost_per_token": RATES[model]["input"] / 1e9,
            "output_cost_per_token": RATES[model]["output"] / 1e9,
        }
        for model, provider, context in (
            (MODELS["gpt4o"], "openai", 128_000),
            (MODELS["claude"], "anthropic", 1_000_000),
        )
    })


def execute(plan: dict, issues: list[dict], root: Path, indexes: Path, *, resume_after_error: bool) -> None:
    configure_providers()
    with run_lock(root):
        manifest = root / "plan.json"
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise ValueError("This run directory already has a different cohort, setup, or budget.")
        write_json(manifest, plan)
        ledger = Ledger(root / "usage.sqlite3", plan["issue_cap_nanodollars"], plan["total_cap_nanodollars"])
        try:
            for position, issue in enumerate(issues):
                issue_id = issue["instance_id"]
                arms = list(MODELS)
                if position % 2:
                    arms.reverse()
                for arm in arms:
                    for number in range(1, plan["max_attempts"] + 1):
                        result = run_attempt(ledger, arm, issue, number, root, indexes / issue_id)
                        status = result["status"]
                        print(f"{arm} {issue_id} attempt {number} {status}", flush=True)
                        if status == "meter_error" or (
                            status in {"agent_error", "interrupted"} and not resume_after_error
                        ):
                            raise RuntimeError(f"Review {root / 'attempts' / arm / issue_id / str(number)}.")
                        if status == "budget_exhausted":
                            break
            write_json(root / "generation_complete.json", {"issues": len(issues)})
        finally:
            ledger.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--credentials-file", type=Path)
    parser.add_argument("--per-issue-usd", type=Decimal, required=True)
    parser.add_argument("--total-usd", type=Decimal, required=True, help="Overall cap including shared indexing")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--resume-after-error", action="store_true", help="Retain failed attempts and continue")
    parser.add_argument("--preflight", action="store_true", help="Check inputs locally without model calls")
    args = parser.parse_args()

    try:
        issues = cohort(args.limit, args.seed)
        requested_cap, overall_cap = map(nanodollars, (args.per_issue_usd, args.total_usd))
        pair_count = len(issues) * len(MODELS)
        if args.max_attempts < 1 or requested_cap * pair_count > overall_cap:
            raise ValueError("The requested caps must fit the overall budget, with a positive attempt limit.")
        index_ledger = args.index_dir / "index_usage.sqlite3"
        index_charges = read_requests(index_ledger) if index_ledger.is_file() else []
        index_actual = sum(row["actual"] or 0 for row in index_charges)
        index_pending = sum(row["reserved"] for row in index_charges if row["actual"] is None)
        total_cap = overall_cap - index_actual - index_pending
        issue_cap = min(requested_cap, total_cap // pair_count)
        if issue_cap <= 0:
            raise ValueError("No rollout budget remains after shared indexing.")
    except ValueError as error:
        parser.error(str(error))

    keys = credentials(args.credentials_file)
    missing = sorted(KEYS - keys.keys())
    print(f"{len(issues)} paired issues, ${usd(issue_cap)} per issue/model, ${usd(overall_cap)} overall")
    if index_charges:
        print(f"Shared indexing ${usd(index_actual)} metered and ${usd(index_pending)} held for uncertain calls.")
    indexes = {}
    bad_indexes = []
    for issue in issues:
        issue_id = issue["instance_id"]
        try:
            indexes[issue_id] = index_signature(args.index_dir / issue_id)
        except (OSError, KeyError, ValueError):
            bad_indexes.append(issue_id)
    if missing or bad_indexes:
        if missing:
            print(f"Missing credential variables {', '.join(missing)}.")
        if bad_indexes:
            print(f"Missing or invalid {EMBEDDINGS} indexes for {len(bad_indexes)} issues.")
        parser.exit(2, "Preflight stopped before any model calls.\n")
    if args.preflight:
        print("Local inputs passed preflight. No provider calls were made.")
        return

    plan = {
        "moatless_revision": MOATLESS_REVISION,
        "models": MODELS,
        "embedding_model": EMBEDDINGS,
        "rate_nanodollars_per_token": RATES,
        "issue_manifest_sha256": sha256(ISSUES),
        "issues": [row["instance_id"] for row in issues],
        "index_sha256": indexes,
        "seed": args.seed,
        "temperature": TEMPERATURE,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "max_attempts": args.max_attempts,
        "issue_cap_nanodollars": issue_cap,
        "total_cap_nanodollars": total_cap,
        "overall_cap_nanodollars": overall_cap,
        "index_metered_nanodollars": index_actual,
        "index_pending_nanodollars": index_pending,
    }
    os.environ.update(keys)
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    logging.disable(logging.CRITICAL)
    execute(
        plan, issues, args.run_dir.resolve(), args.index_dir.resolve(),
        resume_after_error=args.resume_after_error,
    )


if __name__ == "__main__":
    main()
