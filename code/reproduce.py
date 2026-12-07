"""Recreate the bundled paper and extension results without model calls."""

import argparse
import csv
from itertools import zip_longest
from math import isclose
from pathlib import Path
import shutil
import subprocess
import sys

from common import ROOT


EXPERIMENTS = (
    ("paper", "paper/results", ("paper.coverage", "paper.selection")),
    ("budget", "results", ("evaluate.py",)),
    ("sampling", "extensions/results/sampling", ("extensions.sampling",)),
    ("steps", "extensions/results/steps", ("extensions.steps",)),
    ("swe_equal_budget", "extensions/swe_equal_budget/results", ("extensions.swe_equal_budget.archive",)),
)
HOSTED_RESULTS = ROOT / "extensions" / "results" / "hosted_allocation"


def run(output: Path, source: str, *options: str) -> None:
    entry = [source] if source.endswith(".py") else ["-m", source]
    subprocess.run(
        [sys.executable, *entry, "--output", str(output), *options],
        cwd=ROOT, check=True,
    )


def same_value(expected: str, actual: str) -> bool:
    if expected == actual:
        return True
    try:
        return isclose(float(expected), float(actual), rel_tol=1e-7, abs_tol=1e-9)
    except ValueError:
        return False


def verify_table(reference: Path, generated: Path) -> None:
    with reference.open(newline="", encoding="utf-8") as saved, generated.open(
        newline="", encoding="utf-8",
    ) as replayed:
        saved_rows, replayed_rows = csv.reader(saved), csv.reader(replayed)
        if next(saved_rows, None) != next(replayed_rows, None):
            raise ValueError(f"{generated} has different column names.")
        for line, (expected, actual) in enumerate(zip_longest(saved_rows, replayed_rows), 2):
            if expected is None or actual is None or len(expected) != len(actual):
                raise ValueError(f"{generated} has a different table shape at line {line}.")
            if any(not same_value(want, got) for want, got in zip(expected, actual)):
                raise ValueError(f"{generated} has different results at line {line}.")


def verify_results(reference: Path, generated: Path) -> int:
    from PIL import Image

    suffixes = {".csv", ".png"}
    expected = {path.name for path in reference.iterdir() if path.suffix in suffixes}
    actual = {path.name for path in generated.iterdir() if path.suffix in suffixes}
    if not expected or actual != expected:
        raise ValueError(f"{generated} has a different set of tables and plots than {reference}.")
    for name in sorted(expected):
        original, replayed = reference / name, generated / name
        if original.suffix == ".csv":
            verify_table(original, replayed)
        else:
            with Image.open(original) as saved, Image.open(replayed) as plot:
                if plot.format != "PNG" or plot.size != saved.size:
                    raise ValueError(f"{replayed} has a different plot format or size.")
                plot.verify()
    return len(expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced")
    parser.add_argument("--verify", action="store_true", help="Compare replayed tables and plots with the submission")
    args = parser.parse_args()
    output = args.output.resolve()
    recordings = [HOSTED_RESULTS / name for name in ("completions.jsonl", "run.json")]
    for record in recordings:
        if not record.is_file():
            parser.error(f"The submission is missing {record.relative_to(ROOT)}.")

    references = {output / name: ROOT / source for name, source, _ in EXPERIMENTS}
    destination = output / "hosted_allocation"
    references[destination] = HOSTED_RESULTS
    if args.verify and any(target.resolve() == reference.resolve() for target, reference in references.items()):
        parser.error("Choose a replay output directory outside the saved results.")

    for name, _, modules in EXPERIMENTS:
        for module in modules:
            run(output / name, module)
    destination.mkdir(parents=True, exist_ok=True)
    if destination.resolve() != HOSTED_RESULTS.resolve():
        for record in recordings:
            shutil.copyfile(record, destination / record.name)
    run(destination, "paper.generate", "--replay")

    if args.verify:
        checked = sum(verify_results(reference, target) for target, reference in references.items())
        print(f"Verified {checked} tables and plots against the submission.")
    print(f"Reproduced results in {output}")


if __name__ == "__main__":
    main()
