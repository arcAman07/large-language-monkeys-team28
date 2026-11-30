"""Recreate the bundled paper and extension results without model calls."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from common import ROOT


def run(output: Path, source: str, *options: str) -> None:
    entry = [source] if source.endswith(".py") else ["-m", source]
    subprocess.run(
        [sys.executable, *entry, "--output", str(output), *options],
        cwd=ROOT, check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced")
    args = parser.parse_args()
    output = args.output.resolve()
    run(output / "paper", "paper.coverage")
    run(output / "paper", "paper.selection")
    run(output / "budget", "evaluate.py")
    run(output / "sampling", "extensions.sampling")
    run(output / "steps", "extensions.steps")
    run(output / "swe_equal_budget", "extensions.swe_equal_budget.archive")

    source = ROOT / "extensions" / "results" / "hosted_allocation"
    if (source / "completions.jsonl").is_file():
        destination = output / "hosted_allocation"
        destination.mkdir(parents=True, exist_ok=True)
        if source != destination:
            for name in ("completions.jsonl", "run.json"):
                shutil.copyfile(source / name, destination / name)
        run(destination, "paper.generate", "--replay")
    print(f"Reproduced results in {output}")


if __name__ == "__main__":
    main()
