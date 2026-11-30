"""Shared answer parsing and replay file handling."""

import csv
import gzip
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
DEFAULT_POOL = ROOT / "data" / "gsm8k_replay.json.gz"
DEFAULT_SCORES = ROOT / "data" / "qwen_scores.json.gz"
GSM8K_ANSWER = re.compile(r"#### (-?[$0-9.,]+)")


def final_answer(text: str) -> str | None:
    """Read the first GSM8K answer marker and group equivalent decimal values."""
    match = GSM8K_ANSWER.search(text)
    if match is None:
        return None
    number = match[1].replace(",", "").replace("$", "").removesuffix(".")
    try:
        value = Decimal(number)
    except InvalidOperation:
        return None
    if value == 0:
        return "0"
    normalized = format(value, "f")
    return normalized.rstrip("0").rstrip(".") if "." in normalized else normalized


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_gzip_json(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_gzip_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as output:
                payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                output.write((payload + "\n").encode("utf-8"))
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
