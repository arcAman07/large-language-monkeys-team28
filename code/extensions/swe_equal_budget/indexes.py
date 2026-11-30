"""Build one shared Moatless retrieval index per issue under a separate cap."""

import argparse
from contextlib import closing, contextmanager
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from struct import Struct
from tempfile import TemporaryDirectory
from unittest.mock import patch

from extensions.swe_equal_budget.accounting import EMBEDDINGS, Ledger, meter_requests, nanodollars, usd
from extensions.swe_equal_budget.live import checkout, cohort, credentials, index_signature, run_lock, write_json


@contextmanager
def cache_documents(path: Path):
    """Reuse byte-identical document embeddings across repository snapshots."""
    from llama_index.embeddings.voyageai import VoyageEmbedding

    vector_format = Struct("<1536f")
    request = VoyageEmbedding._get_embedding
    with closing(sqlite3.connect(path)) as database:
        database.execute("CREATE TABLE IF NOT EXISTS vectors (digest BLOB PRIMARY KEY, vector BLOB NOT NULL)")

        def lookup(model, texts: list[str], input_type: str) -> list[list[float]]:
            if input_type != "document":
                return request(model, texts, input_type)
            prefix = f"{model.model_name}:{model.truncation}\n"
            digests = [sha256((prefix + text).encode()).digest() for text in texts]
            distinct = dict(zip(digests, texts))
            placeholders = ",".join("?" for _ in distinct)
            saved = dict(database.execute(
                f"SELECT digest, vector FROM vectors WHERE digest IN ({placeholders})", tuple(distinct),
            ))
            missing = {key: text for key, text in distinct.items() if key not in saved}
            if missing:
                vectors = request(model, list(missing.values()), input_type)
                new = {key: vector_format.pack(*vector) for key, vector in zip(missing, vectors, strict=True)}
                with database:
                    database.executemany("INSERT INTO vectors VALUES (?, ?)", new.items())
                saved.update(new)
            return [list(vector_format.unpack(saved[key])) for key in digests]

        with patch.object(VoyageEmbedding, "_get_embedding", lookup):
            yield


def build(issues: list[dict], directory: Path, cap: int) -> None:
    from moatless.index.code_index import CodeIndex
    from moatless.index.settings import IndexSettings
    from moatless.repository import FileRepository

    with run_lock(directory):
        plan_path = directory / "build_plan.json"
        plan = {
            "issues": {row["instance_id"]: row["base_commit"] for row in issues},
            "embedding_model": EMBEDDINGS,
            "cap_nanodollars": cap,
        }
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError("The index directory already has a different build plan.")
        write_json(plan_path, plan)
        ledger = Ledger(directory / "index_usage.sqlite3", cap, cap)
        try:
            for issue in issues:
                issue_id = issue["instance_id"]
                destination = directory / issue_id
                if destination.exists():
                    index_signature(destination)
                    continue
                with checkout(issue, directory / "repo_cache") as repo, TemporaryDirectory(
                    dir=directory, prefix=".build-",
                ) as temporary:
                    target = Path(temporary) / "index"
                    with meter_requests(ledger, "index", issue_id, 1), cache_documents(
                        directory / "document_cache.sqlite3",
                    ):
                        index = CodeIndex(
                            file_repo=FileRepository(str(repo)),
                            settings=IndexSettings(embed_model=EMBEDDINGS),
                        )
                        index.run_ingestion(repo_path=str(repo))
                        index.persist(str(target))
                    index_signature(target)
                    target.rename(destination)
                print(f"Indexed {issue_id}", flush=True)
        finally:
            rows = ledger.rows()
            print(f"Shared index build usage cost ${usd(sum(row['actual'] or 0 for row in rows))}")
            ledger.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--credentials-file", type=Path)
    parser.add_argument("--total-usd", type=Decimal, required=True)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=28)
    args = parser.parse_args()
    key = credentials(args.credentials_file).get("VOYAGE_API_KEY")
    if not key:
        parser.error("Building the original index requires VOYAGE_API_KEY.")
    os.environ["VOYAGE_API_KEY"] = key
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    build(cohort(args.limit, args.seed), args.index_dir.resolve(), nanodollars(args.total_usd))


if __name__ == "__main__":
    main()
