"""Meter provider-reported usage and reserve funds before each HTTP request."""

from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch
from urllib.parse import urlsplit


MODELS = {"gpt4o": "gpt-4o-2024-08-06", "claude": "claude-sonnet-4-6"}
EMBEDDINGS = "voyage-code-2"
# Integer nanodollars per token, computed from the standard provider rates.
RATES = {
    MODELS["gpt4o"]: {"input": 2500, "output": 10000, "cache_read": 1250},
    MODELS["claude"]: {
        "input": 3000, "output": 15000, "cache_read": 300,
        "cache_write_5m": 3750, "cache_write_1h": 6000,
    },
    EMBEDDINGS: {"input": 120},
}
ROUTES = {
    ("api.openai.com", "/v1/chat/completions"): {MODELS["gpt4o"]},
    ("api.anthropic.com", "/v1/messages"): {MODELS["claude"]},
    ("api.voyageai.com", "/v1/embeddings"): {EMBEDDINGS},
}
REJECTED_WITHOUT_USAGE = {400, 401, 403, 404, 413, 422, 429}
NANOS_PER_DOLLAR = 1_000_000_000


class BudgetExceeded(RuntimeError):
    """The request reservation would exceed a configured budget."""


class MeteringError(RuntimeError):
    """The request or its provider response could not be safely metered."""


def usd(amount: int) -> str:
    return f"{Decimal(amount) / NANOS_PER_DOLLAR:.9f}"


def nanodollars(value: Decimal) -> int:
    amount = value * NANOS_PER_DOLLAR
    if not amount.is_finite() or amount <= 0 or amount != amount.to_integral_value():
        raise ValueError("Specify a positive USD amount with up to nine decimal places.")
    return int(amount)


def normalize_usage(model: str, usage: dict) -> dict:
    if model == EMBEDDINGS:
        tokens = {"input": usage["total_tokens"]}
    elif model == MODELS["gpt4o"]:
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        tokens = {
            "input": usage["prompt_tokens"] - cached,
            "output": usage["completion_tokens"],
            "cache_read": cached,
        }
    else:
        write_tokens = usage.get("cache_creation_input_tokens", 0)
        breakdown = usage.get("cache_creation")
        long_write_tokens = breakdown["ephemeral_1h_input_tokens"] if breakdown else 0
        tokens = {
            "input": usage["input_tokens"],
            "output": usage["output_tokens"],
            "cache_read": usage.get("cache_read_input_tokens", 0),
            "cache_write_5m": write_tokens - long_write_tokens,
            "cache_write_1h": long_write_tokens,
        }
    if any(type(value) is not int or value < 0 for value in tokens.values()):
        raise MeteringError("The provider returned invalid token counts.")
    return tokens


def cost(model: str, tokens: dict) -> int:
    return sum(RATES[model][kind] * count for kind, count in tokens.items())


def reservation(model: str, body: dict) -> int:
    # Use UTF-8 bytes plus an allowance for provider-side message framing.
    # The largest input rate covers cache writes and the full output limit is held.
    data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    rates = RATES[model]
    input_rate = rates["input"]
    if b'"cache_control"' in data:
        input_rate = max(rate for kind, rate in rates.items() if kind != "output")
    if model == EMBEDDINGS:
        return (len(data) + 1024) * input_rate
    output_limit = body.get("max_completion_tokens", body.get("max_tokens"))
    if type(output_limit) is not int or not 0 < output_limit <= 1000:
        raise MeteringError("Generation requests must have a 1–1,000 token output limit.")
    if body.get("stream") or body.get("n", 1) != 1:
        raise MeteringError("Only a single non-streaming completion can be metered.")
    return (len(data) + 1024) * input_rate + output_limit * rates["output"]


class Ledger:
    def __init__(self, path: Path, issue_cap: int, total_cap: int):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.issue_cap = issue_cap
        self.total_cap = total_cap
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY,
                arm TEXT NOT NULL,
                issue_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                model TEXT NOT NULL,
                reserved INTEGER NOT NULL,
                actual INTEGER,
                http_status INTEGER,
                provider_id TEXT,
                tokens TEXT,
                recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.db.execute("CREATE INDEX IF NOT EXISTS by_pair ON requests (arm, issue_id)")

    def close(self) -> None:
        self.db.close()

    def remaining(self, arm: str, issue_id: str) -> int:
        per_issue = self.db.execute(
            "SELECT COALESCE(SUM(COALESCE(actual, reserved)), 0) FROM requests WHERE arm=? AND issue_id=?",
            (arm, issue_id),
        ).fetchone()[0]
        return self.issue_cap - per_issue

    def reserve(self, arm: str, issue_id: str, attempt: int, model: str, amount: int) -> int:
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("SELECT 1 FROM requests WHERE actual > reserved LIMIT 1").fetchone():
                raise MeteringError("Provider usage exceeded a reservation. Review the ledger before continuing.")
            committed = self.db.execute(
                "SELECT COALESCE(SUM(COALESCE(actual, reserved)), 0) FROM requests"
            ).fetchone()[0]
            if amount > min(self.total_cap - committed, self.remaining(arm, issue_id)):
                raise BudgetExceeded("The next request does not fit the remaining cap.")
            result = self.db.execute(
                "INSERT INTO requests (arm, issue_id, attempt, model, reserved) VALUES (?, ?, ?, ?, ?)",
                (arm, issue_id, attempt, model, amount),
            )
            return result.lastrowid

    def settle(self, ticket: int, model: str, held: int, response) -> None:
        actual, tokens = None, None
        provider_id = response.headers.get("x-request-id") or response.headers.get("request-id")
        try:
            try:
                data = response.json()
            except ValueError:
                data = {}
            if data.get("usage") is not None:
                if data.get("model", model) != model:
                    raise MeteringError("The provider returned a different model than requested.")
                tokens = normalize_usage(model, data["usage"])
                actual = cost(model, tokens)
            elif response.status_code in REJECTED_WITHOUT_USAGE:
                actual = 0
            elif 200 <= response.status_code < 300:
                raise MeteringError("A successful provider response omitted token usage.")
        finally:
            with self.db:
                self.db.execute(
                    "UPDATE requests SET actual=?, http_status=?, provider_id=?, tokens=? WHERE id=?",
                    (actual, response.status_code, provider_id, json.dumps(tokens), ticket),
                )
        if actual is not None and actual > held:
            raise MeteringError("The provider reported usage above the pre-request reservation.")

    def rows(self) -> list[dict]:
        return [dict(row) for row in self.db.execute("SELECT * FROM requests ORDER BY id")]


def read_requests(path: Path) -> list[dict]:
    database = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        database.row_factory = sqlite3.Row
        return [dict(row) for row in database.execute("SELECT * FROM requests ORDER BY id")]
    finally:
        database.close()


@dataclass
class MeterState:
    budget_exhausted: bool = False
    invalid_usage: bool = False


@contextmanager
def meter_requests(ledger: Ledger, arm: str, issue_id: str, attempt: int):
    """Instrument the synchronous SDK transports used by the pinned Moatless release."""
    import httpx
    import requests

    model_send = httpx.Client.send
    voyage_send = requests.Session.send
    state = MeterState()

    def metered_send(send, client, request, payload, options):
        endpoint = urlsplit(str(request.url))
        if request.method == "GET" and endpoint.path != "/v1/embeddings":
            return send(client, request, **options)
        try:
            if state.budget_exhausted:
                raise BudgetExceeded("The attempt has already reached its budget.")
            if state.invalid_usage:
                raise MeteringError("The attempt has a metering error.")
            allowed = ROUTES.get((endpoint.hostname, endpoint.path))
            if endpoint.scheme != "https" or request.method != "POST" or allowed is None:
                raise MeteringError("An unmetered HTTP endpoint was requested.")
            body = json.loads(payload)
            model = body["model"]
            if model not in allowed or model not in {MODELS.get(arm), EMBEDDINGS}:
                raise MeteringError("A model outside the configured experiment arm was requested.")
            held = reservation(model, body)
            ticket = ledger.reserve(arm, issue_id, attempt, model, held)
            response = send(client, request, **options)
            if isinstance(response, httpx.Response):
                response.read()
            ledger.settle(ticket, model, held, response)
        except BudgetExceeded:
            state.budget_exhausted = True
            raise
        except (MeteringError, KeyError, TypeError, ValueError):
            state.invalid_usage = True
            raise
        return response

    def send_httpx(client, request, **options):
        options["follow_redirects"] = False
        return metered_send(model_send, client, request, request.read(), options)

    def send_requests(client, request, **options):
        options["allow_redirects"] = False
        return metered_send(voyage_send, client, request, request.body, options)

    with patch.object(httpx.Client, "send", send_httpx), patch.object(requests.Session, "send", send_requests):
        yield state
