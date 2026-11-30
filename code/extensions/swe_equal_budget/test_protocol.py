"""Regression checks for paired cohorts, provider accounting, and grading output."""

import csv
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

from common import read_gzip_json, sha256
from extensions.swe_equal_budget.accounting import (
    MODELS, BudgetExceeded, Ledger, cost, meter_requests, nanodollars, normalize_usage,
)
from extensions.swe_equal_budget.archive import ROOT, analyze
from extensions.swe_equal_budget.grade import execute_grader, summarize
from extensions.swe_equal_budget.live import cohort, write_json


class ProtocolTests(unittest.TestCase):
    def test_historical_counts_and_matching_pilot(self):
        totals, caps, _ = analyze(read_gzip_json(ROOT / "data" / "archive.json.gz"))
        expected = {("gpt4o", "0.10"): 46, ("claude", "0.10"): 30, ("gpt4o", "0.25"): 67, ("claude", "0.25"): 79}
        self.assertEqual({(r["arm"], r["cap_usd_per_issue"]): r["affordable_resolutions"]
                          for r in caps if r["cap_usd_per_issue"] in {"0.10", "0.25"}}, expected)
        self.assertTrue(all(row["paired_issues"] == 290 for row in totals))
        self.assertEqual(cohort(20, 28), cohort(300, 28)[:20])

    def test_cache_charges(self):
        gpt = MODELS["gpt4o"]
        tokens = normalize_usage(gpt, {
            "prompt_tokens": 2000, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 1000},
        })
        self.assertEqual(cost(gpt, tokens), 4_050_000)

        claude = MODELS["claude"]
        tokens = normalize_usage(claude, {
            "input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 18,
            "cache_creation_input_tokens": 230,
            "cache_creation": {"ephemeral_1h_input_tokens": 80, "ephemeral_5m_input_tokens": 150},
        })
        self.assertEqual(cost(claude, tokens), 2_097_900)

    def test_reservation_before_send_and_ambiguous_request(self):
        import httpx

        model = MODELS["gpt4o"]
        cap = nanodollars(Decimal("0.02"))
        calls = []

        def provider(request):
            calls.append(request)
            if len(calls) == 2:
                raise httpx.ReadTimeout("fixture timeout")
            return httpx.Response(200, headers={"x-request-id": "fixture-1"}, json={
                "model": model, "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            })

        with tempfile.TemporaryDirectory() as temporary:
            ledger = Ledger(Path(temporary) / "usage.sqlite3", cap, cap)
            try:
                with httpx.Client(transport=httpx.MockTransport(provider)) as client, meter_requests(
                    ledger, "gpt4o", "issue", 1,
                ):
                    request = {
                        "url": "https://api.openai.com/v1/chat/completions",
                        "json": {"model": model, "max_tokens": 1000, "messages": []},
                    }
                    client.post(**request)
                    with self.assertRaises(httpx.ReadTimeout):
                        client.post(**request)
                    with self.assertRaises(BudgetExceeded):
                        client.post(**request)
                rows = ledger.rows()
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]["actual"], 750_000)
                self.assertEqual(rows[0]["provider_id"], "fixture-1")
                self.assertIsNone(rows[1]["actual"])
                self.assertEqual(len(calls), 2)
            finally:
                ledger.close()

    def test_grading_keeps_the_planned_denominator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Ledger(root / "usage.sqlite3", 1000, 4000).close()
            model = MODELS["gpt4o"]
            row = {"instance_id": "one", "model_name_or_path": model, "model_patch": "fixture diff"}
            write_json(root / "attempts/gpt4o/one/1/result.json", {
                "instance_id": "one", "model_patch": row["model_patch"], "status": "finished",
            })
            self.assertEqual(execute_grader(root, [row], "gpt4o", 1, 1, False), {})
            run_id = f"team28-gpt4o-1-{sha256(root / 'grading/gpt4o-1.jsonl')[:16]}"
            write_json(root / "grading" / f"{model}.{run_id}.json", {
                "resolved_ids": ["one"], "unresolved_ids": [], "error_ids": [],
            })
            summarize(root, {"models": MODELS, "issues": ["one", "two"], "max_attempts": 1}, workers=1, execute=False)
            with (root / "summary.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["observed_any_solve_rate"], "0.5")
            self.assertEqual(rows[0]["issues_with_pending_or_failed_evaluation"], "1")
            self.assertEqual(rows[1]["planned_issues"], "2")


if __name__ == "__main__":
    unittest.main()
