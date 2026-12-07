"""Regression tests for the offline evaluation paths used in the report."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from extensions.steps import evaluate
from paper.coverage import pass_at_k
from paper.generate import summarize
from reproduce import verify_table


class ReplayTests(unittest.TestCase):
    def test_pass_at_k_samples_without_replacement(self):
        result = pass_at_k(np.array([5]), np.array([2]), np.array([0, 1, 2, 5]))
        np.testing.assert_allclose(result, [0, 0.4, 0.7, 1])

    def test_pass_at_k_rejects_misaligned_counts(self):
        with self.assertRaisesRegex(ValueError, "count per problem"):
            pass_at_k(np.array([5, 5]), np.array([2]), np.array([1, 2]))

    def test_hosted_summary_requires_each_planned_arm(self):
        first_arm = [{"problem_id": 1, "allocations": 1, "attempt": 0, "error": None}]
        self.assertEqual(summarize(first_arm, [1, 2]), [])

    def test_hosted_summary_rejects_duplicate_attempts(self):
        row = {"problem_id": 1, "allocations": 2, "attempt": 0, "error": None}
        with self.assertRaisesRegex(ValueError, "duplicate attempt"):
            summarize([row, row], [2])

    def test_step_replay_rejects_missing_prefix_scores(self):
        cohort = {"problems": [{"id": 1, "steps": ["First step", "Second step"]}]}
        score = {"margin": 1, "tokens": 10}
        scores = {method: {"scores": {"1": [score]}} for method in ("whole_solution", "step")}
        with self.assertRaisesRegex(ValueError, "score counts"):
            evaluate(cohort, scores)

    def test_replay_verification_checks_numbers_and_rows(self):
        with TemporaryDirectory() as directory:
            saved = Path(directory) / "saved.csv"
            replayed = saved.with_name("replayed.csv")
            saved.write_text("method,accuracy\nvote,0.85\n", encoding="utf-8")
            replayed.write_text("method,accuracy\nvote,0.8500000001\n", encoding="utf-8")
            verify_table(saved, replayed)
            replayed.write_text("method,accuracy\nvote,0.86\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different results"):
                verify_table(saved, replayed)
            replayed.write_text("method,accuracy\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different table shape"):
                verify_table(saved, replayed)


if __name__ == "__main__":
    unittest.main()
