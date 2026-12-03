"""Check figure-input validation before loading full benchmark summaries."""

import unittest

import pandas as pd

from evaluation_1000.make_figures import check_rows, paired_rmse_improvements


class FigureValidationTests(unittest.TestCase):
    def test_complete_and_unique_rows(self):
        frame = pd.DataFrame([
            {"run_id": "r1", "model": "C", "condition": "All", "rmse": 0.4},
            {"run_id": "r1", "model": "D", "condition": "All", "rmse": 0.5},
        ])
        check_rows(frame, {"r1"}, ("C", "D"), ("All",), "toy")

    def test_missing_row_rejected(self):
        frame = pd.DataFrame([{"run_id": "r1", "model": "C", "condition": "All", "rmse": 0.4}])
        with self.assertRaisesRegex(ValueError, "row mismatch"):
            check_rows(frame, {"r1"}, ("C", "D"), ("All",), "toy")

    def test_paired_improvements_use_same_split(self):
        rows = []
        for run, a, c in (("random_00", 0.6, 0.4), ("random_01", 0.2, 0.3)):
            for model, rmse in (("training_condition_mean", 0.41), ("A", a),
                                ("B", a + 0.02), ("C", c), ("D", c + 0.01)):
                rows.append({"run_id": run, "protocol": "random_holdout",
                             "model": model, "condition": "All", "rmse": rmse})
        gains = paired_rmse_improvements(pd.DataFrame(rows))
        self.assertAlmostEqual(gains["A to C"].mean(), 0.05)
        self.assertAlmostEqual(gains["B to D"].mean(), 0.06)
        self.assertAlmostEqual(gains["Mean to C"].mean(), 0.06)

    def test_repeated_row_rejected(self):
        frame = pd.DataFrame([{"run_id": "r1", "model": "C", "condition": "All", "rmse": 0.4}] * 2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            check_rows(frame, {"r1"}, ("C",), ("All",), "toy")


if __name__ == "__main__":
    unittest.main()
