import unittest

import numpy as np
import pandas as pd

from evaluation_1000.common import RunData, MODELS, CONDITIONS, weighted_mse
from evaluation_1000.e1_context import evaluate


class E1Tests(unittest.TestCase):
    def make_run(self):
        # The rows intentionally do not follow target/condition order.
        target = np.array(["b", "a", "a", "b", "b", "a"])
        condition = np.array(["Stim8hr", "Rest", "Stim48hr", "Rest", "Stim48hr", "Stim8hr"])
        offsets = {"Rest": 0., "Stim8hr": 2., "Stim48hr": 4.}
        mu = np.array([[offsets[c]] for c in condition])
        residual = np.array([[1.], [-1.], [-2.], [1.], [2.], [1.]])
        observed = mu + residual
        predictions = {"A": np.zeros_like(observed), "B": np.zeros_like(observed),
                       "C": mu.copy(), "D": observed.copy()}
        weights = np.ones(len(target))
        reported = []
        for model, pred in {"training_condition_mean": mu, **predictions}.items():
            for cond in ("All", *CONDITIONS):
                idx = np.ones(len(target), bool) if cond == "All" else condition == cond
                reported.append(dict(model=model, split="test", condition=cond,
                                     rmse=np.sqrt(weighted_mse(observed[idx], pred[idx], weights[idx]))))
        selected = {model: dict(ridge_strength=100, rank=4) for model in MODELS}
        return RunData("synthetic", "random_holdout", 2, None, target,
                       condition, weights, observed, mu, predictions,
                       pd.DataFrame(reported), selected, {"training_a", "training_b"},
                       {"a", "b"}, ["gene1"])

    def test_e1_audit_and_skills(self):
        run = self.make_run()
        overall, residual, interaction, selection, audit = evaluate(run, tolerance=1e-12)
        self.assertAlmostEqual(audit["max_saved_rmse_discrepancy"], 0)
        self.assertEqual(len(overall), 20)
        self.assertEqual(len(residual), 16)
        self.assertEqual(len(interaction), 8)
        self.assertEqual(len(selection), 4)
        self.assertAlmostEqual(float(residual.query("model == 'C' and condition == 'All'").iloc[0].skill_vs_mean), 0.)
        self.assertAlmostEqual(float(residual.query("model == 'D' and condition == 'All'").iloc[0].skill_vs_mean), 1.)
        self.assertTrue(np.allclose(interaction.query("model == 'C'").skill_vs_mean.to_numpy(), [0., 0.]))
        self.assertTrue(np.allclose(interaction.query("model == 'D'").skill_vs_mean.to_numpy(), [1., 1.]))

    def test_benchmark_mismatch_stops_the_run(self):
        run = self.make_run()
        run.reported_metrics.loc[0, "rmse"] += 0.01
        with self.assertRaisesRegex(ValueError, "Benchmark RMSE mismatch"):
            evaluate(run)


if __name__ == "__main__":
    unittest.main()
