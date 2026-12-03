import unittest

import numpy as np
import pandas as pd

from evaluation_1000.common import (interaction_indices, skill,
                                    train_condition_means, weighted_mse)


class MetricTests(unittest.TestCase):
    def test_weighted_mse_applies_sqrt_after_aggregation(self):
        actual = np.array([[0., 0.], [3., 4.]])
        pred = np.zeros_like(actual)
        self.assertAlmostEqual(weighted_mse(actual, pred, [3, 1]), 3.125)

    def test_zero_predictor_has_zero_skill(self):
        y = np.array([[1., 2.], [3., -1.]])
        val, _, _ = skill(y, np.zeros_like(y), [1, 2])
        self.assertAlmostEqual(val, 0)
        val, _, _ = skill(y, y, [1, 2])
        self.assertAlmostEqual(val, 1)

    def test_train_means_use_weights_and_conditions(self):
        obs = pd.DataFrame({"culture_condition": ["Rest", "Rest", "Stim8hr", "Stim8hr", "Stim48hr", "Stim48hr"],
                            "profile_weight": [1, 3, 2, 2, 1, 1]})
        y = np.array([[0], [4], [2], [6], [5], [7]], dtype=float)
        means = train_condition_means(y, obs)
        self.assertAlmostEqual(means["Rest"][0], 3)
        self.assertAlmostEqual(means["Stim8hr"][0], 4)
        self.assertAlmostEqual(means["Stim48hr"][0], 6)

    def test_interaction_uses_target_ids_not_row_order(self):
        targets = ["b", "a", "a", "b", "a", "b"]
        conditions = ["Rest", "Stim8hr", "Rest", "Stim48hr", "Stim48hr", "Stim8hr"]
        stim, rest = interaction_indices(targets, conditions, "Stim48hr")
        self.assertEqual(stim.tolist(), [4, 3])
        self.assertEqual(rest.tolist(), [2, 0])

    def test_duplicate_target_condition_fails(self):
        with self.assertRaises(ValueError):
            interaction_indices(["a", "a"], ["Rest", "Rest"], "Stim8hr")


if __name__ == "__main__":
    unittest.main()
