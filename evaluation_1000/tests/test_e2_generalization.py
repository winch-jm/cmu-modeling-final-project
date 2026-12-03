"""Small, directly checkable cases for E2 subgroup metrics."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from evaluation_1000.e2_generalization import (load_novelty, novelty_quartiles,
    per_target_errors, pooled_groups, target_annotation)


class E2Tests(unittest.TestCase):
    def test_pooled_mse_before_skill(self):
        frame = pd.DataFrame([
            {"run_id": "random_00", "protocol": "random_holdout", "condition": "All",
             "go_category": "low", "n_profiles": 3, "total_profile_weight": 1.0,
             "mean_baseline_mse": 1.0, "observed_mse_vs_zero": 1.0,
             **{f"mse_{x}": 0.5 for x in "ABCD"}},
            {"run_id": "random_00", "protocol": "random_holdout", "condition": "All",
             "go_category": "low", "n_profiles": 3, "total_profile_weight": 3.0,
             "mean_baseline_mse": 9.0, "observed_mse_vs_zero": 9.0,
             **{f"mse_{x}": 9.0 for x in "ABCD"}},
        ])
        result = pooled_groups(frame, "go_category").iloc[0]
        self.assertAlmostEqual(result.baseline_mse, 7.0)
        self.assertAlmostEqual(result.skill_C, 1 - 6.875 / 7)
        self.assertEqual(result.n_targets, 2)

    def test_target_errors_use_exact_target_condition(self):
        run = SimpleNamespace(run_id="random_00", protocol="random_holdout",
            target=np.array(["t2", "t1", "t2", "t1", "t1", "t2"]),
            condition=np.array(["Rest", "Stim8hr", "Stim48hr", "Rest", "Stim48hr", "Stim8hr"]),
            test_ids={"t1", "t2"},
            observed=np.ones((6, 2)), means=np.zeros((6, 2)), weights=np.ones(6),
            predictions={m: np.zeros((6, 2)) for m in "ABCD"})
        metadata = pd.DataFrame({"go_category": ["low", "high"],
            "go_bp_slim_term_count": [1, 5], "leiden_cluster": [1, 2]}, index=["t1", "t2"])
        frame = per_target_errors(run, metadata)
        self.assertEqual(len(frame), 8)
        self.assertTrue((frame.mean_baseline_mse == 1).all())
        self.assertEqual(frame.query("condition == 'All'").n_profiles.tolist(), [3, 3])

    def test_novelty_accepts_similarity_and_rejects_mismatched_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_embedding_novelty.csv"
            pd.DataFrame({"target_contrast": ["a", "b"],
                          "nearest_training_cosine_similarity": [0.9, 0.7]}).to_csv(path, index=False)
            result = load_novelty(path, {"a", "b"})
            self.assertAlmostEqual(result.loc["a"], 0.1)
            with self.assertRaises(ValueError):
                load_novelty(path, {"a", "c"})

    def test_annotations_consistent_across_conditions(self):
        obs = pd.DataFrame({"target_contrast": ["a"] * 3 + ["b"] * 3,
             "go_breadth_category": ["low"] * 3 + ["high"] * 3,
             "go_bp_slim_term_count": [1] * 3 + [5] * 3,
             "leiden_cluster": [1] * 3 + [2] * 3})
        result = target_annotation(SimpleNamespace(obs=obs), {"a", "b"})
        self.assertEqual(result.loc["a", "go_category"], "low")
        obs.loc[1, "leiden_cluster"] = 3
        with self.assertRaises(ValueError):
            target_annotation(SimpleNamespace(obs=obs), {"a", "b"})

    def test_quartiles_group_by_target_not_condition(self):
        targets = [f"t{i}" for i in range(12)]
        frame = pd.DataFrame([{"run_id": "random_00", "target_contrast": t,
              "condition": c, "nearest_training_cosine_distance": i / 12}
             for i, t in enumerate(targets) for c in ("All", "Rest", "Stim8hr", "Stim48hr")])
        result = novelty_quartiles(frame)
        self.assertEqual(result.groupby("target_contrast").novelty_quartile.nunique().max(), 1)
        self.assertEqual(result.loc[result.target_contrast == "t0", "novelty_quartile"].iloc[0], "Q1_nearest")


if __name__ == "__main__":
    unittest.main()
