import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from evaluation_1000.e3_data_scarcity import check_family_run, paired_model_differences, SIZES


class LearningCurveTests(unittest.TestCase):
    def fake_run(self, size, changed=False):
        targets = np.array(["p1", "p1", "p1"])
        conditions = np.array(["Rest", "Stim8hr", "Stim48hr"])
        y = np.array([[1.0], [2.0], [3.0]])
        if changed:
            y[-1, 0] = 99.0
        return SimpleNamespace(
            run_id=f"learning_00_n{size:03d}", protocol="training_size",
            training_size=size, training_ids={f"gene_{i}" for i in range(size)},
            test_ids={"p1"}, target=targets, condition=conditions,
            response_genes=["g1"], observed=y, weights=np.ones(3),
        )

    def test_five_nested_sizes(self):
        families = {}
        for size in SIZES:
            check_family_run(self.fake_run(size), families)
        self.assertEqual(families["learning_00"]["sizes"], list(SIZES))

    def test_changed_test_response_rejected(self):
        families = {}
        check_family_run(self.fake_run(25), families)
        with self.assertRaisesRegex(ValueError, "Observed test responses changed"):
            check_family_run(self.fake_run(50, changed=True), families)

    def test_parent_paired_comparisons(self):
        frame = pd.DataFrame([
            dict(parent="learning_00", training_size=25, condition="All",
                 model=model, rmse=rmse)
            for model, rmse in (("A", 0.5), ("B", 0.6), ("C", 0.4), ("D", 0.45),
                                ("training_condition_mean", 0.41))
        ])
        paired = paired_model_differences(frame).set_index("comparison")
        self.assertAlmostEqual(paired.loc["A-C", "rmse_improvement"], 0.1)
        self.assertAlmostEqual(paired.loc["C-D", "rmse_improvement"], -0.05)


if __name__ == "__main__":
    unittest.main()
