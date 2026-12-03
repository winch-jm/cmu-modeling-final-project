import unittest
import numpy as np

from evaluation_1000.e4_low_rank import response_basis, project_residual, compute_curves


class E4Tests(unittest.TestCase):
    def test_weighted_svd_captures_rank_two_signal(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(30, 2)) @ rng.normal(size=(2, 10))
        w = rng.uniform(.2, 1.5, size=30)
        basis, _ = response_basis(x, w, 2)
        np.testing.assert_allclose(project_residual(x, basis), x, atol=1e-8)

    def test_oracle_beats_mean_on_low_rank_signal(self):
        rng = np.random.default_rng(9)
        v = rng.normal(size=(2, 10))
        train = rng.normal(size=(40, 2)) @ v
        test = rng.normal(size=(12, 2)) @ v
        zeros_train = np.zeros_like(train)
        zeros_test = np.zeros_like(test)
        curves, _ = compute_curves(train, zeros_train, np.ones(40), test, zeros_test,
                                   np.ones(12), zeros_test, zeros_test, ranks=(2,))
        self.assertLess(curves.test_oracle_rmse.iloc[0], 1e-6)
        self.assertAlmostEqual(curves.test_projected_c_skill.iloc[0], 0, places=9)

    def test_zero_and_bad_weights_rejected(self):
        with self.assertRaises(ValueError):
            response_basis(np.ones((9, 5)), np.ones(9), 5)
        with self.assertRaises(ValueError):
            response_basis(np.ones((9, 5)), np.zeros(9), 2)


if __name__ == '__main__':
    unittest.main()
