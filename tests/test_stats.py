import math
import unittest

import numpy as np
import pandas as pd

from aqfactor_eval.stats import (
    is_significant,
    multiple_testing_threshold,
    newey_west_mean_t,
    newey_west_slope_t,
    normal_two_sided_p,
    spearman_corr,
    zscore,
)


class StatsTests(unittest.TestCase):
    def test_newey_west_mean_matches_manual(self):
        rng = np.random.default_rng(7)
        x = 0.01 + rng.normal(0.0, 0.02, size=80)
        lag = 5
        n = len(x)
        e = x - x.mean()
        lr = float(e @ e) / n
        for l in range(1, lag + 1):
            w = 1.0 - l / (lag + 1.0)
            lr += 2.0 * w * float(e[:-l] @ e[l:]) / n
        expected = float(x.mean() / math.sqrt(lr / n))
        t, used = newey_west_mean_t(x, lag=lag, min_obs=30)
        self.assertEqual(used, n)
        self.assertAlmostEqual(t, expected, places=12)

    def test_newey_west_mean_guards_and_constant(self):
        t, n = newey_west_mean_t([0.05] * 5, min_obs=30)
        self.assertTrue(np.isnan(t))
        self.assertEqual(n, 5)
        # all finite after dropping NaN/inf
        x = np.array([0.1] * 35 + [np.nan, np.inf])
        t, n = newey_west_mean_t(x, lag=2, min_obs=30)
        self.assertEqual(n, 35)
        self.assertGreater(t, 100.0)

    def test_newey_west_slope_matches_ols(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=120)
        y = 2.0 + 3.0 * x + rng.normal(0.0, 0.5, size=120)
        slope, t, n = newey_west_slope_t(x, y, lag=0)
        self.assertEqual(n, 120)
        self.assertAlmostEqual(slope, 3.0, delta=0.15)
        self.assertTrue(math.isfinite(t))
        self.assertGreater(abs(t), 5.0)
        b = np.linalg.lstsq(np.column_stack([np.ones(120), x]), y, rcond=None)[0][1]
        self.assertAlmostEqual(slope, b, places=12)

    def test_newey_west_slope_guards(self):
        slope, t, n = newey_west_slope_t([1.0] * 35, [2.0] * 35, min_obs=30)
        self.assertTrue(np.isnan(slope))
        self.assertTrue(np.isnan(t))

    def test_spearman_matches_pandas_with_ties(self):
        rng = np.random.default_rng(3)
        a = rng.integers(0, 8, size=100).astype(float)
        b = a + rng.normal(0.0, 1.5, size=100)
        expected = float(pd.Series(a).corr(pd.Series(b), method="spearman"))
        self.assertAlmostEqual(spearman_corr(a, b, min_obs=30), expected, places=12)
        self.assertTrue(np.isnan(spearman_corr(a, b, min_obs=200)))
        self.assertTrue(np.isnan(spearman_corr(np.ones(50), np.arange(50.0), min_obs=30)))

    def test_multiple_testing_threshold(self):
        self.assertTrue(math.isnan(multiple_testing_threshold(1)))
        self.assertTrue(math.isnan(multiple_testing_threshold(0)))
        for n in (2, 6, 101, 1101):
            self.assertAlmostEqual(multiple_testing_threshold(n), math.sqrt(2 * math.log(n)),
                                   places=15)
        self.assertTrue(is_significant(2.5, 6))
        self.assertFalse(is_significant(1.5, 6))
        self.assertFalse(is_significant(float("nan"), 6))
        self.assertFalse(is_significant(100.0, 1))

    def test_normal_p_and_zscore(self):
        self.assertAlmostEqual(normal_two_sided_p(1.959963984540054), 0.05, places=6)
        self.assertTrue(math.isnan(normal_two_sided_p(float("nan"))))
        z = zscore([1.0, 2.0, 3.0])
        self.assertAlmostEqual(float(z.mean()), 0.0, places=12)
        self.assertAlmostEqual(float(z.std()), 1.0, places=12)
        np.testing.assert_allclose(zscore([5.0, 5.0, 5.0]), [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
