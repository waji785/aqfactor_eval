import math
import unittest

import numpy as np

from aqfactor_eval.evaluation import (
    cost_gate,
    evaluate_factor,
    evaluate_factor_series,
    evaluate_factor_table,
    net_of_cost,
)
from aqfactor_eval.panel import add_forward_returns
from aqfactor_eval.spec import TestSpec
from aqfactor_eval.synthetic import (
    factor_noise,
    make_synthetic_panel,
)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        panel = make_synthetic_panel(n_stocks=120, n_days=180, seed=2026)
        cls.panel = add_forward_returns(panel, horizons=[5, 20], primary_horizon=20)

    def test_net_of_cost_and_gate(self):
        self.assertAlmostEqual(net_of_cost(0.01, 0.5, 30.0), 0.0085, places=12)
        ok = cost_gate(0.01, 0.5, 30.0)
        self.assertTrue(ok["pass"])
        self.assertAlmostEqual(ok["net_return"], 0.0085, places=12)
        bad = cost_gate(0.001, 1.0, 30.0)
        self.assertFalse(bad["pass"])
        self.assertLess(bad["net_return"], 0)
        self.assertFalse(cost_gate(float("nan"), 0.5)["pass"])

    def test_evaluate_strong_synthetic_factor(self):
        ev = evaluate_factor(self.panel, "synth_signal",
                             spec=TestSpec(factor="synth_signal", n_tests=4))
        self.assertEqual(ev.error, "")
        self.assertAlmostEqual(ev.coverage, 1.0, places=12)
        st = ev.ic_stats
        self.assertGreater(st["n"], 100)
        self.assertGreater(st["ic"], 0.05)
        self.assertTrue(st["yearly_consistent"])
        self.assertTrue(ev.multiple_testing["pass_mt"])
        self.assertTrue(ev.multiple_testing["pass_ic"])
        self.assertGreater(ev.quantile["top_minus_bottom"], 0.0)
        self.assertGreater(ev.quantile["monotonicity"], 0.5)
        self.assertGreater(ev.autocorr["ac1"], 0.8)
        self.assertIn(ev.split_half["verdict"], ("stable", "one_half_only"))
        row = ev.ledger_row()
        for col in ("factor", "ic", "t_nw", "pass_ic", "coverage",
                    "quantile_monotonicity", "split_verdict"):
            self.assertIn(col, row)
        self.assertEqual(row["factor"], "synth_signal")

    def test_evaluate_noise_series_not_significant(self):
        series = factor_noise(self.panel)
        ev = evaluate_factor_series(
            self.panel, series, "noise",
            spec=TestSpec(factor="noise", n_tests=4),
        )
        self.assertEqual(ev.error, "")
        self.assertLess(abs(ev.ic_stats["ic"]), 0.08)
        self.assertFalse(ev.multiple_testing["pass_ic"])

    def test_evaluate_series_length_mismatch(self):
        with self.assertRaises(ValueError):
            evaluate_factor_series(self.panel, [1.0, 2.0], "bad")

    def test_evaluate_all_nan_has_error(self):
        ev = evaluate_factor_series(
            self.panel, np.full(len(self.panel), np.nan), "nan_factor",
            spec=TestSpec(factor="nan_factor", n_tests=2),
        )
        self.assertIn("no valid cross-sectional IC days", ev.error)
        self.assertEqual(ev.coverage, 0.0)
        self.assertIn("error", ev.ledger_row())

    def test_redundancy_fail_loud_and_boundary(self):
        panel = self.panel.copy()
        panel["f_copy"] = panel["synth_signal"] + 0.01 * np.random.default_rng(1).normal(
            size=len(panel)
        )
        # 2/2 present
        ev = evaluate_factor(panel, "synth_signal", ref_cols=["f_copy"])
        self.assertGreater(ev.redundancy["max_abs_corr"], 0.95)
        self.assertEqual(ev.redundancy["column"], "f_copy")
        # exactly 50% present: boundary does not raise
        ev2 = evaluate_factor(panel, "synth_signal", ref_cols=["f_copy", "missing_col"])
        self.assertEqual(ev2.redundancy["column"], "f_copy")
        # 1/3 present: fail loud
        with self.assertRaises(ValueError):
            evaluate_factor(panel, "synth_signal",
                            ref_cols=["f_copy", "missing_a", "missing_b"])

    def test_evaluate_factor_table(self):
        tbl = evaluate_factor_table(self.panel, ["synth_signal", "does_not_exist"])
        self.assertEqual(len(tbl), 2)
        self.assertEqual(int(tbl.loc[0, "n_tests"]), 2)
        self.assertTrue(bool(tbl.loc[0, "pass_ic"]))
        self.assertEqual(tbl.loc[1, "factor"], "does_not_exist")
        self.assertIn("KeyError", str(tbl.loc[1, "error"]))

    def test_evaluate_with_neutralization(self):
        spec = TestSpec(factor="synth_signal", n_tests=4, neutralization=True)
        ev = evaluate_factor(self.panel, "synth_signal", spec=spec)
        neu = ev.neutralization
        self.assertIn("neutral_ic", neu)
        self.assertTrue(math.isfinite(neu["neutral_ic"]))
        self.assertTrue(math.isfinite(neu["raw_ic"]))
        self.assertIn(neu["verdict"], ("retains_signal", "not_significant_after_neutral",
                                        "mostly_exposure"))

    def test_evaluate_missing_column_raises(self):
        with self.assertRaises(KeyError):
            evaluate_factor(self.panel, "not_a_column")

    def test_factor_evaluation_spec_roundtrip(self):
        spec = TestSpec(factor="synth_signal", fwd=20, min_n=100, n_tests=10)
        d = spec.to_dict()
        self.assertEqual(d["factor"], "synth_signal")
        self.assertEqual(d["n_tests"], 10)
        ev = evaluate_factor(self.panel, "synth_signal", spec=spec)
        self.assertEqual(ev.spec.n_tests, 10)


if __name__ == "__main__":
    unittest.main()
