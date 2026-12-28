import unittest

import numpy as np
import pandas as pd

from aqfactor_eval.metrics import (
    daily_rank_ic,
    daily_rank_ic_reference,
    horizon_ic_table,
    ic_stats,
    max_correlation_with,
    quantile_group_returns,
    quantile_summary,
    rank_autocorrelation,
    split_half_oos,
)
from aqfactor_eval.panel import add_forward_returns
from aqfactor_eval.synthetic import make_synthetic_panel


def _long_panel(values: np.ndarray, dates=None, codes=None, cols=None) -> pd.DataFrame:
    T, N = values.shape[:2]
    dates = pd.bdate_range("2023-01-02", periods=T) if dates is None else dates
    codes = [f"{i + 1:06d}" for i in range(N)] if codes is None else codes
    data = {
        "stock_code": np.repeat(np.asarray(codes, dtype=object), T),
        "trade_date": np.tile(pd.DatetimeIndex(dates).to_numpy(), N),
    }
    if values.ndim == 2:
        data[cols[0] if cols else "x"] = values.T.reshape(-1)
    else:
        for j, c in enumerate(cols or []):
            data[c] = values[:, :, j].T.reshape(-1)
    d = pd.DataFrame(data)
    return d.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)


class MetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.T, cls.N = 70, 120
        cls.factor = rng.normal(size=(cls.T, cls.N))
        cls.fwd = 0.02 * cls.factor + rng.normal(0.0, 0.05, size=(cls.T, cls.N))
        cls.panel = _long_panel(cls.factor, cols=["f"])
        cls.panel["fwd_ret"] = cls.fwd.T.reshape(-1)
        cls.panel = cls.panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    def test_daily_rank_ic_matches_reference(self):
        ics, dates = daily_rank_ic(self.panel, "f", "fwd_ret", min_n=100, min_finite=50)
        ref_ics, ref_dates = daily_rank_ic_reference(
            self.panel, "f", "fwd_ret", min_n=100, min_finite=50
        )
        self.assertEqual(len(ics), self.T)
        self.assertEqual(len(ics), len(ref_ics))
        self.assertTrue(dates.equals(ref_dates))
        np.testing.assert_allclose(ics, ref_ics, atol=1e-12, rtol=1e-12)
        self.assertGreater(float(np.mean(ics)), 0.2)

    def test_daily_rank_ic_two_stage_guards(self):
        panel = self.panel.copy()
        # Two dates: date 1 has 120 notna but only 20 finite values.
        dates = sorted(panel["trade_date"].unique())
        d0, d1 = dates[0], dates[1]
        m0 = panel["trade_date"] == d0
        panel.loc[m0, "f"] = np.inf
        finite_idx = panel.index[m0][:20]
        panel.loc[finite_idx, "f"] = np.linspace(-1, 1, len(finite_idx))
        # min_n guard: drop a day with only 99 rows by making it a two-row date.
        panel = panel[(panel["trade_date"] != d1) | (panel.groupby("trade_date").cumcount() < 99)]
        ics, ds = daily_rank_ic(panel, "f", "fwd_ret", min_n=100, min_finite=50)
        ref_ics, ref_ds = daily_rank_ic_reference(
            panel, "f", "fwd_ret", min_n=100, min_finite=50
        )
        self.assertNotIn(pd.Timestamp(d0), set(ds))
        self.assertNotIn(pd.Timestamp(d1), set(ds))
        np.testing.assert_allclose(ics, ref_ics, atol=1e-12)
        self.assertTrue(ds.equals(ref_ds))

    def test_daily_rank_ic_direction(self):
        panel = self.panel.copy()
        panel["f_neg"] = -panel["f"]
        ics, _ = daily_rank_ic(panel, "f_neg", "fwd_ret", min_n=100, min_finite=50)
        self.assertLess(float(np.mean(ics)), -0.2)

    def test_ic_stats_fields(self):
        dates = pd.date_range("2022-11-01", periods=80, freq="B")
        ics = np.concatenate([np.full(40, 0.03), np.full(40, 0.01)])
        st = ic_stats(ics, dates, fwd=20, recent_window=20)
        self.assertEqual(st["n"], 80)
        self.assertAlmostEqual(st["ic"], 0.02, places=12)
        self.assertAlmostEqual(st["positive_rate"], 1.0, places=12)
        self.assertAlmostEqual(st["icir"], 0.02 / np.std(ics, ddof=1), places=12)
        self.assertTrue(np.isfinite(st["t_nw"]))
        self.assertTrue(0.0 <= st["p_nw"] <= 1.0)
        self.assertEqual(st["n_years"], 2)
        self.assertEqual(st["positive_years"], 2)
        self.assertTrue(st["yearly_consistent"])
        self.assertAlmostEqual(st["recent_ic"], 0.01, places=12)
        empty = ic_stats([])
        self.assertEqual(empty["n"], 0)
        self.assertFalse(empty["yearly_consistent"])
        # Four years with 2 positive / 2 negative -> not yearly-consistent.
        mdates = pd.to_datetime([f"{y}-{m:02d}-28" for y in range(2020, 2024)
                                 for m in range(1, 13)])
        vals = np.concatenate([np.full(24, 0.02), np.full(24, -0.02)])
        st2 = ic_stats(vals, mdates, fwd=20)
        self.assertEqual(st2["n_years"], 4)
        self.assertEqual(st2["positive_years"], 2)
        self.assertFalse(st2["yearly_consistent"])

    def test_quantile_group_returns_monotonic(self):
        T, N = 10, 100
        fac = np.tile(np.arange(N, dtype=float), (T, 1))
        fwd = fac / 100.0
        panel = _long_panel(fac, cols=["f"])
        panel["fwd_ret"] = fwd.T.reshape(-1)
        panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
        gm = quantile_group_returns(panel, "f", "fwd_ret", q=5, min_n=100)
        self.assertEqual(len(gm), 5)
        self.assertTrue(np.isfinite(gm.to_numpy()).all())
        for i in range(4):
            self.assertLess(gm.iloc[i], gm.iloc[i + 1])
        summary = quantile_summary(panel, "f", "fwd_ret", q=5, min_n=100)
        self.assertGreater(summary["monotonicity"], 0.999)
        self.assertGreater(summary["top_minus_bottom"], 0.5)
        self.assertEqual(summary["n_days"], T)

    def test_quantile_ties_and_insufficient_days(self):
        T, N = 5, 100
        fac = np.ones((T, N))      # all tied -> rank(method="first") still yields q buckets
        fwd = np.arange(T * N, dtype=float).reshape(T, N) / 10000.0
        panel = _long_panel(fac, cols=["f"])
        panel["fwd_ret"] = fwd.T.reshape(-1)
        panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
        gm = quantile_group_returns(panel, "f", "fwd_ret", q=5, min_n=100)
        self.assertEqual(len(gm), 5)
        self.assertTrue(np.isfinite(gm.to_numpy()).all())
        empty = quantile_summary(panel, "f", "fwd_ret", q=5, min_n=1000)
        self.assertEqual(empty["n_days"], 0)
        self.assertTrue(np.isnan(empty["monotonicity"]))
        with self.assertRaises(ValueError):
            quantile_group_returns(panel, "f", "fwd_ret", q=1, min_n=100)

    def test_rank_autocorrelation(self):
        rng = np.random.default_rng(5)
        T, N = 45, 120
        base = np.arange(N, dtype=float)
        high = np.tile(base, (T, 1)) + rng.normal(0, 0.05, size=(T, N))
        low = rng.normal(size=(T, N))
        panel = _long_panel(high, cols=["high"])
        panel["low"] = low.T.reshape(-1)
        panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
        ac_high = rank_autocorrelation(panel, "high", min_obs=50)
        ac_low = rank_autocorrelation(panel, "low", min_obs=50)
        self.assertGreater(ac_high["ac1"], 0.95)
        self.assertEqual(ac_high["n_pairs"], T - 1)
        self.assertLess(ac_low["ac1"], 0.35)
        self.assertEqual(ac_low["n_pairs"], T - 1)

    def test_max_correlation_with(self):
        rng = np.random.default_rng(8)
        T, N = 60, 120
        f1 = rng.normal(size=(T, N))
        f2 = f1 + rng.normal(0.0, 0.02, size=(T, N))
        f3 = rng.normal(size=(T, N))
        panel = _long_panel(f1, cols=["f1"])
        panel["f2"] = f2.T.reshape(-1)
        panel["f3"] = f3.T.reshape(-1)
        panel = panel.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)
        res = max_correlation_with(panel, "f1", ["f2", "f3"], min_n=500)
        self.assertEqual(res["column"], "f2")
        self.assertGreater(res["max_abs_corr"], 0.95)
        self.assertEqual(res["checked_columns"], 2)
        # exactly 50% present -> no raise (boundary is strict <)
        res2 = max_correlation_with(panel, "f1", ["f2", "f3", "m1", "m2"], min_n=500)
        self.assertEqual(res2["column"], "f2")
        # only 1/3 present -> fail loud
        with self.assertRaises(ValueError) as ctx:
            max_correlation_with(panel, "f1", ["f2", "m1", "m2"], min_n=500)
        self.assertIn("/3", str(ctx.exception))
        empty = max_correlation_with(panel, "f1", [])
        self.assertTrue(np.isnan(empty["max_abs_corr"]))
        self.assertIsNone(empty["column"])

    def test_split_half_oos(self):
        rng = np.random.default_rng(9)
        stable = 0.03 + rng.normal(0.0, 0.005, size=180)
        r = split_half_oos(stable, fwd=20, min_days=60)
        self.assertEqual(r["verdict"], "stable")
        self.assertGreater(r["symmetry"], 0.75)
        flip = np.concatenate([0.03 + rng.normal(0, 0.003, 90),
                               -0.03 + rng.normal(0, 0.003, 90)])
        self.assertEqual(split_half_oos(flip, fwd=20, min_days=60)["verdict"], "sign_flip")
        one_half = np.concatenate([np.full(90, 0.05), np.full(90, 0.005)])
        self.assertEqual(split_half_oos(one_half, fwd=20, min_days=60)["verdict"],
                         "one_half_only")
        short = split_half_oos(np.ones(50) * 0.02, fwd=20, min_days=60)
        self.assertEqual(short["verdict"], "insufficient")

    def test_horizon_ic_table(self):
        panel = make_synthetic_panel(n_stocks=130, n_days=100, seed=77)
        panel = add_forward_returns(panel, horizons=[1, 5, 20], primary_horizon=20)
        tbl = horizon_ic_table(panel, "synth_signal", horizons=[1, 5, 20])
        self.assertEqual(tbl["horizon"].tolist(), [1, 5, 20])
        self.assertEqual(len(tbl), 3)
        self.assertTrue(tbl["n_days"].notna().all())
        self.assertTrue((tbl["n_days"] > 50).all())
        self.assertTrue(np.isfinite(tbl["ic"]).all())


if __name__ == "__main__":
    unittest.main()
