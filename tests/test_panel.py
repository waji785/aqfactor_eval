import unittest

import numpy as np
import pandas as pd

from aqfactor_eval.panel import (
    add_forward_returns,
    forward_return,
    normalize_panel,
    panel_summary,
)


class PanelTests(unittest.TestCase):
    def test_normalize_aliases_and_sorting(self):
        raw = pd.DataFrame({
            "code": ["2.SZ", "1.SZ", "1.SZ"],
            "Date": ["2024-01-03", "2024-01-03", "2024-01-02"],
            "Time": ["9:30", "10:00", "9:30"],
            "close": [12.0, 11.0, 10.0],
        })
        out = normalize_panel(raw)
        self.assertEqual(list(out.columns[:3]), ["stock_code", "trade_date", "time"])
        self.assertEqual(out["stock_code"].tolist(), ["000001", "000001", "000002"])
        self.assertEqual(out["time"].tolist(), ["09:30", "10:00", "09:30"])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(out["trade_date"]))
        self.assertTrue(out.index.equals(pd.RangeIndex(len(out))))
        self.assertEqual(out.loc[0, "close"], 10.0)

    def test_normalize_rejects_duplicate_keys(self):
        raw = pd.DataFrame({
            "stock_code": ["000001", "000001"],
            "trade_date": ["2024-01-02", "2024-01-02"],
            "close": [10.0, 11.0],
        })
        with self.assertRaises(ValueError):
            normalize_panel(raw)

    def test_normalize_rejects_missing_keys(self):
        with self.assertRaises(ValueError):
            normalize_panel(pd.DataFrame({"close": [1.0, 2.0]}))
        with self.assertRaises(ValueError):
            normalize_panel(pd.DataFrame({"stock_code": ["000001"]}))

    def test_normalize_allows_same_day_multiple_bars_with_time(self):
        raw = pd.DataFrame({
            "stock_code": ["000001", "000001"],
            "trade_date": ["2024-01-02", "2024-01-02"],
            "Time": ["10:30", "09:30"],
            "close": [11.0, 10.0],
        })
        out = normalize_panel(raw)
        self.assertEqual(out["time"].tolist(), ["09:30", "10:30"])
        self.assertEqual(len(out), 2)

    def test_forward_returns_exact_and_no_leakage(self):
        panel = pd.DataFrame({
            "stock_code": ["000001"] * 4 + ["000002"] * 4,
            "trade_date": list(pd.bdate_range("2024-01-02", periods=4)) * 2,
            "close": [100.0, 110.0, 121.0, 133.1, 50.0, 40.0, 44.0, 48.4],
        })
        out = add_forward_returns(panel, horizons=[1, 2], primary_horizon=1)
        a = out[out["stock_code"] == "000001"].reset_index(drop=True)
        b = out[out["stock_code"] == "000002"].reset_index(drop=True)
        np.testing.assert_allclose(a["fwd_1"].to_numpy()[:3], [0.1, 0.1, 0.1], rtol=1e-12)
        self.assertTrue(np.isnan(a.loc[3, "fwd_1"]))
        np.testing.assert_allclose(a["fwd_2"].to_numpy()[:2], [0.21, 0.21], rtol=1e-12)
        self.assertTrue(np.isnan(a.loc[2, "fwd_2"]))
        self.assertTrue(np.isnan(a.loc[3, "fwd_2"]))
        # Stock 2's first forward return must use stock 2's own next price.
        self.assertAlmostEqual(b.loc[0, "fwd_1"], -0.2, places=12)
        np.testing.assert_allclose(out["fwd_ret"].to_numpy(), out["fwd_1"].to_numpy(),
                                   equal_nan=True)

    def test_forward_return_preserves_original_index(self):
        panel = pd.DataFrame({
            "stock_code": ["000001", "000001", "000001"],
            "trade_date": pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-04"]),
            "close": [11.0, 10.0, 12.0],
        }, index=[10, 20, 30])
        r = forward_return(panel, 1)
        self.assertEqual(r.index.tolist(), [10, 20, 30])
        self.assertAlmostEqual(r.loc[20], 0.1, places=12)
        self.assertAlmostEqual(r.loc[10], 12.0 / 11.0 - 1.0, places=12)
        self.assertTrue(np.isnan(r.loc[30]))

    def test_forward_return_rejects_bad_horizon(self):
        panel = pd.DataFrame({
            "stock_code": ["000001"],
            "trade_date": pd.to_datetime(["2024-01-02"]),
            "close": [10.0],
        })
        with self.assertRaises(ValueError):
            forward_return(panel, 0)

    def test_panel_summary(self):
        panel = normalize_panel(pd.DataFrame({
            "stock_code": ["000001", "000001", "000002"],
            "trade_date": ["2024-01-02", "2024-01-03", "2024-01-02"],
            "close": [10.0, 11.0, 20.0],
        }))
        s = panel_summary(panel)
        self.assertEqual(s["rows"], 3)
        self.assertEqual(s["stocks"], 2)
        self.assertEqual(s["dates"], 2)
        self.assertEqual(s["date_min"], "2024-01-02")
        self.assertEqual(s["date_max"], "2024-01-03")


if __name__ == "__main__":
    unittest.main()
