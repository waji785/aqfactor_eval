import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from aqfactor_eval.viz import (
    decay_curve_svg,
    gate_matrix_svg,
    half_sample_bars_svg,
    ic_histogram_svg,
    ic_series_svg,
    ic_vs_t_scatter_svg,
    neutralization_bars_svg,
    placeholder_svg,
    quantile_bars_svg,
    single_factor_charts,
    write_svg,
)


def _assert_valid_svg(testcase: unittest.TestCase, svg: str):
    testcase.assertTrue(svg.startswith("<svg"), svg[:80])
    root = ET.fromstring(svg)
    testcase.assertTrue(root.tag.endswith("svg"))
    low = svg.lower()
    testcase.assertNotIn("<script", low)
    testcase.assertNotIn("javascript:", low)
    testcase.assertNotIn("url(", low)
    testcase.assertNotIn('href="http', low)
    # Only the XML namespace may contain a URL.
    testcase.assertLessEqual(low.count("http://"), 1)


class VizTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(2026)
        cls.ics = 0.02 + rng.normal(0.0, 0.05, size=120)
        cls.dates = pd.bdate_range("2023-01-02", periods=120)
        cls.quantile = {
            "group_returns": {0: -0.010, 1: -0.003, 2: 0.001, 3: 0.006, 4: 0.012},
            "monotonicity": 0.98,
            "top_minus_bottom": 0.022,
        }
        cls.decay = pd.DataFrame({
            "horizon": [1, 5, 10, 20, 40, 60],
            "ic": [0.040, 0.035, 0.030, 0.025, 0.015, 0.005],
        })
        cls.neutral = {
            "raw_ic": 0.03, "raw_t": 4.1,
            "neutral_ic": 0.024, "neutral_t": 3.2,
            "retention": 0.8, "verdict": "retains_signal",
        }
        cls.half = {
            "ic_half1": 0.03, "ic_half2": 0.028,
            "t_half2": 3.5, "symmetry": 0.93, "verdict": "stable",
        }
        cls.scatter_rows = [
            {"factor": "good", "ic": 0.03, "t_nw": 4.2, "status": "PASS"},
            {"factor": "bad<script>", "ic": 0.05, "t_nw": 8.0, "status": "BLOCKER"},
            {"factor": "warn", "ic": 0.02, "t_nw": 2.1, "status": "WARN"},
            {"factor": "skip", "ic": -0.004, "t_nw": 0.5, "status": "SKIP"},
        ]
        cls.gate_df = pd.DataFrame({
            "factor": ["good", "bad<script>", "sparse"],
            "order": ["PASS", "BLOCKER", "WARN"],
            "future": ["PASS", "BLOCKER", "PASS"],
            "static_source": ["PASS", "WARN", "PASS"],
            "cap_timing": ["SKIP", "SKIP", "SKIP"],
            "tradability": ["PASS", "PASS", "WARN"],
            "extremes": ["PASS", "PASS", "PASS"],
            "coverage": [1.0, 0.9, 0.4],
            "status": ["PASS", "BLOCKER", "WARN"],
        })

    def test_placeholder_and_escaping(self):
        svg = placeholder_svg("Title <x>", "No <data>")
        _assert_valid_svg(self, svg)
        self.assertIn("&lt;x&gt;", svg)
        self.assertIn("&lt;data&gt;", svg)

    def test_ic_series_and_histogram(self):
        svg = ic_series_svg(self.ics, self.dates, title="Factor IC")
        _assert_valid_svg(self, svg)
        self.assertIn("Cumulative IC", svg)
        self.assertIn("n=120", svg)
        self.assertEqual(svg, ic_series_svg(self.ics, self.dates, title="Factor IC"))
        no_dates = ic_series_svg(self.ics, title="No dates")
        _assert_valid_svg(self, no_dates)
        single = ic_series_svg([0.01], title="Single")
        _assert_valid_svg(self, single)
        bad = ic_series_svg([np.nan, np.nan], title="Empty")
        _assert_valid_svg(self, bad)
        self.assertIn("non-finite", bad)
        hist = ic_histogram_svg(self.ics, title="Hist")
        _assert_valid_svg(self, hist)
        self.assertIn("mean=", hist)
        self.assertIn("positive=", hist)
        self.assertEqual(hist, ic_histogram_svg(self.ics, title="Hist"))
        _assert_valid_svg(self, ic_histogram_svg([], title="Empty hist"))

    def test_quantile_and_decay_charts(self):
        qsvg = quantile_bars_svg(self.quantile, title="Quantiles")
        _assert_valid_svg(self, qsvg)
        self.assertIn("Q1", qsvg)
        self.assertIn("Q5", qsvg)
        self.assertIn("monotonicity=+0.98", qsvg)
        self.assertIn("top−bottom=+2.20%", qsvg)
        _assert_valid_svg(self, quantile_bars_svg({}, title="No q"))
        dsvg = decay_curve_svg(self.decay, title="IC decay")
        _assert_valid_svg(self, dsvg)
        self.assertIn("IC decay", dsvg)
        self.assertIn(">60<", dsvg)
        dict_svg = decay_curve_svg({1: 0.02, 5: 0.015, 20: 0.01}, title="Decay dict")
        _assert_valid_svg(self, dict_svg)
        _assert_valid_svg(self, decay_curve_svg(pd.DataFrame(), title="No decay"))

    def test_neutralization_and_half_sample_charts(self):
        nsvg = neutralization_bars_svg(self.neutral, title="Neutral")
        _assert_valid_svg(self, nsvg)
        self.assertIn("Raw IC", nsvg)
        self.assertIn("Neutral IC", nsvg)
        self.assertIn("retains_signal", nsvg)
        _assert_valid_svg(self, neutralization_bars_svg({}, title="No neutral"))
        hsvg = half_sample_bars_svg(self.half, title="Half")
        _assert_valid_svg(self, hsvg)
        self.assertIn("First half", hsvg)
        self.assertIn("Second half", hsvg)
        self.assertIn("verdict=stable", hsvg)
        insufficient = half_sample_bars_svg(
            {"ic_half1": float("nan"), "ic_half2": float("nan"),
             "verdict": "insufficient"}, title="Short"
        )
        _assert_valid_svg(self, insufficient)
        self.assertIn("insufficient", insufficient)

    def test_ic_vs_t_scatter(self):
        svg = ic_vs_t_scatter_svg(self.scatter_rows, threshold=1.9, title="Scatter")
        _assert_valid_svg(self, svg)
        self.assertIn("MT threshold", svg)
        self.assertIn("good", svg)
        self.assertIn("&lt;script&gt;", svg)
        self.assertIn("BLOCKER", svg)
        self.assertEqual(svg, ic_vs_t_scatter_svg(self.scatter_rows, threshold=1.9, title="Scatter"))
        _assert_valid_svg(self, ic_vs_t_scatter_svg([], title="No points"))
        df = pd.DataFrame(self.scatter_rows)
        df["mt_threshold"] = 2.5
        svg2 = ic_vs_t_scatter_svg(df, title="From df")
        _assert_valid_svg(self, svg2)
        self.assertIn("2.50", svg2)

    def test_gate_matrix(self):
        svg = gate_matrix_svg(self.gate_df, title="Gates")
        _assert_valid_svg(self, svg)
        self.assertIn("Coverage", svg)
        self.assertIn("40%", svg)
        self.assertIn("BLOCK", svg)
        self.assertIn("&lt;script&gt;", svg)
        self.assertIn("BLOCKER", svg)
        subset = gate_matrix_svg(self.gate_df, columns=["order", "status"], title="Subset")
        _assert_valid_svg(self, subset)
        self.assertNotIn("Coverage", subset)
        _assert_valid_svg(self, gate_matrix_svg(pd.DataFrame(), title="No gates"))

    def test_single_factor_charts_bundle(self):
        charts = single_factor_charts(
            self.ics, dates=self.dates, quantile=self.quantile,
            decay=self.decay, neutralization=self.neutral,
            half_sample=self.half, title_prefix="demo",
        )
        self.assertEqual(len(charts), 6)
        for title, svg in charts.items():
            self.assertIn("demo", title)
            _assert_valid_svg(self, svg)
        minimal = single_factor_charts(self.ics, title_prefix="min")
        self.assertEqual(len(minimal), 2)

    def test_write_svg(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "nested", "chart.svg")
            svg = ic_series_svg(self.ics, title="Write")
            out = write_svg(p, svg)
            self.assertEqual(out, p)
            self.assertTrue(os.path.isfile(p))
            with open(p, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), svg)


if __name__ == "__main__":
    unittest.main()
