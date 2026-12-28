import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from aqfactor_eval.diagnostics import (
    DiagnosticsConfig,
    FactorSpec,
    run_diagnostics,
)
from aqfactor_eval.panel import normalize_panel
from aqfactor_eval.synthetic import (
    demo_factor_specs,
    make_synthetic_intraday_panel,
    make_synthetic_panel,
)


def factor_global_rank(df: pd.DataFrame) -> pd.Series:
    """Leaky: ranks across the entire sample, including future dates."""
    return df["synth_signal"].rank(pct=True)


def factor_current_cap(df: pd.DataFrame) -> pd.Series:
    """Buggy bar factor: uses the current day's market cap intraday."""
    return df["market_cap"] * 1e-9


def factor_safe_bar(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df["close"], errors="coerce")


def factor_bar_lookahead(df: pd.DataFrame) -> pd.Series:
    return df.groupby("stock_code", sort=False)["close"].shift(-1)


def factor_boom(df: pd.DataFrame) -> pd.Series:
    raise RuntimeError("boom")


def factor_extreme(df: pd.DataFrame) -> pd.Series:
    vals = np.where(df["stock_code"].astype(str) == "000001", 1e6, 1.0)
    return pd.Series(vals, index=df.index)


class DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = make_synthetic_panel(n_stocks=150, n_days=120, seed=2027)
        cls.specs = demo_factor_specs()
        cls.report = run_diagnostics(cls.panel, cls.specs)

    def _row(self, factor_name: str, report=None) -> pd.Series:
        rep = report or self.report
        rows = rep.summary[rep.summary["factor"] == factor_name]
        self.assertEqual(len(rows), 1)
        return rows.iloc[0]

    def test_demo_statuses(self):
        rows = self.report.summary.set_index("factor")
        self.assertEqual(rows.loc["synthetic_alpha", "status"], "PASS")
        self.assertEqual(rows.loc["momentum_20", "status"], "PASS")
        self.assertEqual(rows.loc["noise", "status"], "PASS")
        self.assertEqual(rows.loc["lookahead_5d", "status"], "BLOCKER")
        self.assertEqual(rows.loc["lookahead_5d", "future"], "BLOCKER")
        self.assertEqual(rows.loc["lookahead_5d", "static_source"], "WARN")
        self.assertEqual(rows.loc["row_order_dependent", "status"], "BLOCKER")
        self.assertEqual(rows.loc["row_order_dependent", "order"], "BLOCKER")
        self.assertEqual(rows.loc["row_order_dependent", "future"], "PASS")
        self.assertEqual(rows.loc["low_coverage", "status"], "WARN")
        self.assertAlmostEqual(float(rows.loc["low_coverage", "coverage"]), 0.4,
                               delta=0.05)
        self.assertEqual(rows.loc["synthetic_alpha", "cap_timing"], "SKIP")

    def test_global_rank_leak_is_blocked(self):
        spec = FactorSpec(
            name="global_rank", fn=factor_global_rank, level="day",
            required_columns=("synth_signal",), library="test",
        )
        rep = run_diagnostics(self.panel, [spec])
        row = self._row("global_rank", rep)
        self.assertEqual(row["future"], "BLOCKER")
        self.assertEqual(row["order"], "PASS")
        self.assertEqual(row["status"], "BLOCKER")
        d = rep.details[0]
        self.assertEqual(d["checks"]["future_truncation"]["status"], "BLOCKER")
        self.assertIn("future data", d["checks"]["future_truncation"]["message"])

    def test_cap_timing_catches_same_day_cap(self):
        intraday = make_synthetic_intraday_panel(n_stocks=8, n_days=6, bars_per_day=4)
        specs = [
            FactorSpec(name="current_cap", fn=factor_current_cap, level="bar",
                       required_columns=("market_cap",)),
            FactorSpec(name="safe_bar", fn=factor_safe_bar, level="bar",
                       required_columns=("close",)),
        ]
        rep = run_diagnostics(intraday, specs)
        rows = rep.summary.set_index("factor")
        self.assertEqual(rows.loc["current_cap", "cap_timing"], "BLOCKER")
        self.assertEqual(rows.loc["current_cap", "status"], "BLOCKER")
        self.assertEqual(rows.loc["safe_bar", "cap_timing"], "PASS")
        self.assertEqual(rows.loc["safe_bar", "status"], "PASS")
        # Intraday order check and cap timing must preserve unique time keys.
        self.assertEqual(rows.loc["current_cap", "order"], "PASS")

    def test_bar_future_truncation_branch(self):
        intraday = make_synthetic_intraday_panel(n_stocks=6, n_days=6, bars_per_day=4)
        spec = FactorSpec(name="bar_lookahead", fn=factor_bar_lookahead, level="bar",
                          required_columns=("close",))
        rep = run_diagnostics(intraday, [spec])
        row = self._row("bar_lookahead", rep)
        self.assertEqual(row["future"], "BLOCKER")
        d = rep.details[0]["checks"]["future_truncation"]
        self.assertEqual(d["status"], "BLOCKER")
        self.assertIsNotNone(d["metrics"].get("cutoff_time"))

    def test_missing_required_columns(self):
        spec = FactorSpec(name="needs_missing", fn=factor_safe_bar,
                          required_columns=("not_in_panel",))
        rep = run_diagnostics(self.panel, [spec])
        row = self._row("needs_missing", rep)
        self.assertEqual(row["status"], "MISSING_DATA")
        self.assertIn("not_in_panel", str(row["error"]))
        self.assertEqual(rep.details[0]["checks"]["data_dependencies"]["status"],
                         "MISSING_DATA")

    def test_factor_raises_error(self):
        spec = FactorSpec(name="boom", fn=factor_boom)
        rep = run_diagnostics(self.panel, [spec])
        row = self._row("boom", rep)
        self.assertEqual(row["status"], "ERROR")
        self.assertIn("RuntimeError", str(row["error"]))

    def test_extremes_warn(self):
        spec = FactorSpec(name="extreme", fn=factor_extreme)
        rep = run_diagnostics(self.panel, [spec])
        row = self._row("extreme", rep)
        self.assertEqual(row["extremes"], "WARN")
        self.assertEqual(row["status"], "WARN")

    def test_tradability_warn(self):
        panel = self.panel.copy()
        panel["volume"] = np.where(np.arange(len(panel)) % 2 == 0, 0.0, 1000.0)
        spec = FactorSpec(name="sig", fn=factor_global_rank,
                          required_columns=("synth_signal",))
        rep = run_diagnostics(panel, [spec])
        row = self._row("sig", rep)
        self.assertEqual(row["tradability"], "WARN")
        self.assertEqual(rep.details[0]["checks"]["tradability"]["status"], "WARN")

    def test_disabled_checks_are_skipped(self):
        cfg = DiagnosticsConfig(
            check_order=False, check_future=False, check_static=False,
            check_cap_timing=False, check_tradability=False,
        )
        spec = next(s for s in self.specs if s.name == "lookahead_5d")
        rep = run_diagnostics(self.panel, [spec], config=cfg)
        row = self._row("lookahead_5d", rep)
        self.assertEqual(row["order"], "SKIP")
        self.assertEqual(row["future"], "SKIP")
        self.assertEqual(row["static_source"], "SKIP")
        self.assertEqual(row["cap_timing"], "SKIP")
        self.assertEqual(row["tradability"], "SKIP")
        self.assertEqual(row["status"], "PASS")

    def test_report_write_and_json(self):
        specs = [s for s in self.specs if s.name in ("synthetic_alpha", "lookahead_5d")]
        rep = run_diagnostics(self.panel, specs)
        with tempfile.TemporaryDirectory() as td:
            paths = rep.write(td)
            for p in paths.values():
                self.assertTrue(os.path.isfile(p), p)
            self.assertIn("gate_matrix_svg", paths)
            with open(paths["details_json"], encoding="utf-8") as fh:
                details = json.load(fh)
            self.assertEqual(len(details), 2)
            with open(paths["run_json"], encoding="utf-8") as fh:
                run = json.load(fh)
            self.assertEqual(run["status_counts"]["BLOCKER"], 1)
            self.assertEqual(run["status_counts"]["PASS"], 1)
            with open(paths["html"], encoding="utf-8") as fh:
                html = fh.read()
            self.assertIn("aqfactor-eval", html)
            self.assertIn("synthetic.lookahead_5d", html)
            self.assertIn("future_truncation", html)
            self.assertIn("<svg", html)
            self.assertIn("Diagnostics gate matrix", html)
            self.assertTrue(os.path.isfile(paths["summary_csv"]))
            with open(paths["gate_matrix_svg"], encoding="utf-8") as fh:
                self.assertIn("<svg", fh.read())
        d = rep.to_dict()
        self.assertEqual(d["panel"]["stocks"], 150)
        self.assertEqual(len(d["details"]), 2)

    def test_normalize_rejects_duplicate_rows_before_diagnostics(self):
        panel = normalize_panel(self.panel.head(200))
        dup = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            run_diagnostics(dup, [])


if __name__ == "__main__":
    unittest.main()
