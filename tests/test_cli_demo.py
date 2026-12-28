import contextlib
import io
import json
import os
import tempfile
import unittest

from aqfactor_eval import cli, run_demo
from aqfactor_eval.panel import add_forward_returns
from aqfactor_eval.synthetic import make_synthetic_panel


class CliDemoTests(unittest.TestCase):
    def test_run_demo_outputs_and_expected_statuses(self):
        with tempfile.TemporaryDirectory() as td:
            result = run_demo(td, n_stocks=260, n_days=160)
            for p in result["paths"].values():
                self.assertTrue(os.path.isfile(p), p)
            eval_df = result["evaluation"]
            self.assertEqual(len(eval_df), 6)
            self.assertFalse(eval_df["factor"].duplicated().any())
            by_factor = eval_df.set_index("factor")
            self.assertTrue(bool(by_factor.loc["synthetic_alpha", "pass_ic"]))
            self.assertFalse(bool(by_factor.loc["noise", "pass_ic"]))
            self.assertEqual(str(by_factor.loc["synthetic_alpha", "error"]), "")
            diag = result["diagnostics"]
            d = diag.summary.set_index("factor")
            self.assertEqual(d.loc["synthetic_alpha", "status"], "PASS")
            self.assertEqual(d.loc["lookahead_5d", "status"], "BLOCKER")
            self.assertEqual(d.loc["lookahead_5d", "future"], "BLOCKER")
            self.assertEqual(d.loc["row_order_dependent", "status"], "BLOCKER")
            self.assertEqual(d.loc["row_order_dependent", "order"], "BLOCKER")
            self.assertEqual(d.loc["low_coverage", "status"], "WARN")
            self.assertIn("BLOCKER", diag.status_counts)
            self.assertIn("PASS", diag.status_counts)
            with open(result["paths"]["payload_json"], encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(len(payload["evaluation"]), 6)
            with open(result["paths"]["html"], encoding="utf-8") as fh:
                html = fh.read()
            self.assertIn("aqfactor-eval", html)
            self.assertIn("synthetic_alpha", html)
            self.assertIn("lookahead_5d", html)
            self.assertTrue(os.path.isfile(result["paths"]["diagnostics_report_html"]))

    def test_cli_demo_command(self):
        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["demo", "--out-dir", td, "--stocks", "260",
                               "--days", "160"])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(os.path.join(td, "demo_report.html")))
            out = buf.getvalue()
            self.assertIn("factor evaluation", out)
            self.assertIn("diagnostics", out)

    def test_cli_evaluate_command_on_csv(self):
        panel = make_synthetic_panel(n_stocks=120, n_days=80, seed=31)
        panel = add_forward_returns(panel, horizons=[5], primary_horizon=5)
        cols = ["stock_code", "trade_date", "close", "synth_signal", "fwd_5"]
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "panel.csv")
            out_json = os.path.join(td, "eval.json")
            panel[cols].to_csv(inp, index=False)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main([
                    "evaluate", "--input", inp, "--factor", "synth_signal",
                    "--fwd", "5", "--fwd-col", "fwd_5", "--min-n", "100",
                    "--n-tests", "3", "--json", out_json,
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out_json))
            with open(out_json, encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(payload["ledger_row"]["factor"], "synth_signal")
            self.assertGreater(payload["ledger_row"]["n_days"], 10)
            self.assertGreater(payload["ledger_row"]["ic"], 0.0)
            self.assertIn("factor=synth_signal", buf.getvalue())

    def test_cli_evaluate_builds_forward_return_from_close(self):
        panel = make_synthetic_panel(n_stocks=120, n_days=80, seed=32)
        cols = ["stock_code", "trade_date", "close", "synth_signal"]
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "panel.csv")
            panel[cols].to_csv(inp, index=False)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main([
                    "evaluate", "--input", inp, "--factor", "synth_signal",
                    "--fwd", "5", "--n-tests", "3",
                ])
            self.assertEqual(rc, 0)
            self.assertIn("factor=synth_signal", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
