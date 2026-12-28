import unittest

import numpy as np
import pandas as pd

from aqfactor_eval.neutralization import neutralize_factor, neutralized_ic


def _neutral_panel(T=50, N=120, seed=13):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=T)
    codes = [f"{i + 1:06d}" for i in range(N)]
    industries = np.array([f"IND{i % 6}" for i in range(N)])
    base_logcap = rng.normal(0.0, 0.8, size=N)
    ind_effect = {f"IND{k}": 0.15 * k for k in range(6)}
    frames = []
    for j, code in enumerate(codes):
        logcap = base_logcap[j] + rng.normal(0.0, 0.02, size=T)
        alpha = rng.normal(0.0, 1.0, size=T)
        factor = 1.5 * logcap + ind_effect[industries[j]] + alpha
        # Forward return loaded only on size (no true alpha in this fixture).
        fwd = 0.03 * logcap + rng.normal(0.0, 0.01, size=T)
        frames.append(pd.DataFrame({
            "stock_code": code,
            "trade_date": dates,
            "market_cap": np.exp(logcap) * 1e9,
            "industry": industries[j],
            "factor": factor,
            "alpha": alpha,
            "fwd_ret": fwd,
        }))
    return pd.concat(frames, ignore_index=True)


class NeutralizationTests(unittest.TestCase):
    def test_neutralize_factor_removes_cap_and_industry_exposure(self):
        panel = _neutral_panel()
        resid = neutralize_factor(panel, "factor", min_n=30)
        self.assertEqual(len(resid), len(panel))
        self.assertEqual(resid.index.tolist(), panel.index.tolist())
        self.assertTrue(np.isfinite(resid.to_numpy()).all())
        logcap = np.log(panel["market_cap"].to_numpy())
        self.assertLess(abs(np.corrcoef(resid.to_numpy(), logcap)[0, 1]), 0.03)
        # Industry means of residuals should be near zero.
        ind_means = resid.groupby(panel["industry"]).mean().abs().max()
        self.assertLess(float(ind_means), 0.03)
        # The genuine residual alpha should survive.
        self.assertGreater(np.corrcoef(resid.to_numpy(), panel["alpha"].to_numpy())[0, 1], 0.85)

    def test_neutralize_factor_without_controls_demeans_per_date(self):
        panel = _neutral_panel(T=10, N=50)
        panel["factor_no_ctrl"] = np.linspace(-1, 1, len(panel))
        resid = neutralize_factor(
            panel, "factor_no_ctrl", industry_col="__missing__",
            market_cap_col="__missing__", min_n=30,
        )
        g = resid.groupby(panel["trade_date"]).mean()
        np.testing.assert_allclose(g.to_numpy(), 0.0, atol=1e-10)

    def test_neutralized_ic_exposes_size_exposure(self):
        panel = _neutral_panel()
        res = neutralized_ic(panel, "factor", fwd_col="fwd_ret", fwd=20,
                             min_n=100, n_tests=5)
        self.assertGreater(res["raw_ic"], 0.3)
        self.assertLess(abs(res["neutral_ic"]), 0.12)
        self.assertLess(res["retention"], 0.35)
        self.assertEqual(res["verdict"], "not_significant_after_neutral")
        self.assertGreater(res["n_days_raw"], 30)
        self.assertGreater(res["n_days_neutral"], 30)

    def test_neutralized_ic_retains_true_alpha(self):
        panel = _neutral_panel()
        panel["fwd_ret"] = 0.04 * panel["alpha"].to_numpy() + \
            0.0005 * np.random.default_rng(1).normal(size=len(panel))
        res = neutralized_ic(panel, "factor", fwd_col="fwd_ret", fwd=20,
                             min_n=100, n_tests=5)
        self.assertGreater(res["neutral_ic"], 0.25)
        self.assertEqual(res["verdict"], "retains_signal")

    def test_neutralize_requires_factor_column(self):
        panel = _neutral_panel(T=5, N=40)
        with self.assertRaises(KeyError):
            neutralize_factor(panel, "missing_factor")


if __name__ == "__main__":
    unittest.main()
