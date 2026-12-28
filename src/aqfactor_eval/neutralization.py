# -*- coding: utf-8 -*-
"""Cross-sectional industry / market-cap neutralization and neutralized IC."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .metrics import _date_series, daily_rank_ic, ic_stats


def neutralize_factor(
    panel: pd.DataFrame,
    factor_col: str,
    industry_col: str = "industry",
    market_cap_col: str = "market_cap",
    date_col: Optional[str] = None,
    min_n: int = 30,
) -> pd.Series:
    """Residualize a factor on log market cap and industry dummies per date.

    The regression is cross-sectional and performed independently on each
    trading date.  Rows with missing factor values are left as NaN; rows with
    missing market cap are excluded from that day's regression.  The returned
    Series is aligned with ``panel.index``.
    """
    if factor_col not in panel.columns:
        raise KeyError(f"factor column not found: {factor_col}")
    dates = _date_series(panel, date_col)
    x = pd.to_numeric(panel[factor_col], errors="coerce").to_numpy(dtype=float)
    has_cap = market_cap_col in panel.columns
    cap = (pd.to_numeric(panel[market_cap_col], errors="coerce").to_numpy(dtype=float)
           if has_cap else None)
    has_ind = industry_col in panel.columns
    ind = (panel[industry_col].fillna("UNKNOWN").astype(str).to_numpy()
           if has_ind else None)

    out = np.full(len(panel), np.nan, dtype=float)
    frame = pd.DataFrame({
        "d": dates.to_numpy(),
        "_pos": np.arange(len(panel)),
        "x": x,
        "cap": cap if cap is not None else 1.0,
        "ind": ind if ind is not None else "ALL",
    }).dropna(subset=["d", "x"])
    for _, g in frame.groupby("d", sort=True):
        valid = g["x"].notna().to_numpy()
        if has_cap:
            c = g["cap"].to_numpy(dtype=float)
            valid = valid & np.isfinite(c) & (c > 0)
        pos = g["_pos"].to_numpy()[valid]
        xv = g["x"].to_numpy(dtype=float)[valid]
        n = int(len(xv))
        if n < max(2, int(min_n)):
            continue
        cols = [np.ones(n, dtype=float)]
        if has_cap:
            cv = g["cap"].to_numpy(dtype=float)[valid]
            cols.append(np.log(cv))
        if has_ind:
            iv = g["ind"].to_numpy()[valid]
            levels = sorted(pd.unique(iv))
            if len(levels) > 1:
                # Drop the first level as the reference category.
                for lv in levels[1:]:
                    cols.append((iv == lv).astype(float))
        X = np.column_stack(cols)
        if X.shape[1] >= n - 2:
            # Too many industry dummies for this cross-section; keep only
            # intercept and log market cap rather than over-fitting.
            X = np.column_stack(cols[: 2 if has_cap else 1])
            if X.shape[1] >= n - 1:
                continue
        beta, *_ = np.linalg.lstsq(X, xv, rcond=None)
        out[pos] = xv - X @ beta
    return pd.Series(out, index=panel.index, name=f"{factor_col}_neutral")


def neutralized_ic(
    panel: pd.DataFrame,
    factor_col: str,
    fwd_col: str = "fwd_ret",
    industry_col: str = "industry",
    market_cap_col: str = "market_cap",
    fwd: int = 20,
    min_n: int = 100,
    min_finite: int = 50,
    date_col: Optional[str] = None,
    n_tests: Optional[int] = None,
) -> Dict[str, object]:
    """Compare raw IC with industry + market-cap neutralized IC.

    A strong raw IC that collapses after neutralization is likely an exposure
    (size / industry) rather than stock-selection alpha.
    """
    raw_ics, raw_dates = daily_rank_ic(panel, factor_col, fwd_col=fwd_col,
                                       min_n=min_n, min_finite=min_finite,
                                       date_col=date_col)
    raw_stats = ic_stats(raw_ics, raw_dates, fwd=fwd)
    resid = neutralize_factor(panel, factor_col, industry_col=industry_col,
                              market_cap_col=market_cap_col,
                              date_col=date_col)
    work = panel.copy()
    tmp_name = "__aqfe_neutralized_factor__"
    while tmp_name in work.columns:
        tmp_name = "_" + tmp_name
    work[tmp_name] = resid
    n_ics, n_dates = daily_rank_ic(work, tmp_name, fwd_col=fwd_col,
                                   min_n=min_n, min_finite=min_finite,
                                   date_col=date_col)
    n_stats = ic_stats(n_ics, n_dates, fwd=fwd)
    raw_ic = float(raw_stats.get("ic", float("nan")))
    neu_ic = float(n_stats.get("ic", float("nan")))
    raw_t = float(raw_stats.get("t_nw", float("nan")))
    neu_t = float(n_stats.get("t_nw", float("nan")))
    retention = float(neu_ic / raw_ic) if np.isfinite(raw_ic) and abs(raw_ic) > 1e-12 else float("nan")
    if not (np.isfinite(raw_ic) and np.isfinite(neu_ic)):
        verdict = "unavailable"
    elif np.isfinite(neu_t) and n_tests is not None:
        from .stats import is_significant
        verdict = "retains_signal" if is_significant(neu_t, int(n_tests)) else "not_significant_after_neutral"
    elif abs(neu_ic) < 0.25 * abs(raw_ic):
        verdict = "mostly_exposure"
    else:
        verdict = "retains_signal"
    return {
        "raw_ic": raw_ic,
        "raw_t": raw_t,
        "neutral_ic": neu_ic,
        "neutral_t": neu_t,
        "retention": retention,
        "verdict": verdict,
        "n_days_raw": int(raw_stats.get("n", 0)),
        "n_days_neutral": int(n_stats.get("n", 0)),
    }
