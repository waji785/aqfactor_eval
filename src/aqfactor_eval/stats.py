# -*- coding: utf-8 -*-
"""Core statistical helpers: Newey-West inference, rank correlation, p-values."""
from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np
import pandas as pd

from . import config as C


def normal_two_sided_p(t_stat: float) -> float:
    """Two-sided normal p-value without a SciPy dependency."""
    try:
        t = float(t_stat)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(t):
        return float("nan")
    return float(math.erfc(abs(t) / math.sqrt(2.0)))


def newey_west_mean_t(
    values: Iterable[float],
    lag: int = C.NW_LAG_DEFAULT,
    min_obs: int = C.MIN_OBS_NW,
) -> Tuple[float, int]:
    """Newey-West HAC t-statistic for the sample mean.

    Uses Bartlett weights ``w_l = 1 - l / (lag + 1)``.  For overlapping
    ``h``-day forward returns, set ``lag >= h``.

    Returns ``(t_stat, n_obs)``; ``t_stat`` is NaN when there are fewer than
    ``min_obs`` finite observations.
    """
    x = np.asarray(list(values) if not isinstance(values, np.ndarray) else values,
                   dtype=float).ravel()
    x = x[np.isfinite(x)]
    n = int(len(x))
    if n < max(2, int(min_obs)):
        return float("nan"), n
    lag = int(max(0, min(int(lag), n - 1)))
    e = x - x.mean()
    long_run = float(e @ e) / n
    for l in range(1, lag + 1):
        w = 1.0 - l / float(lag + 1)
        long_run += 2.0 * w * float(e[:-l] @ e[l:]) / n
    se = math.sqrt(max(long_run, 1e-30) / n)
    return float(x.mean() / se), n


def newey_west_slope_t(
    x: Iterable[float],
    y: Iterable[float],
    lag: int = C.NW_LAG_DEFAULT,
    min_obs: int = C.MIN_OBS_NW,
) -> Tuple[float, float, int]:
    """OLS slope of ``y`` on ``x`` with a Newey-West HAC t-statistic.

    Returns ``(slope, t_stat, n_obs)``.
    """
    xa = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float).ravel()
    ya = np.asarray(list(y) if not isinstance(y, np.ndarray) else y, dtype=float).ravel()
    n0 = min(len(xa), len(ya))
    xa, ya = xa[:n0], ya[:n0]
    m = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[m], ya[m]
    n = int(len(xa))
    if n < max(2, int(min_obs)) or float(np.std(xa)) == 0.0:
        return float("nan"), float("nan"), n
    X = np.column_stack([np.ones(n), xa])
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ ya
    resid = ya - X @ beta
    lag = int(max(0, min(int(lag), n - 1)))
    meat = np.zeros((2, 2), dtype=float)
    for l in range(lag + 1):
        w = 1.0 - l / float(lag + 1) if lag else 1.0
        if l == 0:
            Xe = X * resid[:, None]
            meat += w * (Xe.T @ Xe)
        else:
            left = (X[:-l] * resid[:-l, None]).T @ (X[l:] * resid[l:, None])
            meat += w * (left + left.T)
    cov = xtx_inv @ meat @ xtx_inv
    se = math.sqrt(max(float(cov[1, 1]), 1e-30))
    return float(beta[1]), float(beta[1] / se), n


def spearman_corr(
    a: Iterable[float],
    b: Iterable[float],
    min_obs: int = C.MIN_OBS_NW,
) -> float:
    """Spearman rank correlation with a minimum finite overlap guard."""
    xa = np.asarray(list(a) if not isinstance(a, np.ndarray) else a, dtype=float).ravel()
    xb = np.asarray(list(b) if not isinstance(b, np.ndarray) else b, dtype=float).ravel()
    n0 = min(len(xa), len(xb))
    xa, xb = xa[:n0], xb[:n0]
    m = np.isfinite(xa) & np.isfinite(xb)
    if int(m.sum()) < int(min_obs):
        return float("nan")
    ra = pd.Series(xa[m]).rank(method="average").to_numpy(dtype=float)
    rb = pd.Series(xb[m]).rank(method="average").to_numpy(dtype=float)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if den <= 0.0:
        return float("nan")
    return float((ra * rb).sum() / den)


def multiple_testing_threshold(n_tests: int) -> float:
    """Threshold ``sqrt(2 ln N)`` as documented in config."""
    return C.multiple_testing_threshold(n_tests)


def is_significant(t_stat: float, n_tests: int) -> bool:
    """Whether ``|t_stat|`` clears the multiple-testing threshold."""
    threshold = multiple_testing_threshold(n_tests)
    try:
        t = float(t_stat)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(t) or not math.isfinite(threshold):
        return False
    return bool(abs(t) >= threshold)


def zscore(values: Iterable[float]) -> np.ndarray:
    """Cross-sectional z-score with a zero-division guard."""
    a = np.asarray(list(values) if not isinstance(values, np.ndarray) else values,
                   dtype=float).ravel()
    sd = float(np.nanstd(a))
    if not math.isfinite(sd) or sd <= 0.0:
        return np.zeros_like(a, dtype=float)
    return (a - float(np.nanmean(a))) / sd
