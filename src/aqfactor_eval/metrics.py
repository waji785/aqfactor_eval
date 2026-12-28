# -*- coding: utf-8 -*-
"""Single-factor metrics: rank IC, IC statistics, quantiles, autocorrelation.

All functions accept a long-format panel with one row per
``(stock_code, trade_date[, time])`` and a precomputed forward-return column.
The caller is responsible for the causal construction of forward returns;
this module never derives a factor from future data.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import config as C
from .panel import detect_date_col, forward_return
from .stats import newey_west_mean_t, spearman_corr


def _date_series(panel: pd.DataFrame, date_col: Optional[str] = None) -> pd.Series:
    dc = date_col or detect_date_col(panel)
    return pd.to_datetime(panel[dc], errors="coerce")


def _code_series(panel: pd.DataFrame) -> pd.Series:
    for c in ("stock_code", "code", "ts_code"):
        if c in panel.columns:
            return panel[c].astype(str)
    raise KeyError("panel needs a stock_code column")


def daily_rank_ic(
    panel: pd.DataFrame,
    factor_col: str,
    fwd_col: str = "fwd_ret",
    min_n: int = C.MIN_N_IC,
    min_finite: int = C.MIN_FINITE_IC,
    date_col: Optional[str] = None,
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """Vectorized daily cross-sectional Spearman rank IC.

    Guards are intentionally two-stage and match the reference implementation:

    1. after dropping NaN factor/return pairs, a day must have ``>= min_n`` rows;
    2. after removing ``+/-inf``, a day must have ``>= min_finite`` rows.

    Returns ``(ics, dates)`` sorted by date.
    """
    if factor_col not in panel.columns:
        raise KeyError(f"factor column not found: {factor_col}")
    if fwd_col not in panel.columns:
        raise KeyError(f"forward-return column not found: {fwd_col}")
    dates = _date_series(panel, date_col)
    x = pd.to_numeric(panel[factor_col], errors="coerce")
    y = pd.to_numeric(panel[fwd_col], errors="coerce")
    d = pd.DataFrame({"d": dates.to_numpy(), "x": x.to_numpy(), "y": y.to_numpy()})
    d = d.dropna(subset=["d", "x", "y"])
    if not len(d):
        return np.array([], dtype=float), pd.DatetimeIndex([])
    n1 = d.groupby("d", sort=False)["x"].transform("size")
    d = d[n1 >= int(min_n)]
    if not len(d):
        return np.array([], dtype=float), pd.DatetimeIndex([])
    finite = np.isfinite(d["x"].to_numpy()) & np.isfinite(d["y"].to_numpy())
    d = d[finite]
    if not len(d):
        return np.array([], dtype=float), pd.DatetimeIndex([])
    n2 = d.groupby("d", sort=False)["x"].transform("size")
    d = d[n2 >= int(min_finite)]
    if not len(d):
        return np.array([], dtype=float), pd.DatetimeIndex([])
    g = d.groupby("d", sort=True)
    rx = g["x"].rank(method="average")
    ry = g["y"].rank(method="average")
    d = d.assign(rx=rx.to_numpy(), ry=ry.to_numpy())
    g2 = d.groupby("d", sort=True)
    d["dx"] = d["rx"] - g2["rx"].transform("mean")
    d["dy"] = d["ry"] - g2["ry"].transform("mean")
    d["_xy"] = d["dx"] * d["dy"]
    d["_xx"] = d["dx"] ** 2
    d["_yy"] = d["dy"] ** 2
    agg = d.groupby("d", sort=True).agg(
        xy=("_xy", "sum"), xx=("_xx", "sum"), yy=("_yy", "sum")
    )
    den = np.sqrt(agg["xx"] * agg["yy"])
    ic = agg["xy"] / den.replace(0, np.nan)
    ic = ic.replace([np.inf, -np.inf], np.nan).dropna()
    return ic.to_numpy(dtype=float), pd.DatetimeIndex(ic.index)


def daily_rank_ic_reference(
    panel: pd.DataFrame,
    factor_col: str,
    fwd_col: str = "fwd_ret",
    min_n: int = C.MIN_N_IC,
    min_finite: int = C.MIN_FINITE_IC,
    date_col: Optional[str] = None,
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """Loop-based reference implementation used for parity tests.

    It is deliberately simple and much slower; production code uses
    :func:`daily_rank_ic`.
    """
    dates = _date_series(panel, date_col)
    x = pd.to_numeric(panel[factor_col], errors="coerce")
    y = pd.to_numeric(panel[fwd_col], errors="coerce")
    d = pd.DataFrame({"d": dates.to_numpy(), "x": x.to_numpy(), "y": y.to_numpy()})
    d = d.dropna(subset=["d", "x", "y"])
    ics, ds = [], []
    for dt, g in d.groupby("d", sort=True):
        if len(g) < int(min_n):
            continue
        m = np.isfinite(g["x"].to_numpy()) & np.isfinite(g["y"].to_numpy())
        if int(m.sum()) < int(min_finite):
            continue
        a = g.loc[m, "x"].to_numpy(dtype=float)
        b = g.loc[m, "y"].to_numpy(dtype=float)
        ic = spearman_corr(a, b, min_obs=min_finite)
        if math.isfinite(ic):
            ics.append(ic)
            ds.append(dt)
    return np.asarray(ics, dtype=float), pd.DatetimeIndex(ds)


def ic_stats(
    ics: Iterable[float],
    dates: Optional[Iterable] = None,
    fwd: int = C.PRIMARY_HORIZON,
    recent_window: int = 250,
) -> Dict[str, object]:
    """Summarize a daily IC series with overlap-aware inference.

    ``t_nw`` uses a Newey-West lag equal to ``fwd`` because ``fwd``-day
    forward returns overlap.  Yearly consistency is reported in addition to
    the pooled IC so that a factor driven by a single year is visible.
    """
    a = np.asarray(list(ics) if not isinstance(ics, np.ndarray) else ics,
                   dtype=float).ravel()
    a = a[np.isfinite(a)]
    n = int(len(a))
    if n == 0:
        return {
            "n": 0,
            "ic": float("nan"),
            "ic_std": float("nan"),
            "icir": float("nan"),
            "t_nw": float("nan"),
            "p_nw": float("nan"),
            "positive_rate": float("nan"),
            "recent_ic": float("nan"),
            "yearly": {},
            "n_years": 0,
            "positive_years": 0,
            "yearly_consistent": False,
        }
    mean = float(np.mean(a))
    std = float(np.std(a, ddof=1)) if n > 1 else float("nan")
    if n > 1 and std > 0:
        icir = float(mean / std)
    else:
        icir = float("nan")
    t_nw, _ = newey_west_mean_t(a, lag=max(1, int(fwd)))
    p_nw = float("nan")
    if math.isfinite(t_nw):
        from .stats import normal_two_sided_p
        p_nw = normal_two_sided_p(t_nw)
    recent = float(np.mean(a[-int(recent_window):])) if n >= 1 and recent_window else float("nan")
    yearly = {}
    if dates is not None:
        ds = pd.to_datetime(pd.Series(list(dates)))
        if len(ds) == len(a):
            s = pd.Series(a, index=ds)
            yearly = {int(k): float(v) for k, v in s.groupby(s.index.year).mean().items()}
    n_years = len(yearly)
    positive_years = int(sum(1 for v in yearly.values() if v > 0))
    if n_years >= 1:
        yearly_consistent = bool(max(positive_years, n_years - positive_years) >= n_years - 1)
    else:
        yearly_consistent = False
    return {
        "n": n,
        "ic": mean,
        "ic_std": std,
        "icir": icir,
        "t_nw": float(t_nw),
        "p_nw": p_nw,
        "positive_rate": float(np.mean(a > 0)),
        "recent_ic": recent,
        "yearly": yearly,
        "n_years": n_years,
        "positive_years": positive_years,
        "yearly_consistent": yearly_consistent,
    }


def _quantile_daily_means(
    panel: pd.DataFrame,
    factor_col: str,
    fwd_col: str = "fwd_ret",
    q: int = C.DEFAULT_QUANTILES,
    min_n: int = C.MIN_N_IC,
    date_col: Optional[str] = None,
) -> pd.DataFrame:
    if q < 2:
        raise ValueError("q must be at least 2")
    dates = _date_series(panel, date_col)
    x = pd.to_numeric(panel[factor_col], errors="coerce")
    y = pd.to_numeric(panel[fwd_col], errors="coerce")
    d = pd.DataFrame({"d": dates.to_numpy(), "x": x.to_numpy(), "y": y.to_numpy()})
    d = d.dropna(subset=["d", "x", "y"])
    if not len(d):
        return pd.DataFrame(columns=range(int(q)), dtype=float)
    n_guard = max(int(min_n), int(q))
    n = d.groupby("d", sort=False)["x"].transform("size")
    d = d[n >= n_guard]
    if not len(d):
        return pd.DataFrame(columns=range(int(q)), dtype=float)
    d = d[np.isfinite(d["x"].to_numpy()) & np.isfinite(d["y"].to_numpy())]
    if not len(d):
        return pd.DataFrame(columns=range(int(q)), dtype=float)
    # Equal-frequency buckets by within-day rank.  Rank(method="first") avoids
    # the duplicate-cutpoint collapse of qcut and guarantees every day gets q
    # buckets whenever it has at least q observations.
    d["_rank"] = d.groupby("d", sort=False)["x"].rank(method="first").to_numpy()
    d["_size"] = d.groupby("d", sort=False)["x"].transform("size").to_numpy()
    bucket = np.minimum(
        ((d["_rank"].to_numpy() - 1.0) * int(q) / d["_size"].to_numpy()).astype(int),
        int(q) - 1,
    )
    d["_q"] = bucket
    daily = d.groupby(["d", "_q"], sort=True)["y"].mean().unstack()
    daily = daily.reindex(columns=range(int(q)))
    return daily


def quantile_group_returns(
    panel: pd.DataFrame,
    factor_col: str,
    fwd_col: str = "fwd_ret",
    q: int = C.DEFAULT_QUANTILES,
    min_n: int = C.MIN_N_IC,
    date_col: Optional[str] = None,
) -> pd.Series:
    """Average forward return per factor quantile, averaged across days.

    Grouping is equal-frequency within each date; days are equally weighted.
    """
    daily = _quantile_daily_means(panel, factor_col, fwd_col, q=q,
                                  min_n=min_n, date_col=date_col)
    if daily.empty:
        return pd.Series([float("nan")] * int(q), index=range(int(q)),
                         name="mean_forward_return")
    means = daily.mean(axis=0, skipna=True).reindex(range(int(q)))
    means.index.name = "quantile"
    means.name = "mean_forward_return"
    return means


def quantile_summary(
    panel: pd.DataFrame,
    factor_col: str,
    fwd_col: str = "fwd_ret",
    q: int = C.DEFAULT_QUANTILES,
    min_n: int = C.MIN_N_IC,
    date_col: Optional[str] = None,
) -> Dict[str, object]:
    """Return quantile group means, monotonicity and top-minus-bottom spread."""
    daily = _quantile_daily_means(panel, factor_col, fwd_col, q=q,
                                  min_n=min_n, date_col=date_col)
    if daily.empty:
        return {
            "group_returns": {int(i): float("nan") for i in range(int(q))},
            "monotonicity": float("nan"),
            "top_minus_bottom": float("nan"),
            "n_days": 0,
        }
    means = daily.mean(axis=0, skipna=True).reindex(range(int(q)))
    valid = means.notna()
    mono = float("nan")
    if int(valid.sum()) >= 2:
        mono = spearman_corr(np.arange(int(q))[valid.to_numpy()],
                             means[valid].to_numpy(), min_obs=2)
    top_bottom = float(means.iloc[-1] - means.iloc[0])
    return {
        "group_returns": {int(i): float(means.iloc[i]) for i in range(int(q))},
        "monotonicity": mono,
        "top_minus_bottom": top_bottom,
        "n_days": int(len(daily)),
    }


def rank_autocorrelation(
    panel: pd.DataFrame,
    factor_col: str,
    min_obs: int = C.MIN_OBS_AUTOCORR,
    date_col: Optional[str] = None,
) -> Dict[str, object]:
    """Cross-sectional rank autocorrelation between consecutive dates.

    A high value (e.g. > 0.9) means the cross-sectional ranking changes slowly
    and the factor is relatively persistent; low or negative values imply high
    turnover / unstable ranking.  It is a diagnostic, not a trading-cost model.
    """
    dates = _date_series(panel, date_col)
    codes = _code_series(panel)
    v = pd.to_numeric(panel[factor_col], errors="coerce")
    d = pd.DataFrame({"d": dates.to_numpy(), "c": codes.to_numpy(), "v": v.to_numpy()})
    d = d.dropna(subset=["d", "c", "v"])
    if not len(d):
        return {"ac1": float("nan"), "ac_mean": float("nan"),
                "n_pairs": 0, "median_overlap": 0}
    mat = d.pivot(index="d", columns="c", values="v").sort_index()
    ranked = mat.rank(axis=1, method="average")
    corrs, overlaps = [], []
    arr = ranked.to_numpy(dtype=float)
    for i in range(len(arr) - 1):
        a, b = arr[i], arr[i + 1]
        m = np.isfinite(a) & np.isfinite(b)
        ov = int(m.sum())
        if ov < int(min_obs):
            continue
        c = spearman_corr(a[m], b[m], min_obs=int(min_obs))
        if math.isfinite(c):
            corrs.append(c)
            overlaps.append(ov)
    if not corrs:
        return {"ac1": float("nan"), "ac_mean": float("nan"),
                "n_pairs": 0, "median_overlap": 0}
    return {
        "ac1": float(np.mean(corrs)),
        "ac_mean": float(np.mean(corrs)),
        "n_pairs": int(len(corrs)),
        "median_overlap": int(np.median(overlaps)),
    }


def max_correlation_with(
    panel: pd.DataFrame,
    factor_col: str,
    reference_cols: Optional[Sequence[str]],
    min_n: int = C.MIN_N_CORR,
    min_coverage: float = C.MIN_REFERENCE_COVERAGE,
) -> Dict[str, object]:
    """Maximum absolute Spearman correlation with a reference factor set.

    Missing reference columns are **not** silently ignored: if fewer than
    ``min_coverage`` of the requested columns exist, ``ValueError`` is raised.
    This prevents a misleading "low correlation with existing factors" result
    caused by comparing against an almost empty reference set.
    """
    if not reference_cols:
        return {"max_abs_corr": float("nan"), "column": None, "n": 0,
                "checked_columns": 0, "total_reference_columns": 0}
    refs = [c for c in dict.fromkeys(reference_cols) if c != factor_col]
    if not refs:
        return {"max_abs_corr": float("nan"), "column": None, "n": 0,
                "checked_columns": 0, "total_reference_columns": 0}
    present = [c for c in refs if c in panel.columns]
    if len(present) < float(min_coverage) * len(refs):
        raise ValueError(
            "max_correlation_with: panel contains %d/%d reference columns "
            "(< %.0f%% required); refusing to report a misleading correlation"
            % (len(present), len(refs), 100.0 * float(min_coverage))
        )
    x = pd.to_numeric(panel[factor_col], errors="coerce").to_numpy(dtype=float)
    best, best_col, best_n = float("nan"), None, 0
    for c in present:
        y = pd.to_numeric(panel[c], errors="coerce").to_numpy(dtype=float)
        m = np.isfinite(x) & np.isfinite(y)
        n = int(m.sum())
        if n < int(min_n):
            continue
        r = spearman_corr(x[m], y[m], min_obs=int(min_n))
        if math.isfinite(r) and (not math.isfinite(best) or abs(r) > best):
            best, best_col, best_n = abs(float(r)), c, n
    return {
        "max_abs_corr": best,
        "column": best_col,
        "n": best_n,
        "checked_columns": len(present),
        "total_reference_columns": len(refs),
    }


def split_half_oos(
    ics: Iterable[float],
    dates: Optional[Iterable] = None,
    fwd: int = C.PRIMARY_HORIZON,
    min_days: int = C.MIN_DAYS_SPLIT_HALF,
) -> Dict[str, object]:
    """Chronological split-half out-of-sample check.

    The series is split into an earlier and later half.  A factor is only
    labelled ``stable`` when both halves have the same sign and similar
    magnitude (symmetry ratio >= 0.25); a sign flip is an explicit warning
    sign of an unstable / possibly spurious factor.
    """
    a = np.asarray(list(ics) if not isinstance(ics, np.ndarray) else ics,
                   dtype=float).ravel()
    if dates is not None:
        ds = pd.to_datetime(pd.Series(list(dates)))
        if len(ds) == len(a):
            order = np.argsort(ds.to_numpy(), kind="mergesort")
            a = a[order]
    m = np.isfinite(a)
    a = a[m]
    n = int(len(a))
    base = {
        "n_days": n,
        "ic_half1": float("nan"),
        "ic_half2": float("nan"),
        "t_half2": float("nan"),
        "symmetry": float("nan"),
        "verdict": "insufficient",
    }
    if n < 2 * int(min_days):
        return base
    h = n // 2
    h1, h2 = a[:h], a[h:]
    ic1 = float(np.mean(h1))
    ic2 = float(np.mean(h2))
    t2, _ = newey_west_mean_t(h2, lag=max(1, int(fwd)))
    if not (math.isfinite(ic1) and math.isfinite(ic2)):
        base.update({"ic_half1": ic1, "ic_half2": ic2, "t_half2": float(t2)})
        return base
    a1, a2 = abs(ic1), abs(ic2)
    denom = max(a1, a2)
    sym = min(a1, a2) / denom if denom > 1e-12 else 0.0
    if (ic1 > 0) != (ic2 > 0) and a1 > 1e-12 and a2 > 1e-12:
        verdict = "sign_flip"
    elif sym < 0.25:
        verdict = "one_half_only"
    else:
        verdict = "stable"
    return {
        "n_days": n,
        "ic_half1": ic1,
        "ic_half2": ic2,
        "t_half2": float(t2),
        "symmetry": float(sym),
        "verdict": verdict,
    }


def horizon_ic_table(
    panel: pd.DataFrame,
    factor_col: str,
    horizons: Sequence[int] = C.DEFAULT_HORIZONS,
    price_col: str = "close",
    min_n: int = C.MIN_N_IC,
    min_finite: int = C.MIN_FINITE_IC,
) -> pd.DataFrame:
    """IC statistics at multiple forward horizons (factor decay view)."""
    if factor_col not in panel.columns:
        raise KeyError(f"factor column not found: {factor_col}")
    rows = []
    for h in horizons:
        h = int(h)
        fcol = f"fwd_{h}"
        work = panel
        if fcol not in panel.columns:
            work = panel.copy()
            work[fcol] = forward_return(work, h, price_col=price_col)
        ics, ds = daily_rank_ic(work, factor_col, fcol, min_n=min_n,
                                min_finite=min_finite)
        st = ic_stats(ics, ds, fwd=h)
        rows.append({
            "horizon": h,
            "n_days": st.get("n"),
            "ic": st.get("ic"),
            "icir": st.get("icir"),
            "t_nw": st.get("t_nw"),
            "positive_rate": st.get("positive_rate"),
        })
    return pd.DataFrame(rows)
