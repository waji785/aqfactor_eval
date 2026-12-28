# -*- coding: utf-8 -*-
"""Panel contract, normalization and forward-return construction."""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import config as C

CODE_ALIASES = ("stock_code", "code", "ts_code", "symbol")
DATE_ALIASES = ("trade_date", "Date", "date")
TIME_ALIASES = ("time", "Time")
KEY_COLUMNS = ("stock_code", "trade_date")


def _find_alias(columns: Sequence[str], aliases: Sequence[str]) -> Optional[str]:
    for name in aliases:
        if name in columns:
            return name
    lower = {str(c).lower(): c for c in columns}
    for name in aliases:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def _normalize_code(s: pd.Series) -> pd.Series:
    out = s.astype(str).str.strip()
    out = out.str.replace(r"\.(SH|SZ|BJ|sh|sz|bj)$", "", regex=True)
    numeric = out.str.fullmatch(r"\d{1,6}", na=False)
    if bool(numeric.any()):
        out.loc[numeric] = out.loc[numeric].str.zfill(6)
    return out


def _normalize_time(s: pd.Series) -> pd.Series:
    out = s.astype(str).str.strip()
    out = out.str.replace(r"^(\d):", r"0\1:", regex=True)
    return out


def normalize_panel(
    panel: pd.DataFrame,
    code_col: Optional[str] = None,
    date_col: Optional[str] = None,
    time_col: Optional[str] = None,
    *,
    sort: bool = True,
    copy: bool = True,
) -> pd.DataFrame:
    """Return a canonical panel with ``stock_code`` and ``trade_date`` keys.

    Accepted aliases are ``code`` / ``ts_code`` / ``symbol`` for stock code and
    ``Date`` / ``date`` for trade date.  ``.SH`` / ``.SZ`` / ``.BJ`` suffixes are
    removed from codes and numeric codes shorter than 6 digits are zero-padded.

    The function is intentionally strict: missing keys, duplicated keys after
    normalization, or invalid dates raise ``ValueError`` rather than silently
    changing the sample.
    """
    if not isinstance(panel, pd.DataFrame):
        raise TypeError("panel must be a pandas DataFrame")
    if panel.empty:
        raise ValueError("panel is empty")
    out = panel.copy() if copy else panel
    cols = list(out.columns)

    ccol = code_col or _find_alias(cols, CODE_ALIASES)
    dcol = date_col or _find_alias(cols, DATE_ALIASES)
    tcol = time_col or _find_alias(cols, TIME_ALIASES)
    if ccol is None or ccol not in out.columns:
        raise ValueError("panel needs a stock code column (stock_code/code/ts_code/symbol)")
    if dcol is None or dcol not in out.columns:
        raise ValueError("panel needs a date column (trade_date/Date/date)")

    if ccol != "stock_code":
        if "stock_code" in out.columns:
            out = out.drop(columns=["stock_code"])
        out = out.rename(columns={ccol: "stock_code"})
    if dcol != "trade_date":
        if "trade_date" in out.columns:
            out = out.drop(columns=["trade_date"])
        out = out.rename(columns={dcol: "trade_date"})
    if tcol is not None and tcol != "time":
        if "time" in out.columns:
            out = out.drop(columns=["time"])
        out = out.rename(columns={tcol: "time"})

    out["stock_code"] = _normalize_code(out["stock_code"])
    dates = pd.to_datetime(out["trade_date"], errors="coerce")
    bad_dates = int(dates.isna().sum())
    if bad_dates:
        raise ValueError(f"panel has {bad_dates} invalid trade_date values")
    out["trade_date"] = dates.dt.normalize()
    if "time" in out.columns:
        out["time"] = _normalize_time(out["time"])

    keys = ["stock_code", "trade_date"] + (["time"] if "time" in out.columns else [])
    dup = int(out.duplicated(subset=keys, keep=False).sum())
    if dup:
        raise ValueError(f"panel has {dup} duplicated rows on key {keys}")

    if sort:
        out = out.sort_values(keys, kind="mergesort").reset_index(drop=True)
    else:
        out = out.reset_index(drop=True)
    return out


def detect_date_col(panel: pd.DataFrame) -> str:
    if "trade_date" in panel.columns:
        return "trade_date"
    for c in ("Date", "date"):
        if c in panel.columns:
            return c
    raise KeyError("panel has no trade_date / Date / date column")


def forward_return(
    panel: pd.DataFrame,
    horizon: int,
    price_col: str = "close",
    code_col: str = "stock_code",
    date_col: str = "trade_date",
) -> pd.Series:
    """Compute ``close[t+h] / close[t] - 1`` per stock without cross-stock leakage."""
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if price_col not in panel.columns:
        raise KeyError(f"price column not found: {price_col}")
    if code_col not in panel.columns or date_col not in panel.columns:
        raise KeyError("panel needs stock_code and trade_date columns")
    d = panel[[code_col, date_col, price_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values([code_col, date_col], kind="mergesort")
    price = pd.to_numeric(d[price_col], errors="coerce")
    future = price.groupby(d[code_col], sort=False).shift(-int(horizon))
    ret = future / price.replace(0, np.nan) - 1.0
    # preserve the caller's index after sorting so assignment is unambiguous
    ret.index = d.index
    return ret.reindex(panel.index)


def add_forward_returns(
    panel: pd.DataFrame,
    horizons: Sequence[int] = C.DEFAULT_HORIZONS,
    price_col: str = "close",
    code_col: str = "stock_code",
    date_col: str = "trade_date",
    primary_horizon: int = C.PRIMARY_HORIZON,
    primary_col: str = "fwd_ret",
) -> pd.DataFrame:
    """Attach ``fwd_{h}`` columns and a primary ``fwd_ret`` column.

    Rows are sorted by stock and date and the returned frame has a fresh
    RangeIndex.  The last ``h`` observations of each stock are NaN by
    construction, which is the correct, non-leaky definition of forward return.
    """
    out = panel.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values([code_col, date_col], kind="mergesort").reset_index(drop=True)
    if price_col not in out.columns:
        raise KeyError(f"price column not found: {price_col}")
    price = pd.to_numeric(out[price_col], errors="coerce")
    grp = out.groupby(code_col, sort=False)[price_col]
    # Rebuild numeric group from original order (groupby on out preserves order)
    for h in horizons:
        h = int(h)
        if h <= 0:
            raise ValueError("horizons must be positive")
        future = pd.to_numeric(grp.shift(-h), errors="coerce")
        out[f"fwd_{h}"] = future / price.replace(0, np.nan) - 1.0
    if primary_horizon is not None:
        if int(primary_horizon) in {int(h) for h in horizons}:
            out[primary_col] = out[f"fwd_{int(primary_horizon)}"]
        elif f"fwd_{int(primary_horizon)}" in out.columns:
            out[primary_col] = out[f"fwd_{int(primary_horizon)}"]
        else:
            # Allow callers to request a primary horizon outside the table.
            h = int(primary_horizon)
            future = pd.to_numeric(grp.shift(-h), errors="coerce")
            out[primary_col] = future / price.replace(0, np.nan) - 1.0
    return out


def panel_summary(panel: pd.DataFrame) -> dict:
    """Compact structural summary for reports."""
    dcol = detect_date_col(panel)
    ccol = "stock_code" if "stock_code" in panel.columns else None
    dates = pd.to_datetime(panel[dcol])
    out = {
        "rows": int(len(panel)),
        "stocks": int(panel[ccol].nunique()) if ccol else None,
        "dates": int(dates.nunique()),
        "date_min": str(dates.min().date()) if len(dates) else None,
        "date_max": str(dates.max().date()) if len(dates) else None,
        "columns": int(len(panel.columns)),
    }
    if "time" in panel.columns:
        out["times"] = int(panel["time"].astype(str).nunique())
    return out


def resolve_forward_columns(panel: pd.DataFrame, horizons: Iterable[int]) -> Tuple[list, list]:
    """Return (present_fwd_cols, missing_horizons)."""
    present, missing = [], []
    for h in horizons:
        col = f"fwd_{int(h)}"
        if col in panel.columns:
            present.append(col)
        else:
            missing.append(int(h))
    return present, missing
