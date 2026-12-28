# -*- coding: utf-8 -*-
"""Synthetic-only demo panel and factor functions.

No real market data, vendor data, proprietary factors or strategy results are
included anywhere in this module.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from .diagnostics import FactorSpec


def make_synthetic_panel(
    n_stocks: int = 260,
    n_days: int = 240,
    start: str = "2023-01-02",
    seed: int = 20260101,
    n_industries: int = 8,
) -> pd.DataFrame:
    """Build a synthetic daily panel with a persistent latent alpha signal.

    The generated prices embed a small predictable component: next-day returns
    depend weakly on the previous day's latent signal ``synth_signal``.  This
    makes the demo factor evaluable while all data remains fully synthetic.
    """
    rng = np.random.default_rng(int(seed))
    dates = pd.bdate_range(start=start, periods=int(n_days))
    T, N = len(dates), int(n_stocks)
    codes = [f"{i:06d}" for i in range(1, N + 1)]
    industries = np.array([f"IND{i % int(n_industries)}" for i in range(N)])

    # Persistent latent signal per stock (AR(1)).
    z = np.zeros((T, N), dtype=float)
    eps_z = rng.standard_normal((T, N))
    for t in range(T):
        z[t] = (0.97 * z[t - 1] + eps_z[t]) if t else eps_z[t]
    # Cross-sectional de-mean each day so the factor is roughly market neutral.
    z = z - z.mean(axis=1, keepdims=True)

    # Market and industry return components.
    mkt = rng.normal(0.0002, 0.008, size=T)
    ind_shock = rng.normal(0.0, 0.004, size=(T, int(n_industries)))
    ind_idx = np.arange(N) % int(n_industries)
    noise = rng.normal(0.0, 0.014, size=(T, N))
    ret = np.zeros((T, N), dtype=float)
    for t in range(T):
        signal_prev = z[t - 1] if t > 0 else np.zeros(N)
        ret[t] = (
            mkt[t]
            + ind_shock[t, ind_idx]
            + 0.00028 * signal_prev
            + noise[t]
        )
    ret = np.clip(ret, -0.18, 0.18)

    base_price = rng.uniform(12.0, 90.0, size=N)
    close = np.empty((T, N), dtype=float)
    close[0] = base_price
    for t in range(1, T):
        close[t] = close[t - 1] * (1.0 + ret[t])
    close = np.maximum(close, 0.5)

    open_ = np.empty_like(close)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.003, size=(T - 1, N)))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.004, size=(T, N))))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.004, size=(T, N))))
    low = np.maximum(low, 0.1)

    base_volume = rng.uniform(3e4, 2e5, size=N)
    volume = base_volume[None, :] * np.exp(rng.normal(0.0, 0.55, size=(T, N)))
    volume *= (1.0 + 0.4 * np.abs(ret))
    volume = np.maximum(volume, 1.0)
    # A small zero-volume / ST minority keeps diagnostics realistic.
    zero_mask = rng.random(size=(T, N)) < 0.005
    volume[zero_mask] = 0.0
    is_st = (rng.random(size=(T, N)) < 0.01).astype(np.int8)
    base_cap = rng.uniform(2e9, 2e11, size=N)
    market_cap = base_cap[None, :] * (close / close[0][None, :])

    frames = []
    for j, code in enumerate(codes):
        pct_chg = np.zeros(T, dtype=float)
        pct_chg[1:] = (close[1:, j] / close[:-1, j] - 1.0) * 100.0
        frames.append(pd.DataFrame({
            "stock_code": code,
            "trade_date": dates,
            "open": open_[:, j],
            "high": high[:, j],
            "low": low[:, j],
            "close": close[:, j],
            "volume": volume[:, j],
            "amount": volume[:, j] * close[:, j],
            "market_cap": market_cap[:, j],
            "CircMv": market_cap[:, j],
            "industry": industries[j],
            "is_st": is_st[:, j],
            "pct_chg": pct_chg,
            "synth_signal": z[:, j],
        }))
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["stock_code", "trade_date"], kind="mergesort").reset_index(drop=True)
    return panel


def factor_synthetic_alpha(df: pd.DataFrame) -> pd.Series:
    """Good demo factor: persistent synthetic latent signal."""
    return pd.to_numeric(df["synth_signal"], errors="coerce")


def factor_momentum_20(df: pd.DataFrame) -> pd.Series:
    """Price-derived momentum example, robust to input row order."""
    d = df.sort_values(["stock_code", "trade_date"], kind="mergesort")
    r = d.groupby("stock_code", sort=False)["close"].pct_change(20)
    return r.reindex(df.index)


def factor_lookahead_5d(df: pd.DataFrame) -> pd.Series:
    """Deliberately leaky factor: uses future 5-day return."""
    g = df.groupby("stock_code", sort=False)["close"]
    return g.shift(-5) / df["close"] - 1.0


def factor_row_order_dependent(df: pd.DataFrame) -> pd.Series:
    """Deliberately buggy factor: ungrouped shift depends on physical row order."""
    return df["synth_signal"].shift(1)


def factor_low_coverage(df: pd.DataFrame) -> pd.Series:
    """Sparse factor: defined for only ~40% of stocks."""
    mask = df["stock_code"].astype(str).str[-1].astype(int) % 5 < 2
    return pd.to_numeric(df["synth_signal"], errors="coerce").where(mask)


def factor_noise(df: pd.DataFrame) -> pd.Series:
    """Deterministic pseudo-noise factor with no embedded signal."""
    last2 = df["stock_code"].astype(str).str[-2:].astype(int)
    return np.sin(pd.to_numeric(df["close"], errors="coerce") * 0.137 + last2 * 0.71)


def demo_factor_specs() -> List[FactorSpec]:
    """Return the synthetic demo factor specs."""
    return [
        FactorSpec(
            name="synthetic_alpha",
            fn=factor_synthetic_alpha,
            level="day",
            required_columns=("synth_signal",),
            library="synthetic",
            description="Persistent latent signal with positive expected IC.",
        ),
        FactorSpec(
            name="momentum_20",
            fn=factor_momentum_20,
            level="day",
            required_columns=("stock_code", "trade_date", "close"),
            library="synthetic",
            description="20-day price momentum, sorted internally.",
        ),
        FactorSpec(
            name="lookahead_5d",
            fn=factor_lookahead_5d,
            level="day",
            required_columns=("stock_code", "trade_date", "close"),
            library="synthetic",
            description="Deliberately leaky factor using future 5-day return.",
        ),
        FactorSpec(
            name="row_order_dependent",
            fn=factor_row_order_dependent,
            level="day",
            required_columns=("synth_signal",),
            library="synthetic",
            description="Deliberately row-order-dependent ungrouped shift.",
        ),
        FactorSpec(
            name="low_coverage",
            fn=factor_low_coverage,
            level="day",
            required_columns=("stock_code", "synth_signal"),
            library="synthetic",
            description="Sparse factor covering ~20% of stocks.",
        ),
        FactorSpec(
            name="noise",
            fn=factor_noise,
            level="day",
            required_columns=("stock_code", "close"),
            library="synthetic",
            description="Deterministic noise factor without embedded signal.",
        ),
    ]


def make_synthetic_intraday_panel(
    n_stocks: int = 8,
    n_days: int = 6,
    bars_per_day: int = 4,
    seed: int = 20260102,
) -> pd.DataFrame:
    """Small intraday panel used by cap-timing diagnostics tests."""
    rng = np.random.default_rng(int(seed))
    dates = pd.bdate_range("2024-01-02", periods=int(n_days))
    times = ["09:30", "10:30", "13:30", "14:30"][: int(bars_per_day)]
    rows = []
    for j in range(int(n_stocks)):
        code = f"{j + 1:06d}"
        cap = float(1e9 * (j + 1))
        for di, d in enumerate(dates):
            day_cap = cap * (1.0 + 0.02 * di)
            for ti, tm in enumerate(times):
                rows.append({
                    "stock_code": code,
                    "trade_date": d,
                    "time": tm,
                    "close": 10.0 + j + 0.01 * ti + rng.normal(0, 0.02),
                    "market_cap": day_cap,
                    "volume": float(rng.integers(1000, 50000)),
                })
    return pd.DataFrame(rows)
