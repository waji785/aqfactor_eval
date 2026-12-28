# -*- coding: utf-8 -*-
"""Single-factor evaluation pipeline and cost gate."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from . import config as C
from .metrics import (
    daily_rank_ic,
    ic_stats,
    max_correlation_with,
    quantile_summary,
    rank_autocorrelation,
    split_half_oos,
)
from .neutralization import neutralized_ic
from .spec import FactorEvaluation, TestSpec
from .stats import is_significant, multiple_testing_threshold


def net_of_cost(
    gross_return: float,
    turnover: float,
    roundtrip_bp: float = C.DEFAULT_COST_BP_ROUNDTRIP,
) -> float:
    """Net return after transaction costs.

    ``turnover`` is a fraction (e.g. 0.5 = 50% of the portfolio replaced);
    ``roundtrip_bp`` is round-trip cost in basis points (e.g. 30 = 0.30%).
    """
    return float(gross_return) - float(turnover) * float(roundtrip_bp) / 10000.0


def cost_gate(
    gross_return: float,
    turnover: float,
    roundtrip_bp: float = C.DEFAULT_COST_BP_ROUNDTRIP,
    min_net: float = 0.0,
) -> Dict[str, Any]:
    """Return a cost-sensitivity result and whether net return clears a floor."""
    net = net_of_cost(gross_return, turnover, roundtrip_bp)
    passed = bool(math.isfinite(net) and net > float(min_net))
    return {
        "gross_return": float(gross_return),
        "turnover": float(turnover),
        "roundtrip_bp": float(roundtrip_bp),
        "net_return": net,
        "min_net": float(min_net),
        "pass": passed,
    }


def evaluate_factor_series(
    panel: pd.DataFrame,
    series: Sequence[float] | pd.Series,
    factor_name: str,
    spec: Optional[TestSpec] = None,
    *,
    ref_cols: Optional[Sequence[str]] = None,
    **overrides: Any,
) -> FactorEvaluation:
    """Evaluate a factor series aligned positionally with ``panel``."""
    if spec is None:
        spec = TestSpec(factor=factor_name)
    else:
        if spec.factor != factor_name:
            spec = replace(spec, factor=factor_name)
    if overrides:
        spec = replace(spec, **overrides)

    vals = np.asarray(series, dtype=float).ravel()
    if len(vals) != len(panel):
        raise ValueError(
            f"factor series length {len(vals)} != panel rows {len(panel)}"
        )
    work = panel.copy()
    tmp_col = "__aqfe_factor__"
    while tmp_col in work.columns:
        tmp_col = "_" + tmp_col
    work[tmp_col] = vals

    coverage = float(np.isfinite(vals).mean()) if len(vals) else float("nan")
    ics, dates = daily_rank_ic(
        work,
        tmp_col,
        fwd_col=spec.fwd_col,
        min_n=spec.min_n,
        min_finite=spec.min_finite,
    )
    if not len(ics):
        return FactorEvaluation(
            factor=factor_name,
            spec=spec,
            coverage=coverage,
            error="no valid cross-sectional IC days (check panel size / fwd column)",
        )
    stats = ic_stats(ics, dates, fwd=spec.fwd, recent_window=spec.recent_window)
    quant = quantile_summary(
        work, tmp_col, fwd_col=spec.fwd_col, q=spec.q, min_n=spec.min_n
    )
    ac = rank_autocorrelation(work, tmp_col)
    half = split_half_oos(
        ics, dates=dates, fwd=spec.fwd, min_days=spec.min_half_days
    )
    redundancy: Dict[str, Any] = {}
    if ref_cols is not None:
        redundancy = max_correlation_with(
            work,
            tmp_col,
            ref_cols,
            min_n=spec.min_corr_n,
            min_coverage=spec.ref_coverage,
        )
    threshold = multiple_testing_threshold(spec.n_tests)
    t_nw = float(stats.get("t_nw", float("nan")))
    pass_mt = bool(is_significant(t_nw, spec.n_tests))
    pass_yearly = bool(stats.get("yearly_consistent", False))
    mt = {
        "n_tests": int(spec.n_tests),
        "threshold": threshold,
        "pass_mt": pass_mt,
        "pass_yearly": pass_yearly,
        "pass_ic": bool(pass_mt and pass_yearly),
    }
    neu: Dict[str, Any] = {}
    if spec.neutralization:
        try:
            neu = neutralized_ic(
                work,
                tmp_col,
                fwd_col=spec.fwd_col,
                fwd=spec.fwd,
                min_n=spec.min_n,
                min_finite=spec.min_finite,
                n_tests=spec.n_tests,
            )
        except Exception as exc:  # pragma: no cover - defensive
            neu = {"verdict": "error", "error": f"{type(exc).__name__}: {exc}"}
    return FactorEvaluation(
        factor=factor_name,
        spec=spec,
        coverage=coverage,
        ic_stats=stats,
        quantile=quant,
        autocorr=ac,
        redundancy=redundancy,
        split_half=half,
        multiple_testing=mt,
        neutralization=neu,
    )


def evaluate_factor(
    panel: pd.DataFrame,
    factor_col: str,
    spec: Optional[TestSpec] = None,
    *,
    ref_cols: Optional[Sequence[str]] = None,
    **overrides: Any,
) -> FactorEvaluation:
    """Evaluate a factor already stored as a column in ``panel``."""
    if factor_col not in panel.columns:
        raise KeyError(f"factor column not found: {factor_col}")
    return evaluate_factor_series(
        panel,
        pd.to_numeric(panel[factor_col], errors="coerce").to_numpy(),
        factor_col,
        spec=spec,
        ref_cols=ref_cols,
        **overrides,
    )


def evaluate_factor_table(
    panel: pd.DataFrame,
    factors: Sequence[str],
    spec: Optional[TestSpec] = None,
    *,
    ref_cols: Optional[Sequence[str]] = None,
    **overrides: Any,
) -> pd.DataFrame:
    """Evaluate several factors and return a flat ledger DataFrame.

    When no explicit ``spec`` is supplied, ``n_tests`` defaults to the number
    of factors in this call so the multiple-testing threshold reflects the
    family size.
    """
    factors = list(factors)
    base = spec or TestSpec(factor="", n_tests=len(factors))
    if overrides:
        base = replace(base, **overrides)
    rows = []
    for f in factors:
        try:
            ev = evaluate_factor(panel, f, spec=base, ref_cols=ref_cols)
            rows.append(ev.ledger_row())
        except Exception as exc:
            rows.append({"factor": f, "fwd": base.fwd, "n_tests": base.n_tests,
                         "error": f"{type(exc).__name__}: {exc}"})
    return pd.DataFrame(rows)
