# -*- coding: utf-8 -*-
"""aqfactor-eval: factor evaluation and diagnostics with statistical discipline."""
from __future__ import annotations

__version__ = "0.1.0"

from .config import (
    DEFAULT_COST_BP_ROUNDTRIP,
    DEFAULT_HORIZONS,
    DEFAULT_QUANTILES,
    MIN_N_CORR,
    MIN_N_IC,
    PRIMARY_HORIZON,
    multiple_testing_threshold,
)
from .demo import run_demo
from .diagnostics import (
    CheckResult,
    DiagnosticsConfig,
    DiagnosticsReport,
    FactorDiagnostic,
    FactorSpec,
    run_diagnostics,
)
from .evaluation import (
    cost_gate,
    evaluate_factor,
    evaluate_factor_series,
    evaluate_factor_table,
    net_of_cost,
)
from .metrics import (
    daily_rank_ic,
    daily_rank_ic_reference,
    horizon_ic_table,
    ic_stats,
    max_correlation_with,
    quantile_group_returns,
    quantile_summary,
    rank_autocorrelation,
    split_half_oos,
)
from .neutralization import neutralized_ic, neutralize_factor
from .panel import (
    add_forward_returns,
    detect_date_col,
    forward_return,
    normalize_panel,
    panel_summary,
)
from .spec import EvaluationError, FactorEvaluation, TestSpec
from .stats import (
    is_significant,
    newey_west_mean_t,
    newey_west_slope_t,
    normal_two_sided_p,
    spearman_corr,
)
from .synthetic import (
    demo_factor_specs,
    make_synthetic_intraday_panel,
    make_synthetic_panel,
)
from .viz import (
    decay_curve_svg,
    gate_matrix_svg,
    half_sample_bars_svg,
    ic_histogram_svg,
    ic_series_svg,
    ic_vs_t_scatter_svg,
    neutralization_bars_svg,
    quantile_bars_svg,
    single_factor_charts,
    write_svg,
)

__all__ = [
    "__version__",
    # config / spec
    "DEFAULT_COST_BP_ROUNDTRIP",
    "DEFAULT_HORIZONS",
    "DEFAULT_QUANTILES",
    "MIN_N_CORR",
    "MIN_N_IC",
    "PRIMARY_HORIZON",
    "multiple_testing_threshold",
    "TestSpec",
    "FactorEvaluation",
    "EvaluationError",
    # panel
    "normalize_panel",
    "forward_return",
    "add_forward_returns",
    "panel_summary",
    "detect_date_col",
    # stats
    "normal_two_sided_p",
    "newey_west_mean_t",
    "newey_west_slope_t",
    "spearman_corr",
    "is_significant",
    # metrics
    "daily_rank_ic",
    "daily_rank_ic_reference",
    "ic_stats",
    "quantile_group_returns",
    "quantile_summary",
    "rank_autocorrelation",
    "max_correlation_with",
    "split_half_oos",
    "horizon_ic_table",
    # neutralization
    "neutralize_factor",
    "neutralized_ic",
    # evaluation
    "net_of_cost",
    "cost_gate",
    "evaluate_factor_series",
    "evaluate_factor",
    "evaluate_factor_table",
    # diagnostics
    "FactorSpec",
    "CheckResult",
    "FactorDiagnostic",
    "DiagnosticsConfig",
    "DiagnosticsReport",
    "run_diagnostics",
    # synthetic / demo
    "make_synthetic_panel",
    "make_synthetic_intraday_panel",
    "demo_factor_specs",
    "run_demo",
    # visual diagnostics (zero-dependency SVG)
    "ic_series_svg",
    "ic_histogram_svg",
    "quantile_bars_svg",
    "decay_curve_svg",
    "neutralization_bars_svg",
    "half_sample_bars_svg",
    "ic_vs_t_scatter_svg",
    "gate_matrix_svg",
    "single_factor_charts",
    "write_svg",
]
