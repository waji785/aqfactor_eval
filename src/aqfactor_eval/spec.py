# -*- coding: utf-8 -*-
"""Evaluation specification and reusable result containers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict

from . import config as C


@dataclass(frozen=True)
class TestSpec:
    """Single factor-test specification.

    ``n_tests`` is the number of hypotheses in the family used for the
    multiple-testing threshold.  It should be the number of factors actually
    evaluated in this research batch, not just the one currently displayed.
    """

    factor: str
    fwd: int = C.PRIMARY_HORIZON
    fwd_col: str = "fwd_ret"
    q: int = C.DEFAULT_QUANTILES
    min_n: int = C.MIN_N_IC
    min_finite: int = C.MIN_FINITE_IC
    n_tests: int = 1
    recent_window: int = 250
    min_corr_n: int = C.MIN_N_CORR
    ref_coverage: float = C.MIN_REFERENCE_COVERAGE
    cost_bp_roundtrip: float = C.DEFAULT_COST_BP_ROUNDTRIP
    min_half_days: int = C.MIN_DAYS_SPLIT_HALF
    neutralization: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FactorEvaluation:
    """Structured single-factor evaluation result."""

    factor: str
    spec: TestSpec
    coverage: float = float("nan")
    ic_stats: Dict[str, Any] = field(default_factory=dict)
    quantile: Dict[str, Any] = field(default_factory=dict)
    autocorr: Dict[str, Any] = field(default_factory=dict)
    redundancy: Dict[str, Any] = field(default_factory=dict)
    split_half: Dict[str, Any] = field(default_factory=dict)
    multiple_testing: Dict[str, Any] = field(default_factory=dict)
    neutralization: Dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def ledger_row(self) -> Dict[str, Any]:
        """Flatten the result into one ledger-friendly row."""
        st = self.ic_stats or {}
        q = self.quantile or {}
        ac = self.autocorr or {}
        red = self.redundancy or {}
        half = self.split_half or {}
        mt = self.multiple_testing or {}
        neu = self.neutralization or {}
        row = {
            "factor": self.factor,
            "fwd": self.spec.fwd,
            "q": self.spec.q,
            "n_tests": self.spec.n_tests,
            "coverage": self.coverage,
            "n_days": st.get("n"),
            "ic": st.get("ic"),
            "ic_std": st.get("ic_std"),
            "icir": st.get("icir"),
            "t_nw": st.get("t_nw"),
            "p_nw": st.get("p_nw"),
            "positive_rate": st.get("positive_rate"),
            "recent_ic": st.get("recent_ic"),
            "n_years": st.get("n_years"),
            "positive_years": st.get("positive_years"),
            "yearly_consistent": st.get("yearly_consistent"),
            "quantile_monotonicity": q.get("monotonicity"),
            "top_minus_bottom": q.get("top_minus_bottom"),
            "ac1": ac.get("ac1"),
            "max_abs_corr": red.get("max_abs_corr"),
            "corr_column": red.get("column"),
            "ic_half1": half.get("ic_half1"),
            "ic_half2": half.get("ic_half2"),
            "t_half2": half.get("t_half2"),
            "split_verdict": half.get("verdict"),
            "mt_threshold": mt.get("threshold"),
            "pass_mt": mt.get("pass_mt"),
            "pass_yearly": mt.get("pass_yearly"),
            "pass_ic": mt.get("pass_ic"),
            "neutral_ic": neu.get("neutral_ic"),
            "neutral_t": neu.get("neutral_t"),
            "neutral_retention": neu.get("retention"),
            "error": self.error,
        }
        return row


class EvaluationError(Exception):
    """Raised when an evaluation cannot be computed."""
