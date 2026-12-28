# -*- coding: utf-8 -*-
"""Code-level factor diagnostics: leakage, order dependence and timing checks.

These checks complement statistical IC evaluation.  A factor can have a
beautiful IC and still be unusable if it uses future data, depends on row
order, uses same-day market cap at intraday frequency, or is mostly NaN.
"""
from __future__ import annotations

import inspect
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import config as C
from .panel import detect_date_col, normalize_panel, panel_summary

STATUS_SEVERITY = {"PASS": 0, "SKIP": 0, "WARN": 1, "MISSING_DATA": 2, "ERROR": 3, "BLOCKER": 4}


@dataclass
class FactorSpec:
    """Factor function plus metadata used by the diagnostics runner."""

    name: str
    fn: Callable[[pd.DataFrame], Any]
    level: str = "day"              # "day" or "bar"
    required_columns: Tuple[str, ...] = ()
    library: str = "custom"
    description: str = ""

    @property
    def factor_id(self) -> str:
        return f"{self.library}.{self.name}" if self.library else self.name

    def __post_init__(self):
        if self.level not in ("day", "bar"):
            raise ValueError("factor level must be 'day' or 'bar'")


@dataclass
class CheckResult:
    name: str
    status: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FactorDiagnostic:
    factor_id: str
    library: str
    factor: str
    level_declared: str
    status: str = "PASS"
    checks: Dict[str, CheckResult] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def add(self, result: CheckResult) -> None:
        self.checks[result.name] = result
        cur = STATUS_SEVERITY.get(self.status, 0)
        new = STATUS_SEVERITY.get(result.status, 0)
        if new > cur:
            self.status = result.status
        if result.message:
            if result.status in ("BLOCKER", "ERROR", "MISSING_DATA", "WARN"):
                self.notes.append(f"{result.name}: {result.message}")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["checks"] = {k: v.to_dict() for k, v in self.checks.items()}
        return d


@dataclass
class DiagnosticsConfig:
    min_coverage: float = C.DIAGNOSTIC_MIN_COVERAGE
    extreme_ratio: float = C.DIAGNOSTIC_EXTREME_RATIO
    tolerance: float = C.DIAGNOSTIC_TOL
    future_fraction: float = C.DIAGNOSTIC_FUTURE_FRACTION
    min_tradable_share: float = C.DIAGNOSTIC_MIN_TRADABLE_SHARE
    seed: int = C.DIAGNOSTIC_SHUFFLE_SEED
    check_order: bool = True
    check_future: bool = True
    check_static: bool = True
    check_cap_timing: bool = True
    check_tradability: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DiagnosticsReport:
    panel_summary: Dict[str, Any]
    summary: pd.DataFrame
    details: List[Dict[str, Any]]
    config: DiagnosticsConfig
    elapsed_sec: float = 0.0

    @property
    def status_counts(self) -> Dict[str, int]:
        if self.summary.empty or "status" not in self.summary.columns:
            return {}
        return {str(k): int(v) for k, v in self.summary["status"].value_counts().items()}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "panel": self.panel_summary,
            "status_counts": self.status_counts,
            "elapsed_sec": self.elapsed_sec,
            "config": self.config.to_dict(),
            "factors": self.summary.to_dict(orient="records"),
            "details": self.details,
        }

    def write(self, out_dir: str) -> Dict[str, str]:
        """Write summary CSV, details JSON, run JSON, gate SVG and standalone HTML."""
        from .report import write_json, write_diagnostics_html
        from .viz import gate_matrix_svg, write_svg

        os.makedirs(out_dir, exist_ok=True)
        summary_path = os.path.join(out_dir, "diagnostics_summary.csv")
        details_path = os.path.join(out_dir, "diagnostics_details.json")
        run_path = os.path.join(out_dir, "diagnostics_run.json")
        html_path = os.path.join(out_dir, "diagnostics_report.html")
        self.summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
        write_json(details_path, self.details)
        write_json(run_path, self.to_dict() | {"factors": self.summary.to_dict(orient="records")})
        charts: Optional[Dict[str, str]] = None
        gate_path = ""
        if self.summary is not None and not self.summary.empty:
            try:
                gate_svg = gate_matrix_svg(self.summary)
                gate_path = os.path.join(out_dir, "charts", "gate_matrix.svg")
                write_svg(gate_path, gate_svg)
                charts = {"Diagnostics gate matrix": gate_svg}
            except Exception:
                charts = None
        write_diagnostics_html(self, html_path, charts=charts)
        result = {
            "summary_csv": summary_path,
            "details_json": details_path,
            "run_json": run_path,
            "html": html_path,
        }
        if gate_path:
            result["gate_matrix_svg"] = gate_path
        return result


def _key_columns(panel: pd.DataFrame) -> List[str]:
    keys = ["stock_code", "trade_date"]
    if "time" in panel.columns:
        keys.append("time")
    return keys


def _key_frame(panel: pd.DataFrame) -> pd.DataFrame:
    keys = _key_columns(panel)
    d = panel[keys].copy()
    d["trade_date"] = pd.to_datetime(d["trade_date"])
    if "time" in d.columns:
        d["time"] = d["time"].astype(str)
    return d.reset_index(drop=True)


def _call_factor(spec: FactorSpec, panel: pd.DataFrame) -> pd.Series:
    work = panel.copy().reset_index(drop=True)
    out = spec.fn(work)
    if isinstance(out, pd.DataFrame):
        if out.shape[1] != 1:
            raise ValueError(f"factor {spec.name!r} must return a single series")
        out = out.iloc[:, 0]
    if isinstance(out, pd.Series) and not out.index.equals(work.index):
        if out.index.is_unique and len(out) == len(work) and work.index.isin(out.index).all():
            out = out.reindex(work.index)
    arr = np.asarray(out).ravel()
    if len(arr) != len(work):
        raise ValueError(
            f"factor {spec.name!r} returned {len(arr)} values for {len(work)} panel rows"
        )
    vals = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=float)
    vals = np.where(np.isfinite(vals), vals, np.nan)
    return pd.Series(vals, index=panel.index, name=spec.name)


def _compare_keyed(
    panel_a: pd.DataFrame,
    series_a: pd.Series,
    panel_b: pd.DataFrame,
    series_b: pd.Series,
    *,
    only_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    keys = _key_columns(panel_a)
    ka = _key_frame(panel_a)
    kb = _key_frame(panel_b)
    ka["_a"] = np.asarray(series_a)
    kb["_b"] = np.asarray(series_b)
    if only_keys is not None:
        kb = kb[kb["stock_code"].isin(only_keys)]
    m = ka.merge(kb, on=keys, how="left")
    both_finite = np.isfinite(m["_a"].to_numpy(dtype=float)) & np.isfinite(m["_b"].to_numpy(dtype=float))
    na_a = ~np.isfinite(m["_a"].to_numpy(dtype=float))
    na_b = ~np.isfinite(m["_b"].to_numpy(dtype=float))
    na_mismatch = int((na_a != na_b).sum())
    maxdiff = 0.0
    if bool(both_finite.any()):
        diff = np.abs(m.loc[both_finite, "_a"].astype(float).to_numpy()
                      - m.loc[both_finite, "_b"].astype(float).to_numpy())
        maxdiff = float(np.max(diff)) if len(diff) else 0.0
    elif na_mismatch == 0:
        maxdiff = 0.0
    else:
        maxdiff = float("nan")
    return {
        "rows": int(len(m)),
        "both_finite": int(both_finite.sum()),
        "na_mismatch": na_mismatch,
        "maxdiff": maxdiff,
    }


def check_panel_integrity(panel: pd.DataFrame) -> CheckResult:
    keys = _key_columns(panel)
    dup = int(panel.duplicated(subset=keys, keep=False).sum())
    nulls = int(panel[keys].isna().any(axis=1).sum())
    metrics = panel_summary(panel) | {"duplicate_key_rows": dup, "null_key_rows": nulls}
    st = "BLOCKER" if dup or nulls else "PASS"
    msg = "" if st == "PASS" else "panel has duplicate or null keys"
    return CheckResult("panel_integrity", st, metrics, msg)


def check_coverage(spec: FactorSpec, s: pd.Series, cfg: DiagnosticsConfig) -> CheckResult:
    vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(vals)
    cov = float(finite.mean()) if len(vals) else float("nan")
    zero_share = float((vals[finite] == 0).mean()) if bool(finite.any()) else float("nan")
    metrics = {
        "coverage": cov,
        "finite_rows": int(finite.sum()),
        "zero_share": zero_share,
        "nunique": int(pd.Series(vals[finite]).nunique()) if bool(finite.any()) else 0,
    }
    if int(finite.sum()) == 0:
        return CheckResult("coverage", "BLOCKER", metrics, "factor has no finite values")
    if cov < float(cfg.min_coverage):
        return CheckResult("coverage", "WARN", metrics,
                           f"coverage {cov:.1%} < {cfg.min_coverage:.0%}")
    return CheckResult("coverage", "PASS", metrics, "")


def check_extremes(s: pd.Series, cfg: DiagnosticsConfig) -> CheckResult:
    vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return CheckResult("extremes", "SKIP", {"n": 0}, "all NaN")
    q = np.quantile(vals, [0.001, 0.01, 0.5, 0.99, 0.999])
    max_abs = float(np.max(np.abs(vals)))
    scale = max(abs(float(q[1])), abs(float(q[3])), 1e-12)
    ratio = max_abs / scale
    metrics = {
        "n": int(len(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "p001": float(q[0]),
        "p50": float(q[2]),
        "p99": float(q[3]),
        "p999": float(q[4]),
        "max_abs_over_p99": float(ratio),
    }
    if ratio > float(cfg.extreme_ratio):
        return CheckResult("extremes", "WARN", metrics,
                           f"extreme tail {ratio:.1f}x p99 scale > {cfg.extreme_ratio:g}x")
    return CheckResult("extremes", "PASS", metrics, "")


def check_order_invariance(
    spec: FactorSpec,
    panel: pd.DataFrame,
    s_orig: pd.Series,
    cfg: DiagnosticsConfig,
) -> CheckResult:
    if not cfg.check_order:
        return CheckResult("order_invariance", "SKIP", {"reason": "disabled"}, "")
    if len(panel) < 2:
        return CheckResult("order_invariance", "SKIP", {"reason": "too few rows"}, "")
    shuffled = panel.sample(frac=1.0, random_state=int(cfg.seed)).reset_index(drop=True)
    try:
        s_sh = _call_factor(spec, shuffled)
    except Exception as exc:
        return CheckResult("order_invariance", "ERROR",
                           {"error": f"{type(exc).__name__}: {exc}"},
                           "factor raised on shuffled panel")
    cmp = _compare_keyed(panel, s_orig, shuffled, s_sh)
    bad = (cmp["na_mismatch"] > 0) or (
        math.isfinite(cmp["maxdiff"]) and cmp["maxdiff"] > float(cfg.tolerance)
    )
    if bad:
        return CheckResult("order_invariance", "BLOCKER", cmp,
                           "factor output depends on physical row order")
    return CheckResult("order_invariance", "PASS", cmp, "")


def check_future_truncation(
    spec: FactorSpec,
    panel: pd.DataFrame,
    s_orig: pd.Series,
    cfg: DiagnosticsConfig,
) -> CheckResult:
    """Compare factor values on a historical cutoff before vs after truncation."""
    if not cfg.check_future:
        return CheckResult("future_truncation", "SKIP", {"reason": "disabled"}, "")
    dcol = detect_date_col(panel)
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(panel[dcol]).dropna().unique()))
    if len(dates) < 2:
        return CheckResult("future_truncation", "SKIP",
                           {"reason": "need at least two dates"}, "")
    test_day = None
    cutoff_time = None
    keep_mask = None
    test_mask = None
    if spec.level == "bar" and "time" in panel.columns:
        day_times = (panel.groupby(dcol)["time"].nunique().sort_index())
        cand = [d for d in day_times.index if int(day_times.loc[d]) >= 2]
        if cand:
            target_pos = min(len(dates) - 1, max(1, int(len(dates) * float(cfg.future_fraction))))
            target_day = dates[target_pos]
            test_day = min(cand, key=lambda d: abs(dates.get_loc(d) - dates.get_loc(target_day)))
            times = sorted(panel.loc[panel[dcol] == test_day, "time"].astype(str).unique())
            if len(times) >= 2:
                cutoff_time = times[min(len(times) - 2, max(0, len(times) // 2 - 1))]
                keep_mask = (pd.to_datetime(panel[dcol]) < test_day) | (
                    (pd.to_datetime(panel[dcol]) == test_day)
                    & (panel["time"].astype(str) <= cutoff_time)
                )
                test_mask = (pd.to_datetime(panel[dcol]) == test_day) & (
                    panel["time"].astype(str) == cutoff_time
                )
    if keep_mask is None:
        # Day-level truncation: keep all rows up to the cutoff date.
        pos = min(len(dates) - 2, max(0, int(len(dates) * float(cfg.future_fraction))))
        test_day = dates[pos]
        cutoff_time = None
        keep_mask = pd.to_datetime(panel[dcol]) <= test_day
        test_mask = pd.to_datetime(panel[dcol]) == test_day
    trunc = panel.loc[keep_mask].copy().reset_index(drop=True)
    if trunc.empty:
        return CheckResult("future_truncation", "SKIP", {"reason": "empty truncated panel"}, "")
    try:
        s_tr = _call_factor(spec, trunc)
    except Exception as exc:
        return CheckResult("future_truncation", "SKIP",
                           {"test_day": str(test_day)[:10], "cutoff_time": cutoff_time,
                            "error": f"{type(exc).__name__}: {exc}"},
                           "factor raised on truncated panel; cannot infer leakage")
    keys = _key_columns(panel)
    ka = _key_frame(panel)
    ka["_a"] = np.asarray(s_orig)
    kb = _key_frame(trunc)
    kb["_b"] = np.asarray(s_tr)
    test_keys = ka.loc[test_mask.to_numpy()].drop(columns=["_a"])
    if not len(test_keys):
        return CheckResult("future_truncation", "SKIP", {"reason": "no cutoff rows"}, "")
    m = test_keys.merge(ka, on=keys, how="left").merge(kb, on=keys, how="left")
    a = m["_a"].to_numpy(dtype=float)
    b = m["_b"].to_numpy(dtype=float)
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    na_mismatch = int((fa != fb).sum())
    maxdiff = float(np.max(np.abs(a[both] - b[both]))) if bool(both.any()) else (
        0.0 if na_mismatch == 0 else float("nan"))
    metrics = {
        "test_day": str(test_day)[:10],
        "cutoff_time": cutoff_time,
        "cutoff_rows": int(len(m)),
        "both_finite": int(both.sum()),
        "na_mismatch": na_mismatch,
        "maxdiff": maxdiff,
    }
    bad = (na_mismatch > 0) or (math.isfinite(maxdiff) and maxdiff > float(cfg.tolerance))
    if bad:
        return CheckResult("future_truncation", "BLOCKER", metrics,
                           "factor value at cutoff changes when future data is removed")
    return CheckResult("future_truncation", "PASS", metrics, "")


def check_static_source(spec: FactorSpec, cfg: DiagnosticsConfig) -> CheckResult:
    if not cfg.check_static:
        return CheckResult("static_source_scan", "SKIP", {"reason": "disabled"}, "")
    try:
        src = inspect.getsource(spec.fn)
    except (OSError, TypeError) as exc:
        return CheckResult("static_source_scan", "SKIP",
                           {"error": f"{type(exc).__name__}"}, "source unavailable")
    hits = []
    if re.search(r"shift\(\s*-\s*\d", src) or "shift(-" in src:
        hits.append("negative_shift")
    if re.search(r"\b(fwd_ret|future_return|forward_return)\b", src):
        hits.append("future_return_reference")
    if "center=True" in src or "center = True" in src:
        hits.append("centered_window")
    if ".bfill(" in src:
        hits.append("backward_fill")
    if ("sort_values(" in src and "stock_code" in src and "trade_date" in src
            and "time" not in src and spec.level == "bar"):
        hits.append("sort_without_time")
    metrics = {"hits": hits}
    if hits:
        return CheckResult("static_source_scan", "WARN", metrics,
                           "suspicious source patterns: " + ", ".join(hits))
    return CheckResult("static_source_scan", "PASS", metrics, "")


def _lag_intraday_caps(panel: pd.DataFrame) -> Optional[pd.DataFrame]:
    cap_cols = [c for c in ("market_cap", "CircMv", "float_shares", "shares")
                if c in panel.columns]
    if not cap_cols:
        return None
    lag = panel.copy()
    key = (panel[["stock_code", "trade_date"]]
           .drop_duplicates()
           .sort_values(["stock_code", "trade_date"], kind="mergesort"))
    for col in cap_cols:
        day_vals = key.copy()
        day_vals["_v"] = (panel.drop_duplicates(["stock_code", "trade_date"])
                          .sort_values(["stock_code", "trade_date"], kind="mergesort")[col]
                          .to_numpy())
        prev = day_vals.groupby("stock_code", sort=False)["_v"].shift(1)
        # Keep the first day's original value so the lagged panel still runs;
        # later days carry the previous trading day's value.
        day_vals["_v"] = prev.fillna(day_vals["_v"])
        lag = lag.drop(columns=[col]).merge(
            day_vals[["stock_code", "trade_date", "_v"]].rename(columns={"_v": col}),
            on=["stock_code", "trade_date"], how="left",
        )
    if "time" in lag.columns:
        lag = lag.sort_values(["stock_code", "trade_date", "time"], kind="mergesort")
    return lag.reset_index(drop=True)


def check_cap_timing(
    spec: FactorSpec,
    panel: pd.DataFrame,
    s_orig: pd.Series,
    cfg: DiagnosticsConfig,
) -> CheckResult:
    if not cfg.check_cap_timing:
        return CheckResult("cap_timing", "SKIP", {"reason": "disabled"}, "")
    if spec.level != "bar" or "time" not in panel.columns:
        return CheckResult("cap_timing", "SKIP",
                           {"reason": "only applies to bar-level factors"}, "")
    lagged = _lag_intraday_caps(panel)
    if lagged is None:
        return CheckResult("cap_timing", "SKIP",
                           {"reason": "no market_cap / float_shares column"}, "")
    try:
        s_lag = _call_factor(spec, lagged)
    except Exception as exc:
        return CheckResult("cap_timing", "ERROR",
                           {"error": f"{type(exc).__name__}: {exc}"},
                           "factor raised on lagged-cap panel")
    cmp = _compare_keyed(panel, s_orig, lagged, s_lag)
    bad = (cmp["na_mismatch"] > 0) or (
        math.isfinite(cmp["maxdiff"]) and cmp["maxdiff"] > float(cfg.tolerance)
    )
    if bad:
        return CheckResult("cap_timing", "BLOCKER", cmp,
                           "bar-level factor changes when cap is lagged one day")
    return CheckResult("cap_timing", "PASS", cmp, "")


def check_tradability(
    spec: FactorSpec,
    panel: pd.DataFrame,
    s: pd.Series,
    cfg: DiagnosticsConfig,
) -> CheckResult:
    if not cfg.check_tradability:
        return CheckResult("tradability", "SKIP", {"reason": "disabled"}, "")
    if "volume" not in panel.columns:
        return CheckResult("tradability", "SKIP",
                           {"reason": "volume column unavailable"}, "")
    vol = pd.to_numeric(panel["volume"], errors="coerce").fillna(0.0)
    good = vol > 0
    if "is_st" in panel.columns:
        good &= pd.to_numeric(panel["is_st"], errors="coerce").fillna(0.0) == 0
    if "pct_chg" in panel.columns:
        pct = pd.to_numeric(panel["pct_chg"], errors="coerce")
        good &= pct.abs().fillna(0.0) < 9.5
    share = float(good.mean()) if len(panel) else float("nan")
    svals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    nonzero = float((np.isfinite(svals) & (np.abs(svals) > 1e-12)).mean()) if len(svals) else float("nan")
    metrics = {
        "tradable_share": share,
        "zero_volume_share": float((vol <= 0).mean()),
        "signal_nonzero_share": nonzero,
    }
    if "is_st" in panel.columns:
        metrics["st_share"] = float((pd.to_numeric(panel["is_st"], errors="coerce").fillna(0) != 0).mean())
    if "pct_chg" in panel.columns:
        metrics["limit_proxy_share"] = float((pd.to_numeric(panel["pct_chg"], errors="coerce").abs() >= 9.5).mean())
    if share < float(cfg.min_tradable_share):
        return CheckResult("tradability", "WARN", metrics,
                           f"tradable share {share:.1%} < {cfg.min_tradable_share:.0%}")
    return CheckResult("tradability", "PASS", metrics, "")


def run_diagnostics(
    panel: pd.DataFrame,
    specs: Sequence[FactorSpec],
    config: Optional[DiagnosticsConfig] = None,
) -> DiagnosticsReport:
    """Run all diagnostics for every factor spec on a canonicalized panel."""
    t0 = time.time()
    cfg = config or DiagnosticsConfig()
    p = normalize_panel(panel)
    summary_rows: List[Dict[str, Any]] = []
    details: List[Dict[str, Any]] = []
    for spec in specs:
        fd = FactorDiagnostic(spec.factor_id, spec.library, spec.name, spec.level)
        missing = [c for c in spec.required_columns if c not in p.columns]
        if missing:
            fd.add(CheckResult("data_dependencies", "MISSING_DATA",
                               {"missing_columns": missing},
                               "required panel columns missing"))
        else:
            try:
                s = _call_factor(spec, p)
            except Exception as exc:
                fd.add(CheckResult("run", "ERROR",
                                   {"error": f"{type(exc).__name__}: {exc}"},
                                   "factor raised an exception"))
            else:
                fd.add(check_panel_integrity(p))
                fd.add(check_coverage(spec, s, cfg))
                fd.add(check_extremes(s, cfg))
                fd.add(check_static_source(spec, cfg))
                fd.add(check_order_invariance(spec, p, s, cfg))
                fd.add(check_future_truncation(spec, p, s, cfg))
                fd.add(check_cap_timing(spec, p, s, cfg))
                fd.add(check_tradability(spec, p, s, cfg))
        cov = fd.checks.get("coverage")
        row = {
            "factor_id": spec.factor_id,
            "library": spec.library,
            "factor": spec.name,
            "level_declared": spec.level,
            "status": fd.status,
            "coverage": cov.metrics.get("coverage") if cov else None,
            "zero_share": cov.metrics.get("zero_share") if cov else None,
            "extremes": fd.checks.get("extremes", CheckResult("", "SKIP")).status,
            "order": fd.checks.get("order_invariance", CheckResult("", "SKIP")).status,
            "future": fd.checks.get("future_truncation", CheckResult("", "SKIP")).status,
            "static_source": fd.checks.get("static_source_scan", CheckResult("", "SKIP")).status,
            "cap_timing": fd.checks.get("cap_timing", CheckResult("", "SKIP")).status,
            "tradability": fd.checks.get("tradability", CheckResult("", "SKIP")).status,
            "error": (fd.checks.get("run").metrics.get("error")
                      if "run" in fd.checks else
                      fd.checks.get("data_dependencies").metrics.get("missing_columns")
                      if "data_dependencies" in fd.checks else ""),
        }
        summary_rows.append(row)
        details.append(fd.to_dict())
    summary = pd.DataFrame(summary_rows)
    return DiagnosticsReport(
        panel_summary=panel_summary(p),
        summary=summary,
        details=details,
        config=cfg,
        elapsed_sec=float(time.time() - t0),
    )
