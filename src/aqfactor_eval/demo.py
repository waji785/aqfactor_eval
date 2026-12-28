# -*- coding: utf-8 -*-
"""Synthetic end-to-end demo for aqfactor-eval."""
from __future__ import annotations

import os
import time
from typing import Any, Dict

import pandas as pd

from . import config as C
from .diagnostics import run_diagnostics
from .evaluation import evaluate_factor, evaluate_factor_series
from .metrics import daily_rank_ic, horizon_ic_table
from .panel import add_forward_returns
from .report import _safe_json, write_demo_html, write_json
from .spec import TestSpec
from .synthetic import demo_factor_specs, make_synthetic_panel
from .viz import (
    gate_matrix_svg,
    ic_vs_t_scatter_svg,
    safe_slug,
    single_factor_charts,
    write_svg,
)


def run_demo(
    out_dir: str = "demo_output",
    n_stocks: int = 260,
    n_days: int = 240,
) -> Dict[str, Any]:
    """Run the synthetic factor evaluation + diagnostics demo.

    All data is generated in memory; no network access or market data is used.
    """
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    panel = make_synthetic_panel(n_stocks=n_stocks, n_days=n_days)
    panel = add_forward_returns(
        panel,
        horizons=C.DEFAULT_HORIZONS,
        price_col="close",
        primary_horizon=C.PRIMARY_HORIZON,
    )
    specs = demo_factor_specs()
    n_tests = len(specs)
    eval_rows = []
    for sp in specs:
        try:
            series = sp.fn(panel)
            ev = evaluate_factor_series(
                panel,
                series,
                sp.name,
                spec=TestSpec(factor=sp.name, n_tests=n_tests),
            )
            eval_rows.append(ev.ledger_row())
        except Exception as exc:
            eval_rows.append({
                "factor": sp.name,
                "fwd": C.PRIMARY_HORIZON,
                "n_tests": n_tests,
                "error": f"{type(exc).__name__}: {exc}",
            })
    eval_df = pd.DataFrame(eval_rows)
    diag = run_diagnostics(panel, specs)

    # Build visual diagnostics: overview charts plus a single-factor detail view.
    detail_ev = evaluate_factor(
        panel,
        "synth_signal",
        spec=TestSpec(
            factor="synth_signal",
            n_tests=n_tests,
            neutralization=True,
        ),
    )
    work = panel.copy()
    viz_col = "__aqfe_viz_factor__"
    work[viz_col] = pd.to_numeric(panel["synth_signal"], errors="coerce")
    ics, dates = daily_rank_ic(
        work, viz_col, fwd_col="fwd_ret",
        min_n=C.MIN_N_IC, min_finite=C.MIN_FINITE_IC,
    )
    decay = horizon_ic_table(panel, "synth_signal", horizons=C.DEFAULT_HORIZONS)
    charts: Dict[str, str] = {
        "Factor significance: |IC| vs |t(NW)|": ic_vs_t_scatter_svg(
            eval_df,
            threshold=C.multiple_testing_threshold(n_tests),
        ),
        "Diagnostics gate matrix": gate_matrix_svg(diag.summary),
    }
    charts.update(single_factor_charts(
        ics,
        dates=dates,
        quantile=detail_ev.quantile,
        decay=decay,
        neutralization=detail_ev.neutralization,
        half_sample=detail_ev.split_half,
        title_prefix="synthetic_alpha",
    ))

    charts_dir = os.path.join(out_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)
    chart_paths: Dict[str, str] = {}
    fixed_names = {
        "Factor significance: |IC| vs |t(NW)|": "ic_vs_t_scatter.svg",
        "Diagnostics gate matrix": "gate_matrix.svg",
    }
    for title, svg in charts.items():
        fname = fixed_names.get(title, safe_slug(title).lower() + ".svg")
        p = write_svg(os.path.join(charts_dir, fname), svg)
        chart_paths[title] = p

    eval_csv = os.path.join(out_dir, "factor_evaluation.csv")
    eval_df.to_csv(eval_csv, index=False, encoding="utf-8-sig")
    diag_paths = diag.write(out_dir)
    paths = {
        "html": os.path.join(out_dir, "demo_report.html"),
        "payload_json": os.path.join(out_dir, "demo_payload.json"),
        "factor_evaluation_csv": eval_csv,
        "diagnostics_summary_csv": diag_paths["summary_csv"],
        "diagnostics_details_json": diag_paths["details_json"],
        "diagnostics_run_json": diag_paths["run_json"],
        "diagnostics_report_html": diag_paths["html"],
    }
    for title, p in chart_paths.items():
        paths["chart_" + safe_slug(title).lower()] = p
    payload = {
        "title": "aqfactor-eval synthetic demo",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "panel": diag.panel_summary,
        "evaluation": eval_df.to_dict(orient="records"),
        "diagnostics": diag.summary.to_dict(orient="records"),
        "diagnostics_status_counts": diag.status_counts,
        "charts": chart_paths,
        "files": dict(paths),
        "elapsed_sec": round(time.time() - t0, 3),
    }
    payload = _safe_json(payload)
    write_json(paths["payload_json"], payload)
    write_demo_html(eval_df, diag, payload, paths["html"], charts=charts)
    return {
        "out_dir": out_dir,
        "paths": paths,
        "payload": payload,
        "evaluation": eval_df,
        "diagnostics": diag,
        "charts": charts,
    }
