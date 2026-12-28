# -*- coding: utf-8 -*-
"""Standalone HTML / JSON report utilities (no external front-end assets)."""
from __future__ import annotations

import html
import json
import math
import os
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd


def _safe_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_safe_json(v) for v in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _safe_json(obj.tolist())
    if pd.isna(obj):
        return None
    return obj


def write_json(path: str, payload: Any) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_safe_json(payload), fh, ensure_ascii=False, indent=2)
    return path


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return "PASS" if bool(v) else "FAIL"
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if not math.isfinite(f):
            return "—"
        if f != 0 and (abs(f) < 1e-3 or abs(f) >= 1e5):
            return f"{f:.3e}"
        return f"{f:.{digits}f}"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return html.escape(str(v))


CSS = """
:root { --bg:#f6f8fb; --card:#fff; --ink:#172033; --muted:#5e6b82; --line:#dde3ee;
        --pass:#0f7a4b; --warn:#a15c00; --block:#b42318; --neutral:#334155; }
* { box-sizing: border-box; }
body { margin:0; padding:28px; background:var(--bg); color:var(--ink);
       font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif; }
h1 { margin:0 0 6px; font-size:26px; letter-spacing:-.3px; }
h2 { margin:26px 0 10px; font-size:18px; }
h3 { margin:18px 0 8px; font-size:15px; }
.sub { color:var(--muted); margin:0 0 18px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px;
        padding:16px 18px; margin:12px 0; box-shadow:0 1px 2px rgba(16,24,40,.03); }
.chips { display:flex; flex-wrap:wrap; gap:8px; margin:8px 0 4px; }
.chip { padding:5px 10px; border-radius:999px; background:#eef2f7; color:var(--neutral);
        font-size:12px; font-weight:600; }
.chip.pass { background:#e8f5ee; color:var(--pass); }
.chip.warn { background:#fff4e5; color:var(--warn); }
.chip.block { background:#feeceb; color:var(--block); }
table { border-collapse:collapse; width:100%; font-size:12.5px; }
th, td { border-bottom:1px solid var(--line); padding:7px 8px; text-align:left;
         vertical-align:top; white-space:nowrap; }
th { background:#f2f5fa; color:var(--muted); font-weight:600; position:sticky; top:0; }
td.wrap { white-space:normal; min-width:180px; }
.table-wrap { overflow-x:auto; border:1px solid var(--line); border-radius:8px; }
.pass { color:var(--pass); font-weight:600; }
.warn { color:var(--warn); font-weight:600; }
.block, .error, .missing_data { color:var(--block); font-weight:600; }
.skip { color:var(--muted); }
details { border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin:8px 0;
          background:#fbfcfe; }
summary { cursor:pointer; font-weight:600; }
pre { background:#0f172a; color:#e2e8f0; padding:12px; border-radius:8px;
      overflow:auto; font-size:11.5px; line-height:1.45; }
.small { font-size:12px; color:var(--muted); }
.kv { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:8px; }
.kv div { background:#f8fafc; border:1px solid var(--line); border-radius:8px; padding:8px 10px; }
.kv b { display:block; font-size:11px; color:var(--muted); font-weight:600; }
.charts-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:14px; margin:12px 0; }
.chart-card { background:var(--card); border:1px solid var(--line); border-radius:10px;
              padding:12px 14px 10px; box-shadow:0 1px 2px rgba(16,24,40,.03); }
.chart-card h3 { margin:0 0 8px; font-size:13px; color:var(--muted); }
.chart-card .chart svg { max-width:100%; height:auto; display:block; }
"""


def _status_class(status: str) -> str:
    s = str(status).lower()
    if s in ("blocker", "error", "missing_data"):
        return "block"
    return s if s in ("pass", "warn", "skip") else ""


def _table_html(df: pd.DataFrame, wrap_cols: Iterable[str] = ()) -> str:
    wrap = set(wrap_cols)
    cols = list(df.columns)
    out = ['<div class="table-wrap"><table><thead><tr>']
    out.extend(f"<th>{html.escape(str(c))}</th>" for c in cols)
    out.append("</tr></thead><tbody>")
    for _, row in df.iterrows():
        out.append("<tr>")
        for c in cols:
            v = row[c]
            if c == "status":
                cls = _status_class(v)
                out.append(f'<td class="{cls}">{_fmt(v)}</td>')
            else:
                cls = "wrap" if c in wrap else ""
                out.append(f'<td class="{cls}">{_fmt(v)}</td>')
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def _layout(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body>{body}</body></html>"""


def _charts_grid_html(charts: Dict[str, str]) -> str:
    cards = []
    for title, svg in (charts or {}).items():
        if not svg:
            continue
        cards.append(
            f'<div class="chart-card"><h3>{html.escape(str(title))}</h3>'
            f'<div class="chart">{svg}</div></div>'
        )
    if not cards:
        return ""
    return '<div class="charts-grid">' + "".join(cards) + "</div>"


def write_diagnostics_html(
    report: Any,
    path: str,
    charts: Optional[Dict[str, str]] = None,
) -> str:
    """Render a DiagnosticsReport to a standalone HTML file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if charts is None:
        try:
            from .viz import gate_matrix_svg
            charts = {"Diagnostics gate matrix": gate_matrix_svg(report.summary)}
        except Exception:
            charts = {}
    p = report.panel_summary or {}
    counts = report.status_counts or {}
    chips = [f'<span class="chip">panel {p.get("rows", "—")} rows</span>',
             f'<span class="chip">{p.get("stocks", "—")} stocks</span>',
             f'<span class="chip">{p.get("dates", "—")} dates</span>']
    for k in ("PASS", "WARN", "BLOCKER", "ERROR", "MISSING_DATA"):
        if k in counts:
            cls = {"PASS": "pass", "WARN": "warn", "BLOCKER": "block",
                   "ERROR": "block", "MISSING_DATA": "block"}.get(k, "")
            chips.append(f'<span class="chip {cls}">{k} {counts[k]}</span>')
    body = [
        "<h1>aqfactor-eval · Factor Diagnostics</h1>",
        '<p class="sub">Code-level checks: future truncation, row-order invariance, '
        'static patterns, cap timing, coverage, extremes, tradability.</p>',
        '<div class="card"><div class="chips">' + "".join(chips) + "</div></div>",
    ]
    if charts:
        body.append("<h2>Visual diagnostics</h2>")
        body.append(_charts_grid_html(charts))
    body.append("<h2>Summary</h2>")
    if report.summary is not None and not report.summary.empty:
        body.append(_table_html(report.summary))
    else:
        body.append('<div class="card">No factor specs.</div>')
    body.append("<h2>Details</h2>")
    for d in report.details:
        status = d.get("status", "")
        cls = _status_class(status)
        body.append(f'<details><summary class="{cls}">{html.escape(d.get("factor_id", ""))} '
                    f'— {html.escape(str(status))}</summary>')
        checks = d.get("checks", {})
        rows = []
        for name, r in checks.items():
            rows.append({"check": name, "status": r.get("status"),
                         "message": r.get("message", "")})
        if rows:
            body.append(_table_html(pd.DataFrame(rows), wrap_cols=["message"]))
        body.append("<pre>" + html.escape(json.dumps(
            _safe_json(checks), ensure_ascii=False, indent=2)) + "</pre>")
        body.append("</details>")
    body.append(f'<p class="small">Generated by aqfactor-eval · elapsed '
                f'{getattr(report, "elapsed_sec", 0):.2f}s · synthetic/diagnostic report</p>')
    content = _layout("aqfactor-eval diagnostics", "".join(body))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return path


def write_demo_html(
    evaluation_df: pd.DataFrame,
    diagnostics_report: Any,
    payload: Dict[str, Any],
    path: str,
    charts: Optional[Dict[str, str]] = None,
) -> str:
    """Render the combined synthetic demo report."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    p = diagnostics_report.panel_summary or {}
    counts = diagnostics_report.status_counts or {}
    chips = [f'<span class="chip">synthetic panel</span>',
             f'<span class="chip">{p.get("rows", "—")} rows</span>',
             f'<span class="chip">{p.get("stocks", "—")} stocks</span>',
             f'<span class="chip">{p.get("dates", "—")} dates</span>']
    for k in ("PASS", "WARN", "BLOCKER", "ERROR"):
        if k in counts:
            cls = {"PASS": "pass", "WARN": "warn", "BLOCKER": "block",
                   "ERROR": "block"}.get(k, "")
            chips.append(f'<span class="chip {cls}">{k} {counts[k]}</span>')
    body = [
        "<h1>aqfactor-eval · Synthetic Demo</h1>",
        '<p class="sub">Methodology and core statistical/diagnostic checks on '
        'synthetic data only. No real market data, factor weights or strategy results.</p>',
        '<div class="card"><div class="chips">' + "".join(chips) + "</div></div>",
    ]
    if charts:
        body.append("<h2>Visual diagnostics</h2>")
        body.append('<p class="sub">Self-contained SVG charts generated with no '
                    'plotting dependency.</p>')
        body.append(_charts_grid_html(charts))
    body.extend([
        "<h2>Factor evaluation</h2>",
        '<p class="sub">IC, Newey-West t, quantiles, autocorrelation, split-half OOS '
        'and multiple-testing gate.</p>',
        _table_html(evaluation_df),
        "<h2>Factor diagnostics</h2>",
        '<p class="sub">A high IC is not enough: lookahead and row-order bugs are '
        'blocked here.</p>',
        _table_html(diagnostics_report.summary),
        "<h2>Method notes</h2>",
        '<div class="card"><ul>'
        '<li><b>synthetic_alpha</b>: persistent latent signal with positive IC; passes '
        'coverage, order and future-truncation checks.</li>'
        '<li><b>momentum_20</b>: price-derived momentum example.</li>'
        '<li><b>lookahead_5d</b>: deliberately uses future prices; blocked by future '
        'truncation (and warned by static scan).</li>'
        '<li><b>row_order_dependent</b>: ungrouped <code>shift(1)</code>; blocked by '
        'row-order invariance.</li>'
        '<li><b>low_coverage</b>: only 40% finite; warns on coverage.</li>'
        '</ul></div>',
        '<p class="small">Demo artifacts: factor_evaluation.csv · '
        'diagnostics_summary.csv · diagnostics_details.json · demo_payload.json · '
        'charts/*.svg</p>',
    ])
    content = _layout("aqfactor-eval synthetic demo", "".join(body))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return path


def write_evaluate_html(
    ledger_row: Dict[str, Any],
    charts: Optional[Dict[str, str]],
    path: str,
    title: str = "aqfactor-eval · Factor Evaluation Report",
) -> str:
    """Render a standalone single-factor report with optional SVG charts."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    row = ledger_row or {}
    factor = str(row.get("factor", "factor"))
    body = [
        f"<h1>{html.escape(title)}</h1>",
        f'<p class="sub">Factor: <b>{html.escape(factor)}</b> · fwd={html.escape(str(row.get("fwd", "")))} '
        f'· n_tests={html.escape(str(row.get("n_tests", "")))}</p>',
    ]
    chips = []
    for key, label in (("pass_ic", "IC gate"), ("pass_mt", "MT gate"),
                       ("pass_yearly", "Yearly gate")):
        v = row.get(key)
        if v is not None:
            cls = "pass" if bool(v) else "warn"
            chips.append(f'<span class="chip {cls}">{label}: {_fmt(v)}</span>')
    if chips:
        body.append('<div class="card"><div class="chips">' + "".join(chips) + "</div></div>")
    if charts:
        body.append("<h2>Visual diagnostics</h2>")
        body.append(_charts_grid_html(charts))
    body.append("<h2>Metrics</h2>")
    body.append(_table_html(pd.DataFrame([row])))
    body.append(f'<p class="small">Generated by aqfactor-eval · synthetic/independent report</p>')
    content = _layout(title, "".join(body))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    return path
