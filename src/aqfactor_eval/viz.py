# -*- coding: utf-8 -*-
"""Zero-dependency SVG visual diagnostics for aqfactor-eval.

Charts are deterministic self-contained SVG strings generated with only the
Python standard library, NumPy and pandas.  No JavaScript, external fonts,
external URLs or plotting backend are required, so they can be embedded
directly in standalone HTML reports and produced in CI without a display.
"""
from __future__ import annotations

import html
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import config as C

FONT_STACK = "-apple-system,BlinkMacSystemFont,'Segoe UI','Microsoft YaHei',Arial,sans-serif"
TEXT = "#172033"
MUTED = "#64748b"
GRID = "#e5e7eb"
AXIS = "#94a3b8"
BLUE = "#2563eb"
GREEN = "#0f7a4b"
AMBER = "#b45309"
RED = "#b42318"
PURPLE = "#7c3aed"
CYAN = "#0891b2"

STATUS_STYLE = {
    "PASS": ("#e8f5ee", "#0f7a4b", "PASS"),
    "WARN": ("#fff4e5", "#a15c00", "WARN"),
    "SKIP": ("#eef2f7", "#64748b", "SKIP"),
    "MISSING_DATA": ("#feeceb", "#b42318", "NO DATA"),
    "ERROR": ("#feeceb", "#b42318", "ERROR"),
    "BLOCKER": ("#feeceb", "#b42318", "BLOCK"),
}


def esc(value: Any) -> str:
    """Escape arbitrary text for XML/HTML text or attribute contexts."""
    return html.escape(str(value), quote=True)


def _num(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def _fmt(v: float, digits: int = 3) -> str:
    if not math.isfinite(v):
        return "—"
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
        return f"{v:.2e}"
    return f"{v:.{digits}f}"


def _pct(v: float, digits: int = 1) -> str:
    if not math.isfinite(v):
        return "—"
    return f"{v * 100:.{digits}f}%"


def _svg_open(width: int, height: int, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{esc(title)}">'
        f'<style>text{{font-family:{FONT_STACK};}}</style>'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>'
        f'<text x="{width / 2:.1f}" y="24" text-anchor="middle" font-size="14" '
        f'font-weight="700" fill="{TEXT}">{esc(title)}</text>'
    )


def placeholder_svg(title: str, message: str = "No data available",
                    width: int = 720, height: int = 220) -> str:
    return (
        _svg_open(width, height, title)
        + f'<rect x="16" y="40" width="{width - 32}" height="{height - 56}" rx="8" '
          f'fill="#f8fafc" stroke="{GRID}"/>'
        + f'<text x="{width / 2:.1f}" y="{height / 2 + 8:.1f}" text-anchor="middle" '
          f'font-size="12" fill="{MUTED}">{esc(message)}</text></svg>'
    )


def write_svg(path: str, svg: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(svg)
    return path


def safe_slug(text: str) -> str:
    out = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(text))
    return out.strip("_") or "chart"


def _nice_ticks(lo: float, hi: float, count: int = 5) -> List[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0.0, 1.0]
    if hi <= lo:
        pad = max(abs(lo) * 0.1, 1e-6)
        lo, hi = lo - pad, hi + pad
    raw = (hi - lo) / max(int(count), 1)
    if raw <= 0 or not math.isfinite(raw):
        return [lo, hi]
    mag = 10.0 ** math.floor(math.log10(raw))
    norm = raw / mag
    step = (1.0 if norm <= 1 else 2.0 if norm <= 2 else 5.0 if norm <= 5 else 10.0) * mag
    start = math.ceil(lo / step - 1e-9) * step
    vals = []
    v = start
    for _ in range(int(count) + 4):
        if v > hi + step * 0.5:
            break
        vals.append(float(v))
        v += step
    if len(vals) < 2:
        vals = [float(lo), float(hi)]
    return vals


def _tick_label(v: float) -> str:
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    if abs(v) >= 1:
        return f"{v:.2f}"
    if abs(v) == 0:
        return "0"
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _scale(v: float, lo: float, hi: float, out_lo: float, out_hi: float) -> float:
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi == lo:
        return (out_lo + out_hi) / 2.0
    return out_lo + (v - lo) / (hi - lo) * (out_hi - out_lo)


def _y_panel(x0: float, x1: float, y0: float, y1: float,
             lo: float, hi: float, ticks: Sequence[float],
             label_fmt=_tick_label) -> Tuple[str, Any]:
    """Draw horizontal grid + y labels; return (svg_fragment, y_mapper)."""
    parts = []
    for t in ticks:
        y = _scale(t, lo, hi, y1, y0)
        parts.append(f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x1:.1f}" y2="{y:.1f}" '
                     f'stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 7:.1f}" y="{y + 3.5:.1f}" text-anchor="end" '
                     f'font-size="10" fill="{MUTED}">{esc(label_fmt(t))}</text>')
    parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y1:.1f}" '
                 f'stroke="{AXIS}" stroke-width="1"/>')
    parts.append(f'<line x1="{x0:.1f}" y1="{y1:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" '
                 f'stroke="{AXIS}" stroke-width="1"/>')
    return "".join(parts), (lambda v: _scale(v, lo, hi, y1, y0))


def _polyline(points: Sequence[Tuple[float, float]], color: str,
              width: float = 1.8, fill: str = "none") -> str:
    if not points:
        return ""
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    tag = "polygon" if fill != "none" else "polyline"
    return (f'<{tag} points="{coords}" fill="{fill}" stroke="{color}" '
            f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')


def _date_tick_indices(n: int, count: int = 5) -> List[int]:
    if n <= 0:
        return []
    if n == 1:
        return [0]
    idx = sorted({0, n - 1} | {int(round(i * (n - 1) / max(count - 1, 1))) for i in range(count)})
    return idx


def _date_label(value: Any) -> str:
    if isinstance(value, str) and value.startswith("#"):
        return value
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except Exception:
        return str(value)


def ic_series_svg(
    ics: Iterable[float],
    dates: Optional[Iterable[Any]] = None,
    title: str = "IC series and cumulative IC",
    width: int = 760,
    height: int = 380,
) -> str:
    """Two-panel chart: daily IC line and cumulative IC curve."""
    arr = np.asarray(list(ics) if not isinstance(ics, np.ndarray) else ics,
                     dtype=float).ravel()
    if not len(arr):
        return placeholder_svg(title, "No IC observations", width, 220)
    if dates is not None:
        ds = pd.to_datetime(pd.Series(list(dates)), errors="coerce")
        if len(ds) != len(arr):
            ds = pd.Series([f"#{i + 1}" for i in range(len(arr))])
    else:
        ds = pd.Series([f"#{i + 1}" for i in range(len(arr))])
    finite = np.isfinite(arr)
    if not bool(finite.any()):
        return placeholder_svg(title, "All IC values are non-finite", width, 220)
    arr = arr[finite]
    ds = ds.iloc[np.where(finite)[0]].reset_index(drop=True)
    n = len(arr)
    cum = np.cumsum(arr)
    left, right, top = 62.0, 20.0, 48.0
    bottom = height - 40.0
    gap = 30.0
    panel_h = (bottom - top - gap) / 2.0
    x0, x1 = left, width - right
    top_y0, top_y1 = top, top + panel_h
    bot_y0, bot_y1 = top_y1 + gap, bottom

    def x_at(i: int) -> float:
        if n <= 1:
            return (x0 + x1) / 2.0
        return x0 + i / (n - 1.0) * (x1 - x0)

    # Top panel: daily IC.
    lo1 = min(float(np.min(arr)), 0.0)
    hi1 = max(float(np.max(arr)), 0.0)
    pad1 = max((hi1 - lo1) * 0.08, 1e-6)
    lo1, hi1 = lo1 - pad1, hi1 + pad1
    ticks1 = _nice_ticks(lo1, hi1, 4)
    parts = [_svg_open(width, height, title)]
    grid, y1 = _y_panel(x0, x1, top_y0, top_y1, lo1, hi1, ticks1)
    parts.append(grid)
    zero_y = y1(0.0)
    parts.append(f'<line x1="{x0:.1f}" y1="{zero_y:.1f}" x2="{x1:.1f}" y2="{zero_y:.1f}" '
                 f'stroke="{AXIS}" stroke-width="1" stroke-dasharray="3 3"/>')
    pts = [(x_at(i), y1(float(v))) for i, v in enumerate(arr)]
    parts.append(_polyline(pts, BLUE, 1.7))
    if n <= 120:
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.7" fill="{BLUE}"/>')

    # Bottom panel: cumulative IC.
    lo2 = min(float(np.min(cum)), 0.0)
    hi2 = max(float(np.max(cum)), 0.0)
    pad2 = max((hi2 - lo2) * 0.10, 1e-6)
    lo2, hi2 = lo2 - pad2, hi2 + pad2
    ticks2 = _nice_ticks(lo2, hi2, 4)
    grid2, y2 = _y_panel(x0, x1, bot_y0, bot_y1, lo2, hi2, ticks2)
    parts.append(grid2)
    z2 = y2(0.0)
    parts.append(f'<line x1="{x0:.1f}" y1="{z2:.1f}" x2="{x1:.1f}" y2="{z2:.1f}" '
                 f'stroke="{AXIS}" stroke-width="1" stroke-dasharray="3 3"/>')
    pts2 = [(x_at(i), y2(float(v))) for i, v in enumerate(cum)]
    parts.append(_polyline(pts2, GREEN, 1.9))
    if n <= 120:
        for x, y in pts2:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.7" fill="{GREEN}"/>')

    # X labels on the bottom panel.
    for i in _date_tick_indices(n, 5):
        x = x_at(i)
        parts.append(f'<line x1="{x:.1f}" y1="{bot_y1:.1f}" x2="{x:.1f}" '
                     f'y2="{bot_y1 + 4:.1f}" stroke="{AXIS}"/>')
        parts.append(f'<text x="{x:.1f}" y="{bot_y1 + 17:.1f}" text-anchor="middle" '
                     f'font-size="10" fill="{MUTED}">{esc(_date_label(ds.iloc[i]))}</text>')

    parts.append(f'<text x="{x0:.1f}" y="{top_y0 - 6:.1f}" font-size="10" fill="{MUTED}">'
                 f'IC per day (mean {_fmt(float(np.mean(arr)))})</text>')
    parts.append(f'<text x="{x0:.1f}" y="{bot_y0 - 7:.1f}" font-size="10" fill="{MUTED}">'
                 f'Cumulative IC (total {_fmt(float(cum[-1]))})</text>')
    parts.append(f'<text x="{x1:.1f}" y="{height - 10:.1f}" text-anchor="end" '
                 f'font-size="10" fill="{MUTED}">n={n}</text>')
    parts.append("</svg>")
    return "".join(parts)


def ic_histogram_svg(
    ics: Iterable[float],
    bins: int = 24,
    title: str = "IC distribution",
    width: int = 460,
    height: int = 290,
) -> str:
    arr = np.asarray(list(ics) if not isinstance(ics, np.ndarray) else ics,
                     dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return placeholder_svg(title, "No finite IC observations", width, 220)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi <= lo:
        lo, hi = lo - 1e-4, hi + 1e-4
    nb = max(5, min(int(bins), max(5, len(arr) // 2)))
    counts, edges = np.histogram(arr, bins=nb, range=(lo, hi))
    x0, x1, y0, y1 = 52.0, width - 18.0, 50.0, height - 42.0
    ymax = max(int(counts.max()), 1)
    ticks = _nice_ticks(0.0, float(ymax), 4)
    parts = [_svg_open(width, height, title)]
    grid, y_at = _y_panel(x0, x1, y0, y1, 0.0, float(ymax), ticks,
                          label_fmt=lambda v: f"{v:.0f}")
    parts.append(grid)

    def x_at(v: float) -> float:
        return _scale(v, lo, hi, x0, x1)

    zero_in_range = lo <= 0.0 <= hi
    zero_x = x_at(0.0) if zero_in_range else None
    for c, left_edge, right_edge in zip(counts, edges[:-1], edges[1:]):
        if c <= 0:
            continue
        bx0, bx1 = x_at(float(left_edge)), x_at(float(right_edge))
        bw = max(bx1 - bx0 - 1.0, 1.0)
        by = y_at(float(c))
        fill = "#93c5fd" if (float(right_edge) <= 0 or zero_x is None) else BLUE
        parts.append(f'<rect x="{bx0 + 0.5:.1f}" y="{by:.1f}" width="{bw:.1f}" '
                     f'height="{max(y1 - by, 0.8):.1f}" fill="{fill}" opacity="0.82"/>')
    if zero_x is not None:
        parts.append(f'<line x1="{zero_x:.1f}" y1="{y0:.1f}" x2="{zero_x:.1f}" '
                     f'y2="{y1:.1f}" stroke="{AXIS}" stroke-width="1" stroke-dasharray="3 3"/>')
    mean_x = x_at(float(np.mean(arr)))
    parts.append(f'<line x1="{mean_x:.1f}" y1="{y0:.1f}" x2="{mean_x:.1f}" '
                 f'y2="{y1:.1f}" stroke="{AMBER}" stroke-width="1.4" stroke-dasharray="5 3"/>')
    xticks = _nice_ticks(lo, hi, 4)
    for t in xticks:
        x = x_at(t)
        parts.append(f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y1 + 4:.1f}" '
                     f'stroke="{AXIS}"/>')
        parts.append(f'<text x="{x:.1f}" y="{y1 + 17:.1f}" text-anchor="middle" '
                     f'font-size="10" fill="{MUTED}">{esc(_tick_label(t))}</text>')
    parts.append(f'<text x="{x1:.1f}" y="{height - 8:.1f}" text-anchor="end" '
                 f'font-size="10" fill="{MUTED}">mean={_fmt(float(np.mean(arr)))} · '
                 f'positive={_pct(float(np.mean(arr > 0)))} · n={len(arr)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def quantile_bars_svg(
    summary: Any,
    title: str = "Forward return by factor quantile",
    width: int = 500,
    height: int = 310,
) -> str:
    if isinstance(summary, dict):
        groups = summary.get("group_returns", {})
        mono = summary.get("monotonicity", float("nan"))
        spread = summary.get("top_minus_bottom", float("nan"))
    elif isinstance(summary, pd.Series):
        groups = summary.to_dict()
        mono, spread = float("nan"), float("nan")
    elif isinstance(summary, (list, tuple)):
        groups = {i: v for i, v in enumerate(summary)}
        mono, spread = float("nan"), float("nan")
    else:
        return placeholder_svg(title, "Unsupported quantile data", width, 220)
    items = []
    for k, v in groups.items():
        fv = _num(v)
        if math.isfinite(fv):
            items.append((str(k), fv))
    if not items:
        return placeholder_svg(title, "No quantile returns", width, 220)
    try:
        items.sort(key=lambda kv: float(kv[0]))
    except (TypeError, ValueError):
        pass
    labels = []
    for k, _ in items:
        try:
            labels.append(f"Q{int(float(k)) + 1}")
        except (TypeError, ValueError):
            labels.append(k)
    vals = np.array([v * 100.0 for _, v in items], dtype=float)
    lo = min(float(vals.min()), 0.0)
    hi = max(float(vals.max()), 0.0)
    pad = max((hi - lo) * 0.14, 1e-4)
    lo, hi = lo - pad, hi + pad
    ticks = _nice_ticks(lo, hi, 5)
    x0, x1, y0, y1 = 58.0, width - 18.0, 50.0, height - 42.0
    parts = [_svg_open(width, height, title)]
    grid, y_at = _y_panel(x0, x1, y0, y1, lo, hi, ticks,
                          label_fmt=lambda v: f"{v:.1f}%")
    parts.append(grid)
    zero_y = y_at(0.0)
    parts.append(f'<line x1="{x0:.1f}" y1="{zero_y:.1f}" x2="{x1:.1f}" y2="{zero_y:.1f}" '
                 f'stroke="{AXIS}" stroke-width="1"/>')
    n = len(vals)
    slot = (x1 - x0) / max(n, 1)
    bw = max(min(slot * 0.62, 64.0), 8.0)
    for i, (v, lab) in enumerate(zip(vals, labels)):
        cx = x0 + slot * (i + 0.5)
        bar_top = y_at(max(float(v), 0.0))
        bar_bot = y_at(min(float(v), 0.0))
        color = BLUE if v >= 0 else RED
        h = max(abs(bar_bot - bar_top), 1.0)
        parts.append(f'<rect x="{cx - bw / 2:.1f}" y="{bar_top:.1f}" width="{bw:.1f}" '
                     f'height="{h:.1f}" rx="2" fill="{color}" opacity="0.82"/>')
        ty = bar_top - 5 if v >= 0 else bar_bot + 12
        parts.append(f'<text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" '
                     f'font-size="9.5" fill="{MUTED}">{v:.2f}%</text>')
        parts.append(f'<text x="{cx:.1f}" y="{y1 + 17:.1f}" text-anchor="middle" '
                     f'font-size="10" fill="{TEXT}">{esc(lab)}</text>')
    note = []
    if math.isfinite(mono):
        note.append(f"monotonicity={mono:+.2f}")
    if math.isfinite(spread):
        note.append(f"top−bottom={spread * 100:+.2f}%")
    if note:
        parts.append(f'<text x="{x1:.1f}" y="{height - 8:.1f}" text-anchor="end" '
                     f'font-size="10" fill="{MUTED}">{esc(" · ".join(note))}</text>')
    parts.append("</svg>")
    return "".join(parts)


def decay_curve_svg(
    table: Any,
    title: str = "IC decay by horizon",
    width: int = 500,
    height: int = 290,
) -> str:
    pairs: List[Tuple[float, float]] = []
    if isinstance(table, pd.DataFrame):
        if {"horizon", "ic"}.issubset(table.columns):
            for _, r in table.iterrows():
                h, v = _num(r["horizon"]), _num(r["ic"])
                if math.isfinite(h) and math.isfinite(v):
                    pairs.append((h, v))
    elif isinstance(table, dict):
        for k, v in table.items():
            h, y = _num(k), _num(v)
            if math.isfinite(h) and math.isfinite(y):
                pairs.append((h, y))
    elif isinstance(table, (list, tuple)):
        for item in table:
            if isinstance(item, dict):
                h, y = _num(item.get("horizon")), _num(item.get("ic"))
            else:
                try:
                    h, y = _num(item[0]), _num(item[1])
                except Exception:
                    continue
            if math.isfinite(h) and math.isfinite(y):
                pairs.append((h, y))
    if not pairs:
        return placeholder_svg(title, "No horizon IC data", width, 220)
    pairs.sort(key=lambda p: p[0])
    hs = np.array([p[0] for p in pairs], dtype=float)
    ys = np.array([p[1] for p in pairs], dtype=float)
    lo = min(float(ys.min()), 0.0)
    hi = max(float(ys.max()), 0.0)
    pad = max((hi - lo) * 0.12, 1e-4)
    lo, hi = lo - pad, hi + pad
    ticks = _nice_ticks(lo, hi, 5)
    x0, x1, y0, y1 = 58.0, width - 18.0, 50.0, height - 42.0
    parts = [_svg_open(width, height, title)]
    grid, y_at = _y_panel(x0, x1, y0, y1, lo, hi, ticks)
    parts.append(grid)
    zero_y = y_at(0.0)
    parts.append(f'<line x1="{x0:.1f}" y1="{zero_y:.1f}" x2="{x1:.1f}" y2="{zero_y:.1f}" '
                 f'stroke="{AXIS}" stroke-width="1" stroke-dasharray="3 3"/>')
    hmin, hmax = float(hs.min()), float(hs.max())
    if hmax == hmin:
        hmin, hmax = hmin - 1.0, hmax + 1.0

    def x_at(h: float) -> float:
        return _scale(h, hmin, hmax, x0 + 16.0, x1 - 16.0)

    pts = [(x_at(float(h)), y_at(float(v))) for h, v in zip(hs, ys)]
    parts.append(_polyline(pts, BLUE, 1.9))
    for x, y in pts:
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.1" fill="{BLUE}"/>')
    for h in hs:
        x = x_at(float(h))
        parts.append(f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y1 + 4:.1f}" '
                     f'stroke="{AXIS}"/>')
        parts.append(f'<text x="{x:.1f}" y="{y1 + 17:.1f}" text-anchor="middle" '
                     f'font-size="10" fill="{MUTED}">{int(h) if float(h).is_integer() else _tick_label(float(h))}</text>')
    parts.append(f'<text x="{x1:.1f}" y="{height - 8:.1f}" text-anchor="end" '
                 f'font-size="10" fill="{MUTED}">x = forward horizon (days) · y = mean IC</text>')
    parts.append("</svg>")
    return "".join(parts)


def neutralization_bars_svg(
    summary: Dict[str, Any],
    title: str = "Raw vs neutralized IC",
    width: int = 480,
    height: int = 280,
) -> str:
    if not isinstance(summary, dict):
        return placeholder_svg(title, "No neutralization summary", width, 220)
    raw_ic = _num(summary.get("raw_ic"))
    neu_ic = _num(summary.get("neutral_ic"))
    if not (math.isfinite(raw_ic) or math.isfinite(neu_ic)):
        return placeholder_svg(title, "Neutralization unavailable", width, 220)
    vals = [raw_ic if math.isfinite(raw_ic) else 0.0,
            neu_ic if math.isfinite(neu_ic) else 0.0]
    vals_pct = [v * 100.0 for v in vals]
    lo = min(min(vals_pct), 0.0)
    hi = max(max(vals_pct), 0.0)
    pad = max((hi - lo) * 0.18, 1e-4)
    lo, hi = lo - pad, hi + pad
    ticks = _nice_ticks(lo, hi, 5)
    x0, x1, y0, y1 = 58.0, width - 18.0, 50.0, height - 48.0
    parts = [_svg_open(width, height, title)]
    grid, y_at = _y_panel(x0, x1, y0, y1, lo, hi, ticks,
                          label_fmt=lambda v: f"{v:.1f}%")
    parts.append(grid)
    zero_y = y_at(0.0)
    parts.append(f'<line x1="{x0:.1f}" y1="{zero_y:.1f}" x2="{x1:.1f}" y2="{zero_y:.1f}" '
                 f'stroke="{AXIS}" stroke-width="1"/>')
    labels = ["Raw IC", "Neutral IC"]
    colors = [BLUE, PURPLE]
    slot = (x1 - x0) / 2.0
    bw = min(slot * 0.50, 70.0)
    for i, (v, lab, color) in enumerate(zip(vals_pct, labels, colors)):
        cx = x0 + slot * (i + 0.5)
        top = y_at(max(float(v), 0.0))
        bot = y_at(min(float(v), 0.0))
        parts.append(f'<rect x="{cx - bw / 2:.1f}" y="{top:.1f}" width="{bw:.1f}" '
                     f'height="{max(abs(bot - top), 1.0):.1f}" rx="2" '
                     f'fill="{color}" opacity="0.84"/>')
        parts.append(f'<text x="{cx:.1f}" y="{top - 5:.1f}" text-anchor="middle" '
                     f'font-size="10" fill="{TEXT}">{v:+.2f}%</text>')
        parts.append(f'<text x="{cx:.1f}" y="{y1 + 18:.1f}" text-anchor="middle" '
                     f'font-size="10" fill="{TEXT}">{esc(lab)}</text>')
    t_parts = []
    if "raw_t" in summary:
        t_parts.append(f"raw t={_fmt(_num(summary.get('raw_t')), 2)}")
    if "neutral_t" in summary:
        t_parts.append(f"neutral t={_fmt(_num(summary.get('neutral_t')), 2)}")
    if "retention" in summary:
        r = _num(summary.get("retention"))
        t_parts.append(f"retention={_pct(r, 0) if math.isfinite(r) else '—'}")
    note = " · ".join(t_parts)
    if summary.get("verdict"):
        note = (note + " · " if note else "") + str(summary.get("verdict"))
    parts.append(f'<text x="{x1:.1f}" y="{height - 8:.1f}" text-anchor="end" '
                 f'font-size="10" fill="{MUTED}">{esc(note)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def half_sample_bars_svg(
    summary: Dict[str, Any],
    title: str = "Split-half out-of-sample IC",
    width: int = 460,
    height: int = 270,
) -> str:
    if not isinstance(summary, dict):
        return placeholder_svg(title, "No split-half summary", width, 220)
    h1 = _num(summary.get("ic_half1"))
    h2 = _num(summary.get("ic_half2"))
    if not (math.isfinite(h1) or math.isfinite(h2)):
        return placeholder_svg(
            title, f"verdict: {summary.get('verdict', 'insufficient')}", width, 220
        )
    vals = [h1 if math.isfinite(h1) else 0.0, h2 if math.isfinite(h2) else 0.0]
    vals_pct = [v * 100.0 for v in vals]
    lo = min(min(vals_pct), 0.0)
    hi = max(max(vals_pct), 0.0)
    pad = max((hi - lo) * 0.20, 1e-4)
    lo, hi = lo - pad, hi + pad
    ticks = _nice_ticks(lo, hi, 5)
    x0, x1, y0, y1 = 58.0, width - 18.0, 50.0, height - 48.0
    parts = [_svg_open(width, height, title)]
    grid, y_at = _y_panel(x0, x1, y0, y1, lo, hi, ticks,
                          label_fmt=lambda v: f"{v:.1f}%")
    parts.append(grid)
    zero_y = y_at(0.0)
    parts.append(f'<line x1="{x0:.1f}" y1="{zero_y:.1f}" x2="{x1:.1f}" y2="{zero_y:.1f}" '
                 f'stroke="{AXIS}" stroke-width="1"/>')
    labels = ["First half", "Second half"]
    sign_same = (vals[0] >= 0) == (vals[1] >= 0)
    colors = [BLUE, BLUE if sign_same else RED]
    slot = (x1 - x0) / 2.0
    bw = min(slot * 0.50, 70.0)
    for i, (v, lab, color) in enumerate(zip(vals_pct, labels, colors)):
        cx = x0 + slot * (i + 0.5)
        top = y_at(max(float(v), 0.0))
        bot = y_at(min(float(v), 0.0))
        parts.append(f'<rect x="{cx - bw / 2:.1f}" y="{top:.1f}" width="{bw:.1f}" '
                     f'height="{max(abs(bot - top), 1.0):.1f}" rx="2" '
                     f'fill="{color}" opacity="0.84"/>')
        parts.append(f'<text x="{cx:.1f}" y="{top - 5:.1f}" text-anchor="middle" '
                     f'font-size="10" fill="{TEXT}">{v:+.2f}%</text>')
        parts.append(f'<text x="{cx:.1f}" y="{y1 + 18:.1f}" text-anchor="middle" '
                     f'font-size="10" fill="{TEXT}">{esc(lab)}</text>')
    note = f"verdict={summary.get('verdict', '—')}"
    for key, lab in (("symmetry", "symmetry"), ("t_half2", "t2")):
        if key in summary and math.isfinite(_num(summary.get(key))):
            v = _num(summary.get(key))
            note += f" · {lab}={v:.2f}"
    parts.append(f'<text x="{x1:.1f}" y="{height - 8:.1f}" text-anchor="end" '
                 f'font-size="10" fill="{MUTED}">{esc(note)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def ic_vs_t_scatter_svg(
    rows: Any,
    threshold: Optional[float] = None,
    title: str = "Factor significance: |IC| vs |t(NW)|",
    width: int = 580,
    height: int = 390,
    max_labels: int = 15,
) -> str:
    if isinstance(rows, pd.DataFrame):
        records = rows.to_dict(orient="records")
    elif isinstance(rows, dict):
        records = [rows]
    else:
        records = list(rows or [])
    pts = []
    for r in records:
        if not isinstance(r, dict):
            continue
        x = abs(_num(r.get("ic")))
        y = abs(_num(r.get("t_nw")))
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        factor = str(r.get("factor", r.get("factor_id", "")))
        status = str(r.get("status", "") or "").upper()
        passed = r.get("pass_ic")
        if not status and passed is not None:
            try:
                status = "PASS" if bool(passed) else "FAIL"
            except Exception:
                status = ""
        pts.append({"factor": factor, "x": x, "y": y, "status": status,
                    "ic": _num(r.get("ic")), "t": _num(r.get("t_nw"))})
    if not pts:
        return placeholder_svg(title, "No finite IC / t_NW pairs", width, 240)
    if threshold is None:
        for r in records:
            if isinstance(r, dict) and math.isfinite(_num(r.get("mt_threshold"))):
                threshold = _num(r.get("mt_threshold"))
                break
    th = _num(threshold) if threshold is not None else float("nan")
    xs = [p["x"] for p in pts]
    ys = [p["y"] for p in pts]
    if th == th:
        ys.append(th)
    xmin, xmax = 0.0, max(xs) * 1.15 if max(xs) > 0 else 1e-4
    ymin, ymax = 0.0, max(ys) * 1.15 if max(ys) > 0 else 1e-4
    xticks = _nice_ticks(xmin, xmax, 5)
    yticks = _nice_ticks(ymin, ymax, 5)
    x0, x1, y0, y1 = 60.0, width - 22.0, 50.0, height - 52.0
    parts = [_svg_open(width, height, title)]
    grid, y_at = _y_panel(x0, x1, y0, y1, ymin, ymax, yticks)
    parts.append(grid)

    def x_at(v: float) -> float:
        return _scale(v, xmin, xmax, x0, x1)

    for t in xticks:
        xx = x_at(t)
        parts.append(f'<line x1="{xx:.1f}" y1="{y1:.1f}" x2="{xx:.1f}" y2="{y1 + 4:.1f}" '
                     f'stroke="{AXIS}"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y1 + 17:.1f}" text-anchor="middle" '
                     f'font-size="10" fill="{MUTED}">{esc(_tick_label(t))}</text>')
    if th == th:
        ty = y_at(th)
        parts.append(f'<line x1="{x0:.1f}" y1="{ty:.1f}" x2="{x1:.1f}" y2="{ty:.1f}" '
                     f'stroke="{AMBER}" stroke-width="1.3" stroke-dasharray="5 4"/>')
        parts.append(f'<text x="{x1 - 2:.1f}" y="{ty - 5:.1f}" text-anchor="end" '
                     f'font-size="10" fill="{AMBER}">MT threshold {_fmt(th, 2)}</text>')

    def color_for(p: Dict[str, Any]) -> str:
        st = p["status"]
        if st in ("BLOCKER", "ERROR", "MISSING_DATA"):
            return RED
        if st == "WARN":
            return AMBER
        if st == "PASS":
            return GREEN
        if st == "FAIL":
            return "#94a3b8"
        return BLUE

    # Label all points when few, otherwise the most significant ones.
    label_set = set(range(len(pts))) if len(pts) <= max_labels else set(
        sorted(range(len(pts)), key=lambda i: pts[i]["y"], reverse=True)[:max_labels]
    )
    for i, p in enumerate(pts):
        px, py = x_at(p["x"]), y_at(p["y"])
        color = color_for(p)
        tip = f"{p['factor']} | IC={_fmt(p['ic'])} | t_NW={_fmt(p['t'], 2)} | {p['status'] or 'n/a'}"
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.8" fill="{color}" '
                     f'opacity="0.88" stroke="#ffffff" stroke-width="1">'
                     f'<title>{esc(tip)}</title></circle>')
        if i in label_set:
            label = p["factor"]
            if len(label) > 20:
                label = label[:17] + "..."
            parts.append(f'<text x="{px + 7:.1f}" y="{py - 6:.1f}" font-size="9.5" '
                         f'fill="{TEXT}">{esc(label)}</text>')
    parts.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{height - 10:.1f}" text-anchor="middle" '
                 f'font-size="10" fill="{MUTED}">|IC|</text>')
    parts.append(f'<text x="{x0 - 34:.1f}" y="{y0 - 10:.1f}" font-size="10" '
                 f'fill="{MUTED}">|t_NW|</text>')
    parts.append("</svg>")
    return "".join(parts)


def _matrix_cell(value: Any, column: str) -> Tuple[str, str, str]:
    fill, ink, text = STATUS_STYLE["SKIP"]
    if column == "coverage":
        v = _num(value)
        if math.isfinite(v):
            text = f"{v * 100:.0f}%"
            if v <= 0:
                fill, ink = STATUS_STYLE["BLOCKER"][:2]
            elif v < C.DIAGNOSTIC_MIN_COVERAGE:
                fill, ink = STATUS_STYLE["WARN"][:2]
            else:
                fill, ink = STATUS_STYLE["PASS"][:2]
        else:
            text = "—"
        return fill, ink, text
    key = str(value or "").strip().upper()
    if key in STATUS_STYLE:
        fill, ink, text = STATUS_STYLE[key]
    elif key in ("FAIL", "FALSE"):
        fill, ink, text = STATUS_STYLE["BLOCKER"]
    elif key in ("TRUE",):
        fill, ink, text = STATUS_STYLE["PASS"]
        text = "PASS"
    elif key:
        text = key[:7]
    else:
        text = "—"
    return fill, ink, text


def gate_matrix_svg(
    summary: Any,
    columns: Optional[Sequence[str]] = None,
    title: str = "Diagnostics gate matrix",
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> str:
    if not isinstance(summary, pd.DataFrame) or summary.empty:
        return placeholder_svg(title, "No diagnostics summary", 720, 240)
    records = summary.to_dict(orient="records")
    known = {
        "order": "Order", "future": "Future", "static_source": "Static",
        "cap_timing": "CapTime", "tradability": "Trad", "extremes": "Extr",
        "coverage": "Coverage", "status": "Overall",
    }
    if columns is None:
        cols = [c for c in ("order", "future", "static_source", "cap_timing",
                            "tradability", "extremes", "coverage", "status")
                if c in summary.columns]
    else:
        cols = [c for c in columns if c in summary.columns]
    if not cols:
        return placeholder_svg(title, "No gate columns found", 720, 240)
    headers = [known.get(c, c) for c in cols]
    rows = []
    for r in records:
        name = str(r.get("factor", r.get("factor_id", "")))
        rows.append((name, [str(r.get(c, "")) for c in cols]))
    row_h = 28
    col_w = 76
    left = max(185, min(310, 8 * max((len(n) for n, _ in rows), default=12) + 44))
    top = 58
    chart_w = int(width or (left + len(cols) * col_w + 22))
    chart_h = int(height or (top + len(rows) * row_h + 52))
    parts = [_svg_open(chart_w, chart_h, title)]
    for j, h in enumerate(headers):
        cx = left + j * col_w + col_w / 2
        parts.append(f'<text x="{cx:.1f}" y="{top - 12:.1f}" text-anchor="middle" '
                     f'font-size="10" font-weight="600" fill="{MUTED}">{esc(h)}</text>')
    for i, (name, vals) in enumerate(rows):
        y = top + i * row_h
        if i % 2 == 0:
            parts.append(f'<rect x="8" y="{y:.1f}" width="{chart_w - 16:.1f}" '
                         f'height="{row_h:.1f}" fill="#f8fafc"/>')
        short = name if len(name) <= 32 else name[:29] + "..."
        tip = f"{name} | overall={dict(zip(cols, vals)).get('status', '')}"
        parts.append(f'<text x="14" y="{y + 18:.1f}" font-size="10.5" fill="{TEXT}">'
                     f'<title>{esc(tip)}</title>{esc(short)}</text>')
        for j, (c, v) in enumerate(zip(cols, vals)):
            fill, ink, txt = _matrix_cell(v, c)
            cx = left + j * col_w
            parts.append(f'<rect x="{cx + 4:.1f}" y="{y + 4:.1f}" width="{col_w - 8:.1f}" '
                         f'height="{row_h - 8:.1f}" rx="4" fill="{fill}" stroke="{ink}" '
                         f'stroke-opacity="0.25"/>')
            parts.append(f'<text x="{cx + col_w / 2:.1f}" y="{y + 18:.1f}" '
                         f'text-anchor="middle" font-size="9" font-weight="600" '
                         f'fill="{ink}">{esc(txt)}</text>')
    # Legend.
    lx = 14.0
    ly = chart_h - 22.0
    for status, label in (("PASS", "PASS"), ("WARN", "WARN"),
                          ("BLOCKER", "BLOCKER"), ("SKIP", "SKIP")):
        fill, ink, _ = STATUS_STYLE[status]
        parts.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="10" height="10" rx="2" '
                     f'fill="{fill}" stroke="{ink}" stroke-opacity="0.4"/>')
        parts.append(f'<text x="{lx + 14:.1f}" y="{ly + 8.5:.1f}" font-size="9" '
                     f'fill="{MUTED}">{label}</text>')
        lx += 22 + max(30, len(label) * 6.2)
    parts.append("</svg>")
    return "".join(parts)


def single_factor_charts(
    ics: Iterable[float],
    dates: Optional[Iterable[Any]] = None,
    quantile: Optional[Dict[str, Any]] = None,
    decay: Any = None,
    neutralization: Optional[Dict[str, Any]] = None,
    half_sample: Optional[Dict[str, Any]] = None,
    title_prefix: str = "Factor",
) -> Dict[str, str]:
    """Build an ordered chart dictionary for one factor's detail view."""
    charts: Dict[str, str] = {}
    charts[f"{title_prefix}: IC and cumulative IC"] = ic_series_svg(
        ics, dates=dates, title=f"{title_prefix}: IC and cumulative IC"
    )
    charts[f"{title_prefix}: IC distribution"] = ic_histogram_svg(
        ics, title=f"{title_prefix}: IC distribution"
    )
    if quantile is not None:
        charts[f"{title_prefix}: quantile forward returns"] = quantile_bars_svg(
            quantile, title=f"{title_prefix}: quantile forward returns"
        )
    if decay is not None:
        charts[f"{title_prefix}: IC decay"] = decay_curve_svg(
            decay, title=f"{title_prefix}: IC decay"
        )
    if neutralization is not None:
        charts[f"{title_prefix}: raw vs neutralized IC"] = neutralization_bars_svg(
            neutralization, title=f"{title_prefix}: raw vs neutralized IC"
        )
    if half_sample is not None:
        charts[f"{title_prefix}: split-half out-of-sample"] = half_sample_bars_svg(
            half_sample, title=f"{title_prefix}: split-half out-of-sample"
        )
    return charts
