# -*- coding: utf-8 -*-
"""Command line interface for aqfactor-eval."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

from . import __version__
from .demo import run_demo
from .evaluation import evaluate_factor
from .panel import add_forward_returns, normalize_panel
from .report import _safe_json, write_json
from .spec import TestSpec


def _load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(p)
    if suffix in (".csv", ".txt"):
        return pd.read_csv(p)
    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return pd.DataFrame(data)
        if isinstance(data, dict) and isinstance(data.get("records"), list):
            return pd.DataFrame(data["records"])
        return pd.DataFrame([data])
    raise ValueError(f"unsupported input format: {suffix}")


def cmd_demo(args: argparse.Namespace) -> int:
    result = run_demo(
        args.out_dir,
        n_stocks=int(getattr(args, "stocks", 260)),
        n_days=int(getattr(args, "days", 240)),
    )
    payload = result["payload"]
    print(f"demo report: {result['paths']['html']}")
    print(f"demo json  : {result['paths']['payload_json']}")
    print(f"panel      : {payload['panel']}")
    ev = pd.DataFrame(payload.get("evaluation", []))
    if not ev.empty:
        cols = [c for c in ("factor", "ic", "t_nw", "pass_ic", "error") if c in ev.columns]
        print("\nfactor evaluation:")
        print(ev[cols].to_string(index=False))
    print("\ndiagnostics:")
    print(pd.DataFrame(payload.get("diagnostics", [])).to_string(index=False))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    raw = _load_table(args.input)
    panel = normalize_panel(raw)
    if args.factor not in panel.columns:
        raise ValueError(f"factor column not found: {args.factor}")
    fwd_col = args.fwd_col
    if not fwd_col:
        candidate = f"fwd_{int(args.fwd)}"
        if candidate in panel.columns:
            fwd_col = candidate
        elif "fwd_ret" in panel.columns:
            fwd_col = "fwd_ret"
        elif args.price_col in panel.columns:
            panel = add_forward_returns(
                panel,
                horizons=[int(args.fwd)],
                price_col=args.price_col,
                primary_horizon=int(args.fwd),
            )
            fwd_col = "fwd_ret"
        else:
            raise ValueError(
                "no forward-return column found; pass --fwd-col or ensure "
                f"price column {args.price_col!r} exists"
            )
    ref_cols = [x.strip() for x in args.ref_cols.split(",") if x.strip()] if args.ref_cols else None
    spec = TestSpec(
        factor=args.factor,
        fwd=int(args.fwd),
        fwd_col=fwd_col,
        min_n=int(args.min_n),
        n_tests=int(args.n_tests),
        neutralization=bool(args.neutralize),
    )
    ev = evaluate_factor(panel, args.factor, spec=spec, ref_cols=ref_cols)
    payload = _safe_json({"spec": spec.to_dict(), "evaluation": ev.to_dict(),
                          "ledger_row": ev.ledger_row()})
    if args.json:
        write_json(args.json, payload)
    row = ev.ledger_row()
    print(f"factor={row.get('factor')} n_days={row.get('n_days')} "
          f"IC={row.get('ic')} t_nw={row.get('t_nw')} "
          f"pass_ic={row.get('pass_ic')} coverage={row.get('coverage')}")
    if args.print_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.json:
        print(f"written: {args.json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aqfe",
        description="aqfactor-eval: factor evaluation and diagnostics with statistical discipline.",
    )
    p.add_argument("--version", action="version", version=f"aqfactor-eval {__version__}")
    sub = p.add_subparsers(dest="command")

    d = sub.add_parser("demo", help="run the synthetic end-to-end demo")
    d.add_argument("--out-dir", default="demo_output")
    d.add_argument("--stocks", type=int, default=260)
    d.add_argument("--days", type=int, default=240)
    d.set_defaults(func=cmd_demo)

    e = sub.add_parser("evaluate", help="evaluate a factor column from CSV/Parquet")
    e.add_argument("--input", required=True, help="long-format CSV/Parquet panel")
    e.add_argument("--factor", required=True, help="factor column name")
    e.add_argument("--fwd", type=int, default=20)
    e.add_argument("--fwd-col", default="", help="existing forward-return column")
    e.add_argument("--price-col", default="close")
    e.add_argument("--min-n", type=int, default=100)
    e.add_argument("--n-tests", type=int, default=1,
                   help="number of hypotheses in the research family")
    e.add_argument("--ref-cols", default="", help="comma-separated reference factor columns")
    e.add_argument("--neutralize", action="store_true", help="also compute industry+cap neutralized IC")
    e.add_argument("--json", default="", help="write full evaluation JSON")
    e.add_argument("--print-json", action="store_true")
    e.set_defaults(func=cmd_evaluate)
    return p


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
