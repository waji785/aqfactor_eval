"""Minimal aqfactor-eval quickstart on synthetic data.

Run from the package root:
    PYTHONPATH=src python examples/quickstart.py
"""
from __future__ import annotations

from aqfactor_eval import (
    FactorSpec,
    TestSpec,
    add_forward_returns,
    evaluate_factor,
    make_synthetic_panel,
    run_diagnostics,
)
from aqfactor_eval.synthetic import (
    factor_lookahead_5d,
    factor_synthetic_alpha,
)


def main() -> None:
    panel = make_synthetic_panel(n_stocks=260, n_days=160, seed=2026)
    panel = add_forward_returns(panel, horizons=[5, 20], primary_horizon=20)

    spec = TestSpec(factor="synth_signal", fwd=20, n_tests=2)
    ev = evaluate_factor(panel, "synth_signal", spec=spec)
    row = ev.ledger_row()
    print(
        "evaluation: %s IC=%.4f t_NW=%.2f pass_ic=%s coverage=%.2f"
        % (row["factor"], row["ic"], row["t_nw"], row["pass_ic"], row["coverage"])
    )

    specs = [
        FactorSpec("synthetic_alpha", factor_synthetic_alpha,
                   required_columns=("synth_signal",), library="example"),
        FactorSpec("lookahead_5d", factor_lookahead_5d,
                   required_columns=("stock_code", "trade_date", "close"),
                   library="example"),
    ]
    report = run_diagnostics(panel, specs)
    print(report.summary[["factor_id", "status", "order", "future"]].to_string(index=False))


if __name__ == "__main__":
    main()
