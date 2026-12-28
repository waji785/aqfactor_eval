# -*- coding: utf-8 -*-
"""Named constants used across aqfactor-eval.

Every threshold is explicit and documented here so that evaluation results
from different scripts remain comparable.  A caller may override any value
through function arguments; the constants are defaults, not magic numbers.
"""
from __future__ import annotations

import math


# Forward-return horizons (trading days).  Primary horizon is 20 days.
DEFAULT_HORIZONS = (5, 10, 15, 20, 40, 60)
PRIMARY_HORIZON = 20

# Cross-sectional rank IC guards.
# A day enters the IC series only if it has at least MIN_N_IC non-null pairs;
# after removing +/-inf, at least MIN_FINITE_IC finite pairs must remain.
MIN_N_IC = 100
MIN_FINITE_IC = 50

# Correlation / redundancy guard.
MIN_N_CORR = 500
MIN_REFERENCE_COVERAGE = 0.5

# Minimum overlap when computing cross-sectional rank autocorrelation.
MIN_OBS_AUTOCORR = 30

# Newey-West defaults.  Overlapping forward returns require lag >= horizon.
NW_LAG_DEFAULT = 20
MIN_OBS_NW = 30

# Quantile groups for forward-return monotonicity.
DEFAULT_QUANTILES = 5

# Split-half out-of-sample evaluation.
MIN_DAYS_SPLIT_HALF = 60

# Cost convention: round-trip basis points.
DEFAULT_COST_BP_ROUNDTRIP = 30.0

# Diagnostic thresholds.
DIAGNOSTIC_TOL = 1e-8
DIAGNOSTIC_MIN_COVERAGE = 0.5
DIAGNOSTIC_EXTREME_RATIO = 100.0
DIAGNOSTIC_MIN_TRADABLE_SHARE = 0.8
DIAGNOSTIC_FUTURE_FRACTION = 0.6

# Deterministic RNG seed for row-order diagnostics.
DIAGNOSTIC_SHUFFLE_SEED = 20260101


def multiple_testing_threshold(n_tests: int) -> float:
    """Multiple-testing scale threshold ``sqrt(2 ln N)`` for N hypotheses.

    This is a convenient, scale-free threshold across a large family of
    factors.  It is a heuristic and is not equivalent to a formal Bonferroni
    or Benjamini-Hochberg FDR procedure.  Returns NaN when ``n_tests <= 1``
    because a single-hypothesis family has no meaningful threshold.
    """
    n = int(n_tests or 0)
    if n <= 1:
        return float("nan")
    return float(math.sqrt(2.0 * math.log(n)))
