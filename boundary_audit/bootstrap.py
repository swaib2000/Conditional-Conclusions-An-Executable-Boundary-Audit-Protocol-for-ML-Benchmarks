"""Bootstrap confidence intervals for benchmark deltas.

Two bootstrapping modes are supported:

- ``per_init``: resample initial conditions (rows of the per-IC squared-error
  vector) with replacement and recompute the metric. This is the right unit of
  bootstrap when the unit of evaluation is an initial condition.
- ``per_seed``: resample seeds with replacement when only seed-level summaries
  are available.

The module also computes paired bootstrap CIs for the per-IC delta
``full - coarse`` so a reviewer can read a concrete CI on the headline
ordering without having to rerun anything.
"""

from __future__ import annotations

import numpy as np

from typing import Iterable


def _rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def bootstrap_mean_ci(
    samples: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int | None = 0,
) -> dict:
    """Percentile-bootstrap CI for the mean of ``samples``."""
    samples = np.asarray(samples, dtype=np.float64).reshape(-1)
    if samples.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = _rng(seed)
    idx = rng.integers(0, samples.size, size=(n_boot, samples.size))
    boot_means = samples[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return {
        "mean": float(samples.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "n": int(samples.size),
        "n_boot": n_boot,
        "alpha": alpha,
    }


def bootstrap_rmse_ci(
    sq_errors: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int | None = 0,
) -> dict:
    """Bootstrap CI for sqrt(mean(sq_errors)).

    ``sq_errors`` is a flat vector of per-IC squared errors (one value per
    initial condition or per evaluation point, depending on the granularity at
    which the bootstrap is intended to operate).
    """
    sq = np.asarray(sq_errors, dtype=np.float64).reshape(-1)
    if sq.size == 0:
        return {"rmse": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = _rng(seed)
    idx = rng.integers(0, sq.size, size=(n_boot, sq.size))
    boot_rmse = np.sqrt(sq[idx].mean(axis=1))
    lo, hi = np.quantile(boot_rmse, [alpha / 2, 1 - alpha / 2])
    return {
        "rmse": float(np.sqrt(sq.mean())),
        "lo": float(lo),
        "hi": float(hi),
        "n": int(sq.size),
        "n_boot": n_boot,
        "alpha": alpha,
    }


def paired_delta_ci(
    sq_a: np.ndarray,
    sq_b: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int | None = 0,
) -> dict:
    """Paired bootstrap CI for ``RMSE(a) - RMSE(b)``.

    Resampling indices are *shared* between the two arms so the comparison is
    paired. Returns the point delta, CI, and a small p-value-like quantity:
    the fraction of bootstrap deltas with the opposite sign of the point
    estimate (a tail probability).
    """
    sq_a = np.asarray(sq_a, dtype=np.float64).reshape(-1)
    sq_b = np.asarray(sq_b, dtype=np.float64).reshape(-1)
    if sq_a.size != sq_b.size:
        raise ValueError(
            f"paired bootstrap requires equal-length inputs; got {sq_a.size} vs {sq_b.size}"
        )
    rng = _rng(seed)
    idx = rng.integers(0, sq_a.size, size=(n_boot, sq_a.size))
    boot_a = np.sqrt(sq_a[idx].mean(axis=1))
    boot_b = np.sqrt(sq_b[idx].mean(axis=1))
    delta = boot_a - boot_b
    point = float(np.sqrt(sq_a.mean()) - np.sqrt(sq_b.mean()))
    lo, hi = np.quantile(delta, [alpha / 2, 1 - alpha / 2])
    if point > 0:
        tail_p = float(np.mean(delta <= 0))
    elif point < 0:
        tail_p = float(np.mean(delta >= 0))
    else:
        tail_p = 1.0
    return {
        "delta": point,
        "lo": float(lo),
        "hi": float(hi),
        "tail_prob_opposite_sign": tail_p,
        "n": int(sq_a.size),
        "n_boot": n_boot,
        "alpha": alpha,
    }


def paired_delta_ci_bca(
    sq_a: np.ndarray,
    sq_b: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int | None = 0,
) -> dict:
    """Paired BCa bootstrap CI for ``RMSE(a) - RMSE(b)``.

    Bias-corrected and accelerated (BCa) interval, after Efron (1987). The
    two arms are resampled with shared indices so the comparison stays
    paired. Acceleration is computed by jackknife on the per-IC delta of
    means under the squared-error parameterisation; bias correction is the
    standard ``Phi^{-1}(P(boot_delta < point_delta))``.

    Returns the same shape as :func:`paired_delta_ci` plus the
    ``z0`` (bias correction), ``acceleration``, and percentile bounds
    ``alpha_lo`` / ``alpha_hi`` actually used to slice the bootstrap
    distribution. Falls back to percentile-bootstrap quantiles when the BCa
    formula degenerates (all jackknife deltas equal -> acceleration = 0,
    or all bootstrap deltas above/below the point -> z0 saturates).
    """
    from math import erf, sqrt

    sq_a = np.asarray(sq_a, dtype=np.float64).reshape(-1)
    sq_b = np.asarray(sq_b, dtype=np.float64).reshape(-1)
    if sq_a.size != sq_b.size:
        raise ValueError(
            f"paired bootstrap requires equal-length inputs; got {sq_a.size} vs {sq_b.size}"
        )
    n = sq_a.size

    point = float(np.sqrt(sq_a.mean()) - np.sqrt(sq_b.mean()))

    rng = _rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_a = np.sqrt(sq_a[idx].mean(axis=1))
    boot_b = np.sqrt(sq_b[idx].mean(axis=1))
    boot_delta = boot_a - boot_b

    # ---- Bias correction z0 ------------------------------------------------
    # Clamp the empirical fraction to (epsilon, 1-epsilon) so the inverse
    # normal CDF is finite. This is the standard BCa numerical guard.
    p_lt = float(np.mean(boot_delta < point))
    eps = 0.5 / n_boot
    p_lt = min(max(p_lt, eps), 1 - eps)

    def _ppf(p: float) -> float:
        # Inverse normal via Beasley-Springer-Moro is overkill here. Use the
        # rational approximation from Acklam (Algorithm AS 241), which is
        # accurate to ~1e-9 across (0, 1) and avoids a SciPy dependency.
        # See https://web.archive.org/web/20150910044756/http://home.online.no/~pjacklam/notes/invnorm/
        a = [-3.969683028665376e+01,  2.209460984245205e+02,
             -2.759285104469687e+02,  1.383577518672690e+02,
             -3.066479806614716e+01,  2.506628277459239e+00]
        b = [-5.447609879822406e+01,  1.615858368580409e+02,
             -1.556989798598866e+02,  6.680131188771972e+01,
             -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01,
             -2.400758277161838e+00, -2.549732539343734e+00,
              4.374664141464968e+00,  2.938163982698783e+00]
        d = [ 7.784695709041462e-03,  3.224671290700398e-01,
              2.445134137142996e+00,  3.754408661907416e+00]
        plow  = 0.02425
        phigh = 1 - plow
        if p < plow:
            q = sqrt(-2 * np.log(p))
            return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                   ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
        if p > phigh:
            q = sqrt(-2 * np.log(1 - p))
            return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                    ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)

    def _cdf(z: float) -> float:
        return 0.5 * (1 + erf(z / sqrt(2)))

    z0 = _ppf(p_lt)

    # ---- Acceleration via jackknife on the paired delta -------------------
    # For each i, drop the i-th IC and recompute the paired delta. Then
    # a = sum((mean(jack) - jack_i)^3) / [6 * (sum((mean(jack) - jack_i)^2))^(3/2)].
    sum_a = sq_a.sum(); sum_b = sq_b.sum()
    jack_a = (sum_a - sq_a) / (n - 1)
    jack_b = (sum_b - sq_b) / (n - 1)
    jack_delta = np.sqrt(jack_a) - np.sqrt(jack_b)
    jack_mean = jack_delta.mean()
    diffs = jack_mean - jack_delta
    denom = 6.0 * (np.sum(diffs ** 2) ** 1.5)
    if denom == 0:
        accel = 0.0
    else:
        accel = float(np.sum(diffs ** 3) / denom)

    # ---- Adjusted percentiles ---------------------------------------------
    z_lo = _ppf(alpha / 2)
    z_hi = _ppf(1 - alpha / 2)
    alpha_lo_adj = _cdf(z0 + (z0 + z_lo) / max(1 - accel * (z0 + z_lo), 1e-9))
    alpha_hi_adj = _cdf(z0 + (z0 + z_hi) / max(1 - accel * (z0 + z_hi), 1e-9))
    alpha_lo_adj = float(np.clip(alpha_lo_adj, 0.0, 1.0))
    alpha_hi_adj = float(np.clip(alpha_hi_adj, 0.0, 1.0))

    lo = float(np.quantile(boot_delta, alpha_lo_adj))
    hi = float(np.quantile(boot_delta, alpha_hi_adj))

    return {
        "delta": point,
        "lo": lo,
        "hi": hi,
        "z0": float(z0),
        "acceleration": accel,
        "alpha_lo_adj": alpha_lo_adj,
        "alpha_hi_adj": alpha_hi_adj,
        "n": int(n),
        "n_boot": n_boot,
        "alpha": alpha,
        "method": "BCa",
    }


def permutation_p_value(
    sq_a: np.ndarray,
    sq_b: np.ndarray,
    n_perm: int = 5000,
    seed: int | None = 0,
) -> dict:
    """Two-sided paired permutation test for the sign of ``RMSE(a) - RMSE(b)``.

    Each iteration randomly swaps the (a, b) labels per IC. Returns the p-value
    of observing a delta at least as extreme as the point estimate.
    """
    sq_a = np.asarray(sq_a, dtype=np.float64).reshape(-1)
    sq_b = np.asarray(sq_b, dtype=np.float64).reshape(-1)
    if sq_a.size != sq_b.size:
        raise ValueError("permutation test requires equal-length inputs")
    rng = _rng(seed)
    point = float(np.sqrt(sq_a.mean()) - np.sqrt(sq_b.mean()))
    swaps = rng.integers(0, 2, size=(n_perm, sq_a.size)).astype(bool)
    a_perm = np.where(swaps, sq_b, sq_a)
    b_perm = np.where(swaps, sq_a, sq_b)
    perm_delta = np.sqrt(a_perm.mean(axis=1)) - np.sqrt(b_perm.mean(axis=1))
    p = float(np.mean(np.abs(perm_delta) >= abs(point)))
    return {
        "delta": point,
        "p_value": p,
        "n_perm": n_perm,
    }


def holm_bonferroni(p_values: Iterable[float]) -> list[float]:
    """Holm step-down adjustment for a vector of p-values."""
    p = np.asarray(list(p_values), dtype=np.float64)
    n = len(p)
    order = p.argsort()
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = (n - rank) * p[idx]
        running = max(running, candidate)
        adj[idx] = min(running, 1.0)
    return adj.tolist()
