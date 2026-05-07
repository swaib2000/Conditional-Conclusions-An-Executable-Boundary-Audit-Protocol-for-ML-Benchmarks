"""Extended metric audit.

Implements the metric families recommended for D&B-track audits:

- aggregate RMSE
- per-channel RMSE
- tail-focused (extreme-event) RMSE under a quantile mask
- ACC (anomaly correlation coefficient) against a climatology baseline
- spectral RMSE (energy in the radial power spectrum)
- spectral residual (sum of absolute log-energy differences vs ground truth)
- SEDI (symmetric extremal dependence index) at a configurable threshold
- CRPS for deterministic forecasts (reduces to MAE) and ensemble forecasts
- energy score for multivariate channel groups

Every metric is implemented in numpy and accepts arrays shaped
``(n_init, horizon, channel, lat, lon)`` (deterministic) or
``(n_init, horizon, member, channel, lat, lon)`` (ensemble). ``None``-shaped
axes are broadcast as needed.

The functions are intentionally framework-agnostic and import-light so the
package stays installable in a minimal Python environment.
"""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------- #
# Basic deterministic metrics                                                   #
# ----------------------------------------------------------------------------- #


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    diff = pred.astype(np.float64) - target.astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def per_channel_rmse(pred: np.ndarray, target: np.ndarray) -> list[float]:
    """Return RMSE per channel. Channel axis assumed at position -3."""
    p = pred.astype(np.float64)
    t = target.astype(np.float64)
    axes = tuple(i for i in range(p.ndim) if i != p.ndim - 3)
    return list(np.sqrt(np.mean((p - t) ** 2, axis=axes)))


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred.astype(np.float64) - target.astype(np.float64))))


def tail_rmse(
    pred: np.ndarray,
    target: np.ndarray,
    quantile: float = 0.9,
    channel_means: np.ndarray | None = None,
    channel_stds: np.ndarray | None = None,
) -> float:
    """RMSE restricted to the top-quantile severity cells of ``target``.

    ``severity`` is the channel-max of the standardized absolute target. When
    ``channel_means``/``channel_stds`` are not given they are estimated from
    ``target`` itself (this matches the existing WB2 aux script).
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be in (0,1); got {quantile}")
    p = pred.astype(np.float64)
    t = target.astype(np.float64)
    c_axis = t.ndim - 3
    if channel_means is None:
        spatial = tuple(i for i in range(t.ndim) if i != c_axis)
        channel_means = t.mean(axis=spatial)
        channel_stds = t.std(axis=spatial)
    cm = np.asarray(channel_means).reshape((1,) * c_axis + (-1,) + (1, 1))
    cs = np.asarray(channel_stds).reshape((1,) * c_axis + (-1,) + (1, 1))
    cs = np.where(cs < 1e-6, 1.0, cs)
    severity = np.max(np.abs((t - cm) / cs), axis=c_axis)
    threshold = float(np.quantile(severity, quantile))
    mask = severity >= threshold
    diff_per_channel = ((p - t) ** 2).mean(axis=c_axis)
    masked = diff_per_channel[mask]
    return float(np.sqrt(masked.mean()))


# ----------------------------------------------------------------------------- #
# Anomaly Correlation Coefficient                                                #
# ----------------------------------------------------------------------------- #


def acc(pred: np.ndarray, target: np.ndarray, climatology: np.ndarray) -> float:
    """Pattern-anomaly correlation against a per-pixel climatology.

    All inputs are broadcast-compatible. Returns the global ACC over all
    samples and channels.
    """
    p = pred.astype(np.float64) - climatology.astype(np.float64)
    t = target.astype(np.float64) - climatology.astype(np.float64)
    num = float((p * t).sum())
    den = float(np.sqrt((p * p).sum() * (t * t).sum()))
    return num / den if den > 0 else float("nan")


# ----------------------------------------------------------------------------- #
# Spectral metrics                                                              #
# ----------------------------------------------------------------------------- #


def _radial_power(field: np.ndarray) -> np.ndarray:
    """Return the radially averaged 2D power spectrum of a (..., H, W) field."""
    spec = np.fft.rfft2(field, axes=(-2, -1))
    power = (spec * np.conj(spec)).real
    h, w = field.shape[-2], power.shape[-1]
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w * 2)[None, :w]
    r = np.sqrt(ky * ky + kx * kx)
    nbins = min(h, w * 2) // 2
    rmax = float(r.max()) if r.size else 1.0
    bins = np.linspace(0.0, rmax + 1e-9, nbins + 1)
    idx = np.digitize(r, bins) - 1
    idx = np.clip(idx, 0, nbins - 1)
    flat_power = power.reshape(-1, h, power.shape[-1])
    out = np.zeros((flat_power.shape[0], nbins), dtype=np.float64)
    counts = np.bincount(idx.reshape(-1), minlength=nbins).astype(np.float64)
    counts = np.where(counts == 0, 1.0, counts)
    for i in range(flat_power.shape[0]):
        out[i] = np.bincount(idx.reshape(-1), weights=flat_power[i].reshape(-1), minlength=nbins)
    return out / counts


def spectral_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    """RMSE between the radial power spectra of ``pred`` and ``target``.

    Works at the per-frame (..., H, W) level and averages over the leading axes.
    """
    p_spec = _radial_power(pred.astype(np.float64))
    t_spec = _radial_power(target.astype(np.float64))
    return float(np.sqrt(np.mean((p_spec - t_spec) ** 2)))


def spectral_residual(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    """ChaosBench-style spectral residual: mean |log P_pred - log P_target|."""
    p_spec = _radial_power(pred.astype(np.float64))
    t_spec = _radial_power(target.astype(np.float64))
    return float(np.mean(np.abs(np.log(p_spec + eps) - np.log(t_spec + eps))))


# ----------------------------------------------------------------------------- #
# Threshold-exceedance / SEDI                                                   #
# ----------------------------------------------------------------------------- #


def sedi(pred: np.ndarray, target: np.ndarray, quantile: float = 0.95) -> float:
    """Symmetric Extremal Dependence Index at a per-channel quantile threshold.

    Ranges in [-1, 1]; 1 is perfect tail discrimination.
    """
    p = pred.astype(np.float64)
    t = target.astype(np.float64)
    c_axis = t.ndim - 3
    sliced = np.moveaxis(t, c_axis, 0)
    thresholds = np.quantile(sliced.reshape(sliced.shape[0], -1), quantile, axis=1)
    thresholds = thresholds.reshape((1,) * c_axis + (-1,) + (1, 1))
    pred_event = p >= thresholds
    target_event = t >= thresholds
    h = float(np.logical_and(pred_event, target_event).sum())
    miss = float(np.logical_and(~pred_event, target_event).sum())
    fa = float(np.logical_and(pred_event, ~target_event).sum())
    cn = float(np.logical_and(~pred_event, ~target_event).sum())
    n_event = h + miss
    n_nonevent = fa + cn
    if n_event == 0 or n_nonevent == 0:
        return float("nan")
    h_rate = h / n_event
    f_rate = fa / n_nonevent
    eps = 1e-12
    h_rate = np.clip(h_rate, eps, 1 - eps)
    f_rate = np.clip(f_rate, eps, 1 - eps)
    num = (np.log(f_rate) - np.log(h_rate)) - (np.log(1 - f_rate) - np.log(1 - h_rate))
    den = (np.log(f_rate) + np.log(h_rate)) + (np.log(1 - f_rate) + np.log(1 - h_rate))
    return float(num / den) if den != 0 else float("nan")


# ----------------------------------------------------------------------------- #
# CRPS / energy score                                                           #
# ----------------------------------------------------------------------------- #


def crps_deterministic(pred: np.ndarray, target: np.ndarray) -> float:
    """For a deterministic forecast, CRPS reduces to mean absolute error."""
    return mae(pred, target)


def crps_ensemble(pred_ens: np.ndarray, target: np.ndarray) -> float:
    """Empirical CRPS for an ensemble forecast.

    ``pred_ens`` shape: (..., M, ...) where the member axis is right before the
    channel axis. Computed via the standard sample form
    CRPS = E|X - y| - 0.5 E|X - X'|.
    """
    if pred_ens.ndim != target.ndim + 1:
        raise ValueError(
            f"Expected pred_ens.ndim == target.ndim + 1; got {pred_ens.ndim} vs {target.ndim}"
        )
    member_axis = target.ndim - 3
    pred = pred_ens.astype(np.float64)
    tgt = target.astype(np.float64)
    e1 = np.mean(np.abs(pred - np.expand_dims(tgt, member_axis)))
    pred_a = pred
    pred_b = np.swapaxes(pred, member_axis, member_axis)
    diff = np.abs(pred_a - pred_b)
    e2 = float(diff.mean())
    return float(e1 - 0.5 * e2)


def energy_score(pred: np.ndarray, target: np.ndarray) -> float:
    """Multivariate energy score over the channel axis (deterministic case).

    For a single forecast, this reduces to the L2 norm of (pred - target)
    averaged over space. Useful as a multivariate-aware deterministic score.
    """
    p = pred.astype(np.float64)
    t = target.astype(np.float64)
    c_axis = t.ndim - 3
    sq = (p - t) ** 2
    norm = np.sqrt(np.sum(sq, axis=c_axis))
    return float(norm.mean())


# ----------------------------------------------------------------------------- #
# Bundle helper                                                                 #
# ----------------------------------------------------------------------------- #


METRIC_FAMILIES = {
    "deterministic": ["rmse", "mae"],
    "tail": ["tail_rmse", "sedi"],
    "spectral": ["spectral_rmse", "spectral_residual"],
    "skill_score": ["acc"],
    "probabilistic": ["crps_deterministic"],
    "multivariate": ["energy_score"],
}


def evaluate_all(
    pred: np.ndarray,
    target: np.ndarray,
    climatology: np.ndarray | None = None,
    tail_quantile: float = 0.9,
    sedi_quantile: float = 0.95,
) -> dict[str, float]:
    out: dict[str, float] = {
        "rmse": rmse(pred, target),
        "mae": mae(pred, target),
        "tail_rmse": tail_rmse(pred, target, quantile=tail_quantile),
        "sedi": sedi(pred, target, quantile=sedi_quantile),
        "spectral_rmse": spectral_rmse(pred, target),
        "spectral_residual": spectral_residual(pred, target),
        "energy_score": energy_score(pred, target),
        "crps_deterministic": crps_deterministic(pred, target),
    }
    if climatology is not None:
        out["acc"] = acc(pred, target, climatology)
    return out
