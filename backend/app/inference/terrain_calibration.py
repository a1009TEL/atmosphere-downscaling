"""Small, time-blocked terrain calibration for frozen PUCPandas weights."""
from __future__ import annotations

import numpy as np


S_LB = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float32)
ALPHAS = np.array([0.0, 0.10, 0.20, 0.30, 0.50, 0.75, 1.0], dtype=np.float32)


def _bins(dem: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(dem, edges[1:-1], right=False), 0, len(edges) - 2)


def _fit_bias(pred, y, times, dem, fit_mask, edges, shrink=128.0):
    hours = np.array([int(str(t)[-2:]) for t in times])
    groups = _bins(dem, edges)
    bias = np.zeros((24, len(edges) - 1, 4), dtype=np.float32)
    counts = np.zeros((24, len(edges) - 1), dtype=np.float32)
    residual = y - pred
    for h in range(24):
        for b in range(len(edges) - 1):
            mask = fit_mask & (hours == h)
            pixels = groups == b
            n = int(mask.sum()) * int(pixels.sum())
            if n == 0:
                continue
            value = residual[mask][:, pixels].mean(axis=(0, 1))
            weight = n / (n + shrink)
            bias[h, b] = (weight * value).astype(np.float32)
            counts[h, b] = n
    return bias, counts


def _apply(pred, times, dem, edges, bias, alpha):
    hours = np.array([int(str(t)[-2:]) for t in times])
    groups = _bins(dem, edges)
    correction = bias[hours][:, groups]
    out = pred + alpha * correction
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out.astype(np.float32)


def _score(pred, y, times):
    rows = np.array([int(str(t)[-2:]) % 3 == 0 for t in times])
    rmse = np.sqrt(((pred[rows] - y[rows]) ** 2).mean(axis=(0, 1, 2)))
    return float(1.0 - np.mean(rmse / S_LB))


def fit_time_blocked(pred, y, times, dem):
    """Fit only before 16 Jun and select alpha on 16--30 Jun, at Kaggle hours."""
    times = np.asarray(times).astype(str)
    holdout = times >= "2024061600"
    fit_mask = ~holdout
    quantiles = np.linspace(0.0, 1.0, 9)
    edges = np.quantile(np.asarray(dem, dtype=np.float32), quantiles).astype(np.float32)
    edges[0] -= 1e-4
    edges[-1] += 1e-4
    # Make repeated DEM quantiles strictly increasing on flat terrain.
    edges = np.maximum.accumulate(edges + np.arange(len(edges), dtype=np.float32) * 1e-5)
    bias, counts = _fit_bias(pred, y, times, dem, fit_mask, edges)
    scores = np.array([_score(_apply(pred, times, dem, edges, bias, a)[holdout], y[holdout], times[holdout]) for a in ALPHAS])
    best = int(np.argmax(scores))
    alpha = float(ALPHAS[best])
    # Only enable a meaningful and reproducible gain; otherwise exact notebook output wins.
    baseline = float(scores[0])
    if scores[best] - baseline < 0.0005:
        alpha = 0.0
    return {"edges": edges, "bias": bias, "counts": counts, "alpha": np.float32(alpha),
            "alphas": ALPHAS, "validation_scores": scores.astype(np.float32),
            "baseline_score": np.float32(baseline), "selected_score": np.float32(scores[best])}


def refit_full(pred, y, times, dem, calibration):
    bias, counts = _fit_bias(pred, y, times, dem, np.ones(len(times), dtype=bool), calibration["edges"])
    return {**calibration, "bias": bias, "counts": counts}
