"""Histogram-based distribution diagnostics, with recoverable counts."""

import numpy as np


def tv(p, q):
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def histogram(y, n):
    codes = np.zeros(len(y), dtype=np.int64)
    for col in y.T:
        codes = codes * n + col
    return np.bincount(codes, minlength=n**y.shape[1]).reshape((n,) * y.shape[1])


def summarize_counts(target, x, counts, lags, weights):
    marginal = counts["marginal"] / counts["marginal"].sum(axis=1, keepdims=True)
    errors = 0.5 * np.abs(marginal - 1 / target.n).sum(axis=1)
    scores = {"marginal_mean": float(errors.mean()), "marginal_max": float(errors.max())}
    for j, value in enumerate(errors):
        scores[f"marginal_{j}"] = float(value)
    for lag in lags:
        pair = counts[f"pair_{lag}"]
        pair = pair / pair.sum(axis=(1, 2), keepdims=True)
        distances, hits = [], []
        for j, pmf in enumerate(pair):
            distances.append(tv(pmf, target.pair_pmf(x, j, lag)))
            hits.append(pmf[np.arange(target.n), target.composition(j, lag)].sum())
        scores[f"pair_tv_{lag}"] = float(np.mean(distances))
        scores[f"hit_{lag}"] = float(np.mean(hits))
        scores[f"hit_error_{lag}"] = abs(scores[f"hit_{lag}"] - float(target.hit_rate(x, lag)))
    windows = counts["window"]
    window_tvs = [tv(c / c.sum(), target.window_pmf(x, j, c.ndim)) for j, c in enumerate(windows)]
    scores["window_tv_mean"] = float(np.mean(window_tvs))
    scores["window_tv_max"] = float(np.max(window_tvs))
    scores["D"] = (scores["pair_tv_1"] if target.mode == "board" else
                   float(sum(w * scores[f"pair_tv_{r}"] for r, w in zip(lags, weights))))
    return scores


def measure(target, x, y, lags, weights, window_size=3):
    y = np.asarray(y)
    if (y.ndim != 2 or y.shape[1] != target.length or not len(y)
            or not np.issubdtype(y.dtype, np.integer)
            or np.any((y < 0) | (y >= target.n))):
        raise ValueError("Samples must be nonempty clean integer sequences; MASK is invalid")
    size = min(window_size, target.length)
    counts = {"marginal": np.stack([np.bincount(col, minlength=target.n) for col in y.T])}
    for lag in lags:
        counts[f"pair_{lag}"] = np.stack([
            histogram(y[:, [j, j + lag]], target.n) for j in range(target.length - lag)
        ])
    counts["window"] = np.stack([
        histogram(y[:, j:j + size], target.n) for j in range(target.length - size + 1)
    ])
    return summarize_counts(target, x, counts, lags, weights), counts


def mixture_score(target, x, all_counts, probabilities, lags, weights):
    # Each budget PMF is normalized before mixing, independently of sample counts.
    mixture = {}
    for key in all_counts[0]:
        values = []
        for counts in all_counts:
            c = counts[key].astype(float)
            axes = tuple(range(1, c.ndim))
            values.append(c / c.sum(axis=axes, keepdims=True))
        mixture[key] = sum(p * value for p, value in zip(probabilities, values))
    return summarize_counts(target, x, mixture, lags, weights)
