"""Evaluation metrics and statistics (Section 4.4, revised for Reviewers 1 and 3)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def zero_inflated_summary(x: np.ndarray, success: np.ndarray) -> dict:
    """T_unsafe and E_peak are exactly zero in successful episodes (Reviewer 1 C1).
    Report the overall mean +- episode-level SD, the mean conditional on failure,
    and the median [IQR], all on the SAME pooled episodes as the success rate."""
    x = np.asarray(x, float)
    success = np.asarray(success, bool)
    assert np.all(x[success] == 0), "consistency check failed: non-zero metric in a successful episode"
    fail = x[~success]
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"mean": x.mean(), "sd": x.std(ddof=1) if len(x) > 1 else 0.0,
            "mean_given_failure": fail.mean() if len(fail) else 0.0,
            "median": med, "iqr": (q1, q3), "n": len(x), "zeros": int(np.sum(x == 0))}


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score; p (N,3) probabilities, y (N,) class index."""
    oh = np.eye(3)[y]
    return float(np.mean(np.sum((p - oh) ** 2, axis=1)))


def ece(p_crit: np.ndarray, y_crit: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of the Critical-state probability, 10 equal-width bins."""
    p_crit, y_crit = np.asarray(p_crit), np.asarray(y_crit, float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p_crit >= lo) & ((p_crit < hi) if hi < 1 else (p_crit <= hi))
        if sel.any():
            e += sel.mean() * abs(p_crit[sel].mean() - y_crit[sel].mean())
    return float(e)


def bootstrap_ci(fn, *arrays, n_boot=2000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(fn(*(a[idx] for a in arrays)))
    return tuple(np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def mcnemar(success_a: np.ndarray, success_b: np.ndarray) -> float:
    """Exact McNemar test on matched episodes (binary success)."""
    a, b = np.asarray(success_a, bool), np.asarray(success_b, bool)
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
    n = n01 + n10
    if n == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n, 0.5).pvalue)


def wilcoxon(x: np.ndarray, y: np.ndarray) -> float:
    d = np.asarray(x) - np.asarray(y)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(x, y, zero_method="wilcox").pvalue)


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjustment for multiple comparisons."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for k, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - k) * p))
        out[name] = running
    return out
