"""Statistical rigor utilities: Clopper-Pearson exact CI/UCB, Match-Clustered Bootstrap, Holm-Bonferroni."""

from __future__ import annotations

import os
import resource
from typing import Any, Sequence

import numpy as np
from scipy.stats import beta as beta_dist


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> dict[str, float]:
    """Exact two-sided Clopper-Pearson (1 - alpha) CI and upper confidence bound."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate": float("nan"), "ci_lo": 0.0, "ci_hi": 1.0, "ucb_95": 1.0}
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    # One-sided 95% UCB for zero-event bounds (standard Clopper-Pearson: 1 - alpha^(1/n) when k=0)
    ucb_one_sided = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))
    return {
        "k": int(k),
        "n": int(n),
        "rate": float(k / n),
        "ci_lo": lo,
        "ci_hi": hi,
        "ucb_95_two_sided": hi,
        "ucb_95_one_sided": ucb_one_sided,
    }


def summarize_distribution(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "max": float("nan")}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def match_clustered_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    stat: str = "p95_reduction_pct",
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Match/venue-clustered bootstrap (B=2000) for metric comparison between A and B.

    Supported `stat`:
    - 'p95_reduction_pct': (P95(B) - P95(A)) / P95(B) * 100
    - 'mean_diff': mean(A) - mean(B)
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    cids = np.asarray(cluster_ids)
    assert len(a) == len(b) == len(cids)

    def _eval(xa: np.ndarray, xb: np.ndarray) -> float:
        if stat == "p95_reduction_pct":
            pb = float(np.percentile(xb, 95))
            pa = float(np.percentile(xa, 95))
            return ((pb - pa) / max(pb, 1e-9)) * 100.0
        return float(np.mean(xa) - np.mean(xb))

    obs = _eval(a, b)
    uniq = np.unique(cids)
    n_cl = len(uniq)
    cl_idx = [np.where(cids == c)[0] for c in uniq]

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        chosen = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_idx[c] for c in chosen])
        boots[k] = _eval(a[idx], b[idx])

    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    # Paired cluster sign-flip permutation p-value (exact if n_cl <= 10, else Monte Carlo)
    if stat == "p95_reduction_pct":
        obs_abs = abs(obs)
        if n_cl <= 10:
            n_perm = 1 << n_cl
            ge = 0
            for mask in range(n_perm):
                ap, bp = a.copy(), b.copy()
                for c, idx in enumerate(cl_idx):
                    if not ((mask >> c) & 1):
                        ap[idx], bp[idx] = b[idx], a[idx]
                if abs(_eval(ap, bp)) >= obs_abs - 1e-12:
                    ge += 1
            p_val = float(ge / n_perm)
        else:
            ge = 0
            for _ in range(n_boot):
                flips = rng.integers(0, 2, size=n_cl)
                ap, bp = a.copy(), b.copy()
                for c, idx in enumerate(cl_idx):
                    if flips[c] == 0:
                        ap[idx], bp[idx] = b[idx], a[idx]
                if abs(_eval(ap, bp)) >= obs_abs - 1e-12:
                    ge += 1
            p_val = float((1 + ge) / (n_boot + 1))
    else:
        diffs = a - b
        cl_sums = np.array([float(np.sum(diffs[idx])) for idx in cl_idx], dtype=np.float64)
        obs_abs = abs(float(np.sum(cl_sums)) / len(a))
        signs = rng.choice([-1.0, 1.0], size=(n_boot, n_cl))
        p_val = float((1 + int(np.sum(np.abs(signs @ cl_sums) / len(a) >= obs_abs - 1e-12))) / (n_boot + 1))

    return {
        "stat": stat,
        "n_samples": int(len(a)),
        "n_clusters": int(n_cl),
        "n_boot": int(n_boot),
        "observed": obs,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_value": p_val,
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down multiplicity adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def current_rss_mb() -> float:
    """Read current process RSS in MiB from /proc/self/status (Linux) or getrusage fallback."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
