"""
Statistical rigor utilities that v1 lacked: bootstrap confidence intervals and
a paired bootstrap significance test for comparing two configurations on the
same questions.
"""

from typing import List, Tuple, Dict
import numpy as np


def bootstrap_ci(values: List[float], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 42) -> Dict[str, float]:
    """Percentile bootstrap CI for the mean of `values`."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    rng = np.random.default_rng(seed)
    n = arr.size
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        means[b] = arr[idx].mean()
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return {"mean": float(arr.mean()), "lo": lo, "hi": hi, "n": int(n)}


def paired_bootstrap_test(a: List[float], b: List[float], n_boot: int = 5000,
                          seed: int = 42) -> Dict[str, float]:
    """
    Paired bootstrap test that mean(a) > mean(b) on the SAME items (a[i], b[i]
    are scores for the same question). Returns the observed mean difference and
    a two-sided p-value.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, "paired test needs aligned arrays"
    diff = a - b
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    n = diff.size
    # center under H0: mean diff == 0
    centered = diff - diff.mean()
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[i] = centered[idx].mean()
    p_two = float((np.abs(boot) >= abs(obs)).mean())
    return {"mean_diff": obs, "p_value": p_two, "n": int(n)}
