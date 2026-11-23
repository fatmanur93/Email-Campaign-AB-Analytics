"""Statistics for analysing a randomised campaign (A/B/n test)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def srm_check(counts: pd.Series, expected_ratio: list[float] | None = None) -> dict:
    """Sample ratio mismatch: are the group sizes what the design intended?

    A low p-value means the randomisation may be broken, so results should
    not be trusted until that is explained.
    """
    observed = counts.to_numpy(dtype=float)
    if expected_ratio is None:
        expected_ratio = [1 / len(observed)] * len(observed)
    expected = np.array(expected_ratio) * observed.sum()
    chi2, p = stats.chisquare(observed, expected)
    return {"chi2": chi2, "p_value": p, "ok": p > 0.01}


def balance_table(df: pd.DataFrame, group_col: str, covariates: list[str]) -> pd.DataFrame:
    """Mean of each pre-campaign covariate by group (should look alike)."""
    return df.groupby(group_col, observed=True)[covariates].mean().T


def proportion_test(x_t: int, n_t: int, x_c: int, n_c: int, alpha: float = 0.05) -> dict:
    """Two-proportion z-test of treatment vs control, with a CI for the difference."""
    p_t, p_c = x_t / n_t, x_c / n_c
    diff = p_t - p_c
    p_pool = (x_t + x_c) / (n_t + n_c)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c))
    z = diff / se_pool if se_pool > 0 else np.nan
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    se = np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return {
        "rate_treatment": p_t,
        "rate_control": p_c,
        "abs_lift": diff,
        "rel_lift": diff / p_c if p_c > 0 else np.nan,
        "ci_low": diff - z_crit * se,
        "ci_high": diff + z_crit * se,
        "z": z,
        "p_value": p_value,
    }


def mean_test(y_t: np.ndarray, y_c: np.ndarray, alpha: float = 0.05) -> dict:
    """Welch t-test for a continuous metric such as spend per customer."""
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    diff = y_t.mean() - y_c.mean()
    t, p_value = stats.ttest_ind(y_t, y_c, equal_var=False)
    se = np.sqrt(y_t.var(ddof=1) / len(y_t) + y_c.var(ddof=1) / len(y_c))
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return {
        "mean_treatment": y_t.mean(),
        "mean_control": y_c.mean(),
        "abs_lift": diff,
        "rel_lift": diff / y_c.mean() if y_c.mean() else np.nan,
        "ci_low": diff - z_crit * se,
        "ci_high": diff + z_crit * se,
        "t": t,
        "p_value": p_value,
    }


def bootstrap_diff(y_t, y_c, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> tuple:
    """Bootstrap CI for a difference in means (robust to skewed spend data)."""
    rng = np.random.default_rng(seed)
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = (
            rng.choice(y_t, len(y_t), replace=True).mean()
            - rng.choice(y_c, len(y_c), replace=True).mean()
        )
    return tuple(np.quantile(diffs, [alpha / 2, 1 - alpha / 2]))


def compare_groups(
    df: pd.DataFrame,
    group_col: str,
    control: str,
    treatments: list[str],
    metric: str,
    binary: bool,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Test every treatment against control, with a Bonferroni-adjusted p-value."""
    rows = []
    ctrl = df[df[group_col] == control][metric]
    for t in treatments:
        trt = df[df[group_col] == t][metric]
        if binary:
            r = proportion_test(int(trt.sum()), len(trt), int(ctrl.sum()), len(ctrl), alpha)
        else:
            r = mean_test(trt, ctrl, alpha)
        r.update({"treatment": t, "metric": metric, "n_treatment": len(trt), "n_control": len(ctrl)})
        rows.append(r)
    out = pd.DataFrame(rows)
    out["p_adjusted"] = np.minimum(out["p_value"] * len(treatments), 1.0)
    out["significant"] = out["p_adjusted"] < alpha
    return out


def lift_by_segment(
    df: pd.DataFrame,
    group_col: str,
    control: str,
    treatment: str,
    metric: str,
    by: str,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Treatment-vs-control lift inside each level of a customer attribute."""
    rows = []
    for level, sub in df.groupby(by, observed=True):
        trt = sub[sub[group_col] == treatment][metric]
        ctrl = sub[sub[group_col] == control][metric]
        if len(trt) < 30 or len(ctrl) < 30:
            continue
        r = proportion_test(int(trt.sum()), len(trt), int(ctrl.sum()), len(ctrl), alpha)
        r.update({by: level, "n": len(trt) + len(ctrl)})
        rows.append(r)
    return pd.DataFrame(rows)


def sample_size_per_group(
    baseline: float, mde_abs: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Customers needed per group to detect an absolute lift of ``mde_abs``."""
    p1, p2 = baseline, baseline + mde_abs
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    n = (
        z_a * np.sqrt(2 * p_bar * (1 - p_bar))
        + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2 / mde_abs**2
    return int(np.ceil(n))


def minimum_detectable_effect(
    baseline: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest absolute lift a test of this size can reliably detect."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    return float((z_a + z_b) * np.sqrt(2 * baseline * (1 - baseline) / n_per_group))
