import numpy as np

from src import abtest


def test_proportion_test_detects_clear_difference():
    r = abtest.proportion_test(x_t=200, n_t=1000, x_c=100, n_c=1000)
    assert abs(r["abs_lift"] - 0.10) < 1e-9
    assert r["p_value"] < 0.001
    assert r["ci_low"] > 0


def test_proportion_test_no_difference():
    r = abtest.proportion_test(x_t=100, n_t=1000, x_c=100, n_c=1000)
    assert r["abs_lift"] == 0
    assert r["p_value"] > 0.99


def test_sample_size_matches_mde():
    n = abtest.sample_size_per_group(baseline=0.10, mde_abs=0.02)
    mde = abtest.minimum_detectable_effect(baseline=0.10, n_per_group=n)
    assert abs(mde - 0.02) < 0.002


def test_srm_flags_unbalanced_groups():
    import pandas as pd

    assert abtest.srm_check(pd.Series([1000, 1000, 1000]))["ok"]
    assert not abtest.srm_check(pd.Series([1000, 1000, 1300]))["ok"]


def test_bootstrap_contains_true_difference():
    rng = np.random.default_rng(1)
    t = rng.normal(5, 1, 2000)
    c = rng.normal(4, 1, 2000)
    lo, hi = abtest.bootstrap_diff(t, c, n_boot=500)
    assert lo < 1 < hi
