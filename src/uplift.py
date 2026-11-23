"""Uplift modelling: who should we e-mail?

A conversion model predicts who will buy. An uplift model predicts who will
buy *because* they got the e-mail. We use a T-learner: one model trained on
treated customers, one on control customers; the predicted uplift is the
difference between their predictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL = ["zip_code", "channel"]
FEATURES = NUMERIC + CATEGORICAL


def _model(seed: int) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    clf = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=4, random_state=seed
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def fit_t_learner(df: pd.DataFrame, target: str, treatment_flag: str = "treated", seed: int = 42):
    """Fit separate outcome models for treated and control customers."""
    m_t = _model(seed).fit(df.loc[df[treatment_flag] == 1, FEATURES], df.loc[df[treatment_flag] == 1, target])
    m_c = _model(seed).fit(df.loc[df[treatment_flag] == 0, FEATURES], df.loc[df[treatment_flag] == 0, target])
    return m_t, m_c


def predict_uplift(models, df: pd.DataFrame) -> np.ndarray:
    m_t, m_c = models
    return m_t.predict_proba(df[FEATURES])[:, 1] - m_c.predict_proba(df[FEATURES])[:, 1]


def split(df: pd.DataFrame, target: str, treatment_flag: str = "treated", seed: int = 42):
    """Train/test split stratified on treatment and outcome together."""
    strat = df[treatment_flag].astype(str) + "_" + df[target].astype(str)
    return train_test_split(df, test_size=0.3, random_state=seed, stratify=strat)


def uplift_by_decile(df: pd.DataFrame, uplift: np.ndarray, target: str, treatment_flag: str = "treated") -> pd.DataFrame:
    """Observed lift inside each decile of predicted uplift (decile 1 = highest)."""
    d = df[[target, treatment_flag]].copy()
    d["uplift"] = uplift
    d["decile"] = pd.qcut(d["uplift"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    g = d.groupby("decile", observed=True)
    out = pd.DataFrame(
        {
            "predicted_uplift": g["uplift"].mean(),
            "rate_treated": g.apply(lambda x: x.loc[x[treatment_flag] == 1, target].mean()),
            "rate_control": g.apply(lambda x: x.loc[x[treatment_flag] == 0, target].mean()),
            "n": g.size(),
        }
    )
    out["observed_uplift"] = out["rate_treated"] - out["rate_control"]
    return out.reset_index()


def qini_curve(df: pd.DataFrame, uplift: np.ndarray, target: str, treatment_flag: str = "treated", points: int = 50):
    """Cumulative incremental conversions as we target more customers.

    Returns the share of customers targeted, the incremental conversions for
    the model's ranking, and the straight line for random targeting.
    """
    d = df[[target, treatment_flag]].copy()
    d["uplift"] = uplift
    d = d.sort_values("uplift", ascending=False).reset_index(drop=True)
    y, t = d[target].to_numpy(), d[treatment_flag].to_numpy()
    cum_t = np.cumsum(t)
    cum_c = np.cumsum(1 - t)
    cum_y_t = np.cumsum(y * t)
    cum_y_c = np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        qini = cum_y_t - np.where(cum_c > 0, cum_y_c * cum_t / cum_c, 0)
    idx = np.linspace(0, len(d) - 1, points).astype(int)
    share = (idx + 1) / len(d)
    random_line = share * qini[-1]
    return pd.DataFrame({"share_targeted": share, "model": qini[idx], "random": random_line})


def qini_coefficient(curve: pd.DataFrame) -> float:
    """Area between the model curve and random targeting (higher is better)."""
    x = curve["share_targeted"].to_numpy()
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(curve["model"] - curve["random"], x))
