"""Customer segmentation with K-means on pre-campaign behaviour."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEG_FEATURES = ["recency", "history", "mens", "womens", "newbie", "is_web", "is_phone"]


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    X = df.copy()
    X["history"] = np.log1p(X["history"])
    X["is_web"] = (X["channel"] == "Web").astype(int)
    X["is_phone"] = (X["channel"] == "Phone").astype(int)
    return X[SEG_FEATURES]


def choose_k(df: pd.DataFrame, ks=range(2, 8), sample: int = 8000, seed: int = 42) -> pd.DataFrame:
    """Inertia (elbow) and silhouette score for a range of cluster counts."""
    X = StandardScaler().fit_transform(_prepare(df))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(sample, len(X)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X[idx], km.labels_[idx])})
    return pd.DataFrame(rows)


def fit_segments(df: pd.DataFrame, k: int = 4, seed: int = 42) -> pd.Series:
    """Return a cluster label for every customer."""
    X = StandardScaler().fit_transform(_prepare(df))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    return pd.Series(km.labels_, index=df.index, name="cluster")


def profile(df: pd.DataFrame, cluster: pd.Series) -> pd.DataFrame:
    """Average behaviour of each cluster, to give it a business name."""
    d = df.assign(cluster=cluster)
    prof = d.groupby("cluster").agg(
        customers=("recency", "size"),
        recency_months=("recency", "mean"),
        history_usd=("history", "mean"),
        bought_mens=("mens", "mean"),
        bought_womens=("womens", "mean"),
        new_customer=("newbie", "mean"),
        web_share=("channel", lambda s: (s == "Web").mean()),
        conversion=("conversion", "mean"),
    )
    return prof.round(3)
