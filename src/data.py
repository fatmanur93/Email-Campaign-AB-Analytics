"""Load and clean the Hillstrom MineThatData e-mail campaign dataset.

The dataset (64,000 customers) comes from Kevin Hillstrom's 2008 MineThatData
E-Mail Analytics and Data Mining Challenge. Customers who bought in the last
12 months were randomly assigned to one of three groups:

* "Mens E-Mail"   - received an e-mail featuring men's merchandise
* "Womens E-Mail" - received an e-mail featuring women's merchandise
* "No E-Mail"     - control group, received nothing

Outcomes were tracked for the two weeks after the campaign:
``visit`` (visited the website), ``conversion`` (made a purchase) and
``spend`` (dollars spent).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "hillstrom.csv"

CONTROL = "No E-Mail"
TREATMENTS = ["Mens E-Mail", "Womens E-Mail"]
GROUP_ORDER = [CONTROL, *TREATMENTS]
OUTCOMES = ["visit", "conversion", "spend"]


def load_raw(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Read the CSV from disk, or download it the first time."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(DATA_URL)
        df.to_csv(path, index=False)
        return df
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Tidy column values and add analysis-friendly features."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    # The original file spells "Suburban" as "Surburban".
    df["zip_code"] = df["zip_code"].replace({"Surburban": "Suburban"})

    df["segment"] = pd.Categorical(df["segment"], categories=GROUP_ORDER, ordered=True)
    df["treated"] = (df["segment"] != CONTROL).astype(int)
    df["newbie"] = df["newbie"].astype(int)

    # Which product line the customer bought from in the last year.
    df["bought_line"] = (
        df["mens"].map({1: "Mens", 0: ""}) + df["womens"].map({1: "Womens", 0: ""})
    ).replace({"MensWomens": "Both", "": "Neither"})

    # Recency bands (months since last purchase).
    df["recency_band"] = pd.cut(
        df["recency"], bins=[0, 3, 6, 9, 12], labels=["1-3m", "4-6m", "7-9m", "10-12m"]
    )
    # Short label for the spend-history bucket, e.g. "1) $0 - $100" -> "$0 - $100".
    df["history_band"] = df["history_segment"].str.replace(r"^\d\)\s*", "", regex=True)
    return df


def load(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Load and clean in one step."""
    return clean(load_raw(path))
