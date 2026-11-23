"""E-mail Campaign A/B Test & Uplift Explorer (Streamlit app).

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import abtest, data, segmentation, uplift  # noqa: E402

st.set_page_config(page_title="E-mail Campaign A/B Explorer", page_icon="📧", layout="wide")

COLORS = {"No E-Mail": "#8a94a6", "Mens E-Mail": "#2563eb", "Womens E-Mail": "#d9467a"}
METRIC_LABELS = {"visit": "Visit rate", "conversion": "Conversion rate", "spend": "Spend per customer ($)"}


@st.cache_data(show_spinner="Loading campaign data…")
def get_data() -> pd.DataFrame:
    return data.load()


@st.cache_resource(show_spinner="Training uplift model…")
def get_uplift(treatment: str, target: str):
    df = get_data()
    d = df[df["segment"].isin([data.CONTROL, treatment])].copy()
    train, test = uplift.split(d, target)
    models = uplift.fit_t_learner(train, target)
    scores = uplift.predict_uplift(models, test)
    return test, scores


@st.cache_data(show_spinner="Clustering customers…")
def get_clusters(frame: pd.DataFrame, k: int) -> pd.Series:
    return segmentation.fit_segments(frame, k)


df_all = get_data()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("📧 Campaign explorer")
st.sidebar.caption("Hillstrom MineThatData e-mail test · 64,000 customers · 2-week outcomes")

channel = st.sidebar.multiselect("Purchase channel", sorted(df_all["channel"].unique()), default=sorted(df_all["channel"].unique()))
zip_code = st.sidebar.multiselect("Area", sorted(df_all["zip_code"].unique()), default=sorted(df_all["zip_code"].unique()))
newbie = st.sidebar.radio("Customer type", ["All", "New (last 12m)", "Existing"], index=0)
recency = st.sidebar.slider("Months since last purchase", 1, 12, (1, 12))

df = df_all[
    df_all["channel"].isin(channel)
    & df_all["zip_code"].isin(zip_code)
    & df_all["recency"].between(*recency)
]
if newbie != "All":
    df = df[df["newbie"] == (1 if newbie.startswith("New") else 0)]

st.sidebar.markdown(f"**{len(df):,}** customers in view")
if len(df) < 1000:
    st.sidebar.warning("Small sample: results will be noisy.")

# ---------------------------------------------------------------- header
st.title("E-mail Campaign A/B Test & Uplift Explorer")
st.markdown(
    "Customers were **randomly** split into three groups: a men's merchandise e-mail, "
    "a women's merchandise e-mail, and **no e-mail** (control). Because the split is random, "
    "the difference between each e-mail group and control is the **incremental** effect of the e-mail."
)

tabs = st.tabs(["Overview", "A/B results", "Segment lift", "Uplift targeting", "Customer segments", "Test planner"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    summary = (
        df.groupby("segment", observed=True)
        .agg(customers=("visit", "size"), visit=("visit", "mean"), conversion=("conversion", "mean"), spend=("spend", "mean"))
        .reindex(data.GROUP_ORDER)
    )
    cols = st.columns(3)
    for col, grp in zip(cols, data.GROUP_ORDER):
        row = summary.loc[grp]
        col.subheader(grp)
        col.metric("Visit rate", f"{row.visit:.1%}")
        col.metric("Conversion rate", f"{row.conversion:.2%}")
        col.metric("Spend per customer", f"${row.spend:.2f}")
        col.caption(f"{int(row.customers):,} customers")

    st.markdown("#### Is the test healthy?")
    c1, c2 = st.columns(2)
    srm = abtest.srm_check(df["segment"].value_counts().reindex(data.GROUP_ORDER))
    c1.markdown(
        f"**Sample ratio check:** χ² = {srm['chi2']:.2f}, p = {srm['p_value']:.3f} — "
        + ("✅ group sizes match the 1:1:1 design." if srm["ok"] else "⚠️ group sizes differ from the design; check the randomisation.")
    )
    bal = abtest.balance_table(df, "segment", ["recency", "history", "mens", "womens", "newbie"]).round(3)
    c2.markdown("**Covariate balance** (pre-campaign averages should look alike):")
    c2.dataframe(bal, use_container_width=True)

# ---------------------------------------------------------------- A/B results
with tabs[1]:
    metric = st.radio("Metric", list(METRIC_LABELS), format_func=METRIC_LABELS.get, horizontal=True)
    binary = metric != "spend"
    res = abtest.compare_groups(df, "segment", data.CONTROL, data.TREATMENTS, metric, binary)

    fig = go.Figure()
    for _, r in res.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[r["abs_lift"]],
                y=[r["treatment"]],
                mode="markers",
                marker=dict(size=14, color=COLORS[r["treatment"]]),
                error_x=dict(type="data", symmetric=False, array=[r["ci_high"] - r["abs_lift"]], arrayminus=[r["abs_lift"] - r["ci_low"]]),
                name=r["treatment"],
            )
        )
    fig.add_vline(x=0, line_dash="dash", line_color="#888")
    fig.update_layout(
        title=f"Lift vs control in {METRIC_LABELS[metric].lower()} (95% CI)",
        xaxis_title="Absolute lift" + (" ($)" if not binary else ""),
        xaxis_tickformat=".2%" if binary else "$.2f",
        showlegend=False,
        height=320,
    )
    st.plotly_chart(fig, use_container_width=True)

    show = res[["treatment", "abs_lift", "rel_lift", "ci_low", "ci_high", "p_value", "p_adjusted", "significant"]].copy()
    st.dataframe(
        show.style.format(
            {
                "abs_lift": "{:.4f}",
                "rel_lift": "{:.1%}",
                "ci_low": "{:.4f}",
                "ci_high": "{:.4f}",
                "p_value": "{:.2e}",
                "p_adjusted": "{:.2e}",
            }
        ),
        use_container_width=True,
    )
    st.caption("p-values use a two-proportion z-test (rates) or Welch's t-test (spend); adjusted with Bonferroni for two comparisons.")

    st.markdown("#### What does this mean per 10,000 e-mails?")
    inc = []
    for t in data.TREATMENTS:
        r = abtest.compare_groups(df, "segment", data.CONTROL, [t], "visit", True).iloc[0]
        c = abtest.compare_groups(df, "segment", data.CONTROL, [t], "conversion", True).iloc[0]
        s = abtest.compare_groups(df, "segment", data.CONTROL, [t], "spend", False).iloc[0]
        inc.append(
            {
                "E-mail": t,
                "Extra visits": round(r["abs_lift"] * 10_000),
                "Extra purchases": round(c["abs_lift"] * 10_000),
                "Extra revenue ($)": round(s["abs_lift"] * 10_000),
            }
        )
    st.dataframe(pd.DataFrame(inc), use_container_width=True, hide_index=True)

    if metric == "spend":
        st.markdown("#### Robustness check: bootstrap CI for spend")
        for t in data.TREATMENTS:
            lo, hi = abtest.bootstrap_diff(df.loc[df["segment"] == t, "spend"], df.loc[df["segment"] == data.CONTROL, "spend"], n_boot=500)
            st.write(f"**{t}**: extra spend per customer between **${lo:.2f}** and **${hi:.2f}** (95% bootstrap CI)")

# ---------------------------------------------------------------- segment lift
with tabs[2]:
    c1, c2, c3 = st.columns(3)
    t_choice = c1.selectbox("E-mail", data.TREATMENTS, key="seg_t")
    m_choice = c2.selectbox("Outcome", ["visit", "conversion"], format_func=METRIC_LABELS.get, key="seg_m")
    by = c3.selectbox(
        "Split by",
        ["bought_line", "channel", "zip_code", "newbie", "recency_band", "history_band"],
        format_func=lambda s: {
            "bought_line": "Product line bought last year",
            "channel": "Purchase channel",
            "zip_code": "Area",
            "newbie": "New customer (1) vs existing (0)",
            "recency_band": "Months since last purchase",
            "history_band": "Spend in last year",
        }[s],
    )
    seg = abtest.lift_by_segment(df, "segment", data.CONTROL, t_choice, m_choice, by)
    if seg.empty:
        st.info("Not enough customers in this view.")
    else:
        seg[by] = seg[by].astype(str)
        fig = px.bar(seg, x=by, y="abs_lift", color_discrete_sequence=[COLORS[t_choice]], text_auto=".2%")
        fig.update_traces(
            error_y=dict(type="data", symmetric=False, array=seg["ci_high"] - seg["abs_lift"], arrayminus=seg["abs_lift"] - seg["ci_low"])
        )
        fig.update_layout(yaxis_tickformat=".1%", yaxis_title="Lift vs control", xaxis_title="", height=420)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Bars show the extra rate the e-mail produced inside each group, with 95% confidence intervals.")

# ---------------------------------------------------------------- uplift
with tabs[3]:
    st.markdown(
        "An **uplift model** (T-learner, gradient boosting) predicts how much the e-mail changes each "
        "customer's chance to act. Targeting the highest-uplift customers first gets most of the effect "
        "with fewer e-mails."
    )
    c1, c2 = st.columns(2)
    u_t = c1.selectbox("E-mail", data.TREATMENTS, key="up_t")
    u_y = c2.selectbox("Outcome", ["visit", "conversion"], format_func=METRIC_LABELS.get, key="up_y")
    test, scores = get_uplift(u_t, u_y)

    curve = uplift.qini_curve(test, scores, u_y)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["share_targeted"], y=curve["model"], name="Uplift model", line=dict(color=COLORS[u_t], width=3)))
    fig.add_trace(go.Scatter(x=curve["share_targeted"], y=curve["random"], name="Random targeting", line=dict(color="#888", dash="dash")))
    fig.update_layout(
        title=f"Qini curve (test set) · Qini coefficient = {uplift.qini_coefficient(curve):.1f}",
        xaxis_title="Share of customers e-mailed",
        yaxis_title=f"Incremental {u_y}s",
        xaxis_tickformat=".0%",
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

    dec = uplift.uplift_by_decile(test, scores, u_y)
    fig2 = px.bar(dec, x="decile", y="observed_uplift", color_discrete_sequence=[COLORS[u_t]])
    fig2.update_layout(
        title="Observed lift by predicted-uplift decile (1 = highest)",
        yaxis_tickformat=".1%",
        xaxis_title="Decile",
        yaxis_title="Observed lift",
        height=360,
    )
    st.plotly_chart(fig2, use_container_width=True)

    share = st.slider("If we only e-mail the top X% by predicted uplift…", 10, 100, 50, 10)
    pos = int(np.argmin(np.abs(curve["share_targeted"] - share / 100)))
    captured = curve["model"].iloc[pos] / curve["model"].iloc[-1] if curve["model"].iloc[-1] else np.nan
    st.metric(f"Share of the total incremental {u_y}s captured", f"{captured:.0%}", help="From the Qini curve on the held-out test set")

# ---------------------------------------------------------------- clusters
with tabs[4]:
    st.markdown("K-means clustering on pre-campaign behaviour, to describe *who* the customers are.")
    k = st.slider("Number of segments", 2, 6, 4)
    clusters = get_clusters(df, k)
    prof = segmentation.profile(df, clusters)
    st.dataframe(prof, use_container_width=True)

    rows = []
    for cl in sorted(clusters.unique()):
        sub = df[clusters == cl]
        for t in data.TREATMENTS:
            r = abtest.compare_groups(sub, "segment", data.CONTROL, [t], "visit", True).iloc[0]
            rows.append({"cluster": f"Segment {cl}", "e-mail": t, "visit lift": r["abs_lift"]})
    fig = px.bar(pd.DataFrame(rows), x="cluster", y="visit lift", color="e-mail", barmode="group", color_discrete_map=COLORS)
    fig.update_layout(yaxis_tickformat=".1%", title="Visit lift by customer segment", height=380)
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- planner
with tabs[5]:
    st.markdown("Plan the next test: how many customers do we need?")
    c1, c2, c3, c4 = st.columns(4)
    base = c1.number_input("Baseline rate (%)", 0.1, 50.0, float(round(df.loc[df["segment"] == data.CONTROL, "conversion"].mean() * 100, 2)), 0.1) / 100
    mde = c2.number_input("Lift to detect (percentage points)", 0.05, 20.0, 0.30, 0.05) / 100
    alpha = c3.selectbox("Significance level", [0.01, 0.05, 0.10], index=1)
    power = c4.selectbox("Power", [0.7, 0.8, 0.9], index=1)
    n = abtest.sample_size_per_group(base, mde, alpha, power)
    st.metric("Customers needed per group", f"{n:,}")
    st.caption("Two-sided two-proportion test. Smaller lifts or lower baselines need much bigger samples.")

st.divider()
st.caption("Data: Kevin Hillstrom, MineThatData E-Mail Analytics and Data Mining Challenge (2008). Built with pandas, SciPy, scikit-learn, Plotly and Streamlit.")
