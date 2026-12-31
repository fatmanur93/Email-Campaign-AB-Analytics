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
from plotly.subplots import make_subplots
from scipy import stats
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import abtest, data, segmentation, uplift  # noqa: E402

st.set_page_config(page_title="E-mail Campaign A/B Explorer", page_icon="📧", layout="wide")

def render_html(markup: str) -> None:
    """Render raw HTML/SVG. Lines are stripped so Markdown never treats them as code."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines() if line.strip()), unsafe_allow_html=True)


px.defaults.template = "plotly_white"
px.defaults.height = 380

render_html(
    """
    <style>
    .block-container {padding-top: 4rem; max-width: 1250px;}
    .hero {display: grid; grid-template-columns: 1.6fr 1fr; gap: 18px; align-items: center;
           background: linear-gradient(120deg, #1b2559 0%, #23407e 45%, #12b5a5 130%);
           color: white; padding: 26px 32px; border-radius: 22px; margin-bottom: 18px;
           box-shadow: 0 12px 30px rgba(27, 37, 89, 0.25);}
    .hero h1 {color: white; font-size: 2.15rem; line-height: 1.15; margin: 0 0 10px 0;}
    .hero p {color: #dbe7ff; font-size: 1.02rem; margin: 0;}
    .hero .tag {display: inline-block; background: rgba(255, 200, 87, 0.95); color: #1b2559;
                font-weight: 700; font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase;
                padding: 4px 10px; border-radius: 999px; margin-bottom: 12px;}
    .hero svg {width: 100%; height: auto; max-height: 210px;}
    .kpi-row {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin: 4px 0 22px 0;}
    .kpi {background: white; border-radius: 16px; padding: 16px 18px; border: 1px solid #e6e9f2;
          box-shadow: 0 4px 14px rgba(27, 37, 89, 0.06); border-top: 4px solid #12b5a5;}
    .kpi:nth-child(2) {border-top-color: #ff6b6b;}
    .kpi:nth-child(3) {border-top-color: #ffc857;}
    .kpi:nth-child(4) {border-top-color: #1b2559;}
    .kpi .label {font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.07em; color: #5b6478;}
    .kpi .value {font-size: 1.75rem; font-weight: 800; color: #1b2559; margin-top: 4px;}
    .kpi .note {font-size: 0.82rem; color: #5b6478; margin-top: 2px;}
    .groups {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 6px 0 18px 0;}
    .group-card {background: white; border: 1px solid #e6e9f2; border-radius: 16px; padding: 16px; text-align: center;
                 box-shadow: 0 4px 14px rgba(27, 37, 89, 0.05);}
    .group-card svg {height: 64px; width: auto;}
    .group-card .name {font-weight: 700; color: #1b2559; margin-top: 6px;}
    .group-card .desc {font-size: 0.85rem; color: #5b6478;}
    [data-testid="stMetric"] {background: white; border-radius: 14px; padding: 12px 14px; border: 1px solid #e6e9f2;}
    .stTabs [data-baseweb="tab-list"] {gap: 6px;}
    .stTabs [data-baseweb="tab"] {border-radius: 10px 10px 0 0; padding: 8px 16px; font-weight: 600;}
    @media (max-width: 900px) {.hero {grid-template-columns: 1fr;} .kpi-row {grid-template-columns: repeat(2, minmax(0, 1fr));}}
    .poster {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 8px 0 18px 0;}
    .poster .card {border-radius: 18px; padding: 20px; color: white; box-shadow: 0 8px 22px rgba(27, 37, 89, 0.15);}
    .poster .card .big {font-size: 2.3rem; font-weight: 800; line-height: 1.1;}
    .poster .card .small {font-size: 0.9rem; opacity: 0.92; margin-top: 6px;}
    .poster .card .label {font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.85;}
    .insight {background: white; border: 1px solid #e6e9f2; border-left: 6px solid #12b5a5; border-radius: 14px;
              padding: 14px 18px; margin-bottom: 10px; color: #1b2559;}
    .insight.coral {border-left-color: #ff6b6b;}
    .insight.sun {border-left-color: #ffc857;}
    .insight.navy {border-left-color: #1b2559;}
    .insight b {color: #1b2559;}
    .reco {background: linear-gradient(120deg, #fff7e0, #ffffff); border: 1px solid #ffe2a3; border-radius: 16px;
           padding: 16px 20px; color: #1b2559;}
    .areas {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px;}
    .area {background: white; border: 1px solid #e6e9f2; border-radius: 16px; padding: 14px; text-align: center;}
    .area svg {height: 70px; width: auto;}
    .area .v {font-size: 1.6rem; font-weight: 800; color: #12b5a5;}
    .area .n {font-weight: 700; color: #1b2559;}
    @media (max-width: 900px) {.poster, .areas {grid-template-columns: 1fr;}}
    </style>
    """
)

NAVY, TEAL, CORAL, SLATE, SUN = "#1b2559", "#12b5a5", "#ff6b6b", "#94a3b8", "#ffc857"
COLORS = {"No E-Mail": SLATE, "Mens E-Mail": TEAL, "Womens E-Mail": CORAL}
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

# ---------------------------------------------------------------- illustrations
HERO_SVG = """
<svg viewBox="0 0 320 210" xmlns="http://www.w3.org/2000/svg">
<rect x="18" y="40" width="190" height="128" rx="14" fill="#ffffff"/>
<path d="M18 54 L113 120 L208 54" fill="none" stroke="#1b2559" stroke-width="6" stroke-linejoin="round"/>
<path d="M18 160 L88 104 M208 160 L138 104" stroke="#d6dbea" stroke-width="5"/>
<circle cx="206" cy="44" r="22" fill="#ff6b6b"/>
<text x="206" y="51" text-anchor="middle" font-size="20" font-weight="700" fill="#ffffff" font-family="sans-serif">A/B</text>
<rect x="228" y="130" width="20" height="50" rx="5" fill="#94a3b8"/>
<rect x="256" y="96" width="20" height="84" rx="5" fill="#ff6b6b"/>
<rect x="284" y="64" width="20" height="116" rx="5" fill="#12b5a5"/>
<path d="M226 110 L262 82 L280 92 L312 52" fill="none" stroke="#ffc857" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M300 50 L314 50 L314 64" fill="none" stroke="#ffc857" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
<line x1="222" y1="184" x2="312" y2="184" stroke="#ffffff" stroke-opacity="0.6" stroke-width="3"/>
</svg>
"""


def envelope_svg(color: str, label: str, crossed: bool = False) -> str:
    cross = (
        '<line x1="10" y1="8" x2="90" y2="64" stroke="#ff6b6b" stroke-width="6" stroke-linecap="round"/>'
        if crossed else ""
    )
    return f"""
    <svg viewBox="0 0 100 72" xmlns="http://www.w3.org/2000/svg">
    <rect x="6" y="10" width="88" height="54" rx="8" fill="{color}"/>
    <path d="M6 16 L50 44 L94 16" fill="none" stroke="#ffffff" stroke-width="4" stroke-linejoin="round"/>
    <text x="50" y="60" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff" font-family="sans-serif">{label}</text>
    {cross}
    </svg>
    """



AREA_SVG = {
    "Urban": """<svg viewBox="0 0 120 70" xmlns="http://www.w3.org/2000/svg">
<rect x="8" y="22" width="22" height="44" rx="2" fill="#1b2559"/><rect x="34" y="8" width="26" height="58" rx="2" fill="#12b5a5"/>
<rect x="64" y="28" width="20" height="38" rx="2" fill="#94a3b8"/><rect x="88" y="16" width="24" height="50" rx="2" fill="#ff6b6b"/>
<rect x="40" y="16" width="5" height="5" fill="#ffffff"/><rect x="49" y="16" width="5" height="5" fill="#ffffff"/>
<rect x="40" y="28" width="5" height="5" fill="#ffffff"/><rect x="49" y="28" width="5" height="5" fill="#ffffff"/>
<rect x="94" y="24" width="5" height="5" fill="#ffffff"/><rect x="102" y="24" width="5" height="5" fill="#ffffff"/>
<line x1="2" y1="67" x2="118" y2="67" stroke="#1b2559" stroke-width="3"/></svg>""",
    "Suburban": """<svg viewBox="0 0 120 70" xmlns="http://www.w3.org/2000/svg">
<path d="M10 40 L30 22 L50 40 Z" fill="#ff6b6b"/><rect x="14" y="40" width="32" height="26" fill="#1b2559"/>
<path d="M66 36 L88 16 L110 36 Z" fill="#12b5a5"/><rect x="70" y="36" width="36" height="30" fill="#94a3b8"/>
<rect x="26" y="50" width="8" height="16" fill="#ffc857"/><rect x="84" y="50" width="8" height="16" fill="#ffc857"/>
<line x1="2" y1="67" x2="118" y2="67" stroke="#1b2559" stroke-width="3"/></svg>""",
    "Rural": """<svg viewBox="0 0 120 70" xmlns="http://www.w3.org/2000/svg">
<circle cx="96" cy="18" r="10" fill="#ffc857"/><path d="M0 60 Q30 36 60 56 T120 50 L120 70 L0 70 Z" fill="#12b5a5"/>
<rect x="22" y="40" width="5" height="16" fill="#1b2559"/><circle cx="24.5" cy="36" r="10" fill="#1b2559"/>
<path d="M58 44 L72 32 L86 44 Z" fill="#ff6b6b"/><rect x="61" y="44" width="22" height="14" fill="#94a3b8"/></svg>""",
}

# ---------------------------------------------------------------- header
render_html(
    f"""
    <div class="hero">
    <div>
    <span class="tag">Marketing analytics case study</span>
    <h1>Did the e-mail campaign really work?</h1>
    <p>64,000 customers were <b>randomly</b> split into a men's e-mail, a women's e-mail and a <b>no e-mail</b> control group.
    Because the split is random, the gap between each e-mail group and control is the <b>incremental</b> effect of the e-mail.</p>
    </div>
    <div>{HERO_SVG}</div>
    </div>
    """
)

_heads = []
for _t in data.TREATMENTS:
    _v = abtest.compare_groups(df, "segment", data.CONTROL, [_t], "visit", True).iloc[0]
    _s = abtest.compare_groups(df, "segment", data.CONTROL, [_t], "spend", False).iloc[0]
    _heads.append((_t, _v, _s))
_best = max(_heads, key=lambda h: h[1]["abs_lift"])
render_html(
    f"""
    <div class="kpi-row">
      <div class="kpi"><div class="label">Customers in view</div><div class="value">{len(df):,}</div>
        <div class="note">randomised into 3 groups</div></div>
      <div class="kpi"><div class="label">Best e-mail</div><div class="value">{_best[0].replace(" E-Mail", "")}</div>
        <div class="note">highest visit lift</div></div>
      <div class="kpi"><div class="label">Extra visits / 10k e-mails</div><div class="value">+{_best[1]["abs_lift"] * 10_000:,.0f}</div>
        <div class="note">{_best[1]["rel_lift"]:+.0%} vs no e-mail</div></div>
      <div class="kpi"><div class="label">Extra revenue / 10k e-mails</div><div class="value">${_best[2]["abs_lift"] * 10_000:,.0f}</div>
        <div class="note">95% CI ${_best[2]["ci_low"] * 10_000:,.0f} to ${_best[2]["ci_high"] * 10_000:,.0f}</div></div>
    </div>
    """
)

tabs = st.tabs(["📌 Executive summary", "📊 Overview", "🧪 A/B results", "🔍 Segment lift", "🎯 Uplift targeting", "👥 Customer segments", "📐 Test planner"])

# ---------------------------------------------------------------- executive summary
with tabs[0]:
    lifts = {}
    for t in data.TREATMENTS:
        lifts[t] = {
            m: abtest.compare_groups(df, "segment", data.CONTROL, [t], m, m != "spend").iloc[0]
            for m in data.OUTCOMES
        }
    winner = max(data.TREATMENTS, key=lambda t: lifts[t]["spend"]["abs_lift"])
    other = [t for t in data.TREATMENTS if t != winner][0]
    w = lifts[winner]

    st.markdown("### Results at a glance")
    render_html(
        f"""
        <div class="poster">
        <div class="card" style="background: linear-gradient(135deg, {COLORS[winner]}, #1b2559);">
        <div class="label">Winning campaign</div><div class="big">{winner}</div>
        <div class="small">Highest extra revenue per e-mail sent</div></div>
        <div class="card" style="background: linear-gradient(135deg, #1b2559, #23407e);">
        <div class="label">Site visits</div><div class="big">{w["visit"]["rel_lift"]:+.0%}</div>
        <div class="small">{w["visit"]["rate_control"]:.1%} → {w["visit"]["rate_treatment"]:.1%} vs no e-mail</div></div>
        <div class="card" style="background: linear-gradient(135deg, #ffb020, #ff6b6b);">
        <div class="label">Purchases</div><div class="big">{w["conversion"]["rel_lift"]:+.0%}</div>
        <div class="small">{w["conversion"]["rate_control"]:.2%} → {w["conversion"]["rate_treatment"]:.2%} vs no e-mail</div></div>
        </div>
        """
    )

    g1, g2, g3 = st.columns(3)
    for col, metric, title, fmt in [
        (g1, "visit", "Visit lift (pp)", 100),
        (g2, "conversion", "Purchase lift (pp)", 100),
        (g3, "spend", "Extra $ per customer", 1),
    ]:
        fig = go.Figure()
        for i, t in enumerate(data.TREATMENTS):
            fig.add_trace(go.Indicator(
                mode="number+gauge",
                value=float(lifts[t][metric]["abs_lift"] * fmt),
                number={"suffix": " pp" if fmt == 100 else "", "prefix": "$" if fmt == 1 else "", "valueformat": ".2f", "font": {"size": 15, "color": COLORS[t]}},
                title={"text": t.replace(" E-Mail", ""), "font": {"size": 13}},
                gauge={
                    "shape": "bullet",
                    "axis": {"range": [0, float(max(lifts[x][metric]["ci_high"] for x in data.TREATMENTS) * fmt * 1.15)]},
                    "bar": {"color": COLORS[t]},
                },
                domain={"x": [0.22, 1], "y": [0.6 - i * 0.5, 0.9 - i * 0.5]},
            ))
        fig.update_layout(title=title, height=230, margin=dict(l=10, r=10, t=50, b=10))
        col.plotly_chart(fig, width="stretch")

    st.markdown(f"### Why did the {winner} perform better?")
    st.caption("These points are calculated live from the data in view. The data shows *what* happened; the last point is a hypothesis, not a tested fact.")
    by_line = {t: abtest.lift_by_segment(df, "segment", data.CONTROL, t, "visit", "bought_line").set_index("bought_line")["abs_lift"] for t in data.TREATMENTS}
    lines_txt = ", ".join(
        f"{lvl.lower()} buyers {by_line[winner].get(lvl, np.nan):+.1%} vs {by_line[other].get(lvl, np.nan):+.1%}"
        for lvl in by_line[winner].index
    )
    best_seg = None
    for attr, name in [("channel", "channel"), ("zip_code", "area"), ("newbie", "customer type"), ("recency_band", "recency")]:
        seg = abtest.lift_by_segment(df, "segment", data.CONTROL, winner, "visit", attr)
        if not seg.empty:
            top = seg.sort_values("abs_lift", ascending=False).iloc[0]
            label = {0: "existing customers", 1: "new customers"}.get(top[attr], str(top[attr])) if attr == "newbie" else str(top[attr])
            if best_seg is None or top["abs_lift"] > best_seg[2]:
                best_seg = (name, label, top["abs_lift"])
    if best_seg is None:
        best_seg = ("", "whole customer base", w["visit"]["abs_lift"])
    render_html(
        f"""
        <div class="insight"><b>1. It brought more people to the site.</b> Visit rate rose by
        <b>{w["visit"]["abs_lift"]:.1%}</b> points with the {winner}, against {lifts[other]["visit"]["abs_lift"]:.1%} points with the {other}.</div>
        <div class="insight coral"><b>2. It reached across product lines.</b> Visit lift of the {winner} vs the {other} by what customers bought last year:
        {lines_txt}.</div>
        <div class="insight sun"><b>3. More visits turned into more purchases and revenue.</b> Purchase rate rose by
        <b>{w["conversion"]["abs_lift"]:.2%}</b> points and spend by <b>${w["spend"]["abs_lift"]:.2f}</b> per customer
        (95% CI ${w["spend"]["ci_low"]:.2f} to ${w["spend"]["ci_high"]:.2f}).</div>
        <div class="insight navy"><b>4. Where it works best:</b> the biggest visit lift was in the <b>{best_seg[1]}</b> {best_seg[0]} group
        (<b>{best_seg[2]:+.1%}</b> points).</div>
        <div class="insight"><b>Hypothesis:</b> the {winner} seems to have appealed beyond its core audience, for example because its
        products felt new to customers who usually shop the other range. A follow-up test with different creatives could check this.</div>
        """
    )

    st.markdown("### Where does the e-mail work best?")
    st.caption("The data records area type only (urban, suburban, rural), not exact locations, so we compare those three.")
    area = abtest.lift_by_segment(df, "segment", data.CONTROL, winner, "visit", "zip_code").set_index("zip_code")
    cards = "".join(
        f'<div class="area">{AREA_SVG.get(a, "")}<div class="n">{a}</div>'
        f'<div class="v">{area.loc[a, "abs_lift"]:+.1%}</div><div class="desc">visit lift · {int(area.loc[a, "n"]):,} customers</div></div>'
        for a in ["Urban", "Suburban", "Rural"] if a in area.index
    )
    render_html(f'<div class="areas">{cards}</div>')

    st.markdown("### 🎮 Campaign simulator")
    st.caption("Play with the numbers: what would the next campaign deliver?")
    s1, s2, s3 = st.columns(3)
    sim_t = s1.selectbox("Which e-mail?", data.TREATMENTS, index=data.TREATMENTS.index(winner), key="sim_t")
    sim_n = s2.slider("Customers e-mailed", 10_000, 1_000_000, 100_000, 10_000, format="%d")
    sim_cost = s3.number_input("Cost per e-mail ($)", 0.0, 1.0, 0.01, 0.005, format="%.3f")
    L = lifts[sim_t]
    extra_rev, rev_lo, rev_hi = L["spend"]["abs_lift"] * sim_n, L["spend"]["ci_low"] * sim_n, L["spend"]["ci_high"] * sim_n
    cost = sim_cost * sim_n
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Extra visits", f"{L['visit']['abs_lift'] * sim_n:,.0f}")
    k2.metric("Extra purchases", f"{L['conversion']['abs_lift'] * sim_n:,.0f}")
    k3.metric("Extra revenue", f"${extra_rev:,.0f}", f"95% CI ${rev_lo:,.0f} to ${rev_hi:,.0f}", delta_color="off")
    k4.metric("Return on e-mail cost", f"{(extra_rev - cost) / cost:,.0%}" if cost else "n/a", f"cost ${cost:,.0f}", delta_color="off")
    fig = go.Figure(go.Waterfall(
        x=["Extra revenue", "E-mail cost", "Net gain"],
        measure=["relative", "relative", "total"],
        y=[extra_rev, -cost, 0],
        text=[f"${extra_rev:,.0f}", f"-${cost:,.0f}", f"${extra_rev - cost:,.0f}"],
        increasing={"marker": {"color": TEAL}}, decreasing={"marker": {"color": CORAL}}, totals={"marker": {"color": NAVY}},
    ))
    fig.update_layout(height=340, yaxis_tickprefix="$", title="Campaign value")
    st.plotly_chart(fig, width="stretch")

    render_html(
        f"""
        <div class="reco"><b>📣 Recommendation:</b> send the <b>{winner}</b> as the default campaign, focus first on the
        <b>{best_seg[1]}</b> {best_seg[0]} group, and check the Uplift targeting tab before sending to fewer customers: the model must beat random targeting first.
        Next, test a new subject line or offer with the Test planner to make sure the sample is big enough.</div>
        """
    )

# ---------------------------------------------------------------- overview
with tabs[1]:
    st.markdown("#### How the experiment worked")
    _n = df["segment"].value_counts()
    render_html(
        f"""
        <div class="groups">
        <div class="group-card">{envelope_svg(TEAL, "MEN")}<div class="name">Mens E-Mail</div>
        <div class="desc">{_n.get("Mens E-Mail", 0):,} customers · men's merchandise</div></div>
        <div class="group-card">{envelope_svg(CORAL, "WOMEN")}<div class="name">Womens E-Mail</div>
        <div class="desc">{_n.get("Womens E-Mail", 0):,} customers · women's merchandise</div></div>
        <div class="group-card">{envelope_svg(SLATE, "", crossed=True)}<div class="name">No E-Mail (control)</div>
        <div class="desc">{_n.get("No E-Mail", 0):,} customers · received nothing</div></div>
        </div>
        """
    )
    summary = (
        df.groupby("segment", observed=True)
        .agg(customers=("visit", "size"), visit=("visit", "mean"), conversion=("conversion", "mean"), spend=("spend", "mean"))
        .reindex(data.GROUP_ORDER)
    )
    ctrl_row = summary.loc[data.CONTROL]
    cols = st.columns(3)
    for col, grp in zip(cols, data.GROUP_ORDER):
        row = summary.loc[grp]
        is_ctrl = grp == data.CONTROL
        col.subheader(grp)
        col.metric("Visit rate", f"{row.visit:.1%}", None if is_ctrl else f"{(row.visit - ctrl_row.visit) * 100:+.1f} pp vs control")
        col.metric("Conversion rate", f"{row.conversion:.2%}", None if is_ctrl else f"{(row.conversion - ctrl_row.conversion) * 100:+.2f} pp vs control")
        col.metric("Spend per customer", f"${row.spend:.2f}", None if is_ctrl else f"{row.spend - ctrl_row.spend:+.2f} $ vs control")
        col.caption(f"{int(row.customers):,} customers")

    st.markdown("#### Outcomes by group (95% confidence intervals)")
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Visit rate", "Conversion rate", "Spend per customer ($)"))
    for i, metric in enumerate(["visit", "conversion", "spend"], start=1):
        g = df.groupby("segment", observed=True)[metric]
        mean, se = g.mean().reindex(data.GROUP_ORDER), (g.std() / np.sqrt(g.size())).reindex(data.GROUP_ORDER)
        fig.add_trace(
            go.Bar(
                x=mean.index.astype(str), y=mean.values,
                marker_color=[COLORS[c] for c in mean.index],
                error_y=dict(type="data", array=1.96 * se.values),
                showlegend=False,
            ),
            row=1, col=i,
        )
        fig.update_yaxes(tickformat="$.2f" if metric == "spend" else (".1%" if metric == "visit" else ".2%"), row=1, col=i)
    fig.update_layout(height=380, margin=dict(t=60))
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Campaign funnel per 1,000 customers")
    funnel = []
    for grp in data.GROUP_ORDER:
        sub = df[df["segment"] == grp]
        funnel += [
            {"group": grp, "stage": "Customers", "count": 1000},
            {"group": grp, "stage": "Visited site", "count": sub["visit"].mean() * 1000},
            {"group": grp, "stage": "Purchased", "count": sub["conversion"].mean() * 1000},
        ]
    fig = px.funnel(pd.DataFrame(funnel), x="count", y="stage", color="group", color_discrete_map=COLORS)
    fig.update_traces(texttemplate="%{value:.0f}")
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")
    st.caption("The e-mail mainly works at the top of the funnel: it brings many more people to the site.")

    st.markdown("#### Is the test healthy?")
    c1, c2 = st.columns(2)
    srm = abtest.srm_check(df["segment"].value_counts().reindex(data.GROUP_ORDER))
    c1.markdown(
        f"**Sample ratio check:** χ² = {srm['chi2']:.2f}, p = {srm['p_value']:.3f} — "
        + ("✅ group sizes match the 1:1:1 design." if srm["ok"] else "⚠️ group sizes differ from the design; check the randomisation.")
    )
    sizes = df["segment"].value_counts().reindex(data.GROUP_ORDER)
    fig = px.pie(values=sizes.values, names=sizes.index.astype(str), color=sizes.index.astype(str), color_discrete_map=COLORS, hole=0.5)
    fig.update_layout(height=280, margin=dict(t=10, b=10), showlegend=True)
    c1.plotly_chart(fig, width="stretch")
    bal = abtest.balance_table(df, "segment", ["recency", "history", "mens", "womens", "newbie"]).round(3)
    c2.markdown("**Covariate balance** (pre-campaign averages should look alike):")
    c2.dataframe(bal, width="stretch")

# ---------------------------------------------------------------- A/B results
with tabs[2]:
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
    st.plotly_chart(fig, width="stretch")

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
        width="stretch",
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
    st.dataframe(pd.DataFrame(inc), width="stretch", hide_index=True)

    st.markdown("#### Relative lift vs control")
    fig = px.bar(
        res, x="treatment", y="rel_lift", color="treatment", color_discrete_map=COLORS,
        text=res["rel_lift"].map(lambda v: f"{v:+.0%}"),
    )
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Relative lift", xaxis_title="", showlegend=False, height=320)
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### How unlikely is this result if the e-mail did nothing?")
    st.caption(
        "The curve shows the test statistic we would expect if there were no real effect. "
        "Anything outside the shaded ±1.96 band is significant at the 5% level."
    )
    stat_col = "z" if binary else "t"
    zs = res[stat_col].astype(float)
    x_max = float(max(4.0, np.nanmax(np.abs(zs)) + 1.5))
    xs = np.linspace(-x_max, x_max, 600)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs), mode="lines", line=dict(color=NAVY), name="No-effect distribution"))
    band = xs[np.abs(xs) <= 1.96]
    fig.add_trace(go.Scatter(x=band, y=stats.norm.pdf(band), fill="tozeroy", mode="none", fillcolor="rgba(148,163,184,0.3)", name="95% of results if no effect"))
    for _, r in res.iterrows():
        fig.add_vline(x=float(r[stat_col]), line_color=COLORS[r["treatment"]], line_width=3,
                      annotation_text=f"{r['treatment']}: {stat_col} = {r[stat_col]:.1f}", annotation_position="top")
    fig.update_layout(height=340, xaxis_title=f"{stat_col}-statistic", yaxis_title="Density", legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")

    if metric == "spend":
        st.markdown("#### Spend among customers who bought")
        buyers = df[df["conversion"] == 1]
        fig = px.box(buyers, x="segment", y="spend", color="segment", color_discrete_map=COLORS, points="outliers",
                     category_orders={"segment": data.GROUP_ORDER})
        fig.update_layout(height=380, showlegend=False, yaxis_title="Spend ($)", xaxis_title="")
        st.plotly_chart(fig, width="stretch")
        st.caption("Most customers spend $0, so average spend is driven by how many people buy, not by bigger baskets.")

        st.markdown("#### Robustness check: bootstrap distribution of the spend lift")
        rng = np.random.default_rng(42)
        ctrl_spend = df.loc[df["segment"] == data.CONTROL, "spend"].to_numpy()
        fig = go.Figure()
        for t in data.TREATMENTS:
            trt_spend = df.loc[df["segment"] == t, "spend"].to_numpy()
            diffs = np.array([
                rng.choice(trt_spend, len(trt_spend)).mean() - rng.choice(ctrl_spend, len(ctrl_spend)).mean()
                for _ in range(500)
            ])
            lo, hi = np.quantile(diffs, [0.025, 0.975])
            fig.add_trace(go.Histogram(x=diffs, name=f"{t} (95% CI ${lo:.2f} to ${hi:.2f})", marker_color=COLORS[t], opacity=0.6, nbinsx=40))
        fig.add_vline(x=0, line_dash="dash", line_color="#888")
        fig.update_layout(barmode="overlay", height=360, xaxis_title="Extra spend per customer ($)", yaxis_title="Bootstrap samples",
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- segment lift
with tabs[3]:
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
        st.plotly_chart(fig, width="stretch")
        st.caption("Bars show the extra rate the e-mail produced inside each group, with 95% confidence intervals.")

    st.markdown("#### Lift heatmap: two customer attributes at once")
    h1, h2 = st.columns(2)
    labels = {"bought_line": "Product line", "channel": "Channel", "zip_code": "Area", "newbie": "New customer", "recency_band": "Recency"}
    row_by = h1.selectbox("Rows", list(labels), format_func=labels.get, index=0, key="hm_r")
    col_by = h2.selectbox("Columns", list(labels), format_func=labels.get, index=1, key="hm_c")
    if row_by == col_by:
        st.info("Pick two different attributes.")
    else:
        rates = df.groupby([row_by, col_by, "segment"], observed=True)[m_choice].mean().unstack("segment")
        heat = (rates[t_choice] - rates[data.CONTROL]).unstack(col_by)
        fig = px.imshow(
            heat, text_auto=".1%", color_continuous_scale=["#f2fbfa", TEAL, NAVY], aspect="auto",
            labels=dict(color="Lift"),
        )
        fig.update_layout(height=380, coloraxis_colorbar_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Each cell: {METRIC_LABELS[m_choice].lower()} lift of the {t_choice} vs control for that combination of customers.")

# ---------------------------------------------------------------- uplift
with tabs[4]:
    st.markdown(
        "An **uplift model** (T-learner, gradient boosting) predicts how much the e-mail changes each "
        "customer's chance to act. If the model line sits clearly above random targeting, we can e-mail "
        "fewer customers and keep most of the effect. If it does not, the ranking should not be used."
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
    st.plotly_chart(fig, width="stretch")

    dec = uplift.uplift_by_decile(test, scores, u_y)
    fig2 = px.bar(dec, x="decile", y="observed_uplift", color_discrete_sequence=[COLORS[u_t]])
    fig2.update_layout(
        title="Observed lift by predicted-uplift decile (1 = highest)",
        yaxis_tickformat=".1%",
        xaxis_title="Decile",
        yaxis_title="Observed lift",
        height=360,
    )
    st.plotly_chart(fig2, width="stretch")

    share = st.slider("If we only e-mail the top X% by predicted uplift…", 10, 100, 50, 10)
    pos = int(np.argmin(np.abs(curve["share_targeted"] - share / 100)))
    captured = curve["model"].iloc[pos] / curve["model"].iloc[-1] if curve["model"].iloc[-1] else np.nan
    st.metric(f"Share of the total incremental {u_y}s captured", f"{captured:.0%}", help="From the Qini curve on the held-out test set")

# ---------------------------------------------------------------- clusters
with tabs[5]:
    st.markdown("K-means clustering on pre-campaign behaviour, to describe *who* the customers are.")
    k = st.slider("Number of segments", 2, 6, 4)
    clusters = get_clusters(df, k)
    prof = segmentation.profile(df, clusters)
    st.dataframe(prof, width="stretch")

    rows = []
    for cl in sorted(clusters.unique()):
        sub = df[clusters == cl]
        for t in data.TREATMENTS:
            r = abtest.compare_groups(sub, "segment", data.CONTROL, [t], "visit", True).iloc[0]
            rows.append({"cluster": f"Segment {cl}", "e-mail": t, "visit lift": r["abs_lift"]})
    fig = px.bar(pd.DataFrame(rows), x="cluster", y="visit lift", color="e-mail", barmode="group", color_discrete_map=COLORS)
    fig.update_layout(yaxis_tickformat=".1%", title="Visit lift by customer segment", height=380)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- planner
with tabs[6]:
    st.markdown("Plan the next test: how many customers do we need?")
    c1, c2, c3, c4 = st.columns(4)
    base = c1.number_input("Baseline rate (%)", 0.1, 50.0, float(round(df.loc[df["segment"] == data.CONTROL, "conversion"].mean() * 100, 2)), 0.1) / 100
    mde = c2.number_input("Lift to detect (percentage points)", 0.05, 20.0, 0.30, 0.05) / 100
    alpha = c3.selectbox("Significance level", [0.01, 0.05, 0.10], index=1)
    power = c4.selectbox("Power", [0.7, 0.8, 0.9], index=1)
    n = abtest.sample_size_per_group(base, mde, alpha, power)
    st.metric("Customers needed per group", f"{n:,}")
    st.caption("Two-sided two-proportion test. Smaller lifts or lower baselines need much bigger samples.")

    st.markdown("#### Sample size needed for different lifts")
    lifts = np.linspace(max(mde / 4, 0.0005), mde * 3, 40)
    sizes = [abtest.sample_size_per_group(base, l, alpha, power) for l in lifts]
    fig = px.line(x=lifts, y=sizes, labels={"x": "Lift to detect (percentage points)", "y": "Customers per group"})
    fig.add_scatter(x=[mde], y=[n], mode="markers", marker=dict(size=12, color=CORAL), name="Your plan")
    fig.update_layout(xaxis_tickformat=".2%", height=380, showlegend=False)
    st.plotly_chart(fig, width="stretch")

st.divider()
st.caption("Data: Kevin Hillstrom, MineThatData E-Mail Analytics and Data Mining Challenge (2008). Built with pandas, SciPy, scikit-learn, Plotly and Streamlit.")
