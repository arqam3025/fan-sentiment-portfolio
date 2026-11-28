"""Prototype supporter-insight dashboard (Streamlit).

    .venv\\Scripts\\streamlit.exe run app\\dashboard.py

Uses the outputs of scripts 01-05. The "as of" slider replays history day by
day, which is how the near-real-time path would look on a live feed. Only
small-cell-suppressed aggregates and scrubbed post text are shown: no account
identifiers and no hidden simulator variables.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fansent.config import PROC, EMOTIONS, FOOTBALL

st.set_page_config(page_title="Supporter insight prototype", layout="wide")
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


@st.cache_data
def load():
    d = pd.read_parquet(PROC / "dashboard_daily.parquet")
    p = (pd.read_parquet(PROC / "posts_clean.parquet", columns=["post_id", "date", "source", "text", "spam_flag"])
         .merge(pd.read_parquet(PROC / "posts_scored.parquet"), on="post_id")
         .merge(pd.read_parquet(PROC / "posts_topics.parquet"), on="post_id"))
    return d, p


@st.cache_resource
def models():
    from fansent.models import sentiment_transformer, emotion_transformer
    return sentiment_transformer(), emotion_transformer()


d, posts = load()
st.title(f"{FOOTBALL['club']} · supporter insight (prototype)")
st.caption("Synthetic data from a fictional club. Daily aggregates based on fewer than 10 distinct accounts are suppressed. "
           "Post text has personal data removed before analysis.")

dates = d.date.dt.date.tolist()
asof = st.sidebar.select_slider("As of (replay)", options=dates, value=dates[-120])
lookback = st.sidebar.slider("Days shown", 30, 365, 120)
z_thr = st.sidebar.slider("Alert threshold (z-score)", 1.5, 3.5, 2.0, 0.25)
asof = pd.Timestamp(asof)
view = d[(d.date <= asof) & (d.date > asof - pd.Timedelta(days=lookback))].copy()
hist = d[d.date <= asof].copy()

# alerts: sentiment far below its trailing 60-day level, or a pricing-complaint spike
roll = hist.sent_mean_ewm7.rolling(60, min_periods=20)
hist["z_sent"] = (hist.sent_mean_ewm7 - roll.mean()) / roll.std()
proll = hist.pricing_neg.rolling(60, min_periods=20)
hist["z_price"] = (hist.pricing_neg - proll.mean()) / proll.std()
flag = ((hist.z_sent < -z_thr) | (hist.z_price > z_thr + 1)).fillna(False)
alerts = hist[flag & ~flag.shift(1, fill_value=False)]            # first day of each alert episode
alerts = alerts[alerts.date > asof - pd.Timedelta(days=lookback)]

# ---- KPI row ---------------------------------------------------------------
last7 = hist[hist.date > asof - pd.Timedelta(days=7)]
prev7 = hist[(hist.date <= asof - pd.Timedelta(days=7)) & (hist.date > asof - pd.Timedelta(days=14))]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Posts, last 7 days", f"{int(last7.n_posts.sum()):,}", f"{int(last7.n_posts.sum() - prev7.n_posts.sum()):+,}")
k2.metric("Net sentiment (7-day)", f"{last7.sent_mean.mean():+.2f}", f"{last7.sent_mean.mean() - prev7.sent_mean.mean():+.2f}")
emo_now = last7[[f"emo_{e}" for e in EMOTIONS if e != "neutral"]].mean()
k3.metric("Dominant emotion (excl. neutral)", emo_now.idxmax().replace("emo_", ""))
k4.metric("Alert episodes in view", len(alerts))

# ---- sentiment timeline with results ------------------------------------------
fig = go.Figure()
fig.add_trace(go.Scatter(x=view.date, y=view.sent_mean_ewm7, name="net sentiment (7-day EWMA)",
                         line=dict(color=COL[0], width=2)))
m = view[view.is_match]
fig.add_trace(go.Scatter(x=m.date, y=np.full(len(m), view.sent_mean_ewm7.min() - 0.05), mode="markers",
                         marker=dict(size=9, symbol="square",
                                     color=m.points.map({0: "#e34948", 1: "#b8b7b2", 3: "#1baf7a"})),
                         text=[f"{'H' if h else 'A'} v {o}: {int(g)}-{int(a)}" for h, o, g, a in zip(m.home, m.opp, m.gf, m.ga)],
                         hovertemplate="%{x|%d %b}<br>%{text}<extra></extra>", name="results (green W / grey D / red L)"))
for _, a in alerts.iterrows():
    fig.add_vline(x=a.date, line=dict(color="#e34948", width=1, dash="dot"))
fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                  title="Sentiment over time (red dotted lines mark the start of an alert episode)", legend=dict(orientation="h", y=-0.2))
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
with c1:
    w = view.set_index("date")[[f"emo_{e}" for e in EMOTIONS if e != "neutral"]].resample("W").mean()
    fig = go.Figure()
    for i, c in enumerate(w.columns):
        fig.add_trace(go.Bar(x=w.index, y=w[c], name=c.replace("emo_", ""), marker_color=COL[i]))
    fig.update_layout(barmode="stack", height=300, title="Emotion mix by week (mean probability)",
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")
with c2:
    tcols = [c for c in view.columns if c.startswith("topic_") and c != "topic_match"]
    w = view.set_index("date")[tcols].resample("W").mean()
    fig = go.Figure()
    for i, c in enumerate(tcols):
        fig.add_trace(go.Scatter(x=w.index, y=w[c], name=c.replace("topic_", ""), line=dict(color=COL[i], width=2)))
    fig.update_layout(height=300, title="Topic share by week (match talk not shown)",
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")

# ---- ticketing ------------------------------------------------------------------
c3, c4 = st.columns(2)
with c3:
    st.subheader("Next home match")
    nxt = d[(d.date > asof) & d.is_match & d.home].head(1)
    if len(nxt):
        nm = nxt.iloc[0]
        window = d[(d.date > nm.date - pd.Timedelta(days=22)) & (d.date <= asof)]
        st.write(f"**v {nm.opp}** on {nm.date:%a %d %b %Y}, in {(nm.date - asof).days} days")
        st.write(f"Single-match tickets sold so far: **{int(window.ticket_sales.sum()):,}**")
        st.write(f"Pricing complaints, share of posts in the last 7 days: **{last7.pricing_neg.mean():.1%}**")
    else:
        st.write("No home fixture ahead in the data.")
with c4:
    st.subheader("Model health")
    ph = posts[posts.date <= asof]
    conf = ph.assign(maxp=ph[[f"emo_{e}" for e in EMOTIONS]].max(axis=1)).set_index("date").maxp.lt(0.5).resample("W").mean()
    fig = go.Figure(go.Scatter(x=conf.index[-26:], y=conf.values[-26:], line=dict(color=COL[6], width=2)))
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=30, b=10),
                      title="Share of low-confidence emotion predictions (a rise suggests drift)")
    st.plotly_chart(fig, width="stretch")

# ---- post explorer + live scoring --------------------------------------------
st.subheader("Posts on a selected day (scrubbed text)")
day = st.date_input("Day", value=asof.date(), min_value=dates[0], max_value=asof.date())
dp = posts[(posts.date == pd.Timestamp(day)) & ~posts.spam_flag]
if len(dp):
    st.dataframe(dp[["source", "text", "sent_label", "emo_label", "topic"]].head(50), width="stretch", hide_index=True)
else:
    st.write("No posts on this day.")

st.subheader("Try the models")
txt = st.text_input("Type a fan post", "Paid £40 to watch that? Absolute shambles")
if st.button("Score"):
    sm_, em_ = models()
    s = sm_.predict([txt], verbose=False).iloc[0]
    e = em_.predict([txt], verbose=False).iloc[0]
    st.write(f"Sentiment: **{s.label}** (score {s.score:+.2f}) · Emotion: **{e.label}**")
