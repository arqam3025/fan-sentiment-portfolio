"""Turns scored posts into daily signals, then joins them to structured club data.

    posts (scrubbed, scored)  --aggregate_day-->  one row of daily features
                                                   │
    daily club data (sales, results, fixtures) ────┴─ join ──> features table
                                                   │
    home-match table  <─ pre-sale-window means ────┘

`aggregate_day` works on any batch of posts, so the same code serves the batch
backfill and the near-real-time path (score a new batch, append one row).
"""
import numpy as np
import pandas as pd

from .config import EMOTIONS

TOPICS_USED = ["match", "pricing", "manager", "transfers", "matchday", "shop", "ownership"]


def aggregate_day(p: pd.DataFrame) -> dict:
    """p: one day's posts with sent_score, sent_label, emo_*, topic, user[, true_sentiment, vader_score]."""
    out = dict(n_posts=len(p), n_users=p.user.nunique())
    if len(p) == 0:
        return out
    out["sent_mean"] = p.sent_score.mean()
    # each account counts once per day, so a few prolific posters can't dominate
    out["sent_user_weighted"] = p.groupby("user").sent_score.mean().mean()
    out["share_neg"] = (p.sent_label == "negative").mean()
    out["share_pos"] = (p.sent_label == "positive").mean()
    for e in EMOTIONS:
        out[f"emo_{e}"] = p[f"emo_{e}"].mean()
    for t in TOPICS_USED:
        m = p.topic == t
        out[f"topic_{t}"] = m.mean()
    # grievance proxy: share of all posts that are negative AND about pricing
    out["pricing_neg"] = ((p.topic == "pricing") & (p.sent_label == "negative")).mean()
    out["anger_pricing"] = (p.emo_anger * (p.topic == "pricing")).mean()
    if "vader_score" in p:
        out["vader_mean"] = p.vader_score.mean()
    if "true_sentiment" in p:   # only exists for synthetic data: an oracle for measurement-error analysis
        out["oracle_sent_mean"] = p.true_sentiment.map({"negative": -1, "neutral": 0, "positive": 1}).mean()
    return out


def daily_signals(posts: pd.DataFrame) -> pd.DataFrame:
    rows = {d: aggregate_day(g) for d, g in posts.groupby("date")}
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "date"
    return df


def join_structured(sig: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Left-join signals onto the full club calendar; smooth with 7-day EWMAs."""
    d = daily.set_index("date").join(sig, how="left")
    d["n_posts"] = d.n_posts.fillna(0)
    sig_cols = [c for c in sig.columns if c not in ("n_posts", "n_users")]
    d[sig_cols] = d[sig_cols].ffill()
    for c in ["sent_mean", "sent_user_weighted", "pricing_neg", "emo_anger", "emo_joy", "vader_mean", "oracle_sent_mean"]:
        if c in d:
            d[f"{c}_ewm7"] = d[c].ewm(halflife=3.5).mean()
    return d.reset_index()


def match_features(feat: pd.DataFrame, matches: pd.DataFrame, window=21) -> pd.DataFrame:
    """For each home match, average signals over the pre-sale window (days -window..-1).

    Only information available before the sale window opens is used for
    forecasting, so the averages run from -window to -15 ("at window open") as
    well as over the whole window ("descriptive").
    """
    f = feat.set_index("date")
    rows = []
    for _, m in matches.iterrows():
        pre_open = f.loc[m.date - pd.Timedelta(days=window + 7): m.date - pd.Timedelta(days=window)]
        whole = f.loc[m.date - pd.Timedelta(days=window): m.date - pd.Timedelta(days=1)]
        r = m.to_dict()
        for c in ["sent_mean", "sent_user_weighted", "pricing_neg", "emo_anger", "emo_joy", "vader_mean",
                  "oracle_sent_mean", "latent_mood", "latent_grievance"]:
            if c in f:
                r[f"{c}_open"] = pre_open[c].mean()
                r[f"{c}_window"] = whole[c].mean()
        rows.append(r)
    return pd.DataFrame(rows)
