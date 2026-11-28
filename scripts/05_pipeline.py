"""Step 5: the linking pipeline. Scored posts -> daily signals -> joined to sales, attendance and results.

Writes, for each world (effect / placebo):
  data/processed/features_<world>.parquet   one row per day
  data/processed/matches_<world>.parquet    one row per home match
  data/processed/dashboard_daily.parquet    small-cell-suppressed aggregates for the dashboard
It also checks that a day-by-day replay (the "near-real-time" path) gives the
same table as the batch run.
"""
import sys, pathlib, json, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd

from fansent.config import PROC, SYN, RESULTS, FIG
from fansent.pipeline import daily_signals, aggregate_day, join_structured, match_features
from fansent.privacy import suppress_small_cells
from fansent.plotstyle import plt, save, C, NEG, POS, GREY, INK2

t0 = time.time()
posts = (pd.read_parquet(PROC / "posts_clean.parquet")
         .merge(pd.read_parquet(PROC / "posts_scored.parquet"), on="post_id")
         .merge(pd.read_parquet(PROC / "posts_topics.parquet"), on="post_id")
         .merge(pd.read_parquet(PROC / "posts_truth.parquet")[["post_id", "true_sentiment"]], on="post_id"))
sig = daily_signals(posts)

# near-real-time replay: feed the last 30 days one at a time and compare with the batch result
last = sorted(posts.date.unique())[-30:]
replay = pd.DataFrame.from_dict({d: aggregate_day(posts[posts.date == d]) for d in last}, orient="index")
assert np.allclose(replay.values.astype(float), sig.loc[last, replay.columns].values.astype(float), equal_nan=True)
print("streaming replay == batch: OK")

info = {}
for world in ("effect", "placebo"):
    daily = pd.read_csv(SYN / f"daily_{world}.csv", parse_dates=["date"])
    matches = pd.read_csv(SYN / f"home_matches_{world}.csv", parse_dates=["date"])
    feat = join_structured(sig, daily)
    mf = match_features(feat, matches)
    feat.to_parquet(PROC / f"features_{world}.parquet", index=False)
    mf.to_parquet(PROC / f"matches_{world}.parquet", index=False)
    info[world] = dict(days=len(feat), home_matches=len(mf),
                       corr_sent_ewm_vs_latent_mood=round(float(feat[["sent_mean_ewm7", "latent_mood"]].corr().iloc[0, 1]), 3),
                       corr_pricing_neg_vs_latent_grievance=round(float(
                           feat[["pricing_neg_ewm7", "latent_grievance"]].corr().iloc[0, 1]), 3),
                       corr_vader_ewm_vs_latent_mood=round(float(feat[["vader_mean_ewm7", "latent_mood"]].corr().iloc[0, 1]), 3),
                       corr_oracle_ewm_vs_latent_mood=round(float(feat[["oracle_sent_mean_ewm7", "latent_mood"]].corr().iloc[0, 1]), 3))
print(json.dumps(info, indent=2))

# dashboard copy: no latent columns, no oracle columns, small cells suppressed
feat = pd.read_parquet(PROC / "features_effect.parquet")
public = feat[[c for c in feat.columns if not c.startswith(("latent_", "oracle_"))]]
# distinct accounts over the trailing 7 days: the reporting unit for the 7-day smoothed signals
users_by_day = posts.groupby("date").user.apply(set)
n7 = {d: len(set().union(*users_by_day.loc[d - pd.Timedelta(days=6):d])) for d in users_by_day.index}
public = public.assign(n_users_7d=public.date.map(n7).fillna(0))
sig_cols = [c for c in public.columns if c.startswith(("sent_", "share_", "emo_", "topic_", "pricing_", "anger_", "vader_"))]
public = suppress_small_cells(public, "n_users", min_count=10, cols=[c for c in sig_cols if not c.endswith("_ewm7")])
public = suppress_small_cells(public, "n_users_7d", min_count=10, cols=[c for c in sig_cols if c.endswith("_ewm7")])
public["suppressed"] = public.n_users.fillna(0) < 10
public.to_parquet(PROC / "dashboard_daily.parquet", index=False)
info["dashboard_days_suppressed"] = int(public.suppressed.sum())
json.dump(info, open(RESULTS / "pipeline.json", "w"), indent=2)

# figure: observed sentiment vs hidden mood, with results
fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
ax = axes[0]
z = lambda s: (s - s.mean()) / s.std()
ax.plot(feat.date, z(feat.latent_mood), color=GREY, lw=1.4, label="hidden fan mood (simulator truth)")
ax.plot(feat.date, z(feat.sent_mean_ewm7), color=C[0], lw=1.4, label="observed sentiment, RoBERTa (7-day EWMA)")
ax.legend(loc="upper left", fontsize=8, ncol=2); ax.set_ylabel("z-score")
ax.set_title(f"Observed sentiment tracks the hidden mood (r = {info['effect']['corr_sent_ewm_vs_latent_mood']})", loc="left")
ax = axes[1]
m = feat[feat.is_match]
ax.vlines(m.date, 0, m.points.map({0: -1, 1: 0.15, 3: 1}), color=m.points.map({0: NEG, 1: GREY, 3: POS}), lw=1.5)
ax.set_yticks([-1, 1], ["loss", "win"]); ax.set_title("Results", loc="left"); ax.grid(axis="y", visible=False)
save(fig, FIG / "05_sentiment_vs_mood.png")
print(f"done in {time.time() - t0:.0f}s")
