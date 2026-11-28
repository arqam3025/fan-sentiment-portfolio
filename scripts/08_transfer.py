"""Step 8: transferability, at two levels.

(a) Engineering: does the same pipeline code run unchanged for another sport?
    One season of a fictional rugby league club (different names, venue and
    sport words) goes through the same privacy, scoring and aggregation code.
    Caveat: the rugby posts come from the same template grammar as the
    football posts, so this does NOT test whether models transfer. A
    football-trained model still scores perfectly on it.
(b) Models: does a model trained on one domain work on another? Tested on
    REAL text: TF-IDF+LR trained on synthetic fan posts, then applied to real
    human-labelled airline tweets, compared with the zero-shot transformer and
    with a TF-IDF model trained in-domain.
"""
import sys, pathlib, json, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd

from fansent.config import PROC, RESULTS, RUGBY, SENTIMENTS, EMOTIONS
from fansent.simulate import simulate
from fansent.privacy import scrub, pseudonymise
from fansent.models import VaderScorer, TfidfLR, sentiment_transformer, emotion_transformer
from fansent.evaluation import summary

t0 = time.time()
rug = simulate(RUGBY, seed=11, start_year=2025, n_seasons=1, post_rate=0.5)
rp = rug["posts"]
rp = rp[~rp.is_spam].reset_index(drop=True)
rp["text"] = rp.text.map(scrub)
rp["user"] = rp.author_handle.map(pseudonymise)
rp["date"] = rp.timestamp.dt.normalize()

fb = pd.read_parquet(PROC / "posts_clean.parquet").merge(pd.read_parquet(PROC / "posts_truth.parquet"), on="post_id")
fb = fb[~fb.spam_flag]
fb_tr, fb_te = fb[fb.date < "2025-07-01"], fb[fb.date >= "2025-07-01"]
tfidf_fb = TfidfLR(SENTIMENTS, "TF-IDF+LR (football-trained)").fit(fb_tr.text, fb_tr.true_sentiment)
rob, vader = sentiment_transformer(), VaderScorer()
fb_rob = pd.read_parquet(PROC / "posts_scored.parquet").set_index("post_id").loc[fb_te.post_id, "sent_label"].values

R = {"rugby_posts": len(rp)}
rug_rob = rob.predict(rp.text.tolist(), cache_key="rugby")
for name, fb_pred, rg_pred in (
        ("VADER", vader.predict(fb_te.text.tolist()).label.values, vader.predict(rp.text.tolist()).label.values),
        ("TF-IDF+LR (football-trained)", tfidf_fb.predict(fb_te.text).label.values, tfidf_fb.predict(rp.text).label.values),
        ("RoBERTa-tweets (zero-shot)", fb_rob, rug_rob.label.values)):
    a = summary(fb_te.true_sentiment.values, fb_pred, SENTIMENTS, ci=False)["macro_f1"]
    b = summary(rp.true_sentiment.values, rg_pred, SENTIMENTS)
    R[name] = dict(football_macro_f1=a, rugby_macro_f1=b["macro_f1"], rugby_ci=b["macro_f1_95ci"],
                   drop=round(a - b["macro_f1"], 3))
    print(f"{name:32s} football {a:.3f} -> rugby {b['macro_f1']:.3f}")

# same aggregation code on the new domain
from fansent.pipeline import daily_signals
emo = emotion_transformer().predict(rp.text.tolist(), cache_key="rugby_emo")
rp["sent_score"], rp["sent_label"] = rug_rob.score.values, rug_rob.label.values
for c in EMOTIONS:
    rp[f"emo_{c}"] = emo[f"p_{c}"].values
rp["topic"] = rp.true_topic          # topic model not refitted here, to keep the step short
sig = daily_signals(rp)
mood = rug["worlds"]["effect"]["daily"].set_index("date").latent_mood
R["rugby_corr_sentiment_ewm_vs_hidden_mood"] = round(float(sig.sent_mean.ewm(halflife=3.5).mean().corr(mood)), 3)
print("rugby: corr(sentiment EWMA, hidden mood) =", R["rugby_corr_sentiment_ewm_vs_hidden_mood"])

# (b) model transfer on real text
from sklearn.model_selection import train_test_split
from fansent.config import KAGGLE
air = pd.read_csv(KAGGLE / "airline_tweets.csv")[["text", "airline_sentiment"]].dropna()
tr, te = train_test_split(air, test_size=0.2, random_state=0, stratify=air.airline_sentiment)
R["real_text_transfer_airline_test"] = {
    "TF-IDF+LR trained on synthetic fan posts": summary(te.airline_sentiment.values, tfidf_fb.predict(te.text).label.values, SENTIMENTS)["macro_f1"],
    "TF-IDF+LR trained on airline tweets (in-domain)": summary(te.airline_sentiment.values,
        TfidfLR(SENTIMENTS).fit(tr.text, tr.airline_sentiment).predict(te.text).label.values, SENTIMENTS)["macro_f1"],
    "RoBERTa-tweets (zero-shot)": summary(te.airline_sentiment.values,
        rob.predict(te.text.tolist(), cache_key="airline_test").label.values, SENTIMENTS)["macro_f1"],
}
print("real-text transfer (airline test macro-F1):", R["real_text_transfer_airline_test"])
json.dump(R, open(RESULTS / "transfer.json", "w"), indent=2)
print(f"done in {time.time() - t0:.0f}s")
