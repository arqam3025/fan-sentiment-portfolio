"""Plain-English, step-by-step walkthrough of the whole project.

    .venv\\Scripts\\python.exe walkthrough.py              # pauses between steps, opens figures
    .venv\\Scripts\\python.exe walkthrough.py --no-pause   # runs straight through

Run `run_all.py` once first. This script reads the saved results, runs a few
small things live (privacy scrubbing, scoring sentences you can edit), and
explains what each number means and why it matters for the PhD.
"""
import argparse
import json
import pathlib
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--no-pause", action="store_true")
args = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # emojis in posts on Windows consoles
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
RES, FIG = ROOT / "results", ROOT / "results" / "figures"


def step(n, title, code):
    print("\n" + "=" * 76 + f"\nSTEP {n}: {title}\ncode: {code}\n" + "=" * 76)


def say(text):
    print("\n  -> " + text.strip().replace("\n", "\n     "))


def pause():
    if not args.no_pause:
        input("\n[Enter for the next step] ")


def show(name):
    p = FIG / name
    print(f"  (figure: results/figures/{name})")
    if not args.no_pause and p.exists():
        import os
        os.startfile(p)  # Windows: opens in the default image viewer


def load(name):
    return json.load(open(RES / name))


try:
    V, TP, PL, TS, RB, TR, PR = (load(n) for n in ("model_validation.json", "topics.json", "pipeline.json",
                                                    "timeseries.json", "robustness.json", "transfer.json",
                                                    "privacy_ingest.json"))
except FileNotFoundError as e:
    sys.exit(f"Missing results ({e.filename}). Run:  .venv\\Scripts\\python.exe run_all.py")

# ---------------------------------------------------------------------------
step(1, "The question and the plan", "docs/SCOPE.md")
say("""
The PhD asks whether supporter sentiment explains ticketing and matchday
behaviour. The trap is that results drive BOTH: a win lifts the mood and
lifts shop sales. So the real question is narrower and harder:

    does sentiment tell a club anything about sales that results don't?

I can't get real club data, so I built a simulated club where I KNOW the
answer. I also built a 'placebo' copy where sentiment has no effect on sales.
A trustworthy method has to find the effect in the first world and nothing in
the second. Real, public Kaggle tweets are used to check the language models
on real text.""")
pause()

# ---------------------------------------------------------------------------
step(2, "The simulated club", "fansent/simulate.py, fansent/text_gen.py")
import pandas as pd  # noqa: E402
from fansent.config import SYN  # noqa: E402
raw = pd.read_parquet(SYN / "posts_raw.parquet")
d = pd.read_csv(SYN / "daily_effect.csv", parse_dates=["date"])
say(f"""
Three seasons, {int(d.is_match.sum())} matches, {len(raw):,} posts from {raw.author_handle.nunique():,} accounts.
Fan mood is a hidden variable. It moves with SURPRISING results (points minus
the points the bookmaker would have expected), signings and sackings. A
separate 'price grievance' jumps when prices go up and fades over about a month.
A few random posts with their true labels:""")
for _, r in raw.sample(6, random_state=3).iterrows():
    print(f"     [{r.true_sentiment:8s} {r.true_emotion:8s} {r.true_topic:9s}] {r.text}")
say("""Sarcasm, negation, North-East dialect ('canny', 'gutted'), typos and fake
personal data are added on purpose, at known rates, so we can test how the
models handle them.""")
pause()

# ---------------------------------------------------------------------------
step(3, "Privacy first: scrub, pseudonymise, minimise", "fansent/privacy.py, scripts/02_ingest_privacy.py")
from fansent.privacy import scrub, pseudonymise  # noqa: E402
ex = "Paid £34 for that?! ring me 07700 900123 or kev7@example.com @bridge_lad_12"
print(f"     before: {ex}\n     after:  {scrub(ex)}")
print(f"     handle 'bridge_lad_12' -> {pseudonymise('bridge_lad_12')}")
say(f"""
Raw posts containing personal-data-like strings: {PR['raw_posts_with_pii']:,}. After scrubbing: {PR['clean_posts_with_pii']}.
Handles are replaced with a KEYED hash (HMAC). A plain hash can be reversed
by hashing a list of known usernames. Legally this is still pseudonymised
personal data, not anonymous data. Only aggregates with at least 10 distinct
accounts reach the dashboard. Ticket-tout spam is filtered with an auditable
rule (precision {PR['spam_precision']}, recall {PR['spam_recall']}).""")
pause()

# ---------------------------------------------------------------------------
step(4, "Which sentiment model? Real tweets first", "scripts/03_validate_models.py")
A = V["A_airline"]
for m in ("VADER", "TF-IDF+LR (airline-trained)", "RoBERTa-tweets"):
    print(f"     {m:30s} macro-F1 {A[m]['macro_f1']:.3f}  95% CI {A[m]['macro_f1_95ci']}")
say("""
These are real tweets with HUMAN labels (Kaggle airline sentiment). The
lexicon model VADER is clearly worst. The interesting part is the other two:
a TF-IDF + logistic regression model trained on 11k in-domain labels is about
as good as, or better than, a pretrained transformer used zero-shot.
Lesson: once you have labelled data from the domain, a simple model is a
strong baseline. The transformer's advantage is that it needs NO labels, and
that matters most when you move to a new domain (step 9).""")
show("03_sentiment_models.png")
B = V["B_fifa"]
say(f"""
Real football tweets (Kaggle FIFA World Cup 2022) come with a 'Sentiment'
column whose source isn't documented. Agreement (Cohen's kappa) with each model:
{json.dumps(B['agreement_kappa_with_provided_labels'])}
Agreement with RoBERTa is almost perfect: those labels were almost certainly
produced BY this same model. They are machine labels, so using them to 'test'
RoBERTa would be circular. Always ask where labels come from.""")
pause()

# ---------------------------------------------------------------------------
step(5, "Sentiment and emotion on fan posts, and the hard cases", "scripts/03_validate_models.py")
Cs = V["C_synthetic"]
for m in ("VADER", "TF-IDF+LR (airline-trained)", "TF-IDF+LR (fan-trained)", "RoBERTa-tweets"):
    print(f"     {m:30s} macro-F1 {Cs[m]['macro_f1']:.3f}   by slice {Cs[m]['accuracy_by_slice']}")
say("""
Season 3 is held out (a chronological split, so nothing about future events
leaks into training). The fan-trained TF-IDF model scores highest, but only
because it learns my templates. That is a known weakness of synthetic text,
and the reason for step 4. Look at the slices instead: sarcasm is where every
model fails, and those are angry posts, the ones a club most needs to read.""")
show("03_hard_cases.png")
D = V["D_emotion"]
for k, v in D.items():
    print(f"     emotion {k:36s} macro-F1 {v['macro_f1']:.3f}")
E = V["E_survey"]
say(f"""Survey check: the sentiment of free-text comments correlates with the 1-10
satisfaction score (Spearman {E['spearman_satisfaction_vs_RoBERTa']} for RoBERTa, {E['spearman_satisfaction_vs_VADER']} for VADER).
A structured measure validating the unstructured one.""")
show("03_emotion_confusion.png")
pause()

# ---------------------------------------------------------------------------
step(6, "What are fans talking about? Topic models", "scripts/04_topics.py")
for k in ("LDA", "BERTopic_HDBSCAN", "BERTopic_KMeans7", "ZeroShot_themes"):
    t = TP[k]
    print(f"     {k:18s} NMI {t['nmi']:.3f}  ARI {t['ari']:.3f}  named-topic accuracy {t.get('named_topic_accuracy', '-')}"
          + (f"  outliers {t['outlier_share']:.0%}" if "outlier_share" in t else ""))
say("""
NMI and ARI compare discovered clusters with the true topics (1 = perfect,
0 = chance). LDA treats each post as a bag of words, which is weak for short
posts. BERTopic clusters sentence embeddings, so 'season ticket up again' and
'pricing out loyal fans' land together without sharing words. HDBSCAN finds the
number of topics itself, but leaves posts it isn't sure about as outliers.
Surprise: unsupervised clusters group posts by TONE as much as by subject
(angry about the manager sits next to angry about the result). So the
pipeline separates DISCOVERY (BERTopic: what's new?) from MONITORING (themes
the club must track, assigned zero-shot by similarity to a short description
of each theme). That raised the link between 'pricing complaints' and the
hidden price grievance to r = 0.79 (0.29 with BERTopic k-means themes
in a development run). And BERTopic does NOT beat LDA on this text, which
is worth saying out loud.""")
show("04_topics_over_time.png")
say("Top topics BERTopic found in REAL World Cup tweets:")
for t in TP["real_fifa_bertopic"]["top_topics"][:6]:
    print(f"     {t['size']:5d}  {', '.join(t['words'][:6])}")
pause()

# ---------------------------------------------------------------------------
step(7, "The linking pipeline", "fansent/pipeline.py, scripts/05_pipeline.py")
e = PL["effect"]
say(f"""
Posts -> scrub -> score -> one row per day (net sentiment, user-weighted
sentiment, emotion shares, topic shares, 'pricing complaints') -> joined to
fixtures, results, shop sales, ticket sales and attendance.
How well does the observed signal track the hidden mood?
   RoBERTa sentiment   r = {e['corr_sent_ewm_vs_latent_mood']}
   VADER sentiment     r = {e['corr_vader_ewm_vs_latent_mood']}
   true labels         r = {e['corr_oracle_ewm_vs_latent_mood']}   (the ceiling, given posting noise)
   pricing complaints vs hidden price grievance  r = {e['corr_pricing_neg_vs_latent_grievance']}
The same aggregation function runs on a whole history or on one new day, and
a day-by-day replay is checked to match the batch result exactly. That is the
near-real-time path.""")
show("05_sentiment_vs_mood.png")
pause()

# ---------------------------------------------------------------------------
step(8, "Does sentiment add anything beyond results?", "scripts/06_timeseries.py")
for w in ("effect", "placebo"):
    g = TS[w]["B_granger"]["sent_mean_ewm7"]
    print(f"     {w:8s} Granger p, no results control: {g['no_results_control']['p']:<10}  with results control: {g['with_results_control']['p']}")
say("""
The Granger test asks whether yesterday's sentiment improves the prediction
of today's sales beyond past sales. Without controlling for results, it can
'find' an effect even in the PLACEBO world, where none exists, because
results move both. With results controlled, the placebo effect should
disappear. This is the most important methodological point in the project.""")
for w in ("effect", "placebo"):
    f = TS[w]["D1_shop_forecast"]
    print(f"     {w:8s} next-day shop sales MAE: results-only £{f['calendar+results']['MAE']:,}"
          f" | + sentiment £{f['+ sentiment']['MAE']:,} ({f['+ sentiment']['MAE_reduction_pct']:+.1f}%, DM p={f['+ sentiment']['DM_p']})"
          f" | + hidden mood £{f['+ hidden mood (ceiling)']['MAE']:,}")
say("""
Forecasts are made month by month and only ever use the past. The gain from
sentiment is tested with a Diebold-Mariano test and a block bootstrap, because
forecast errors on consecutive days are correlated. The hidden-mood row is a
ceiling: no real system can see mood directly. Text signals recover a
little over half of it. In the placebo world sentiment features give no gain
(slightly worse, not significantly): features with no signal add variance. That's why every new data source
should face an out-of-sample test against a baseline.""")
show("06_forecast_gain.png")
for w in ("effect", "placebo"):
    t = TS[w]["D2_ticket_forecast"]
    print(f"     {w:8s} per-match tickets MAE: fixture+form {t['fixture+form']['MAE']:.0f}"
          f" | + sentiment {t['+ sentiment at open']['MAE']:.0f} (95% CI of gain {t['+ sentiment at open']['reduction_95ci']})")
say("""Per-match tickets, forecast when sales open: no gain in either world, and
even the true hidden mood doesn't help, because mood three weeks ahead is
unpredictable. Only 46 test matches, so the CIs are wide. A regression on
sentiment DURING the sales window looks highly 'significant' even in the
placebo world, because results during the window move both. That's the
same confounding trap at match level.""")
show("06_local_projections.png")
say("""Local projections trace how shop sales respond over the next 14 days to a
one-standard-deviation rise in joy or anger, with results held fixed. This
answers 'how do emotions influence purchasing over time?'""")
pause()

# ---------------------------------------------------------------------------
step(9, "Robustness, bias and transfer", "scripts/07_robustness.py, scripts/08_transfer.py")
for m, r in RB["behavioural"].items():
    print(f"     {m:16s} negation {r['negation']:.2f} sarcasm {r['sarcasm']:.2f} emoji {r['emoji_only']:.2f} "
          f"dialect std/NE {r['dialect_standard_acc']:.2f}/{r['dialect_NE_acc']:.2f}  name spread {r['name_invariance_max_spread']:.3f}")
show("07_robustness.png")
pa = RB["prolific_accounts"]
say(f"""The top 1% of accounts write {pa['share_of_posts_from_top1pct']:.0%} of posts. Counting each account
once per day is a cheap guard against a few loud voices or bots.""")
print(f"     same pipeline code on a fictional rugby league club: sentiment vs hidden mood r = {TR['rugby_corr_sentiment_ewm_vs_hidden_mood']}")
for m, v in TR["real_text_transfer_airline_test"].items():
    print(f"     real airline tweets: {m:48s} macro-F1 {v:.3f}")
say("""Transfer: the pipeline code ran unchanged on another sport. Model transfer
can't be tested on that synthetic rugby text (it shares the football template
grammar), so it's tested on REAL text: a TF-IDF model trained on fan posts
collapses on real tweets, while the zero-shot transformer holds up. Supervised
classical models need new labels for every new domain.""")
pause()

# ---------------------------------------------------------------------------
step(10, "The 30-second spoken summary", "README.md")
say("""
"I built a small end-to-end version of the framework in the advert. I couldn't
use real club data, so I simulated a club where I control the truth, including
a placebo world where sentiment has no effect on sales. I validated the language
models on real, human-labelled Kaggle tweets. The main lesson is that results
confound everything: without controlling for them, even the placebo world shows
a 'significant' sentiment effect. With proper controls and out-of-sample
testing, sentiment cuts next-day shop-sales forecast error by about 9% where
the effect exists and gives no gain where it doesn't. The weak points are
sarcasm, emotion detection and small match-level samples, and that's where I'd
focus the PhD, with GDPR-compliant data from the club."
""")
print("\nDashboard:  .venv\\Scripts\\streamlit.exe run app\\dashboard.py\n")
