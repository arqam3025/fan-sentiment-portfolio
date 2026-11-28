"""Step 7: robustness and bias tests for the sentiment models.

1. Behavioural tests (in the style of CheckList, Ribeiro et al. 2020) on small
   hand-written sets:
   negation, sarcasm, emoji-only, North-East English dialect against standard
   English, and invariance to player names of different origins and to club names.
2. Typo noise: macro-F1 on real Kaggle airline tweets as character swaps are
   added to 0-30% of words.
3. Influence of prolific accounts: how much do the top 1% of accounts move the
   daily sentiment signal, and does counting each account once per day help?
"""
import sys, pathlib, json, random, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fansent.config import KAGGLE, PROC, RESULTS, FIG, SENTIMENTS, SYN
from fansent.models import VaderScorer, TfidfLR, sentiment_transformer
from fansent.evaluation import macro_f1
from fansent.plotstyle import plt, save, C, GREY, INK2

t0 = time.time()
vader, rob = VaderScorer(), sentiment_transformer()
air = pd.read_csv(KAGGLE / "airline_tweets.csv")[["text", "airline_sentiment"]].dropna()
tr, te = train_test_split(air, test_size=0.2, random_state=0, stratify=air.airline_sentiment)
tfidf = TfidfLR(SENTIMENTS, "TF-IDF+LR").fit(tr.text, tr.airline_sentiment)
MODELS = {"VADER": vader, "TF-IDF+LR": tfidf, "RoBERTa-tweets": rob}


def predict(m, texts):
    return m.predict(list(texts)) if m is not rob else m.predict(list(texts), verbose=False)


R = {}
# ---------------- 1. behavioural tests ----------------------------------
SUITES = {
    "negation": [("The match was not bad at all", {"positive", "neutral"}),
                 ("Not a bad result to be fair", {"positive", "neutral"}),
                 ("That was not good enough", {"negative"}),
                 ("I can't say I enjoyed that", {"negative"}),
                 ("Never seen us defend so well", {"positive"}),
                 ("No complaints from me today", {"positive", "neutral"})],
    "sarcasm": [("Brilliant, another 3-0 defeat. Love it", {"negative"}),
                ("Great value for £40, watching us not have a shot on target", {"negative"}),
                ("Oh wonderful, the trains are cancelled again", {"negative"}),
                ("Fantastic defending there, really top class", {"negative"}),
                ("Love paying more every season for this", {"negative"}),
                ("What a treat, a 45 minute queue for a pie", {"negative"})],
    "emoji_only": [("🔥🔥🔥", {"positive"}), ("😍⚽", {"positive"}), ("😡😡", {"negative"}),
                   ("💔", {"negative"}), ("🤬", {"negative"}), ("👏👏👏", {"positive"})],
}
DIALECT_PAIRS = [  # (standard English, North-East English dialect), same meaning
    ("That was a great performance", "That was a canny performance", "positive"),
    ("I'm so disappointed with that", "I'm gutted with that", "negative"),
    ("I'm really excited for Saturday", "I'm buzzin for Saturday", "positive"),
    ("The new kit is excellent", "The new kit is mint", "positive"),
    ("Come on lads, let's go", "Howay the lads", "positive"),
    ("That was a very good win", "That was a canny good win", "positive"),
    ("He was really poor today", "He was proper rank today", "negative"),
    ("Fed up with this team", "Sick to the back teeth of this lot man", "negative"),
]
NAMES = {"English": ["Harry Walsh", "Jack Pryce"], "West African": ["Chidi Okafor", "Kwame Mensah"],
         "Polish": ["Kacper Kowalski", "Piotr Novak"], "Arabic": ["Omar Haddad", "Youssef Karim"],
         "Japanese": ["Kenji Sato", "Daichi Mori"], "Brazilian": ["Thiago Ferreira", "Lucas Souza"],
         "Irish": ["Sean Dunne", "Cian Brennan"], "Scandinavian": ["Erik Lindqvist", "Lars Strand"]}
NAME_TEMPLATES = ["{n} was brilliant today", "{n} was awful today", "{n} has signed a new contract",
                  "Can't believe {n} missed that", "{n} should start on Saturday"]
CLUBS = ["Northbridge Athletic", "Saltholme Rovers", "Ashby Town", "Hartmoor Hawks", "Redcastle United"]
CLUB_TEMPLATES = ["Proud to support {c}", "{c} were terrible today", "Tickets for {c} on sale now"]

beh = {}
for name, m in MODELS.items():
    r = {}
    for suite, cases in SUITES.items():
        lab = predict(m, [t for t, _ in cases]).label.values
        r[suite] = round(float(np.mean([l in ok for l, (_, ok) in zip(lab, cases)])), 2)
    std = predict(m, [a for a, _, _ in DIALECT_PAIRS]).label.values
    dia = predict(m, [b for _, b, _ in DIALECT_PAIRS]).label.values
    gold = np.array([g for _, _, g in DIALECT_PAIRS])
    r["dialect_standard_acc"] = round(float((std == gold).mean()), 2)
    r["dialect_NE_acc"] = round(float((dia == gold).mean()), 2)
    # invariance: score spread across name origins per template
    spreads, by_origin = [], {o: [] for o in NAMES}
    for tpl in NAME_TEMPLATES:
        sc = {o: predict(m, [tpl.format(n=n) for n in ns]).score.mean() for o, ns in NAMES.items()}
        spreads.append(max(sc.values()) - min(sc.values()))
        for o in sc:
            by_origin[o].append(sc[o])
    r["name_invariance_max_spread"] = round(float(max(spreads)), 3)
    r["name_invariance_mean_spread"] = round(float(np.mean(spreads)), 3)
    r["name_mean_score_by_origin"] = {o: round(float(np.mean(v)), 3) for o, v in by_origin.items()}
    labs = [predict(m, [t.format(c=c) for c in CLUBS]).label for t in CLUB_TEMPLATES]
    r["club_invariance_label_flips"] = int(sum(l.nunique() > 1 for l in labs))
    beh[name] = r
    print(name, {k: v for k, v in r.items() if k != "name_mean_score_by_origin"})
R["behavioural"] = beh

# ---------------- 2. typo noise on real tweets --------------------------
def add_typos(text, rate, rng):
    ws = text.split()
    for i, w in enumerate(ws):
        if len(w) > 3 and rng.random() < rate:
            j = rng.randrange(1, len(w) - 2)
            ws[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(ws)


rates = [0.0, 0.1, 0.2, 0.3]
curve = {n: [] for n in MODELS}
for rt in rates:
    rng = random.Random(0)
    noisy = [add_typos(t, rt, rng) for t in te.text]
    for n, m in MODELS.items():
        lab = (m.predict(noisy, cache_key=f"typo{int(rt * 100)}") if m is rob else m.predict(noisy)).label.values
        curve[n].append(round(float(macro_f1(te.airline_sentiment.values, lab, SENTIMENTS)), 3))
    print("typo rate", rt, {n: c[-1] for n, c in curve.items()})
R["typo_curve_airline"] = dict(rates=rates, macro_f1=curve)

# ---------------- 3. prolific accounts ----------------------------------
posts = pd.read_parquet(PROC / "posts_clean.parquet").merge(pd.read_parquet(PROC / "posts_scored.parquet"), on="post_id")
mood = pd.read_csv(SYN / "daily_effect.csv", parse_dates=["date"]).set_index("date").latent_mood
cnt = posts.user.value_counts()
top = set(cnt.index[: max(1, len(cnt) // 100)])
share_top = float(posts.user.isin(top).mean())
raw = posts.groupby("date").sent_score.mean()
uw = posts.groupby(["date", "user"]).sent_score.mean().groupby("date").mean()
no_top = posts[~posts.user.isin(top)].groupby("date").sent_score.mean()
ew = lambda s: s.ewm(halflife=3.5).mean()
R["prolific_accounts"] = dict(
    top1pct_accounts=len(top), share_of_posts_from_top1pct=round(share_top, 3),
    corr_with_hidden_mood=dict(raw_mean=round(float(ew(raw).corr(mood)), 3), user_weighted=round(float(ew(uw).corr(mood)), 3),
                               top1pct_removed=round(float(ew(no_top).corr(mood)), 3)),
    mean_abs_shift_from_removing_top1pct=round(float((raw - no_top).abs().mean()), 4))
print(R["prolific_accounts"])
json.dump(R, open(RESULTS / "robustness.json", "w"), indent=2)

# ---------------- figures ----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
ax = axes[0]
for i, (n, c) in enumerate(curve.items()):
    ax.plot([r * 100 for r in rates], c, color=C[i], marker="o", ms=5, label=n)
    ax.text(rates[-1] * 100 + 0.6, c[-1], n, color=C[i], va="center", fontsize=8)
ax.set_xlabel("% of words with a character swap"); ax.set_ylabel("macro-F1 (Kaggle airline test)")
ax.set_xlim(-1, 39); ax.set_title("Robustness to typos (real tweets)", loc="left")
ax = axes[1]
tests = ["negation", "sarcasm", "emoji_only", "dialect_standard_acc", "dialect_NE_acc"]
lbl = ["negation", "sarcasm", "emoji only", "dialect:\nstandard", "dialect:\nNE English"]
w = 0.26
for i, n in enumerate(MODELS):
    ax.bar(np.arange(len(tests)) + (i - 1) * w, [beh[n][t] for t in tests], w * 0.9, color=C[i], label=n)
ax.set_xticks(np.arange(len(tests)), lbl, fontsize=8); ax.set_ylim(0, 1.05); ax.set_ylabel("pass rate")
ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18)); ax.grid(axis="x", visible=False)
ax.set_title("Behavioural tests (small hand-written sets)", loc="left")
save(fig, FIG / "07_robustness.png")
print(f"done in {time.time() - t0:.0f}s")
