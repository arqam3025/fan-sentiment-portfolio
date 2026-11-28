"""Step 3: which sentiment / emotion model should the pipeline use?

A. Real text, human gold labels: Kaggle airline tweets (stratified 80/20 split).
B. Real football text, unverified labels: Kaggle FIFA World Cup 2022 tweets.
   We check how closely the provided labels agree with each model, as a test of
   where the labels came from.
C. Synthetic fan posts, exact labels: trained on seasons 1-2, tested on season 3
   (chronological). Broken down by hard cases (sarcasm, negation, dialect).
D. Emotion: zero-shot DistilRoBERTa against TF-IDF+LR on synthetic posts.
E. Survey: does the sentiment of free-text comments track the 1-10 score?
"""
import sys, pathlib, json, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from fansent.config import KAGGLE, PROC, RESULTS, FIG, SENTIMENTS, EMOTIONS
from fansent.models import VaderScorer, TfidfLR, sentiment_transformer, emotion_transformer
from fansent.evaluation import summary, kappa
from fansent.plotstyle import plt, save, C, INK2

t0 = time.time()
R = {}
vader, roberta = VaderScorer(), sentiment_transformer()

# ---------------- A. airline tweets (human labels) ----------------------
air = pd.read_csv(KAGGLE / "airline_tweets.csv")[["text", "airline_sentiment"]].dropna()
tr, te = train_test_split(air, test_size=0.2, random_state=0, stratify=air.airline_sentiment)
tfidf_air = TfidfLR(SENTIMENTS, "TF-IDF+LR (airline-trained)").fit(tr.text, tr.airline_sentiment)
print("A. airline tweets: scoring test set ...")
R["A_airline"] = {"class_balance": te.airline_sentiment.value_counts(normalize=True).round(3).to_dict()}
preds_air = {}
for m, kw in ((vader, {}), (tfidf_air, {}), (roberta, {"cache_key": "airline_test"})):
    p = m.predict(te.text.tolist(), **kw)
    preds_air[m.name] = p.label.values
    R["A_airline"][m.name] = summary(te.airline_sentiment.values, p.label.values, SENTIMENTS)
    print(f"   {m.name:28s} macro-F1 {R['A_airline'][m.name]['macro_f1']}")

# ---------------- B. FIFA World Cup tweets (unverified labels) ----------
fifa = pd.read_csv(KAGGLE / "fifa_wc2022_tweets.csv")
fifa = fifa[["Tweet", "Sentiment"]].dropna().rename(columns={"Tweet": "text", "Sentiment": "label"})
fifa["label"] = fifa.label.str.lower().str.strip()
fifa = fifa.sample(5000, random_state=0).reset_index(drop=True)   # a 5k sample is plenty for agreement statistics
print(f"B. FIFA tweets: {len(fifa):,} sampled rows, scoring ...")
R["B_fifa"] = {"n": len(fifa), "label_balance": fifa.label.value_counts(normalize=True).round(3).to_dict()}
pf = {"VADER": vader.predict(fifa.text.tolist()).label,
      "RoBERTa-tweets": roberta.predict(fifa.text.tolist(), cache_key="fifa").label,
      "TF-IDF+LR (airline-trained)": tfidf_air.predict(fifa.text).label}
try:
    from textblob import TextBlob
    pol = np.array([TextBlob(t).sentiment.polarity for t in fifa.text])
    pf["TextBlob"] = pd.Series(np.where(pol > 0, "positive", np.where(pol < 0, "negative", "neutral")))
except ImportError:
    pass
R["B_fifa"]["agreement_kappa_with_provided_labels"] = {k: kappa(fifa.label, v) for k, v in pf.items()}
R["B_fifa"]["agreement_accuracy_with_provided_labels"] = {
    k: round(float((fifa.label.values == np.asarray(v)).mean()), 3) for k, v in pf.items()}
print("   kappa vs provided labels:", R["B_fifa"]["agreement_kappa_with_provided_labels"])

# ---------------- C. synthetic fan posts (exact labels) -----------------
posts = pd.read_parquet(PROC / "posts_clean.parquet").merge(pd.read_parquet(PROC / "posts_truth.parquet"), on="post_id")
posts = posts[~posts.spam_flag].reset_index(drop=True)
split = pd.Timestamp("2025-07-01")
trn, tst = posts[posts.date < split], posts[posts.date >= split].reset_index(drop=True)
tfidf_syn = TfidfLR(SENTIMENTS, "TF-IDF+LR (fan-trained)").fit(trn.text, trn.true_sentiment)
print(f"C. synthetic posts: train {len(trn):,} / test {len(tst):,}; scoring all posts with RoBERTa ...")
rob_all = roberta.predict(posts.text.tolist(), cache_key="posts_sent")
models_c = {"VADER": vader.predict(tst.text.tolist()).label.values,
            "TF-IDF+LR (airline-trained)": tfidf_air.predict(tst.text).label.values,
            "TF-IDF+LR (fan-trained)": tfidf_syn.predict(tst.text).label.values,
            "RoBERTa-tweets": rob_all.label.values[posts.date >= split]}
R["C_synthetic"] = {}
slices = {"plain": ~(tst.sarcastic | tst.negation | tst.dialect), "sarcasm": tst.sarcastic,
          "negation": tst.negation, "dialect": tst.dialect, "forum (long)": tst.source == "forum"}
slice_acc = {}
for name, pred in models_c.items():
    R["C_synthetic"][name] = summary(tst.true_sentiment.values, pred, SENTIMENTS)
    slice_acc[name] = {s: round(float((pred[m.values] == tst.true_sentiment.values[m.values]).mean()), 3)
                       for s, m in slices.items()}
    R["C_synthetic"][name]["accuracy_by_slice"] = slice_acc[name]
    print(f"   {name:28s} macro-F1 {R['C_synthetic'][name]['macro_f1']}  slices {slice_acc[name]}")
R["C_synthetic"]["slice_sizes"] = {s: int(m.sum()) for s, m in slices.items()}

# ---------------- D. emotion -------------------------------------------
emo = emotion_transformer()
print("D. emotion: scoring all posts with DistilRoBERTa-emotion ...")
emo_all = emo.predict(posts.text.tolist(), cache_key="posts_emo")
tfidf_emo = TfidfLR(EMOTIONS, "TF-IDF+LR (fan-trained)").fit(trn.text, trn.true_emotion)
emo_pred = {"DistilRoBERTa-emotion (zero-shot)": emo_all.label.values[posts.date >= split],
            "TF-IDF+LR (fan-trained)": tfidf_emo.predict(tst.text).label.values}
R["D_emotion"] = {k: summary(tst.true_emotion.values, v, EMOTIONS) for k, v in emo_pred.items()}
for k in emo_pred:
    print(f"   {k:36s} macro-F1 {R['D_emotion'][k]['macro_f1']}")
cm = confusion_matrix(tst.true_emotion, emo_pred["DistilRoBERTa-emotion (zero-shot)"], labels=EMOTIONS, normalize="true")

# ---------------- E. survey comments vs satisfaction -------------------
sv = pd.read_csv(PROC / "survey_clean.csv")
rs = roberta.predict(sv.comment.tolist(), cache_key="survey").score.values
vs = vader.predict(sv.comment.tolist()).score.values
R["E_survey"] = {"n": len(sv), "spearman_satisfaction_vs_RoBERTa": round(spearmanr(sv.satisfaction, rs)[0], 3),
                 "spearman_satisfaction_vs_VADER": round(spearmanr(sv.satisfaction, vs)[0], 3)}
print("E. survey:", R["E_survey"])

# save scores for the pipeline step
scored = posts[["post_id"]].copy()
scored["sent_label"], scored["sent_score"] = rob_all.label.values, rob_all.score.values
for c in EMOTIONS:
    scored[f"emo_{c}"] = emo_all[f"p_{c}"].values
scored["emo_label"] = emo_all.label.values
scored["vader_score"] = vader.predict(posts.text.tolist()).score.values
scored.to_parquet(PROC / "posts_scored.parquet", index=False)
json.dump(R, open(RESULTS / "model_validation.json", "w"), indent=2)

# ---------------- figures ----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
for ax, key, title in ((axes[0], "A_airline", "Real tweets, human labels (Kaggle airline)"),
                       (axes[1], "C_synthetic", "Synthetic fan posts, season 3 (held out)")):
    names = [n for n in R[key] if isinstance(R[key][n], dict) and "macro_f1" in R[key][n]]
    vals = [R[key][n]["macro_f1"] for n in names]
    lo = [R[key][n]["macro_f1"] - R[key][n]["macro_f1_95ci"][0] for n in names]
    hi = [R[key][n]["macro_f1_95ci"][1] - R[key][n]["macro_f1"] for n in names]
    y = np.arange(len(names))
    ax.barh(y, vals, color=C[0], height=0.55, xerr=[lo, hi], error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    for yi, v in zip(y, vals):
        ax.text(v + 0.03, yi, f"{v:.2f}", va="center", color=INK2)
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlim(0, 1.1); ax.set_title(title, loc="left")
    ax.set_xlabel("macro-F1 (95% bootstrap CI)"); ax.grid(axis="y", visible=False)
save(fig, FIG / "03_sentiment_models.png")

fig, ax = plt.subplots(figsize=(8, 3.6))
sl = list(slices)
w = 0.2
for i, name in enumerate(models_c):
    ax.bar(np.arange(len(sl)) + (i - 1.5) * w, [slice_acc[name][s] for s in sl], w * 0.9, color=C[i], label=name)
ax.set_xticks(np.arange(len(sl)), [f"{s}\n(n={int(slices[s].sum())})" for s in sl])
ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.05); ax.legend(ncol=2, fontsize=8, loc="lower left")
ax.set_title("Synthetic fan posts: accuracy on hard cases", loc="left"); ax.grid(axis="x", visible=False)
save(fig, FIG / "03_hard_cases.png")

fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
for i in range(len(EMOTIONS)):
    for j in range(len(EMOTIONS)):
        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if cm[i, j] > 0.6 else INK2)
ax.set_xticks(range(7), EMOTIONS, rotation=40); ax.set_yticks(range(7), EMOTIONS)
ax.set_xlabel("predicted (zero-shot DistilRoBERTa)"); ax.set_ylabel("true"); ax.grid(False)
ax.set_title("Emotion confusion matrix (row-normalised)", loc="left")
save(fig, FIG / "03_emotion_confusion.png")
print(f"done in {time.time() - t0:.0f}s")
