"""Step 4: topic modelling. What are fans talking about, and when?

Compared against the synthetic ground-truth topics (NMI / ARI):
  * LDA: bag-of-words probabilistic topic model (classical baseline)
  * BERTopic (HDBSCAN): sentence embeddings -> UMAP -> density clustering -> c-TF-IDF
  * BERTopic (k-means, k=7): same, but a fixed number of clusters

Topics are named from their top c-TF-IDF words with a small, editable keyword
dictionary. That is the human-in-the-loop step an analyst would do; ground
truth is never used for naming. BERTopic is also run on real Kaggle World Cup
tweets to show what it finds in real text.
"""
import sys, pathlib, json, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics import normalized_mutual_info_score as nmi, adjusted_rand_score as ari
from sklearn.cluster import KMeans

from fansent.config import PROC, RESULTS, FIG, KAGGLE, EMBED_MODEL, FOOTBALL, SEED
from fansent.plotstyle import plt, save, C, GREY

t0 = time.time()
posts = pd.read_parquet(PROC / "posts_clean.parquet").merge(pd.read_parquet(PROC / "posts_truth.parquet"), on="post_id")
posts = posts[~posts.spam_flag].reset_index(drop=True)
docs = posts.text.tolist()
names = [w.lower() for w in FOOTBALL["players"] + FOOTBALL["signings"] + FOOTBALL["managers"] + FOOTBALL["opponents"]
         + FOOTBALL["rivals"] for w in w.split()]
STOP = list(ENGLISH_STOP_WORDS | set(names) | {"user", "url", "email", "phone", "nbafc", "like", "man", "canny",
                                               "proper", "just", "honest", "opinion", "thoughts", "long", "post", "sorry"})

# Keyword dictionary used to name discovered topics (editable, domain knowledge, not ground truth)
NAMING = {
    "pricing": ["price", "prices", "season", "ticket", "afford", "renewing", "renewal", "freeze", "board", "loyal", "pricing"],
    "manager": ["manager", "sacked", "tactics", "trust", "appointment", "press", "dressing", "conference", "unveiled"],
    "transfers": ["signed", "window", "sell", "signing", "business", "linked", "reports", "spotted", "striker", "ambition"],
    "matchday": ["queue", "queued", "trains", "pie", "toilets", "turnstiles", "atmosphere", "parmo", "gates", "parking", "food", "fan", "zone", "singing"],
    "shop": ["kit", "shirt", "shop", "polyester", "retro", "sizes", "launch", "away"],
    "ownership": ["owner", "invest", "finances", "accounts", "protest", "ownership", "forum", "training"],
    "match": ["win", "lost", "defeat", "points", "ref", "goal", "performance", "lads", "team", "starts", "time", "half", "kick"],
}


def name_topic(words):
    scores = {k: sum(w in v for w in words) for k, v in NAMING.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"


R = {}
# ---------------- LDA ----------------------------------------------------
cv = CountVectorizer(stop_words=STOP, min_df=5, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
X = cv.fit_transform(docs)
lda = LatentDirichletAllocation(n_components=7, random_state=SEED, learning_method="batch", max_iter=30)
theta = lda.fit_transform(X)
lda_topic = theta.argmax(1)
vocab = np.array(cv.get_feature_names_out())
lda_words = {k: vocab[np.argsort(-lda.components_[k])[:10]].tolist() for k in range(7)}
R["LDA"] = dict(nmi=round(nmi(posts.true_topic, lda_topic), 3), ari=round(ari(posts.true_topic, lda_topic), 3),
                topics={k: dict(name=name_topic(w), top_words=w) for k, w in lda_words.items()})
print("LDA", R["LDA"]["nmi"], R["LDA"]["ari"])

# ---------------- embeddings (cached) ------------------------------------
from sentence_transformers import SentenceTransformer
emb_f = PROC / "cache" / "posts_embeddings.npy"
emb_f.parent.mkdir(exist_ok=True)
st = SentenceTransformer(EMBED_MODEL, device="cpu")
if emb_f.exists() and np.load(emb_f).shape[0] == len(docs):
    emb = np.load(emb_f)
else:
    print("embedding posts ...")
    emb = st.encode(docs, batch_size=128, show_progress_bar=False, normalize_embeddings=True)
    np.save(emb_f, emb)

from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN


def run_bertopic(cluster_model, label):
    umap = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED)
    tm = BERTopic(embedding_model=st, umap_model=umap, hdbscan_model=cluster_model,
                  vectorizer_model=CountVectorizer(stop_words=STOP, min_df=5, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b"),
                  calculate_probabilities=False)
    topics, _ = tm.fit_transform(docs, emb)
    topics = np.array(topics)
    info = {}
    for tid in sorted(set(topics)):
        if tid == -1:
            continue
        words = [w for w, _ in tm.get_topic(tid)][:10]
        info[int(tid)] = dict(name=name_topic(words), size=int((topics == tid).sum()), top_words=words)
    named = np.array([info[t]["name"] if t in info else "outlier" for t in topics])
    keep = topics != -1
    res = dict(n_topics=len(info), outlier_share=round(float((~keep).mean()), 3),
               nmi=round(nmi(posts.true_topic, topics), 3), ari=round(ari(posts.true_topic, topics), 3),
               nmi_non_outliers=round(nmi(posts.true_topic[keep], topics[keep]), 3),
               named_topic_accuracy=round(float((named == posts.true_topic.values).mean()), 3), topics=info)
    print(label, {k: v for k, v in res.items() if k != "topics"})
    return res, named, tm


R["BERTopic_HDBSCAN"], _, _ = run_bertopic(HDBSCAN(min_cluster_size=60, min_samples=10, prediction_data=True), "BERTopic HDBSCAN")
R["BERTopic_KMeans7"], named_km, _ = run_bertopic(KMeans(n_clusters=7, random_state=SEED, n_init=10), "BERTopic KMeans")
lda_named = np.array([R["LDA"]["topics"][k]["name"] for k in lda_topic])
R["LDA"]["named_topic_accuracy"] = round(float((lda_named == posts.true_topic.values).mean()), 3)

# ---------------- zero-shot themes (monitoring, not discovery) -----------
# A club usually knows the themes it must track. Each post goes to the nearest
# theme description in embedding space, the same idea as BERTopic's zero-shot mode.
THEMES = {
    "match": ["the match result, goals and the team's performance", "the referee and VAR decisions",
              "nervous about the next game"],
    "pricing": ["ticket prices and the cost of a season ticket", "season ticket renewal and price rises"],
    "manager": ["the manager, their tactics and team selection", "sacking or appointing a new manager"],
    "transfers": ["the transfer window, signing and selling players"],
    "matchday": ["matchday experience at the stadium: queues, food, toilets, trains and atmosphere"],
    "shop": ["the club shop, the new kit and replica shirts"],
    "ownership": ["the club owner, the board, club finances and investment"],
}
labels, protos = zip(*[(k, d) for k, ds in THEMES.items() for d in ds])
P = st.encode(list(protos), normalize_embeddings=True)
sims = emb @ P.T
zs = np.array(labels)[sims.argmax(1)]
R["ZeroShot_themes"] = dict(nmi=round(nmi(posts.true_topic, zs), 3), ari=round(ari(posts.true_topic, zs), 3),
                            named_topic_accuracy=round(float((zs == posts.true_topic.values).mean()), 3),
                            per_theme_recall={t: round(float((zs[posts.true_topic.values == t] == t).mean()), 3)
                                              for t in THEMES})
print("Zero-shot themes", {k: v for k, v in R["ZeroShot_themes"].items()})

# the pipeline uses the zero-shot themes (best named-topic accuracy here; on real data this
# choice would be made on a small hand-annotated sample, never on the full ground truth)
named_km_unsup = named_km
named_km = zs
pd.DataFrame({"post_id": posts.post_id, "topic": zs}).to_parquet(PROC / "posts_topics.parquet", index=False)

# ---------------- real data: BERTopic on Kaggle World Cup tweets ---------
fifa = pd.read_csv(KAGGLE / "fifa_wc2022_tweets.csv")["Tweet"].dropna()
fifa = fifa.sample(min(8000, len(fifa)), random_state=SEED).str.replace(r"http\S+|@\w+", " ", regex=True).tolist()
print("BERTopic on real World Cup tweets ...")
tm_real = BERTopic(embedding_model=st, umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine",
                                                       random_state=SEED),
                   hdbscan_model=HDBSCAN(min_cluster_size=40, min_samples=10, prediction_data=True),
                   vectorizer_model=CountVectorizer(stop_words="english", min_df=5, ngram_range=(1, 2)))
rt, _ = tm_real.fit_transform(fifa)
rt = np.array(rt)
R["real_fifa_bertopic"] = dict(
    n_docs=len(fifa), n_topics=int(len(set(rt)) - (1 if -1 in rt else 0)), outlier_share=round(float((rt == -1).mean()), 3),
    top_topics=[dict(size=int((rt == t).sum()), words=[w for w, _ in tm_real.get_topic(t)][:8])
                for t in pd.Series(rt[rt != -1]).value_counts().index[:10]])
for t in R["real_fifa_bertopic"]["top_topics"]:
    print("   ", t["size"], t["words"])
json.dump(R, open(RESULTS / "topics.json", "w"), indent=2)

# ---------------- figure: weekly topic share with events ----------------
daily = pd.read_csv(PROC.parent / "synthetic" / "daily_effect.csv", parse_dates=["date"])
df = pd.DataFrame({"week": posts.date.dt.to_period("W").dt.start_time, "topic": named_km})
share = pd.crosstab(df.week, df.topic, normalize="index")
fig, ax = plt.subplots(figsize=(11, 3.6))
for i, t in enumerate(["pricing", "manager", "transfers", "shop"]):
    if t in share:
        ax.plot(share.index, share[t], color=C[i], lw=1.6, label=t)
for _, e in daily[daily.events.fillna("").str.contains("price|sacking")].iterrows():
    ax.axvline(e.date, color=GREY, lw=0.8, ls="--")
    lab = [x.replace("price_announcement_", "price +").replace("pct", "%") for x in e.events.split(";") if x][-1]
    ax.text(e.date, ax.get_ylim()[1] * 0.98, lab + " ", rotation=90, fontsize=7, color=GREY, va="top", ha="right")
ax.set_ylabel("share of weekly posts"); ax.legend(ncol=4, loc="upper left", fontsize=8)
ax.set_title("Theme share over time (zero-shot themes). Dashed lines: price announcements and sackings", loc="left")
save(fig, FIG / "04_topics_over_time.png")
print(f"done in {time.time() - t0:.0f}s")
