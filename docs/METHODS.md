# Methods, explained so I can defend them

Each section covers what the method is, why I used it, what it assumes, and
how it can mislead.

---

## 1. The simulator and the placebo world

**What.** A daily simulation of three seasons for a fictional club. Results
come from a Poisson goals model driven by team strength. Fan *mood* is a
latent AR(1) process: `mood_t = 0.95·mood_{t-1} + shocks`. The shocks are
*surprise* (points minus pre-match expected points), signings, sackings and the
kit launch. A separate *price grievance* state jumps when prices rise and decays
with a half-life of about 4 weeks. Posts are generated from mood + a per-user
bias + a topic term + noise. Sales depend on the calendar, results, and in the
effect world on yesterday's mood and grievance.

**Why surprise rather than results?** Fans adjust expectations. Beating a top
side moves mood more than beating the bottom side. Expected points come from
the same Poisson model as the results, so they are exactly what a bookmaker's
odds would give.

**Why a placebo world?** Results drive both sentiment and sales, so sentiment
will *correlate* with sales even when it has no effect of its own. The placebo
world keeps everything identical (same posts, same results, same noise) but sets
the mood → sales coefficients to zero. Any "effect" a method finds there is a
false positive. It is a negative control, as in a lab experiment.

**Limitation.** I wrote the causal structure, so the analysis recovers what I
put in. The value is in showing *which methods* recover it reliably, and
which ones produce false positives.

## 2. Sentiment models

| Model | How it works | Strength | Weakness |
|---|---|---|---|
| **VADER** | Hand-built lexicon of word valences, plus rules for negation, intensifiers ("very"), capitals and "but" | No training, fast, transparent | Doesn't know football language. "Robbed", "clinical" or "worldie" aren't scored correctly, and there's no context |
| **TF-IDF + logistic regression** | Text → sparse vector of word 1–2-grams and character 2–5-grams, weighted by term frequency × inverse document frequency. A linear classifier on top, with balanced class weights | Strong when in-domain labels exist. Coefficients are inspectable. Character n-grams help with typos | Needs labels. Learns surface words, so it transfers badly to new domains |
| **RoBERTa (cardiffnlp/twitter-roberta-base-sentiment-latest)** | A 125M-parameter transformer pretrained on about 124M tweets, fine-tuned on TweetEval sentiment. Self-attention gives each token a context-dependent representation | Handles context, negation and emojis better. No in-domain labels needed (zero-shot) | Slower. A black box. Trained on generic tweets, not football. Its training data may overlap with public test sets |

**Metric: macro-F1.** The mean of the per-class F1 scores. Accuracy is
misleading under class imbalance: the airline tweets are 63% negative, so
always predicting "negative" scores 63% accuracy but a macro-F1 of about 0.26.
The 95% CIs come from 1,000 bootstrap resamples of the test set.

**Why a chronological split on synthetic posts?** Train on seasons 1–2, test
on season 3. A random split would leak information about events (the same
manager, the same price rise) into training.

## 3. Emotion detection

`j-hartmann/emotion-english-distilroberta-base` predicts Ekman's six basic
emotions plus neutral (anger, disgust, fear, joy, sadness, surprise). It is
used zero-shot and compared with a TF-IDF+LR model trained on the synthetic
labels. Expected confusions: anger ↔ disgust, and surprise, which can be
positive or negative.

**Caveat.** Ekman categories are a convenience, not a settled theory of
emotion. A PhD would probably want a football-specific set (pride, anxiety,
frustration, hope) annotated on club data.

## 4. Topic modelling

- **LDA.** Each document is a mixture of topics, and each topic is a
  distribution over words, with a Dirichlet prior on both. It is fitted on
  word counts. It struggles with short texts, because tweets have too few words
  to estimate a mixture.
- **BERTopic.** Embed each post with a sentence transformer (MiniLM). Reduce to
  5 dimensions with UMAP, which preserves local neighbourhoods. Cluster with
  HDBSCAN, a density-based method that finds the number of clusters itself and
  labels sparse points as outliers. Then describe each cluster with
  **c-TF-IDF**: words frequent in this cluster and rare in the others. I also
  ran k-means (k=7) in place of HDBSCAN. That forces every post into a topic,
  which suits a dashboard.
- **Evaluation.** NMI (normalised mutual information) and ARI (adjusted Rand
  index) against the true synthetic topics. Both are invariant to how the
  clusters are numbered. On real data there is no ground truth, so I'd use
  topic coherence plus human judgement.
- **Naming.** Topics are named by matching top words against a small keyword
  dictionary. This is the human-in-the-loop step, made explicit and
  repeatable.

## 5. The linking pipeline

Posts → scrub PII → pseudonymise → score (sentiment, emotion, topic) →
aggregate by day → join to the club calendar (fixtures, results, sales,
attendance).

Daily features:
- mean net sentiment, P(pos) − P(neg)
- **user-weighted** sentiment: each account counts once per day, which limits
  prolific posters and bots
- emotion shares
- topic shares
- **pricing_neg**: the share of posts that are both about pricing and negative,
  a text-derived grievance signal

These are smoothed with an exponentially weighted moving average (half-life
3.5 days), because daily means from 15–80 posts are noisy.

**Near real time.** `aggregate_day()` is a pure function of one batch of posts.
The batch backfill and the streaming path call the same code, and
`scripts/05` checks that a day-by-day replay matches the batch table exactly.

## 6. Time-series analysis

**Lagged correlation.** corr(sales_t, sentiment_{t−k}). On raw series this is
dominated by shared seasonality and results, so I also compute it on
residuals, after regressing both on calendar and results controls.
Autocorrelated series produce large spurious correlations: this is the
"spurious regression" problem.

**Granger causality (nested F-test).** Does adding lags of sentiment improve
the prediction of sales beyond lags of sales itself?

```
restricted:   y_t = a + Σ b_l y_{t-l} + controls_t + e
full:         y_t = a + Σ b_l y_{t-l} + controls_t + Σ c_l s_{t-l} + e
F-test of H0: all c_l = 0      (l = 1..7)
```

"Granger-causes" means *predictively useful*, not causal. It is run with and
without results in the controls, because the classic bivariate test omits the
confounder. **Assumptions:** stationarity, which I handle with a trend, month
dummies and lags of y; linearity; no omitted common cause. That last one is
exactly what the placebo world tests.

**Local projections (Jordà, 2005).** For each horizon h = 0…14, regress
`log sales_{t+h}` on today's standardised emotion share, plus controls and
lagged sales. The coefficients trace how sales respond over the following days:
an impulse response, without assuming a full VAR model. HAC (Newey–West)
standard errors account for the overlapping horizons. This is how I address
"how emotions influence purchasing *over time*".

**Forecasting.** Ridge regression, with the penalty chosen by internal
cross-validation and standardised features, so coefficients stay stable when
features are correlated. The test is **rolling-origin**: refit on all data
before each month, predict that month, and repeat over seasons 2–3. No future
data is ever used. Feature sets:
1. calendar + results + lagged sales (what a club already has)
2. the same + lagged sentiment signals
3. the same + VADER sentiment (does model quality matter downstream?)
4. the same + the *hidden* mood (a ceiling no real system has)

**Testing the improvement.**
- **Diebold–Mariano test:** is the mean difference in absolute errors zero? It
  uses a HAC variance because forecast errors are autocorrelated.
- **Moving-block bootstrap** (7-day blocks) for a CI on the MAE reduction. An
  ordinary bootstrap would break the autocorrelation and give CIs that are too
  narrow.

**Per-match tickets.** There are only 69 home matches, so the per-match
forecast is very noisy. I report it with wide CIs rather than drop it. It
shows how much data the real question needs.

## 7. Robustness

- **Behavioural testing (CheckList, Ribeiro et al., ACL 2020).** Minimum
  functionality tests (negation, sarcasm, emoji) and invariance tests (a
  prediction shouldn't change when only a player's name or the club changes).
  The sets are small and hand-written, so they detect problems rather than
  measure their size.
- **Noise curves.** Character swaps in 0–30% of words on real tweets.
- **Account concentration.** Recompute daily sentiment without the top 1% of
  accounts and with per-user weighting.

## 8. Measurement error, the link between NLP quality and the analysis

A noisy sentiment model is a noisy measurement of the predictor. In
regression, classical measurement error **attenuates** coefficients towards
zero. A weaker model therefore makes the sentiment → sales link look weaker
than it is. The pipeline computes the same signal from VADER, RoBERTa and the
true labels (the oracle), so this attenuation can be seen directly.
