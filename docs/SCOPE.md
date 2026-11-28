# Scope recommendation

**PhD:** AI-driven analytical framework to understand football supporter
sentiment and its relationship with ticketing and matchday behaviour
(Teesside University, with Middlesbrough FC).

**Recommended project:** *a small, end-to-end, validated version of the
framework the PhD would build.* It runs from raw posts to a dashboard. The core
question is the PhD's own: does supporter sentiment tell a club anything about
ticket and shop sales that results alone don't?

## Why this scope

1. **One question, end to end, beats many disconnected demos.** A supervisor can
   see the full chain: data → privacy → models → linking → causal-style testing
   → forecasting → tool. They can also see where each link is weak.
2. **Synthetic club data plus real public text.** Real ticketing data is
   commercially sensitive and real fan posts are personal data, so I generate a
   club world where the ground truth is known. I check the models on real,
   human-labelled tweets from Kaggle. Each source covers what the other
   cannot.
3. **A placebo world as a built-in negative control.** The simulator generates
   two versions of the same seasons: one where mood really drives sales, and one
   where it doesn't. A method is only credible if it finds the effect in the
   first and nothing in the second. Analyses on real data cannot offer this
   check.
4. **Doable in a few days on a laptop CPU.** Pretrained models are used
   zero-shot, with no fine-tuning. The full run takes about 30–40 minutes.

## Mapping to the advert

| Advert theme | What the project does | Where |
|---|---|---|
| Sentiment analysis, topic modelling and emotion detection at scale, on social media, forums and questionnaires | VADER, TF-IDF+LR and a pretrained RoBERTa compared on about 29k posts (short social posts and longer forum posts) and on 1,800 survey comments. Zero-shot 7-class emotion model. LDA against BERTopic (HDBSCAN and k-means), scored against known topics. BERTopic also run on real World Cup tweets | `scripts/03`, `scripts/04` |
| Automated pipelines linking unstructured sentiment with structured data (ticket/shop sales, attendance, matchday performance) | One pipeline: scrub → score → daily signals → join to fixtures, results, shop sales, ticket sales and attendance. A day-by-day replay is checked against the batch result | `fansent/pipeline.py`, `scripts/05` |
| How emotions influence purchasing and engagement over time | Lagged correlations, Granger-style nested F-tests with and without results controls, local projections (the response of sales over 14 days to a change in joy or anger), a price-grievance signal from topic × sentiment | `scripts/06` |
| Predictive value | Rolling-origin forecasts of next-day shop sales and per-match ticket sales: results-only model against results + sentiment, with Diebold–Mariano tests and block-bootstrap CIs | `scripts/06` |
| Validated prototype tool for near-real-time insight | Streamlit dashboard: an "as of" replay, alerts, emotion and topic trends, the next home match, model-health (drift) panel, live scoring | `app/dashboard.py` |
| Model robustness | CheckList-style tests (negation, sarcasm, emoji, North-East English dialect, invariance to player names of different origins), typo-noise curves on real tweets, influence of prolific accounts | `scripts/07` |
| Ethical AI and data governance (GDPR) | Data minimisation, keyed pseudonymisation, PII scrubbing with unit tests, small-cell suppression, a governance note covering lawful basis, DPIA, special-category data, platform terms and misuse | `fansent/privacy.py`, `docs/ETHICS.md` |
| Transferability to other sports and events | The same code run on a fictional rugby league club with different vocabulary: zero-shot models against a model trained on football posts | `scripts/08` |

## Deliberately out of scope (and why)

- **Scraping real social media.** It would break platform terms and process
  personal data without a lawful basis. Kaggle datasets are used instead.
- **Fine-tuning transformers.** This would need labelled club data I don't
  have. With real Middlesbrough data, fine-tuning on a few thousand annotated
  posts is the obvious first PhD step.
- **Claims about real fans.** Every effect size in the time-series analysis
  describes the simulator. The project shows the method works and fails in
  known ways. It is not evidence about Middlesbrough supporters.
