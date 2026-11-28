# Likely interview questions, with answers

Answers use the numbers in `results/`. Rerun `walkthrough.py` before an
interview to refresh them. Where a question touches experience I don't have,
the answer says so plainly.

---

## A. The project in brief

**Q1. Summarise your project in 30 seconds.**
> I built a small end-to-end version of the framework in the advert. I
> couldn't use real club data, so I simulated a club where I know the truth,
> including a placebo world where sentiment has no effect on sales. I validated
> the language models on real, human-labelled tweets from Kaggle. The main
> finding is that results confound everything. The standard Granger test
> "finds" a sentiment effect even in the placebo world, at p = 2e-16. With
> results controlled and out-of-sample testing, sentiment improves next-day
> shop-sales forecasts by 9% where the effect exists and gives no gain where it
> doesn't. The weak spots are sarcasm, emotion detection and small match-level
> samples, and that's where I'd focus the PhD.

**Q2. Why synthetic data? Isn't that a weakness?**
> It is a limitation, and I treat it as one. But it buys something real data
> can't: ground truth for the causal question. With real data I could never
> tell whether a significant result was real or confounded. In the simulator I
> can, and that showed the standard test produces false positives. Where
> synthetic data is weakest, in text realism, I used real Kaggle tweets, and the
> README flags the 1.00 score of a model trained on fan posts as template
> memorisation.

**Q3. What was the most surprising result?**
> Two things. The "Sentiment" labels in the Kaggle World Cup dataset agree with
> the RoBERTa model at κ = 0.995, so they were produced by that model and are
> useless for evaluating it. And unsupervised topic models grouped posts by
> tone as much as by subject: angry posts about the manager sat next to angry
> posts about the result. That's why I separated discovery (BERTopic) from
> monitoring (zero-shot themes the club defines).

**Q4. What would you do differently with more time?**
> Annotate real posts, ideally a few thousand club-related ones with sarcasm
> marked, then fine-tune and compare against the zero-shot baselines. Add a
> ticket nowcast during the sales window rather than a forecast at window open.
> Run several simulation seeds to get a spread on the forecasting gains.

## B. NLP methods

**Q5. Why did the TF-IDF model beat RoBERTa on the airline tweets?**
> It was trained on about 11,700 labelled tweets from the same domain, while
> RoBERTa was used zero-shot. In-domain supervision is powerful, and airline
> complaints have a strong vocabulary ("delayed", "cancelled", "hold"). The
> trade-off appears under transfer. The TF-IDF model trained on fan posts
> scores 0.37 on airline tweets, while RoBERTa stays at 0.73. For a club with no
> labels, zero-shot is the starting point. Once a few thousand labels exist,
> fine-tune the transformer and keep TF-IDF as a baseline.

**Q6. Why macro-F1 and not accuracy?**
> Class imbalance. The airline test set is 63% negative, so predicting
> "negative" every time gives 63% accuracy but a macro-F1 of about 0.26.
> Macro-F1 weights each class equally, so the minority classes (neutral,
> positive) count.

**Q7. How does a transformer handle negation where TF-IDF doesn't?**
> Self-attention builds each token's representation from its context, so "bad"
> in "not bad" is represented differently from "bad" alone. TF-IDF unigrams
> can't see that. Bigrams catch "not bad", but not "not at all bad". On my
> negation test RoBERTa passed 6 of 6 and TF-IDF 2 of 6.

**Q8. Why does every model fail on sarcasm?**
> Sarcasm says the opposite of its surface words, and the cue is usually
> context: knowing the team just lost 3-0. Models that read one post in
> isolation can't see that. Fixes: annotated sarcasm data, adding context such
> as the match result to the input, or a dedicated sarcasm classifier. It
> matters because sarcastic posts are angry ones, so the errors are biased,
> not random.

**Q9. Explain BERTopic.**
> Embed each document with a sentence transformer. Reduce the dimension with
> UMAP, which preserves local neighbourhoods. Cluster with HDBSCAN, which finds
> dense regions, chooses the number of clusters, and labels sparse points as
> outliers. Then describe each cluster with class-based TF-IDF: words frequent
> in the cluster and rare elsewhere. Compared with LDA, it works on short text
> because it uses semantic embeddings, not word co-occurrence.

**Q10. How did you evaluate topic models?**
> On synthetic data, against known topics with NMI and ARI. Both ignore
> cluster numbering. ARI is stricter about matching cluster sizes. I also
> measured how many posts got the right *named* topic after naming clusters with
> a keyword dictionary. On real data there's no ground truth, so I'd use topic
> coherence, topic diversity and human judgement on samples.

**Q11. Is zero-shot theme assignment still topic modelling?**
> It's closer to classification. But the club has questions it must monitor,
> pricing for example, and unsupervised clustering can split or merge those
> unpredictably. So I keep both: BERTopic finds new themes, and zero-shot
> assignment tracks the known ones consistently. The theme set should be chosen
> using a small annotated sample, not the full ground truth, and the README says
> so.

**Q12. How reliable is the emotion model?**
> Not very. Macro-F1 is 0.42 zero-shot. Surprise is recognised well (0.75),
> but anger is confused with disgust and sadness, and joy is often called
> neutral. Ekman's categories also may not fit football. Pride, anxiety,
> frustration and hope may matter more. I'd report emotion trends only in
> aggregate, with that caveat.

## C. Time series and causality

**Q13. What does Granger causality actually test?**
> Whether past values of X improve the prediction of Y beyond past values of Y
> and the controls. It's a nested F-test on the lag coefficients. It shows
> predictive usefulness, not causation, and it is only as good as the controls.
> My placebo world is a demonstration of that: without results in the controls,
> the test reports p = 2e-16 for an effect that doesn't exist.

**Q14. What about stationarity?**
> Granger tests assume stationary series. Log sales have a trend and strong
> weekly and annual seasonality, so I included a trend, day-of-week and month
> dummies, and lagged sales. Sentiment is mean-reverting by construction. On
> real data I'd run ADF/KPSS tests and difference if needed.

**Q15. Why local projections instead of a VAR?**
> A VAR imposes one dynamic model on all horizons, so mistakes at short lags
> carry into the long-run impulse responses. Local projections estimate a
> separate regression for each horizon h. They are more robust to
> misspecification and easy to add controls to. The cost is wider confidence
> intervals. I use HAC standard errors because the overlapping horizons make the
> residuals autocorrelated.

**Q16. How do you know the forecast improvement isn't luck?**
> Three things. It's out of sample: refit monthly on past data only, 730 test
> days. The Diebold–Mariano test on the absolute-error differences uses a HAC
> variance (p = 4e-6). And a moving-block bootstrap with 7-day blocks gives
> a 95% CI of £49–115 for the MAE reduction. And the same features give no gain
> in the placebo world. That last point is the strongest evidence.

**Q17. Why did sentiment make placebo forecasts slightly worse (−3.5%, not significant)?**
> The features carry no signal there, so they only add estimation variance.
> Ridge shrinks them, but not to zero. That's a useful reminder that adding
> data sources has a cost, and every addition should face an out-of-sample test
> against a baseline.

**Q18. Why didn't sentiment help the per-match ticket forecast?**
> Two reasons. The forecast is made when sales open, three weeks before the
> match, and mood three weeks ahead is mostly unpredictable: even the true
> hidden mood didn't help. And there are only 46 test matches, so the CI on any
> gain spans about ±60 tickets. A nowcast during the window, using tickets sold
> so far plus current sentiment, is the useful version. More clubs or seasons
> would supply the data.

**Q19. How would you get closer to causal claims on real data?**
> Use events as natural experiments. A price announcement is a sharp,
> exogenous-looking shock to grievance, so difference-in-differences across
> stands or ticket types, or synthetic control across clubs, could estimate its
> effect. Late penalty decisions are close to random and could identify the
> effect of mood shocks via regression-discontinuity-style comparisons. All of
> this would need preregistration and sensitivity analysis.

**Q20. What's measurement error doing here?**
> A sentiment model is a noisy measurement of mood. Classical measurement error
> biases regression coefficients towards zero. In my results, RoBERTa
> sentiment correlates 0.86 with mood, and even true labels only 0.87, because
> of posting noise. That's why text signals recover only a little over half of the
> forecasting gain the hidden mood gives (9.2% against 16.7%).

## D. Pipeline, tool, robustness

**Q21. What makes the pipeline "near real time"?**
> The daily aggregation is a pure function of a batch of posts. The same code
> backfills history or processes one new day, and a replay test checks the two
> agree exactly. In production: a scheduled job pulls new posts from a licensed
> API, scrubs and scores them on a GPU or a batch endpoint, appends a row, and
> the dashboard reads it. The models are small enough for this: about 29k posts
> scored in a few minutes on a laptop GPU.

**Q22. How would you monitor the deployed model?**
> Track the share of low-confidence predictions (that panel is in the
> dashboard), shifts in vocabulary, and the class distribution. The key one is
> regular re-annotation of a random sample to measure live accuracy. Retrain
> when accuracy drops below an agreed threshold.

**Q23. What did the bias tests show?**
> Every model loses accuracy on North-East dialect: RoBERTa falls from 1.00 to
> 0.62 on paired sentences with the same meaning. Scores move by up to 0.19
> when only a player's name changes, and by up to 0.47 for TF-IDF. These are
> small hand-written sets, so they flag problems rather than measure them. For
> a Teesside club, dialect is a concrete fairness issue.

**Q24. A few accounts post half the content. What do you do?**
> Weight each account once per day, filter obvious spam and bots, and report
> how concentrated posting is. In my simulation removing the top 1% barely
> changed the trend, because their biases were constant. Coordinated
> campaigns wouldn't be constant. Surveys, which reach a broader sample, are
> the check on social data.

## E. Ethics and governance

**Q25. Public posts are public. Why do you need GDPR measures?**
> Under UK GDPR, public personal data is still personal data. You still need a
> lawful basis, transparency and minimisation. Posts can reveal special
> category data such as health, religion or politics. Large-scale monitoring is
> a trigger for a DPIA. So: legitimate-interests assessment, DPIA, privacy
> notice, official APIs within platform terms, aggregate-only outputs.

**Q26. Is a hashed username anonymous?**
> No, it's pseudonymous. With an unsalted hash, anyone can hash a list of
> known handles and match them. I use a keyed HMAC with the key stored
> separately, but legally it's still personal data. Only aggregates with small
> cells suppressed are treated as anonymous.

**Q27. How could this tool be misused?**
> Identifying and punishing critics, or pricing that exploits emotional
> attachment, for example raising prices when mood is high. The design has no
> per-person views. I'd want a governance board to agree permitted uses before
> deployment.

## F. Fit, and questions I should answer carefully

**Q28. Why this PhD?**
> It combines the NLP and time-series methods I enjoy with a question that has
> a real decision attached, and with a partner club that can provide data no
> one else has. The hardest parts, confounding, measurement error and
> robustness, are research problems rather than engineering ones. *(Put this in
> my own words.)*

**Q29. Do you have experience with NLP in industry or with sports analytics?**
> Answer honestly: no industry NLP or sports-analytics experience. Point to
> what I do have: strong Python and machine learning, previous research-style
> projects (the fermentation portfolio), and this project as evidence I can pick
> up a new domain and handle it carefully. Don't overstate.

**Q30. PhDs often involve teaching or presenting. Have you done that?**
> Answer honestly: no formal teaching, mentoring or presenting experience yet.
> Say I'm keen to do it, and that writing the walkthrough and 30-second
> summaries for my projects is how I practise explaining technical work simply.
> Don't invent experience.

**Q31. How did you build this? Did you use AI tools?**
> Answer truthfully, as you would anyway, and be ready to explain and defend
> every design choice in this document without notes. Reading METHODS.md and
> rerunning `walkthrough.py` before the interview is the preparation.

**Q32. What questions would you ask the supervisor?**
- What data can Middlesbrough FC share, at what granularity (transactions or
  daily aggregates), and under what agreement?
- Is there scope to annotate club-specific posts, and is there budget for
  annotation?
- How does the club want to use the insight: pricing, communications, fan
  engagement? This shapes the ethics.
- Are there other partner clubs or events for the transferability work?
