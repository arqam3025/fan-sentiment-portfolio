# Ethics and data governance note

This note describes how the framework *would* handle real supporter data, and
what this portfolio already does. It is my understanding of UK GDPR and ICO
guidance, not legal advice. On a real project the university's data
protection officer and the club's DPO would sign it off.

## 1. What the data is, legally

| Data | Personal data? | Notes |
|---|---|---|
| Public social posts and forum posts | **Yes.** Public is not the same as free to use | A handle or the text itself can identify a person. Posts can reveal **special category data** (health, religion, politics, sexuality, ethnicity), which needs an Article 9 condition. |
| Pseudonymised posts (keyed hash of the handle) | **Still personal data** | Whoever holds the key can re-identify. The key is kept separately, with restricted access. |
| Survey responses | Yes, if linked to a supporter ID | Consent and a privacy notice at collection. Free text can contain anything. |
| Ticket / shop transactions | Yes, at customer level | The club is controller. The research should only receive aggregates or pseudonymised extracts under a data sharing agreement. |
| Daily aggregates with small cells suppressed | Treated as anonymous | The only level shown in the dashboard. |

## 2. Lawful basis and process

- **Lawful basis:** most likely *legitimate interests* (Art. 6(1)(f)) for
  analysing public posts, backed by a written Legitimate Interests Assessment,
  or *public task / research* for the university side. *Consent* for surveys.
- **DPIA:** required. Large-scale, systematic monitoring of public behaviour
  and possible special category data are both triggers on the ICO list.
- **Transparency:** a privacy notice that says the club analyses public
  conversation in aggregate, and how to object.
- **Platform terms:** collect only through official APIs or licensed data
  providers, within their terms. No scraping that breaks terms of service.
  This portfolio uses only public Kaggle datasets and synthetic data.
- **Data sharing agreement** between club and university covering purpose,
  retention, security and publication rules.
- **Ethics approval** from the university research ethics committee before any
  real data is touched.

## 3. Privacy by design, as implemented here

| Principle | Implementation |
|---|---|
| Data minimisation | Ingestion keeps only post id, timestamp, source, pseudonymous user and text. Raw handles are dropped (`scripts/02_ingest_privacy.py`). |
| Pseudonymisation | `HMAC-SHA256(secret key, handle)`. A plain hash could be reversed by hashing a list of known handles (`fansent/privacy.py`). |
| PII removal | Regexes for emails, URLs, UK mobile numbers and @mentions, with unit tests (`tests/test_privacy.py`). All 1,800 raw posts with PII-like strings were clean afterwards. |
| Aggregation and suppression | The dashboard shows only daily aggregates. Any daily value built from fewer than 10 distinct accounts is blanked, as is any 7-day smoothed value built from fewer than 10 accounts over its 7 days. |
| No individual targeting | No per-user view or score anywhere in the tool. |
| Retention | Proposed: raw text deleted after 90 days, aggregates kept. Not implemented here, since the data is synthetic. |

Regex scrubbing is a first line of defence, not a guarantee. Names in free
text ("my mate Dave Smith"), addresses and unusual formats get through. A real
system would add a named-entity-recognition pass and manual spot checks.

## 4. Bias and fairness risks

1. **Representativeness.** Social media users are not the fanbase. They skew
   younger and more male, and a few accounts post most of the content (in the
   simulation, the top 1% of accounts write a large share of posts; see
   `results/robustness.json`). Mitigations: count each account once per day,
   compare against survey results, and present findings as "online
   conversation", not "supporter opinion".
2. **Dialect.** Models trained mostly on standard or US English can misread
   regional English. "Canny" means *good* in the North East. `scripts/07`
   compares standard and North-East phrasings with the same meaning.
3. **Names and identity.** Sentiment should not change with a player's name or
   origin. `scripts/07` checks how much scores move across names of different
   origins.
4. **Sarcasm and football language** ("we were robbed", "worldie") reduce
   accuracy. Errors are not random: they cluster in angry, ironic posts, which
   are exactly the ones a club cares about.
5. **Automation bias.** A dashboard number looks objective. The tool shows
   model confidence and a drift panel, and is meant to support human decisions,
   not make them.

## 5. Misuse to rule out explicitly

- Identifying or punishing individual critics, or using sentiment to restrict
  access to tickets.
- Pricing that targets emotionally invested fans, for example raising prices
  when the mood is high. This would be legal in many cases but would damage
  trust. A governance board should decide these uses in advance.
- Sharing pseudonymised data with third parties, such as sponsors.

## 6. Robustness and validation commitments

- Models are validated on human-labelled data from the target domain before
  deployment. Here, a public proxy (airline tweets) stands in for annotated
  club posts.
- Pass rates on behavioural tests are reported and rerun when models change.
- Drift is monitored through low-confidence rates and periodic re-annotation
  of a random sample.
- A placebo or negative-control analysis comes before any causal-sounding
  claim.
