"""Step 2: ingestion with privacy by design. This runs before any modelling.

raw posts --> drop fields we don't need (data minimisation)
          --> replace handles with keyed pseudonyms (HMAC)
          --> scrub emails / phone numbers / URLs / @mentions from the text
          --> flag likely spam / ticket-tout bots with simple, auditable rules
          --> data/processed/posts_clean.parquet  (the only file later steps read)
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from fansent.config import SYN, PROC, RESULTS
from fansent.privacy import scrub, find_pii, pseudonymise

raw = pd.read_parquet(SYN / "posts_raw.parquet")
n_pii_before = int(raw.text.map(lambda t: bool(find_pii(t))).sum())

clean = pd.DataFrame({
    "post_id": raw.post_id,
    "timestamp": raw.timestamp,
    "date": raw.timestamp.dt.normalize(),
    "source": raw.source,
    "user": raw.author_handle.map(pseudonymise),
    "text": raw.text.map(scrub),
})
# ground-truth columns are kept separately: they exist only because the data is synthetic
truth = raw[["post_id", "true_sentiment", "true_emotion", "true_topic", "is_spam",
             "sarcastic", "negation", "dialect", "pii"]]

# spam rule: a link placeholder plus a selling / clickbait word. Kept simple and auditable on purpose.
clean["spam_flag"] = clean.text.str.contains("<URL>") & clean.text.str.contains(
    r"\b(?:DM|message me|tickets|WIN|click)\b", case=False, regex=True)
n_pii_after = int(clean.text.map(lambda t: bool(find_pii(t))).sum())

clean.to_parquet(PROC / "posts_clean.parquet", index=False)
truth.to_parquet(PROC / "posts_truth.parquet", index=False)

sv = pd.read_csv(SYN / "survey_raw.csv")
sv["comment"] = sv.comment.map(scrub)
sv.to_csv(PROC / "survey_clean.csv", index=False)

tp = int((clean.spam_flag & truth.is_spam).sum())
report = dict(posts=len(clean), raw_posts_with_pii=n_pii_before, clean_posts_with_pii=n_pii_after,
              distinct_pseudonyms=int(clean.user.nunique()),
              spam_precision=round(tp / max(1, clean.spam_flag.sum()), 3),
              spam_recall=round(tp / max(1, truth.is_spam.sum()), 3))
json.dump(report, open(RESULTS / "privacy_ingest.json", "w"), indent=2)
print(json.dumps(report, indent=2))
print("example before:", raw.text[raw.pii].iloc[0])
print("example after: ", clean.text[raw.pii].iloc[0])
