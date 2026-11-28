"""Step 1: generate the synthetic club world (both 'effect' and 'placebo' versions)."""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from fansent.config import SYN, FOOTBALL
from fansent.simulate import simulate

t0 = time.time()
out = simulate(FOOTBALL)
out["posts"].to_parquet(SYN / "posts_raw.parquet", index=False)
out["survey"].to_csv(SYN / "survey_raw.csv", index=False)
for name, w in out["worlds"].items():
    w["daily"].to_csv(SYN / f"daily_{name}.csv", index=False)
    w["matches"].to_csv(SYN / f"home_matches_{name}.csv", index=False)
p = out["posts"]
print(f"posts: {len(p):,}  users: {p.author_handle.nunique():,}  survey responses: {len(out['survey']):,}")
print(p.true_sentiment.value_counts(normalize=True).round(3).to_dict())
print(p.true_emotion.value_counts(normalize=True).round(3).to_dict())
print(p.true_topic.value_counts(normalize=True).round(3).to_dict())
print("flags:", p[["sarcastic", "negation", "dialect", "pii", "is_spam"]].mean().round(3).to_dict())
for name, w in out["worlds"].items():
    m = w["matches"]
    print(name, "attendance mean", int(m.attendance.mean()), "tickets mean", int(m.tickets_sold.mean()),
          "season tickets", sorted(m.season_tickets.unique()), "sold out", int(m.sold_out.sum()))
d = out["worlds"]["effect"]["daily"]
print("events:", d.events[d.events != ""].tolist())
print("points per season:", d.groupby("season").points.sum().to_dict())
print(f"done in {time.time()-t0:.0f}s")
