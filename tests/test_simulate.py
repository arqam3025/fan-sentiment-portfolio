import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
from fansent.config import FOOTBALL
from fansent.simulate import simulate
from fansent.pipeline import daily_signals


def test_worlds_share_posts_and_differ_only_in_sales():
    out = simulate(FOOTBALL, seed=3, n_seasons=1, post_rate=0.2)
    e, p = out["worlds"]["effect"]["daily"], out["worlds"]["placebo"]["daily"]
    assert (e.latent_mood.values == p.latent_mood.values).all()
    assert (e.points.fillna(-1).values == p.points.fillna(-1).values).all()
    assert not np.allclose(e.shop_sales, p.shop_sales)          # mood effect only in "effect"
    assert out["posts"].true_sentiment.isin(["negative", "neutral", "positive"]).all()
    assert len(out["worlds"]["effect"]["matches"]) == 23


def test_daily_signals_one_row_per_day():
    out = simulate(FOOTBALL, seed=4, n_seasons=1, post_rate=0.2)
    pt = out["posts"].assign(date=lambda d: d.timestamp.dt.normalize(), user=lambda d: d.author_handle,
                             sent_score=0.0, sent_label="neutral", topic=lambda d: d.true_topic)
    for e in ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]:
        pt[f"emo_{e}"] = 1 / 7
    sig = daily_signals(pt)
    assert sig.index.is_unique and (sig.n_posts > 0).all()
