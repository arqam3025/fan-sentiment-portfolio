"""Synthetic club world: fixtures, results, latent fan mood, posts, sales, attendance, surveys.

The causal story (the ground truth the analysis tries to recover):

    results  ──►  fan mood (latent)  ──►  posts (what we can observe)
       │              ▲    │
       │   events ────┘    ▼
       └────────────►  ticket sales, shop sales, attendance

* Mood moves with *surprising* results (points minus pre-match expected
  points), and with non-result events: signings, a manager sacking, kit launch.
* A separate "price grievance" state jumps when ticket prices are raised and
  decays slowly. It shows up mainly in pricing posts.
* Sales depend on results (form, day-after-win effects) in every world. In the
  "effect" world they also depend on mood and grievance. In the "placebo" world
  those two coefficients are zero, so any link between sentiment and sales comes
  only through results. The placebo world is a negative control for the
  analysis: a sound method should find no added value from sentiment there.

Both worlds share the same random draws, so their posts are identical and only
the sales and attendance differ.
"""
import math
import random

import numpy as np
import pandas as pd

from .config import FOOTBALL, SEED
from .text_gen import PostWriter

EFFECT = dict(shop_mood=0.18, tix_mood=0.30, tix_griev=0.35, st_mood=0.06, st_griev=0.05, noshow_mood=0.04)
PLACEBO = {k: 0.0 for k in EFFECT}


def _saturdays(a, b):
    d = pd.date_range(a, b, freq="W-SAT")
    return list(d)


def _poisson_pts(lam_us, lam_them, kmax=10):
    """Expected points and win/draw probabilities from independent Poisson goals."""
    pu = np.array([math.exp(-lam_us) * lam_us ** k / math.factorial(k) for k in range(kmax)])
    pt = np.array([math.exp(-lam_them) * lam_them ** k / math.factorial(k) for k in range(kmax)])
    M = np.outer(pu, pt)
    pw, pd_ = np.tril(M, -1).sum(), np.trace(M)
    return 3 * pw + pd_


def _fixtures(dom, season_year, rng):
    sats = _saturdays(f"{season_year}-08-05", f"{season_year + 1}-05-04")
    tues = [d for d in pd.date_range(f"{season_year}-09-01", f"{season_year + 1}-04-15", freq="W-TUE")]
    n_mid = max(0, 46 - len(sats))
    mids = sorted(rng.sample(tues, n_mid))
    dates = sorted(sats[:46] + mids)[:46]
    teams = dom["opponents"][:21] + dom["rivals"]
    pairs = [(t, True) for t in teams] + [(t, False) for t in teams]
    rng.shuffle(pairs)
    return [dict(date=d, opp=t, home=h, midweek=d.dayofweek != 5) for d, (t, h) in zip(dates, pairs)]


def simulate(dom=FOOTBALL, seed=SEED, start_year=2023, n_seasons=3, post_rate=1.0):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    days = pd.date_range(f"{start_year}-07-01", f"{start_year + n_seasons}-06-30", freq="D")
    T = len(days)
    opp_rating = {t: nrng.normal(0, 0.3) for t in dom["opponents"]}
    for r in dom["rivals"]:
        opp_rating[r] = 0.1
    season_rating = [0.05, -0.2, 0.2, 0.0, 0.1][:n_seasons]
    md_price = [28, 30, 34, 34, 36]            # adult matchday price by season
    st_price = [420, 445, 512, 512, 530]       # adult season ticket
    rise_pct = [0.06, 0.15, 0.0, 0.05, 0.05]   # announced each March for the next season

    fixtures = []
    for s in range(n_seasons):
        for f in _fixtures(dom, start_year + s, rng):
            f["season"] = s
            fixtures.append(f)
    fx = pd.DataFrame(fixtures)
    fx_by_date = {r.date: i for i, r in fx.iterrows()}

    # ---- daily latent dynamics ------------------------------------------
    mood, griev, rw, bounce = 0.0, 0.0, 0.0, 0.0
    manager_i, last_sack = 0, -999
    pts_hist = []
    rows = []
    last_match = None
    for t, d in enumerate(days):
        s = min((d - pd.Timestamp(f"{start_year}-07-01")).days // 365, n_seasons - 1)
        mood = 0.95 * mood + nrng.normal(0, 0.05)
        griev *= 0.975
        bounce *= 0.98
        events = []
        if d.month == 7 and d.day == 1:
            events.append("kit_launch"); mood += 0.05
        if (d.month == 7 and d.day == 20) or (d.month == 1 and d.day == 25):
            jump = nrng.uniform(0.2, 0.5)
            events.append("signing"); mood += jump; rw += 0.05
        if d.month == 3 and d.day == 10:
            rp = rise_pct[s]
            events.append(f"price_announcement_{int(rp * 100)}pct")
            if rp > 0:
                griev += rp * 10.0
            else:
                mood += 0.25
        if d.month == 7 and d.day == 1:
            rw = 0.0
        rec = dict(date=d, season=s, events=";".join(events), is_match=False, home=False, opp=None,
                   gf=np.nan, ga=np.nan, points=np.nan, xpts=np.nan, surprise=np.nan,
                   form5=sum(pts_hist[-5:]) if len(pts_hist) >= 5 else 7.0,
                   manager=dom["managers"][manager_i % len(dom["managers"])],
                   md_price=md_price[s], st_price=st_price[s])
        if d in fx_by_date:
            f = fx.loc[fx_by_date[d]]
            rw += nrng.normal(0, 0.03)
            r_us = season_rating[f.season] + rw + bounce
            diff = r_us - opp_rating[f.opp] + (0.15 if f.home else -0.15)
            lu, lt = 1.3 * math.exp(0.5 * diff), 1.3 * math.exp(-0.5 * diff)
            xp = _poisson_pts(lu, lt)
            gf, ga = nrng.poisson(lu), nrng.poisson(lt)
            pts = 3 if gf > ga else (1 if gf == ga else 0)
            sur = pts - xp
            derby = f.opp in dom["rivals"]
            mood += (0.30 * sur + 0.10 * (pts - 1.35)) * (1.6 if derby else 1.0)
            pts_hist.append(pts)
            rec.update(is_match=True, home=bool(f.home), opp=f.opp, gf=gf, ga=ga, points=pts, xpts=xp,
                       surprise=sur, derby=derby, midweek=bool(f.midweek))
            last_match = rec
            # sacking rule: poor recent run, mid-season, not too recent
            if len(pts_hist) >= 8 and sum(pts_hist[-8:]) <= 6 and t - last_sack > 120 and d.month not in (5, 6):
                manager_i += 1; last_sack = t; bounce = 0.15
                mood += 0.25
                rec["events"] = (rec["events"] + ";sacking").strip(";")
                rec["manager"] = dom["managers"][manager_i % len(dom["managers"])]
        rec["latent_mood"] = mood
        rec["latent_grievance"] = griev
        rec["days_since_match"] = (d - last_match["date"]).days if last_match is not None else 99
        rec["last_points"] = last_match["points"] if last_match is not None else 1.0
        rec["last_surprise"] = last_match["surprise"] if last_match is not None else 0.0
        rec["last_score"] = (f"{int(last_match['gf'])}-{int(last_match['ga'])}" if last_match is not None else "0-0")
        rec["last_opp"] = last_match["opp"] if last_match is not None else None
        rows.append(rec)
    daily = pd.DataFrame(rows)
    daily["derby"] = daily["derby"].eq(True)
    daily["midweek"] = daily["midweek"].eq(True)

    # next home match per day (for ticket windows / spam / pre-match fear)
    match_days = daily.index[daily.is_match].to_numpy()
    home_days = daily.index[daily.is_match & daily.home].to_numpy()
    nxt = np.searchsorted(match_days, np.arange(T))
    daily["days_to_match"] = [match_days[i] - t if i < len(match_days) else 99 for t, i in enumerate(nxt)]
    nh = np.searchsorted(home_days, np.arange(T))
    daily["days_to_home"] = [home_days[i] - t if i < len(home_days) else 99 for t, i in enumerate(nh)]
    daily["next_opp"] = [daily.opp[match_days[i]] if i < len(match_days) else None for i in nxt]

    posts = _posts(daily, dom, rng, nrng, post_rate)
    survey = _survey(daily, dom, rng, nrng)
    noise = dict(shop=nrng.normal(0, 0.12, T), tix=nrng.normal(0, 0.15, (T, 30)),
                 rain=nrng.random(len(fx)) < 0.3, st=nrng.normal(0, 0.01, n_seasons))
    worlds = {}
    for name, beta in (("effect", EFFECT), ("placebo", PLACEBO)):
        dly, mt = _sales(daily.copy(), fx, dom, beta, noise, opp_rating, n_seasons)
        worlds[name] = dict(daily=dly, matches=mt)
    return dict(worlds=worlds, posts=posts, survey=survey)


# ---------------------------------------------------------------------------
def _users(n, rng, nrng):
    a = ["red", "iron", "bridge", "north", "tees", "smog", "parmo", "loyal", "away", "east"]
    b = ["lad", "lass", "fan", "army", "end", "boy", "girl", "stand", "til_i_die", "faithful"]
    handles = [f"{rng.choice(a)}_{rng.choice(b)}{rng.randint(1, 999)}" for _ in range(n)]
    w = 1.0 / np.arange(1, n + 1) ** 1.05
    bias = nrng.normal(0, 0.35, n)
    doom = nrng.random(n) < 0.05
    bias[doom] -= 0.8
    return handles, w / w.sum(), bias


def _pick(weights, rng):
    keys, w = zip(*[(k, v) for k, v in weights.items() if v > 0])
    return rng.choices(keys, weights=w)[0]


def _posts(daily, dom, rng, nrng, post_rate):
    writer = PostWriter(dom, seed=rng.randint(0, 10 ** 9))
    handles, uw, ubias = _users(4000, rng, nrng)
    bots = [f"tix_deals_{i}" for i in range(3)]
    out = []
    pid = 0
    for t, r in daily.iterrows():
        off = r.date.month in (6, 7) and not r.is_match
        recent = r.days_since_match <= 1
        sack_recent = "sacking" in daily.events.iloc[max(0, t - 6):t + 1].str.cat()
        window = r.date.month in (1, 7) or (r.date.month == 8 and r.date.day < 31)
        kit_week = r.date.month == 7 and r.date.day <= 8
        ev = bool(r.events)
        lam = 14 + 45 * (r.is_match and r.home) + 35 * (r.is_match and not r.home) + 15 * (r.days_since_match == 1)
        lam += 25 * ev + 20 * (abs(r.last_surprise) if recent else 0) + 8 * min(r.latent_grievance, 2)
        lam *= (0.5 if off else 1.0) * post_rate
        n = nrng.poisson(lam)
        wts = dict(match=(0.65 if recent else 0.38) * (0.15 if off else 1),
                   pricing=0.03 + 0.5 * r.latent_grievance / (1 + r.latent_grievance) + 0.15 * ("price" in r.events),
                   manager=0.06 + 0.35 * sack_recent,
                   transfers=0.04 + 0.3 * window,
                   matchday=0.04 + 0.15 * (r.is_match and r.home),
                   shop=0.03 + 0.4 * kit_week + 0.08 * (r.date.month == 12),
                   ownership=0.05,
                   spam=0.06 if r.days_to_home <= 7 else 0.0)
        ctx = dict(opp=r.last_opp if recent else r.next_opp, score=r.last_score, manager=r.manager,
                   price=r.md_price)
        for _ in range(n):
            topic = _pick(wts, rng)
            ts = r.date + pd.Timedelta(minutes=int(rng.choice(
                [rng.randint(15 * 60, 20 * 60) if r.is_match else rng.randint(7 * 60, 23 * 60)])))
            if topic == "spam":
                text, sent, flags = writer.write("spam", "neutral", ctx)
                out.append(dict(post_id=pid, timestamp=ts, source="social", author_handle=rng.choice(bots),
                                text=text, true_sentiment="neutral", true_emotion="neutral", true_topic="spam",
                                is_spam=True, **flags))
                pid += 1
                continue
            u = rng.choices(range(len(handles)), weights=uw)[0]
            term = dict(pricing=-1.5 * r.latent_grievance - 0.2, ownership=-0.4, matchday=-0.1, shop=0.1,
                        transfers=0.1, manager=0.0, match=0.5 * (r.last_points - 1.35) if recent else 0.0)[topic]
            v = r.latent_mood + ubias[u] + term + nrng.normal(0, 0.7)
            pre_match = r.days_to_match == 1
            if v > 0.45:
                emo = "joy"
                if topic == "match" and recent and r.last_surprise > 0.8 and rng.random() < 0.45:
                    emo = "surprise+"
                if topic == "manager" and "sacking" in r.events and rng.random() < 0.5:
                    emo = "surprise+"
            elif v < -0.45:
                probs = dict(
                    match=dict(anger=0.45, sadness=0.35, disgust=0.2, fear=0.0, **{"surprise-": 0.0}),
                    pricing=dict(anger=0.7, sadness=0.15, fear=0.15),
                    manager=dict(anger=0.75, fear=0.25), transfers=dict(fear=0.5, anger=0.5),
                    matchday=dict(anger=0.6, disgust=0.4), shop=dict(anger=1.0),
                    ownership=dict(anger=0.6, fear=0.25, disgust=0.15))[topic]
                if topic == "match":
                    if pre_match and not recent:
                        probs = dict(fear=0.6, anger=0.25, sadness=0.15)
                    elif recent and r.last_surprise < -0.8:
                        probs["surprise-"] = 0.3
                emo = _pick(probs, rng)
            else:
                emo = "neutral"
            long = rng.random() < 0.25
            text, sent, flags = writer.write(topic, emo, ctx, long=long)
            out.append(dict(post_id=pid, timestamp=ts, source="forum" if long else "social",
                            author_handle=handles[u], text=text, true_sentiment=sent,
                            true_emotion=emo.rstrip("+-"), true_topic=topic, is_spam=False, **flags))
            pid += 1
    return pd.DataFrame(out).sort_values("timestamp").reset_index(drop=True)


def _survey(daily, dom, rng, nrng):
    """Twice-yearly season-ticket-holder survey: 1-10 satisfaction + a free-text comment."""
    writer = PostWriter(dom, seed=rng.randint(0, 10 ** 9), p_pii=0.0)
    rows = []
    for d in daily.date[(daily.date.dt.month.isin([10, 3])) & (daily.date.dt.day == 15)]:
        t = daily.index[daily.date == d][0]
        m30 = daily.latent_mood[max(0, t - 30):t + 1].mean()
        g = daily.latent_grievance[t]
        r = daily.loc[t]
        for i in range(300):
            z = m30 - 0.6 * g + nrng.normal(0, 0.8)
            sat = int(np.clip(round(6.5 + 1.8 * z), 1, 10))
            topic = rng.choices(["match", "pricing", "matchday", "manager", "ownership"],
                                weights=[0.4, 0.15 + 0.4 * min(g, 1), 0.2, 0.15, 0.1])[0]
            emo = "joy" if z > 0.45 else ("neutral" if z > -0.45 else
                                          rng.choice({"match": ["anger", "sadness"], "pricing": ["anger", "sadness"],
                                                      "matchday": ["anger", "disgust"], "manager": ["anger"],
                                                      "ownership": ["anger", "fear"]}[topic]))
            text, sent, _ = writer.write(topic, emo, dict(opp=r.next_opp, score=r.last_score,
                                                          manager=r.manager, price=r.st_price), long=rng.random() < 0.5)
            rows.append(dict(wave=d.date().isoformat(), respondent=f"R{len(rows):05d}", satisfaction=sat,
                             comment=text, true_sentiment=sent, true_topic=topic))
    return pd.DataFrame(rows)


def _sales(daily, fx, dom, beta, noise, opp_rating, n_seasons):
    T = len(daily)
    t_idx = np.arange(T)
    m1 = np.r_[0, daily.latent_mood.to_numpy()[:-1]]       # yesterday's mood
    g1 = np.r_[0, daily.latent_grievance.to_numpy()[:-1]]
    dow = daily.date.dt.dayofweek.to_numpy()
    wd = np.array([0.8, 0.8, 0.85, 0.9, 1.1, 1.5, 1.0])[dow]
    month, day = daily.date.dt.month.to_numpy(), daily.date.dt.day.to_numpy()
    doy = daily.date.dt.dayofyear.to_numpy()
    xmas = 1.0 * np.exp(-0.5 * ((doy - 350) / 7.0) ** 2) * (month == 12)
    kit = np.where((month == 7), 1.6 * np.exp(-(day - 1) / 4.0), 0.0)
    off = np.isin(month, [6, 7]) * -0.3
    hm = (daily.is_match & daily.home).to_numpy()
    am = (daily.is_match & ~daily.home).to_numpy()
    after_res = np.where(daily.days_since_match.to_numpy() <= 2, 0.12 * (daily.last_points.to_numpy() - 1.35), 0)
    log_shop = (np.log(5200) + np.log(wd) + 0.8 * hm + 0.15 * am + xmas + kit + off + 0.0002 * t_idx
                + after_res + beta["shop_mood"] * m1 + noise["shop"])
    daily["shop_sales"] = np.round(np.exp(log_shop), 2)

    # ---- season tickets (renewed each summer) ----------------------------
    st = [17 / 32 * dom["capacity"]]   # 17,000 at a 32,000 ground
    for s in range(1, n_seasons):
        prev = daily[(daily.season == s - 1)]
        w = prev[(prev.date.dt.month.isin([4, 5, 6]))]
        ppg = prev.points.mean()
        growth = (beta["st_mood"] * w.latent_mood.mean() - beta["st_griev"] * w.latent_grievance.mean()
                  + 0.05 * (ppg - 1.35) + noise["st"][s])
        st.append(st[-1] * math.exp(growth))
    # ---- single-match tickets: 21-day sales window per home match --------
    form = daily.form5.to_numpy()
    tix = np.zeros(T)
    rows = []
    date_to_t = {d: i for i, d in enumerate(daily.date)}
    for k, f in fx[fx.home].reset_index(drop=True).iterrows():
        tm = date_to_t[f.date]
        s = int(f.season)
        derby = f.opp in dom["rivals"]
        rain = bool(noise["rain"][k])
        attract = opp_rating[f.opp]
        away = 1200 + 1500 / (1 + math.exp(-3 * attract)) + 1000 * derby
        avail = dom["capacity"] - st[s] - 3000
        base = 6500 * math.exp(0.35 * attract + 0.45 * derby - 0.3 * f.midweek)
        win = np.arange(max(0, tm - 21), tm + 1)
        dt = tm - win
        w = np.exp(-dt / 5.0); w /= w.sum()
        daily_d = base * w * np.exp(beta["tix_mood"] * m1[win] - beta["tix_griev"] * g1[win]
                                     + 0.06 * (form[win] - 7) - 0.15 * rain * (dt <= 1)
                                     + noise["tix"][win, k % 30])
        cum = np.minimum(np.cumsum(daily_d), avail)
        sold_daily = np.diff(np.r_[0, cum])
        tix[win] += sold_daily
        sold = cum[-1]
        noshow = 0.07 + 0.03 * f.midweek + 0.03 * rain + beta["noshow_mood"] * max(0.0, -m1[tm])
        att = st[s] * (1 - noshow) + sold * 0.97 + away
        rows.append(dict(date=f.date, season=s, opp=f.opp, derby=derby, midweek=bool(f.midweek), rain=rain,
                         opp_strength_public=round(attract + np.random.default_rng(k).normal(0, 0.1), 3),
                         season_tickets=int(st[s]), tickets_sold=int(round(sold)), sold_out=bool(sold >= avail - 1),
                         attendance=int(round(min(att, dom["capacity"]))),
                         gf=int(daily.gf[tm]), ga=int(daily.ga[tm]), points=int(daily.points[tm]),
                         form5_before=float(form[tm])))
    daily["ticket_sales"] = np.round(tix).astype(int)
    return daily, pd.DataFrame(rows)
