"""Step 6: does sentiment tell us anything about sales that results don't already tell us?

Every analysis runs in two worlds:
  effect  - sales really do respond to fan mood and price grievance
  placebo - sales respond only to results and the calendar (mood effect = 0)
A method we can trust must find added value in "effect" and none in "placebo".

A. Lagged correlation, raw and after removing calendar and results effects
B. Granger-style nested F-tests on daily shop sales, without and with results controls
C. Local projections: how shop sales respond over the next 14 days to a jump in joy / anger
D. Forecasting
   D1 next-day shop sales, rolling origin over seasons 2-3:
      calendar+results  vs  + sentiment  vs  + hidden mood (ceiling)
   D2 single-match tickets per home game, forecast when the sales window opens
"""
import sys, pathlib, json, time, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fansent.config import PROC, RESULTS, FIG
from fansent.plotstyle import plt, save, C, GREY, INK2
from fansent.tracking import log_forecast_run

warnings.filterwarnings("ignore")
t0 = time.time()
LAGS = 7


def calendar_results(f):
    """Controls known without reading any posts: calendar, fixtures, results."""
    X = pd.DataFrame(index=f.index)
    for k in range(6):
        X[f"dow{k}"] = (f.date.dt.dayofweek == k).astype(float)
    for mth in range(1, 12):
        X[f"m{mth}"] = (f.date.dt.month == mth).astype(float)
    X["home_match"] = (f.is_match & f.home).astype(float)
    X["away_match"] = (f.is_match & ~f.home).astype(float)
    X["kit"] = ((f.date.dt.month == 7) * np.exp(-(f.date.dt.day - 1) / 4.0)).astype(float)
    X["xmas"] = (np.exp(-0.5 * ((f.date.dt.dayofyear - 350) / 7.0) ** 2) * (f.date.dt.month == 12)).astype(float)
    X["trend"] = np.arange(len(f)) / 365
    rec = (f.days_since_match <= 2).astype(float)
    X["recent_points"] = rec * (f.last_points - 1.35)
    X["recent_surprise"] = rec * f.last_surprise.fillna(0)
    X["form5"] = f.form5
    return X


def lagged(s, name, lags=LAGS):
    return pd.concat({f"{name}_l{l}": s.shift(l) for l in range(1, lags + 1)}, axis=1)


def nested_f(y, X0, X1):
    d = pd.concat([y.rename("y"), X0, X1], axis=1).dropna()
    m0 = sm.OLS(d.y, sm.add_constant(d[X0.columns])).fit()
    m1 = sm.OLS(d.y, sm.add_constant(d[list(X0.columns) + list(X1.columns)])).fit()
    F, p, _ = m1.compare_f_test(m0)
    return dict(F=round(float(F), 2), p=float(f"{p:.3g}"), r2_restricted=round(m0.rsquared, 3),
                r2_full=round(m1.rsquared, 3), n=int(m1.nobs))


def block_boot_diff(e0, e1, block=7, n=2000, seed=0):
    """Moving-block bootstrap CI of mean(|e0|) - mean(|e1|); blocks respect autocorrelation."""
    d = np.abs(e0) - np.abs(e1)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(d) / block))
    starts = rng.integers(0, len(d) - block, (n, nb))
    means = np.array([np.concatenate([d[s:s + block] for s in row])[:len(d)].mean() for row in starts])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def dm_test(e0, e1, h=1):
    """Diebold-Mariano test on absolute errors, HAC variance (Newey-West)."""
    d = np.abs(e0) - np.abs(e1)
    m = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    return float(m.tvalues[0]), float(m.pvalues[0])


R = {}
LP = {}
FC_PLOT = {}
for world in ("effect", "placebo"):
    f = pd.read_parquet(PROC / f"features_{world}.parquet")
    y = np.log(f.shop_sales)
    Xc = calendar_results(f)
    s = f.sent_mean_ewm7
    res = {}

    # ---- A. lagged correlation, raw vs residualised -------------------
    resid_y = sm.OLS(y, sm.add_constant(pd.concat([Xc, lagged(y, "y")], axis=1)), missing="drop").fit().resid
    resid_s = sm.OLS(s, sm.add_constant(Xc), missing="drop").fit().resid
    res["A_ccf"] = {
        "raw": {k: round(float(y.corr(s.shift(k))), 3) for k in (1, 3, 7, 14)},
        "residualised": {k: round(float(resid_y.corr(resid_s.shift(k))), 3) for k in (1, 3, 7, 14)}}

    # ---- B. Granger-style nested F tests ------------------------------
    ylags = lagged(y, "y")
    cal_only = Xc.drop(columns=["recent_points", "recent_surprise", "form5"])
    res["B_granger"] = {}
    for sname in ("sent_mean_ewm7", "vader_mean_ewm7", "oracle_sent_mean_ewm7", "pricing_neg_ewm7"):
        S = lagged(f[sname], sname)
        res["B_granger"][sname] = {
            "no_results_control": nested_f(y, pd.concat([ylags, cal_only], axis=1), S),
            "with_results_control": nested_f(y, pd.concat([ylags, Xc], axis=1), S)}

    # ---- C. local projections -----------------------------------------
    LP[world] = {}
    for emo in ("emo_joy", "emo_anger"):
        e = (f[emo] - f[emo].mean()) / f[emo].std()
        path = []
        for h in range(0, 15):
            d = pd.concat([y.shift(-h).rename("yh"), e.rename("shock"), Xc, ylags], axis=1).dropna()
            m = sm.OLS(d.yh, sm.add_constant(d.drop(columns="yh"))).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
            path.append((m.params["shock"], *m.conf_int().loc["shock"]))
        LP[world][emo] = np.array(path)
    res["C_local_projection_joy_h1"] = [round(float(v), 4) for v in LP[world]["emo_joy"][1]]

    # ---- D1. next-day shop sales forecast, rolling origin --------------
    feats = {
        "calendar+results": [Xc, lagged(y, "y", 7)],
        "+ sentiment": [Xc, lagged(y, "y", 7), lagged(f.sent_mean_ewm7, "s", 1), lagged(f.pricing_neg_ewm7, "pn", 1),
                        lagged(f.emo_joy_ewm7, "joy", 1), lagged(f.emo_anger_ewm7, "ang", 1)],
        "+ VADER sentiment": [Xc, lagged(y, "y", 7), lagged(f.vader_mean_ewm7, "v", 1)],
        "+ hidden mood (ceiling)": [Xc, lagged(y, "y", 7), lagged(f.latent_mood, "mood", 1)],
    }
    test_start = pd.Timestamp("2024-07-01")
    months = pd.date_range(test_start, f.date.max(), freq="MS")
    preds = {}
    last_fit = {}                                              # final refit per feature set, for MLflow
    for name, parts in feats.items():
        X = pd.concat(parts, axis=1)
        ok = X.notna().all(1)
        p = pd.Series(np.nan, index=f.index)
        for mstart in months:                                  # refit at the start of each month
            mend = mstart + pd.offsets.MonthBegin(1)
            tr = ok & (f.date < mstart)
            te = ok & (f.date >= mstart) & (f.date < mend)
            if te.sum() == 0:
                continue
            mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))).fit(X[tr], y[tr])
            p[te] = mdl.predict(X[te])
            last_fit[name] = (mdl, X[te].head(3), X.shape[1])
        preds[name] = p
    te = preds["calendar+results"].notna()
    actual = f.shop_sales[te].values
    err = {k: actual - np.exp(v[te].values) for k, v in preds.items()}
    base = err["calendar+results"]
    res["D1_shop_forecast"] = {"test_days": int(te.sum())}
    for k, e in err.items():
        r = dict(MAE=round(float(np.abs(e).mean()), 1), MAPE_pct=round(float(np.mean(np.abs(e) / actual) * 100), 2))
        if k != "calendar+results":
            lo, hi = block_boot_diff(base, e)
            t, pv = dm_test(base, e)
            r.update(MAE_reduction=round(float(np.abs(base).mean() - np.abs(e).mean()), 1),
                     MAE_reduction_pct=round(float((np.abs(base).mean() - np.abs(e).mean()) / np.abs(base).mean() * 100), 2),
                     reduction_95ci=[round(lo, 1), round(hi, 1)], DM_t=round(t, 2), DM_p=float(f"{pv:.3g}"))
        res["D1_shop_forecast"][k] = r
        mdl, X_example, n_feat = last_fit[k]
        log_forecast_run(
            world, k,
            params=dict(model="StandardScaler + RidgeCV", alpha_grid="logspace(-2, 3, 12)", target="log(shop_sales)",
                        evaluation="rolling origin, monthly refit", test_start=str(test_start.date()),
                        test_days=int(te.sum()), n_features=n_feat,
                        final_alpha=round(float(mdl[-1].alpha_), 4)),
            metrics=dict(MAE=r["MAE"], MAPE_pct=r["MAPE_pct"], MAE_reduction_pct=r.get("MAE_reduction_pct"),
                         DM_p=r.get("DM_p")),
            model=mdl, X_example=X_example)
    FC_PLOT[world] = {k: v["MAE_reduction_pct"] for k, v in res["D1_shop_forecast"].items() if isinstance(v, dict) and "MAE_reduction_pct" in v}

    # ---- D2. single-match tickets at sales-window open -----------------
    mt = pd.read_parquet(PROC / f"matches_{world}.parquet").sort_values("date").reset_index(drop=True)
    fi = f.set_index("date")
    mt["form_at_open"] = [fi.form5.asof(d - pd.Timedelta(days=22)) for d in mt.date]
    base_cols = ["opp_strength_public", "derby", "midweek", "form_at_open"]
    sets = {"fixture+form": base_cols,
            "+ sentiment at open": base_cols + ["sent_mean_open", "pricing_neg_open"],
            "+ hidden mood (ceiling)": base_cols + ["latent_mood_open", "latent_grievance_open"]}
    mt[base_cols] = mt[base_cols].astype(float)
    start = 23
    out = {}
    for name, cols in sets.items():
        pr = []
        for i in range(start, len(mt)):
            mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))
            mdl.fit(mt.loc[:i - 1, cols], mt.tickets_sold[:i])
            pr.append(mdl.predict(mt.loc[[i], cols])[0])
        out[name] = mt.tickets_sold[start:].values - np.array(pr)
    res["D2_ticket_forecast"] = {"test_matches": int(len(mt) - start)}
    for k, e in out.items():
        r = dict(MAE=round(float(np.abs(e).mean()), 0))
        if k != "fixture+form":
            d = np.abs(out["fixture+form"]) - np.abs(e)
            bs = [np.random.default_rng(b).choice(d, len(d)).mean() for b in range(2000)]
            r.update(MAE_reduction=round(float(d.mean()), 0), reduction_95ci=[round(float(np.percentile(bs, 2.5)), 0),
                                                                            round(float(np.percentile(bs, 97.5)), 0)])
        res["D2_ticket_forecast"][k] = r
    # explanatory OLS over the whole sales window (descriptive, not a forecast)
    Xo = sm.add_constant(mt[base_cols + ["sent_mean_window", "pricing_neg_window"]].astype(float))
    ols = sm.OLS(mt.tickets_sold, Xo).fit(cov_type="HC3")
    res["D2_explanatory_ols"] = {c: dict(coef=round(float(ols.params[c]), 1), p=float(f"{ols.pvalues[c]:.3g}"))
                                 for c in ["sent_mean_window", "pricing_neg_window", "form_at_open"]}
    R[world] = res
    print(f"\n== {world} ==")
    print(" A ccf:", res["A_ccf"])
    for k, v in res["B_granger"].items():
        print(f" B {k:24s} no-ctrl p={v['no_results_control']['p']:<10} with-ctrl p={v['with_results_control']['p']}")
    print(" D1:", {k: v for k, v in res["D1_shop_forecast"].items()})
    print(" D2:", res["D2_ticket_forecast"])
    print(" D2 OLS:", res["D2_explanatory_ols"])

json.dump(R, open(RESULTS / "timeseries.json", "w"), indent=2)

# ---------------- figures ----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, world in zip(axes, ("effect", "placebo")):
    for i, (emo, lab) in enumerate((("emo_joy", "joy"), ("emo_anger", "anger"))):
        P = LP[world][emo] * 100
        h = np.arange(len(P))
        ax.fill_between(h, P[:, 1], P[:, 2], color=C[i], alpha=0.15, lw=0)
        ax.plot(h, P[:, 0], color=C[i], label=f"+1 sd {lab} share")
    ax.axhline(0, color=GREY, lw=1)
    ax.set_title(f"{world} world", loc="left"); ax.set_xlabel("days after the emotion shift")
axes[0].set_ylabel("% change in shop sales"); axes[0].legend(fontsize=8)
fig.suptitle("Local projections: response of shop sales to emotion, controlling for results and calendar (95% HAC CI)",
             x=0.01, ha="left", fontsize=10)
save(fig, FIG / "06_local_projections.png")

fig, ax = plt.subplots(figsize=(8, 3.2))
names = list(FC_PLOT["effect"])
yy = np.arange(len(names))
for i, world in enumerate(("effect", "placebo")):
    v = [FC_PLOT[world][n] for n in names]
    ax.barh(yy + (i - 0.5) * 0.36, v, 0.34, color=C[i], label=f"{world} world")
    for yi, vi in zip(yy + (i - 0.5) * 0.36, v):
        ax.text(vi + (0.1 if vi >= 0 else -0.1), yi, f"{vi:+.1f}%", va="center", ha="left" if vi >= 0 else "right",
                fontsize=8, color=INK2)
ax.axvline(0, color=GREY, lw=1)
ax.set_yticks(yy, names); ax.invert_yaxis(); ax.set_xlabel("MAE reduction vs calendar+results model (%)")
ax.legend(fontsize=8, loc="upper right"); ax.grid(axis="y", visible=False)
ax.set_title("Next-day shop sales: does adding sentiment help?", loc="left")
save(fig, FIG / "06_forecast_gain.png")
print(f"done in {time.time() - t0:.0f}s")
