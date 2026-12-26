"""Forecasts made at t must not move when everything after t is replaced by noise."""
import numpy as np, pandas as pd
from data import panel, features, targets
from models import TRAD, trad, ml_fit
Y, M = panel(); rng = np.random.default_rng(1); bad = 0; n = 0
def forecasts(Y, M, t, h):
    X, Z = features(Y, M); T = targets(Y); D = np.column_stack([X, Z]); mac = Z[["core_yoy", "ur_chg12", "ff_chg12"]].values; s0 = Y.index.get_loc(pd.Period("1987-02", "M")); out = {}
    for g in T:
        tg = T[g].values; s = np.arange(s0, t - h + 1)
        for m in TRAD: out[g, m] = trad(m, Y.values, tg, mac, t, s0, h, g)
        for m in ("Ridge", "LGB_YM"): out[g, m] = float(ml_fit(m, D[s], tg[s + h] - tg[s], D[[t]])[0])
    return out
for date in ("1999-06", "2008-09", "2013-10", "2020-03", "2025-10"):
    t = Y.index.get_loc(pd.Period(date, "M"))
    for h in (1, 12):
        a = forecasts(Y, M, t, h); Y2, M2 = Y.copy(), M.copy()
        Y2.iloc[t + 1:] += rng.normal(0, 3, Y2.iloc[t + 1:].shape); k = M2.index >= Y.index[t]           # macro for month t itself is not yet published
        M2.loc[k] = M2.loc[k] * rng.uniform(.5, 1.5, M2.loc[k].shape); b = forecasts(Y2, M2, t, h)
        for q in a: n += 1; bad += abs(a[q] - b[q]) > 1e-9
print(n, "forecasts checked,", bad, "changed when the future was scrambled"); assert bad == 0
