"""Leakage checks: shuffled targets, one-month-older features, no purge, random K-fold, and monthly-average data."""
import os, sys, numpy as np, pandas as pd
from sklearn.model_selection import KFold
from data import panel, features, targets, ROOT
from models import ml_fit, ols
from evaluate import load, START, TG, HS
R = os.path.join(ROOT, "results")
rm = lambda e: float(np.sqrt(np.mean(np.square(e))))
def variants():
    base = load("main"); rows = []
    for v in ("delay", "shuffle", "nopurge"):
        for (g, h), P in load(v).items():
            Q = P[(P.index >= START) & P.actual.notna()]; B = base[g, h].loc[Q.index]
            for m in ("Ridge", "RF_YM", "LGB_YM"):
                rows.append(dict(check=v, target=g, h=h, model=m, n=len(Q), ratio=rm(Q[m] - Q.actual) / rm(Q.actual), ratio_main_same_dates=rm(B[m] - B.actual) / rm(B.actual)))
    for g in TG:                                        # at h = 1 purging removes nothing, so the leak-free result carries over
        P = base[g, 1]; Q = P[(P.index >= START) & P.actual.notna()].iloc[::3]
        for m in ("Ridge", "RF_YM", "LGB_YM"):
            r = rm(Q[m] - Q.actual) / rm(Q.actual); rows.append(dict(check="nopurge", target=g, h=1, model=m, n=len(Q), ratio=r, ratio_main_same_dates=r))
    return rows
def kfold():
    Y, M = panel(); X, Z = features(Y, M); T = targets(Y); D = np.column_stack([X, Z]); s0 = Y.index.get_loc(pd.Period("1987-02", "M")); rows = []
    for g in TG:
        for h in HS:
            s = np.arange(s0, len(Y) - h); y = T[g].values[s + h] - T[g].values[s]; p = np.empty(len(s))
            for a, b in KFold(10, shuffle=True, random_state=3).split(s): p[b] = ml_fit("RF_YM", D[s[a]], y[a], D[s[b]])
            k = s >= Y.index.get_loc(START)
            rows.append(dict(check="kfold", target=g, h=h, model="RF_YM", n=int(k.sum()), ratio=rm((p - y)[k]) / rm(y[k]), rmse_bp=100 * rm((p - y)[k])))
    return rows
def averaging():
    Y, M = panel(); rows = []
    for lab, (a, b) in {"month_end": (Y.y2, Y.y10), "month_average": (M.GS2.reindex(Y.index), M.GS10.reindex(Y.index))}.items():
        F = pd.DataFrame({"y2": a, "y10": b}); F["slope"] = F.y10 - F.y2
        X = pd.concat([F] + [F.diff(k).add_prefix(f"d{k}_") for k in (1, 3, 12)], axis=1); s0 = Y.index.get_loc(pd.Period("1987-02", "M")); t0 = Y.index.get_loc(START)
        for g in TG:
            v = F[g].values; d = np.r_[np.nan, np.diff(v)]; ea, er, ew = [], [], []
            for t in range(t0, len(v) - 1):
                s = np.arange(s0, t); y = d[s + 1]; act = d[t + 1]
                ea.append(ols(d[s][:, None], y, np.r_[d[t]]) - act); ew.append(act)
                if t % 3 == 0: er.append((ml_fit("RF_Y", X.values[s], y, X.values[[t]])[0] - act, act))
            er = np.array(er); rows.append(dict(data=lab, target=g, autocorr=np.corrcoef(d[t0:-1], d[t0 + 1:])[0, 1], ar1_ratio=rm(ea) / rm(ew), rf_ratio=rm(er[:, 0]) / rm(er[:, 1])))
    return rows
if __name__ == "__main__":
    w = sys.argv[1]
    d = pd.DataFrame({"variants": variants, "kfold": kfold, "averaging": averaging}[w]()); d.to_csv(f"{R}/leak_{w}.csv", index=False, float_format="%.4f"); print(d.round(3).to_string())
