"""Monthly trading check: carry + roll + forecast, volatility-scaled, leverage-capped, after costs."""
import os, numpy as np, pandas as pd
from data import panel, ROOT
from evaluate import build, load, hac, START, TG, HS, MC, SUB
R = os.path.join(ROOT, "results"); Y, _ = panel(); y = Y / 100; D = build(); DL = load("delay")            # DL: every feature one month older, a stricter execution assumption
def price(c, yld, mat):                                 # semi-annual bond, coupon c, `mat` years left (one month after issue)
    k = np.arange(1, round((mat + 1 / 12) * 2) + 1) / 2 - 1 / 12
    return (c / 2 * (1 + yld / 2) ** (-2 * k)).sum() + (1 + yld / 2) ** (-2 * k[-1])
def dur(c, mat): return (price(c, c - 1e-4, mat - 1 / 12) - price(c, c + 1e-4, mat - 1 / 12)) / 2e-4
def node(row, m): return row.y2 - (row.y2 - row.y1) / 12 if m == 2 else row.y10 - (row.y10 - row.y5) / 60   # yield at m - 1/12
idx = Y.index; un = pd.DataFrame(index=idx, columns=TG, dtype=float); dv = un.copy()
for i in range(len(idx) - 1):                           # realised unit excess return over the following month
    a, b = y.iloc[i], y.iloc[i + 1]; f = a.y3m / 12
    r2 = price(a.y2, node(b, 2), 2 - 1 / 12) - 1 - f; r10 = price(a.y10, node(b, 10), 10 - 1 / 12) - 1 - f; d2, d10 = dur(a.y2, 2), dur(a.y10, 10)
    un.iloc[i] = [r2, r10, r2 * d10 / d2 - r10]
for i in range(len(idx)): d2, d10 = dur(y.y2.iloc[i], 2), dur(y.y10.iloc[i], 10); dv.iloc[i] = [d2, d10, 2 * d10]
def expected(i, g, pred):                               # pred in percentage points per month
    a = y.iloc[i]; f = a.y3m / 12; p = pred / 100
    c2 = price(a.y2, node(a, 2), 2 - 1 / 12) - 1 - f; c10 = price(a.y10, node(a, 10), 10 - 1 / 12) - 1 - f; d2, d10 = dur(a.y2, 2), dur(a.y10, 10)
    return {"y2": c2 - d2 * p, "y10": c10 - d10 * p, "slope": c2 * d10 / d2 - c10 + d10 * p}[g]
CAP = {"y2": 3.0, "y10": 1.0, "slope": 0.7}; vol = un.shift(1).rolling(36).std()      # return of origin i-1 is known at i
def run(sig, g):
    w = (np.sign(sig) * (0.05 / np.sqrt(12)) / vol[g]).clip(-CAP[g], CAP[g]); w = w[(w.index >= START)]
    gross = (w * un[g]).dropna(); turn = w.diff().abs().fillna(w.abs()).reindex(gross.index); return gross, turn * dv[g].reindex(gross.index).astype(float) / 1e4
def stat(r):
    c = (1 + r).cumprod(); return dict(ann=1200 * r.mean(), vol=100 * np.sqrt(12) * r.std(), sharpe=np.sqrt(12) * r.mean() / r.std(), mdd=100 * (c / c.cummax() - 1).min())
rows, curves = [], {}
for g in TG:
    for h in HS:
        P = D[g, h]; S = {}
        for m in ["RW", "Trad_sel"] + MC + ["ML_sel"]: S[m] = pd.Series({t: expected(idx.get_loc(t), g, float(P.at[t, m]) / h) for t in P.index})
        for m in ("Ridge", "RF_YM", "LGB_YM"): S[m + "_delay"] = pd.Series({t: expected(idx.get_loc(t), g, float(DL[g, h].at[t, m]) / h) for t in DL[g, h].index})
        res = {m: run(s, g) for m, s in S.items()}; 
        lw = (0.05 / np.sqrt(12) / vol[g]).clip(upper=CAP[g]); lr = (lw * un[g])[START:].dropna(); res["Long"] = (lr, lw.diff().abs().reindex(lr.index) * dv[g].reindex(lr.index).astype(float) / 1e4)
        for m, (gr, cu) in res.items():
            for c in (0, 0.5, 1.0):
                n = gr - c * cu; x = dict(target=g, h=h, model=m, cost_bp=c, n=len(n), turnover=12 * (cu / dv[g].reindex(cu.index).astype(float) * 1e4).mean(), **stat(n))
                for b in ("RW", "Trad_sel"):
                    d = n - (res[b][0] - c * res[b][1]); x["t_vs_" + b] = d.mean() / np.sqrt(hac(d, 6)) if d.abs().sum() > 0 else 0.0
                rows.append(x)
                if c == 0.5 and h == 1: curves[f"{g}|{m}"] = n
A = pd.DataFrame(rows); A.to_csv(f"{R}/backtest.csv", index=False, float_format="%.4f"); pd.DataFrame(curves).to_csv(f"{R}/backtest_returns_h1.csv", index_label="month", float_format="%.6f")
print(A[(A.cost_bp == 0.5) & A.model.isin(["Long", "RW", "Trad_sel", "ML_sel", "ML_avg", "Ridge", "RF_YM", "LGB_YM", "Ridge_delay", "RF_YM_delay"])].round(2).to_string(index=False))
