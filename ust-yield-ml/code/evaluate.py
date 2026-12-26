"""Accuracy tables, rolling model choice, significance tests, sub-periods."""
import os, glob, numpy as np, pandas as pd
from scipy import stats
from data import ROOT
from models import TRAD, ML
R = os.path.join(ROOT, "results"); TG = ["y2", "y10", "slope"]; HS = [1, 3, 6, 12]
START = pd.Period("1997-01", "M"); SUB = {"1997-2007": ("1997-01", "2007-12"), "2008-2019": ("2008-01", "2019-12"), "2020-2026": ("2020-01", "2026-12")}
TC = TRAD + ["Trad_avg"]; MC = ML + ["ML_avg"]

def load(var="main"):
    d = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/forecasts/{var}_*.csv")])
    d["origin"] = pd.PeriodIndex(d.origin, freq="M"); out = {}
    for (g, h), x in d.groupby(["target", "h"]):
        P = x.pivot(index="origin", columns="model", values="pred"); P["actual"] = x.groupby("origin").actual.first(); out[g, h] = P
    return out

def roll_choice(P, cands, h):
    """At each origin choose the candidate with the lowest squared error among forecasts already realised."""
    E = P[cands].sub(P.actual, axis=0) ** 2; C = E.shift(h).cumsum()     # error of origin s known at s+h
    name = pd.Series(index=P.index, dtype=object); ok = C.notna().all(axis=1)
    name[ok] = C[ok].idxmin(axis=1); name[~ok] = "RW" if "RW" in cands else cands[-1]
    return pd.Series([P.at[i, n] for i, n in name.items()], index=P.index), name

def hac(d, L):
    d = np.asarray(d, float); n = len(d); u = d - d.mean(); v = u @ u / n
    for k in range(1, L + 1): v += 2 * (1 - k / (L + 1)) * (u[k:] @ u[:-k]) / n
    return v / n
def dm(eb, em, h):                                      # >0: model beats benchmark; one-sided p
    d = np.asarray(eb) ** 2 - np.asarray(em) ** 2; n = len(d)
    if np.allclose(d, 0): return 0.0, 1.0
    c = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n); t = c * d.mean() / np.sqrt(hac(d, int(np.ceil(1.5 * h)))); return t, stats.t.sf(t, n - 1)
def cw(a, pm, h):                                       # Clark-West against no change
    f = a ** 2 - ((a - pm) ** 2 - pm ** 2)
    if np.allclose(f, 0): return 0.0, 1.0
    t = f.mean() / np.sqrt(hac(f, int(np.ceil(1.5 * h)))); return t, stats.norm.sf(t)

def build():
    D = load()
    for (g, h), P in D.items():
        P["Trad_avg"] = P[TRAD].mean(axis=1); P["ML_avg"] = P[ML].mean(axis=1)
        P["Trad_sel"], P["trad_name"] = roll_choice(P, TC, h); P["ML_sel"], P["ml_name"] = roll_choice(P, MC, h)
    return D

if __name__ == "__main__":
    D = build(); rows, sub, ch = [], [], []; allm = TC + MC + ["Trad_sel", "ML_sel"]
    for g in TG:
        for h in HS:
            P = D[g, h]; Q = P[(P.index >= START) & P.actual.notna()]; a = Q.actual.astype(float)
            rm = lambda m, q=Q: np.sqrt(((q[m].astype(float) - q.actual) ** 2).mean())
            hind = min(TC, key=rm)
            for m in allm:
                e = a - Q[m].astype(float); t, p = dm(a, e, h); tc, pc = cw(a, Q[m].astype(float), h)
                t2, p2 = dm(a - Q.Trad_sel.astype(float), e, h); t3, p3 = dm(a - Q[hind].astype(float), e, h)
                rows.append(dict(target=g, h=h, model=m, n=len(Q), rmse_bp=100 * rm(m), vs_nochange=rm(m) / rm("RW"), dm_p=p, cw_p=pc,
                                 vs_trad_sel=rm(m) / rm("Trad_sel"), dm_p_trad=p2, vs_trad_hind=rm(m) / rm(hind), dm_p_hind=p3, hind=hind,
                                 hit=100 * (np.sign(Q[m].astype(float)) == np.sign(a))[a != 0].mean() if m != "RW" else np.nan))
                for s, (b, c) in SUB.items():
                    q = Q[(Q.index >= b) & (Q.index <= c)]
                    sub.append(dict(target=g, h=h, model=m, period=s, n=len(q), vs_nochange=rm(m, q) / rm("RW", q), vs_trad_sel=rm(m, q) / rm("Trad_sel", q)))
            for k in ("trad_name", "ml_name"):
                for n, c in Q[k].value_counts(normalize=True).items(): ch.append(dict(target=g, h=h, side=k, model=n, share=c))
    A = pd.DataFrame(rows); A.to_csv(f"{R}/accuracy.csv", index=False, float_format="%.4f")
    pd.DataFrame(sub).to_csv(f"{R}/subperiods.csv", index=False, float_format="%.4f"); pd.DataFrame(ch).to_csv(f"{R}/choices.csv", index=False, float_format="%.3f")
    # Reality check over every ML forecast x target x horizon, jointly resampled
    out = []
    for bench in ("RW", "Trad_sel"):
        cols = {}
        for g in TG:
            for h in HS:
                P = D[g, h]; Q = P[(P.index >= START) & (P.index <= "2025-11")]
                for m in MC + ["ML_sel"]: cols[g, h, m] = (Q[bench].astype(float) - Q.actual) ** 2 - (Q[m].astype(float) - Q.actual) ** 2
        X = pd.DataFrame(cols).astype(float); V = X.values; n, k = V.shape
        se = np.array([np.sqrt(hac(V[:, j], int(np.ceil(1.5 * X.columns[j][1])))) for j in range(k)]); tstat = V.mean(0) / se
        rng = np.random.default_rng(11); mx = []
        for _ in range(999):
            ix = np.empty(n, int); ix[0] = rng.integers(n)
            for i in range(1, n): ix[i] = rng.integers(n) if rng.random() < 1 / 18 else (ix[i - 1] + 1) % n
            mx.append(((V[ix].mean(0) - V.mean(0)) / se).max())
        out.append(dict(benchmark=bench, comparisons=k, best=str(X.columns[tstat.argmax()]), max_t=tstat.max(), p=(1 + np.sum(np.array(mx) >= tstat.max())) / 1000))
    pd.DataFrame(out).to_csv(f"{R}/reality_check.csv", index=False); print(pd.DataFrame(out).to_string())
    pd.set_option("display.width", 200)
    print(A.pivot_table(index=["target", "h"], columns="model", values="vs_nochange")[TC + ["Trad_sel"]].round(3).to_string())
    print(A.pivot_table(index=["target", "h"], columns="model", values="vs_nochange")[MC + ["ML_sel"]].round(3).to_string())
    x = A[A.model == "ML_sel"][["target", "h", "n", "rmse_bp", "vs_nochange", "dm_p", "cw_p", "vs_trad_sel", "dm_p_trad", "vs_trad_hind", "dm_p_hind", "hind", "hit"]]; print(x.round(3).to_string(index=False))
