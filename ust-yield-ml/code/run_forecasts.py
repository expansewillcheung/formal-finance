"""Walk-forward forecasts for one horizon.  usage: run_forecasts.py H [variant]
variants: main | delay (all features one month older) | shuffle (training targets permuted) | nopurge (deliberate leak)"""
import sys, os, time, numpy as np, pandas as pd
from data import panel, features, targets, ROOT
from models import TRAD, ML, trad, ml_fit
h = int(sys.argv[1]); var = sys.argv[2] if len(sys.argv) > 2 else "main"; part = sys.argv[3] if len(sys.argv) > 3 else None
Y, M = panel(); X, Z = features(Y, M, extra=1 if var == "delay" else 0); T = targets(Y); idx = Y.index
XY = X.values; XYM = np.column_stack([X.values, Z.values]); Yv = Y.values; mac = Z[["core_yoy", "ur_chg12", "ff_chg12"]].values
s0 = idx.get_loc(pd.Period("1987-03" if var == "delay" else "1987-02", "M")); first = idx.get_loc(pd.Period("1992-01" if var == "main" else "1997-01", "M"))
models = (TRAD if var == "main" else []) + (ML if var == "main" else ["Ridge", "RF_YM", "LGB_YM"])
if part == "trad": models = TRAD
if part == "ml": models = [m for m in models if m in ML]
rng = np.random.default_rng(7); rows = []; t0 = time.time()
step = 3 if var in ("shuffle", "nopurge") else 1        # every third origin is enough for these two checks
org = range(first, len(idx), step)
for t in org:
    for tgt in T:
        tg = T[tgt].values
        s = np.arange(s0, t - h + 1) if var != "nopurge" else np.arange(s0, min(t, len(idx) - h))   # nopurge uses targets not yet realised
        yt = tg[s + h] - tg[s]
        if var == "shuffle": yt = rng.permutation(yt)
        act = tg[t + h] - tg[t] if t + h < len(idx) else np.nan
        for m in models:
            if m in TRAD: f = trad(m, Yv, tg, mac, t, s0, h, tgt)
            else:
                D = XY if m.endswith("_Y") else XYM
                f = float(ml_fit(m, D[s], yt, D[[t]])[0])
            rows.append((str(idx[t]), tgt, h, m, f, act))
os.makedirs(os.path.join(ROOT, "results", "forecasts"), exist_ok=True)
pd.DataFrame(rows, columns=["origin", "target", "h", "model", "pred", "actual"]).to_csv(
    os.path.join(ROOT, f"results/forecasts/{var}_{part or 'all'}_h{h}.csv"), index=False, float_format="%.6f")
print(var, part, h, len(rows), round(time.time() - t0, 1), "s")
