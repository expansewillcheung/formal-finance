"""Forecast models. Every function receives only data observable at the forecast origin."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
from data import ns_loadings

MATS = [3, 12, 24, 60, 120]
B = ns_loadings(MATS); PINV = np.linalg.pinv(B)
TRAD = ["RW", "AR_level", "ARp_diff", "VAR_PC", "DL_AR", "DL_VAR", "DL_shift", "Slope_reg", "Macro_factor"]
ML = ["Ridge", "RF_Y", "RF_YM", "LGB_Y", "LGB_YM"]

def ols(X, y, x0):
    X = np.column_stack([np.ones(len(X)), X]); x0 = np.r_[1.0, x0]
    return x0 @ np.linalg.lstsq(X, y, rcond=None)[0]

def pick(vec, tgt):                     # vec = 5 yields -> target
    return {"y2": vec[2], "y10": vec[4], "slope": vec[4] - vec[2]}[tgt]
NSW = {"y2": ns_loadings([24])[0], "y10": ns_loadings([120])[0]}; NSW["slope"] = NSW["y10"] - NSW["y2"]

def trad(name, Yv, tg, macro, t, s0, h, tgt):
    """Forecast of the h-month CHANGE. Yv: yields (T,5); tg: target level; rows up to t only; s0: first training row."""
    y0 = tg[t]; s = np.arange(s0, t - h + 1)              # origins with realised targets
    dy = tg[s + h] - tg[s]
    if name == "RW": return 0.0
    if name == "AR_level": return ols(tg[s][:, None], dy, np.r_[y0])
    if name == "Slope_reg": 
        z = lambda i: np.column_stack([Yv[i, 4] - Yv[i, 0], Yv[i, 2] - Yv[i, 0]])
        return ols(z(s), dy, z(np.r_[t])[0])
    if name == "ARp_diff":
        d = np.r_[np.nan, np.diff(tg[:t + 1])]; best = None
        for p in range(0, 7):
            u = np.arange(max(s0, 7), t - h + 1); L = np.column_stack([np.ones(len(u))] + [d[u - j] for j in range(p)])
            b, *_ = np.linalg.lstsq(L, tg[u + h] - tg[u], rcond=None); e = tg[u + h] - tg[u] - L @ b
            bic = len(u) * np.log(e @ e / len(u)) + (p + 1) * np.log(len(u))
            if best is None or bic < best[0]: best = (bic, np.r_[1.0, [d[t - j] for j in range(p)]] @ b)
        return best[1]
    if name == "VAR_PC":
        W = Yv[s0:t + 1]; mu = W.mean(0); V = np.linalg.svd(W - mu, full_matrices=False)[2][:3]
        F = (Yv[:t + 1] - mu) @ V.T
        f = np.array([ols(F[s], F[s + h, k], F[t]) for k in range(3)])
        return pick(mu + f @ V, tgt) - pick(mu + F[t] @ V, tgt)
    F = Yv[:t + 1] @ PINV.T                                 # Nelson-Siegel factors
    if name == "DL_AR": f = np.array([ols(F[s][:, [k]], F[s + h, k], F[t, [k]]) for k in range(3)])
    elif name == "DL_VAR": f = np.array([ols(F[s], F[s + h, k], F[t]) for k in range(3)])
    elif name == "DL_shift":                                # reversion to an exponentially smoothed endpoint
        E = np.empty_like(F); E[0] = F[0]
        for i in range(1, t + 1): E[i] = 0.98 * E[i - 1] + 0.02 * F[i]
        f = F[t].copy()
        for k in range(3):
            g = E[s, k] - F[s, k]; b = (g @ (F[s + h, k] - F[s, k])) / (g @ g); f[k] += b * (E[t, k] - F[t, k])
    elif name == "Macro_factor":
        z = np.column_stack([F, macro[:t + 1]])
        return ols(z[s], dy, z[t])
    if name == "DL_AR" or name == "DL_VAR":
        return NSW[tgt] @ f - y0                            # level forecast from fitted curve, as in Diebold-Li
    return NSW[tgt] @ (f - F[t])

def ml_fit(name, Xtr, ytr, Xt, seed=0):
    if name == "Ridge":
        m, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; A = (Xtr - m) / sd; n = len(A); ym = ytr.mean()
        b = np.linalg.solve(A.T @ A + 0.5 * n * np.eye(A.shape[1]), A.T @ (ytr - ym))
        return ym + ((Xt - m) / sd) @ b
    if name.startswith("RF"):
        return RandomForestRegressor(200, min_samples_leaf=5, max_features=1/3, random_state=seed, n_jobs=1).fit(Xtr, ytr).predict(Xt)
    ds = lgb.Dataset(Xtr, ytr, params={"verbose": -1, "min_data_in_leaf": 20})
    p = dict(objective="l2", learning_rate=0.03, num_leaves=7, min_data_in_leaf=20, bagging_fraction=0.8, bagging_freq=1,
             feature_fraction=0.5, seed=seed, num_threads=1, verbose=-1, deterministic=True, force_row_wise=True)
    return lgb.train(p, ds, num_boost_round=200).predict(Xt)
