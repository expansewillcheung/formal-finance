"""Parse raw readings, validate them, build month-end panel and real-time-safe features."""
import os, sys, calendar, datetime as dt
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
WEEKLY = {"y3m": "WGS3MO", "y1": "WGS1YR", "y2": "WGS2YR", "y5": "WGS5YR", "y10": "WGS10YR"}
MONTHLY = ["CPIAUCNS", "CPILFENS", "UNRATENSA", "FEDFUNDS", "MCOILWTICO", "GS2", "GS10"]
LAST = pd.Period("2026-11", "M")          # last complete month
# Months whose latest macro release was delayed by a US government shutdown: use one more month of lag.
DELAYED = ["1996-01", "2013-10", "2025-10", "2025-11"]

def last_friday(y, m):
    d = dt.date(y, m, calendar.monthrange(y, m)[1])
    while d.weekday() != 4: d -= dt.timedelta(1)
    return d

def read_weekly(code):
    out, bad = {}, []
    for line in open(os.path.join(RAW, code + ".txt")):
        yr, rest = line.split(":"); yr = int(yr)
        for tok in rest.split():
            md, v = tok.split("="); m, d = int(md[:2]), int(md[2:])
            p = pd.Period(f"{yr}-{m:02d}", "M")
            if p <= LAST and last_friday(yr, m) != dt.date(yr, m, d): bad.append((code, yr, md))
            out[p] = float(v)
    s = pd.Series(out).sort_index(); s = s[s.index <= LAST]
    assert not bad, bad
    assert len(s) == len(pd.period_range(s.index[0], LAST, freq="M")), code
    return s

def read_monthly(code):
    out = {}
    for line in open(os.path.join(RAW, code + ".txt")):
        yr, rest = line.split(":")
        for m, tok in enumerate(rest.split(), 1):
            out[pd.Period(f"{yr}-{m:02d}", "M")] = np.nan if tok == "NA" else float(tok)
    return pd.Series(out).sort_index()

def panel():
    Y = pd.DataFrame({k: read_weekly(v) for k, v in WEEKLY.items()})
    M = pd.DataFrame({k: read_monthly(k) for k in MONTHLY})
    return Y, M

def macro_asof(M, idx, extra=0):
    """Macro transforms, then lag one month (two in shutdown-delayed months)."""
    F = M.copy(); 
    for c in ["CPIAUCNS", "CPILFENS", "UNRATENSA"]: F[c] = F[c].ffill()
    Z = pd.DataFrame({
        "cpi_yoy": 100 * np.log(F.CPIAUCNS / F.CPIAUCNS.shift(12)),
        "core_yoy": 100 * np.log(F.CPILFENS / F.CPILFENS.shift(12)),
        "core_acc": 100 * np.log(F.CPILFENS / F.CPILFENS.shift(12)) - 100 * np.log(F.CPILFENS.shift(6) / F.CPILFENS.shift(18)),
        "ur_ma12": F.UNRATENSA.rolling(12).mean(),
        "ur_chg12": F.UNRATENSA - F.UNRATENSA.shift(12),
        "ff": F.FEDFUNDS, "ff_chg12": F.FEDFUNDS - F.FEDFUNDS.shift(12),
        "oil_yoy": 100 * np.log(F.MCOILWTICO / F.MCOILWTICO.shift(12))})
    A = Z.shift(1 + extra); B = Z.shift(2 + extra)
    for p in DELAYED: A.loc[pd.Period(p, "M")] = B.loc[pd.Period(p, "M")]
    return A.reindex(idx)

def ns_loadings(mat, lam=0.0609):
    x = lam * np.asarray(mat, float); a = (1 - np.exp(-x)) / x
    return np.column_stack([np.ones_like(x), a, a - np.exp(-x)])

def features(Y, M, extra=0):
    X = Y.copy()
    X["s10_2"] = Y.y10 - Y.y2; X["s10_3m"] = Y.y10 - Y.y3m; X["s2_3m"] = Y.y2 - Y.y3m
    X["curv"] = 2 * Y.y5 - Y.y2 - Y.y10
    for k in (1, 3, 12):
        for c in ("y3m", "y2", "y10"): X[f"d{k}_{c}"] = Y[c] - Y[c].shift(k)
    X = X.shift(extra)
    Z = macro_asof(M, Y.index, extra); Z["real_ff"] = Z.ff - Z.core_yoy
    return X, Z

def targets(Y):
    return pd.DataFrame({"y2": Y.y2, "y10": Y.y10, "slope": Y.y10 - Y.y2})

if __name__ == "__main__":
    Y, M = panel()
    print("weekly rows", Y.shape, Y.index[0], Y.index[-1], "missing", int(Y.isna().sum().sum()))
    print("macro missing 1986+:\n", M["1986":"2026-11"].isna().sum().to_dict())
    # month-end reading must sit close to monthly averages, and far-off points flag a misread digit
    for a, b in (("y2", "GS2"), ("y10", "GS10")):
        gap = (Y[a] - M[b].reindex(Y.index)).abs(); print(a, "vs", b, "median gap", round(gap.median(), 3), "max", round(gap.max(), 2), gap.idxmax())
    # neighbour check: residual of each maturity on the others
    for c in Y:
        o = [k for k in Y if k != c]; D = Y.diff().dropna()
        A = np.column_stack([np.ones(len(D)), D[o]]); r = D[c] - A @ np.linalg.lstsq(A, D[c], rcond=None)[0]
        print(c, "largest curve residual", r.abs().nlargest(3).round(2).to_dict())
    print("largest CPI monthly moves", (100 * np.log(M.CPIAUCNS).diff()).abs().nlargest(4).round(2).to_dict())
    print("largest core CPI monthly moves", (100 * np.log(M.CPILFENS).diff()).abs().nlargest(4).round(2).to_dict())
    print("largest FF moves", M.FEDFUNDS.diff().abs().nlargest(4).to_dict())
    os.makedirs(os.path.join(ROOT, "data", "processed"), exist_ok=True)
    X, Z = features(Y, M)
    Y.to_csv(os.path.join(ROOT, "data/processed/yields_month_end_week.csv"), index_label="month")
    M.to_csv(os.path.join(ROOT, "data/processed/macro_monthly.csv"), index_label="month")
    pd.concat([X, Z], axis=1)["1987":].to_csv(os.path.join(ROOT, "data/processed/features.csv"), index_label="month")
    print("feature NaN from 1987:", int(pd.concat([X, Z], axis=1)["1987":].isna().sum().sum()), "ncol", X.shape[1], Z.shape[1])
