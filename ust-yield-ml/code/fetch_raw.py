"""Optional: download the full original series straight from FRED (needs network access to fred.stlouisfed.org).
Writes data/raw_full/*.csv and compares them with the readings in data/raw/. Not used by the paper's results."""
import os, io, urllib.request, pandas as pd
from data import ROOT, WEEKLY, MONTHLY, read_weekly, read_monthly, LAST
out = os.path.join(ROOT, "data", "raw_full"); os.makedirs(out, exist_ok=True)
for code in list(WEEKLY.values()) + MONTHLY:
    b = urllib.request.urlopen(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}", timeout=60).read()
    open(os.path.join(out, code + ".csv"), "wb").write(b)
    d = pd.read_csv(io.BytesIO(b), na_values=["."]); d.columns = ["date", "v"]; d["m"] = pd.PeriodIndex(d.date, freq="M")
    full = d.groupby("m").v.last(); mine = read_weekly(code) if code in WEEKLY.values() else read_monthly(code)
    j = pd.concat([mine, full], axis=1, join="inner").dropna(); j = j[j.index <= LAST]; bad = j[(j.iloc[:, 0] - j.iloc[:, 1]).abs() > 1e-6]
    print(code, len(j), "months compared,", len(bad), "differ"); 
    if len(bad): print(bad)
