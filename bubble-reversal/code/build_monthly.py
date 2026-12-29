"""把任意来源的日线 CSV 汇总成本研究用的月度文件。原始行情不随仓库发布，见 data/README.md。

输入：data/daily/<代码>.csv，列为 date,open,close,volume（前复权，常规时段）。
输出：data/etf_monthly_raw.txt（B 组）与 data/etf_monthly_holdout.txt（C 组）。
自测：python3 build_monthly.py --test
"""
import os, sys, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GB="SPY SMH XBI IGV FDN XHB KRE GDX XOP ITA XME COPX URA LIT TAN ICLN ARKK KWEB BLOK MJ XLU".split(); GC="SPY IBB OIH SLX SIL REMX PBW XRT SOCL ARKG IBUY NLR JETS".split()
START={"SMH":"2013-07"}; FIRST,LAST="2009-08","2026-12"
def monthly(x):
    x=x.sort_values("date"); m=pd.PeriodIndex(pd.to_datetime(x.date),freq="M"); pc=x.close.shift(1)
    d=pd.DataFrame({"t":np.log(x.close/pc).values,"n":np.log(x.open/pc).values,"v":(x.close*x.volume).values},index=m).iloc[1:]
    g=d.groupby(level=0); o=pd.DataFrame({"t":(g.t.sum()*1e4).round().astype(int),"n":(g.n.sum()*1e4).round().astype(int),"v":(np.log(g.v.mean())*20).round().astype(int)}); return o
def line(s,o,vol):
    c=["t","n","v"] if vol else ["t","n"]; return f"{s} {o.index[0]} "+" ".join(str(o[k].sum()) for k in c)+"|"+" ".join(",".join(str(v) for v in r) for r in o[c].values.tolist())
def build():
    for fn,G,vol in (("etf_monthly_raw.txt",GB,True),("etf_monthly_holdout.txt",GC,False)):
        L=[]
        for s in G:
            o=monthly(pd.read_csv(f"{ROOT}/data/daily/{s}.csv")).loc[START.get(s,FIRST):LAST]
            if s=="SPY" and not vol: o=o.iloc[-1:]
            L.append(line(s,o,vol))
        open(f"{ROOT}/data/{fn}","w").write("\n".join(L)+"\n")
def test():
    d=pd.bdate_range("2020-01-30","2020-03-31"); r=np.random.default_rng(0); c=100*np.exp(np.cumsum(r.normal(0,.01,len(d)))); o=np.r_[c[0],c[:-1]]*np.exp(r.normal(0,.005,len(d)))
    x=pd.DataFrame({"date":d,"open":o,"close":c,"volume":1000}); m=monthly(x); a=x[x.date<"2020-02-01"].close.iloc[-1]; b=x[x.date<"2020-03-01"].close.iloc[-1]; e=x.close.iloc[-1]
    assert abs(m.t["2020-02"]-1e4*np.log(b/a))<=.5 and abs(m.t["2020-03"]-1e4*np.log(e/b))<=.5
    q=x[(x.date>="2020-03-01")]; pc=x.close.shift(1)[q.index]; assert abs(m.n["2020-03"]-1e4*np.log(q.open/pc).sum())<=.5
    print("自测通过")
if __name__=="__main__": test() if "--test" in sys.argv else build()
