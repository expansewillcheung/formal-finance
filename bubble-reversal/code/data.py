"""读取并校验 ETF 月度数据；读取 A 组月度数据与 GS10。"""
import re, os, numpy as np, pandas as pd
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def etf():
    T,N,D={}, {}, {}; bad=[]
    for ln in open(f"{ROOT}/data/etf_monthly_raw.txt"):
        h,b=ln.strip().split("|"); s,m,st,sn,sd=h.split()
        a=np.array([[int(x) for x in p.split(",")] for p in b.split()])
        idx=pd.period_range(m,periods=len(a),freq="M")
        big=a[:,2].mean()>600
        if big: a[:,2]=np.round(a[:,2]/5)   # 有一段成交额刻度误为 ln*100，其余为 ln*20
        for k,(v,c) in enumerate(zip((int(st),int(sn),int(sd)),a.sum(0))):
            if v!=c and not (k==2 and big): bad.append((s,m,k,v,int(c)))
        for d,k in ((T,0),(N,1),(D,2)):
            d.setdefault(s,[]).append(pd.Series(a[:,k],idx))
    f=lambda d,sc: pd.DataFrame({k:pd.concat(v) for k,v in d.items()}).sort_index()/sc
    return f(T,1e4),f(N,1e4),f(D,20.),bad
def holdout():
    """C 组：12 只留出 ETF，只有总收益与隔夜收益；SPY 只补 2026-12（与 C 组同一天截止）。"""
    T,N={}, {}; bad=[]
    for ln in open(f"{ROOT}/data/etf_monthly_holdout.txt"):
        h,b=ln.strip().split("|"); s,m,st,sn=h.split(); a=np.array([[int(x) for x in p.split(",")] for p in b.split()])
        if (a[:,0].sum(),a[:,1].sum())!=(int(st),int(sn)): bad.append((s,m))
        idx=pd.period_range(m,periods=len(a),freq="M")
        T.setdefault(s,[]).append(pd.Series(a[:,0],idx)); N.setdefault(s,[]).append(pd.Series(a[:,1],idx))
    f=lambda d: pd.DataFrame({k:pd.concat(v) for k,v in d.items()}).sort_index()/1e4
    T,N=f(T),f(N); T0,N0,_,b0=etf(); assert not bad and not b0
    for X,X0 in ((T,T0),(N,N0)):
        x=X0["SPY"].copy(); x[pd.Period("2026-12","M")]=X["SPY"].dropna().iloc[-1]; X["SPY"]=x
    return T,N
def french():
    from linearmodels.datasets import french as fr
    f=fr.load(); f.index=pd.PeriodIndex(f.pop("dates"),freq="M"); return f
def gs10():
    r={}
    for ln in open(f"{ROOT}/../ust-yield-ml/data/raw/GS10.txt"):
        if ":" not in ln: continue
        y,v=ln.split(":"); 
        for i,x in enumerate(v.split()):
            if x!="NA": r[pd.Period(f"{y.strip()}-{i+1:02d}","M")]=float(x)
    return pd.Series(r).sort_index()
if __name__=="__main__":
    T,N,D,bad=etf(); print(T.shape,"校验失败:",bad)
    print(pd.DataFrame({"start":T.apply(lambda s:s.first_valid_index()),"end":T.apply(lambda s:s.last_valid_index()),"n":T.count(),"ann":(T.mean()*12).round(3),"night_ann":(N.mean()*12).round(3)}))
    g=gs10(); print(g.index[0],g.index[-1],len(g)); print((T.index==pd.period_range(T.index[0],T.index[-1],freq="M")).all())
