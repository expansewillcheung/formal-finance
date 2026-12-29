import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import data as d, pilot as p
T,N,D,_=d.etf(); spy=T.pop("SPY"); spn=N.pop("SPY"); ret=np.expm1(T); mb=np.expm1(spy); ex=T.sub(spy,axis=0); Nx=N.sub(spn,axis=0); Dx=(T-N).sub(spy-spn,axis=0)
nd=p.roll(Nx,3)-3*Nx.rolling(24,min_periods=24).mean(); dd=p.roll(Dx,3)-3*Dx.rolling(24,min_periods=24).mean(); F=(nd>0)&(dd<0)
own=np.expm1(p.roll(T,24)); rel=own.sub(np.expm1(p.roll(spy,24)),axis=0)
mom=p.roll(ex,12)-ex; r=mom.rank(axis=1,pct=True); w=(r>.75).astype(float).div((r>.75).sum(axis=1).clip(lower=1),axis=0)-(r<=.25).astype(float).div((r<=.25).sum(axis=1).clip(lower=1),axis=0)
MOM=(w.shift(1).fillna(0)*ret.fillna(0)).sum(axis=1); X=pd.concat([mb,MOM],axis=1)
win=((own>=1)&(rel>=1)).astype(float).rolling(24,min_periods=1).max()>0; W=-(win&F).astype(float)
for b in (.01,.05):
    n,g,to,ac=p.run(W,ret,mb,"2011-08","2026-12",borrow=b); print(b,{k:round(v,2) for k,v in p.stat(n,g,to,ac,X).items()})
n=p.run(W,ret,mb,"2011-08","2026-12",borrow=.05)[0]; c=(1+n).cumprod(); print("V9 5% 年度净值",c.groupby(c.index.year).last().round(3).to_dict())
P=pd.read_csv(p.R+"nets_B.csv",index_col=0); P.index=pd.PeriodIndex(P.index,freq="M")
for k in P: 
    q=(1+P[k]).cumprod(); print(k, q.groupby(q.index.year).last().round(3).to_dict())
# 防前视：打乱未来后信号不变
rng=np.random.default_rng(0); bad=0
for cut in rng.choice(range(60,len(T)-2),20,replace=False):
    T2=T.copy(); N2=N.copy(); ix=T.index[cut+1:]; T2.loc[ix]=rng.normal(0,.1,T2.loc[ix].shape); N2.loc[ix]=rng.normal(0,.1,N2.loc[ix].shape)
    e2=T2.sub(spy,axis=0); a=p.signals(e2,Nx=N2.sub(spn,axis=0),Dx=(T2-N2).sub(spy-spn,axis=0),vol=D[T.columns])[0]; b0=p.signals(ex,Nx=Nx,Dx=Dx,vol=D[T.columns])[0]
    bad+=sum(not a[k].loc[:T.index[cut]].equals(b0[k].loc[:T.index[cut]]) for k in a)
print("前视检查 不一致次数",bad,"/",20*len(a))
