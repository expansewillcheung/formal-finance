"""V9 信号下的看跌价差、利率解释比例、统计功效。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import data as d, pilot as p, events_product as e
T,N,D,_=d.etf(); spy=T.pop("SPY"); spn=N.pop("SPY"); ret=np.expm1(T); mb=np.expm1(spy); ex=T.sub(spy,axis=0); Nx=N.sub(spn,axis=0); Dx=(T-N).sub(spy-spn,axis=0)
nd=p.roll(Nx,3)-3*Nx.rolling(24,min_periods=24).mean(); dd=p.roll(Dx,3)-3*Dx.rolling(24,min_periods=24).mean(); F=(nd>0)&(dd<0)
own=np.expm1(p.roll(T,24)); rel=own.sub(np.expm1(p.roll(spy,24)),axis=0); o=[]
for th in (.5,.75,1.,1.5):
    win=((own>=th)&(rel>=th)).astype(float).rolling(24,min_periods=1).max()>0
    for m in (1.,1.2,1.5):
        q=e.spread(-(win&F).astype(float),ret,"2011-08","2026-12",mult=m); o.append((th,m,len(q),q.权利金.mean()*100,q.赔付.mean()*100,q.赔付.sum()/q.权利金.sum(),(q.赔付>q.权利金).mean()*100))
O=pd.DataFrame(o,columns=["门槛","波动率倍数","笔数","权利金%","赔付%","赔付/权利金","赚钱占比%"]); print(O.round(2).to_string()); O.round(3).to_csv(p.R+"put_spread_V9.csv",index=False)
dy=d.gs10().diff(); f=d.french(); I=["NoDur","Durbl","Manuf","Enrgy","Chems","BusEq","Telcm","Utils","Shops","Hlth","Money","Other"]; exA=np.log1p(f[I]).sub(np.log1p(f.MktRF+f.RF),axis=0)
for nm,E in (("A 行业",exA),("B ETF",ex)):
    S=p.beta_resid_rate(E,dy); R24=p.roll(E,24); h=p.hotmask(R24)&S.notna(); r=((R24-S)/R24).where(h).stack().dropna(); print(nm,"热门涨幅中利率能解释的比例 中位数 %.0f%%  四分位 %.0f%%~%.0f%%  n=%d"%(r.median()*100,r.quantile(.25)*100,r.quantile(.75)*100,len(r)), "热门名单重合率 %.0f%%"%(100*(h&p.hotmask(S)).sum().sum()/h.sum().sum()))
win=((own>=1)&(rel>=1)).astype(float).rolling(24,min_periods=1).max()>0; n=p.run(-(win&F).astype(float),ret,mb,"2011-08","2026-12")[0]; s=p.stat(n); t=s["均值t值"]; print("V9 年化波动",n.std()*12**.5*100,"若真实夏普不变，t=2 需年数",(2/t)**2*len(n)/12,"t=3 需",(3/t)**2*len(n)/12)
print("最近的 3 个月期国库券",open(d.ROOT+"/../ust-yield-ml/data/raw/WGS3MO.txt").read().strip().splitlines()[-1])
