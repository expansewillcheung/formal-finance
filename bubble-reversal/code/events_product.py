"""事件研究与看跌价差（规则见 PROTOCOL.md）。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import data as d, pilot as p
from scipy.stats import norm
R=p.R
def events(ret,mkt,th=1.0):
    lr=np.log1p(ret); lm=np.log1p(mkt); own=np.expm1(p.roll(lr,24)); rel=own.sub(np.expm1(p.roll(lm,24)),axis=0); E=[]
    for c in ret:
        last=None
        for t in ret.index[(own[c]>=th)&(rel[c]>=th)]:
            if last is not None and (t-last).n<=24: continue
            last=t; x=(1+ret[c].loc[t+1:t+24].dropna()).cumprod()
            if len(x)<6: continue
            path=pd.concat([pd.Series([1.0],[t]),x]); dd=(path/path.cummax()-1).min(); m=(1+mkt.loc[x.index]).prod()
            # 高点取大跌前的最高点
            k=(path/path.cummax()-1).idxmin(); pk=path.loc[:k].idxmax()
            E.append(dict(标的=c,触发月=str(t),观察月数=len(x),见顶用月=(pk-t).n,触发后再涨=path[pk]-1,最大跌幅=dd,大跌=dd<=-.4,期末收益=x.iloc[-1]-1,期末超额=x.iloc[-1]-m,完整=len(x)==24))
    return pd.DataFrame(E)
def bs_put(S,K,T,s,r=.02):
    a=(np.log(S/K)+(r+s*s/2)*T)/(s*T**.5); return K*np.exp(-r*T)*norm.cdf(-a+s*T**.5)-S*norm.cdf(-a)
def spread(W,ret,start,end,H=6,mult=1.2):
    sig=(W<0)&~((W.shift(1)<0).fillna(False)); vol=np.log1p(ret).rolling(12,min_periods=12).std()*12**.5; o=[]
    for c in W:
        for t in W.index[sig[c]]:
            if not (pd.Period(start,"M")<=t<=pd.Period(end,"M")-H): continue
            x=ret[c].loc[t+1:t+H]; s=vol[c].get(t,np.nan)
            if x.isna().any() or np.isnan(s): continue
            prem=bs_put(1,1,H/12,s*mult)-bs_put(1,.75,H/12,s*mult); S=(1+x).prod(); pay=max(1-S,0)-max(.75-S,0); o.append((c,str(t),prem,pay))
    o=pd.DataFrame(o,columns=["标的","月","权利金","赔付"]); return o
if __name__=="__main__":
    f=d.french(); I=["NoDur","Durbl","Manuf","Enrgy","Chems","BusEq","Telcm","Utils","Shops","Hlth","Money","Other"]; mk=f.MktRF+f.RF
    T,N,D,_=d.etf(); spy=T.pop("SPY"); spn=N.pop("SPY"); D.pop("SPY"); ret=np.expm1(T); mb=np.expm1(spy)
    ex=T.sub(spy,axis=0); Nx=N.sub(spn,axis=0); Dx=(T-N).sub(spy-spn,axis=0); dy=d.gs10().diff()
    ea=events(f[I],mk); eb=events(ret,mb); print("A 触发",len(ea)); print(ea.round(2).to_string()); print("B 触发",len(eb)); print(eb.round(2).to_string()); eb.round(3).to_csv(R+"events_B.csv",index=False)
    c=eb[eb.完整|eb.大跌]; print("B 可判定",len(c),"大跌",c.大跌.sum(),"平均见顶月",c[c.大跌].见顶用月.mean(),"再涨",c[c.大跌].触发后再涨.mean())
    e5=events(ret,mb,.5); c5=e5[e5.完整|e5.大跌]; print("门槛50%:",len(c5),"大跌",c5.大跌.sum())
    # 触发后 24 个月内，好消息失效前后（失效状态 vs 非失效状态）的次月超额收益
    W,_=p.signals(ex,dy=dy,Nx=Nx,Dx=Dx,vol=D); nd=p.roll(Nx,3)-3*Nx.rolling(24,min_periods=24).mean(); dd=p.roll(Dx,3)-3*Dx.rolling(24,min_periods=24).mean(); F=(nd>0)&(dd<0)
    a,b=[],[]
    for _,r in eb.iterrows():
        t0=pd.Period(r.触发月,"M")
        for t in pd.period_range(t0,t0+23,freq="M"):
            if t+1 in ret.index and not np.isnan(ret.at[t+1,r.标的]) and not np.isnan(nd.at[t,r.标的]): (a if F.at[t,r.标的] else b).append(ret.at[t+1,r.标的]-mb[t+1])
    print("失效月 次月超额 %.2f (n=%d)  其他月 %.2f (n=%d)"%(100*np.mean(a),len(a),100*np.mean(b),len(b)))
    # 全体面板：四种隔夜/日内组合的次月超额
    fw=ret.sub(mb,axis=0).shift(-1); hot=p.hotmask(p.roll(ex,24)); rows=[]
    for nm,H in (("热门",hot),("非热门",~hot&nd.notna())):
        for l,m in (("夜涨日跌",(nd>0)&(dd<0)),("夜涨日涨",(nd>0)&(dd>0)),("夜跌日涨",(nd<0)&(dd>0)),("夜跌日跌",(nd<0)&(dd<0))):
            x=fw.where(H&m).stack().dropna(); rows.append((nm,l,len(x),x.mean()*100,x.std()*100/len(x)**.5))
    q=pd.DataFrame(rows,columns=["组","状态","n","次月超额%","标准误(未聚类)"]); print(q.round(2)); q.round(3).to_csv(R+"states_B.csv",index=False)
    P=[]
    for k in ("V1 直接做空热门","V3 热门且转弱才空","V5 好消息失效才空"):
        for m in (1.0,1.2,1.5):
            o=spread(W[k],ret,"2011-08","2026-12",mult=m); P.append((k,m,len(o),o.权利金.mean()*100,o.赔付.mean()*100,o.赔付.sum()/o.权利金.sum(),(o.赔付>o.权利金).mean()*100,(o.权利金.mean()/o.赔付[o.赔付>0].mean())*100))
    P=pd.DataFrame(P,columns=["信号","波动率倍数","笔数","平均权利金%","平均赔付%","赔付/权利金","赚钱占比%","打平所需到期价内占比%"]); print(P.round(2).to_string()); P.round(3).to_csv(R+"put_spread_B.csv",index=False)
    # 触发后 24 个月内：状态差异按日历月整块自助，另报“首次失效之前/之后”
    recs=[]
    for i,r in eb.iterrows():
        t0=pd.Period(r.触发月,"M"); seen=False
        for t in pd.period_range(t0,t0+23,freq="M"):
            if t+1 not in ret.index or np.isnan(ret.at[t+1,r.标的]) or np.isnan(nd.at[t,r.标的]): continue
            fl=bool(F.at[t,r.标的]); seen=seen or fl; recs.append((i,t+1,fl,seen,ret.at[t+1,r.标的]-mb[t+1]))
    Z=pd.DataFrame(recs,columns=["ev","m","fail","after","x"]); rng=np.random.default_rng(1)
    def boot(col):
        o=Z[Z[col]].x.mean()-Z[~Z[col]].x.mean(); ms=pd.period_range(Z.m.min(),Z.m.max(),freq="M"); G={m:g for m,g in Z.groupby("m")}; b=[]
        for _ in range(2000):
            ix=[]; 
            while len(ix)<len(ms): s=rng.integers(len(ms)); ix+= [ms[(s+j)%len(ms)] for j in range(6)]
            q=pd.concat([G[m] for m in ix[:len(ms)] if m in G]); 
            if q[col].nunique()==2: b.append(q[q[col]].x.mean()-q[~q[col]].x.mean())
        return o,np.percentile(b,[2.5,97.5]),np.mean(np.array(b)>=0)
    for col in ("fail","after"):
        o,ci,pv=boot(col); print(col,"差异%.2f%% 区间 %.2f~%.2f 单侧p=%.3f"%(o*100,ci[0]*100,ci[1]*100,pv),"n",Z[col].sum(),(~Z[col]).sum(),"均值",round(100*Z[Z[col]].x.mean(),2),round(100*Z[~Z[col]].x.mean(),2))
    print("失效月涉及事件数",Z[Z.fail].ev.nunique(),"日历月数",Z[Z.fail].m.nunique()); print(Z[Z.fail].groupby("ev").x.agg(["count","mean"]).round(3).T.to_string())
    Z.to_csv(R+"event_months_B.csv",index=False)
