"""“只退出”策略与预测检验。规则见 PROTOCOL.md 修订二。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import data as d, pilot as p
import statsmodels.api as sm
END="2026-12"
def tbill():
    r={}
    for ln in open(f"{d.ROOT}/../ust-yield-ml/data/raw/WGS3MO.txt"):
        if ":" not in ln: continue
        y,v=ln.split(":",1)
        for x in v.split():
            k,z=x.split("=")
            if z not in ("NA","."): r[pd.Period(f"{y.strip()}-{k[:2]}","M")]=float(z)
    return pd.Series(r).sort_index()
def load(group="B"):
    if group=="B": T,N,D,_=d.etf()
    elif group=="C": T,N=d.holdout()
    else:
        T,N,D,_=d.etf(); Tc,Nc=d.holdout(); T=T.join(Tc.drop(columns="SPY")); N=N.join(Nc.drop(columns="SPY"))
    spy=T.pop("SPY"); spn=N.pop("SPY"); ret=np.expm1(T); mb=np.expm1(spy)
    Nx=N.sub(spn,axis=0); Dx=(T-N).sub(spy-spn,axis=0)
    nd=p.roll(Nx,3)-3*Nx.rolling(24,min_periods=24).mean(); dd=p.roll(Dx,3)-3*Dx.rolling(24,min_periods=24).mean()
    own=np.expm1(p.roll(T,24)); rel=own.sub(np.expm1(p.roll(spy,24)),axis=0)
    P=np.exp(T.cumsum()); ma=(P<P.rolling(10,min_periods=10).mean())
    return T,ret,mb,(nd>0)&(dd<0),own,rel,ma,P
def window(own,rel,th): return ((own>=th)&(rel>=th)).astype(float).rolling(24,min_periods=1).max()>0
def lit(win,F):
    """本轮窗口内 F 是否已亮过（含当月）；窗口中断后重新计。"""
    w,f=win.values,F.reindex(columns=win.columns).values.astype(bool); out=np.zeros(w.shape,bool); s=np.zeros(w.shape[1],bool)
    for t in range(len(w)): s=w[t]&(s|f[t]); out[t]=s
    out=pd.DataFrame(out,index=win.index,columns=win.columns)
    return out
def port(win,off,ret,rf,start,cost=.001,lag=1):
    """win: 在窗口内；off: 该份额放国库券。返回净收益和 ETF 仓位占比。"""
    k=win.sum(axis=1); w=(win&~off).astype(float).div(k.where(k>0),axis=0).fillna(0)
    w1=w.shift(lag).fillna(0); cash=1-w1.sum(axis=1)
    rf1=(rf.shift(1)/1200).reindex(ret.index)
    g=(w1*ret.fillna(0)).sum(axis=1)+cash*rf1
    to=w1.diff().abs().sum(axis=1)+cash.diff().abs()
    return (g-cost*to).loc[start:END],w1.sum(axis=1).loc[start:END],to.loc[start:END]
def st(n,rf1):
    c=(1+n).cumprod(); x=n-rf1.loc[n.index]
    return dict(年化净收益=(c.iloc[-1]**(12/len(n))-1)*100,年化波动=n.std()*12**.5*100,夏普=x.mean()/x.std()*12**.5 if x.std()>1e-9 else np.nan,最大回撤=min(0,(c/c.cummax()-1).min(),c.min()-1)*100)
def rules(own,rel,F,ma,th):
    win=window(own,rel,th); Z=pd.DataFrame(False,index=win.index,columns=win.columns)
    return win,{"X0 一直持有":Z,"X1 只退出":lit(win,F),"X2 逐月切换":F&win,"X3 均线退出":ma&win}
if __name__=="__main__":
    pd.set_option("display.width",220,"display.max_columns",30,"display.unicode.east_asian_width",True)
    T,ret,mb,F,own,rel,ma,P=load(); rf=tbill(); rf1=rf.shift(1)/1200; rf1=rf1.reindex(ret.index)
    print("国库券月份",rf.index[0],rf.index[-1],"缺",rf1.loc["2011-08":END].isna().sum())
    O=[]; nets={}
    for th in (1.,.5,.75,1.5):
        win,W=rules(own,rel,F,ma,th); start=win.any(axis=1).idxmax()+1
        for nm,off in W.items():
            n,ex,to=port(win,off,ret,rf,start); nets[(th,nm)]=n
            r=st(n,rf1); d0=n-nets[(th,"X0 一直持有")]
            r.update(ETF仓位=ex.mean()*100,年换手=to.mean()*12,减X0年化=d0.mean()*1200,减X0_t=p.nw(d0)[1] if nm[:2]!="X0" else np.nan)
            for lab,kw in (("晚一月减X0",{"lag":2}),("成本0.25%减X0",{"cost":.0025})):
                r[lab]=(port(win,off,ret,rf,start,**kw)[0]-port(win,W["X0 一直持有"],ret,rf,start,**kw)[0]).mean()*1200
            O.append(dict(门槛=th,规则=nm,起=str(start),月数=len(n),**r))
        for nm,x in (("X4 触发即退出(国库券)",rf1),("SPY",mb)):
            x=x.loc[start:END]; nets[(th,nm)]=x; r=st(x,rf1); d0=x-nets[(th,"X0 一直持有")]; r.update(减X0年化=d0.mean()*1200,减X0_t=p.nw(d0)[1]); O.append(dict(门槛=th,规则=nm,起=str(start),月数=len(x),**r))
    O=pd.DataFrame(O); print(O.round(2).to_string()); O.round(3).to_csv(p.R+"exit_only.csv",index=False)
    pd.DataFrame({k[1]:v for k,v in nets.items() if k[0]==1.}).to_csv(p.R+"exit_nets.csv")
    # 安慰剂
    win,W=rules(own,rel,F,ma,1.); start=win.any(axis=1).idxmax()+1; base=nets[(1.,"X0 一直持有")]
    rng=np.random.default_rng(11); pl={"X1 只退出":[], "X2 逐月切换":[]}; ok=T.rolling(24,min_periods=24).count()>=24
    for _ in range(2000):
        G=F.copy()
        for c in F:
            i=np.where(ok[c].values)[0]; v=F[c].values[i]; col=np.zeros(len(F),bool); col[i]=np.roll(v,rng.integers(1,len(i))); G[c]=col
        pl["X1 只退出"].append((port(win,lit(win,G),ret,rf,start)[0]-base).mean()*1200)
        pl["X2 逐月切换"].append((port(win,G&win,ret,rf,start)[0]-base).mean()*1200)
    for k,v in pl.items():
        v=np.array(v); a=(nets[(1.,k)]-base).mean()*1200; print("安慰剂",k,"真实 %.2f 随机均值 %.2f  5%%~95%% %.2f~%.2f  单侧p %.3f"%(a,v.mean(),*np.quantile(v,[.05,.95]),((v>=a).sum()+1)/2001))
    pd.DataFrame(pl).round(4).to_csv(p.R+"exit_placebo.csv",index=False)
    # 逐次触发
    ev=pd.read_csv(p.R+"events_B.csv"); L=[]
    for _,e in ev.iterrows():
        c=e.标的; t0=pd.Period(e.触发月,"M"); ix=ret.index[(ret.index>t0)][:24]; r=ret.loc[ix,c]
        f=F.loc[t0:ix[-1],c]; f1=f.idxmax() if f.any() else None
        hold=(1+r).prod()-1; q=r.where(r.index<=f1,rf1.loc[ix]) if f1 is not None else r
        L.append((c,str(t0),len(ix),str(f1) if f1 is not None else "", (f1-t0).n if f1 is not None else np.nan, hold*100,((1+q).prod()-1)*100,e.大跌,e.完整))
    L=pd.DataFrame(L,columns=["标的","触发月","月数","首次失效","隔月数","一直持有%","失效退出%","大跌","完整"]); L["差"]=L["失效退出%"]-L["一直持有%"]
    print(L.round(1).to_string()); L.round(2).to_csv(p.R+"exit_events.csv",index=False); K=L[L.完整]
    print("可判定 %d 次，退出更好 %d 次；均值 持有 %.1f 退出 %.1f；中位 差 %.1f"%(len(K),(K.差>0).sum(),K["一直持有%"].mean(),K["失效退出%"].mean(),K.差.median()))
    print("大跌的事件里 差 均值",K[K.大跌].差.mean(),"未大跌",K[~K.大跌].差.mean(), "从未亮灯",(K.首次失效=="").sum())
    # 预测检验
    R=[]
    for c in P:
        x=P[c].dropna()
        for t in range(len(x)-24):
            m=x.index[t]
            if not win.at[m,c]: continue
            y=x.iloc[t:t+25]; R.append((c,m,int((y/y.cummax()-1).min()<=-.4),int(F.at[m,c]),own.at[m,c],int(ma.at[m,c])))
    R=pd.DataFrame(R,columns=["c","m","Y","F","run","ma"]); print("ETF月",len(R),"ETF数",R.c.nunique(),"日历月",R.m.nunique())
    def est(R):
        b=sm.OLS(R.Y,sm.add_constant(R[["F","run","ma"]])).fit().params
        return [R.Y[R.F==1].mean()*100,R.Y[R.F==0].mean()*100,(R.Y[R.F==1].mean()-R.Y[R.F==0].mean())*100,(R.Y[R.ma==1].mean()-R.Y[R.ma==0].mean())*100,b.F*100,b.run*100,b.ma*100]
    e=est(R); G={c:g for c,g in R.groupby("c")}; cs=list(G); B=[]
    for _ in range(2000):
        q=pd.concat([G[c] for c in rng.choice(cs,len(cs))])
        if q.F.nunique()>1 and q.ma.nunique()>1: B.append(est(q))
    B=np.array(B); lab=["F亮时大跌%","F不亮时大跌%","差","均线破位差","回归F","回归涨幅(每+100%)","回归均线"]
    Q=pd.DataFrame({"值":e,"低2.5":np.quantile(B,.025,axis=0),"高97.5":np.quantile(B,.975,axis=0)},index=lab); print(Q.round(1).to_string()); Q.round(2).to_csv(p.R+"predict.csv")
