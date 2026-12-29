"""第一轮试跑。规则见 PROTOCOL.md。输出到 results/。"""
import numpy as np, pandas as pd, sys, os, json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import data as d
import statsmodels.api as sm
R=d.ROOT+"/results/"; COST=.001; BORROW=.01
def roll(x,k): return x.rolling(k,min_periods=k).sum()
def beta_resid_rate(ex,dy):
    """24 个月涨幅中扣除 利率敏感度×利率变化；敏感度用过去 60（至少 36）个月。ex:log 超额, dy:百分点变化"""
    dy=dy.reindex(ex.index); out={}
    for c in ex:
        z=pd.concat([ex[c],dy],axis=1,keys=["y","x"])
        b=z.y.rolling(60,min_periods=36).cov(z.x)/z.x.where(z.y.notna()).rolling(60,min_periods=36).var()
        out[c]=roll(ex[c],24)-b*roll(dy,24)
    return pd.DataFrame(out)
def hotmask(S):
    n=S.notna().sum(axis=1); k=np.maximum(1,np.floor(n/4+.5))
    return S.rank(axis=1,ascending=False).le(k,axis=0)&(S>0)
def signals(ex,form=24,weak=3,dy=None,Nx=None,Dx=None,vol=None):
    R24=roll(ex,form); hot=hotmask(R24); w=roll(ex,weak)<0
    W={"V1 直接做空热门":-hot.astype(float),"V2 一直骑乘":hot.astype(float),
       "V3 热门且转弱才空":-(hot&w).astype(float),
       "V4 先骑后空":(hot&~w).astype(float)-(hot&w).astype(float)}
    if Nx is not None:
        nr,dr=roll(Nx,3),roll(Dx,3)
        nd=nr-3*Nx.rolling(24,min_periods=24).mean(); dd=dr-3*Dx.rolling(24,min_periods=24).mean()
        f=(nd>0)&(dd<0); fr=(nr>0)&(dr<0)
        v=np.exp(vol); att=v.rolling(3).mean()>v.rolling(24,min_periods=24).mean()
        W["V5 好消息失效才空"]=-(hot&f).astype(float)
        W["V6 先骑后空(消息)"]=(hot&~f).astype(float)-(hot&f).astype(float)
        W["V7 V5+关注度高"]=-(hot&f&att).astype(float)
        W["V5r 原定义"]=-(hot&fr).astype(float)
        W["V6r 原定义"]=(hot&~fr).astype(float)-(hot&fr).astype(float)
    if dy is not None:
        S=beta_resid_rate(ex,dy); h2=hotmask(S); W["V8 V3+扣利率"]=-(h2&w).astype(float).where(S.notna().any(axis=1),0)
    return W,hot
def run(W,ret,mkt,start,end,cost=COST,borrow=BORROW,lag=1):
    """每条腿总额 1：行业腿按信号等权，市场腿反向同额。ret,mkt 为简单收益。"""
    g=W.abs().sum(axis=1); w=W.div(g.where(g>0),axis=0).fillna(0)
    net=w.sum(axis=1); w1=w.shift(lag).fillna(0); m1=-net.shift(lag).fillna(0)
    r0=ret.fillna(0)
    gross=(w1*r0).sum(axis=1)+m1*mkt
    to=w1.diff().abs().sum(axis=1)+m1.diff().abs()
    b=w1.clip(upper=0).abs().sum(axis=1)*borrow/12
    n=(gross-cost*to-b).loc[start:end]
    return n,gross.loc[start:end],to.loc[start:end],(w1.abs().sum(axis=1)>0).loc[start:end]
def nw(x,X=None,l=6):
    X=np.ones(len(x)) if X is None else sm.add_constant(X)
    m=sm.OLS(np.asarray(x),np.asarray(X)).fit(cov_type="HAC",cov_kwds={"maxlags":l}); return m.params[0],m.tvalues[0]
def stat(n,g=None,to=None,act=None,X=None):
    c=(1+n).cumprod(); a=c.iloc[-1]**(12/len(n))-1; s=n.std()*12**.5
    o=dict(年化净收益=a*100,均值t值=nw(n)[1],夏普=n.mean()*12/s if s>0 else np.nan,最大回撤=(c/c.cummax()-1).min()*100,最差月=n.min()*100)
    if g is not None: o.update(年化毛收益=g.mean()*1200,年换手=to.mean()*12,持仓月占比=act.mean()*100)
    if X is not None: al,t=nw(n,X.loc[n.index]); o.update(alpha年化=al*1200,alpha_t=t)
    return o
def reality(P,B=2000,q=1/12,seed=7):
    X=P.values; T,k=X.shape; m=X.mean(0); rng=np.random.default_rng(seed); s=X.std(0); s[s==0]=np.inf
    obs=(np.sqrt(T)*m/s).max(); cnt=0
    for _ in range(B):
        ix=np.empty(T,int); ix[0]=rng.integers(T); nw_=rng.random(T)<q; j=rng.integers(0,T,T)
        for t in range(1,T): ix[t]=j[t] if nw_[t] else (ix[t-1]+1)%T
        cnt+=(np.sqrt(T)*(X[ix].mean(0)-m)/s).max()>=obs
    return obs,(cnt+1)/(B+1)
if __name__=="__main__":
    out={}; nets={}
    f=d.french(); I=["NoDur","Durbl","Manuf","Enrgy","Chems","BusEq","Telcm","Utils","Shops","Hlth","Money","Other"]
    # 文件里行业为总收益还是超额收益：用等权行业均值对 MktRF 与 MktRF+RF 的截距判断
    ew=f[I].mean(axis=1); print("行业均值-市场总收益",(ew-f.MktRF-f.RF).mean()*12,"行业均值-市场超额",(ew-f.MktRF).mean()*12)
    mk=f.MktRF+f.RF; exA=np.log1p(f[I]).sub(np.log1p(mk),axis=0)
    g=d.gs10(); dy=g.diff()
    F4=f[["MktRF","SMB","HML","Mom"]]
    WA,hotA=signals(exA,dy=dy)
    for per,(a,b) in {"A早期 1951-1984":("1951-02","1984-12"),"A后期 1985-2017":("1985-01","2017-03")}.items():
        for k,W in WA.items():
            aa=a
            if k.startswith("V8"):
                if "早期" in per: continue
                aa="1988-03"
            n,gr,to,ac=run(W,f[I],mk,aa,b); out[(per,k)]=stat(n,gr,to,ac,F4); nets[(per,k)]=n
        m=mk.loc[a:b]; out[(per,"市场持有")]=stat(m)
        p=(1+mk).cumprod(); s=(p>p.rolling(10).mean()).shift(1); t=(mk.where(s==True,f.RF)-COST*s.astype(float).diff().abs().fillna(0)).loc[a:b]; out[(per,"市场10月均线")]=stat(t)
        out[(per,"普通动量因子(毛)")]=stat(f.Mom.loc[a:b])
    T,N,D,bad=d.etf(); assert not bad,bad
    spy=T.pop("SPY"); spn=N.pop("SPY"); D.pop("SPY"); ret=np.expm1(T); mb=np.expm1(spy)
    ex=T.sub(spy,axis=0); Nx=N.sub(spn,axis=0); Dx=(T-N).sub(spy-spn,axis=0)
    WB,hotB=signals(ex,dy=dy,Nx=Nx,Dx=Dx,vol=D)
    mom=roll(ex,12)-ex; r=mom.rank(axis=1,pct=True); wm=(r>.75).astype(float).div((r>.75).sum(axis=1).clip(lower=1),axis=0)-(r<=.25).astype(float).div((r<=.25).sum(axis=1).clip(lower=1),axis=0)
    MOM=(wm.shift(1).fillna(0)*ret.fillna(0)).sum(axis=1); XB=pd.concat([mb,MOM],axis=1)
    a,b="2011-08","2026-12"; per="B ETF 2011-2026"
    for k,W in WB.items():
        n,gr,to,ac=run(W,ret,mb,a,b); out[(per,k)]=stat(n,gr,to,ac,XB); nets[(per,k)]=n
    out[(per,"市场持有")]=stat(mb.loc[a:b]); out[(per,"ETF 动量多空(毛)")]=stat(MOM.loc[a:b])
    O=pd.DataFrame(out).T; O.round(2).to_csv(R+"main.csv"); pd.set_option("display.width",250,"display.max_columns",30,"display.unicode.east_asian_width",True); print(O.round(2).to_string())
    rc={}
    for per in ["A早期 1951-1984","A后期 1985-2017","B ETF 2011-2026"]:
        P=pd.DataFrame({k[1]:v for k,v in nets.items() if k[0]==per}).fillna(0); rc[per]=(P.shape[1],)+reality(P)
    RC=pd.DataFrame(rc,index=["变体数","最大t","整组p值"]).T; RC.to_csv(R+"reality_check.csv"); print(RC.round(3))
    # 敏感性（只报告）
    S=[]
    for form in (12,24,36):
        for wk in (1,3,6):
            for nm,(E,Rt,M,(a1,b1)) in {"A早期":(exA,f[I],mk,("1952-02","1984-12")),"A后期":(exA,f[I],mk,("1985-01","2017-03")),"B":(ex,ret,mb,("2012-08","2026-12"))}.items():
                W,_=signals(E,form,wk)
                for v in ("V3 热门且转弱才空","V4 先骑后空"):
                    n=run(W[v],Rt,M,a1,b1)[0]; S.append((nm,v[:2],form,wk,n.mean()*1200,nw(n)[1]))
    S=pd.DataFrame(S,columns=["组","策略","形成期","转弱窗","年化均值%","t"]); S.round(2).to_csv(R+"sensitivity.csv",index=False); print(S.pivot_table(index=["组","策略","形成期"],columns="转弱窗",values="年化均值%").round(1))
    L=[]
    for k,W in WB.items():
        L.append((k,)+tuple(run(W,ret,mb,a,b,**kw)[0].mean()*1200 for kw in ({}, {"lag":2},{"borrow":.05},{"cost":.0025})))
    L=pd.DataFrame(L,columns=["策略","基准","晚一个月","借券5%","单边0.25%"]); L.round(2).to_csv(R+"stress_B.csv",index=False); print(L.round(1).to_string())
    pd.DataFrame({k[1]:v for k,v in nets.items() if k[0].startswith("B")}).to_csv(R+"nets_B.csv")
