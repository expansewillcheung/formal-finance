"""留出组之后的诊断：赚的是信号，还是“反正都在空仓/做空”？ 用法：python3 diagnose.py B|C|BC"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import exit_only as e, pilot as p
A,B="2011-08","2026-12"
def main(g,n_draw=5000):
    T,ret,mb,F,own,rel,ma,P=e.load(g); rf=e.tbill(); win=e.window(own,rel,1.); st=win.any(axis=1).idxmax()+1; w,Z=e.rules(own,rel,F,ma,1.)
    v9=lambda G,b=.05: p.run(-(win&G).astype(float),ret,mb,A,B,borrow=b)[0]
    base=e.port(win,Z["X0 一直持有"],ret,rf,st)[0]; x1=lambda G: (e.port(win,e.lit(win,G),ret,rf,st)[0]-base).mean()*1200
    r=v9(F); al=p.run(-win.astype(float),ret,mb,A,B,borrow=.05)[0]; o=dict(组=g)
    o["V9 借5% 年均%"]=r.mean()*1200; o["t"]=p.nw(r)[1]; o["一直空 借5% 年均%"]=al.mean()*1200; o["一直空 t"]=p.nw(al)[1]
    o["去掉最好3月"]=r.sort_values()[:-3].mean()*1200
    ex=T.sub(np.log1p(mb),axis=0); mom=p.roll(ex,12)-ex; k=mom.rank(axis=1,pct=True); hi,lo=k>.75,k<=.25
    wm=hi.astype(float).div(hi.sum(axis=1).clip(lower=1),axis=0)-lo.astype(float).div(lo.sum(axis=1).clip(lower=1),axis=0)
    M=(wm.shift(1).fillna(0)*ret.fillna(0)).sum(axis=1); X=pd.concat([mb,M],axis=1); a,t=p.nw(r,X.loc[r.index]); o["alpha年化%"]=a*1200; o["alpha t"]=t
    lo_=[v9(F.assign(**{x:False})).mean()*1200 for x in F]; o["逐只剔除 最低"]=min(lo_); o["逐只剔除 最高"]=max(lo_)
    rng=np.random.default_rng(17); ok=T.rolling(24,min_periods=24).count()>=24; I={c:np.where(ok[c].values)[0] for c in F}; a9,a1=[],[]
    for _ in range(n_draw):
        G=np.zeros(F.shape,bool)
        for j,c in enumerate(F): i=I[c]; G[i,j]=np.roll(F.values[i,j],rng.integers(1,len(i)))
        G=pd.DataFrame(G,index=F.index,columns=F.columns); a9.append(v9(G).mean()*1200); a1.append(x1(G))
    a9,a1=np.array(a9),np.array(a1); s=x1(F)
    o["V9 随机均值"]=a9.mean(); o["V9 安慰剂p"]=((a9>=o["V9 借5% 年均%"]).sum()+1)/(n_draw+1); o["X1减X0"]=s; o["X1 随机均值"]=a1.mean(); o["X1 安慰剂p"]=((a1>=s).sum()+1)/(n_draw+1)
    pd.DataFrame({"V9":a9,"X1":a1}).round(4).to_csv(p.R+f"placebo_{g}.csv",index=False)
    pd.Series(o).to_csv(p.R+f"diagnose_{g}.csv"); print(pd.Series({k:round(v,3) if not isinstance(v,str) else v for k,v in o.items()}).to_string()); print("逐年%",(r.groupby(r.index.year).sum()*100).round(1).to_dict())
def by_event(g):
    """逐次触发：持有满窗口 与 首次失效退出 的累计收益（未扣成本）。"""
    import events_product as ep
    T,ret,mb,F,own,rel,ma,P=e.load(g); rf1=(e.tbill().shift(1)/1200).reindex(ret.index); L=[]
    for _,v in ep.events(ret,mb).iterrows():
        t0=pd.Period(v.触发月,"M"); ix=ret.index[ret.index>t0][:24]; r=ret.loc[ix,v.标的]; f=F.loc[t0:ix[-1],v.标的]
        q=r.where(r.index<=f.idxmax(),rf1.loc[ix]) if f.any() else r
        L.append((v.标的,v.触发月,(f.idxmax()-t0).n if f.any() else np.nan,((1+r).prod()-1)*100,((1+q).prod()-1)*100,v.大跌,v.完整))
    L=pd.DataFrame(L,columns=["标的","触发月","首次失效隔月","持有%","退出%","大跌","完整"]); L["差"]=L["退出%"]-L["持有%"]; L.round(2).to_csv(p.R+f"exit_events_{g}.csv",index=False); K=L[L.完整]
    print("满 24 个月的触发",len(K),"退出更好",(K.差>0).sum(),"均值 持有 %.1f 退出 %.1f"%(K["持有%"].mean(),K["退出%"].mean()),"大跌组差 %.1f 未大跌组差 %.1f"%(K[K.大跌].差.mean(),K[~K.大跌].差.mean()))
main(sys.argv[1]); by_event(sys.argv[1])
