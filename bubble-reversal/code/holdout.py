"""留出组 C：规则、参数与 B 组完全相同，原样再跑。见 PROTOCOL.md 修订三。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import exit_only as e, pilot as p, events_product as ep
A,B="2011-08","2026-12"
def crash_panel(win,F,P,own,ma):
    R=[]
    for c in P:
        x=P[c].dropna()
        for t in range(len(x)-24):
            m=x.index[t]
            if win.at[m,c]: y=x.iloc[t:t+25]; R.append((c,m,int((y/y.cummax()-1).min()<=-.4),int(F.at[m,c]),own.at[m,c],int(ma.at[m,c])))
    return pd.DataFrame(R,columns=["c","m","Y","F","run","ma"])
def boot(R,key,f,n=2000,seed=5):
    G={k:g for k,g in R.groupby(key)}; ks=list(G); rng=np.random.default_rng(seed); o=[]
    for _ in range(n):
        q=pd.concat([G[ks[i]] for i in rng.integers(0,len(ks),len(ks))]); 
        if 0<q.F.sum()<len(q): o.append(f(q))
    return np.quantile(o,[.025,.975])
if __name__=="__main__":
    pd.set_option("display.width",220,"display.max_columns",30,"display.unicode.east_asian_width",True)
    rf=e.tbill(); rows=[]; ex=[]; EV=[]
    for g in ("B","C","BC"):
        T,ret,mb,F,own,rel,ma,P=e.load(g); rf1=(rf.shift(1)/1200).reindex(ret.index); win=e.window(own,rel,1.)
        ev=ep.events(ret,mb); ev["组"]=g; EV.append(ev); done=ev[ev.完整|ev.大跌]
        W=-(win&F).astype(float); v={}
        for b in (.01,.05): n,gr,to,ac=p.run(W,ret,mb,A,B,borrow=b); v[b]=p.stat(n,gr,to,ac)
        x=ret.sub(mb,axis=0).shift(-1).where(win&own.notna()); q=x.stack().dropna().rename("y").reset_index(); q.columns=["m","c","y"]
        q["F"]=[int(F.at[m,c]) for m,c in zip(q.m,q.c)]; f=lambda z:(z.y[z.F==1].mean()-z.y[z.F==0].mean())*100
        ci=boot(q,"m",f); R=crash_panel(win,F,P,own,ma); fy=lambda z:(z.Y[z.F==1].mean()-z.Y[z.F==0].mean())*100; cy=boot(R,"c",fy)
        rows.append({"组":g,"ETF":ret.shape[1],"触发":len(ev),"可判定":len(done),"大跌":int(done.大跌.sum()),"涉及ETF":ev.标的.nunique(),
            "V9年化(借1%)":v[.01]["年化净收益"],"t(1%)":v[.01]["均值t值"],"V9年化(借5%)":v[.05]["年化净收益"],"t(5%)":v[.05]["均值t值"],"最大回撤(1%)":v[.01]["最大回撤"],
            "失效月次月":q.y[q.F==1].mean()*100,"n1":int(q.F.sum()),"其他月次月":q.y[q.F==0].mean()*100,"n0":int((q.F==0).sum()),"差":f(q),"差低":ci[0],"差高":ci[1],
            "亮后大跌%":R.Y[R.F==1].mean()*100,"不亮大跌%":R.Y[R.F==0].mean()*100,"大跌差":fy(R),"大跌差低":cy[0],"大跌差高":cy[1]})
        w,Z=e.rules(own,rel,F,ma,1.); st=w.any(axis=1).idxmax()+1; base=e.port(w,Z["X0 一直持有"],ret,rf,st)[0]
        for k,off in Z.items():
            n,pos,to=e.port(w,off,ret,rf,st); r=e.st(n,rf1); d0=n-base; r.update(减X0年化=d0.mean()*1200,t=p.nw(d0)[1] if k[:2]!="X0" else np.nan); ex.append(dict(组=g,规则=k,起=str(st),**r))
        r=e.st(mb.loc[st:],rf1); ex.append(dict(组=g,规则="SPY",起=str(st),**r)); ex.append(dict(组=g,规则="国库券",起=str(st),**e.st(rf1.loc[st:],rf1)))
    H=pd.DataFrame(rows).set_index("组").T; print(H.round(2).to_string()); H.round(3).to_csv(p.R+"holdout.csv")
    X=pd.DataFrame(ex); print(X.round(2).to_string()); X.round(3).to_csv(p.R+"holdout_exit.csv",index=False)
    E=pd.concat(EV[:2]); print(E[E.组=="C"].round(2).to_string()); E.round(3).to_csv(p.R+"events_all.csv",index=False)
