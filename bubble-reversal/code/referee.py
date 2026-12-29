"""审稿式补充检验，见 PROTOCOL.md 修订四。用法：python3 referee.py"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import exit_only as e, pilot as p
A,B="2011-08","2026-12"; FOR="GDX COPX URA LIT TAN ICLN KWEB SIL REMX SLX".split(); O=[]; V={}
def block(q,n=2000,L=6,seed=9):
    """q: m,F,y。按日历月移动整块自助，返回差的 95% 区间。"""
    ms=pd.period_range(q.m.min(),q.m.max(),freq="M"); a=q.assign(k=[(m-ms[0]).n for m in q.m]).groupby(["k","F"]).y.agg(["sum","count"]).unstack("F").reindex(range(len(ms))).fillna(0)
    s0,s1,c0,c1=(a[(x,f)].values for x in ("sum","count") for f in (0,1)); T=len(ms); rng=np.random.default_rng(seed); r=[]
    for _ in range(n):
        ix=(rng.integers(0,T,T//L+1)[:,None]+np.arange(L)).ravel()[:T]%T
        if c0[ix].sum()>0 and c1[ix].sum()>0: r.append(s1[ix].sum()/c1[ix].sum()-s0[ix].sum()/c0[ix].sum())
    return np.quantile(r,[.025,.975])*100
def panel(win,F,T,lm,h):
    fw=(p.roll(T,h).shift(-h)).apply(np.expm1).sub(np.expm1(p.roll(lm,h).shift(-h)),axis=0).where(win); q=fw.stack().dropna().rename("y").reset_index(); q.columns=["m","c","y"]; q["F"]=[int(F.at[m,c]) for m,c in zip(q.m,q.c)]; return q
rf=e.tbill()
for g in ("B","C","BC"):
    T,ret,mb,F,own,rel,ma,P=e.load(g); win=e.window(own,rel,1.); lm=np.log1p(mb)
    for h in (1,3,6,12):
        q=panel(win,F,T,lm,h); d=(q.y[q.F==1].mean()-q.y[q.F==0].mean())*100; O.append(("期限",g,f"{h} 个月",int(q.F.sum()),int((q.F==0).sum()),q.y[q.F==1].mean()*100,q.y[q.F==0].mean()*100,d,*block(q)))
    q=panel(win,F,T,lm,1)
    if g=="BC":
        for l,z in (("海外成分为主",q[q.c.isin(FOR)]),("其余",q[~q.c.isin(FOR)])): O.append(("分类",g,l,int(z.F.sum()),int((z.F==0).sum()),z.y[z.F==1].mean()*100,z.y[z.F==0].mean()*100,(z.y[z.F==1].mean()-z.y[z.F==0].mean())*100,*block(z)))
    W=-(win&F).astype(float); V[g]=p.run(W,ret,mb,A,B,borrow=.05)[0]
    w,Z=e.rules(own,rel,F,ma,1.); st=w.any(axis=1).idxmax()+1; cg=lambda r:((1+r).prod()**(12/len(r))-1)*100
    x={k:e.port(w,Z[k],ret,rf,st)[0].loc[:"2026-11"] for k in ("X0 一直持有","X1 只退出")}; print(g,"去掉 2026-12：V9 借5%% %.2f  X0 %.2f  X1 %.2f"%(cg(V[g].loc[:"2026-11"]),cg(x["X0 一直持有"]),cg(x["X1 只退出"])))
    if g=="C":
        k=W.abs().sum(axis=1); u=W.div(k.where(k>0),axis=0).fillna(0).shift(1).fillna(0); c=(u*ret.fillna(0)).add(u.abs().mul(mb,axis=0)).loc[A:B]
        s=(c.sum()*100).round(1); s=s[s!=0].sort_values(ascending=False); print("C 组逐只贡献（毛，累计百分点）",s.to_dict()); yc=(c.sum(axis=1).groupby(c.index.year).sum()*100).round(1); print("逐年毛贡献",yc[yc!=0].to_dict()); s.to_csv(p.R+"contrib_C.csv")
a,b=V["B"],V["C"]; both=(a!=0)&(b!=0); print("B 与 C 的 V9 月收益相关 全部 %.2f 同时持仓 %.2f（%d 个月）"%(a.corr(b),a[both].corr(b[both]),both.sum()),"持仓月 B %d C %d"%((a!=0).sum(),(b!=0).sum()))
O=pd.DataFrame(O,columns=["检验","组","项","n亮","n不亮","亮灯后%","不亮灯后%","差","低","高"]); print(O.round(2).to_string()); O.round(3).to_csv(p.R+"referee.csv",index=False)
