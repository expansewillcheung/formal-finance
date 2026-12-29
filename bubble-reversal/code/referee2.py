"""PROTOCOL.md 修订六：S1–S7。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import data as D, pilot as p, exit_only as x, earnings_test as t
import statsmodels.formula.api as smf
O=[]
def rec(k,item,d,lo=np.nan,hi=np.nan,na=np.nan,nb=np.nan): O.append(dict(检验=k,项=item,值=d,下=lo,上=hi,n甲=na,n乙=nb))
if __name__=="__main__":
    ev,L=t.load(); T=D.etf()[0]; spy=T.SPY; win=t.windows(L,spy); ev=t.forward(ev,L,spy); ev["inw"]=[bool(win.shift(1).fillna(False).at[m,s]) for m,s in zip(ev.m,ev.sym)]; ev["good"]=t.KIND["双超"](ev)
    g=ev[ev.good==1].sort_values("td").copy()
    # S1
    _,_,_,F,own,rel,_,_=x.load("B"); ew=x.window(own,rel,1.); X=T.sub(spy,axis=0).loc[:"2026-11"]; R=[]
    for ind,c in dict(半导体="SMH",黄金="GDX",石油="XOP",金属="XME",生物科技="XBI").items():
        z=g[g.ind==ind]
        for m in pd.period_range("2020-09","2026-10",freq="M"):
            now=z[(z.m>m-3)&(z.m<=m)].r1; bef=z[z.m<=m-3].r1
            if len(now)>=3 and len(bef)>=10: R.append(dict(ind=ind,sym=c,m=m,fail=now.mean()<bef.mean(),inw=bool(ew.at[m,c]),**{f"f{h}":X[c].loc[m+1:m+h].sum() if m+h<=t.LAST else np.nan for h in (1,3,6)}))
    R=pd.DataFrame(R); print("S1 行业月",len(R),"失灵",R.fail.sum(),"窗口内",R.inw.sum(),"窗口内失灵",(R.inw&R.fail).sum())
    for lab,q in (("窗口内",R[R.inw]),("全部月份",R)):
        for h in (1,3,6): d,lo,hi,a,b=t.blockdiff(q[q.fail],q[~q.fail],f"f{h}"); rec("S1",f"{lab} {h} 个月",d*100,lo*100,hi*100,a,b)
    # S2
    g["prev"]=g.groupby("sym").r1.transform(lambda s:s.shift().expanding(min_periods=4).mean())
    w=g[g.inw]
    for lab,a,b in (("反应<-3%",w[w.r1<-.03],w[w.r1>=-.03]),("低于自身此前均值",w[w.prev.notna()&(w.r1<w.prev)],w[w.prev.notna()&(w.r1>=w.prev)])):
        d,lo,hi,na,nb=t.blockdiff(a,b,"f6"); rec("S2",lab,d*100,lo*100,hi*100,na,nb)
    # S3
    z=w.dropna(subset=["f6"]).assign(y=lambda d:d.f6*100,fail=lambda d:(d.r1<0).astype(int),yr=lambda d:d.td.dt.year)
    cl=np.c_[z.sym.astype("category").cat.codes,z.m.astype(str).astype("category").cat.codes]
    for lab,f in (("无固定效应","y~fail"),("行业×年份固定效应","y~fail+C(ind):C(yr)")):
        m=smf.ols(f,z).fit(cov_type="cluster",cov_kwds={"groups":cl}); rec("S3",lab,m.params["fail"],m.params["fail"]-1.96*m.bse["fail"],m.params["fail"]+1.96*m.bse["fail"],int(z.fail.sum()),int((1-z.fail).sum()))
    # S4 S5
    a,b=w[w.r1<0],w[w.r1>=0]; d,lo,hi,na,nb=t.blockdiff(a,b,"f6"); se=(hi-lo)/3.92*100; rec("S4","80%把握的最小差别",2.8*se)
    A=a.f6.dropna(); tgt=b.f6.mean()-.05; k=0
    while (A.sum()+k*np.log(.5))/(len(A)+k)>tgt: k+=1
    rec("S5","需漏掉的事件数",k,na=len(A))
    # S6
    ret=np.expm1(L); rf=x.tbill(); x.END="2026-11"; st0=pd.Period("2020-08","M")
    def gap(c):
        W=win[c]; S=t.state(ev[ev.sym.isin(c)],W); Z=W&False; return (x.port(W,S,ret[c],rf,st0)[0]-x.port(W,Z,ret[c],rf,st0)[0])
    allc=list(win.columns); e=gap(allc); rec("S6","E2减E1 全部",e.mean()*1200,na=p.nw(e)[1]); e=gap([c for c in allc if c!="NVDA"]); rec("S6","E2减E1 去掉NVDA",e.mean()*1200,na=p.nw(e)[1])
    e=gap(allc); rec("S6","E2减E1 2025-06以前",e.loc[:"2025-06"].mean()*1200,na=p.nw(e.loc[:"2025-06"])[1]); rec("S6","E2减E1 2025-07以后",e.loc["2025-07":].mean()*1200,na=p.nw(e.loc["2025-07":])[1])
    v={c:gap([k for k in allc if k!=c]).mean()*1200 for c in allc if win[c].any()}; rec("S6","逐只剔除 最低",min(v.values())); rec("S6","逐只剔除 最高",max(v.values())); print("最低最高",min(v,key=v.get),max(v,key=v.get))
    for ind,q in w.groupby("ind"):
        if len(q)>=40: d,lo,hi,na,nb=t.blockdiff(q[q.r1<0],q[q.r1>=0],"f6"); rec("S6","R2 "+ind,d*100,lo*100,hi*100,na,nb)
    # S7
    bad=ev[(ev.good==-1)&(ev.r1<0)]
    def did(B,G,h="f6"): return ((B[B.inw][h].mean()-B[~B.inw][h].mean())-(G[G.inw][h].mean()-G[~G.inw][h].mean()))*100
    ms=pd.period_range(ev.m.min(),ev.m.max(),freq="M"); n=len(ms); ix={m:i for i,m in enumerate(ms)}; rng=np.random.default_rng(5); J=((rng.integers(0,n,(2000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(2000,-1)[:,:n]
    def cell(q):
        q=q.dropna(subset=["f6"]); S=np.zeros(n); N=np.zeros(n); i=[ix[m] for m in q.m]; np.add.at(S,i,q.f6.values); np.add.at(N,i,1); return S[J].sum(1)/N[J].sum(1)
    with np.errstate(all="ignore"): bs=((cell(bad[bad.inw])-cell(bad[~bad.inw]))-(cell(g[g.inw])-cell(g[~g.inw])))*100
    rec("S7","坏消息内外差减好消息内外差 6个月",did(bad,g),*np.nanquantile(bs,[.025,.975]))
    vy={y:did(bad[bad.td.dt.year!=y],g[g.td.dt.year!=y]) for y in range(2020,2027)}; vi={i:did(bad[bad.ind!=i],g[g.ind!=i]) for i in ev.ind.unique()}
    rec("S7","逐年剔除 最弱",max(vy.values())); rec("S7","逐行业剔除 最弱",max(vi.values())); print("逐年",{k:round(v,1) for k,v in vy.items()},"逐行业",{k:round(v,1) for k,v in vi.items()})
    O=pd.DataFrame(O); print(O.round(2).to_string()); O.round(4).to_csv(p.R+"referee2.csv",index=False)
