"""真实财报检验 R1–R4。规则见 PROTOCOL.md 修订五与两处补充。原始行情不公开，见 data/README.md。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import data as D, pilot as p, exit_only as x, earnings_data as e
import statsmodels.formula.api as smf
def spy_daily():
    r={}
    for ln in open(e.H+"/spy_daily.txt"):
        y,*v=ln.split()
        for t in v: k,z=t.split("="); r[pd.Timestamp(f"{y}-{k[:2]}-{k[2:]}")]=int(z)/1000
    return pd.Series(r).sort_index()
def load():
    ev=e.events(); spd=spy_daily(); P={}; M={}
    end=pd.Period("2026-12","M")
    for ln in open(e.H+"/prices_raw.txt"):
        s,rest=ln.split(None,1); a,b=rest.split("|")
        P[s]=[[int(z)/1000 for z in t.split("/")] for t in a.split()]
        v=[int(z)/1000 for z in b.split()][1:]           # 首个 0 是脚本占位
        M[s]=pd.Series(v,index=pd.period_range(end=end,periods=len(v),freq="M")).iloc[1:]   # 去掉首个不完整月
    L=pd.DataFrame(M)
    ev["k"]=ev.groupby("sym").cumcount()
    ev[["gap","intra","nxt"]]=[P[s][k] for s,k in zip(ev.sym,ev.k)]
    td=spd.index; i=td.searchsorted(ev.date); ev["offday"]=~ev.date.isin(td); ev["unk"]|=ev.offday
    ev["td"]=td[i]; ev["r1"]=ev.gap+ev.intra-spd.values[i]
    ev["r2"]=ev.r1+ev.nxt-np.r_[spd.values,np.nan][i+1]
    ev[["r1","r2"]]=ev[["r1","r2"]].round(6)      # 数据精度 0.1%，先去掉浮点误差，0 不算下跌
    ev["m"]=ev.td.dt.to_period("M")
    return ev,L
def windows(L,spy,th=1.):
    own=np.expm1(L.rolling(24,min_periods=24).sum()); b=np.expm1(spy.reindex(L.index).rolling(24,min_periods=24).sum())
    return x.window(own,own.sub(b,axis=0),th)
KIND={"双超":lambda d:np.where((d.eps=="+")&(d.rev>0),1,np.where((d.eps=="-")&(d.rev<0),-1,0)),
      "营收":lambda d:np.sign(d.rev),"每股收益":lambda d:d.eps.map({"+":1,"-":-1,"=":0}).values}
H=(1,3,6,12); LAST=pd.Period("2026-11","M")
def forward(ev,L,spy):
    X=L.sub(spy.reindex(L.index),axis=0); X=X.loc[:LAST]
    for h in H:
        f=X[::-1].rolling(h,min_periods=h).sum()[::-1].shift(-1)
        ev[f"f{h}"]=[f.at[m,s] if m in f.index else np.nan for m,s in zip(ev.m,ev.sym)]
    return ev
def blockdiff(a,b,col,B=2000,seed=5,block=6):
    """两组均值差；按公布月整块（6 个月）循环自助。"""
    a,b=a.dropna(subset=[col]),b.dropna(subset=[col])
    ms=pd.period_range(min(a.m.min(),b.m.min()),max(a.m.max(),b.m.max()),freq="M"); n=len(ms); ix={m:i for i,m in enumerate(ms)}
    def agg(d): 
        S=np.zeros(n); N=np.zeros(n); np.add.at(S,[ix[m] for m in d.m],d[col].values); np.add.at(N,[ix[m] for m in d.m],1); return S,N
    Sa,Na=agg(a); Sb,Nb=agg(b); rng=np.random.default_rng(seed); st=rng.integers(0,n,(B,int(np.ceil(n/block))))
    J=((st[:,:,None]+np.arange(block))%n).reshape(B,-1)[:,:n]
    with np.errstate(all="ignore"): v=Sa[J].sum(1)/Na[J].sum(1)-Sb[J].sum(1)/Nb[J].sum(1)
    d=a[col].mean()-b[col].mean(); lo,hi=np.nanquantile(v,[.025,.975]); return d,lo,hi,len(a),len(b)
def groups(d,rc="r1"): return {"超预期但跌":d[(d.good==1)&(d[rc]<0)],"超预期且涨":d[(d.good==1)&(d[rc]>=0)],"不及预期且跌":d[(d.good==-1)&(d[rc]<0)]}
def state(ev,win,rc="r1",bad=False):
    """失灵状态：当月失灵→真，当月超预期且涨→假；进入窗口时清零。bad=True 时触发换成“不及预期且跌”（E4、E5，事后追加）。"""
    S=pd.DataFrame(0,index=win.index,columns=win.columns)
    for _,q in ev.iterrows():
        if q.m not in S.index: continue
        if q.good==1 and q[rc]>=0: S.at[q.m,q.sym]=1
        elif q[rc]<0 and q.good==(-1 if bad else 1): S.at[q.m,q.sym]=-1
    out=np.zeros(S.shape,bool); w=win.values; s=S.values; cur=np.zeros(S.shape[1],bool)
    for t in range(len(S)):
        cur=np.where(s[t]==-1,True,np.where(s[t]==1,False,cur))&w[t]; out[t]=cur
    return pd.DataFrame(out,index=S.index,columns=S.columns)
def main():
    pd.set_option("display.width",220,"display.max_columns",40,"display.unicode.east_asian_width",True)
    ev,L=load(); T=D.etf()[0]; spy=T.SPY; win=windows(L,spy); ev=forward(ev,L,spy)
    ev["inw"]=[bool(win.shift(1).fillna(False).at[m,s]) for m,s in zip(ev.m,ev.sym)]
    ev["good"]=KIND["双超"](ev)
    print("财报",len(ev),"双超",(ev.good==1).sum(),"双不及",(ev.good==-1).sum(),"时点不明",ev.unk.sum(),"| 窗口内",ev.inw.sum(),"其中双超",((ev.good==1)&ev.inw).sum())
    print(ev.groupby("ind").agg(财报=("sym","size"),公司=("sym","nunique"),双超比例=("good",lambda v:(v==1).mean()),窗口内=("inw","sum")).round(2).to_string())
    print("平均反应(%)",{k:round(ev[ev.good==v].r1.mean()*100,2) for k,v in (("双超",1),("不清",0),("双不及",-1))})
    out=[]
    # R1
    for kd in KIND:
        for lab,flt,rc in (("主",slice(None),"r1"),("剔除时点不明",~ev.unk,"r1"),("两天反应",slice(None),"r2")):
            z=ev.assign(good=KIND[kd](ev)).loc[flt]; z=z[z.good==1].dropna(subset=[rc]).assign(y=lambda d:d[rc]*100,w=lambda d:d.inw.astype(int),c=lambda d:d.m.astype(str))
            m=smf.ols("y~w+C(sym)",z).fit(cov_type="cluster",cov_kwds={"groups":z.c.astype("category").cat.codes})
            out.append(dict(检验="R1",定义=kd,口径=lab,窗口内均值=z[z.w==1].y.mean(),窗口外均值=z[z.w==0].y.mean(),差=m.params["w"],t=m.tvalues["w"],n内=int(z.w.sum()),n外=int((1-z.w).sum()),失灵率内=(z[z.w==1].y<0).mean()*100,失灵率外=(z[z.w==0].y<0).mean()*100))
    R1=pd.DataFrame(out); print("\nR1 超预期后的超额反应（%）\n",R1.round(2).to_string()); R1.round(4).to_csv(p.R+"earn_R1.csv",index=False)
    # R2
    out=[]
    for kd in KIND:
        for lab,flt,rc in (("主",slice(None),"r1"),("剔除时点不明",~ev.unk,"r1"),("两天反应",slice(None),"r2")):
            z=ev.assign(good=KIND[kd](ev)).loc[flt]
            for w in (True,False):
                g=groups(z[z.inw==w],rc)
                for ref in ("超预期且涨","不及预期且跌"):
                    for h in H:
                        d,lo,hi,na,nb=blockdiff(g["超预期但跌"],g[ref],f"f{h}")
                        out.append(dict(定义=kd,口径=lab,窗口="内" if w else "外",对照=ref,月=h,失灵后=g["超预期但跌"][f"f{h}"].mean()*100,对照后=g[ref][f"f{h}"].mean()*100,差=d*100,下=lo*100,上=hi*100,n失灵=na,n对照=nb))
    R2=pd.DataFrame(out); R2.round(4).to_csv(p.R+"earn_R2.csv",index=False)
    print("\nR2 主定义\n",R2[(R2.定义=="双超")&(R2.口径=="主")].round(1).to_string()); print("\nR2 其他定义，6 个月，对照超预期且涨\n",R2[(R2.对照=="超预期且涨")&(R2.月==6)].round(1).to_string())
    # R3
    Te,Ne,De,_=D.etf(); s1,s2=Te.pop("SPY"),Ne.pop("SPY"); N=Ne.sub(s2,axis=0); I=(Te-Ne).sub(s1-s2,axis=0)
    nd=p.roll(N,3)-3*N.rolling(24,min_periods=24).mean(); dd=p.roll(I,3)-3*I.rolling(24,min_periods=24).mean(); F=(nd>0)&(dd<0)
    MAP=dict(半导体="SMH",黄金="GDX",石油="XOP",金属="XME",生物科技="XBI"); g=[]
    for ind,c in MAP.items():
        z=ev[(ev.ind==ind)&(ev.good==1)]
        for m in pd.period_range("2020-09","2026-12",freq="M"):
            now=z[(z.m>m-3)&(z.m<=m)].r1; bef=z[z.m<=m-3].r1
            if len(now) and len(bef)>=10: g.append((ind,m,now.mean()*100-bef.mean()*100,F.at[m,c],nd.at[m,c]*100,dd.at[m,c]*100))
    G=pd.DataFrame(g,columns=["ind","m","G","F","隔夜","日内"]); G.assign(ind=G.ind,**G[["G","隔夜","日内"]].round(4)).to_csv(p.R+"earn_R3.csv",index=False)
    m=smf.ols("G~F+C(ind)",G.assign(F=G.F.astype(int))).fit(cov_type="cluster",cov_kwds={"groups":G.m.astype(str).astype("category").cat.codes})
    print("\nR3 行业月",len(G),"F亮",G.F.sum(),"G均值 亮 %.2f 不亮 %.2f 差(行业固定) %.2f t %.2f"%(G[G.F].G.mean(),G[~G.F].G.mean(),m.params["F"],m.tvalues["F"]),"相关 隔夜 %.2f 日内 %.2f"%(G.G.corr(G.隔夜),G.G.corr(G.日内)))
    pd.DataFrame([dict(行业月=len(G),亮灯月=int(G.F.sum()),G亮=G[G.F].G.mean(),G不亮=G[~G.F].G.mean(),差=m.params["F"],t=m.tvalues["F"],相关_隔夜=G.G.corr(G.隔夜),相关_日内=G.G.corr(G.日内))]).round(4).to_csv(p.R+"earn_R3_summary.csv",index=False)
    print(G.groupby(["ind","F"]).G.agg(["size","mean"]).round(2).unstack().to_string())
    # R4
    ret=np.expm1(L); mb=np.expm1(spy.reindex(L.index)); rf=x.tbill(); rf1=(rf.shift(1)/1200).reindex(L.index); st0=pd.Period("2020-08","M"); S=state(ev,win); S2=state(ev,win,bad=True); Z=pd.DataFrame(False,index=win.index,columns=win.columns); x.END="2026-11"
    out=[]; nets={}
    for nm,off in (("E1 持有",Z),("E2 失灵即退",S),("E4 坏消息即退(事后)",S2)):
        n,ex,to=x.port(win,off,ret,rf,st0); nets[nm]=n; r=x.st(n,rf1); d=n-nets["E1 持有"]
        r.update(仓位=ex.mean()*100,年换手=to.mean()*12,减E1年化=d.mean()*1200,t=p.nw(d)[1] if nm[:2]!="E1" else np.nan); out.append(dict(规则=nm,**r))
    b=mb.loc[st0:"2026-11"]; nets["SPY"]=b; out.append(dict(规则="SPY",**x.st(b,rf1)))
    for lab,Q in (("E3 做空失灵",S),("E5 做空坏消息(事后)",S2)):
      for bo in (.01,.05):
        n,gr,to,act=p.run(-(win&Q).astype(float),ret,mb,"2020-08","2026-11",borrow=bo); nets[f"{lab[:2]} {bo:.0%}"]=n; s=p.stat(n,gr,to,act); out.append(dict(规则=f"{lab} 借券{bo:.0%}",年化净收益=n.mean()*1200,夏普=s["夏普"],最大回撤=s["最大回撤"],t=s["均值t值"],仓位=act.mean()*100,年换手=s["年换手"],年化波动=n.std()*12**.5*100))
    O=pd.DataFrame(out); O.round(4).to_csv(p.R+"earn_R4.csv",index=False); pd.DataFrame(nets).to_csv(p.R+"earn_nets.csv"); print("\nR4\n",O.round(2).to_string()); print("窗口内股票数 月均",win.loc[st0:].sum(axis=1).mean().round(1),"失灵中",(win&S).loc[st0:].sum(axis=1).mean().round(1))
    b=ev[(ev.good==-1)&(ev.r1<0)]; print("\n事后：不及预期且跌，窗口内减窗口外"); X=[]
    for h in H: X.append((h,)+tuple(np.array(blockdiff(b[b.inw],b[~b.inw],f"f{h}"))*[100,100,100,1,1]))
    X=pd.DataFrame(X,columns=["月","差","下","上","n内","n外"]); print(X.round(1).to_string()); X.round(3).to_csv(p.R+"earn_posthoc_bad.csv",index=False)
    print("窗口内坏消息涉及公司",b[b.inw].sym.nunique(),"公布月",b[b.inw].m.nunique(),"按年",b[b.inw].groupby(b.td.dt.year).f6.agg(["size","mean"]).round(3).to_dict())
    q=R2[(R2.定义=="双超")&(R2.口径=="主")&(R2.对照=="超预期且涨")&(R2.月==6)].set_index("窗口"); e2=O.set_index("规则").loc["E2 失灵即退"]
    c=(q.at["内","差"]<0 and q.at["内","上"]<0, q.at["内","差"]<q.at["外","差"], e2.t>2); print("\n判定 三项：",c,"→","支持" if all(c) else "不支持")
    ev.drop(columns=["k"]).to_pickle("/tmp/ev.pkl")
if __name__=="__main__": main()
