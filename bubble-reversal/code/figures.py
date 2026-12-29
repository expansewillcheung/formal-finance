"""论文与说明页的图。"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from data import ROOT
W="/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
if os.path.exists(W): fm.fontManager.addfont(W)
INK,MUT,GRID="#191919","#666666","#e6e6e6"; BLUE,ORG,AQUA,GREY="#257de0","#f47230","#00b894","#9a9a9a"
plt.rcParams.update({"font.family":"WenQuanYi Zen Hei","axes.unicode_minus":False,"font.size":11,"font.weight":500,"text.color":INK,"axes.labelcolor":MUT,"xtick.color":MUT,"ytick.color":MUT,"axes.edgecolor":GRID,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":GRID,"grid.linewidth":.8,"axes.axisbelow":True,"legend.frameon":False,"savefig.dpi":180})
R,F=f"{ROOT}/results/",f"{ROOT}/figures/"; os.makedirs(F,exist_ok=True); save=lambda n:(plt.savefig(F+n+".png",bbox_inches="tight",facecolor="white"),plt.close())
def fig1():
    M=pd.read_csv(R+"main.csv",index_col=[0,1]).loc["B ETF 2011-2026","年化净收益"]; H=pd.read_csv(R+"holdout.csv",index_col=0)
    nm={"V1 直接做空热门":"V1 直接做空热门","V2 一直骑乘":"V2 一直拿着热门","V3 热门且转弱才空":"V3 热门且转弱才空","V4 先骑后空":"V4 先拿后空","V5 好消息失效才空":"V5 热门且好消息失效才空","V6 先骑后空(消息)":"V6 先拿后空，用好消息失效切换","V7 V5+关注度高":"V7 V5 再加成交放大","V5r 原定义":"V5r V5 的未去均值版","V6r 原定义":"V6r V6 的未去均值版","V8 V3+扣利率":"V8 V3 改用扣利率后的涨幅"}
    v=[(nm[k],M[k],GREY) for k in nm]; v=sorted(v,key=lambda x:x[1])
    v+=[("V9 事后追加：两年翻倍且好消息失效才空，原 20 只",float(H.loc["V9年化(借1%)","B"]),ORG),("V9 同一规则，留出的 12 只",float(H.loc["V9年化(借1%)","C"]),BLUE)]
    fig,a=plt.subplots(figsize=(8.6,4.6)); y=np.arange(len(v)); y[-2:]+=1
    for i,(l,x,c) in zip(y,v): a.barh(i,x,color=c,height=.62); a.text(x+(.15 if x>=0 else -.15),i,f"{x:.1f}%",va="center",ha="left" if x>=0 else "right",fontsize=10)
    a.set_yticks(y,[q[0] for q in v]); a.axvline(0,color=INK,lw=1); a.set_xlim(-7.4,8.4); a.grid(axis="y",visible=False); a.set_xlabel("扣成本后年化收益（%），借券费每年 1%"); a.tick_params(axis="y",length=0,labelcolor=INK); save("fig1_rules")
def fig2():
    import exit_only as e, pilot as p
    rf=e.tbill(); fig,ax=plt.subplots(1,2,figsize=(10,3.9))
    for a,g,t in ((ax[0],"B","原 20 只，2014-06 起"),(ax[1],"C","留出的 12 只，2018-01 起")):
        T,ret,mb,F_,own,rel,ma,P=e.load(g); w,Z=e.rules(own,rel,F_,ma,1.); st=w.any(axis=1).idxmax()+1; L=[]
        for k,c,l in (("X0 一直持有",ORG,"一直持有"),("X3 均线退出",AQUA,"均线退出"),("X1 只退出",BLUE,"只退出")): L.append((e.port(w,Z[k],ret,rf,st)[0],c,l,2))
        L.append((mb.loc[st:"2026-12"],GREY,"SPY",1.6))
        for n,c,l,lw in L: q=pd.concat([pd.Series([1.],[n.index[0]-1]),(1+n).cumprod()]); a.plot(q.index.to_timestamp(how="end"),q.values,color=c,lw=lw,label=l)
        a.set_yscale("log"); ti=[.5,1,2,4] if g=="B" else [.5,1,2,3]; a.set_yticks(ti,[str(x) for x in ti]); a.minorticks_off(); a.set_title(t,fontsize=11.5,color=INK,loc="left")
    ax[0].set_ylabel("1 元变成多少（对数刻度）"); ax[0].legend(loc="upper left",fontsize=10); fig.tight_layout(); save("fig2_exit")
def fig3():
    fig,ax=plt.subplots(2,2,figsize=(9.6,5.2),sharey=True)
    for i,(k,tn,rk,pk) in enumerate((("V9","对冲做空：年均净收益（%）","V9 借5% 年均%","V9 安慰剂p"),("X1","只退出：比一直持有每年多（百分点）","X1减X0","X1 安慰剂p"))):
        for j,(g,gn) in enumerate((("B","原 20 只"),("C","留出的 12 只"))):
            a=ax[i,j]; d=pd.read_csv(R+f"placebo_{g}.csv")[k]; s=pd.read_csv(R+f"diagnose_{g}.csv",index_col=0).iloc[:,0]; r=float(s[rk]); a.hist(d,bins=32,weights=np.full(len(d),100/len(d)),color="#c9c9c9",edgecolor="white",lw=.6); a.axvline(r,color=BLUE,lw=2.2); top=17; a.set_ylim(0,top)
            a.text(r,top*.97,f" 真实 {r:.1f}\n p = {float(s[pk]):.2f}",va="top",ha="left",fontsize=10); a.set_title(f"{tn}，{gn}",fontsize=10.5,color=INK,loc="left"); a.grid(axis="x",visible=False); lo,hi=min(d.min(),r),max(d.max(),r); a.set_xlim(lo-.5,hi+(hi-lo)*.22)
    for a in ax[:,0]: a.set_ylabel("占随机结果的 %")
    fig.tight_layout(); save("fig3_placebo")
def fig4():
    Q=pd.read_csv(R+"earn_R2.csv"); S=pd.read_csv(R+"referee2.csv").set_index(["检验","项"]); N=pd.read_csv(R+"earn_nets.csv",index_col=0); N.index=pd.PeriodIndex(N.index,freq="M")
    q=lambda w:Q[(Q.定义=="双超")&(Q.口径=="主")&(Q.对照=="超预期且涨")&(Q.月==6)&(Q.窗口==w)].iloc[0]; s1=lambda k:S.loc[("S1",k)]
    rows=[("个股，窗口内",*q("内")[["差","下","上"]]),("个股，窗口外",*q("外")[["差","下","上"]]),("行业 ETF，窗口内",*s1("窗口内 6 个月")[["值","下","上"]]),("行业 ETF，全部月份",*s1("全部月份 6 个月")[["值","下","上"]])]
    fig,(a,b)=plt.subplots(1,2,figsize=(10,3.8),gridspec_kw=dict(width_ratios=[1.05,1])); y=np.arange(4)[::-1]
    for i,(l,d,lo,hi) in zip(y,rows): a.plot([lo,hi],[i,i],color=BLUE,lw=2,solid_capstyle="round"); a.plot(d,i,"o",color=BLUE,ms=8,mec="white",mew=1.5); a.text(d,i+.17,f"{d:+.1f}".replace("-","−"),ha="center",fontsize=10,zorder=5,bbox=dict(fc="white",ec="none",pad=.8))
    a.axvline(0,color=INK,lw=1,zorder=1); a.set_yticks(y,[r[0] for r in rows]); a.set_ylim(-.6,3.6); a.set_xlim(-9,17); a.grid(axis="y",visible=False); a.tick_params(axis="y",length=0,labelcolor=INK)
    a.set_xlabel("好消息失灵后 6 个月的超额收益，减去好消息照常推涨后（百分点）",fontsize=9.5); a.set_title("猜想要求在 0 的左边，实际没有",fontsize=11.5,color=INK,loc="left")
    for k,c,l in (("E1 持有",ORG,"一直持有"),("SPY",GREY,"SPY"),("E2 失灵即退",BLUE,"失灵就退出")): z=pd.concat([pd.Series([1.],[N.index[0]-1]),(1+N[k]).cumprod()]); b.plot(z.index.to_timestamp(how="end"),z.values,color=c,lw=2 if k!="SPY" else 1.6,label=l); b.annotate(l,(z.index[-1].to_timestamp(how="end"),z.iloc[-1]),xytext=(5,0),textcoords="offset points",va="center",fontsize=10)
    b.set_ylabel("1 元变成多少"); b.set_xlim(right=pd.Timestamp("2028-04-01")); b.set_xticks([pd.Timestamp(f"{q}-01-01") for q in range(2021,2028)],[str(q) for q in range(2021,2028)]); b.set_title("80 家公司，2020-08 至 2026-11，扣成本后",fontsize=11.5,color=INK,loc="left"); fig.tight_layout(); save("fig4_earnings")
if __name__=="__main__": fig1(); fig2(); fig3(); fig4()
