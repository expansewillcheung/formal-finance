"""V9：看过数据后追加的变体，全部门槛一起报告。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import data as d, pilot as p
T,N,D,_=d.etf(); spy=T.pop("SPY"); spn=N.pop("SPY"); ret=np.expm1(T); mb=np.expm1(spy)
ex=T.sub(spy,axis=0); Nx=N.drop(columns=[]).sub(spn,axis=0); Dx=(T-N).sub(spy-spn,axis=0)
nd=p.roll(Nx,3)-3*Nx.rolling(24,min_periods=24).mean(); dd=p.roll(Dx,3)-3*Dx.rolling(24,min_periods=24).mean(); F=(nd>0)&(dd<0)
own=np.expm1(p.roll(T,24)); rel=own.sub(np.expm1(p.roll(spy,24)),axis=0); o=[]; nets={}
for th in (.5,.75,1.,1.5):
    trig=(own>=th)&(rel>=th); win=trig.astype(float).rolling(24,min_periods=1).max()>0
    for nm,W in (("窗口内一直空",-win.astype(float)),("窗口内失效才空",-(win&F).astype(float)),("窗口内未失效才空",-(win&~F&nd.notna()).astype(float))):
        r=[p.run(W,ret,mb,"2011-08","2026-12",**k)[0] for k in ({},{"lag":2},{"borrow":.05},{"borrow":.10})]
        s=p.stat(*p.run(W,ret,mb,"2011-08","2026-12")); n5=p.stat(r[2])
        o.append((f"{th:.0%}",nm,int(win.any().sum()),s["持仓月占比"],r[0].mean()*1200,s["均值t值"],s["夏普"],s["最大回撤"],r[1].mean()*1200,r[2].mean()*1200,n5["均值t值"],r[3].mean()*1200)); nets[(th,nm)]=r[2]
O=pd.DataFrame(o,columns=["门槛","规则","涉及ETF","持仓月%","年化均值(借券1%)","t","夏普","最大回撤","晚一个月","借券5%","t(5%)","借券10%"]); print(O.round(2).to_string()); O.round(3).to_csv(p.R+"posthoc_V9.csv",index=False)
x=nets[(1.,"窗口内失效才空")]; print("分年",x.groupby(x.index.year).sum().round(3).to_dict()); 
print("去掉最好3个月后的年化",x.sort_values()[:-3].mean()*1200, "最好3个月",x.sort_values()[-3:].round(3).to_dict())
# 整组检验：V1-V8 全部 + V9 四个门槛
P=pd.read_csv(p.R+"nets_B.csv",index_col=0); P.index=pd.PeriodIndex(P.index,freq="M")
for (th,nm) in nets:
    if nm=="窗口内失效才空":
        th_=th; trig=(own>=th)&(rel>=th); win=trig.astype(float).rolling(24,min_periods=1).max()>0
        P[f"V9 {th}"]=p.run(-(win&F).astype(float),ret,mb,"2011-08","2026-12")[0]
print("整组检验 变体数",P.shape[1],p.reality(P))
# 真正“泡沫”期间：最近状态
last=T.index[-1]; w=((own>=1)&(rel>=1)).astype(float).rolling(24,min_periods=1).max()>0
print(last, pd.DataFrame({"24月涨幅":own.loc[last].round(2),"超额":rel.loc[last].round(2),"窗口内":w.loc[last],"隔夜异常":nd.loc[last].round(3),"日内异常":dd.loc[last].round(3),"失效":F.loc[last]})[lambda x:x.窗口内].to_string())
