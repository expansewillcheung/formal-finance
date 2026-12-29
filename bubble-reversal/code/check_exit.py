"""独立复核：用逐月循环重写 X0、X1、X3，并做前视检查。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import exit_only as e, data as d, pilot as p
T,ret,mb,F,own,rel,ma,P=e.load(); rf=e.tbill(); O=pd.read_csv(p.R+"exit_nets.csv",index_col=0); O.index=pd.PeriodIndex(O.index,freq="M")
last={c:None for c in T}; state={c:False for c in T}; W={}
R={k:[] for k in ("X0","X1","X3")}; prev={k:(None,None) for k in R}
months=list(T.index)
def f_on(c,t):   # 手算信号
    if t<23: return False
    return bool(F[c].iat[t])
trig=(own>=1)&(rel>=1)
for t,m in enumerate(months[:-1]):
    inwin=[]
    for c in T:
        if trig[c].iat[t]: last[c]=t
        on=last[c] is not None and t-last[c]<24
        state[c]=(state[c] or f_on(c,t)) if on else False
        if on: inwin.append(c)
    for k in R:
        off={"X0":lambda c:False,"X1":lambda c:state[c],"X3":lambda c:bool(ma[c].iat[t])}[k]
        w={c:1/len(inwin) for c in inwin if not off(c)}; cash=1-sum(w.values())
        pw,pc=prev[k]; pw=pw or {}; pc=1. if pc is None else pc
        to=sum(abs(w.get(c,0)-pw.get(c,0)) for c in set(w)|set(pw))+abs(cash-pc)
        R[k].append(sum(w[c]*ret[c].iat[t+1] for c in w)+cash*rf[m]/1200-.001*to); prev[k]=(w,cash)
for k in R:
    s=pd.Series(R[k],index=months[1:]).loc[O.index[0]:O.index[-1]]; col=[c for c in O if c.startswith(k)][0]
    print(k,"最大差异",float((s-O[col]).abs().max()),"年化",round(((1+s).prod()**(12/len(s))-1)*100,3))
# 前视：打乱 t0 之后的数据，t0 以前的权重不变
import data
raw=data.etf(); bad=0; n=0; rng=np.random.default_rng(3)
win,Z=e.rules(own,rel,F,ma,1.)
for t0 in ("2017-06","2020-12","2022-06","2024-06"):
    X=[z.copy() for z in raw[:3]]
    for z in X: z.loc[pd.Period(t0,"M")+1:]=rng.normal(0,.1,z.loc[pd.Period(t0,"M")+1:].shape)
    data.etf=lambda X=X:(X[0],X[1],X[2],[])
    T2,r2,m2,F2,o2,re2,ma2,P2=e.load(); w2,Z2=e.rules(o2,re2,F2,ma2,1.)
    for k in Z: n+=1; bad+=not ((win&~Z[k]).loc[:t0]==(w2&~Z2[k]).loc[:t0]).all().all()
data.etf=lambda:raw; print("前视检查 不一致",bad,"/",n)
