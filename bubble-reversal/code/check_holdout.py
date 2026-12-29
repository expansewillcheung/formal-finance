"""独立复核：不用 pilot/exit_only 的函数，从原始文本逐月循环重算 B、C 两组的 V9 与 C 组 X0/X1；并做前视检查。"""
import re, os, math, statistics as S, random
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def rd(fn,k):
    D={}
    for ln in open(f"{ROOT}/data/{fn}"):
        h,b=ln.strip().split("|"); s,m=h.split()[:2]; y,mo=map(int,m.split("-")); i=y*12+mo-1
        for j,q in enumerate(b.split()): v=q.split(","); D.setdefault(s,{})[i+j]=(int(v[0])/1e4,int(v[1])/1e4)
    return D
bill={}
for ln in open(f"{ROOT}/../ust-yield-ml/data/raw/WGS3MO.txt"):
    if ":" in ln:
        y,v=ln.split(":",1)
        for x in v.split(): a,z=x.split("="); bill[int(y)*12+int(a[:2])-1]=float(z) if z not in("NA",".") else None
M0,M1=2011*12+7,2026*12+11
def signals(D,spy):
    sig={}
    for s,x in D.items():
        for t in x:
            w=[t-k for k in range(24)]
            if any(k not in x or k not in spy for k in w): continue
            a=sum(x[k][0] for k in w); b=sum(spy[k][0] for k in w); trig=math.exp(a)-1>=1 and math.exp(a)-math.exp(b)>=1
            n=[x[k][1]-spy[k][1] for k in w]; d=[(x[k][0]-x[k][1])-(spy[k][0]-spy[k][1]) for k in w]
            sig[s,t]=(trig, sum(n[:3])-3*sum(n)/24>0 and sum(d[:3])-3*sum(d)/24<0)
    return sig
def weights(D,spy):
    sig=signals(D,spy); V,X0,X1={}, {}, {}
    for s in D:
        last=None; lit=False
        for t in range(min(D[s]),max(D[s])+1):
            g=sig.get((s,t),(False,False)); last=t if g[0] else last; inw=last is not None and t-last<24
            lit=(lit or g[1]) if inw else False
            if inw: X0.setdefault(t,{})[s]=1
            if inw and g[1]: V.setdefault(t,{})[s]=1
            if inw and not lit: X1.setdefault(t,{})[s]=1
    return V,X0,X1
def v9(V,D,spy,b=.05,c=.001):
    r=[]; pw={}; pm=0
    for t in range(M0,M1+1):
        w={s:-1/len(V[t-1]) for s in V[t-1]} if V.get(t-1) else {}; m=1. if w else 0.
        to=sum(abs(w.get(s,0)-pw.get(s,0)) for s in set(w)|set(pw))+abs(m-pm)
        r.append(sum(w[s]*(math.exp(D[s][t][0])-1) for s in w)+m*(math.exp(spy[t][0])-1)-c*to-b/12*sum(-x for x in w.values())); pw,pm=w,m
    return r
def ex(X0,X,D,c=.001):
    st=min(X0)+1; r=[]; pw={}; pc=1.
    for t in range(min(min(X0),M0),M1+1):
        k=len(X0.get(t-1,{})); w={s:1/k for s in X.get(t-1,{})}; cash=1-sum(w.values())
        to=sum(abs(w.get(s,0)-pw.get(s,0)) for s in set(w)|set(pw))+abs(cash-pc); pw,pc=w,cash
        q=sum(w[s]*(math.exp(D[s][t][0])-1) for s in w)+cash*bill[t-1]/1200-c*to
        if t>=st: r.append(q)
    return r
ann=lambda r: (math.prod(1+x for x in r)**(12/len(r))-1)*100
B=rd("etf_monthly_raw.txt",3); spyB=B.pop("SPY"); C=rd("etf_monthly_holdout.txt",2); fix=C.pop("SPY"); spyC={**spyB,**fix}
for nm,D,spy in (("B",B,spyB),("C",C,spyC),("BC",{**B,**C},spyB)):
    V,X0,X1=weights(D,spy); print(nm,"V9 借1%% %.2f 借5%% %.2f | X0 %.2f X1 %.2f"%(ann(v9(V,D,spy,.01)),ann(v9(V,D,spy)),ann(ex(X0,X0,D)),ann(ex(X0,X1,D))))
    # 前视检查：打乱 t0 之后的收益，t0 及以前的持仓必须一样
    rnd=random.Random(1); bad=0; cuts=[2016*12+5,2019*12+11,2021*12+2,2023*12+8]
    for t0 in cuts:
        D2={s:{t:(v if t<=t0 else (rnd.gauss(0,.1),rnd.gauss(0,.1))) for t,v in x.items()} for s,x in D.items()}
        for a,b in zip((V,X0,X1),weights(D2,spy)): bad+=any(a.get(t)!=b.get(t) for t in range(M0-24,t0+1))
    print("  前视检查 不一致",bad,"/",3*len(cuts))
