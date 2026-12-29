"""用查到的真实价差替换假设成本，重算 V9 与 X1。规则不变，只换成本。见 PROTOCOL.md 五之二。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pilot as p, exit_only as x, crosscheck as cc
SPY=.0001/2; q={c:float(s[0])/200 for c,s,_,_ in cc.issuer() if s[0]!="-"}; MAX=max(q.values())
EST=.0061/2                                      # 十只窗口内估计价差平均数的最大值（ARKK 59、SMH 61 个基点），见 results/spread_estimates.csv
def v9(win,F,ret,mb,cost,borrow,a="2011-08",b="2026-12"):
    W=(win&F).astype(float); w=-W.div(W.sum(axis=1).where(lambda s:s>0),axis=0).fillna(0); w1=w.shift(1).fillna(0); m1=-w1.sum(axis=1)
    c=pd.Series({k:cost(k) for k in ret}); g=(w1*ret.fillna(0)).sum(axis=1)+m1*mb
    return (g-(w1.diff().abs()*c).sum(axis=1)-m1.diff().abs()*SPYC(cost)-w1.abs().sum(axis=1)*borrow/12).loc[a:b]
SPYC=lambda cost: cost("SPY")
def hold(win,off,ret,rf,start,cost):
    k=win.sum(axis=1); w=(win&~off).astype(float).div(k.where(k>0),axis=0).fillna(0).shift(1).fillna(0); cash=1-w.sum(axis=1); c=pd.Series({k:cost(k) for k in ret})
    return ((w*ret.fillna(0)).sum(axis=1)+cash*(rf.shift(1)/1200).reindex(ret.index)-(w.diff().abs()*c).sum(axis=1)-cash.diff().abs()*SPYC(cost)).loc[start:"2026-12"]
C={"原假设 单边0.10%":lambda k:.001,"A 官网价差的一半":lambda k:SPY if k=="SPY" else q.get(k,MAX),"B 估计价差的一半":lambda k:SPY if k=="SPY" else EST}
if __name__=="__main__":
    print("官网中位价差的一半（基点）",{k:round(v*1e4,1) for k,v in q.items()},"查不到的用",round(MAX*1e4,1)); o=[]
    rf=x.tbill()
    for g in ("B","C","BC"):
        T,ret,mb,F,own,rel,ma,P=x.load(g); win=x.window(own,rel,1.); start=win.any(axis=1).idxmax()+1; Z=win&False
        for nm,c in C.items():
            for bo in (.01,.035,.05):
                n=v9(win,F,ret,mb,c,bo); o.append(dict(组=g,规则="V9 失灵即空",成本=nm,借券=bo*100,年化=((1+n).prod()**(12/len(n))-1)*100,算术年化=n.mean()*1200,t=p.nw(n)[1]))
            a=hold(win,x.lit(win,F),ret,rf,start,c); b=hold(win,Z,ret,rf,start,c); d=a-b; f=lambda s:((1+s).prod()**(12/len(s))-1)*100
            o.append(dict(组=g,规则="X1 减 X0",成本=nm,借券=np.nan,年化=d.mean()*1200,t=p.nw(d)[1],X1=f(a),X0=f(b)))
    O=pd.DataFrame(o); print(O.round(2).to_string()); O.round(4).to_csv(p.R+"real_costs.csv",index=False)
