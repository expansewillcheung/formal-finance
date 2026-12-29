"""第二份行情对账：美国证监会文件里印的季末收盘价、基金公司公布的年化总回报。只输出差异。"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import data as D, pilot as p
S=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data","second_source")
def issuer():
    r=[]
    for ln in open(S+"/issuer_pages.txt"):
        if ln[0]=="#" or not ln.strip(): continue
        c,sp,rt,src=[x.strip() for x in ln.split("|")]; r.append((c,sp.split(),rt.split(),src))
    return r
if __name__=="__main__":
    T=D.etf()[0].join(D.holdout()[0].drop(columns="SPY")); o=[]
    for c,_,rt,src in issuer():
        m=pd.Period(rt[0],"M")
        for y,v in zip((1,3,5,10),rt[1:]):
            if v=="-": continue
            x=T[c].loc[:m].iloc[-12*y:]; assert len(x)==12*y and x.notna().all(),(c,y)
            mine=(np.exp(x.sum())**(1/y)-1)*100; o.append((c,src,str(m),y,float(v),mine,mine-float(v)))
    O=pd.DataFrame(o,columns=["代码","来源","截止","年数","官网年化%","本文年化%","差(百分点)"]); O.round(3).to_csv(p.R+"crosscheck_returns.csv",index=False)
    print("年化总回报：",len(O),"个数，绝对差中位数 %.3f，最大 %.3f 个百分点；超过 0.5 的："%(O["差(百分点)"].abs().median(),O["差(百分点)"].abs().max())); print(O[O["差(百分点)"].abs()>.5].round(2).to_string()); print(O.round(2).to_string())
    f=S+"/quarter_closes_raw.txt"
    if os.path.exists(f):
        q=pd.read_csv(f,sep=" ",comment="#",header=None,names=["代码","来源","季度","说明书","LB"]); q["差%"]=(q.LB/q["说明书"]-1)*100
        q[["代码","来源","季度","差%"]].round(3).to_csv(p.R+"crosscheck_quarters.csv",index=False)
        print("季末收盘：",q.groupby("代码").size().to_dict(),"共",len(q),"；差超过 0.05% 的"); print(q[q["差%"].abs()>.05][["代码","来源","季度","差%"]].round(3).to_string()); print("最大绝对差 %.3f%%"%q["差%"].abs().max())
