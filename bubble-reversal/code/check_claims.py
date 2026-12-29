"""正文数字对结果文件。每条：(正文里的原句片段, 由结果算出的值, 正文写的值, 容差)。"""
import pandas as pd, re, sys
from data import ROOT
R=f"{ROOT}/results/"; tx=open(f"{ROOT}/paper/paper.typ").read(); C=[]
add=lambda s,v,w,tol=.051: C.append((s,float(v),float(w),tol))
M=pd.read_csv(R+"main.csv",index_col=[0,1]); B="B ETF 2011-2026"; H=pd.read_csv(R+"holdout.csv",index_col=0); X=pd.read_csv(R+"holdout_exit.csv").set_index(["组","规则"]); V=pd.read_csv(R+"posthoc_V9.csv")
D={g:pd.read_csv(R+f"diagnose_{g}.csv",index_col=0).iloc[:,0] for g in ("B","C","BC")}; dg=lambda g,k: float(D[g][k])
pre=[k for k in M.loc[B].index if k.startswith("V")]
add("最好的每年只有 0.2%",M.loc[B].loc[pre,"年化净收益"].max(),.2); add("$p = 0.94$",pd.read_csv(R+"reality_check.csv",index_col=0).loc[B,"整组p值"],.94,.006); assert len(pre)==10
add("年化 2.3%",H.at["V9年化(借1%)","B"],2.3); add("$t = 1.1$",H.at["t(1%)","B"],1.1); add("年化 6.0%",H.at["V9年化(借5%)","C"],6.0); add("$t = 2.0$",H.at["t(5%)","C"],2.0)
add("有 20% 的机会",dg("C","V9 安慰剂p")*100,20,.5); add("20% of the time",dg("C","V9 安慰剂p")*100,20,.5); add("这个比例是 11%",dg("BC","V9 安慰剂p")*100,11,.5)
add("从 −9.2% 变成 10.7%",X.at[("C","X0 一直持有"),"年化净收益"],-9.2); add("从 −9.2% 变成 10.7%",X.at[("C","X1 只退出"),"年化净收益"],10.7)
for g,k,c,w,s in (("B","X1 只退出","年化净收益",3.8,"只退出的年化收益是 3.8%"),("B","X0 一直持有","年化净收益",2.7,"一直持有是 2.7%"),("B","X0 一直持有","最大回撤",-58.7,"从 58.7% 降到 50.2%"),("B","X1 只退出","最大回撤",-50.2,"从 58.7% 降到 50.2%"),("C","X0 一直持有","最大回撤",-65.5,"从 65.5% 降到 12.3%"),("C","X1 只退出","最大回撤",-12.3,"从 65.5% 降到 12.3%"),("B","SPY","年化净收益",13.1,"年化 13.1%"),("C","SPY","年化净收益",13.6,"C 组 13.6%")): add(s,X.at[(g,k),c],w)
ev=pd.read_csv(R+"events_B.csv"); K=ev[ev.完整|ev.大跌]; add("20 次触发里，18 次",len(ev),20,0); add("18 次已能判定，其中 7 次大跌",len(K),18,0); add("其中 7 次大跌",K.大跌.sum(),7,0); add("又涨了 27%",K[K.大跌].触发后再涨.mean()*100,27,.5); add("约 4.6 个月",K[K.大跌].见顶用月.mean(),4.6)
add("事件只有 29 次",H.at["触发","BC"],29,0)
for g,a,b in (("B",40.6,40.0),("C",53.7,55.7)): add(f"{a}%",H.at["亮后大跌%",g],a,.06); add(f"{b}%",H.at["不亮大跌%",g],b,.06)
Z=pd.read_csv(R+"predict.csv",index_col=0); add("高 16.5 个百分点",Z.at["回归均线","值"],16.5); add("区间是 3.9 到 22.9",Z.at["回归均线","低2.5"],3.9); add("区间是 3.9 到 22.9",Z.at["回归均线","高97.5"],22.9); add("系数是 −2.6",Z.at["回归F","值"],-2.6)
e=pd.read_csv(R+"exit_events_B.csv"); add("20 次触发里有 19 次",e.首次失效隔月.notna().sum(),19,0)
k=pd.read_csv(R+"exit_events_BC.csv"); k=k[k.完整]; add("26 次满 24 个月",len(k),26,0); add("有 18 次好于",(k.差>0).sum(),18,0); add("多得 48 个",k[k.大跌].差.mean(),48,.5); add("少得 11 个",k[~k.大跌].差.mean(),-11,.5); add("又涨了 154%",e[(e.标的=="SMH")&(e.触发月=="2024-06")]["持有%"].iloc[0],154,.6)
add("低 2.5 个百分点",H.at["差","C"],-2.5); add("−4.9 到 0.2",H.at["差低","C"],-4.9); add("−4.9 到 0.2",H.at["差高","C"],.2)
add("也有 6.3%",dg("C","一直空 借5% 年均%"),6.3); add("做空的 6.5%",dg("C","V9 借5% 年均%"),6.5); add("平均能赚 3.8%",dg("C","V9 随机均值"),3.8,.15)
add("B 组 0.06",dg("B","X1 安慰剂p"),.06,.005); add("C 组 0.06",dg("C","X1 安慰剂p"),.06,.005); add("合并 0.05",dg("BC","X1 安慰剂p"),.05,.005); add("每年 10.2%",dg("BC","alpha年化%"),10.2); add("$t = 3.1$",dg("BC","alpha t"),3.1)
P=pd.read_csv(R+"put_spread_V9.csv"); q=P[(P.门槛==1)&(P.波动率倍数==1.2)].iloc[0]; add("38 笔",q.笔数,38,0); add("0.56 元",q["赔付/权利金"],.56,.006)
lg=open(R+"log_posthoc.txt").read(); add("$p = 0.20$",re.search(r"整组检验 变体数 14 .*?np.float64\(([\d.]+)\)\)",lg).group(1),.20,.006)
ex=open(R+"log_extra.txt").read(); add("中位数 2%",re.search(r"A 行业.*?中位数 (-?\d+)%",ex).group(1),2,0); add("约 110 年",re.search(r"t=3 需 ([\d.]+)",ex).group(1),110,2)
Y=pd.read_csv(R+"referee.csv").set_index(["组","项"]); q=Y.loc[("BC","12 个月")]; add("低 12.0 个百分点",q.差,-12.0); add("−20.3 到 −1.6",q.低,-20.3); add("−20.3 到 −1.6",q.高,-1.6); add("差是 −3.0 个百分点",Y.loc[("BC","海外成分为主")].差,-3.0); add("只有 −0.2",Y.loc[("BC","其余")].差,-.2); assert Y.loc[("BC","海外成分为主")].高<0
for h in (1,3,6): assert Y.loc[("BC",f"{h} 个月")].差<0<Y.loc[("BC",f"{h} 个月")].高
lr=open(R+"log_referee.txt").read(); add("相关系数是 0.73",re.search(r"同时持仓 ([\d.]+)（34",lr).group(1),.73,.005); cc=pd.read_csv(R+"contrib_C.csv",index_col=0).iloc[:,0]; assert cc[["SLX","REMX","OIH"]].sum()/cc.sum()>.9
add("在这里是 3.2%",V[(V.门槛=="100%")&(V.规则=="窗口内失效才空")]["年化均值(借券1%)"].iloc[0],3.2)
bad=0
for s,v,w,t in C:
    ok=s in tx and abs(v-w)<=t; bad+=not ok
    if not ok: print("不符",s,"结果",round(v,3),"正文",w,"原句在正文" if s in tx else "原句不在正文")
print(f"核对 {len(C)} 条，不符 {bad} 条"); sys.exit(bad>0)
