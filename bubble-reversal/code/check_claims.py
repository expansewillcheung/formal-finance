"""正文数字对结果文件。每条：(正文里的原句片段, 由结果算出的值, 正文写的值, 容差)。"""
import pandas as pd, re, sys
from data import ROOT
R=f"{ROOT}/results/"; tx=open(f"{ROOT}/paper/paper.typ").read(); C=[]
add=lambda s,v,w,tol=.051: C.append((s,float(v),float(w),tol))
M=pd.read_csv(R+"main.csv",index_col=[0,1]); B="B ETF 2011-2026"; H=pd.read_csv(R+"holdout.csv",index_col=0); X=pd.read_csv(R+"holdout_exit.csv").set_index(["组","规则"]); V=pd.read_csv(R+"posthoc_V9.csv")
D={g:pd.read_csv(R+f"diagnose_{g}.csv",index_col=0).iloc[:,0] for g in ("B","C","BC")}; dg=lambda g,k: float(D[g][k])
pre=[k for k in M.loc[B].index if k.startswith("V")]
add("最好的每年 0.2%",M.loc[B].loc[pre,"年化净收益"].max(),.2); add("$p = 0.94$",pd.read_csv(R+"reality_check.csv",index_col=0).loc[B,"整组p值"],.94,.006); assert len(pre)==10
add("年化 2.3%",H.at["V9年化(借1%)","B"],2.3); add("$t = 1.1$",H.at["t(1%)","B"],1.1); add("年化 6.0%",H.at["V9年化(借5%)","C"],6.0); add("$t = 2.0$",H.at["t(5%)","C"],2.0)
add("有 20% 的机会",dg("C","V9 安慰剂p")*100,20,.5); add("20% of the time",dg("C","V9 安慰剂p")*100,20,.5); add("这个比例是 11%",dg("BC","V9 安慰剂p")*100,11,.5)
add("每年亏 9.2%",X.at[("C","X0 一直持有"),"年化净收益"],-9.2); add("每年赚 10.7%",X.at[("C","X1 只退出"),"年化净收益"],10.7)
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
# 第二稿：真实数据
E2=pd.read_csv(R+"earn_R2.csv"); q6=lambda k,w="双超",ko="主",wi="内",re_="超预期且涨",h=6: E2[(E2.定义==w)&(E2.口径==ko)&(E2.窗口==wi)&(E2.对照==re_)&(E2.月==h)].iloc[0][k]
E1=pd.read_csv(R+"earn_R1.csv").iloc[0]; E4=pd.read_csv(R+"earn_R4.csv").set_index("规则"); S=pd.read_csv(R+"referee2.csv").set_index(["检验","项"]); PB=pd.read_csv(R+"earn_posthoc_bad.csv").set_index("月"); RC=pd.read_csv(R+"real_costs.csv")
rc=lambda g,c,b: RC[(RC.规则=="V9 失灵即空")&(RC.组==g)&(RC.成本.str.startswith(c))&(RC.借券==b)].iloc[0].年化
for t_ in ("差别是 +1.6 个百分点","差 +1.6 个百分点","gap is +1.6"): add(t_,q6("差"),1.6)
add("−5.8 到 9.5",q6("下"),-5.8); add("−5.8 到 9.5",q6("上"),9.5); add("超额收益是 0.4%",q6("失灵后"),.4); add("照常上涨后是 −1.1%",q6("对照后"),-1.1)
add("391 次双超预期",E1.n内,391,0); add("其中 45% 当天",E1.失灵率内,45,.51); add("窗口外的 46%",E1.失灵率外,46,.5)
add("少赚 8.7 个百分点",E4.at["E2 失灵即退","减E1年化"],-8.7); add("earns 8.7 points",E4.at["E2 失灵即退","减E1年化"],-8.7); add("$t = -2.2$",E4.at["E2 失灵即退","t"],-2.2); add("一直持有年化 19.2%",E4.at["E1 持有","年化净收益"],19.2); add("退出只有 11.5%",E4.at["E2 失灵即退","年化净收益"],11.5); add("每年亏 11.0%",E4.at["E3 做空失灵 借券1%","年化净收益"],-11.0); add("每年 11.9%，$t = 1.3$",E4.at["E5 做空坏消息(事后) 借券1%","年化净收益"],11.9); add("每年 11.9%，$t = 1.3$",E4.at["E5 做空坏消息(事后) 借券1%","t"],1.3)
z=S.loc[("S1","窗口内 6 个月")]; add("高 6.6 个百分点",z.值,6.6); add("0.3 到 15.0",z.下,.3); add("0.3 到 15.0",z.上,15.0)
G=pd.read_csv(R+"earn_R3_summary.csv").iloc[0]; add("323 个行业月",G.行业月,323,0); add("该行业平时高 0.6 个",G.G亮,.6); add("不亮时低 0.1 个",G.G不亮,-.1); add("系数是 −0.02",G.相关_隔夜,-.02,.0051); add("日内一项是 0.06",G.相关_日内,.06,.0051); add("后差 0.8 个百分点，$t = 1.3$",G.差,.8); add("后差 0.8 个百分点，$t = 1.3$",G.t,1.3)
add("借券费下年化 6.2%",rc("C","A",3.5),6.2); add("6.2% a year in 12",rc("C","A",3.5),6.2); add("20 只是 1.8%",rc("B","A",3.5),1.8); add("分别是 5.9% 和 1.1%",rc("C","B",3.5),5.9); add("分别是 5.9% 和 1.1%",rc("B","B",3.5),1.1)
add("80 次，之后 3 个月平均再落后 8.0%",q6("n对照",re_="不及预期且跌",h=3),80,0); add("平均再落后 8.0%",q6("对照后",re_="不及预期且跌",h=3),-8.0); add("领先 4.7%",q6("对照后",wi="外",re_="不及预期且跌",h=3),4.7); add("−21.6 个百分点",PB.at[6,"差"],-21.6); add("−31.2 到 −9.3",PB.at[6,"下"],-31.2); add("−31.2 到 −9.3",PB.at[6,"上"],-9.3)
z=S.loc[("S7","坏消息内外差减好消息内外差 6个月")]; add("仍有 −15.3 个",z.值,-15.3); add("−25.2 到 −1.9",z.下,-25.2); add("−25.2 到 −1.9",z.上,-1.9); assert S.loc[("S7","逐年剔除 最弱")].值<0 and S.loc[("S7","逐行业剔除 最弱")].值<0
add("差是 +4.5 个百分点",S.loc[("S2","反应<-3%")].值,4.5); add("差是 −1.6 个百分点",S.loc[("S2","低于自身此前均值")].值,-1.6); add("约 11 个百分点",S.loc[("S4","80%把握的最小差别")].值,11,.5); add("漏掉了 17 次",S.loc[("S5","需漏掉的事件数")].值,17,0)
add("仍每年少赚 7.8 个",S.loc[("S6","E2减E1 去掉NVDA")].值,-7.8); add("每年少赚 6.4 个，$t = -2.0$",S.loc[("S6","E2减E1 2025-06以前")].值,-6.4); add("每年少赚 6.4 个，$t = -2.0$",S.loc[("S6","E2减E1 2025-06以前")].n甲,-2.0)
z=E2[(E2.窗口=="内")&(E2.对照=="超预期且涨")&(E2.月==6)]; assert (z.上>0).all()
KQ=pd.read_csv(R+"crosscheck_quarters.csv"); KR=pd.read_csv(R+"crosscheck_returns.csv"); add("的 78 个",len(KQ),78,0); add("的 43 个",len(KR),43,0); add("只有 2 个",(KQ["差%"].abs()>.5).sum(),2,0); add("差 1.05% 和 0.82%",KQ["差%"].abs().max(),1.05,.006); add("最大相差 0.12",KR["差(百分点)"].abs().max(),.12,.006)
SE=pd.read_csv(R+"spread_estimates.csv").set_index("代码")["各月平均数(基点)"]; add("最大者，0.61%",SE.max()/100,.61,0); add("它却估出 0.29%",SE["SPY"]/100,.29,0)
bad=0
for s,v,w,t in C:
    ok=s in tx and abs(v-w)<=t; bad+=not ok
    if not ok: print("不符",s,"结果",round(v,3),"正文",w,"原句在正文" if s in tx else "原句不在正文")
print(f"核对 {len(C)} 条，不符 {bad} 条"); sys.exit(bad>0)
