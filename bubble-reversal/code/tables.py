"""论文表格，全部直接读 results/，不手抄。"""
import pandas as pd, numpy as np, os
from data import ROOT
R,O=f"{ROOT}/results/",f"{ROOT}/paper/tables/"; os.makedirs(O,exist_ok=True)
def tab(fn,cols,head,rows,al=None):
    al=al or "(left,"+"right,"*(len(head)-1)+")"
    f=lambda x: "["+str(x).replace("%","\\%").replace("*","\\*")+"]"
    open(O+fn,"w").write(f"#table(columns: {cols}, align: {al}, stroke: none, inset: (x: 5pt, y: 4pt),\n  table.hline(stroke: 0.8pt), table.header("+", ".join(f(h) for h in head)+"), table.hline(stroke: 0.4pt),\n"+"".join("  "+", ".join(f(c) for c in r)+",\n" for r in rows)+"  table.hline(stroke: 0.8pt))\n")
n=lambda x,d=1: "–" if pd.isna(x) else f"{x:.{d}f}".replace("-","−")
M=pd.read_csv(R+"main.csv",index_col=[0,1]); NM=[("V1 直接做空热门","V1 直接做空热门"),("V2 一直骑乘","V2 一直持有热门"),("V3 热门且转弱才空","V3 热门且转弱才空"),("V4 先骑后空","V4 先持有后空"),("V5 好消息失效才空","V5 热门且好消息失效才空"),("V6 先骑后空(消息)","V6 先持有后空，按失效切换"),("V7 V5+关注度高","V7 V5 且成交放大"),("V5r 原定义","V5r 未去均值的 V5"),("V6r 原定义","V6r 未去均值的 V6"),("V8 V3+扣利率","V8 扣利率涨幅的 V3"),("市场持有","市场持有")]
rows=[]
for k,l in NM:
    r=[l]
    for g in ("A早期 1951-1984","A后期 1985-2017","B ETF 2011-2026"):
        r+= [n(M.at[(g,k),"年化净收益"]),n(M.at[(g,k),"均值t值"])] if (g,k) in M.index else ["–","–"]
    r+=[n(M.at[("B ETF 2011-2026",k),"最大回撤"])]; rows.append(r)
tab("t1.typ","8",["规则","12 行业 1951–84","t","12 行业 1985–2017","t","20 ETF 2011–26","t","最大回撤"],rows)
X=pd.read_csv(R+"holdout_exit.csv"); rows=[]
for g,gl in (("B","原 20 只"),("C","留出 12 只"),("BC","合并 32 只")):
    for k,l in (("X0 一直持有","一直持有"),("X1 只退出","*只退出*"),("X2 逐月切换","逐月切换"),("X3 均线退出","均线退出"),("国库券","触发即退出（国库券）"),("SPY","SPY")):
        q=X[(X.组==g)&(X.规则==k)].iloc[0]; rows.append([gl if k[:2]=="X0" else "",l.strip("*"),n(q.年化净收益),n(q.年化波动),n(q.夏普,2) if k!="国库券" else "–",n(q.最大回撤),n(q.减X0年化),n(q.t,2)])
tab("t2.typ","8",["样本","规则","年化净收益","波动","夏普","最大回撤","减一直持有","t"],rows,"(left, left, right, right, right, right, right, right)")
H=pd.read_csv(R+"holdout.csv",index_col=0); g=["B","C","BC"]
def rr(l,k,d=1): return [l]+[n(H.at[k,x],d) for x in g]
def iv(l,k,a,b): return [l]+[f"{n(H.at[k,x])} [{n(H.at[a,x])}, {n(H.at[b,x])}]" for x in g]
D={x:pd.read_csv(R+f"diagnose_{x}.csv",index_col=0).iloc[:,0] for x in g}; dd=lambda l,k,d=1:[l]+[n(float(D[x][k]),d) for x in g]
rows=[rr("触发次数","触发",0),rr("其中已能判定","可判定",0),rr("其后 24 个月跌 40% 以上","大跌",0),
 rr("对冲做空年化，借券 1%","V9年化(借1%)"),rr("　t 值","t(1%)",2),rr("对冲做空年化，借券 5%","V9年化(借5%)"),rr("　t 值","t(5%)",2),
 iv("(b) 亮灯月减其他月的次月超额","差","差低","差高"),rr("(d) 亮灯后大跌的比例","亮后大跌%"),rr("　不亮灯时大跌的比例","不亮大跌%"),iv("　两者之差","大跌差","大跌差低","大跌差高")]
tab("t3.typ","4",["","原 20 只","留出 12 只","合并 32 只"],rows)
rows=[dd("对冲做空，年均净收益","V9 借5% 年均%"),dd("窗口内一直做空，年均净收益","一直空 借5% 年均%"),dd("　t 值","一直空 t",2),dd("去掉最好的 3 个月","去掉最好3月"),dd("逐只剔除 ETF 的最低值","逐只剔除 最低"),dd("扣掉 SPY 和动量后的 alpha","alpha年化%"),dd("　t 值","alpha t",2),dd("随机亮灯时的平均收益","V9 随机均值"),dd("　安慰剂 p 值","V9 安慰剂p",2),dd("只退出减一直持有","X1减X0"),dd("　随机亮灯时的平均值","X1 随机均值"),dd("　安慰剂 p 值","X1 安慰剂p",2)]
tab("t4.typ","4",["","原 20 只","留出 12 只","合并 32 只"],rows)
P=pd.read_csv(R+"posthoc_V9.csv"); rows=[[q.门槛,q.规则.replace("窗口内",""),n(q["年化均值(借券1%)"]),n(q.t,2),n(q.最大回撤),n(q.晚一个月),n(q["借券5%"]),n(q["借券10%"])] for _,q in P.iterrows()]
tab("t5.typ","8",["门槛","窗口内的做法","借券 1%","t","最大回撤","晚一个月","借券 5%","借券 10%"],rows,"(left, left, right, right, right, right, right, right)")
E=pd.read_csv(R+"exit_only.csv"); rows=[]
for th in (.5,.75,1.,1.5):
    f=lambda k,c:E[(E.门槛==th)&(E.规则.str.startswith(k))][c].iloc[0]
    rows.append([f"{th:.0%}",f("X0","起"),n(f("X0","年化净收益")),n(f("X1","年化净收益")),n(f("X2","年化净收益")),n(f("X3","年化净收益")),n(f("SPY","年化净收益")),n(f("X0","最大回撤")),n(f("X1","最大回撤"))])
tab("t6.typ","9",["门槛","起始","一直持有","只退出","逐月切换","均线退出","SPY","回撤：持有","回撤：只退出"],rows)
Q=pd.read_csv(R+"referee.csv"); b=lambda a,k:Q[(Q.组==a)&(Q.项==k)].iloc[0]; iv2=lambda q:f"{n(q.差)} [{n(q.低)}, {n(q.高)}]"
rows=[[f"亮灯后 {h} 个月"]+[iv2(b(x,f"{h} 个月")) for x in g] for h in (1,3,6,12)]+[["　其中海外成分为主（1 个月）","–","–",iv2(b("BC","海外成分为主"))],["　其余（1 个月）","–","–",iv2(b("BC","其余"))]]
tab("t8.typ","4",["累计超额收益之差","原 20 只","留出 12 只","合并 32 只"],rows)

E=pd.read_csv(R+"earn_R2.csv"); S=pd.read_csv(R+"referee2.csv").set_index(["检验","项"]); Bp=pd.read_csv(R+"earn_posthoc_bad.csv").set_index("月"); iv3=lambda d,a,b:f"{n(d)} [{n(a)}, {n(b)}]"
def r2(w): q=E[(E.定义=="双超")&(E.口径=="主")&(E.对照=="超预期且涨")&(E.窗口==w)].set_index("月"); return [iv3(q.差[h],q.下[h],q.上[h]) for h in (1,3,6,12)]
s1=lambda k:[iv3(*S.loc[("S1",f"{k} {h} 个月")][["值","下","上"]]) for h in (1,3,6)]+["–"]
tab("t9.typ","5",["失灵后减照常推涨后","1 个月","3 个月","6 个月","12 个月"],[["个股，过热窗口内"]+r2("内"),["个股，窗口外"]+r2("外"),["行业 ETF，窗口内"]+s1("窗口内"),["行业 ETF，全部月份"]+s1("全部月份")])
Q=pd.read_csv(R+"earn_R4.csv").set_index("规则"); rows=[]
for k,l in (("E1 持有","E1 窗口内一直持有"),("E2 失灵即退","E2 失灵就退出"),("SPY","SPY"),("E3 做空失灵 借券1%","E3 做空失灵股，借券 1%"),("E3 做空失灵 借券5%","E3 做空失灵股，借券 5%"),("E4 坏消息即退(事后)","E4 坏消息就退出（事后）"),("E5 做空坏消息(事后) 借券1%","E5 做空坏消息股，借券 1%（事后）"),("E5 做空坏消息(事后) 借券5%","E5 做空坏消息股，借券 5%（事后）")):
    q=Q.loc[k]; rows.append([l,n(q.年化净收益),n(q.年化波动),n(q.夏普,2),n(q.最大回撤),n(q.减E1年化),n(q.t,2)])
tab("t10.typ","7",["规则","年化净收益","波动","夏普","最大回撤","减 E1","t"],rows)
C=pd.read_csv(R+"real_costs.csv"); V=C[C.规则=="V9 失灵即空"]; f=lambda g,c,b:V[(V.组==g)&(V.成本.str.startswith(c))&(V.借券==b)].iloc[0]
rows=[[l+f"，借券 {b:g}%"]+[z for g in ("B","C","BC") for z in (n(f(g,c,b).年化),n(f(g,c,b).t,2))] for c,l in (("原","原假设 0.10%"),("A","官网价差的一半"),("B","偏高的压力价差")) for b in (1,3.5,5)]
tab("t11.typ","7",["单边成本与借券费","原 20 只","t","留出 12 只","t","合并 32 只","t"],rows)
