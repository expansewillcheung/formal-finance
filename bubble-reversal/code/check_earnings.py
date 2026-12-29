"""另写一遍的重算：不调用 earnings_test.py 的任何函数，只读原始文本。与 results/earn_*.csv 对照。"""
import os, re, math, datetime as dt, csv
R=os.path.dirname(os.path.abspath(__file__))+"/../"; E=R+"data/earnings/"
spy={}
for ln in open(E+"spy_daily.txt"):
    y,*v=ln.split()
    for t in v: k,z=t.split("="); spy[dt.date(int(y),int(k[:2]),int(k[2:]))]=int(z)/1000
days=sorted(spy); idx=lambda y,m: y*12+m-1
import sys; sys.path.insert(0,R+"code"); import data as D
sm={idx(p.year,p.month):v for p,v in D.etf()[0].SPY.items()}
END=idx(2026,12); px={}; mon={}
for ln in open(E+"prices_raw.txt"):
    s,r=ln.split(None,1); a,b=r.split("|"); px[s]=[tuple(int(q) for q in t.split("/")) for t in a.split()]
    v=[int(q)/1000 for q in b.split()][2:]; mon[s]={END-len(v)+1+i:q for i,q in enumerate(v)}
ev={}
for t in open(E+"events_raw.txt").read().split():
    s,n,q,e,rv=re.fullmatch(r"([A-Z]+)(\d+)(\??)([-+=])(-?\d+)",t).groups(); ev.setdefault(s,{})[int(n)]=(e,int(rv))
trig={}
for s,m in mon.items():
    for t in m:
        if all(t-j in m for j in range(24)):
            a=math.exp(sum(m[t-j] for j in range(24)))-1; b=math.exp(sum(sm[t-j] for j in range(24)))-1
            trig[s,t]=a>=1 and a-b>=1
inwin=lambda s,t: any(trig.get((s,t-j),False) for j in range(24))
rows=[]
for s,d in ev.items():
    for k,n in enumerate(sorted(d)):
        day=dt.date(1970,1,1)+dt.timedelta(days=18000+n); day=next(x for x in days if x>=day); e,rv=d[n]; g,i,_=px[s][k]
        t=idx(day.year,day.month); rows.append((s,t,round((g+i)/1000-spy[day],6),1 if e=="+" and rv>0 else -1 if e=="-" and rv<0 else 0,inwin(s,t-1)))
L=idx(2026,11)
def fwd(s,t,h): return sum(mon[s][t+j]-sm[t+j] for j in range(1,h+1)) if t+h<=L else None
mean=lambda v:(lambda w:sum(w)/len(w))([q for q in v if q is not None])
out={}
good=[r for r in rows if r[3]==1]
out["R1内"]=100*mean(r[2] for r in good if r[4]); out["R1外"]=100*mean(r[2] for r in good if not r[4])
for w,l in ((True,"内"),(False,"外")):
    for h in (3,6): out[f"R2{l}{h}"]=100*(mean(fwd(r[0],r[1],h) for r in good if r[4]==w and r[2]<0)-mean(fwd(r[0],r[1],h) for r in good if r[4]==w and r[2]>=0))
B=[r for r in rows if r[3]==-1 and r[2]<0]
out["坏6"]=100*(mean(fwd(r[0],r[1],6) for r in B if r[4])-mean(fwd(r[0],r[1],6) for r in B if not r[4]))
# 策略：逐月循环
import exit_only as xo; rf={idx(q.year,q.month):v/1200 for q,v in xo.tbill().items()}
def signal(kind):
    A={}
    for s,t,r,g,_ in rows:
        if g==1 and r>=0: A[s,t]=0
        elif r<0 and g==(1 if kind=="fail" else -1): A[s,t]=1
    S={}
    for s in mon:
        c=0
        for t in range(idx(2020,6),L+1):
            c=A.get((s,t),c) if inwin(s,t) else 0
            S[s,t]=c
    return S
def longonly(S,a=idx(2020,8)):
    prev={}; pc=0; x=[]
    for t in range(a-1,L+1):       # 先走一个月，拿到上月仓位
        W=[s for s in mon if inwin(s,t-1)]; k=len(W); w={s:1/k for s in W if not(S and S[s,t-1])}; c=1-sum(w.values())
        g=sum(v*(math.exp(mon[s].get(t,0))-1) for s,v in w.items())+c*rf[t-1]; to=sum(abs(w.get(s,0)-prev.get(s,0)) for s in set(w)|set(prev))+abs(c-pc)
        if t>=a: x.append(g-.001*to)
        prev,pc=w,c
    p=1
    for q in x: p*=1+q
    return 100*(p**(12/len(x))-1),x
def short(S,bo,a=idx(2020,8)):
    prev={}; pm=0; x=[]
    for t in range(a-1,L+1):
        W=[s for s in mon if S[s,t-1]] if t-1>=idx(2020,6) else []; w={s:-1/len(W) for s in W}; m=1. if W else 0.
        g=sum(v*(math.exp(mon[s].get(t,0))-1) for s,v in w.items())+m*(math.exp(sm[t])-1); to=sum(abs(w.get(s,0)-prev.get(s,0)) for s in set(w)|set(prev))+abs(m-pm)
        if t>=a: x.append(g-.001*to-m*bo/12)
        prev,pm=w,m
    return 1200*sum(x)/len(x)
f,b=signal("fail"),signal("bad"); out["E1"]=longonly(None)[0]; out["E2"]=longonly(f)[0]; out["E4"]=longonly(b)[0]; out["E3 1%"]=short(f,.01); out["E5 1%"]=short(b,.01)
# 行业层面 S1：窗口内、6 个月
ED=D.etf()[0]; em={c:{idx(q.year,q.month):v for q,v in ED[c].dropna().items()} for c in ED}
import earnings_data as edata
def etfwin(c,t):
    for j in range(24):
        u=t-j
        if all(u-i in em[c] for i in range(24)):
            a=math.exp(sum(em[c][u-i] for i in range(24)))-1; b=math.exp(sum(em["SPY"][u-i] for i in range(24)))-1
            if a>=1 and a-b>=1: return True
    return False
hi,lo=[],[]
for ind,c in dict(半导体="SMH",黄金="GDX",石油="XOP",金属="XME",生物科技="XBI").items():
    z=[(r[1],r[2]) for r in good if edata.IND[r[0]]==ind]
    for t in range(idx(2020,9),idx(2026,10)+1):
        now=[v for u,v in z if t-3<u<=t]; bef=[v for u,v in z if u<=t-3]
        if len(now)>=3 and len(bef)>=10 and etfwin(c,t) and t+6<=L:
            (lo if sum(now)/len(now)<sum(bef)/len(bef) else hi).append(sum(em[c][t+j]-em["SPY"][t+j] for j in range(1,7)))
out["S1行业6"]=100*(mean(lo)-mean(hi))
rd=lambda n:list(csv.DictReader(open(R+"results/"+n,encoding="utf-8")))
r1=rd("earn_R1.csv")[0]; r2={(q["定义"],q["口径"],q["窗口"],q["对照"],q["月"]):q for q in rd("earn_R2.csv")}; r4={q["规则"]:q for q in rd("earn_R4.csv")}; pb={q["月"]:q for q in rd("earn_posthoc_bad.csv")}
ref={"R1内":r1["窗口内均值"],"R1外":r1["窗口外均值"],**{f"R2{l}{h}":r2["双超","主",l,"超预期且涨",str(h)]["差"] for l in "内外" for h in (3,6)},"坏6":pb["6"]["差"],"S1行业6":next(q["值"] for q in rd("referee2.csv") if q["检验"]=="S1" and q["项"]=="窗口内 6 个月"),"E1":r4["E1 持有"]["年化净收益"],"E2":r4["E2 失灵即退"]["年化净收益"],"E4":r4["E4 坏消息即退(事后)"]["年化净收益"],"E3 1%":r4["E3 做空失灵 借券1%"]["年化净收益"],"E5 1%":r4["E5 做空坏消息(事后) 借券1%"]["年化净收益"]}
bad=0
for k in out:
    ok=abs(out[k]-float(ref[k]))<.02; bad+=not ok; print(k,"重算 %.3f 主程序 %.3f"%(out[k],float(ref[k])),"一致" if ok else "不一致")
print("不一致",bad); sys.exit(bad>0)
