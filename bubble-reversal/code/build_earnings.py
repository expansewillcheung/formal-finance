"""把自备的财报日历和日线整理成 earnings_data.py 要读的格式。
输入 data/daily_stock/<代码>.csv：date,open,close（前复权、常规时段，2018-06-28 起）；data/daily_stock/SPY.csv 同格式。
输入 data/earnings_events.csv：symbol,date,session(pre/post/空),eps_actual,eps_estimate,rev_actual,rev_estimate。
输出 data/earnings/ 下的 events_raw.txt、prices_raw.txt、spy_daily.txt。--test 用假数据自测。"""
import sys, os, tempfile, numpy as np, pandas as pd
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data")
f=lambda z:int(round(1000*z))
def build(root,out):
    ev=pd.read_csv(root+"/earnings_events.csv",parse_dates=["date"]); os.makedirs(out,exist_ok=True)
    spy=pd.read_csv(root+"/daily_stock/SPY.csv",parse_dates=["date"]).drop_duplicates("date").set_index("date").sort_index(); td=spy.index
    r=np.log(spy.close).diff().loc["2020-07-15":]; open(out+"/spy_daily.txt","w").write("\n".join(f"{y} "+" ".join(f"{i:%m%d}={f(v)}" for i,v in g.items()) for y,g in r.groupby(r.index.year))+"\n")
    E,P=[],[]
    for s,g in ev.groupby("symbol"):
        d=pd.read_csv(f"{root}/daily_stock/{s}.csv",parse_dates=["date"]).drop_duplicates("date").set_index("date").sort_index(); c=np.log(d.close); o=np.log(d.open); a=[]
        for _,q in g.sort_values("date").iterrows():
            t=td[td.searchsorted(q.date,side="right" if q.session=="post" else "left")]; i=d.index.get_loc(t); n=(t-pd.Timestamp("1970-01-01")).days-18000
            sg="+" if q.eps_actual>q.eps_estimate else "-" if q.eps_actual<q.eps_estimate else "="
            E.append(f"{s}{n}{'' if q.session in ('pre','post') else '?'}{sg}{f(q.rev_actual/q.rev_estimate-1)}"); a.append(f"{f(o.iloc[i]-c.iloc[i-1])}/{f(c.iloc[i]-o.iloc[i])}/{f(c.iloc[i+1]-c.iloc[i]) if i+1<len(d) else 0}")
        x=c.diff().fillna(0); m=x.groupby(x.index.to_period("M")).sum(); P.append(f"{s} "+" ".join(a)+" |0 "+" ".join(str(f(v)) for v in m))
    open(out+"/events_raw.txt","w").write(" ".join(E)+"\n"); open(out+"/prices_raw.txt","w").write("\n".join(P)+"\n")
def test():
    with tempfile.TemporaryDirectory() as T:
        os.makedirs(T+"/daily_stock"); D=pd.bdate_range("2018-06-28","2026-12-28"); rng=np.random.default_rng(0)
        for s in ("NVDA","SPY"):
            c=100*np.exp(np.cumsum(rng.normal(0,.02,len(D)))); pd.DataFrame(dict(date=D,open=c*np.exp(rng.normal(0,.01,len(D))),close=c)).to_csv(f"{T}/daily_stock/{s}.csv",index=False)
        pd.DataFrame([("NVDA","2021-05-26","post",2,1,110,100),("NVDA","2021-08-18","pre",1,2,90,100)],columns="symbol date session eps_actual eps_estimate rev_actual rev_estimate".split()).to_csv(T+"/earnings_events.csv",index=False)
        build(T,T+"/earnings"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import earnings_data as e, earnings_test as t; e.H=T+"/earnings"; ev,L=t.load()
        d=pd.read_csv(T+"/daily_stock/NVDA.csv",parse_dates=["date"]).set_index("date").close; b=pd.read_csv(T+"/daily_stock/SPY.csv",parse_dates=["date"]).set_index("date").close; lr=lambda x,k:np.log(x).diff().loc[k]
        for q,day,sg in zip(ev.itertuples(),("2021-05-27","2021-08-18"),("+","-")): assert str(q.td.date())==day and q.eps==sg and abs(q.r1-(lr(d,day)-lr(b,day)))<.002,q
        m=np.log(d).diff().loc["2024-03"].sum(); assert abs(L.at[pd.Period("2024-03","M"),"NVDA"]-m)<.001; print("自测通过")
if __name__=="__main__": test() if "--test" in sys.argv else build(ROOT,ROOT+"/earnings")
