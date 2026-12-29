"""读财报日历。每条：代码 + 反应日(距 1970-01-01 天数减 18000) + ?时点未标 + 每股收益对预期(+/-/=) + 营收偏离预期(千分点)。"""
import re, os, pandas as pd
H=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data","earnings")
B=dict(半导体="ASML TER ENTG AMKR MKSI LRCX KLAC AMAT TSM TXN STM SWKS INTC NXPI AMD QCOM QRVO ASX MCHP FSLR CSIQ ON AVGO ADI NVDA MRVL JKS MU",
 黄金="AEM KGC NEM BTG AU B GFI", 石油="HAL BKR SLB NOV NBR RIG FTI OII TS EQT OVV APA COP RRC FANG DVN CNQ EOG",
 金属="AA CSTM CENX BTU FCX SCCO TECK BHP GSM STLD NUE RS SID RYZ VALE CLF MT TX GGB", 生物科技="BIIB AMGN VRTX GILD ABBV INCY BMRN REGN")
IND={s:k for k,v in B.items() for s in v.split()}
def events():
    r=[]
    for t in open(H+"/events_raw.txt").read().split():
        m=re.fullmatch(r"([A-Z]+)(\d{3,4})(\??)([+\-=])(-?\d+)",t); assert m,t
        r.append((m[1],int(m[2]),m[3]=="?",m[4],int(m[5])))
    d=pd.DataFrame(r,columns=["sym","n","unk","eps","rev"]).drop_duplicates()
    dup=d.duplicated(["sym","n"],keep=False); assert not dup.any(),d[dup]
    d["date"]=pd.to_datetime((d.n+18000)*86400,unit="s"); d["ind"]=d.sym.map(IND); assert d.ind.notna().all()
    return d.sort_values(["sym","n"]).reset_index(drop=True)
if __name__=="__main__":
    d=events(); print(len(d),d.date.min(),d.date.max(),d.unk.mean()); c=d.groupby("sym").size(); print(c.sort_values().to_string().replace("\n"," | "))
    g=d.groupby("sym").n.diff(); print("间隔<45天",d[g<45].to_string()); print("缺口>135天",(g>135).sum()); print(d[g>135].assign(g=g)[["sym","date","g"]].to_string())
