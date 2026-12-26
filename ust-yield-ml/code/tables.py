"""Typst tables for the paper, generated from results/*.csv so no number is typed by hand."""
import os, pandas as pd
from data import ROOT
R = os.path.join(ROOT, "results"); O = os.path.join(ROOT, "paper", "tables"); os.makedirs(O, exist_ok=True)
TG = ["y2", "y10", "slope"]; TN = {"y2": "2 年期", "y10": "10 年期", "slope": "利差"}; HS = [1, 3, 6, 12]
A = pd.read_csv(f"{R}/accuracy.csv"); B = pd.read_csv(f"{R}/backtest.csv"); S = pd.read_csv(f"{R}/subperiods.csv")
NAME = dict(RW="利率不变", AR_level="水平 AR(1)", ARp_diff="差分 AR(p)", VAR_PC="主成分 VAR(1)", DL_AR="DL-AR(1)", DL_VAR="DL-VAR(1)", DL_shift="移动终点 DL", Slope_reg="期限利差回归", Macro_factor="宏观因子回归",
    Trad_avg="传统等权", Trad_sel="传统滚动选择", Ridge="岭回归", RF_Y="随机森林（收益率）", RF_YM="随机森林（加宏观）", LGB_Y="LightGBM（收益率）", LGB_YM="LightGBM（加宏观）", ML_avg="机器学习等权", ML_sel="机器学习滚动选择", Long="一直做多")
def tab(fn, head, rows, align, spans=()):
    s = f"#table(columns: {len(head)}, align: ({align}), stroke: none, inset: (x: 4pt, y: 3.2pt),\n table.hline(stroke: 0.8pt),\n" + " ".join(f"[{h}]," for h in head) + "\n table.hline(stroke: 0.4pt),\n"
    for r in rows: s += (" table.hline(stroke: 0.3pt + luma(170)),\n" if r == "-" else " " + " ".join(f"[{c}]," for c in r) + "\n")
    open(f"{O}/{fn}.typ", "w").write(s + " table.hline(stroke: 0.8pt),\n)\n")
star = lambda p: "\\*\\*" if p < .05 else "\\*" if p < .10 else ""
f = lambda x, d=2: f"{x if round(abs(x), d) else 0:.{d}f}".replace("-", "−")
pv = lambda p: "\\<0.01" if p < .01 else f(p)
# T1 main comparison
rows = []
for g in TG:
    for h in HS:
        q = A[(A.target == g) & (A.h == h)].set_index("model"); m, t, rw = q.loc["ML_sel"], q.loc["Trad_sel"], q.loc["RW"]
        rows.append([TN[g] if h == 1 else "", str(h), str(m.n), f(rw.rmse_bp, 1), f(t.rmse_bp, 1), f(m.rmse_bp, 1), f(m.vs_nochange, 3), f(m.vs_trad_sel, 3), pv(m.dm_p_trad), f(m.vs_trad_hind, 3), pv(m.cw_p)])
    if g != "slope": rows.append("-")
tab("t1", ["目标", "期限（月）", "样本", "利率不变", "传统", "机器学习", "机/不变", "机/传统", "DM p 值", "机/事后最强", "CW p 值"], rows, "left, " + ", ".join(["right"] * 10))
# T2 all models vs no change
S2 = dict(RF_Y="随机森林·收益率", RF_YM="随机森林·加宏观", LGB_Y="LightGBM·收益率", LGB_YM="LightGBM·加宏观")
s = "#table(columns: (auto,) + (1fr,) * 12, align: (x, y) => if x == 0 { left } else { right }, stroke: none, inset: (x: 2.5pt, y: 3.2pt),\n table.hline(stroke: 0.8pt),\n table.header([], " + ", ".join(f"table.cell(colspan: 4, align: center)[{TN[g]}]" for g in TG) + ",\n [期限（月）], " + ", ".join(f"[{h}]" for g in TG for h in HS) + "),\n table.hline(stroke: 0.4pt),\n"
for m in ["AR_level", "ARp_diff", "VAR_PC", "DL_AR", "DL_VAR", "DL_shift", "Slope_reg", "Macro_factor", "Trad_avg", "Trad_sel", "-", "Ridge", "RF_Y", "RF_YM", "LGB_Y", "LGB_YM", "ML_avg", "ML_sel"]:
    if m == "-": s += " table.hline(stroke: 0.3pt + luma(170)),\n"; continue
    q = A[A.model == m].set_index(["target", "h"]); s += f" [#box[{S2.get(m, NAME[m])}]], " + ", ".join(f"[{f(q.loc[(g, h)].vs_nochange) + star(q.loc[(g, h)].dm_p)}]" for g in TG for h in HS) + ",\n"
open(f"{O}/t2.typ", "w").write(s + " table.hline(stroke: 0.8pt),\n)\n")
# T3 backtest h=1
rows = []
for g in TG:
    for m in ["Long", "RW", "Trad_sel", "ML_sel", "ML_avg", "RF_YM", "LGB_YM"]:
        q = B[(B.target == g) & (B.h == 1) & (B.model == m)].set_index("cost_bp"); x = q.loc[0.5]; z = q.loc[0.0]; o = q.loc[1.0]
        nm = {"RW": "利率不变", "Trad_sel": "传统滚动选择"}.get(m, NAME[m]) if m != "Long" or g != "slope" else "一直做陡"
        rows.append([TN[g] if m == "Long" else "", nm, f(x.ann), f(x.vol), f(z.sharpe), f(x.sharpe), f(o.sharpe), f(x.mdd, 1), "—" if m in ("RW",) else f(x.t_vs_RW), "—" if m in ("Trad_sel",) else f(x.t_vs_Trad_sel)])
    if g != "slope": rows.append("-")
tab("t3", ["标的", "策略", "年化 %", "波动 %", "夏普（0）", "夏普（0.5）", "夏普（1）", "最大回撤 %", "t：对不变", "t：对传统"], rows, "left, left, " + ", ".join(["right"] * 8))
# T4 sub-periods
rows = []
for g in TG:
    for h in HS:
        q = S[(S.target == g) & (S.h == h) & (S.model == "ML_sel")]; rows.append([TN[g] if h == 1 else "", str(h)] + [f(v, 3) for v in q.vs_trad_sel] + [f(v, 3) for v in q.vs_nochange])
    if g != "slope": rows.append("-")
p = list(S.period.unique()); tab("t4", ["目标", "期限"] + [f"对传统 {x}" for x in p] + [f"对不变 {x}" for x in p], rows, "left, " + ", ".join(["right"] * 7))
# T5 leakage
V = pd.read_csv(f"{R}/leak_variants.csv"); K = pd.read_csv(f"{R}/leak_kfold.csv").set_index(["target", "h"]); rows = []
q = lambda c, g, h: V[(V.check == c) & (V.target == g) & (V.h == h) & (V.model == "RF_YM")].iloc[0]
main = A[A.model == "RF_YM"].set_index(["target", "h"])
for g in TG:
    for h in HS: rows.append([TN[g] if h == 1 else "", str(h), f(main.loc[(g, h)].vs_nochange), f(q("delay", g, h).ratio), f(q("shuffle", g, h).ratio), f(q("nopurge", g, h).ratio), f(K.loc[(g, h)].ratio), f(K.loc[(g, h)].rmse_bp, 0)])
    if g != "slope": rows.append("-")
tab("t5", ["目标", "期限", "正式设定", "多滞后一月", "打乱目标", "不剔除重叠", "随机 10 折", "10 折误差（基点）"], rows, "left, " + ", ".join(["right"] * 7))
V = pd.read_csv(f"{R}/leak_averaging.csv"); N = {"month_end": "月末周", "month_average": "整月平均"}
tab("t6", ["数据", "目标", "相邻月变化的自相关", "AR(1) 误差比", "随机森林误差比"], [[N[r.data], TN[r.target], f(r.autocorr), f(r.ar1_ratio, 3), f(r.rf_ratio, 3)] for r in V.itertuples()], "left, left, right, right, right")
print("tables written")
