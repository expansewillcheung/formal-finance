"""Charts for the paper and README."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from data import ROOT, panel
fm.fontManager.addfont("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc") if os.path.exists("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc") else None
INK, MUT, GRID = "#191919", "#666666", "#e6e6e6"; BLUE, ORG, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
plt.rcParams.update({"font.family": "WenQuanYi Zen Hei", "font.weight": 500, "axes.unicode_minus": False, "font.size": 11, "text.color": INK, "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": MUT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200})
R, F = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures"); os.makedirs(F, exist_ok=True)
TG = ["y2", "y10", "slope"]; TN = {"y2": "2 年期", "y10": "10 年期", "slope": "10 年减 2 年利差"}; HS = [1, 3, 6, 12]
save = lambda n: (plt.savefig(f"{F}/{n}.png", bbox_inches="tight", facecolor="white"), plt.close())
A = pd.read_csv(f"{R}/accuracy.csv"); S = pd.read_csv(f"{R}/subperiods.csv"); B = pd.read_csv(f"{R}/backtest.csv"); C = pd.read_csv(f"{R}/backtest_returns_h1.csv", index_col=0)

def fig1():                                            # headline: selected ML and selected traditional vs no change
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.5), sharey=True)
    for a, g in zip(ax, TG):
        for m, c, l, off in (("Trad_sel", ORG, "滚动选出的传统模型", -.21), ("ML_sel", BLUE, "滚动选出的机器学习", .21)):
            v = A[(A.target == g) & (A.model == m)].set_index("h").vs_nochange.reindex(HS); x = np.arange(4) + off
            a.vlines(x, 1, v, color=c, lw=2.2); a.plot(x, v, "o", color=c, ms=8, mec="white", mew=1.5, label=l)
            for i, y in zip(x, v): a.annotate(f"{y:.2f}", (i, y), xytext=(0, 8 if y >= .9995 else -16), textcoords="offset points", ha="center", fontsize=8.2, color=INK)
        a.axhline(1, color=INK, lw=1.2); a.set_xticks(range(4), [f"{h} 个月" for h in HS]); a.set_title(TN[g], fontsize=12, color=INK); a.grid(axis="x", visible=False); a.set_xlim(-.6, 3.6); a.set_ylim(.84, 1.38)
    ax[0].set_ylabel("误差 ÷“利率不变”的误差\n（低于 1 才算赢）"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.08)); fig.tight_layout(); save("fig1_headline")

def fig2():                                            # every model, heat table
    order = ["AR_level", "ARp_diff", "VAR_PC", "DL_AR", "DL_VAR", "DL_shift", "Slope_reg", "Macro_factor", "Trad_avg", "Trad_sel", "Ridge", "RF_Y", "RF_YM", "LGB_Y", "LGB_YM", "ML_avg", "ML_sel"]
    nm = ["水平 AR(1)", "差分 AR(p)", "主成分 VAR", "DL-AR", "DL-VAR", "移动终点 DL", "利差回归", "宏观因子回归", "传统等权", "传统滚动选择", "岭回归", "随机森林·收益率", "随机森林·加宏观", "LightGBM·收益率", "LightGBM·加宏观", "机器学习等权", "机器学习滚动选择"]
    P = A.pivot_table(index="model", columns=["target", "h"], values="vs_nochange").loc[order, [(g, h) for g in TG for h in HS]]
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("d", [BLUE, "#f0f0f0", ORG]); fig, a = plt.subplots(figsize=(9.6, 6.6))
    a.imshow(P.values, cmap=cm, norm=matplotlib.colors.TwoSlopeNorm(1, .85, 1.25), aspect="auto"); a.grid(False)
    for i in range(P.shape[0]):
        for j in range(12): a.text(j, i, f"{P.values[i, j]:.2f}", ha="center", va="center", fontsize=9.5, color=INK)
    a.set_xticks(range(12), [f"{h}月" for _ in TG for h in HS]); a.set_yticks(range(len(nm)), nm, color=INK); a.xaxis.tick_top(); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]
    for x in (3.5, 7.5): a.axvline(x, color="white", lw=5)
    a.axhline(9.5, color="white", lw=5)
    for k, g in enumerate(TG): a.text(4 * k + 1.5, -1.45, TN[g], ha="center", fontsize=12, color=INK)
    save("fig2_all_models")

def fig3():                                            # sub-periods, selected ML vs selected traditional
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.4), sharey=True); per = list(S.period.unique())
    for a, g in zip(ax, TG):
        for k, (p, c) in enumerate(zip(per, (BLUE, ORG, AQUA))):
            v = S[(S.target == g) & (S.model == "ML_sel") & (S.period == p)].set_index("h").vs_trad_sel.reindex(HS); a.plot(range(4), v, "-o", color=c, lw=2, ms=7, mec="white", mew=1.3, label=p)
        a.axhline(1, color=INK, lw=1.2); a.set_xticks(range(4), [f"{h} 个月" for h in HS]); a.set_title(TN[g], fontsize=12, color=INK); a.grid(axis="x", visible=False)
    ax[0].set_ylabel("机器学习误差 ÷ 最强传统模型误差\n（低于 1 才算赢）"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.08)); fig.tight_layout(); save("fig3_subperiods")

def fig4():                                            # leakage: honest vs random K-fold
    K = pd.read_csv(f"{R}/leak_kfold.csv"); N = pd.read_csv(f"{R}/leak_variants.csv"); fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.4), sharey=True)
    for a, g in zip(ax, TG):
        z = [("严格滚动", A[(A.target == g) & (A.model == "RF_YM")].set_index("h").vs_nochange, BLUE), ("不剔除重叠样本", N[(N.check == "nopurge") & (N.target == g) & (N.model == "RF_YM")].set_index("h").ratio, AQUA), ("随机 10 折", K[K.target == g].set_index("h").ratio, ORG)]
        for l, v, c in z:
            v = v.reindex(HS); a.plot(range(4), v, "-o", color=c, lw=2, ms=7, mec="white", mew=1.3, label=l); a.annotate(f"{v.iloc[-1]:.2f}", (3, v.iloc[-1]), xytext=(9, -3 if v.iloc[-1] > 1 or v.iloc[-1] < .9 else -12), textcoords="offset points", fontsize=9, color=INK)
        a.axhline(1, color=INK, lw=1.2); a.set_xticks(range(4), [f"{h} 个月" for h in HS]); a.set_title(TN[g], fontsize=12, color=INK); a.grid(axis="x", visible=False); a.set_xlim(-.2, 3.6); a.set_ylim(0, 1.32)
    ax[0].set_ylabel("随机森林误差 ÷“利率不变”误差"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.08)); fig.tight_layout(); save("fig4_leakage")

def fig5():                                            # cumulative return after 0.5 bp
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.4), sharey=True); x = pd.PeriodIndex(C.index, freq="M").to_timestamp()
    for a, g in zip(ax, TG):
        for m, c, l in (("ML_sel", BLUE, "机器学习"), ("Trad_sel", ORG, "最强传统模型"), ("RW", GREY, "只赚持有与滚动收益")): a.plot(x, 100 * C[f"{g}|{m}"].cumsum(), color=c, lw=1.8, label=l)
        a.axhline(0, color=INK, lw=1); a.set_title(TN[g] if g != "slope" else "利差（陡峭化组合）", fontsize=12, color=INK); a.grid(axis="x", visible=False); a.xaxis.set_major_locator(matplotlib.dates.YearLocator(10)); a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax[0].set_ylabel("累计超额收益（%，单利）"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.08)); fig.tight_layout(); save("fig5_backtest")
for f in (fig1, fig2, fig3, fig4, fig5): f()
