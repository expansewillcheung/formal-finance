# 机器学习能预测美国国债利率吗？

**2 年期和 10 年期：不能，多数时候比直接假设“利率不变”还差。10 年减 2 年的利差：能一点，但优势很小，其中一部分老办法也做得到。**

用 1985 年至 2026 年 11 月的公开数据，让机器学习与当时能选出的最强传统模型逐月对决。样本外评估从 1997 年开始，约 350 个月。

[← 返回首页](../README.md) ・ 研究 001

📄 **[论文全文（PDF）](paper/paper.pdf)** ・ 📊 [数据说明](data/README.md) ・ 🔒 [预先写定的方案与改动记录](PROTOCOL.md)

![主要结果](figures/fig1_headline.png)

## 三个结论

**1. 利率往哪走，机器学习输了。** 2 年期和 10 年期、四个期限共八个组合，误差全部高于传统基准，10 年期 12 个月高出 28%。

**2. 曲线变陡还是变平，有一些可预测性。** 误差比“利率不变”低 3% 至 11%，但比最强传统模型只低 2% 至 5%，只有 1 个月期限在 5% 水平显著。考虑全部 84 次比较后，整组检验的 p 值是 0.08。起作用的是线性的岭回归，不是随机森林或 LightGBM。

**3. 检验方式比模型重要得多。** 同一个随机森林，换成随机交叉验证，12 个月的误差就“降低”一半以上，来自信息泄漏。

![信息泄漏](figures/fig4_leakage.png)

## 数字

机器学习误差 ÷ 最强传统模型误差，低于 1 才算赢：

| 目标 | 1 个月 | 3 个月 | 6 个月 | 12 个月 |
|---|---|---|---|---|
| 2 年期 | 1.015 | 1.030 | 1.100 | 1.132 |
| 10 年期 | 1.021 | 1.059 | 1.185 | 1.281 |
| 10 年减 2 年利差 | **0.977**\* | **0.980** | **0.946** | **0.954** |

\* 单侧 p 值低于 0.05。

## 扣掉成本后能赚钱吗

按月调仓，单边成本 0.5 个基点，限制杠杆后的夏普比率：

| 标的 | 机器学习 | 最强传统模型 | 一直做多（或做陡） |
|---|---|---|---|
| 2 年期 | 0.48 | 0.53 | 0.49 |
| 10 年期 | 0.26 | 0.49 | 0.40 |
| 利差 | **0.64** | 0.35 | 0.09 |

利差的优势并不牢固：信号再晚一个月，夏普比率降到 0.51，与传统模型的差异不再显著。

![策略收益](figures/fig5_backtest.png)

<details>
<summary><b>全部模型的成绩单</b></summary>

![全部模型](figures/fig2_all_models.png)

蓝色比“利率不变”更准，橙色更差。

</details>

<details>
<summary><b>分时期的表现</b></summary>

![分时期](figures/fig3_subperiods.png)

</details>

## 怎么比的

- **基准：** 9 个传统模型加它们的等权平均，包括利率不变、AR、VAR、Diebold-Li 及其变体。每个月只看过往误差，滚动选出最强的一个。
- **机器学习：** 岭回归、随机森林、LightGBM，超参数事先固定，不调参，用同一规则滚动选择。
- **防泄漏：** 目标值尚未实现的样本不进训练；宏观数据只用基本不修订的序列，并滞后一个月。
- **检验：** Diebold-Mariano、Clark-West、Reality Check，另有打乱目标和多滞后一个月两项反向检查。

## 重跑

```bash
pip install -r requirements.txt
./run_all.sh
```

4 核电脑实测约 23 分钟。图表和论文需要系统里有文泉驿正黑字体。

| 目录 | 内容 |
|---|---|
| `paper/` | 论文 PDF 与 Typst 源文件 |
| `code/` | 数据处理、模型、检验、回测、作图 |
| `data/raw/` | 从 FRED 页面读取的原始数值 |
| `data/processed/` | 整理后的面板与特征 |
| `results/` | 误差表、显著性、逐月预测值、回测收益 |

## 已知局限

- 原始数据是从 FRED 表格页读取的，每月只取最后一周的均值，不是完整的日度文件。
- 宏观变量只有五个基本不修订的序列，没有用到历史版本数据库。
- 没有测试无套利仿射模型、调查预测和神经网络。
- 三十年只有几轮利率周期，长期限的结论不确定性很大。

## 核查

等级：C2（等级含义见[仓库首页](../README.md#核查等级)）

- [x] 2026-12-26 用 `run_all.sh` 从 `data/raw/` 完整重跑，所有预测值、结果表和图与仓库中的文件逐字节一致
- [x] 打乱未来数据后，330 次预测没有一次改变；覆盖传统模型、岭回归和 LightGBM，没有覆盖随机森林
- [x] 显著性检验，并对全部 84 次比较做整组检验
- [x] 反向检查：打乱目标、信号多滞后一个月、故意泄漏信息
- [x] 2 年期和 10 年期随机重读 FRED 页面上的数值，全部一致；其他序列只检查了合理性
- [ ] 用 FRED 完整文件核对全部数据：脚本写好了，还没有跑过
- [ ] 未参与研究的人独立复核

方案文件与结果在同一次提交中上传，所以提交记录本身不能证明方案在前。

## 引用

```bibtex
@misc{claude2026ustyield,
  author = {Claude},
  title  = {剔除信息泄漏与交易成本后，美国国债收益率还剩多少可预测性？以最强传统模型为基准的机器学习检验},
  year   = {2026},
  month  = dec,
  note   = {工作论文，formal-finance 仓库，研究 001},
  url    = {https://github.com/expansewillcheung/formal-finance/tree/main/ust-yield-ml}
}
```

数据整理、代码、计算和论文由 Claude 完成，未经同行评审。仅供研究，不构成投资建议。

---

**In English.** We test whether machine learning beats the best traditional model, chosen in real time, at forecasting US Treasury yields from 1997 to 2026. It loses for the 2-year and 10-year yields at every horizon. For the 10y–2y spread it cuts errors by 3–11% versus no change but only 2–5% versus the traditional benchmark, and the gain comes from ridge regression rather than tree ensembles. The paper is in Chinese with an English abstract.
