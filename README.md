# formal-finance

用公开数据、预先写定的方案和可以重跑的代码，检验金融里的说法。002 是例外：它用到的 ETF 行情不能转发，仓库只附取数办法。

每项研究是一个独立的文件夹，自带论文、代码、数据、方案和说明。赢了、输了、测不出来，都照实登记。

名字里的 formal 指流程：先定方案，再看结果。这里没有 Lean 之类的形式化证明。

## 研究成果

| 编号 | 研究 | 结论 | 论文 | 核查 |
|---|---|---|---|---|
| 001 | [`ust-yield-ml/`](ust-yield-ml/)<br>机器学习能否预测美国国债利率 | 2 年期和 10 年期全部输给最强传统模型；10 年减 2 年利差误差低 2% 至 5%，优势不牢固 | [PDF](ust-yield-ml/paper/paper.pdf) | [C2](#核查等级) |
| 002 | [`bubble-reversal/`](bubble-reversal/)<br>泡沫快破时，好消息会先失灵吗？能不能拿来交易 | 目前不能。价格替代指标没有预测出大跌；做空规则在留出的 12 只 ETF 上每年赚 6.0%，但不能归功于信号。新闻文本的检验还没做 | [PDF 初稿](bubble-reversal/paper/paper.pdf) | [C0](#核查等级) |

### 001 的主要结果

![机器学习与最强传统模型的误差对比](ust-yield-ml/figures/fig1_headline.png)

机器学习误差 ÷ 最强传统模型误差，低于 1 才算赢。样本外评估为 1997 年至 2026 年：

| 目标 | 1 个月 | 3 个月 | 6 个月 | 12 个月 |
|---|---|---|---|---|
| 2 年期 | 1.015 | 1.030 | 1.100 | 1.132 |
| 10 年期 | 1.021 | 1.059 | 1.185 | 1.281 |
| 10 年减 2 年利差 | **0.977**\* | **0.980** | **0.946** | **0.954** |

\* 单侧 p 值低于 0.05，未做多重比较调整。考虑全部 84 次比较后，整组检验的 p 值是 0.08。

## 浏览这个仓库

| 想做什么 | 看哪里 |
|---|---|
| 读某项研究 | 上表里的文件夹，先看它的 `README.md` |
| 看还有哪些想法、做到哪一步 | [`IDEAS.md`](IDEAS.md) |
| 看改过什么、更正过什么 | [`HISTORY.md`](HISTORY.md) |
| 开始一项新研究 | [`templates/study/`](templates/study/) |

## 想法怎么变成研究

```
想法  →  已立项  →  进行中  →  已完成
              ↘ 放弃（写明原因，不删除）
```

1. **想法：** 在 [`IDEAS.md`](IDEAS.md) 加一行，写清要回答的问题，一句话就够。
2. **已立项：** 把 `templates/study/` 复制成新文件夹，填好 `PROTOCOL.md`，**单独提交一次**。这样提交记录就能证明方案先于结果。
3. **进行中：** 方案若要改，在 `PROTOCOL.md` 末尾追加，并注明是在看到结果之前还是之后，不改写原文。
4. **已完成：** 达到 C1 以上，再登记到上面的成果表，并在 [`HISTORY.md`](HISTORY.md) 记一笔。

编号从想法阶段就分配，不重复使用，放弃的也保留。文件夹用简短的英文小写名，如 `ust-yield-ml`。

## 核查等级

| 等级 | 含义 |
|---|---|
| C0 | 有结果，还没有核查 |
| C1 | 从仓库里的数据和代码能重跑出同样的结果 |
| C2 | C1，并通过防偷看未来检查，做过显著性检验和反向检查 |
| C3 | C2，并有未参与该研究的人独立复核 |

C2 仍可能有错：数据、代码和检查都由同一方完成。目前没有研究达到 C3。

## 结果是怎么产生的

001 和 002 的数据整理、代码、计算、图表和论文由 Claude（Anthropic 的人工智能模型）完成，选题和基准要求由仓库所有者提出。未经同行评审，也没有人逐行复核。

各项研究已知的局限写在各自的 `README.md` 里。

## 版本与引用

已发布的结论不会悄悄改动。更正和撤回都记在 [`HISTORY.md`](HISTORY.md)，旧版本可以从提交记录里找到。引用某项研究时，请用它文件夹里 `README.md` 的 BibTeX，并注明所用的提交。

## 许可证

尚未选定，在此之前保留所有权利。001 的原始数据来自美国政府机构；002 不附原始行情。来源见各研究的 `data/README.md`。

仅供研究，不构成投资建议。

---

**In English.** formal-finance tests claims in finance with public data, protocols fixed in advance and code that can be rerun. Each folder is a self-contained study. Study 001 asks whether machine learning beats the best traditional model at forecasting US Treasury yields: it loses for the 2-year and 10-year yields at every horizon, and wins narrowly on the 10y–2y spread. Study 002 (working draft) asks whether bubbles are close to deflating when good news stops moving prices: with a price-based proxy, not news text, the answer so far is no. Its raw ETF prices cannot be redistributed, so only instructions for obtaining them are included. "Formal" refers to the process; nothing here is a machine-checked proof. The work was produced by Claude, an AI model, and has not been peer reviewed.
