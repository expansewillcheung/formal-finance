# formal-finance

**把金融里常听到的说法，写成能被推翻的检验，再公布结果。** 赢了、输了、测不出来，都照实登记。

每项研究是一个独立的文件夹，自带论文、代码、数据说明和预先写定的方案。
*[English summary](#in-english)*

## 研究成果

| 编号 | 问题 | 回答 | 论文 | 核查 |
|---|---|---|---|---|
| **001** | [机器学习能预测美国国债利率吗？](ust-yield-ml/) | **大多不能。** 2 年期和 10 年期全部输给最强传统模型；10 年减 2 年利差误差低 2% 至 5%，优势不牢固 | [PDF](ust-yield-ml/paper/paper.pdf) | [C2](#核查等级) |
| **002** | [泡沫快破时，好消息会先失灵吗？](bubble-reversal/) | **没有证据。** 用 80 家公司 1,961 次真实财报检验，好消息失灵的股票随后并不更差，照它退出每年少赚 8.7 个百分点 | [PDF](bubble-reversal/paper/paper.pdf) | [C0](#核查等级) |

**001 一图看懂：** 纵轴是误差除以“利率不变”的误差，越低越好。前两格里，机器学习（蓝）几乎都比传统模型（橙）高；只有最右一格更低。

![机器学习与传统模型的预测误差](ust-yield-ml/figures/fig1_headline.png)

**002 一图看懂：** 如果好消息失灵真是退潮信号，左图的点应当在 0 的左边，右图的蓝线应当在橙线上面。两样都没有出现。

![好消息失灵之后的超额收益，以及照它退出的累计收益](bubble-reversal/figures/fig4_earnings.png)

## 自己跑一遍

```bash
git clone https://github.com/expansewillcheung/formal-finance.git
cd formal-finance

# 001：数据齐全，从原始数据重跑全部结果，约 23 分钟
cd ust-yield-ml && pip install -r requirements.txt && ./run_all.sh && cd ..

# 002：不需要行情，核对论文里的每个数字并重新排版，约 10 秒
cd bubble-reversal && pip install -r requirements.txt && sh check.sh
```

002 的行情和财报日历不能转发。想从头重跑，按 [它的数据说明](bubble-reversal/data/README.md) 自备数据。

## 规矩

1. **先写方案，再看结果。** 每项研究的 `PROTOCOL.md` 写明问题、基准和判定标准。要改就在末尾追加，注明是在看到结果之前还是之后。
2. **试过多少次，全部列出。** 不只报最好看的那一个。
3. **基准要够强。** 赢过随手挑的对手不算赢。
4. **说错了就公开更正。** 更正和撤回记在 [`HISTORY.md`](HISTORY.md)，旧版本留在提交记录里。

名字里的 formal 指这套流程。这里没有 Lean 之类的形式化证明。

## 核查等级

| 等级 | 含义 |
|---|---|
| C0 | 有结果，但外人还不能只靠这个仓库重跑 |
| C1 | 用仓库里的数据和代码能重跑出同样的结果 |
| C2 | C1，并通过防偷看未来检查，做过显著性检验和反向检查 |
| C3 | C2，并有未参与该研究的人独立复核 |

目前没有研究达到 C3。002 在本地做过 C2 要求的检查，但原始行情不能公开，所以只登记为 C0。

## 浏览这个仓库

| 想做什么 | 看哪里 |
|---|---|
| 读某项研究 | 上表里的文件夹，先看它的 `README.md` |
| 看还有哪些想法、做到哪一步 | [`IDEAS.md`](IDEAS.md) |
| 看改过什么、更正过什么 | [`HISTORY.md`](HISTORY.md) |
| 开始一项新研究 | [`templates/study/`](templates/study/) |

<details>
<summary><b>想法怎么变成研究</b></summary>

```
想法  →  已立项  →  进行中  →  已完成
              ↘ 放弃（写明原因，不删除）
```

1. **想法：** 在 [`IDEAS.md`](IDEAS.md) 加一行，写清要回答的问题，一句话就够。
2. **已立项：** 把 `templates/study/` 复制成新文件夹，填好 `PROTOCOL.md`，**单独提交一次**。这样提交记录就能证明方案先于结果。
3. **进行中：** 按方案做。中途的结果可以先登记到成果表，等级写 C0。
4. **已完成：** 达到 C1 以上，并在 [`HISTORY.md`](HISTORY.md) 记一笔。

编号从想法阶段就分配，不重复使用，放弃的也保留。文件夹用简短的英文小写名，如 `ust-yield-ml`。

</details>

## 谁做的

数据整理、代码、计算、图表和论文由 Claude（Anthropic 的人工智能模型）完成，选题和要求由仓库所有者提出。未经同行评审，也没有人逐行复核。各项研究已知的局限写在各自的 `README.md` 里。

引用某项研究时，请用它文件夹里的 BibTeX，并注明所用的提交。

## 许可证

尚未选定，在此之前保留所有权利。001 的原始数据来自美国政府机构；002 不附原始行情和财报日历。来源见各研究的 `data/README.md`。

仅供研究，不构成投资建议。

---

## In English

**formal-finance turns common claims in finance into tests that could fail, then reports what happened.** Protocols are fixed in advance, every variant tried is counted, and negative results are published like any other.

| Study | Question | Answer |
|---|---|---|
| [001](ust-yield-ml/) | Can machine learning forecast US Treasury yields? | Mostly no. It loses to the best traditional model for the 2-year and 10-year yields at every horizon, and wins narrowly on the 10y–2y spread. |
| [002](bubble-reversal/) | Does good news stop working just before a bubble bursts? | No evidence for it. Across 1,961 earnings announcements by 80 firms, hot stocks that fell on good news did no worse afterwards, and exiting on that signal cost 8.7 points a year. |

Study 001 reruns from the data in this repository. Study 002 uses prices and an earnings calendar that cannot be redistributed, so it ships code, results and instructions instead. "Formal" refers to the process; nothing here is a machine-checked proof. The work was produced by Claude, an AI model, and has not been peer reviewed.
