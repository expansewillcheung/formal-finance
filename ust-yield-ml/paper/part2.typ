#block(inset: (x: 1.2em), {
  set text(size: 9.8pt)
  set par(first-line-indent: 0pt)
  [*摘要*#h(1em)本文检验机器学习能否在样本外赢过最强的传统模型，预测美国 2 年期、10 年期国债收益率和两者利差。评估期为 1997 年至 2026 年，期限为 1、3、6、12 个月。宏观变量只用基本不修订的序列并滞后一个月，训练样本剔除尚未实现的目标值，传统基准由九个模型及其等权组合按过往误差滚动选出。结果分两半。对 2 年期和 10 年期收益率，机器学习在全部八个组合中都不如传统基准，误差高出 1.5% 至 28%。对利差，机器学习比“利率不变”低 3% 至 11%，但相对传统基准的优势缩小到 2% 至 5%，只有 1 个月期限在 5% 水平显著；考虑全部比较之后，整组检验的 $p$ 值为 0.08。利差上的增量主要来自线性的岭回归，而不是树模型。扣除成本后，利差策略在 1 个月期限上的夏普比率为 0.64，高于传统基准的 0.35，但信号再滞后一个月，差异就不再显著；更长期限上没有差别。我们还演示了，同一个随机森林只要换成随机交叉验证，误差就会大幅下降，而这种下降来自信息泄漏。]
  v(0.4em)
  [*关键词*#h(1em)国债收益率；利率期限结构；机器学习；样本外预测；信息泄漏]
  v(0.8em)
  set text(lang: "en")
  [*Abstract*#h(1em)We ask whether machine learning beats the best traditional model in forecasting US Treasury yields out of sample. Targets are the 2-year yield, the 10-year yield and their spread, at horizons of 1 to 12 months, evaluated from 1997 to 2026. Macro predictors are restricted to essentially unrevised series, unrealised targets are purged from training, and the benchmark is chosen in real time from nine traditional models and their average. For the 2-year and 10-year yields, machine learning loses to the benchmark at every horizon. For the spread it cuts root mean squared error by 3 to 11 percent relative to no change, but only by 2 to 5 percent relative to the traditional benchmark, a gap that is significant at the one-month horizon alone; the data-snooping-adjusted $p$-value over all comparisons is 0.08. The gain comes mainly from ridge regression, a linear model, rather than from tree ensembles. Net of costs, the one-month spread strategy earns a Sharpe ratio of 0.64 against 0.35 for the traditional benchmark, but the difference is no longer significant once signals are delayed by a further month.]
})
#v(0.8em)

= 引言

预测国债收益率有一个出了名难赢的对手：什么都不做，直接假设利率不变。Duffee @duffee2002 发现标准仿射模型的预测不如随机游走；Diebold 和 Li @dl2006 的动态 Nelson-Siegel 模型在 1994 至 2000 年的 12 个月期限上明显胜出，但那段样本只有七年。近年的研究转向机器学习。Bianchi 等 @bbt2021 用极端树和神经网络得到了较强的债券超额收益可预测性，随后的勘误 @bbht2021 纠正了一处使用未来信息的问题，修正后样本外表现下降，但作者认为仍然显著。Kang @kang2026 用随机森林预测收益率曲线，发现改进集中在短端和利差，中长端大致与随机游走持平。

这类结果的分歧，往往不在模型，而在检验方式。本文把重点放在检验上，问三个具体问题：

+ 如果基准不是“利率不变”，而是当时能选出的最强传统模型，机器学习还剩多少优势？
+ 如果严格剔除未来信息，可预测性还剩多少？泄漏能制造出多大的虚假精度？
+ 剩下的可预测性在扣除交易成本、限制杠杆之后，有没有经济价值？

本文不主张方法上的创新，所用模型和检验都是现成的。我们的贡献是把它们放进同一个事先写定的方案里，用截至 2026 年 11 月的公开数据跑一遍，并公开全部代码和数据。

答案是分裂的。收益率的水平，也就是 2 年期和 10 年期利率往哪走，机器学习没有帮助，反而更差。曲线的斜率则确实有可预测的成分，但传统模型已经能抓到其中一部分（按误差降幅算，约两成到六成），剩下的增量主要由带惩罚的线性回归取得，树模型的非线性没有带来额外好处。

= 相关文献

*传统期限结构预测。* 一类研究直接对收益率或其因子建模，包括 Diebold-Li 模型 @dl2006 和允许长期均值缓慢移动的版本 @vandijk2014。另一类从期限利差中提取信息 @cs1991。

*宏观信息。* Ludvigson 和 Ng @ln2009 发现，从大量宏观序列提取的因子能预测债券超额收益，且超出收益率本身所含的信息。Ghysels 等 @ghysels2018 则指出，一旦改用实时数据，宏观变量的预测力大幅减弱。这正是本文只用基本不修订序列的原因。

*经济价值。* Thornton 和 Valente @tv2012 从资产配置角度检验远期利率的预测力，发现它不能给投资者带来系统性的经济收益。统计上的改进与能赚到的钱，是两件事。

*机器学习。* 如前所述，Bianchi 等 @bbt2021 与 Kang @kang2026 分别从超额收益和收益率曲线两个角度给出了正面但有限的证据。
