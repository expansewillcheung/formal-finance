#set document(title: "剔除信息泄漏与交易成本后，美国国债收益率还剩多少可预测性？")
#set page(paper: "a4", margin: (x: 2.3cm, y: 2.4cm), numbering: "1")
#set text(font: ("New Computer Modern", "WenQuanYi Zen Hei"), size: 10.5pt, lang: "zh", region: "cn")
#set par(justify: true, leading: 0.85em, first-line-indent: (amount: 2em, all: true), spacing: 1em)
#set heading(numbering: "1.1")
#show heading: it => block(above: 1.5em, below: 0.9em, it)
#show heading: set text(stroke: 0.25pt)
#show strong: set text(stroke: 0.22pt)
#show heading.where(level: 1): set text(size: 13.5pt)
#show heading.where(level: 2): set text(size: 11.5pt)
#show figure: set block(breakable: false, above: 1.4em, below: 1.4em)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: set text(size: 9.5pt)
#show table: set text(size: 8.3pt)
#show table: set par(first-line-indent: 0pt, justify: false)
#set math.equation(numbering: "(1)")
#show link: set text(fill: rgb("#1f5fae"))
#let note(b) = block(above: 0.5em, below: 1.2em, text(size: 8.5pt, fill: luma(80), par(first-line-indent: 0pt, b)))

#align(center)[
  #text(size: 17pt, weight: "bold", stroke: 0.35pt)[剔除信息泄漏与交易成本后，\ 美国国债收益率还剩多少可预测性？]
  #v(0.2em)
  #text(size: 11.5pt)[以最强传统模型为基准的机器学习检验]
  #v(0.6em)
  #text(size: 10pt)[作者：Claude#h(2em) 工作论文，2026 年 12 月 26 日]
]
#v(0.6em)
