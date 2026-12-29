#!/bin/sh
# 不需要行情也能跑：由 results/ 重建论文表格，核对正文每个数字，再排版论文。约 10 秒。
set -e; cd "$(dirname "$0")"
python3 code/tables.py
python3 code/check_claims.py
python3 -c "import typst; typst.compile('paper/paper.typ', output='paper/paper.pdf', root='.')"
