#!/bin/sh
# 从 data/ 重建全部结果、图、表和论文。约 3 分钟，4 核。
set -e; cd "$(dirname "$0")"; mkdir -p results figures paper/tables
r(){ python3 code/$1.py $2 > results/log_$1${2:+_$2}.txt; }
python3 code/build_monthly.py --test
r data; r pilot                                   # 后面几步要用 pilot 和 events_product 的输出
r events_product; r posthoc & r extra & r final_checks & wait
r exit_only & r holdout & r referee & wait
r diagnose B & r diagnose C & r diagnose BC & r check_holdout & wait
r check_exit; python3 code/tables.py; python3 code/figures.py
python3 code/check_claims.py
cd paper && python3 -c "import typst; typst.compile('paper.typ', output='paper.pdf', root='..')"
