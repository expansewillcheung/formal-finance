#!/usr/bin/env bash
# Rebuilds every result, chart, table and the paper from data/raw. About 25 minutes on 4 cores.
set -e; cd "$(dirname "$0")/code"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 data.py; python3 test_no_lookahead.py
printf '%s\n' "1 main trad" "3 main trad" "6 main trad" "12 main trad" \
  "12 main ml" "6 main ml" "3 main ml" "1 main ml" \
  "12 delay" "6 delay" "3 delay" "1 delay" "12 shuffle" "6 shuffle" "3 shuffle" "1 shuffle" \
  "12 nopurge" "6 nopurge" "3 nopurge" | xargs -P4 -L1 python3 run_forecasts.py
python3 evaluate.py; python3 leakage.py variants & python3 leakage.py kfold & python3 leakage.py averaging & wait
python3 backtest.py; python3 tables.py; python3 figures.py
cd ../paper && cat part[1-5].typ > paper.typ && python3 -c "import typst; typst.compile('paper.typ', output='paper.pdf', root='..')"
