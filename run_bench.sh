#!/bin/sh
cd "$(dirname "$0")"
( python3 bench.py stale_P2 1000 > results/phase1/log_stale_P2.txt 2>&1; python3 bench.py primary 1000 > results/phase1/log_primary.txt 2>&1; python3 bench.py scale50_P2 200 > results/phase1/log_scale50.txt 2>&1 ) &
( python3 bench.py stale_P1 1000 > results/phase1/log_stale_P1.txt 2>&1; python3 bench.py scale25_P2 1000 > results/phase1/log_scale25.txt 2>&1; python3 bench.py scale100_P2 60 > results/phase1/log_scale100.txt 2>&1 ) &
wait
python3 bench_libsize.py > results/phase1/log_libsize.txt 2>&1
echo ALL_DONE > results/phase1/bench.done
