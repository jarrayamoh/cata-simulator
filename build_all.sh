#!/bin/sh
# (b) Rebuild the whole experiment in a NEW directory with fresh logs. Usage: sh build_all.sh /path/to/new_dir
# The archived plans (Phase 2, r3, r4 and the r4 selection) are copied as immutable inputs together with their
# SHA-256 files, so every confirmation stage verifies them instead of writing new ones; verify_plans.py checks that
# the fresh tuning reproduces the archived selections. Expect about 10-12 hours on two cores. The timing
# diagnostics run one process at a time and append to results/r4/timing_diag.jsonl. Not executed end to end by the author.
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"; DST="$1"
[ -n "$DST" ] || { echo "usage: sh build_all.sh NEW_DIR"; exit 1; }
[ ! -e "$DST" ] || { echo "$DST exists; choose a new directory"; exit 1; }
mkdir -p "$DST/results/phase1" "$DST/results/phase2" "$DST/results/r3" "$DST/results/r4" "$DST/results/r5"
cp "$SRC"/*.py "$SRC"/*.sh "$SRC"/requirements.txt "$SRC"/fig1_offsets.json "$DST"/; cp -r "$SRC/tests" "$DST"/
cp "$SRC"/results/frozen_*.json "$DST/results/"
cp "$SRC"/results/phase2/plan.json* "$DST/results/phase2/"
cp "$SRC"/results/r3/plan.json* "$DST/results/r3/"
cp "$SRC"/results/r4/plan.json* "$SRC"/results/r4/selection.json* "$DST/results/r4/"
cp "$SRC"/results/r5/plan.json* "$DST/results/r5/"
cd "$DST"
python3 -m pytest -q tests
python3 capture.py
sh run_bench.sh
python3 fit_costs.py && python3 miss_calibration.py && python3 bench_perm.py
PILOT_OUT=results/phase1/pilot_r2.csv python3 pilot.py
python3 phase2.py tune
python3 verify_plans.py phase2
python3 phase2.py confirm && python3 phase2.py sensitivity && python3 phase2.py analyze && python3 analysis_r2.py
python3 r3_sensitivity.py run && python3 r3_sensitivity.py analyze
python3 r4.py run1
python3 verify_plans.py r4
python3 r4.py run2
python3 r4.py e1q
T=results/r4/timing_diag.jsonl
for g in on off; do python3 timing_diag.py p2:M50_P2 Risk-K128 9401 $g $T; python3 timing_diag.py p2:M25_P2 'Risk-adaptive[B=1000,a=0.02,e=4]' 9401 $g $T; done
python3 timing_diag.py p2:M10_P2 Risk-K1024 9401 on $T; python3 timing_diag.py p2:M50_P2 Risk-K512 9401 on $T
python3 r5.py time
python3 r5.py replay
python3 r5.py mech
python3 r5.py stressq
sh regenerate.sh
