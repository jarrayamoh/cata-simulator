#!/bin/sh
# (c) Reduced smoke workflow in a NEW directory (about 5-10 minutes). Usage: sh smoke_build.sh /path/to/new_dir
# It copies code, plans and the frozen results: per-run rows plus the archived derived summaries that regenerate.sh
# reads without recomputing them (phase2/summary.json, phase2/sensitivity_summary.csv, phase1/cost_fit.json,
# phase1/cost_validation.csv, phase1/miss_calibration_summary.csv); no tables or figures. It then: runs the tests;
# checks that the archived tuning outcomes reproduce the archived selections; runs three short simulations and
# compares each with its archived outcome; regenerates the r2-r5 summaries, the tables and the figures; and checks
# that every regenerated table equals the archived one. Any mismatch exits nonzero. Figures are not compared.
# It does not rerun the experiments; build_all.sh does that (about 10-12 hours on two cores, not executed end to end).
set -e
SRC="$(cd "$(dirname "$0")" && pwd)"; DST="$1"
[ -n "$DST" ] || { echo "usage: sh smoke_build.sh NEW_DIR"; exit 1; }
[ ! -e "$DST" ] || { echo "$DST exists; choose a new directory"; exit 1; }
mkdir -p "$DST/results"
cp "$SRC"/*.py "$SRC"/*.sh "$SRC"/requirements.txt "$SRC"/fig1_offsets.json "$DST"/; cp -r "$SRC/tests" "$DST"/
cp "$SRC"/results/frozen_*.json "$SRC"/results/cost_model.json "$DST/results/"
for d in phase1 phase2 r3; do cp -r "$SRC/results/$d" "$DST/results/"; done
mkdir -p "$DST/results/r4" "$DST/results/r5"
for f in plan.json plan.json.sha256 selection.json selection.json.sha256 plan_log.txt runs.csv runs_e1q.csv timing_diag.jsonl; do
  cp "$SRC/results/r4/$f" "$DST/results/r4/"; done
cp -r "$SRC/results/r4/traces" "$DST/results/r4/"
for f in plan.json plan.json.sha256 plan_log.txt timing.csv replay.csv mech.csv stress_q.csv; do
  cp "$SRC/results/r5/$f" "$DST/results/r5/"; done
[ -d "$SRC/results/manifest" ] && cp -r "$SRC/results/manifest" "$DST/results/"
cd "$DST"
python3 -m pytest -q tests
python3 verify_plans.py phase2
python3 verify_plans.py r4
# one short simulation per kind, each compared exactly with its archived outcome:
# a Phase 2 arm (r4 E1), a factorial cell with a capped library (r5 E5a), a cost-stress scale (r5 E5d)
python3 -c "
import sys, numpy as np, pandas as pd, r4
r4d = pd.read_csv('results/r4/runs.csv'); t5 = pd.read_csv('results/r5/timing.csv'); s5 = pd.read_csv('results/r5/stress_q.csv')
A = 'Risk-adaptive[B=1000,a=0.02,e=4]'
checks = [(('smoke', 'p2:M10_P2', 'Risk-K1024', 9401, 1.0, None, False, False), r4d[(r4d.exp == 'E1') & (r4d.scenario == 'p2:M10_P2') & (r4d.policy == 'Risk-K1024') & (r4d.seed == 9401)]),
          (('smoke', 'fx:M25_rho0.3', 'Empirical-exact', 9501, 1.0, 2000, False, False), t5[(t5.scenario == 'fx:M25_rho0.3') & (t5.policy == 'Empirical-exact') & (t5.seed == 9501) & (t5.cap == 2000)]),
          (('smoke', 'p2:M50_P2', A, 9401, 2.0, None, False, False), s5[(s5.policy == A) & (s5.seed == 9401) & (s5.scale == 2.0)])]
bad = 0
for spec, ref in checks:
    r = r4.job(spec); a = float(ref.DMR.iloc[0]); ok = bool(np.isclose(r['DMR'], a, rtol=1e-13, atol=0)); bad += not ok   # equal to the precision stored in CSV
    print(spec[1], spec[2], 'scale', spec[4], 'DMR', r['DMR'], 'archived', a, 'identical to CSV precision' if ok else 'DIFFERENT')
sys.exit(bad)
"
sh regenerate.sh
diff -r results/tables "$SRC/results/tables" || { echo "regenerated tables DIFFER from the archived tables"; exit 1; }
echo "all regenerated tables identical to the archived tables; figures not compared"
