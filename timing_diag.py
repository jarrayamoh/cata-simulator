"""Timing diagnostic: one logged run in a fresh single process (nothing else running), garbage collector on or off.
Usage: python timing_diag.py <scenario> <policy> <seed> <gc:on|off> [out.jsonl]
Prints the record; with out.jsonl, also appends it there (the archived output is results/r4/timing_diag.jsonl)."""
import sys, gc, json
import r4
scn, pol, seed, g = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
if g == 'off':
    gc.disable()
r = r4.job(('diag', scn, pol, seed, 1.0, None, True, False))
rec = {'scenario': scn, 'policy': pol, 'seed': seed, 'gc': g} | {k: round(float(r[k]), 4) for k in
       ('charge_mean', 'time_mean', 'time_p50', 'time_p95', 'time_p99')}
print(json.dumps(rec))
if len(sys.argv) > 5:
    open(sys.argv[5], 'a').write(json.dumps(rec) + '\n')
