"""r1 (review M9): separate system size M from library size in the cost of exhaustive evaluation.

For each captured system size, 100 decisions (stratified across seeds, as in bench.py) are evaluated exactly with
every pool truncated to its first n_cap rows of the fixed permutation (n_cap in CAPS, or the full pool), so the
same M is timed at several library sizes and the same library size at several M.
Usage: python bench_libsize.py -> results/phase1/bench_libsize.csv
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np, pandas as pd
import estimators as es
from bench import pick_decisions, timed

OUT = 'results/phase1'
CAPS = [500, 2000, 8000, None]
rows = []
for name in ('stale_P2', 'scale25_P2', 'scale50_P2', 'scale100_P2'):
    z = np.load(f'{OUT}/decisions_{name}.npz')
    pools = es.permuted([z[f'pool_{i}'] for i in range(len(z['keys']))]); beta = float(z['beta'])
    M = z['speed'].shape[1]
    for cap in CAPS:
        pc = [p if cap is None else p[:cap] for p in pools]
        for i in pick_decisions(z, 100 if M <= 50 else 40):
            pid = z['pool_id'][i]
            _, us = timed(lambda: es.exact_vec(tuple(z['task'][i]), float(z['t'][i]), z['cache'][i], z['qn'][i],
                                               z['speed'][i], pc, pid, beta), 3 if M <= 25 else 1)
            rows.append(dict(scenario=name, M=M, cap=cap or 0, rows=int(sum(len(pc[p]) for p in pid)), us=us))
    print(name, flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/bench_libsize.csv', index=False)
