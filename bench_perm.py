"""r1 (review M12): statistical progressive sampling across independent permutations.

For 300 decisions per scenario (stratified across seeds, as in bench.py), prog_stat is run with five independent
pool permutations (seeds 2027, 1, 2, 3, 4) for z in {2, 3}. Reported per permutation: agreement with the exact
empirical argmin, false elimination of the exact argmin, model-relative regret and rows read.
Usage: python bench_perm.py -> results/phase1/bench_perm.csv
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np, pandas as pd
import estimators as es
from bench import pick_decisions

OUT = 'results/phase1'
rows = []
for name in ('stale_P2', 'scale25_P2'):
    z = np.load(f'{OUT}/decisions_{name}.npz')
    pools = [z[f'pool_{i}'] for i in range(len(z['keys']))]; beta = float(z['beta'])
    perms = {s: es.permuted(pools, seed=s) for s in (2027, 1, 2, 3, 4)}
    for i in pick_decisions(z, 300):
        task = tuple(z['task'][i]); t = float(z['t'][i]); c = z['cache'][i]; qn = z['qn'][i]; pid = z['pool_id'][i]
        sp = z['speed'][i]
        J = es.exact_vec(task, t, c, qn, sp, pools, pid, beta); js = int(np.argmin(J))
        for s, pp in perms.items():
            for zz in (2.0, 3.0):
                st = {}
                j, _ = es.prog_stat(task, t, c, qn, sp, pp, pid, beta, zz, 32, st)
                rows.append(dict(scenario=name, dec=int(i), perm=s, z=zz, agree=int(J[j] - J[js] <= 1e-12),
                                 false_elim=int(not st['active'][js]), regret=float(J[j] - J[js]), rows=st['rows']))
    print(name, flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/bench_perm.csv', index=False)
