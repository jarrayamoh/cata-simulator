"""Phase 1 system-level pilot: estimators as dispatch policies, charged their measured cost (cata_policies.py).
Pilot seeds 9001+ (disjoint from QACA). Writes results/phase1/pilot.csv (one row per run, upserted by key)."""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
import qaca_sim as q
import experiments as ex
import capture as cp
import cata_policies  # noqa: F401  (registers the policies)

OUT = os.environ.get('PILOT_OUT', 'results/phase1/pilot.csv')
SC = cp.scenarios()
from dataclasses import replace as _rep
SC['primary_b10'] = _rep(SC['primary'], beta=10.0)   # r1 (review M3): primary telemetry with the stale-condition beta
_LIBS = {}


def job(j):
    name, pol, seed = j
    cfg = SC[name]
    if name not in _LIBS:
        _LIBS[name] = q.calibrate(cfg, ex.CAL_SEEDS)
    t0 = time.time()
    r = q.run(cfg, seed, pol, _LIBS[name], log_tasks='full')
    T = r.pop('tasks'); r.pop('bounds', None)
    m = T[:, 11] == 1                                   # measured cohort (arrival in the window)
    tk = T[m].astype(np.float64)
    # r2 (review R2-2): modeled decision charge per measured task, from the run loop's own records: dispatch epoch
    # minus dispatcher start minus query wait minus the fixed dispatch overhead; and the measured CPU time of the
    # same tasks' planning and choice code. Both on the identical cohort.
    charge = tk[:, 3] - (tk[:, 1] + tk[:, 8]) - tk[:, 9] - cfg.dispatch_overhead
    r['charge_ms'] = float(charge.mean() * 1e3); r['charge_p95_ms'] = float(np.quantile(charge, .95) * 1e3)
    r['cpu_cohort_ms'] = float(tk[:, 10].mean() / 1e6); r['cpu_cohort_p95_ms'] = float(np.quantile(tk[:, 10], .95) / 1e6)
    keep = ['N', 'DMR', 'mean_rt', 'p95_rt', 'p99_rt', 'queue_wait_ms', 'sched_util', 'mean_loss', 'bytes_per_task', 'cpu_mean_ms', 'charge_ms', 'charge_p95_ms', 'cpu_cohort_ms',
            'cpu_cohort_p95_ms']
    return dict(scenario=name, M=cfg.n_edge + cfg.n_cloud, policy=pol, seed=seed, wall_s=time.time() - t0,
                **{k: r[k] for k in keep})


def jobs():
    J = []
    base = ['Risk-K32', 'Risk-K128', 'Risk-K512', 'Risk-K2048', 'Empirical-exact', 'Prog-stat', 'Prog-stat-z2']
    for name in ['stale_P2', 'stale_P1', 'primary', 'primary_b10', 'scale25_P2']:
        for s in range(9001, 9011):
            for p in base + ['Prog-cert']:
                J.append((name, p, s))
    for s in range(9001, 9006):
        for p in base:
            J.append(('scale50_P2', p, s))
    return J


if __name__ == '__main__':
    todo = jobs()
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=['scenario', 'policy', 'seed'])
    have = set(zip(done.scenario, done.policy, done.seed))
    todo = [j for j in todo if j not in have]
    todo.sort(key=lambda j: j[0])                 # group by scenario so each worker calibrates few libraries
    print(f'{len(todo)} runs to do', flush=True)
    rows = []
    with Pool(2, maxtasksperchild=40) as p:
        for i, r in enumerate(p.imap_unordered(job, todo, chunksize=1)):
            rows.append(r)
            if len(rows) >= 10 or i == len(todo) - 1:
                cur = pd.read_csv(OUT) if os.path.exists(OUT) else None
                new = pd.DataFrame(rows); rows = []
                out = new if cur is None else pd.concat([cur, new], ignore_index=True)
                out.drop_duplicates(['scenario', 'policy', 'seed'], keep='last').to_csv(OUT + '.tmp', index=False)
                os.replace(OUT + '.tmp', OUT)
                print(f'{i + 1}/{len(todo)}', flush=True)
    open('results/phase1/pilot.done', 'w').write('done\n')
