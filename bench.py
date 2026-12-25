"""Phase 1 offline benchmark on captured decision states.

For every decision: exact risk J (ground truth of the empirical model) and, for each estimator configuration, the
measured time (median of REPEAT calls, perf_counter_ns, single-threaded BLAS), the chosen node, the model-relative
regret J[chosen] - min J, and work counters. Tree construction is offline and timed separately.

Usage: python bench.py <scenario> [n_decisions]   -> results/phase1/bench_<scenario>.csv, trees_<scenario>.json
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time
import numpy as np, pandas as pd
import estimators as es

OUT = 'results/phase1'
KS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
EPS = [0.0, 0.01, 0.05, 0.1]
LEAVES = [16, 64]
REPEAT = 3
ZS = [2.0, 3.0, 4.0]


def timed(fn, repeat):
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter_ns(); r = fn(); ts.append(time.perf_counter_ns() - t0)
    return r, float(np.median(ts)) / 1e3          # microseconds


def pick_decisions(z, n):
    """r1 (review M1): a seeded random subset, stratified by seed (equal share per seed), in place of the first n."""
    seeds = z['seed']; rng = np.random.default_rng(20261222)
    if n >= len(seeds):
        return np.arange(len(seeds))
    us = np.unique(seeds); per = [n // len(us) + (k < n % len(us)) for k in range(len(us))]
    idx = [rng.choice(np.flatnonzero(seeds == s), min(m, int((seeds == s).sum())), replace=False) for s, m in zip(us, per)]
    return np.sort(np.concatenate(idx))


def true_loss(task, truec, beta, miss_tol):
    a, D, d = task[0], task[4], task[5]
    return (truec - a) / d + beta * (truec > D + miss_tol)


def main(name, n_dec=None):
    z = np.load(f'{OUT}/decisions_{name}.npz')
    pools = [z[f'pool_{i}'] for i in range(len(z['keys']))]
    beta, mtol = float(z['beta']), float(z['miss_tol'])
    M = z['speed'].shape[1]
    sel = pick_decisions(z, len(z['t']) if n_dec is None else n_dec)
    repeat = REPEAT if M <= 25 else 1
    global LEAVES, EPS
    if M >= 50:                               # large systems: fewer progressive settings to keep the run time bounded
        LEAVES, EPS = [64], [0.0, 0.05]
    trees, tinfo = {}, {}
    for lf in LEAVES:
        t0 = time.perf_counter()
        trees[lf] = [es.Tree(p, leaf=lf) for p in pools]
        tinfo[lf] = dict(build_s=time.perf_counter() - t0, blocks=int(sum(len(T.n) for T in trees[lf])),
                         rows=int(sum(len(p) for p in pools)))
    t0 = time.perf_counter(); ppools = es.permuted(pools); tinfo['perm_build_s'] = time.perf_counter() - t0
    json.dump(tinfo, open(f'{OUT}/trees_{name}.json', 'w'), indent=1)
    rows = []
    for i in sel:
        task = tuple(z['task'][i]); t = float(z['t'][i]); cache = z['cache'][i]; qn = z['qn'][i]; pid = z['pool_id'][i]
        speed = z['speed'][i]; key = [int(z['seed'][i]), int(z['task_id'][i]), 0]
        TL = true_loss(task, z['truec'][i], beta, mtol); tl_or = float(TL.min())
        common = dict(dec=int(i), seed=int(z['seed'][i]), tl_oracle=tl_or)
        J, us = timed(lambda: es.exact_vec(task, t, cache, qn, speed, pools, pid, beta), repeat)
        jstar = int(np.argmin(J)); Jmin = J[jstar]
        nsc = int(sum(len(pools[p]) for p in pid))
        gap2 = float(np.sort(J)[1] - Jmin) if len(J) > 1 else np.nan
        common['gap2'] = gap2
        rows.append(dict(method='exact', param=0, us=us, choice=jstar, regret=0.0, work=nsc, tl=float(TL[jstar]),
                         **common))
        for K in KS:
            Jk, us = timed(lambda: es.fixed_k(task, t, cache, qn, speed, pools, pid, beta, K, key), repeat)
            j = int(np.argmin(Jk))
            r = dict(method='fixedK', param=K, us=us, choice=j, regret=float(J[j] - Jmin), work=K * M,
                     tl=float(TL[j]), **common)
            if K == 32:
                r['replay_ok'] = int(j == int(z['choice_rc'][i]))
            rows.append(r)
        for lf in LEAVES:
            for eps in EPS:
                st = {}
                (j, L, U), us = timed(lambda: es.progressive(task, t, cache, qn, speed, trees[lf], pid, beta, eps, st), repeat)
                assert np.all(L <= J + 1e-9) and np.all(J <= U + 1e-9) and J[j] - Jmin <= st['G'] + 1e-9
                rows.append(dict(method=f'prog_leaf{lf}', param=eps, us=us, choice=j, regret=float(J[j] - Jmin),
                                 work=st['rows'], envelopes=st['envelopes'], stages=st['stages'], cert=st['G'],
                                 stop=st['stop'], tl=float(TL[j]), **common))
        for zz in ZS:
            st = {}
            (j, mu), us = timed(lambda: es.prog_stat(task, t, cache, qn, speed, ppools, pid, beta, zz, 32, st), repeat)
            rows.append(dict(method='prog_stat', param=zz, us=us, choice=j, regret=float(J[j] - Jmin),
                             work=st['rows'], stages=st['stages'], stop=st['stop'],
                             false_elim=int(not st['active'][jstar]), tl=float(TL[j]), **common))
        if len(rows) % 200 < 20:
            print(name, i, flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/bench_{name}.csv', index=False)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
