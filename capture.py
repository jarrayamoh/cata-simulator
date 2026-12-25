"""Phase 1 (feasibility): capture real dispatcher decision states from the QACA v3.1.3 simulator.

Runs the unchanged Risk-cache policy (K = 32) and, for decisions of tasks that arrive in the measurement window,
records the decision state exactly as the estimators see it: task (a, w, b, o, D, d), decision epoch t, frozen cache
(M x 6), nominal backlog qnom (M) and, per node, the residual pool selected by the stratification and fallback rule.
The pools themselves are saved, so the offline benchmark is self-contained. Pilot seeds 9001+ are disjoint from every
QACA seed range.

r1 (review M1): node speeds and tiers are drawn per seed, so they are stored PER DECISION, together with the task id
(the key of Risk-cache's draws), the node Risk-cache chose, and the counterfactual true completion time on every node
at the dispatch epoch (World.true_completions; offline diagnostics only). The replay test re-derives every recorded
choice from the stored state.

Usage: python capture.py            -> results/phase1/decisions_<scenario>.npz
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time
import numpy as np
from dataclasses import replace
import qaca_sim as q
import experiments as ex

OUT = 'results/phase1'
PILOT_SEEDS = [9001, 9002, 9003, 9004]   # r1: four seeds (was two)
MAX_DEC = 2000                 # decisions kept per scenario (uniform subsample of measured decisions)


def scenarios():
    pr, st = ex.frozen('primary'), ex.frozen('stale')
    s = {'primary': pr, 'stale_P1': replace(st, P=1.0), 'stale_P2': replace(st, P=2.0)}
    for M in (25, 50, 100):
        ne = int(M * 0.8)
        s[f'scale{M}_P2'] = replace(st, P=2.0, n_edge=ne, n_cloud=M - ne, warmup=3, measure=6)
    return s


def pool_key(lib, tier, age, qn):
    """The pool Library.pool would return, identified by its key (same stratification and fallback rule)."""
    a, qq = int(q.age_bin(age)), int(q.q_bin(qn))
    if (tier, a, qq) in lib.full:
        return ('full', tier, a, qq)
    if (tier, a) in lib.ta:
        return ('ta', tier, a)
    return ('t', tier)


def get_pool(lib, key):
    return {'full': lib.full, 'ta': lib.ta, 't': lib.t}[key[0]][key[1:] if key[0] != 't' else key[1]]


class Capture(q.RiskCache):
    name = 'Risk-cache-capture'
    LOG = None

    def choose(self, task, t, view):
        cfg = self.cfg
        if cfg.warmup <= task[0] < cfg.warmup + cfg.measure:
            cache = view.cache.copy(); ages = t - cache[:, 0]; qn = self.qnom(t)
            keys = [pool_key(self.lib, int(self.tr.tier[j]), ages[j], qn[j]) for j in range(self.M)]
            j = super().choose(task, t, view)
            truec = view._w.true_completions(t, task[1], task[2], task[3])
            Capture.LOG.append((np.array(task, float), float(t), cache, qn.copy(), keys, self.tr.speed.copy(),
                                self.tr.tier.copy(), self.task_id, j, truec))
            return j
        return super().choose(task, t, view)


q.POLICIES[Capture.name] = Capture
q.COST_MODEL.setdefault('_alias', {})[Capture.name] = 'Risk-cache'   # charged exactly as Risk-cache


def main():
    os.makedirs(OUT, exist_ok=True)
    only = sys.argv[1:] or None
    for name, cfg in scenarios().items():
        if only and name not in only:
            continue
        t0 = time.time()
        libs = q.calibrate(cfg, ex.CAL_SEEDS)
        lib = libs['base']
        dec = []
        for s in PILOT_SEEDS:
            Capture.LOG = []
            q.run(cfg, s, Capture.name, libs)
            dec += [(s,) + d for d in Capture.LOG]
        rng = np.random.default_rng(12345)
        if len(dec) > MAX_DEC:
            idx = np.sort(rng.choice(len(dec), MAX_DEC, replace=False)); dec = [dec[i] for i in idx]
        keys = sorted({k for d in dec for k in d[5]}, key=str)
        kid = {k: i for i, k in enumerate(keys)}
        arrays = {f'pool_{i}': get_pool(lib, k) for i, k in enumerate(keys)}
        np.savez_compressed(
            f'{OUT}/decisions_{name}.npz',
            seed=np.array([d[0] for d in dec]), task=np.stack([d[1] for d in dec]), t=np.array([d[2] for d in dec]),
            cache=np.stack([d[3] for d in dec]), qn=np.stack([d[4] for d in dec]),
            pool_id=np.array([[kid[k] for k in d[5]] for d in dec], dtype=np.int32),
            speed=np.stack([d[6] for d in dec]), tier=np.stack([d[7] for d in dec]),
            task_id=np.array([d[8] for d in dec]), choice_rc=np.array([d[9] for d in dec]),
            truec=np.stack([d[10] for d in dec]), beta=np.array(cfg.beta), miss_tol=np.array(q.MISS_TOL),
            K=np.array(cfg.K), keys=np.array([json.dumps(k) for k in keys]), **arrays)
        n_rows = np.array([[len(arrays[f'pool_{kid[k]}']) for k in d[5]] for d in dec])
        print(f'{name}: M = {cfg.n_edge + cfg.n_cloud}, {len(dec)} decisions, pools used {len(keys)}, '
              f'scenarios per decision (sum N_j) median {int(np.median(n_rows.sum(1)))}, '
              f'P95 {int(np.quantile(n_rows.sum(1), .95))}, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
