"""r3 (review round 3, R3-1): predeclared cost-scale sensitivity of the configurations near or beyond saturation.

Stages (python r3_sensitivity.py <stage>):
  plan     write results/r3/plan.json once, hash it (before any run)
  run      verify the hash; run part A and part B -> results/r3/runs.csv
  analyze  -> results/r3/summary_A.csv, summary_B.csv

Part A (Phase 1 pilot arms). For each listed 25- and 50-node configuration, the scale is that configuration's
ratio of mean measured policy time to mean modeled charge in Table 8 (pilot_r2.csv, scenario-policy group means).
It multiplies the Risk-cache base-cost coefficients and the estimator increment, as in the Phase 2 sensitivity; the
fixed 0.1 ms dispatch overhead is not scaled. Same seeds, scenarios and calibration as the pilot. This applies a
per-configuration correction of the modeled cost; it is not a refitted cost model.
Part B (Phase 2, 50 nodes). The declared Phase 2 cost-scale sensitivity (scales 0.5 and 2, first ten confirmation
seeds, adaptive / best fixed = global fixed / K32), extended to the 50-node tuning scenario, which it did not cover.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time, hashlib
import numpy as np, pandas as pd
from multiprocessing import Pool
import qaca_sim as q, experiments as ex, cata_policies as cpol
import pilot as pl, phase2 as p2

OUT = 'results/r3'
A_CONF = {'scale25_P2': ['Risk-K128', 'Risk-K512', 'Risk-K2048', 'Empirical-exact', 'Prog-cert'],
          'scale50_P2': ['Risk-K128', 'Risk-K512', 'Risk-K2048', 'Empirical-exact', 'Prog-stat', 'Prog-stat-z2']}
A_SEEDS = {'scale25_P2': list(range(9001, 9011)), 'scale50_P2': list(range(9001, 9006))}
_LIBS = {}


def job(j):
    part, name, pol, seed, scale = j
    if part == 'B':
        r = p2.job((name, pol, seed, scale)); r['part'] = 'B'; return r
    cfg = pl.SC[name]; cpol.register(pol) if pol.startswith('Risk-K') else None
    if name not in _LIBS:
        _LIBS[name] = q.calibrate(cfg, ex.CAL_SEEDS)
    saved = {k: list(v) for k, v in q.COST_MODEL['Risk-cache'].items() if k in ('plan', 'choose')}
    cpol.COST_SCALE = float(scale)
    for k in saved:
        q.COST_MODEL['Risk-cache'][k] = [c * float(scale) for c in saved[k]]
    t0 = time.time()
    try:
        r = q.run(cfg, seed, pol, _LIBS[name])
    finally:
        q.COST_MODEL['Risk-cache'].update(saved); cpol.COST_SCALE = 1.0
    keep = ['N', 'DMR', 'mean_rt', 'p95_rt', 'p99_rt', 'queue_wait_ms', 'sched_util', 'mean_loss']
    return dict(part='A', scenario=name, policy=pol, seed=seed, scale=scale, wall_s=time.time() - t0,
                **{k: r[k] for k in keep})


def main(stage):
    os.makedirs(OUT, exist_ok=True)
    if stage == 'plan':
        if os.path.exists(f'{OUT}/plan.json'):
            sys.exit('plan exists')
        P = pd.read_csv('results/phase1/pilot_r2.csv')
        g = P.groupby(['scenario', 'policy'])[['cpu_cohort_ms', 'charge_ms']].mean()
        scales = {sc: {pol: float(g.loc[(sc, pol), 'cpu_cohort_ms'] / g.loc[(sc, pol), 'charge_ms']) for pol in pols}
                  for sc, pols in A_CONF.items()}
        p = json.load(open('results/phase2/plan.json'))
        b_arms = sorted({p['adaptive'], p['best_fixed']['M50_P2'], p['global_fixed'], 'Risk-K32'})
        plan = dict(part_A=dict(scales=scales, seeds=A_SEEDS,
                                rule='scale = mean measured policy time / mean modeled charge of the configuration '
                                     '(pilot_r2.csv); applied to Risk-cache base coefficients and estimator increment'),
                    part_B=dict(scenario='M50_P2', arms=b_arms, scales=[0.5, 2.0], seeds=p['seeds'][:10]),
                    analysis=('descriptive: per configuration, mean DMR and dispatcher busy fraction at scale 1 '
                              '(archived pilot / confirmation) and at the sensitivity scale; number of seeds with busy '
                              'fraction >= 0.99; part B: adaptive minus best fixed K, paired mean DMR over the ten '
                              'seeds with a 95% percentile bootstrap interval, at each scale. No hypothesis test.'),
                    written_at=time.strftime('%Y-%m-%d %H:%M:%S %Z'), simulator=q.SIM_VERSION)
        txt = json.dumps(plan, indent=1); open(f'{OUT}/plan.json', 'w').write(txt)
        h = hashlib.sha256(txt.encode()).hexdigest(); open(f'{OUT}/plan.json.sha256', 'w').write(h + '  plan.json\n')
        open(f'{OUT}/plan_log.txt', 'a').write(f"{plan['written_at']}  r3 sensitivity plan written, sha256 {h}\n")
        print(txt); print(h)
    elif stage == 'run':
        txt = open(f'{OUT}/plan.json').read(); h = hashlib.sha256(txt.encode()).hexdigest()
        assert open(f'{OUT}/plan.json.sha256').read().split()[0] == h, 'hash mismatch'
        open(f'{OUT}/plan_log.txt', 'a').write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}  run started, sha256 {h}\n")
        p = json.loads(txt)
        jobs = [('A', sc, pol, s, p['part_A']['scales'][sc][pol]) for sc in A_CONF for pol in A_CONF[sc]
                for s in p['part_A']['seeds'][sc]]
        jobs += [('B', 'M50_P2', pol, s, f) for f in p['part_B']['scales'] for pol in p['part_B']['arms']
                 for s in p['part_B']['seeds']]
        rows = []
        with Pool(2, maxtasksperchild=40) as pool:
            for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
                rows.append(r)
                if i % 10 == 9 or i == len(jobs) - 1:
                    pd.DataFrame(rows).to_csv(f'{OUT}/runs.csv', index=False); print(f'{i + 1}/{len(jobs)}', flush=True)
        open(f'{OUT}/plan_log.txt', 'a').write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}  run finished, {len(rows)} runs\n")
    elif stage == 'analyze':
        analyze()


def analyze():
    p = json.load(open(f'{OUT}/plan.json')); d = pd.read_csv(f'{OUT}/runs.csv'); rng = np.random.default_rng(3)
    P = pd.read_csv('results/phase1/pilot_r2.csv'); rows = []
    for sc, pols in A_CONF.items():
        for pol in pols:
            o = P[(P.scenario == sc) & (P.policy == pol)].set_index('seed'); n = d[(d.part == 'A') & (d.scenario == sc) & (d.policy == pol)].set_index('seed')
            k = o.index.intersection(n.index)
            rows.append(dict(scenario=sc, policy=pol, scale=p['part_A']['scales'][sc][pol], seeds=len(k),
                             dmr_1=100 * o.loc[k, 'DMR'].mean(), dmr_s=100 * n.loc[k, 'DMR'].mean(),
                             util_1=100 * o.loc[k, 'sched_util'].mean(), util_s=100 * n.loc[k, 'sched_util'].mean(),
                             sat_1=int((o.loc[k, 'sched_util'] >= 0.99).sum()), sat_s=int((n.loc[k, 'sched_util'] >= 0.99).sum()),
                             dmr_s_min=100 * n.loc[k, 'DMR'].min(), dmr_s_max=100 * n.loc[k, 'DMR'].max()))
    pd.DataFrame(rows).to_csv(f'{OUT}/summary_A.csv', index=False)
    C = pd.read_csv('results/phase2/confirm.csv'); pl2 = json.load(open('results/phase2/plan.json')); rows = []
    ad, bf = pl2['adaptive'], pl2['best_fixed']['M50_P2']; seeds = p['part_B']['seeds']
    for f in [1.0] + p['part_B']['scales']:
        x = C[(C.scenario == 'M50_P2') & C.seed.isin(seeds)] if f == 1.0 else d[(d.part == 'B') & (d.scale == f)]
        A = x[x.policy == ad].set_index('seed'); B = x[x.policy == bf].set_index('seed'); K = x[x.policy == 'Risk-K32'].set_index('seed')
        v = 100 * (A.DMR - B.DMR.loc[A.index]).values; bs = rng.choice(v, (100000, len(v))).mean(1)
        rows.append(dict(scale=f, seeds=len(v), dmr_adaptive=100 * A.DMR.mean(), dmr_bestK=100 * B.DMR.mean(),
                         dmr_k32=100 * K.DMR.mean(), diff=v.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                         util_adaptive=100 * A.sched_util.mean(), util_bestK=100 * B.sched_util.mean(),
                         util_k32=100 * K.sched_util.mean()))
    pd.DataFrame(rows).to_csv(f'{OUT}/summary_B.csv', index=False)
    print(pd.read_csv(f'{OUT}/summary_A.csv').round(2).to_string(index=False))
    print(pd.read_csv(f'{OUT}/summary_B.csv').round(2).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1])
