"""r4 (independent review of r3): narrow mechanism, validation and control experiments. All results descriptive.

Stages (python r4.py <stage>):
  plan     write results/r4/plan.json once and hash it, before any r4 run
  run1     E1 (Phase 2 full-policy cost validation), E2 (factorial), E3 (mechanism), E4a (tuning of new controls)
  select   apply the declared selection rule to E4a; write results/r4/selection.json once and hash it
  run2     E4b (new controls on confirmation seeds), E4c (held-out 35 nodes), E4d (cost stress), E4e (longer window)
  analyze  summaries -> results/r4/*.csv

E1  Phase 2 arms of the frozen plan, four tuning scenarios, confirmation seeds 9401-9403, float64 task logs:
    per-task modeled charge vs measured policy time (cold = first 50 decisions of a run, warm = the rest),
    quantiles, conditional on dispatcher backlog q0; raw negative increments counted; ordered audit traces.
E2  Factorial: M in {25, 50} x per-pool cap {2000, 8000} rows x rho in {0.30, 0.45}; K128, K512, exact; seeds
    9501-9505; windows 5 / 15 s; the cap changes both the risk model and the cost (rows read).
E3  Mechanism (Phase 1 pilot scenarios 10 / 2 s and 25 / 2 s, pilot seeds 9001-9010): true-state one-step oracle
    charged the base cost or exact's modeled cost; exact empirical choice charged the base cost; paired with the
    archived pilot arms (K32, K512, exact). Plus the certified evaluator with eps = 0.05 at 10 / 2 s.
E4a Tuning (seeds 9301-9308, four Phase 2 tuning scenarios): backlog-threshold switch K = Khi if q0 <= theta else 32,
    Khi {512, 2048} x theta {0, 2, 8}; utilization feedback with target {0.2, 0.35, 0.5}. Selection rule (as in
    Phase 2): lowest mean DMR over the four scenarios, ties within 0.1 pp to the lower mean utilization; one setting
    per family.
E4b Selected controls on confirmation seeds 9401-9425, four tuning scenarios (paired with archived arms).
E4c Held-out size: 35 nodes (28 edge, 7 cloud), P = 2 s, rho = 0.45, windows 5 / 15, seeds 9601-9610; arms: frozen
    adaptive, backlog-only, the two selected controls, K(M) = 256 (log-linear interpolation of the tuned K between
    25 nodes (512) and 50 nodes (128), rounded in log2), global K128, K32. Cost coefficients for M = 35 are linearly
    interpolated between the 25- and 50-node fits (explicit, logged).
E4d Cost stress at 50 nodes, scales 0.5 and 2 (base and increments), seeds 9401-9410: slack-only, backlog-only and the
    two selected controls (the archived r3 runs cover adaptive, K128 and K32).
E4e Longer window: 25 nodes, base load, measurement 45 s after 5 s warm-up; adaptive and K512; seeds 9401-9405.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time, hashlib, itertools, math
import numpy as np, pandas as pd
from dataclasses import replace
from multiprocessing import Pool
import qaca_sim as q, experiments as ex, capture as cp, cata_policies as cpol
import pilot as pl, phase2 as p2

OUT = 'results/r4'
WIN = dict(warmup=5.0, measure=15.0)
SCN = {}
SCN.update({f'p2:{k}': v for k, v in p2.SC.items()})
SCN.update({f'pl:{k}': v for k, v in pl.SC.items()})
for M, base in ((25, 'scale25_P2'), (50, 'scale50_P2')):
    for rho in (0.30, 0.45):
        SCN[f'fx:M{M}_rho{rho:g}'] = replace(cp.scenarios()[base], rho=rho, **WIN)
SCN['p2:M35_P2'] = replace(cp.scenarios()['scale25_P2'], n_edge=28, n_cloud=7, **WIN)
SCN['p2:M25_P2_long'] = replace(p2.SC['M25_P2'], warmup=5.0, measure=45.0)
THRESH = [cpol.thresh_variant(k, th) for k, th in itertools.product([512, 2048], [0, 2, 8])]
UFB = [cpol.ufb_variant(u) for u in (0.2, 0.35, 0.5)]
_LIBS = {}
KEEP = ['N', 'DMR', 'mean_rt', 'p95_rt', 'p99_rt', 'queue_wait_ms', 'sched_util', 'compute_util', 'reserved_occ',
        'mean_loss', 'cpu_mean_ms', 'lib_fallback', 'last_completion', 'exo_end']


def libs_for(scn, cap):
    key = (scn, cap)
    if key not in _LIBS:
        base = (scn, None)
        if base not in _LIBS:
            import pickle
            fn = f'{OUT}/calib/{scn.replace(":", "-")}.pkl'     # calibration depends only on the scenario: cache it
            if os.path.exists(fn):
                _LIBS[base] = pickle.load(open(fn, 'rb'))
            else:
                _LIBS[base] = q.calibrate(SCN[scn], ex.CAL_SEEDS)
                os.makedirs(f'{OUT}/calib', exist_ok=True)
                pickle.dump(_LIBS[base], open(fn + f'.{os.getpid()}', 'wb')); os.replace(fn + f'.{os.getpid()}', fn)
        if cap is not None:
            L = dict(_LIBS[base]); L['base'] = cpol.cap_library(L['base'], cap); _LIBS[key] = L
    return _LIBS[key]


def job(spec):
    exp, scn, pol, seed, scale, cap, log, trace = spec
    cfg = SCN[scn]; cpol.register(pol) if pol.startswith(('Risk-', 'Thresh', 'UtilFB')) else None
    libs = libs_for(scn, cap)
    saved = {k: list(v) for k, v in q.COST_MODEL['Risk-cache'].items() if k in ('plan', 'choose')}
    cpol.COST_SCALE = float(scale)
    if scale != 1.0:
        for k in saved:
            q.COST_MODEL['Risk-cache'][k] = [c * float(scale) for c in saved[k]]
    cpol._Est.NEG = [0, 0]; cpol._Est.TRACE = [] if (log or trace) else None
    cpol.AdaptiveKPol.KLOG = []
    t0 = time.time()
    try:
        r = q.run(cfg, seed, pol, libs, log_tasks='full' if log or trace else False)
    finally:
        q.COST_MODEL['Risk-cache'].update(saved); cpol.COST_SCALE = 1.0
    out = dict(exp=exp, scenario=scn, policy=pol, seed=seed, scale=scale, cap=cap if cap else 0,
               M=cfg.n_edge + cfg.n_cloud, wall_s=time.time() - t0, neg_raw=cpol._Est.NEG[1],
               n_decisions=cpol._Est.NEG[0], **{k: r[k] for k in KEEP})
    if log or trace:
        T = r['tasks']; tr = pd.DataFrame(cpol._Est.TRACE, columns=['task', 'K', 'S', 'q0', 'raw_us', 'clamped_us', 'j'])
        df = pd.DataFrame({'task': T[:, 0].astype(int), 'a': T[:, 1], 'D': T[:, 2], 'dispatch': T[:, 3], 'comp': T[:, 4],
                           'node': T[:, 5].astype(int), 'miss': T[:, 6], 'start_minus_a': T[:, 8], 'qwait': T[:, 9],
                           'time_ms': T[:, 10] / 1e6, 'measured': T[:, 11]})
        df['charge_ms'] = (df.dispatch - (df.a + df.start_minus_a) - df.qwait - cfg.dispatch_overhead) * 1e3
        if len(tr):
            df = df.merge(tr, on='task', how='left')
        df['order'] = np.arange(len(df))
        if log:
            w = df[df.measured == 1]; cold = df.order < 50
            out.update(charge_mean=w.charge_ms.mean(), time_mean=w.time_ms.mean(), charge_p50=w.charge_ms.median(),
                       time_p50=w.time_ms.median(), charge_p95=w.charge_ms.quantile(.95), time_p95=w.time_ms.quantile(.95),
                       charge_p99=w.charge_ms.quantile(.99), time_p99=w.time_ms.quantile(.99),
                       cold_time_mean=df[cold].time_ms.mean(), cold_charge_mean=df[cold].charge_ms.mean(),
                       warm_time_mean=df[~cold].time_ms.mean(), warm_charge_mean=df[~cold].charge_ms.mean())
            if 'q0' in w and w.q0.notna().any():
                for lab, m in (('q0_0', w.q0 == 0), ('q0_1to3', (w.q0 >= 1) & (w.q0 <= 3)), ('q0_4p', w.q0 >= 4)):
                    out[f'ratio_{lab}'] = w[m].time_ms.mean() / w[m].charge_ms.mean() if m.any() else np.nan
                    out[f'n_{lab}'] = int(m.sum())
            # dispatcher backlog over the window: tasks arrived and not yet started, sampled at arrivals
            st = (df.a + df.start_minus_a).values; a = df.a.values; wm = df.measured.values == 1
            bl = np.array([((a <= x) & (st > x)).sum() for x in a[wm]])
            Tend = cfg.warmup + cfg.measure   # r5 (review M2): backlog at the window boundary itself
            out['backlog_boundary'] = int(((a <= Tend) & (st > Tend)).sum())
            out.update(backlog_peak=int(bl.max()) if len(bl) else 0, backlog_end=int(bl[-1]) if len(bl) else 0,   # backlog_end: at the last measured arrival
                       backlog_mean=float(bl.mean()) if len(bl) else 0.0,
                       qwait_p99_ms=float(np.quantile(df[wm].start_minus_a, .99) * 1e3) if wm.any() else np.nan,   # r4 fix: dispatcher queue wait (start - a); column 9 is the telemetry query wait
                       querywait_p99_ms=float(np.quantile(df[wm].qwait, .99) * 1e3) if wm.any() else np.nan)
        if trace:
            os.makedirs(f'{OUT}/traces', exist_ok=True)
            df.to_csv(f'{OUT}/traces/{exp}_{scn.replace(":", "-")}_{pol.replace("[", "(").replace("]", ")")}_{seed}.csv'.replace(',', ';'), index=False)
    cpol._Est.TRACE = None
    return out


def run_jobs(jobs, path):
    have = set()
    if os.path.exists(path):
        d0 = pd.read_csv(path)
        have = set(zip(d0.exp, d0.scenario, d0.policy, d0.seed, d0.scale, d0.cap))
    todo = sorted([j for j in jobs if (j[0], j[1], j[2], j[3], j[4], j[5] or 0) not in have],
                  key=lambda j: (j[1], j[5] or 0, j[0], j[2], j[3]))
    print(f'{len(todo)} runs to do', flush=True)
    rows = []
    with Pool(2, maxtasksperchild=400) as pool:
        for i, r in enumerate(pool.imap_unordered(job, todo, chunksize=1)):
            rows.append(r)
            if len(rows) >= 10 or i == len(todo) - 1:
                cur = pd.read_csv(path) if os.path.exists(path) else None
                new = pd.DataFrame(rows); rows = []
                (new if cur is None else pd.concat([cur, new], ignore_index=True)).to_csv(path + '.tmp', index=False)
                os.replace(path + '.tmp', path); print(f'{i + 1}/{len(todo)}', flush=True)


def verify(name):
    txt = open(f'{OUT}/{name}').read(); h = hashlib.sha256(txt.encode()).hexdigest()
    assert open(f'{OUT}/{name}.sha256').read().split()[0] == h, f'{name}: hash mismatch'
    return json.loads(txt), h


def write_once(name, obj):
    if os.path.exists(f'{OUT}/{name}'):
        sys.exit(f'{name} exists; it is written once')
    txt = json.dumps(obj, indent=1); open(f'{OUT}/{name}', 'w').write(txt)
    h = hashlib.sha256(txt.encode()).hexdigest(); open(f'{OUT}/{name}.sha256', 'w').write(f'{h}  {name}\n')
    open(f'{OUT}/plan_log.txt', 'a').write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}  {name} written, sha256 {h}\n")
    print(txt[:3000]); print(h)


def log(msg):
    open(f'{OUT}/plan_log.txt', 'a').write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}  {msg}\n")


def jobs1(P):
    p = json.load(open('results/phase2/plan.json')); J = []
    for sc in p2.TUNE_SC:
        for pol in sorted(set(p2.arms(p, sc).values())):
            for s in P['E1']['seeds']:
                J.append(('E1', f'p2:{sc}', pol, s, 1.0, None, True, sc == 'M25_P2' and s == P['E1']['seeds'][0]))
    for scn in [k for k in SCN if k.startswith('fx:')]:
        for cap in P['E2']['caps']:
            for pol in P['E2']['policies']:
                for s in P['E2']['seeds']:
                    J.append(('E2', scn, pol, s, 1.0, cap, True, False))
    for sc in P['E3']['scenarios']:
        for pol in P['E3']['policies']:
            for s in P['E3']['seeds']:
                J.append(('E3', f'pl:{sc}', pol, s, 1.0, None, False, False))
    for s in P['E3']['seeds']:
        J.append(('E3', 'pl:stale_P2', 'Prog-cert-eps0.05', s, 1.0, None, False, False))
    for sc in p2.TUNE_SC:
        for pol in THRESH + UFB:
            for s in P['E4a']['seeds']:
                J.append(('E4a', f'p2:{sc}', pol, s, 1.0, None, False, False))
    return J


def jobs2(P, S):
    p = json.load(open('results/phase2/plan.json')); J = []
    new = [S['thresh'], S['ufb']]
    for sc in p2.TUNE_SC:
        for pol in new:
            for s in P['E4b']['seeds']:
                J.append(('E4b', f'p2:{sc}', pol, s, 1.0, None, True, False))
    for pol in sorted({p['adaptive'], p['backlog_only'], 'Risk-K256', p['global_fixed'], 'Risk-K32', *new}):
        for s in P['E4c']['seeds']:
            J.append(('E4c', 'p2:M35_P2', pol, s, 1.0, None, True, s == P['E4c']['seeds'][0]))
    for f in (0.5, 2.0):
        for pol in [p['slack_only'], p['backlog_only'], *new]:
            for s in P['E4d']['seeds']:
                J.append(('E4d', 'p2:M50_P2', pol, s, f, None, False, False))
    for pol in (p['adaptive'], 'Risk-K512'):
        for s in P['E4e']['seeds']:
            J.append(('E4e', 'p2:M25_P2_long', pol, s, 1.0, None, True, False))
    return J


def main(stage):
    os.makedirs(OUT, exist_ok=True)
    if stage == 'plan':
        write_once('plan.json', dict(
            E1=dict(seeds=[9401, 9402, 9403]),
            E2=dict(caps=[2000, 8000], policies=['Risk-K128', 'Risk-K512', 'Empirical-exact'], seeds=list(range(9501, 9506))),
            E3=dict(scenarios=['stale_P2', 'scale25_P2'], policies=['Oracle@base', 'Oracle@exact-cost', 'Exact@base'],
                    seeds=list(range(9001, 9011))),
            E4a=dict(seeds=list(range(9301, 9309)), thresh=THRESH, ufb=UFB,
                     rule='per family, lowest DMR averaged over the four tuning scenarios; ties within 0.1 pp go to '
                          'the lower mean dispatcher utilization'),
            E4b=dict(seeds=list(range(9401, 9426))), E4c=dict(seeds=list(range(9601, 9611)), KM=256),
            E4d=dict(seeds=list(range(9401, 9411)), scales=[0.5, 2.0]), E4e=dict(seeds=list(range(9401, 9406))),
            analysis='all descriptive; paired mean differences with 95% percentile bootstrap intervals over seeds; '
                     'no hypothesis tests; no change to the frozen Phase 2 plan or its verdicts',
            simulator=q.SIM_VERSION, doc=__doc__))
    elif stage == 'run1':
        P, h = verify('plan.json'); log(f'run1 started, plan sha256 {h}')
        run_jobs(jobs1(P), f'{OUT}/runs.csv'); log('run1 finished')
    elif stage == 'select':
        P, h = verify('plan.json'); d = pd.read_csv(f'{OUT}/runs.csv'); d = d[d.exp == 'E4a']
        m = d.groupby(['scenario', 'policy'])[['DMR', 'sched_util']].mean().reset_index()
        assert (m.groupby('policy').size() == 4).all()
        sel = {}
        for fam, pols in (('thresh', THRESH), ('ufb', UFB)):
            y = m[m.policy.isin(pols)].groupby('policy')[['DMR', 'sched_util']].mean().reset_index()
            sel[fam] = y[y.DMR <= y.DMR.min() + 0.001].sort_values('sched_util').iloc[0].policy
        sel['tuning_means'] = m.round(6).to_dict('records')
        write_once('selection.json', sel)
    elif stage == 'e1q':
        # r4 analysis fix: rerun the deterministic E1 runs to recompute the dispatcher queue-wait percentile,
        # which the first E1 pass took from the telemetry query-wait column. Written to a separate file.
        P, h = verify('plan.json'); log(f'e1q started (queue-wait metric fix), plan sha256 {h}')
        run_jobs([j[:7] + (False,) for j in jobs1(P) if j[0] == 'E1'], f'{OUT}/runs_e1q.csv'); log('e1q finished')
    elif stage == 'run2':
        P, h = verify('plan.json'); S, h2 = verify('selection.json'); log(f'run2 started, selection sha256 {h2}')
        run_jobs(jobs2(P, S), f'{OUT}/runs.csv'); log('run2 finished')


if __name__ == '__main__':
    main(sys.argv[1])
