"""Summaries of the r4 experiments (descriptive). Reads results/r4/runs.csv and archived results; writes results/r4/s_*.csv."""
import json, os
import numpy as np, pandas as pd

R = 'results/r4'; rng = np.random.default_rng(44)
d = pd.read_csv(f'{R}/runs.csv')
p = json.load(open('results/phase2/plan.json'))
S = json.load(open(f'{R}/selection.json')) if os.path.exists(f'{R}/selection.json') else None


def boot(v, n=20000):
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan, np.nan
    b = rng.choice(v, (n, len(v))).mean(1); return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def paired(A, B, col, f=1.0):
    k = A.index.intersection(B.index); v = (A.loc[k, col] - B.loc[k, col]).values * f
    lo, hi = boot(v); return v.mean(), lo, hi, len(k)


# E1: full-policy cost validation (Phase 2 arms)
e1 = d[d.exp == 'E1'].copy()
Q = 'results/r4/runs_e1q.csv'
if len(e1) and os.path.exists(Q):
    # r4 fix: dispatcher queue-wait percentile from the corrected rerun (same deterministic runs)
    q = pd.read_csv(Q)[['scenario', 'policy', 'seed', 'qwait_p99_ms', 'DMR']].rename(columns={'qwait_p99_ms': 'qw', 'DMR': 'DMR_q'})
    e1 = e1.drop(columns=['qwait_p99_ms']).merge(q, on=['scenario', 'policy', 'seed'], how='left').rename(columns={'qw': 'qwait_p99_ms'})
    open(f'{R}/s_E1q_repro.txt', 'w').write(f"{int(np.isclose(e1.DMR, e1.DMR_q, rtol=1e-12).sum())} of {len(e1)} E1 reruns for the queue-wait fix reproduce the first-pass DMR\n")
if len(e1):
    g = e1.groupby(['scenario', 'policy']).agg(
        n=('seed', 'size'), charge=('charge_mean', 'mean'), time=('time_mean', 'mean'), charge_p50=('charge_p50', 'mean'),
        time_p50=('time_p50', 'mean'), charge_p95=('charge_p95', 'mean'), time_p95=('time_p95', 'mean'),
        charge_p99=('charge_p99', 'mean'), time_p99=('time_p99', 'mean'), cold_time=('cold_time_mean', 'mean'),
        cold_charge=('cold_charge_mean', 'mean'), warm_time=('warm_time_mean', 'mean'), warm_charge=('warm_charge_mean', 'mean'),
        r_q0_0=('ratio_q0_0', 'mean'), r_q0_1to3=('ratio_q0_1to3', 'mean'), r_q0_4p=('ratio_q0_4p', 'mean'),
        neg=('neg_raw', 'sum'), decisions=('n_decisions', 'sum'), util=('sched_util', 'mean'),
        backlog_peak=('backlog_peak', 'mean'), backlog_end=('backlog_end', 'mean'), qwait_p99=('qwait_p99_ms', 'mean'),
        compute_util=('compute_util', 'mean'), reserved_occ=('reserved_occ', 'mean')).reset_index()
    g['ratio'] = g.time / g.charge
    g.to_csv(f'{R}/s_E1.csv', index=False)
    # reproduction of the archived confirmation rows
    C = pd.read_csv('results/phase2/confirm.csv'); C['scenario'] = 'p2:' + C.scenario
    m = e1.merge(C, on=['scenario', 'policy', 'seed'], suffixes=('', '_c'))
    open(f'{R}/s_E1_repro.txt', 'w').write(f"{int(np.isclose(m.DMR, m.DMR_c, rtol=1e-12).sum())} of {len(m)} E1 runs reproduce the archived confirmation DMR\n")

# E2: factorial
e2 = d[d.exp == 'E2']
if len(e2):
    g = e2.groupby(['M', 'scenario', 'cap', 'policy']).agg(n=('seed', 'size'), DMR=('DMR', 'mean'), util=('sched_util', 'mean'),
                                                           sat=('sched_util', lambda x: int((x >= 0.99).sum())),
                                                           charge=('charge_mean', 'mean'), time=('time_mean', 'mean'),
                                                           qwait=('queue_wait_ms', 'mean'), p99=('p99_rt', 'mean'),
                                                           backlog_peak=('backlog_peak', 'mean'), N=('N', 'mean')).reset_index()
    g['rho'] = g.scenario.str.extract(r'rho([0-9.]+)').astype(float)
    g.to_csv(f'{R}/s_E2.csv', index=False)

# E3: mechanism (paired with archived pilot arms on the same seeds)
e3 = d[d.exp == 'E3']
if len(e3):
    P = pd.read_csv('results/phase1/pilot_r2.csv'); rows = []
    for sc in ('stale_P2', 'scale25_P2'):
        arms = {pol: P[(P.scenario == sc) & (P.policy == pol)].set_index('seed') for pol in ('Risk-K32', 'Risk-K512', 'Empirical-exact')}
        for pol in ('Oracle@base', 'Oracle@exact-cost', 'Exact@base', 'Prog-cert-eps0.05'):
            y = e3[(e3.scenario == f'pl:{sc}') & (e3.policy == pol)].set_index('seed')
            if len(y):
                arms[pol] = y
        ref = arms['Risk-K512']
        for pol, y in arms.items():
            r = dict(scenario=sc, policy=pol, n=len(y), DMR=100 * y.DMR.mean(), util=100 * y.sched_util.mean(),
                     loss=y.mean_loss.mean(), p99=y.p99_rt.mean())
            if pol != 'Risk-K512':
                r.update(zip(['dDMR', 'lo', 'hi', 'np'], paired(y, ref, 'DMR', 100)))
            rows.append(r)
    pd.DataFrame(rows).to_csv(f'{R}/s_E3.csv', index=False)

# E4: controls
if S is not None:
    C = pd.read_csv('results/phase2/confirm.csv'); rows = []
    e4b = d[d.exp == 'E4b']
    for sc in ('M10_P2', 'M10_P2_rho70', 'M25_P2', 'M50_P2'):
        x = C[C.scenario == sc]
        ad = x[x.policy == p['adaptive']].set_index('seed'); bf = x[x.policy == p['best_fixed'][sc]].set_index('seed')
        cand = {'Adaptive': ad, 'Best fixed K': bf, 'Backlog-only': x[x.policy == p['backlog_only']].set_index('seed'),
                'Threshold switch': e4b[(e4b.scenario == f'p2:{sc}') & (e4b.policy == S['thresh'])].set_index('seed'),
                'Utilization feedback': e4b[(e4b.scenario == f'p2:{sc}') & (e4b.policy == S['ufb'])].set_index('seed')}
        for arm, y in cand.items():
            if y.empty:
                continue
            r = dict(scenario=sc, arm=arm, n=len(y), DMR=100 * y.DMR.mean(), util=100 * y.sched_util.mean(), p99=y.p99_rt.mean())
            if arm != 'Best fixed K':
                r.update(zip(['dDMR', 'lo', 'hi', 'np'], paired(y, bf, 'DMR', 100)))
                r.update(zip(['dUtil', 'ulo', 'uhi', '_n1'], paired(y, bf, 'sched_util', 100)))
                r.update(zip(['dP99', 'plo', 'phi', '_n2'], paired(y, bf, 'p99_rt', 1)))
            rows.append(r)
    e4c = d[d.exp == 'E4c']
    if len(e4c):
        names = {p['adaptive']: 'Adaptive', p['backlog_only']: 'Backlog-only', 'Risk-K256': 'K(M) = 256 (interpolated)',
                 p['global_fixed']: 'Global fixed K128', 'Risk-K32': 'K32', S['thresh']: 'Threshold switch', S['ufb']: 'Utilization feedback'}
        ref = e4c[e4c.policy == 'Risk-K256'].set_index('seed')
        for pol, arm in names.items():
            y = e4c[e4c.policy == pol].set_index('seed')
            r = dict(scenario='M35_P2', arm=arm, n=len(y), DMR=100 * y.DMR.mean(), util=100 * y.sched_util.mean(), p99=y.p99_rt.mean())
            if pol != 'Risk-K256':
                r.update(zip(['dDMR', 'lo', 'hi', 'np'], paired(y, ref, 'DMR', 100)))
                r.update(zip(['dUtil', 'ulo', 'uhi', '_n1'], paired(y, ref, 'sched_util', 100)))
                r.update(zip(['dP99', 'plo', 'phi', '_n2'], paired(y, ref, 'p99_rt', 1)))
            rows.append(r)
    pd.DataFrame(rows).to_csv(f'{R}/s_E4.csv', index=False)
    # stress at 50 nodes: r4 arms plus the archived r3 arms
    e4d = d[d.exp == 'E4d']; r3 = pd.read_csv('results/r3/runs.csv'); r3 = r3[r3.part == 'B']; rows = []
    names = {p['adaptive']: 'Adaptive', p['best_fixed']['M50_P2']: 'Tuned K128', 'Risk-K32': 'K32', p['slack_only']: 'Slack-only',
             p['backlog_only']: 'Backlog-only', S['thresh']: 'Threshold switch', S['ufb']: 'Utilization feedback'}
    for f_ in (0.5, 2.0):
        for pol, arm in names.items():
            y = e4d[(e4d.scale == f_) & (e4d.policy == pol)]
            if y.empty:
                y = r3[(r3.scale == f_) & (r3.policy == pol)]
            rows.append(dict(scale=f_, arm=arm, n=len(y), DMR=100 * y.DMR.mean(), util=100 * y.sched_util.mean(),
                             sat=int((y.sched_util >= 0.99).sum())))
    pd.DataFrame(rows).to_csv(f'{R}/s_E4d.csv', index=False)
    e4e = d[d.exp == 'E4e']
    if len(e4e):
        C25 = C[(C.scenario == 'M25_P2') & C.seed.isin(e4e.seed.unique())]; rows = []
        for pol in (p['adaptive'], 'Risk-K512'):
            y = e4e[e4e.policy == pol].set_index('seed'); z = C25[C25.policy == pol].set_index('seed')
            rows.append(dict(policy=pol, n=len(y), DMR_45s=100 * y.DMR.mean(), DMR_15s=100 * z.DMR.mean(),
                             util_45s=100 * y.sched_util.mean(), util_15s=100 * z.sched_util.mean(),
                             backlog_peak_45s=y.backlog_peak.mean(), backlog_end_45s=y.backlog_end.mean()))
        a, b = (e4e[e4e.policy == x].set_index('seed') for x in (p['adaptive'], 'Risk-K512'))
        dd = paired(a, b, 'DMR', 100); za, zb = (C25[C25.policy == x].set_index('seed') for x in (p['adaptive'], 'Risk-K512'))
        d15 = paired(za, zb, 'DMR', 100)
        rows.append(dict(policy='adaptive - K512', n=dd[3], DMR_45s=dd[0], DMR_15s=d15[0]))
        pd.DataFrame(rows).to_csv(f'{R}/s_E4e.csv', index=False)
# drain check over all r4 runs
dr = d.assign(drained=d.last_completion < d.exo_end)
open(f'{R}/s_drain.txt', 'w').write(f"{int(dr.drained.sum())} of {len(dr)} r4 runs drained before the exogenous processes ended\n")
print(open(f'{R}/s_drain.txt').read().strip())
