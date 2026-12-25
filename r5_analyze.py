"""Summaries of the r5 follow-up (descriptive). Reads results/r5/*.csv and the archived r3/r4 runs; writes results/r5/s_*.csv.

Offered decision load (review M4) = measured-window arrival rate x (mean per-decision time + 0.1 ms fixed overhead),
computed once with the modeled charge and once with the isolated measured time; it is distinct from the simulated
dispatcher busy fraction, and the measured-time version is a proxy, not a run."""
import json, os
import numpy as np, pandas as pd

R = 'results/r5'; rng = np.random.default_rng(55)
OVH_MS = 0.1


def boot(v, n=20000):
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan, np.nan
    b = rng.choice(v, (n, len(v))).mean(1); return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def window_s(scn):
    import r4
    c = r4.SCN[scn]; return c.measure


lines = []
# ---------------------------------------------------------------- E5a isolated timing of the factorial cells
if os.path.exists(f'{R}/timing.csv'):
    t = pd.read_csv(f'{R}/timing.csv')
    e2 = pd.read_csv('results/r4/runs.csv'); e2 = e2[e2.exp == 'E2']
    m = t.merge(e2[['scenario', 'policy', 'seed', 'cap', 'DMR', 'charge_mean', 'time_mean']], on=['scenario', 'policy', 'seed', 'cap'],
                suffixes=('', '_r4'))
    lines.append(f"E5a: {int(np.isclose(m.DMR, m.DMR_r4, rtol=0, atol=0).sum())} of {len(m)} isolated runs reproduce the r4 E2 DMR exactly")
    t['lam'] = t.N / t.scenario.map(window_s)
    t['ratio'] = t.time_mean / t.charge_mean
    t['off_charge'] = t.lam * (t.charge_mean + OVH_MS) / 1e3
    t['off_meas'] = t.lam * (t.time_mean + OVH_MS) / 1e3
    g = t.groupby(['scenario', 'cap', 'policy'])
    a = g.agg(charge=('charge_mean', 'mean'), time=('time_mean', 'mean'), time_sd=('time_mean', 'std'),
              ratio_min=('ratio', 'min'), ratio_max=('ratio', 'max'), p95=('time_p95', 'mean'), p99=('time_p99', 'mean'),
              off_charge=('off_charge', 'mean'), off_meas=('off_meas', 'mean'), busy=('sched_util', 'mean'),
              DMR=('DMR', 'mean')).reset_index()
    a['scale'] = a.time / a.charge
    c2 = e2.groupby(['scenario', 'cap', 'policy']).agg(r4_time=('time_mean', 'mean')).reset_index()
    a = a.merge(c2, on=['scenario', 'cap', 'policy']); a['r4_ratio'] = a.r4_time / a.charge
    a.to_csv(f'{R}/s_E5a.csv', index=False)

# ---------------------------------------------------------------- E5b matched-cost replay vs frozen charges
if os.path.exists(f'{R}/replay.csv'):
    rp = pd.read_csv(f'{R}/replay.csv')
    # frozen-charge rows: the E5a reruns (same charges and outcomes as r4 E2, which E5a reproduces exactly, but with the
    # corrected dispatcher queue-wait percentile and the boundary backlog that the r4 E2 rows lack)
    fz = pd.read_csv(f'{R}/timing.csv')
    rows = []
    for cond, d in (('frozen', fz), ('measured', rp)):
        for (scn, cap, pol), x in d.groupby(['scenario', 'cap', 'policy']):
            x = x.set_index('seed').sort_index()
            k = d[(d.scenario == scn) & (d.cap == cap) & (d.policy == 'Risk-K128')].set_index('seed').sort_index()
            diff = (x.DMR - k.DMR) * 100; lo, hi = boot(diff.values)
            rows.append(dict(scenario=scn, cap=cap, policy=pol, cost=cond, scale=float(x.scale.iloc[0]),
                             DMR=x.DMR.mean() * 100, busy=x.sched_util.mean() * 100, sat=int((x.sched_util >= .99).sum()),
                             n=len(x), d_vs_K128=diff.mean(), lo=lo, hi=hi,
                             backlog_peak=x.backlog_peak.mean(), backlog_boundary=x.backlog_boundary.mean() if 'backlog_boundary' in x else np.nan,
                             qwait_p99_ms=x.qwait_p99_ms.mean()))
    pd.DataFrame(rows).to_csv(f'{R}/s_E5b.csv', index=False)

# ---------------------------------------------------------------- E5c K512 at base charge (mechanism)
if os.path.exists(f'{R}/mech.csv'):
    k = pd.read_csv(f'{R}/mech.csv')
    r4r = pd.read_csv('results/r4/runs.csv'); e3 = r4r[r4r.exp == 'E3'][['scenario', 'policy', 'seed', 'DMR', 'sched_util']]
    pil = pd.read_csv('results/phase1/pilot_r2.csv')
    pil = pil.assign(scenario='pl:' + pil.scenario)[['scenario', 'policy', 'seed', 'DMR', 'sched_util']]
    allp = pd.concat([e3, pil[pil.policy.isin(['Risk-K512'])], k[['scenario', 'policy', 'seed', 'DMR', 'sched_util']]])
    rows = []
    for scn in sorted(k.scenario.unique()):
        X = allp[allp.scenario == scn].pivot_table(index='seed', columns='policy', values='DMR') * 100
        U = allp[allp.scenario == scn].pivot_table(index='seed', columns='policy', values='sched_util') * 100
        for a_, b_ in (('Exact@base', 'K512@base'), ('Oracle@base', 'Exact@base'), ('Oracle@base', 'K512@base'),
                       ('K512@base', 'Risk-K512')):
            dd = (X[a_] - X[b_]).dropna(); lo, hi = boot(dd.values)
            rows.append(dict(scenario=scn, contrast=f'{a_} - {b_}', n=len(dd), mean=dd.mean(), lo=lo, hi=hi,
                             util_a=U[a_].mean(), util_b=U[b_].mean(), dmr_a=X[a_].mean(), dmr_b=X[b_].mean()))
    pd.DataFrame(rows).to_csv(f'{R}/s_E5c.csv', index=False)

# ---------------------------------------------------------------- E5d stress with queue diagnostics
if os.path.exists(f'{R}/stress_q.csv'):
    s = pd.read_csv(f'{R}/stress_q.csv')
    r3 = pd.read_csv('results/r3/runs.csv'); r3 = r3[r3.part == 'B'].assign(scenario='p2:M50_P2')
    r4d = pd.read_csv('results/r4/runs.csv'); r4d = r4d[r4d.exp == 'E4d']
    ref = pd.concat([r3[['scenario', 'policy', 'seed', 'scale', 'DMR']], r4d[['scenario', 'policy', 'seed', 'scale', 'DMR']]])
    m = s.merge(ref, on=['scenario', 'policy', 'seed', 'scale'], suffixes=('', '_arch'))
    lines.append(f"E5d: {int(np.isclose(m.DMR, m.DMR_arch, rtol=0, atol=1e-12).sum())} of {len(m)} stress reruns reproduce the archived DMR "
                 f"({len(s)} reruns in total)")
    a = s.groupby(['scale', 'policy']).agg(DMR=('DMR', 'mean'), busy=('sched_util', 'mean'), sat=('sched_util', lambda v: int((v >= .99).sum())),
                                          n=('DMR', 'size'), backlog_peak=('backlog_peak', 'mean'), backlog_peak_max=('backlog_peak', 'max'),
                                          backlog_boundary=('backlog_boundary', 'mean'), qwait_p99_ms=('qwait_p99_ms', 'mean')).reset_index()
    a['DMR'] *= 100; a['busy'] *= 100
    a.to_csv(f'{R}/s_E5d.csv', index=False)

open(f'{R}/s_checks.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
