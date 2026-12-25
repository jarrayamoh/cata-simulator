"""r2 (review round 2): post hoc analyses on archived results; no new simulation.
1. Mean-based noninferiority sensitivity (R2-1): one-sided paired t test of H0: mean difference >= 0.5 pp, Holm over
   the four tuning scenarios at familywise one-sided alpha = 0.025; simultaneous one-sided Bonferroni upper bound
   mean + t_{n-1, 1-0.025/4} SD / sqrt(n). Labelled post hoc; the declared analysis is unchanged.
-> results/phase2/mean_sensitivity.csv
"""
import json
import numpy as np, pandas as pd
from scipy import stats

p = json.load(open('results/phase2/plan.json')); d = pd.read_csv('results/phase2/confirm.csv')
S = json.load(open('results/phase2/summary.json'))
rows = []
for r in S['primary']:
    sc = r['scenario']; x = d[d.scenario == sc]
    A = x[x.policy == p['adaptive']].set_index('seed').DMR; B = x[x.policy == p['best_fixed'][sc]].set_index('seed').DMR
    v = ((A - B.loc[A.index]) * 100).values; n = len(v); m, sd = v.mean(), v.std(ddof=1)
    t = (m - 0.5) / (sd / np.sqrt(n)); pt = stats.t.cdf(t, n - 1)
    ub = m + stats.t.ppf(1 - 0.025 / 4, n - 1) * sd / np.sqrt(n)
    rows.append(dict(scenario=sc, n=n, mean=m, sd=sd, p_signed_rank_holm=r['p_holm'], p_t=pt, ub_bonf=ub))
ps = np.array([r['p_t'] for r in rows]); o = np.argsort(ps); adj = np.empty(4); run = 0
for k, i in enumerate(o):
    run = max(run, min(1, (4 - k) * ps[i])); adj[i] = run
for r, a in zip(rows, adj):
    r['p_t_holm'] = a; r['ni_mean'] = 'established' if a < 0.025 else 'not established'
out = pd.DataFrame(rows); out.to_csv('results/phase2/mean_sensitivity.csv', index=False)
print(out.round(6).to_string(index=False))
