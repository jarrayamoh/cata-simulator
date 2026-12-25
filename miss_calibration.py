"""r1 (review M14): calibration of the empirical miss probability at captured decision states.

For the node Risk-cache chose, the exact empirical miss probability (share of its residual pool predicting C > D)
is compared with the counterfactual true miss of that node at the dispatch epoch (World.true_completions).
Reliability by predicted-probability bin, Brier score, and the share of decisions served by a fallback pool.
Usage: python miss_calibration.py -> results/phase1/miss_calibration.csv, miss_calibration_summary.csv
"""
import json
import numpy as np, pandas as pd
import estimators as es

OUT = 'results/phase1'
BINS = [0, .01, .05, .2, .5, .8, 1.0001]
rows, summ = [], []
for name in ('primary', 'stale_P1', 'stale_P2', 'scale25_P2', 'scale50_P2', 'scale100_P2'):
    z = np.load(f'{OUT}/decisions_{name}.npz')
    pools = [z[f'pool_{i}'] for i in range(len(z['keys']))]
    kinds = np.array([json.loads(k)[0] for k in z['keys']]); mtol = float(z['miss_tol'])
    pm, tm, fb = [], [], []
    for i in range(len(z['t'])):
        j = int(z['choice_rc'][i]); p = int(z['pool_id'][i][j]); task = tuple(z['task'][i])
        E = pools[p]
        l1 = es.loss_rows(task, float(z['t'][i]), z['cache'][i][j], z['qn'][i][j], z['speed'][i][j], E, 1.0)
        l0 = es.loss_rows(task, float(z['t'][i]), z['cache'][i][j], z['qn'][i][j], z['speed'][i][j], E, 0.0)
        pm.append(float((l1 - l0).mean())); tm.append(int(z['truec'][i][j] > task[4] + mtol))
        fb.append(float(np.mean(kinds[z['pool_id'][i]] != 'full')))
    pm, tm = np.array(pm), np.array(tm)
    b = np.digitize(pm, BINS) - 1
    for k in range(len(BINS) - 1):
        m = b == k
        if m.any():
            rows.append(dict(scenario=name, bin_lo=BINS[k], bin_hi=min(BINS[k + 1], 1.0), n=int(m.sum()),
                             mean_pred=float(pm[m].mean()), obs_miss=float(tm[m].mean())))
    summ.append(dict(scenario=name, n=len(pm), mean_pred=float(pm.mean()), obs_miss=float(tm.mean()),
                     brier=float(((pm - tm) ** 2).mean()), fallback_share=float(np.mean(fb))))
pd.DataFrame(rows).to_csv(f'{OUT}/miss_calibration.csv', index=False)
s = pd.DataFrame(summ); s.to_csv(f'{OUT}/miss_calibration_summary.csv', index=False)
print(s.round(4).to_string(index=False))
