"""Fit per-estimator decision-cost models (microseconds) to the offline benchmark timings on this machine.

fixedK:       us = a + b * (M K)
exact:        us = a + b * rows
prog_stat:    us = a + b * rows + c * stages              (z = 3)
prog_stat_z2: us = a + b * rows + c * stages              (z = 2, fitted separately; r1, review M8)
prog_cert:    us = a + b * rows + c * envelopes + d * stages      (leaf 64, eps 0)

r1 (review M8): nonnegative least squares (no negative intercepts), fitted separately for each system size M, and a
held-out validation: coefficients fitted on decisions of seeds 9001-9002 are evaluated on decisions of seeds 9003-9004
(absolute relative error per decision: median, P90, P95, and the error of the mean, which is what a run is charged).
Writes results/phase1/cost_fit.json (all decisions) and results/phase1/cost_validation.csv.
"""
import glob, json, re
import numpy as np, pandas as pd
from scipy.optimize import nnls

OUT = 'results/phase1'
MOF = {'primary': 10, 'stale_P1': 10, 'stale_P2': 10, 'scale25_P2': 25, 'scale50_P2': 50, 'scale100_P2': 100}
frames = []
for f in glob.glob(f'{OUT}/bench_*.csv'):
    sc = re.search(r'bench_(.*)\.csv', f).group(1)
    if sc not in MOF:
        continue
    d = pd.read_csv(f); d['scenario'] = sc; d['M'] = MOF[sc]; frames.append(d)
d = pd.concat(frames, ignore_index=True)
specs = {'fixedK': (d.method == 'fixedK', ['work']),
         'exact': (d.method == 'exact', ['work']),
         'prog_stat': ((d.method == 'prog_stat') & (d.param == 3.0), ['work', 'stages']),
         'prog_stat_z2': ((d.method == 'prog_stat') & (d.param == 2.0), ['work', 'stages']),
         'prog_cert': ((d.method == 'prog_leaf64') & (d.param == 0.0), ['work', 'envelopes', 'stages'])}


def nfit(x, cols):
    X = np.column_stack([np.ones(len(x))] + [x[c].values.astype(float) for c in cols]); y = x.us.values
    s = X.std(0); s[s == 0] = 1.0; s[0] = 1.0
    b, _ = nnls(X / s, y); b = b / s
    return b, X, y


out, val = {}, []
for name, (m, cols) in specs.items():
    out[name] = {}
    for M, x in d[m].groupby('M'):
        b, X, y = nfit(x, cols)
        r2 = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out[name][str(M)] = dict(a=float(b[0]), **{c: float(v) for c, v in zip(cols, b[1:])}, r2=float(r2), n=int(len(x)))
        tr, te = x[x.seed.isin([9001, 9002])], x[x.seed.isin([9003, 9004])]
        if len(tr) > 10 and len(te) > 10:
            bt, _, _ = nfit(tr, cols)
            Xe = np.column_stack([np.ones(len(te))] + [te[c].values.astype(float) for c in cols]); ye = te.us.values
            pe = Xe @ bt; are = np.abs(pe - ye) / ye
            val.append(dict(model=name, M=M, n_train=len(tr), n_test=len(te), med_are=float(np.median(are)),
                            p90_are=float(np.quantile(are, .9)), p95_are=float(np.quantile(are, .95)),
                            mean_err=float(pe.mean() / ye.mean() - 1)))
        print(name, M, {k: round(v, 5) for k, v in out[name][str(M)].items()})
json.dump(out, open(f'{OUT}/cost_fit.json', 'w'), indent=1)
v = pd.DataFrame(val); v.to_csv(f'{OUT}/cost_validation.csv', index=False)
print(v.round(3).to_string(index=False))
