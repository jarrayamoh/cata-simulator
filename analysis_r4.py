"""r4 reanalysis of archived results (no new simulation). Writes results/r4a/*.csv.
A1 (M1)  Estimator effect on realized true loss without cancellation: signed, absolute, positive and negative parts,
         quantiles, harmful/beneficial shares, paired deadline-miss transitions, per capture seed.
A2 (M6)  Direct seed-paired contrasts of every pilot arm against K512 (DMR, utilization, mean loss, P99).
A3 (M7)  Primary Phase 2 differences: per-seed values, tie/zero counts, exploratory sign test (post hoc), Holm.
A4 (M5)  Miss calibration for all candidate nodes, by tier, risk rank and capture seed.
"""
import json, os
import numpy as np, pandas as pd
from scipy import stats
import estimators as es

OUT = 'results/r4a'; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(4)


def boot(v, R=20000):
    v = np.asarray(v, float); b = rng.choice(v, (R, len(v))).mean(1)
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


# ---------------------------------------------------------------- A1
rows, seedrows = [], []
for sc in ('primary', 'stale_P1', 'stale_P2', 'scale25_P2', 'scale50_P2', 'scale100_P2'):
    B = pd.read_csv(f'results/phase1/bench_{sc}.csv'); z = np.load(f'results/phase1/decisions_{sc}.npz')
    ex_ = B[B.method == 'exact'].set_index('dec'); D = z['task'][:, 4]; tol = float(z['miss_tol'])
    for lab, m, p in [('K32', 'fixedK', 32), ('K128', 'fixedK', 128), ('K512', 'fixedK', 512), ('K2048', 'fixedK', 2048),
                      ('Stat3', 'prog_stat', 3.0)]:
        x = B[(B.method == m) & (B.param == p)].set_index('dec'); idx = x.index.values
        e = (x.tl - ex_.tl.loc[idx]).values; gap = (ex_.tl.loc[idx] - ex_.tl_oracle.loc[idx]).values
        me = z['truec'][idx, x.choice.values.astype(int)] > D[idx] + tol
        mx = z['truec'][idx, ex_.choice.loc[idx].values.astype(int)] > D[idx] + tol
        rows.append(dict(scenario=sc, est=lab, n=len(e), signed=e.mean(), absolute=np.abs(e).mean(),
                         pos=np.clip(e, 0, None).mean(), neg=np.clip(e, None, 0).mean(), q05=np.quantile(e, .05),
                         q50=np.quantile(e, .5), q95=np.quantile(e, .95), harmful=(e > 1e-12).mean(),
                         beneficial=(e < -1e-12).mean(), same=(np.abs(e) <= 1e-12).mean(),
                         miss_new=(me & ~mx).mean(), miss_avoided=(~me & mx).mean(), model_gap=gap.mean(),
                         abs_over_gap=np.abs(e).mean() / gap.mean()))
        for s in np.unique(x.seed):
            k = x.seed.values == s
            seedrows.append(dict(scenario=sc, est=lab, seed=int(s), n=int(k.sum()), signed=e[k].mean(),
                                 absolute=np.abs(e[k]).mean(), model_gap=gap[k].mean()))
pd.DataFrame(rows).to_csv(f'{OUT}/A1_effects.csv', index=False)
pd.DataFrame(seedrows).to_csv(f'{OUT}/A1_effects_by_seed.csv', index=False)

# ---------------------------------------------------------------- A2
P = pd.read_csv('results/phase1/pilot_r2.csv'); rows = []
for sc in ('primary', 'primary_b10', 'stale_P1', 'stale_P2', 'scale25_P2'):
    x = P[P.scenario == sc]; ref = x[x.policy == 'Risk-K512'].set_index('seed')
    for pol in ('Risk-K32', 'Risk-K128', 'Risk-K2048', 'Empirical-exact', 'Prog-stat-z2', 'Prog-stat', 'Prog-cert'):
        y = x[x.policy == pol].set_index('seed')
        if y.empty:
            continue
        k = y.index.intersection(ref.index); r = dict(scenario=sc, policy=pol, n=len(k))
        for col, f, nm in (('DMR', 100, 'dDMR'), ('sched_util', 100, 'dUtil'), ('mean_loss', 1, 'dLoss'), ('p99_rt', 1, 'dP99')):
            v = (y.loc[k, col] - ref.loc[k, col]).values * f; lo, hi = boot(v)
            r.update({nm: v.mean(), nm + '_lo': lo, nm + '_hi': hi})
        rows.append(r)
pd.DataFrame(rows).to_csv(f'{OUT}/A2_vs_K512.csv', index=False)

# ---------------------------------------------------------------- A3
p = json.load(open('results/phase2/plan.json')); C = pd.read_csv('results/phase2/confirm.csv'); rows, per = [], []
for sc in ('M10_P2', 'M10_P2_rho70', 'M25_P2', 'M50_P2'):
    x = C[C.scenario == sc]; A = x[x.policy == p['adaptive']].set_index('seed').DMR
    Bf = x[x.policy == p['best_fixed'][sc]].set_index('seed').DMR; v = ((A - Bf.loc[A.index]) * 100)
    for s, val in v.items():
        per.append(dict(scenario=sc, seed=int(s), diff=val))
    w = v.values - 0.5; nz = w[w != 0]
    wt = stats.wilcoxon(nz, alternative='less')
    npos = int((w > 0).sum()); nneg = int((w < 0).sum())
    sign_p = stats.binomtest(npos, npos + nneg, 0.5, alternative='less').pvalue
    ties = int(len(np.abs(nz)) - len(np.unique(np.round(np.abs(nz), 12))))
    rows.append(dict(scenario=sc, n=len(v), zeros=int((w == 0).sum()), tied_abs=ties, wilcoxon_p=float(wt.pvalue),
                     above_margin=npos, below_margin=nneg, sign_p=float(sign_p), skew=float(stats.skew(v.values)),
                     shapiro_p=float(stats.shapiro(v.values).pvalue)))
R = pd.DataFrame(rows)
for col in ('wilcoxon_p', 'sign_p'):
    o = np.argsort(R[col].values); adj = np.empty(4); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (4 - k) * R[col].values[i])); adj[i] = run
    R[col + '_holm'] = adj
R.to_csv(f'{OUT}/A3_primary_diagnostics.csv', index=False)
pd.DataFrame(per).to_csv(f'{OUT}/A3_primary_per_seed.csv', index=False)

# ---------------------------------------------------------------- A4
rows = []
for sc, nmax in (('primary', 2000), ('stale_P2', 2000), ('scale25_P2', 800), ('scale50_P2', 250)):
    z = np.load(f'results/phase1/decisions_{sc}.npz'); pools = [z[f'pool_{i}'] for i in range(len(z['keys']))]
    tol = float(z['miss_tol']); beta = float(z['beta']); n = len(z['t'])
    sel = np.random.default_rng(5).choice(n, min(n, nmax), replace=False)
    for i in sel:
        task = tuple(z['task'][i]); t = float(z['t'][i]); pid = z['pool_id'][i]; M = len(pid)
        J = np.empty(M); pm = np.empty(M)
        for j in range(M):
            E = pools[pid[j]]
            l1 = es.loss_rows(task, t, z['cache'][i][j], z['qn'][i][j], z['speed'][i][j], E, beta)
            l0 = es.loss_rows(task, t, z['cache'][i][j], z['qn'][i][j], z['speed'][i][j], E, 0.0)
            J[j] = l1.mean(); pm[j] = ((l1 - l0) / beta).mean() if beta > 0 else np.nan
        rank = np.argsort(np.argsort(J))
        obs = z['truec'][i] > task[4] + tol
        for j in range(M):
            rows.append(dict(scenario=sc, seed=int(z['seed'][i]), tier=int(z['tier'][i][j]), rank=int(rank[j]),
                             pred=pm[j], obs=int(obs[j])))
    print(sc, flush=True)
A = pd.DataFrame(rows); A.to_csv(f'{OUT}/A4_calibration_nodes.csv.gz', index=False, compression='gzip')
summ = []
for sc, x in A.groupby('scenario'):
    for lab, m in (('all nodes', np.ones(len(x), bool)), ('edge tier', x.tier.values == 0), ('cloud tier', x.tier.values == 1),
                   ('rank 1 (chosen by exact)', x['rank'].values == 0), ('ranks 2-3', (x['rank'].values >= 1) & (x['rank'].values <= 2)),
                   ('ranks 4+', x['rank'].values >= 3)):
        y = x[m]
        if len(y) == 0:
            continue
        bys = y.groupby('seed').apply(lambda g: g.pred.mean() - g.obs.mean())
        summ.append(dict(scenario=sc, group=lab, n=len(y), pred=y.pred.mean(), obs=y.obs.mean(),
                         seed_diff_min=bys.min(), seed_diff_max=bys.max(), brier=((y.pred - y.obs) ** 2).mean()))
pd.DataFrame(summ).to_csv(f'{OUT}/A4_calibration_summary.csv', index=False)
print(pd.DataFrame(summ).round(3).to_string(index=False))
