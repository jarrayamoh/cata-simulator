"""Phase 2 (revision r1): load- and slack-adaptive sample budget versus fixed sample sizes and allocation baselines.

Everything here was rerun after the round-1 corrections (per-decision speeds in the benchmark, monotone time with a
common decision-start epoch for every policy, nonnegative cost fits). Seed ranges are new and disjoint from every
earlier range: tuning 9301-9308, confirmation 9401+.

Stages (python phase2.py <stage>):
  tune         every candidate policy on the tuning seeds in the four tuning scenarios -> tune.csv
  plan         selections and sample size, written once and hashed before any confirmation seed is run -> plan.json
  confirm      verifies the hash; runs the selected arms on the confirmation seeds in the four tuning scenarios and
               two held-out scenarios -> confirm.csv
  sensitivity  cost model scaled by 0.5 and 2 (the budget rule is not told) -> sensitivity.csv
  analyze      the declared analysis -> summary.json, confirm_primary.csv, confirm_secondary.csv

Candidates (declared before tuning)
  fixed K       K in KMENU = 32 ... 2048
  adaptive      B = min(Bmax, alpha S, Bmax/(1 + eta q0)) over Bmax {1000, 4000} us, alpha {0.02, inf}, eta {0, 1, 4}
  risk-gap      two-stage K = 32 then Khi on the (at most 3) nodes within gap of the stage-1 minimum,
                gap {0.05, 0.2, inf}, Khi {512, 2048}
Selection rules (declared before tuning; ties within 0.1 pp go to the lower mean dispatcher utilization)
  best fixed K per scenario   lowest mean tuning DMR in that scenario (a per-scenario tuned baseline); on a held-out
                              scenario, the K selected for the tuning scenario with the same M (K(M) lookup)
  global fixed K              lowest DMR averaged over the four tuning scenarios
  adaptive                    lowest DMR averaged over the four scenarios, whole grid
  slack-only / backlog-only   the same rule restricted to (alpha finite, eta = 0) / (alpha = inf, eta > 0) (ablations)
  risk-gap                    the same rule over the risk-gap grid
  utilization cap             not tuned: the largest K whose predicted dispatcher utilization lambda * c(K) <= 10 %
                              (arrival rate from the trace, c(K) the modeled per-decision charge)
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time, hashlib, math, itertools
import numpy as np, pandas as pd
from dataclasses import replace
from multiprocessing import Pool
import qaca_sim as q
import experiments as ex
import capture as cp
import cata_policies as cpol

OUT = 'results/phase2'
TUNE_SEEDS = list(range(9301, 9309))
CONF_BASE = 9400
MARGIN = 0.5                                       # pp, noninferiority margin (declared)
GRID = dict(Bmax_us=[1000.0, 4000.0], alpha=[0.02, float('inf')], eta=[0.0, 1.0, 4.0])
GAPGRID = dict(gap=[0.05, 0.2, float('inf')], Khi=[512, 2048])
FIXED = [cpol.fixed_policy(k) for k in cpol.KMENU]
ADAPT = [cpol.adaptive_variant(b, a, e) for b, a, e in itertools.product(GRID['Bmax_us'], GRID['alpha'], GRID['eta'])]
GAPS = [cpol.gap_variant(g, k, 3) for g, k in itertools.product(GAPGRID['gap'], GAPGRID['Khi'])]
WIN = dict(warmup=5.0, measure=15.0)               # r1 (review M9): longer windows at 25 and 50 nodes (were 3 / 6 s)


def scenarios():
    s = cp.scenarios()
    tune = {'M10_P2': s['stale_P2'], 'M10_P2_rho70': replace(s['stale_P2'], rho=0.70),
            'M25_P2': replace(s['scale25_P2'], **WIN), 'M50_P2': replace(s['scale50_P2'], **WIN)}
    held = {'M10_P1': s['stale_P1'], 'M25_P2_rho70': replace(s['scale25_P2'], rho=0.70, **WIN)}
    return tune, held


TUNE_SC, HELD_SC = scenarios()
SC = {**TUNE_SC, **HELD_SC}
LOOKUP = {'M10_P1': 'M10_P2', 'M25_P2_rho70': 'M25_P2'}
_LIBS = {}


def job(j):
    name, pol, seed, scale = j
    cfg = SC[name]
    cpol.register(pol); cpol.COST_SCALE = float(scale)
    if name not in _LIBS:
        _LIBS[name] = q.calibrate(cfg, ex.CAL_SEEDS)
    cpol.AdaptiveKPol.KLOG = []; cpol.RiskGapPol.RLOG = []
    saved = {k: list(v) for k, v in q.COST_MODEL['Risk-cache'].items() if k in ('plan', 'choose')}
    if scale != 1.0:                    # sensitivity: the run loop's base charge is scaled too (r1 deviation note)
        for k in saved:
            q.COST_MODEL['Risk-cache'][k] = [c * float(scale) for c in saved[k]]
    t0 = time.time()
    try:
        r = q.run(cfg, seed, pol, _LIBS[name])
    finally:
        q.COST_MODEL['Risk-cache'].update(saved)
    kl, rl = cpol.AdaptiveKPol.KLOG, cpol.RiskGapPol.RLOG
    cpol.AdaptiveKPol.KLOG = cpol.RiskGapPol.RLOG = None; cpol.COST_SCALE = 1.0
    keep = ['N', 'DMR', 'mean_rt', 'p95_rt', 'p99_rt', 'queue_wait_ms', 'sched_util', 'mean_loss', 'cpu_mean_ms',
            'lib_fallback', 'last_completion', 'exo_end']
    return dict(scenario=name, M=cfg.n_edge + cfg.n_cloud, policy=pol, seed=seed, scale=scale, wall_s=time.time() - t0,
                Kdist=json.dumps({int(k): int(v) for k, v in zip(*np.unique(kl, return_counts=True))}) if kl else '',
                refine_rate=float(np.mean(rl)) if rl else np.nan, **{k: r[k] for k in keep})


def run_all(todo, path):
    key = ['scenario', 'policy', 'seed', 'scale']
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=key)
    have = set(map(tuple, done[key].values.tolist()))
    todo = sorted([j for j in todo if j not in have], key=lambda j: (j[0], j[2]))
    print(f'{len(todo)} runs to do', flush=True)
    rows = []
    with Pool(2, maxtasksperchild=50) as p:
        for i, r in enumerate(p.imap_unordered(job, todo, chunksize=1)):
            rows.append(r)
            if len(rows) >= 10 or i == len(todo) - 1:
                cur = pd.read_csv(path) if os.path.exists(path) else None
                new = pd.DataFrame(rows); rows = []
                out = new if cur is None else pd.concat([cur, new], ignore_index=True)
                out.drop_duplicates(key, keep='last').to_csv(path + '.tmp', index=False)
                os.replace(path + '.tmp', path)
                print(f'{i + 1}/{len(todo)}', flush=True)


def kcap(cfg, cap=0.10):
    """Utilization-capped fixed K (not tuned): largest K in KMENU with lambda * charge(K) <= cap."""
    M = cfg.n_edge + cfg.n_cloud
    lam = np.mean([((tr.arrivals >= cfg.warmup) & (tr.arrivals < cfg.warmup + cfg.measure)).sum() / cfg.measure
                   for tr in [q.make_trace(cfg, s) for s in TUNE_SEEDS[:3]]])
    cm = q.COST_MODEL['Risk-cache']
    base = cfg.dispatch_overhead + cm['plan'][0] + cm['plan'][1] * M + cm['choose'][0] + cm['choose'][1] * M
    best = 32
    for k in cpol.KMENU:
        c = base + (cpol.cost_us('fixedK', M, work=k * M) - cpol.cost_us('fixedK', M, work=32 * M)) * 1e-6
        if lam * c <= cap:
            best = k
    return cpol.fixed_policy(best), float(lam)


def pick(y):
    return y[y.DMR <= y.DMR.min() + 0.001].sort_values('sched_util').iloc[0].policy


def select(d):
    m = d.groupby(['scenario', 'policy'])[['DMR', 'sched_util']].mean().reset_index()
    best = {sc: pick(x[x.policy.isin(FIXED)]) for sc, x in m.groupby('scenario')}

    def overall(pols):
        y = m[m.policy.isin(pols)]
        assert (y.groupby('policy').size() == len(TUNE_SC)).all()
        return pick(y.groupby('policy')[['DMR', 'sched_util']].mean().reset_index())
    slack_only = [p for p in ADAPT if 'a=inf' not in p and p.endswith(',e=0]')]
    backlog_only = [p for p in ADAPT if 'a=inf' in p and not p.endswith(',e=0]')]
    return dict(best_fixed=best, global_fixed=overall(FIXED), adaptive=overall(ADAPT), slack_only=overall(slack_only),
                backlog_only=overall(backlog_only), risk_gap=overall(GAPS)), m


def arms(p, sc):
    bf = p['best_fixed'][sc] if sc in p['best_fixed'] else p['best_fixed'][LOOKUP[sc]]
    a = dict(adaptive=p['adaptive'], best_fixed=bf, global_fixed=p['global_fixed'], slack_only=p['slack_only'],
             backlog_only=p['backlog_only'], risk_gap=p['risk_gap'], kcap=p['kcap'][sc]['policy'], k32='Risk-K32')
    return a


def main(stage):
    os.makedirs(OUT, exist_ok=True)
    if stage == 'tune':
        run_all([(sc, p, s, 1.0) for sc in TUNE_SC for p in FIXED + ADAPT + GAPS for s in TUNE_SEEDS], f'{OUT}/tune.csv')
    elif stage == 'plan':
        path = f'{OUT}/plan.json'
        if os.path.exists(path):
            sys.exit('ERROR: the plan exists; it is written once')
        if os.path.exists(f'{OUT}/confirm.csv'):
            sys.exit('ERROR: confirmation results exist')
        d = pd.read_csv(f'{OUT}/tune.csv')
        assert (d.groupby(['scenario', 'policy']).size() == len(TUNE_SEEDS)).all(), 'incomplete tuning'
        sel, m = select(d)
        za, zb = 2.4977, 0.8416        # one-sided 0.025 / 4 (Holm worst case), power 0.80, true difference 0
        req = {}
        for sc in TUNE_SC:
            x = d[d.scenario == sc]
            a_ = x[x.policy == sel['adaptive']].set_index('seed').DMR; b_ = x[x.policy == sel['best_fixed'][sc]].set_index('seed').DMR
            sd = max(float(((a_ - b_) * 100).std(ddof=1)), 0.1)
            req[sc] = dict(tuning_sd_pp=sd, tuning_mean_pp=float(((a_ - b_) * 100).mean()),
                           n=math.ceil(((za + zb) * sd / MARGIN) ** 2))
        n = min(40, max(25, int(math.ceil(max(r['n'] for r in req.values()) / 5.0) * 5)))
        sel['kcap'] = {}
        for sc, cfg in SC.items():
            pol, lam = kcap(cfg); sel['kcap'][sc] = dict(policy=pol, arrival_rate=lam)
        plan = dict(**sel, held_out=list(HELD_SC), lookup=LOOKUP,
                    seeds=list(range(CONF_BASE + 1, CONF_BASE + n + 1)),
                    sample_size=dict(rule='per scenario n = ceil(((z_{1-0.025/4} + z_0.80) * SD / 0.5 pp)^2), SD the '
                                          'tuning-seed SD of the paired DMR difference (adaptive - best fixed), true '
                                          'difference 0; largest over scenarios, rounded up to a multiple of 5, bounded '
                                          'to [25, 40] (compute budget)', per_scenario=req, n=n),
                    primary=('Noninferiority of the adaptive rule to the per-scenario best fixed K, in each of the four '
                             'tuning scenarios: paired DMR difference v = adaptive - best fixed (pp) per confirmation '
                             'seed; H0: median(v) >= +0.5 pp versus H1: median(v) < +0.5 pp, one-sided Wilcoxon '
                             'signed-rank test on v - 0.5 (zero differences removed), Holm over the four scenarios at '
                             'one-sided alpha = 0.025. Reported with the mean difference, its 95% percentile bootstrap '
                             'interval (100,000 resamples) and the Hodges-Lehmann estimate. Noninferiority is '
                             '"established" in a scenario if the Holm-adjusted p < 0.025, otherwise "not established".'),
                    secondary=('adaptive versus every other arm (DMR, utilization, P99; paired mean differences with '
                               '95% bootstrap intervals, unadjusted, descriptive); the two held-out scenarios '
                               '(descriptive); chosen-K distribution and risk-gap refinement rate; cost-scale '
                               'sensitivity at 0.5x and 2x'),
                    tuning_means=m.round(6).to_dict('records'), simulator=q.SIM_VERSION,
                    written_at=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
        txt = json.dumps(plan, indent=1); open(path, 'w').write(txt)
        h = hashlib.sha256(txt.encode()).hexdigest()
        open(path + '.sha256', 'w').write(f'{h}  plan.json\n')
        open(f'{OUT}/plan_log.txt', 'a').write(f"{plan['written_at']}  plan written, sha256 {h}\n")
        print(json.dumps({k: v for k, v in plan.items() if k != 'tuning_means'}, indent=1)); print('sha256', h)
    elif stage in ('confirm', 'sensitivity'):
        txt = open(f'{OUT}/plan.json').read(); h = hashlib.sha256(txt.encode()).hexdigest()
        if open(f'{OUT}/plan.json.sha256').read().split()[0] != h:
            sys.exit('ERROR: plan hash mismatch')
        open(f'{OUT}/plan_log.txt', 'a').write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}  {stage} started, sha256 {h}\n")
        p = json.loads(txt)
        if stage == 'confirm':
            run_all([(sc, pol, s, 1.0) for sc in SC for pol in sorted(set(arms(p, sc).values())) for s in p['seeds']],
                    f'{OUT}/confirm.csv')
        else:
            run_all([(sc, pol, s, f) for f in (0.5, 2.0) for sc in ('M10_P2', 'M25_P2')
                     for pol in sorted({p['adaptive'], arms(p, sc)['best_fixed'], p['global_fixed'], 'Risk-K32'})
                     for s in p['seeds'][:10]], f'{OUT}/sensitivity.csv')
    elif stage == 'analyze':
        analyze()


def analyze():
    from scipy.stats import wilcoxon
    txt = open(f'{OUT}/plan.json').read(); p = json.loads(txt)
    d = pd.read_csv(f'{OUT}/confirm.csv'); rng = np.random.default_rng(20261222)

    def pair(sc, a, b, col='DMR', f=100.0):
        x = d[d.scenario == sc]; A = x[x.policy == a].set_index('seed')[col]; B = x[x.policy == b].set_index('seed')[col]
        s = A.index.intersection(B.index); assert len(s) == len(p['seeds'])
        return ((A.loc[s] - B.loc[s]) * f).values

    def hl(v):
        i, j = np.triu_indices(len(v)); return float(np.median((v[i] + v[j]) / 2))

    def boot(v):
        b = rng.choice(v, (100000, len(v))).mean(1); return float(np.quantile(b, .025)), float(np.quantile(b, .975))

    prim, ps = [], []
    for sc in TUNE_SC:
        A = arms(p, sc); v = pair(sc, A['adaptive'], A['best_fixed']); w = v - MARGIN; nz = w[w != 0]
        pv = float(wilcoxon(nz, alternative='less').pvalue) if len(nz) else 1.0
        lo, hi = boot(v)
        prim.append(dict(scenario=sc, best_fixed=A['best_fixed'], n=len(v), mean=float(v.mean()), lo=lo, hi=hi, hl=hl(v),
                         p_one_sided=pv))
        ps.append(pv)
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r_, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r_) * ps[i])); adj[i] = run
    for r_, a in zip(prim, adj):
        r_['p_holm'] = float(a); r_['noninferiority'] = 'established' if a < 0.025 else 'not established'
    sec = []
    for sc in SC:
        A = arms(p, sc); x = d[d.scenario == sc]
        for arm, pol in A.items():
            y = x[x.policy == pol]
            r = dict(scenario=sc, held_out=sc in HELD_SC, arm=arm, policy=pol, n=len(y), DMR=y.DMR.mean() * 100,
                     util=y.sched_util.mean() * 100, p99=y.p99_rt.mean(), qwait=y.queue_wait_ms.mean(),
                     cpu_ms=y.cpu_mean_ms.mean(), refine_rate=y.refine_rate.mean())
            if arm != 'adaptive':
                for k, col, f in (('dDMR', 'DMR', 100.0), ('dUtil', 'sched_util', 100.0), ('dP99', 'p99_rt', 1.0)):
                    v = pair(sc, A['adaptive'], pol, col, f); lo, hi = boot(v)
                    r[k] = float(v.mean()); r[k + '_lo'] = lo; r[k + '_hi'] = hi
            if arm == 'adaptive':
                tot = {}
                for s in y.Kdist.dropna():
                    for k, c in json.loads(s).items():
                        tot[int(k)] = tot.get(int(k), 0) + c
                n_ = sum(tot.values()); r['Kshare'] = json.dumps({k: round(c / n_, 4) for k, c in sorted(tot.items())})
            sec.append(r)
    pd.DataFrame(prim).to_csv(f'{OUT}/confirm_primary.csv', index=False)
    pd.DataFrame(sec).to_csv(f'{OUT}/confirm_secondary.csv', index=False)
    out = dict(plan_sha256=hashlib.sha256(txt.encode()).hexdigest(), primary=prim)
    if os.path.exists(f'{OUT}/sensitivity.csv'):
        s = pd.read_csv(f'{OUT}/sensitivity.csv'); sens = []
        for (sc, f), x in s.groupby(['scenario', 'scale']):
            A = arms(p, sc)
            for arm in ('adaptive', 'best_fixed', 'global_fixed', 'k32'):
                y = x[x.policy == A[arm]]
                sens.append(dict(scenario=sc, scale=f, arm=arm, policy=A[arm], n=len(y), DMR=y.DMR.mean() * 100,
                                 util=y.sched_util.mean() * 100))
        pd.DataFrame(sens).to_csv(f'{OUT}/sensitivity_summary.csv', index=False)
    json.dump(out, open(f'{OUT}/summary.json', 'w'), indent=1)
    pd.set_option('display.width', 250)
    print(pd.DataFrame(prim).round(4).to_string(index=False))
    print(pd.DataFrame(sec).round(2).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1])
