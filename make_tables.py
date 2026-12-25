"""Generate the paper's tables (Markdown pipe tables) directly from the result files (revision r1).
Writes results/tables/<name>.md. Phase 2 tables are written only once results/phase2/summary.json exists."""
import os, json, glob, re
import numpy as np, pandas as pd
import qaca_sim as q, capture as cp, experiments as ex
import cata_policies as cpol

T = 'results/tables'
os.makedirs(T, exist_ok=True)
MOF = {'primary': 10, 'stale_P1': 10, 'stale_P2': 10, 'scale25_P2': 25, 'scale50_P2': 50, 'scale100_P2': 100,
       'primary_b10': 10}
LABEL = {'primary': '10 / 0.2 s', 'stale_P1': '10 / 1 s', 'stale_P2': '10 / 2 s', 'scale25_P2': '25 / 2 s',
         'scale50_P2': '50 / 2 s', 'scale100_P2': '100 / 2 s', 'primary_b10': '10 / 0.2 s, β = 10'}
ORDER = ['primary', 'stale_P1', 'stale_P2', 'scale25_P2', 'scale50_P2', 'scale100_P2']
SCN = cp.scenarios()


def md(df, widths=None):
    cols = list(df.columns)
    rows = [[str(v) for v in r] for r in df.itertuples(index=False)]
    wid = []
    for i, c in enumerate(cols):                   # relative column widths for pandoc: from content length
        L = max([max(len(w) for w in c.split()) + 1, len(c) / 3] + [len(r[i]) for r in rows])
        wid.append(max(5, int(round(L))))
    tot = sum(wid); wid = [max(8, int(round(w * 110 / tot))) for w in wid]
    if widths:
        wid = widths
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['-' * w for w in wid]) + '|']
    for r in df.itertuples(index=False):
        out.append('| ' + ' | '.join(str(v) for v in r) + ' |')
    return '\n'.join(out) + '\n'


def f(x, n=1):
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return '—'
    s = f'{x:,.{n}f}'
    if s.lstrip('-').replace('0', '').replace('.', '').replace(',', '') == '':
        s = s.lstrip('-')                                  # no "−0.00"
    return s.replace('-', '−')


def sci(p):
    if p >= 1e-3:
        return f'{p:.4f}'
    m, e = f'{p:.1e}'.split('e')
    return f"{m}e\u2212{abs(int(e))}"


def ci(m, lo, hi, n=2):
    return f'{f(m, n)} [{f(lo, n)}, {f(hi, n)}]'


def write(name, df, widths=None):
    open(f'{T}/{name}.md', 'w').write(md(pd.DataFrame(df), widths))


# ------------------------------------------------------------------------------------------------ Table 1: scenarios
cm = q.COST_MODEL['Risk-cache']; pr, st = ex.frozen('primary'), ex.frozen('stale')
rows = [
    ('Nodes M', '10, 25, 50, 100; 80% edge, 20% cloud'),
    ('Processing rate s_j', 'edge U(2,000, 8,000) MI/s; cloud U(12,000, 24,000) MI/s; drawn per seed'),
    ('Propagation delay (base)', 'edge U(2, 15) ms; cloud U(30, 80) ms; drawn per seed'),
    ('Network state', 'per node, changes after Exp(mean 2 s); upload and download rates drawn independently, edge U(10, 100) MB/s, '
                      'cloud U(5, 40) MB/s; upload and download delays independently = base × U(0.7, 1.6)'),
    ('Task arrivals', 'MMPP, rate λ × {1.6, 0.4}, sojourn Exp(mean 1 s); λ = ρ Σ s_j / 275 tasks/s'),
    ('Load ρ', '0.45 (base); 0.70 (high-load scenarios)'),
    ('Task demand / input / output', 'U(50, 500) MI / U(0.05, 2) MB / U(0.01, 0.2) MB'),
    ('Relative deadline d_i', 'U(2.5, 6) × the best no-load nominal completion min_j(2 × base delay + input / r + w / s_j + output / r), '
                              'r = 55 MB/s (edge) or 22.5 MB/s (cloud); clipped to [0.15, 1] s'),
    ('Background load per node', 'MMPP, utilization 0.1, mean service 30 ms (exponential), rate × {2, 0}, sojourn 0.5 s'),
    ('Telemetry period P', '0.2 s (primary); 1 or 2 s (stale); first report at a random phase U(0, P) per node'),
    ('Telemetry delay', 'one value per node, U(10, 100) ms (primary) or U(100, 300) ms (stale); observation noise multiplicative '
                        'Gaussian with 5% standard deviation, then floors (backlog and delays ≥ 0, rates ≥ 0.5 MB/s)'),
    ('Miss penalty β', '1 (primary); 10 (stale and all Phase 2 scenarios); 10 in the added primary-β = 10 pilot'),
    ('Dispatcher', 'serial, FIFO; overhead 0.1 ms; Risk-cache base cost '
                   f'{cm["choose"][0] * 1e6:.1f} + {cm["choose"][1] * 1e6:.2f} M µs per decision (QACA simulator v3.1.3)'),
    ('Residual library', 'RR and MCT-cache on calibration seeds 101–103, every fifth decision; strata tier × age '
                         '(edges 0.05, 0.2, 1 s) × backlog (edges 0.005, 0.03, 0.1, 0.3 s); support ≥ 30, '
                         'fallback tier-age, then tier'),
    ('Scenario floors', 'work and delays ≥ 0; transfer rates ≥ 0.5 MB/s; miss tolerance 10⁻¹² s'),
    ('Windows', 'Phase 1: warm-up / measurement 10 / 30 s (10 nodes), 3 / 6 s (25–100 nodes); '
                'Phase 2: 10 / 30 s (10 nodes), 5 / 15 s (25, 50 nodes); background and network processes continue 300 s '
                'beyond the arrival window so that every run drains'),
    ('Seeds', 'capture 9001–9004; pilot 9001–9010 (9001–9005 at 50 nodes); tuning 9301–9308; confirmation 9401 +'),
]
assert (pr.beta, st.beta) == (1.0, 10.0) and pr.tel_delay == (0.01, 0.1) and st.tel_delay == (0.1, 0.3)
write('scenario_table', {'Input': [r[0] for r in rows], 'Value': [r[1] for r in rows]})

rng = np.random.default_rng(1)


def boot(v, R=10000):
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan, np.nan
    b = rng.choice(v, (R, len(v))).mean(1); return np.quantile(b, .025), np.quantile(b, .975)


# ------------------------------------------------------------------------------------------------ Phase 1 benchmark
fr = []
for p in glob.glob('results/phase1/bench_*.csv'):
    sc = re.search(r'bench_(.*)\.csv', p).group(1)
    if sc in MOF:
        d = pd.read_csv(p); d['sc'] = sc; fr.append(d)
B = pd.concat(fr, ignore_index=True)
TREES = {sc: json.load(open(f'results/phase1/trees_{sc}.json')) for sc in ORDER}


def cell(sc, m, prm):
    return B[(B.sc == sc) & (B.method == m) & (B.param == prm)]


def lam_of(cfg):
    v = []
    for s in (9001, 9002, 9003, 9004):
        tr = q.make_trace(cfg, s)
        v.append(((tr.arrivals >= cfg.warmup) & (tr.arrivals < cfg.warmup + cfg.measure)).sum() / cfg.measure)
    return float(np.mean(v))


rows = []
for sc in ORDER:
    ex_ = cell(sc, 'exact', 0)
    r = {'Nodes / period': LABEL[sc], 'Decisions': len(ex_), 'Scenarios per decision': f(ex_.work.median(), 0),
         'Exact P50 / P95 (ms)': f'{f(ex_.us.median() / 1e3, 2)} / {f(ex_.us.quantile(.95) / 1e3, 2)}'}
    for K in (32, 512, 2048):
        r[f'K{K} (ms)'] = f(cell(sc, 'fixedK', K).us.median() / 1e3, 2)
    r['Tree build (s)'] = f(TREES[sc]['64']['build_s'], 2)
    rows.append(r)
write('phase1_cost', rows)

# cost models with held-out validation
fit = json.load(open('results/phase1/cost_fit.json')); val = pd.read_csv('results/phase1/cost_validation.csv')
NAME = {'fixedK': 'Fixed K', 'exact': 'Exact', 'prog_stat': 'Stat3', 'prog_stat_z2': 'Stat2', 'prog_cert': 'Cert'}
rows = []
for m in ('fixedK', 'exact', 'prog_stat', 'prog_stat_z2', 'prog_cert'):
    for M in ('10', '25', '50', '100'):
        c = fit[m][M]; v = val[(val.model == m) & (val.M == int(M))].iloc[0]
        other = ', '.join(f'{k} {c[k]:.3g}' for k in ('stages', 'envelopes') if k in c)
        rows.append({'Estimator': NAME[m], 'M': M, 'Intercept (µs)': f(c['a'], 0), 'Per row (ns)': f(c['work'] * 1e3, 1),
                     'Other (µs per unit)': other or '—', 'R²': f(c['r2'], 2),
                     'Held-out median / P95 error (%)': f'{f(100 * v.med_are, 0)} / {f(100 * v.p95_are, 0)}',
                     'Held-out error of mean (%)': f(100 * v.mean_err, 1)})
write('phase1_costfit', rows)

# offered decision load from the cost models and the arrival rate (mean over seeds 9001-9004)
rows = []
for sc in ORDER:
    cfg = SCN[sc]; M = MOF[sc]; lam = lam_of(cfg)
    base_s = cfg.dispatch_overhead + cm['plan'][0] + cm['plan'][1] * M + cm['choose'][0] + cm['choose'][1] * M
    k32 = cpol.cost_us('fixedK', M, work=32 * M)
    r = {'Nodes / period': LABEL[sc], 'Arrivals per s': f(lam, 0)}
    for lab, m, prm, model in [('K32', 'fixedK', 32, 'fixedK'), ('K512', 'fixedK', 512, 'fixedK'),
                               ('K2048', 'fixedK', 2048, 'fixedK'), ('Exact', 'exact', 0, 'exact'),
                               ('Stat3', 'prog_stat', 3.0, 'prog_stat'), ('Cert', 'prog_leaf64', 0.0, 'prog_cert')]:
        x = cell(sc, m, prm)
        us = np.mean([cpol.cost_us(model, M, **{k: getattr(rw, k) for k in ('work', 'stages', 'envelopes')
                                                 if k in fit[model][str(M)]}) for rw in x.itertuples()])
        r[lab + ' (%)'] = f(100 * lam * (base_s + (us - k32) * 1e-6), 0)
    rows.append(r)
write('phase1_util', rows)

# library size versus system size
L = pd.read_csv('results/phase1/bench_libsize.csv'); rows = []
for M, x in L.groupby('M'):
    A = np.column_stack([np.ones(len(x)), x.rows]); b = np.linalg.lstsq(A, x.us, rcond=None)[0]
    r = {'M': M}
    for cap in (500, 2000, 8000, 0):
        y = x[x.cap == cap]
        r['full pools' if cap == 0 else f'{cap:,} rows'] = f'{f(y.rows.median() / 1e3, 0)}k / {f(y.us.median() / 1e3, 2)}'
    r['ns per row (fit)'] = f(b[1] * 1e3, 1)
    rows.append(r)
write('phase1_libsize', rows)

# decision quality versus cost
spec = [('K32', 'fixedK', 32), ('K128', 'fixedK', 128), ('K512', 'fixedK', 512), ('K2048', 'fixedK', 2048),
        ('Exact', 'exact', 0), ('Cert', 'prog_leaf64', 0.0), ('Stat2', 'prog_stat', 2.0), ('Stat3', 'prog_stat', 3.0)]
rows = []
for sc in ['stale_P2', 'scale25_P2', 'scale50_P2', 'scale100_P2']:
    exm = cell(sc, 'exact', 0).us.median()
    for lab, m, prm in spec:
        x = cell(sc, m, prm)
        extra = '—'
        if m == 'prog_stat':
            extra = f"false elim. {f(100 * x.false_elim.mean(), 1)}%"
        elif m.startswith('prog_leaf'):
            extra = f"cert. stop {f(100 * (x.stop == 'certificate').mean(), 0)}%"
        rows.append({'Nodes / period': LABEL[sc], 'Estimator': lab, 'Time (ms)': f(x.us.median() / 1e3, 2),
                     'Speed-up vs exact': f(exm / x.us.median(), 1),
                     'Argmin agreement (%)': f(100 * (x.regret <= 1e-12).mean(), 1),
                     'Mean regret': f(x.regret.mean(), 4), 'Rows read': f(x.work.median(), 0), 'Note': extra})
write('phase1_quality', rows)

# Table 7 (r4): estimator effect on realized true loss without cancellation, and the model gap
A1 = pd.read_csv('results/r4a/A1_effects.csv'); rows = []
for sc in ['primary', 'stale_P2', 'scale25_P2', 'scale50_P2']:
    for r in A1[A1.scenario == sc].itertuples():
        rows.append({'Nodes / period': LABEL[sc], 'Estimator': r.est, 'Net effect': f(r.signed, 3),
                     'Mean absolute effect': f(r.absolute, 3), 'Harmful / beneficial (%)': f"{f(100 * r.harmful, 1)} / {f(100 * r.beneficial, 1)}",
                     'Misses created / avoided (%)': f"{f(100 * r.miss_new, 1)} / {f(100 * r.miss_avoided, 1)}",
                     'Model gap': f(r.model_gap, 3), 'Absolute effect / gap': f(r.abs_over_gap, 2)})
write('phase1_decomp', rows)
S1 = pd.read_csv('results/r4a/A1_effects_by_seed.csv'); rows = []
for sc in ['primary', 'stale_P2', 'scale25_P2', 'scale50_P2']:
    for est in ('K32', 'K512', 'K2048'):
        x = S1[(S1.scenario == sc) & (S1.est == est)].sort_values('seed')
        rows.append({'Nodes / period': LABEL[sc], 'Estimator': est,
                     **{str(r.seed): f"{f(r.signed, 2)} / {f(r.absolute, 2)} / {f(r.model_gap, 2)}" for r in x.itertuples()}})
write('appendix_effects_by_seed', rows)
A4 = pd.read_csv('results/r4a/A4_calibration_summary.csv')
write('appendix_calibration_nodes', [{'Nodes / period': LABEL[r.scenario], 'Nodes': r.group, 'Node evaluations': r.n,
                                      'Predicted / observed miss (%)': f"{f(100 * r.pred, 1)} / {f(100 * r.obs, 1)}",
                                      'Predicted − observed by seed (pp)': f"{f(100 * r.seed_diff_min, 1)} to {f(100 * r.seed_diff_max, 1)}",
                                      'Brier': f(r.brier, 3)}
                                     for sc in ['primary', 'stale_P2', 'scale25_P2', 'scale50_P2'] for r in A4[A4.scenario == sc].itertuples()])
A2 = pd.read_csv('results/r4a/A2_vs_K512.csv')
PLAB = {'Risk-K32': 'K32', 'Risk-K128': 'K128', 'Risk-K2048': 'K2048', 'Empirical-exact': 'Exact', 'Prog-stat-z2': 'Stat2',
        'Prog-stat': 'Stat3', 'Prog-cert': 'Cert'}
write('phase1_vsK512', [{'Nodes / period': LABEL[r.scenario], 'Policy': PLAB[r.policy], 'Seeds': r.n,
                         'Δ DMR (pp) [95% CI]': ci(r.dDMR, r.dDMR_lo, r.dDMR_hi), 'Δ util. (pp)': f(r.dUtil, 1),
                         'Δ mean loss [95% CI]': ci(r.dLoss, r.dLoss_lo, r.dLoss_hi, 3), 'Δ P99 (ms)': f(r.dP99, 0)}
                        for r in A2.itertuples() if not (r.scenario == 'scale25_P2' and r.policy in ('Risk-K2048', 'Empirical-exact', 'Prog-cert'))])

# statistical estimator under five independent permutations
P = pd.read_csv('results/phase1/bench_perm.csv'); rows = []
for (sc, z), x in P.groupby(['scenario', 'z']):
    g = x.groupby('perm')[['agree', 'false_elim', 'regret', 'rows']].mean()
    rows.append({'Nodes / period': LABEL[sc], 'z': f(z, 0),
                 'Agreement (%) mean [min, max]': f"{f(100 * g.agree.mean(), 1)} [{f(100 * g.agree.min(), 1)}, {f(100 * g.agree.max(), 1)}]",
                 'False elimination (%) mean [min, max]': f"{f(100 * g.false_elim.mean(), 1)} [{f(100 * g.false_elim.min(), 1)}, {f(100 * g.false_elim.max(), 1)}]",
                 'Mean regret': f(g.regret.mean(), 4), 'Rows read (mean)': f(g.rows.mean(), 0)})
write('phase1_perm', rows)

# miss calibration and fallback
C = pd.read_csv('results/phase1/miss_calibration_summary.csv')
Cb = pd.read_csv('results/phase1/miss_calibration.csv')
write('appendix_reliability', [{'Nodes / period': LABEL[r.scenario], 'Predicted bin': f'{f(r.bin_lo, 2)}–{f(r.bin_hi, 2)}',
                                'Decisions': r.n, 'Mean predicted': f(r.mean_pred, 3), 'Observed': f(r.obs_miss, 3)}
                               for r in Cb.itertuples()])
write('phase1_calib', [{'Nodes / period': LABEL[r.scenario], 'Decisions': r.n, 'Predicted miss (%)': f(100 * r.mean_pred, 1),
                        'Observed miss (%)': f(100 * r.obs_miss, 1), 'Brier score': f(r.brier, 3),
                        'Nodes on fallback pools (%)': f(100 * r.fallback_share, 1)} for r in C.itertuples()])

# ------------------------------------------------------------------------------------------------ Phase 1 pilot
d = pd.read_csv('results/phase1/pilot_r2.csv' if os.path.exists('results/phase1/pilot_r2.csv') else 'results/phase1/pilot.csv')


PL = {'Risk-K32': 'K32', 'Risk-K128': 'K128', 'Risk-K512': 'K512', 'Risk-K2048': 'K2048', 'Empirical-exact': 'Exact',
      'Prog-stat-z2': 'Stat2', 'Prog-stat': 'Stat3', 'Prog-cert': 'Cert'}
rows, seedrows = [], []
for sc in ['primary', 'primary_b10', 'stale_P1', 'stale_P2', 'scale25_P2', 'scale50_P2']:
    x = d[d.scenario == sc]; k32 = x[x.policy == 'Risk-K32'].set_index('seed')
    for pol, lab in PL.items():
        y = x[x.policy == pol].set_index('seed')
        if y.empty:
            continue
        s = y.index.intersection(k32.index); dd = (y.loc[s, 'DMR'] - k32.loc[s, 'DMR']) * 100
        lo, hi = boot(dd) if pol != 'Risk-K32' else (np.nan, np.nan)
        rows.append({'Nodes / period': LABEL[sc], 'Policy': lab, 'Seeds': len(y), 'DMR (%)': f(100 * y.DMR.mean(), 2),
                     'DMR − K32 (pp) [95% CI]': '—' if pol == 'Risk-K32' else ci(dd.mean(), lo, hi),
                     'P99 RT (ms)': f(y.p99_rt.mean(), 0), 'Util. (%)': f(100 * y.sched_util.mean(), 1),
                     'Modeled charge (ms)': f(y.charge_ms.mean(), 2),
                     'Measured policy time (ms)': f(y.cpu_cohort_ms.mean(), 2)})
        seedrows.append({'Nodes / period': LABEL[sc], 'Policy': lab,
                         **{str(s_): f(100 * y.DMR.get(s_, np.nan), 1) for s_ in range(9001, 9011)}})
write('phase1_pilot', rows)
write('appendix_pilot_seeds', seedrows)

# r3 (R3-1): per-seed offered decision load at 25 and 50 nodes, modeled and from measured policy time
rows = []
for sc in ('scale25_P2', 'scale50_P2'):
    W = SCN[sc].measure
    for pol, lab in PL.items():
        y = d[(d.scenario == sc) & (d.policy == pol)]
        if y.empty:
            continue
        mo = 100 * y.N / W * (y.charge_ms + 0.1) / 1e3; me = 100 * y.N / W * (y.cpu_cohort_ms + 0.1) / 1e3
        rows.append({'Nodes / period': LABEL[sc], 'Policy': lab, 'Seeds': len(y),
                     'Modeled: mean [min, max] (%)': f"{f(mo.mean(), 0)} [{f(mo.min(), 0)}, {f(mo.max(), 0)}]",
                     'From measured time: mean [min, max] (%)': f"{f(me.mean(), 0)} [{f(me.min(), 0)}, {f(me.max(), 0)}]",
                     'Seeds > 100% (modeled / measured)': f"{int((mo > 100).sum())} / {int((me > 100).sum())}",
                     'Seeds with busy ≥ 99%': int((y.sched_util >= 0.99).sum())})
write('appendix_offered_load', rows)
if os.path.exists('results/r3/summary_A.csv'):
    A = pd.read_csv('results/r3/summary_A.csv')
    write('appendix_r3_pilot', [{'Nodes / period': LABEL[r.scenario], 'Policy': PL[r.policy], 'Scale': f(r.scale, 3),
                                 'Seeds': r.seeds, 'DMR frozen → scaled (%)': f"{f(r.dmr_1, 2)} → {f(r.dmr_s, 2)}",
                                 'Busy frozen → scaled (%)': f"{f(r.util_1, 1)} → {f(r.util_s, 1)}",
                                 'Seeds busy ≥ 99% (frozen / scaled)': f'{r.sat_1} / {r.sat_s}'} for r in A.itertuples()])
    Bs = pd.read_csv('results/r3/summary_B.csv')
    write('appendix_r3_phase2', [{'Cost scale': f(r.scale, 1), 'Seeds': r.seeds,
                                  'DMR adaptive / K128 / K32 (%)': f"{f(r.dmr_adaptive, 2)} / {f(r.dmr_bestK, 2)} / {f(r.dmr_k32, 2)}",
                                  'Adaptive − K128 (pp) [95% CI]': ci(r.diff, r.lo, r.hi),
                                  'Util. adaptive / K128 / K32 (%)': f"{f(r.util_adaptive, 1)} / {f(r.util_bestK, 1)} / {f(r.util_k32, 1)}"}
                                 for r in Bs.itertuples()])

# ------------------------------------------------------------------------------------------------ r4 experiments
R4 = 'results/r4'
MECH = {'Risk-K32': 'K32', 'Risk-K512': 'K512 (reference)', 'Empirical-exact': 'Exact, realistic charge',
        'Exact@base': 'Exact, base charge only', 'Oracle@base': 'True-state oracle, base charge only',
        'Oracle@exact-cost': "True-state oracle, exact's charge", 'Prog-cert-eps0.05': 'Cert, ε = 0.05'}
if os.path.exists(f'{R4}/s_E3.csv'):
    E3 = pd.read_csv(f'{R4}/s_E3.csv')
    write('r4_mechanism', [{'Nodes / period': LABEL[r.scenario], 'Policy': MECH[r.policy], 'Seeds': r.n,
                            'DMR (%)': f(r.DMR, 2), 'Δ DMR vs K512 (pp) [95% CI]': '—' if r.policy == 'Risk-K512' else ci(r.dDMR, r.lo, r.hi),
                            'Util. (%)': f(r.util, 1), 'Mean loss': f(r.loss, 2), 'P99 (ms)': f(r.p99, 0)} for r in E3.itertuples()])
if os.path.exists(f'{R4}/s_E1.csv'):
    E1 = pd.read_csv(f'{R4}/s_E1.csv'); NMS = {'p2:M10_P2': '10 / 2 s', 'p2:M10_P2_rho70': '10 / 2 s, ρ = 0.7',
                                              'p2:M25_P2': '25 / 2 s', 'p2:M50_P2': '50 / 2 s'}

    def pshort(pol):
        return (pol.replace('Risk-adaptive[B=1000,a=0.02,e=4]', 'Adaptive').replace('Risk-adaptive[B=1000,a=0.02,e=0]', 'Slack-only')
                .replace('Risk-adaptive[B=1000,a=inf,e=4]', 'Backlog-only').replace('Risk-gap[g=inf,K=512,m=3]', 'Risk-gap')
                .replace('Risk-K', 'K'))
    write('appendix_r4_costval', [{'Scenario': NMS[r.scenario], 'Arm': pshort(r.policy), 'Seeds': r.n,
                                   'Charge / time, mean (ms)': f"{f(r.charge, 2)} / {f(r.time, 2)}",
                                   'Ratio time / charge': f(r.ratio, 2),
                                   'Charge / time, P95 (ms)': f"{f(r.charge_p95, 2)} / {f(r.time_p95, 2)}",
                                   'Charge / time, P99 (ms)': f"{f(r.charge_p99, 2)} / {f(r.time_p99, 2)}",
                                   'Cold / warm time (ms)': f"{f(r.cold_time, 2)} / {f(r.warm_time, 2)}",
                                   'Raw negative increments': int(r.neg)} for r in E1.itertuples()])
    write('appendix_r4_queue', [{'Scenario': NMS[r.scenario], 'Arm': pshort(r.policy), 'Busy (%)': f(100 * r.util, 1),
                                 'Backlog peak / at last measured arrival (tasks)': f"{f(r.backlog_peak, 1)} / {f(r.backlog_end, 1)}",
                                 'Queue wait P99 (ms)': f(r.qwait_p99, 1), 'Node compute util. (%)': f(100 * r.compute_util, 1),
                                 'Reserved occupancy (%)': f(100 * r.reserved_occ, 1)} for r in E1.itertuples()])
if os.path.exists(f'{R4}/s_E2.csv'):
    E2 = pd.read_csv(f'{R4}/s_E2.csv'); PN = {'Risk-K128': 'K128', 'Risk-K512': 'K512', 'Empirical-exact': 'Exact'}
    write('appendix_r4_factorial', [{'M': r.M, 'ρ': f(r.rho, 2), 'Pool cap (rows)': f'{int(r.cap):,}', 'Policy': PN[r.policy],
                                     'Seeds': r.n, 'DMR (%)': f(100 * r.DMR, 1), 'Busy (%)': f(100 * r.util, 1),
                                     'Seeds busy ≥ 99%': int(r.sat), 'Charge / time (ms)': f"{f(r.charge, 2)} / {f(r.time, 2)}",
                                     'Backlog peak': f(r.backlog_peak, 0)} for r in E2.itertuples()])
if os.path.exists(f'{R4}/s_E4.csv'):
    E4 = pd.read_csv(f'{R4}/s_E4.csv'); NM4 = {'M10_P2': '10 / 2 s', 'M10_P2_rho70': '10 / 2 s, ρ = 0.7', 'M25_P2': '25 / 2 s',
                                              'M50_P2': '50 / 2 s', 'M35_P2': '35 / 2 s (new size)'}
    write('r4_controls', [{'Scenario': NM4[r.scenario], 'Arm': r.arm, 'Seeds': r.n, 'DMR (%)': f(r.DMR, 2),
                           'Δ DMR vs reference (pp) [95% CI]': '—' if pd.isna(r.dDMR) else ci(r.dDMR, r.lo, r.hi),
                           'Util. (%)': f(r.util, 1), 'Δ util. (pp)': '—' if pd.isna(r.dDMR) else f(r.dUtil, 1),
                           'Δ P99 (ms) [95% CI]': '—' if pd.isna(r.dDMR) else ci(r.dP99, r.plo, r.phi, 0)} for r in E4.itertuples()])
if os.path.exists(f'{R4}/s_E4d.csv'):
    D4 = pd.read_csv(f'{R4}/s_E4d.csv'); rows = []
    for arm in D4.arm.unique():
        x = D4[D4.arm == arm].set_index('scale')
        rows.append({'Arm': arm, **{f'×{fc:g}: DMR / busy (%) [seeds ≥ 99%]': f"{f(x.loc[fc, 'DMR'], 1)} / {f(x.loc[fc, 'util'], 1)} [{int(x.loc[fc, 'sat'])}]"
                                    for fc in (0.5, 2.0)}})
    write('appendix_r4_stress', rows)
if os.path.exists(f'{R4}/s_E4e.csv'):
    W4 = pd.read_csv(f'{R4}/s_E4e.csv')
    write('appendix_r4_window', [{'Policy': 'Adaptive' if r.policy.startswith('Risk-adaptive') else ('K512' if r.policy == 'Risk-K512' else 'Adaptive − K512 (pp)'),
                                  'Seeds': int(r.n), 'DMR, 45 s window (%)': f(r.DMR_45s, 2), 'DMR, 15 s window (%)': f(r.DMR_15s, 2),
                                  'Busy 45 s / 15 s (%)': '—' if pd.isna(r.util_45s) else f"{f(r.util_45s, 1)} / {f(r.util_15s, 1)}",
                                  'Backlog peak / at last measured arrival (45 s)': '—' if pd.isna(r.backlog_peak_45s) else f"{f(r.backlog_peak_45s, 1)} / {f(r.backlog_end_45s, 1)}"}
                                 for r in W4.itertuples()])

# ------------------------------------------------------------------------------------------------ Phase 2
if os.path.exists('results/phase2/summary.json'):
    p = json.load(open('results/phase2/plan.json')); S = json.load(open('results/phase2/summary.json'))
    sec = pd.read_csv('results/phase2/confirm_secondary.csv')
    MS = pd.read_csv('results/phase2/mean_sensitivity.csv').set_index('scenario')
    NM = {'M10_P2': '10 / 2 s', 'M10_P2_rho70': '10 / 2 s, ρ = 0.7', 'M25_P2': '25 / 2 s', 'M50_P2': '50 / 2 s',
          'M10_P1': '10 / 1 s (held out)', 'M25_P2_rho70': '25 / 2 s, ρ = 0.7 (held out)'}
    ARM = {'adaptive': 'Adaptive', 'best_fixed': 'Best fixed K', 'global_fixed': 'Global fixed K',
           'slack_only': 'Slack-only', 'backlog_only': 'Backlog-only', 'risk_gap': 'Risk-gap',
           'kcap': 'Util.-target K', 'k32': 'K32'}

    def short(pol):
        pol = pol.replace('Risk-adaptive', '').replace('Risk-gap', '').replace('Risk-K', 'K = ')
        return pol.replace('[B=', 'B = ').replace(',a=', ' µs, α = ').replace(',e=', ', η = ').replace(
            '[g=', 'g = ').replace(',K=', ', K_hi = ').replace(',m=3]', '').rstrip(']').replace('inf', '∞')

    order = list(NM)
    rows = []
    for a in ARM:
        pols = [short(sec[(sec.scenario == sc) & (sec.arm == a)].policy.iloc[0]) for sc in order]
        if len(set(pols)) == 1:
            setting = pols[0]
        else:
            setting = ('K = ' + ' / '.join(x.replace('K = ', '') for x in pols[:4]) + ' (tuning scenarios); '
                       + ' / '.join(x.replace('K = ', '') for x in pols[4:]) + ' (held out)')
        rows.append({'Arm': ARM[a], 'Selection': ('lowest DMR per scenario; K(M) on held-out' if a == 'best_fixed' else
                                                  'not tuned: predicted utilization target 10%, floor K = 32' if a == 'kcap' else
                                                  'default (Risk-cache)' if a == 'k32' else
                                                  'lowest mean DMR over the four tuning scenarios'),
                     'Setting': setting})
    write('phase2_selection', rows)
    rows = []
    for r in S['primary']:
        x = sec[(sec.scenario == r['scenario'])].set_index('arm')
        p1 = sci(r['p_holm']); p2 = sci(MS.loc[r['scenario'], 'p_t_holm'])
        rows.append({'Scenario': NM[r['scenario']], 'Best K': r['best_fixed'].replace('Risk-K', ''),
                     'DMR adaptive / best K (%)': f"{f(x.loc['adaptive', 'DMR'], 2)} / {f(x.loc['best_fixed', 'DMR'], 2)}",
                     'HL (pp)': f(r['hl'], 3), 'SR Holm p': p1, 'Noninferiority': r['noninferiority'],
                     'Mean Δ (pp) [95% CI]': f"{f(r['mean'], 3)} [{f(r['lo'], 3)}, {f(r['hi'], 3)}]",   # r4 (m6): three decimals near the margin
                     't Holm p': p2, 'Mean UB (pp)': f(MS.loc[r['scenario'], 'ub_bonf'], 3)})
    write('phase2_primary', rows, widths=[14, 6, 13, 7, 9, 13, 20, 9, 8])
    rows = []
    for sc in NM:
        for a in ARM:
            y = sec[(sec.scenario == sc) & (sec.arm == a)].iloc[0]
            # r4 (m6): one interval per distinct policy pair; the primary interval for the tuned fixed K
            PRm = {r['scenario']: r for r in S['primary']}
            same = [b for b in ARM if b != a and b != 'adaptive' and sec[(sec.scenario == sc) & (sec.arm == b)].policy.iloc[0] == y.policy]
            if sc in PRm and (a == 'best_fixed' or 'best_fixed' in same):
                lo_, hi_ = PRm[sc]['lo'], PRm[sc]['hi']
            else:
                z_ = None
                lo_, hi_ = None, None
            first = next((b for b in ARM if b != 'adaptive' and sec[(sec.scenario == sc) & (sec.arm == b)].policy.iloc[0] == y.policy), a)
            src = sec[(sec.scenario == sc) & (sec.arm == first)].iloc[0] if a != 'adaptive' else y
            if lo_ is None:
                lo_, hi_ = src.dDMR_lo, src.dDMR_hi
            rows.append({'Scenario': NM[sc], 'Arm': ARM[a], 'DMR (%)': f(y.DMR, 2),
                         'Adaptive − arm, DMR (pp)': '—' if a == 'adaptive' else ci(y.dDMR, lo_, hi_),
                         'Util. (%)': f(y.util, 1),
                         'Adaptive − arm, util. (pp)': '—' if a == 'adaptive' else ci(y.dUtil, src.dUtil_lo, src.dUtil_hi, 1),
                         'P99 (ms)': f(y.p99, 0),
                         'Adaptive − arm, P99 (ms)': '—' if a == 'adaptive' else ci(y.dP99, src.dP99_lo, src.dP99_hi, 0)})
    write('phase2_arms', rows)
    rows = []
    for sc in NM:
        y = sec[(sec.scenario == sc) & (sec.arm == 'adaptive')].iloc[0]; ks = json.loads(y.Kshare)
        g = sec[(sec.scenario == sc) & (sec.arm == 'risk_gap')].iloc[0]
        rows.append({'Scenario': NM[sc], **{f'K{k} (%)': f(100 * ks.get(str(k), 0.0), 1) for k in cpol.KMENU},
                     'Risk-gap refines (%)': f(100 * g.refine_rate, 1)})
    write('phase2_chosenK', rows)
    PR = {r['scenario']: (r['mean'], r['lo'], r['hi']) for r in S['primary']}
    rows = []
    for sc in ('M10_P2', 'M10_P2_rho70', 'M25_P2', 'M50_P2', 'M10_P1', 'M25_P2_rho70'):
        y = sec[(sec.scenario == sc) & (sec.arm == 'best_fixed')].iloc[0]; ad = sec[(sec.scenario == sc) & (sec.arm == 'adaptive')].iloc[0]
        rows.append({'Scenario': NM[sc], 'Reference K': y.policy.replace('Risk-K', ''),
                     'Δ DMR (pp) [95% CI]': ci(*PR[sc]) if sc in PR else ci(y.dDMR, y.dDMR_lo, y.dDMR_hi),
                     'Mean util. adaptive / reference (%)': f"{f(ad.util, 1)} / {f(y.util, 1)}",
                     'Δ P99 (ms) [95% CI]': ci(y.dP99, y.dP99_lo, y.dP99_hi, 0)})
    write('phase2_tradeoff', rows)
    if os.path.exists('results/phase2/sensitivity_summary.csv'):
        s = pd.read_csv('results/phase2/sensitivity_summary.csv'); rows = []
        base = sec.set_index(['scenario', 'arm'])
        for sc in ('M10_P2', 'M25_P2'):
            for a in ('adaptive', 'best_fixed', 'global_fixed', 'k32'):
                r = {'Scenario': NM[sc], 'Arm': ARM[a]}
                for fct in (0.5, 2.0):
                    y = s[(s.scenario == sc) & (s.arm == a) & (s.scale == fct)].iloc[0]
                    r[f'DMR ×{fct:g} (%)'] = f(y.DMR, 2); r[f'Util. ×{fct:g} (%)'] = f(y.util, 1)
                rows.append(r)
        write('phase2_sensitivity', rows)
print(sorted(os.listdir(T)))

# r4: isolated single-process timing diagnostic (results/r4/timing_diag.jsonl)
import json as _json
_p = os.path.join(R, 'r4', 'timing_diag.jsonl') if 'R' in globals() else 'results/r4/timing_diag.jsonl'
if os.path.exists(_p):
    _rows = [_json.loads(l) for l in open(_p) if l.strip()]
    _d = pd.DataFrame(_rows)
    _d['Scenario'] = _d['scenario'].str.replace('p2:', '', regex=False).str.replace('_P2', ' nodes', regex=False).str.replace('M', '', regex=False)
    _d['Arm'] = _d['policy'].str.replace('Risk-adaptive[B=1000,a=0.02,e=4]', 'Adaptive', regex=False)
    _d['GC'] = _d['gc']
    _d['Charge (ms)'] = _d['charge_mean'].map(lambda v: f'{v:.2f}')
    _d['Measured mean (ms)'] = _d['time_mean'].map(lambda v: f'{v:.2f}')
    _d['P95 (ms)'] = _d['time_p95'].map(lambda v: f'{v:.2f}')
    _d['P99 (ms)'] = _d['time_p99'].map(lambda v: f'{v:.2f}')
    _d['Measured / charge'] = (_d['time_mean'] / _d['charge_mean']).map(lambda v: f'{v:.2f}')
    write('appendix_r4_timing', _d[['Scenario', 'Arm', 'GC', 'Charge (ms)', 'Measured mean (ms)', 'P95 (ms)', 'P99 (ms)', 'Measured / charge']])

# ------------------------------------------------------------------------------------------------ r5 follow-up
R5 = 'results/r5'
CELL = lambda scn: (int(scn.split('M')[1].split('_')[0]), float(scn.split('rho')[1]))
PN5 = {'Risk-K128': 'K128', 'Risk-K512': 'K512', 'Empirical-exact': 'Exact'}
if os.path.exists(f'{R5}/s_E5a.csv'):
    A = pd.read_csv(f'{R5}/s_E5a.csv')
    A[['M', 'rho']] = A.scenario.apply(lambda s: pd.Series(CELL(s)))
    A = A.sort_values(['M', 'rho', 'cap', 'policy'], key=lambda c: c.map({'Risk-K128': 0, 'Risk-K512': 1, 'Empirical-exact': 2}) if c.name == 'policy' else c)
    write('appendix_r5_timing', [{'M': int(r.M), 'ρ': f(r.rho, 2), 'Cap': f'{int(r.cap):,}', 'Arm': PN5[r.policy],
                                  'Charge (ms)': f(r.charge, 2), 'Measured (ms) [SD]': f"{f(r.time, 2)} [{f(r.time_sd, 2)}]",
                                  'Ratio [seed range]': f"{f(r.scale, 2)} [{f(r.ratio_min, 2)}–{f(r.ratio_max, 2)}]",
                                  'P95 (ms)': f(r.p95, 2), 'Offered load, charge / measured (%)': f"{f(100 * r.off_charge, 1)} / {f(100 * r.off_meas, 1)}",
                                  'Ratio, concurrent r4': f(r.r4_ratio, 2)} for r in A.itertuples()])
if os.path.exists(f'{R5}/s_E5b.csv'):
    B = pd.read_csv(f'{R5}/s_E5b.csv')
    B[['M', 'rho']] = B.scenario.apply(lambda s: pd.Series(CELL(s)))
    B['po'] = B.policy.map({'Risk-K128': 0, 'Risk-K512': 1, 'Empirical-exact': 2}); B['co'] = B.cost.map({'frozen': 0, 'measured': 1})
    B = B.sort_values(['M', 'rho', 'cap', 'po', 'co'])

    def rowsB(d):
        return [{'M': int(r.M), 'ρ': f(r.rho, 2), 'Cap': f'{int(r.cap):,}', 'Arm': PN5[r.policy],
                 'Charges': 'frozen' if r.cost == 'frozen' else f'rescaled (×{f(r.scale, 2)})',
                 'DMR (%)': f(r.DMR, 1), 'Busy (%)': f(r.busy, 1), 'Seeds ≥ 99%': f'{int(r.sat)}/{int(r.n)}',
                 'Δ DMR vs K128 (pp) [95% CI]': '—' if r.policy == 'Risk-K128' else ci(r.d_vs_K128, r.lo, r.hi, 1),
                 'Backlog boundary': f(r.backlog_boundary, 0), 'Queue wait P99 (s)': f(r.qwait_p99_ms / 1e3, 2)} for r in d.itertuples()]
    W5 = [4, 5, 6, 6, 16, 7, 7, 7, 17, 9, 9]
    write('r5_replay', rowsB(B[(B.M == 50) & (B.policy != 'Risk-K128')]), widths=W5)
    write('appendix_r5_replay', rowsB(B), widths=W5)
if os.path.exists(f'{R5}/s_E5c.csv'):
    C = pd.read_csv(f'{R5}/s_E5c.csv')
    CN = {'Exact@base - K512@base': 'Exact@base − K512@base (precision, equal charge)',
          'Oracle@base - Exact@base': 'Oracle@base − Exact@base (information, equal charge)',
          'Oracle@base - K512@base': 'Oracle@base − K512@base', 'K512@base - Risk-K512': 'K512@base − K512 (charge of K512)'}
    write('appendix_r5_mech', [{'Nodes / period': LABEL[r.scenario.replace('pl:', '')], 'Contrast': CN[r.contrast], 'Seeds': r.n,
                                'Δ DMR (pp) [95% CI]': ci(r['mean'], r.lo, r.hi), 'Busy, first / second (%)': f"{f(r.util_a, 1)} / {f(r.util_b, 1)}"}
                               for _, r in C.iterrows()])
if os.path.exists(f'{R5}/s_E5d.csv'):
    D = pd.read_csv(f'{R5}/s_E5d.csv')
    SN = {'Risk-adaptive[B=1000,a=0.02,e=4]': 'Adaptive', 'Risk-adaptive[B=1000,a=0.02,e=0]': 'Slack-only',
          'Risk-adaptive[B=1000,a=inf,e=4]': 'Backlog-only', 'Risk-K128': 'Tuned K128', 'Risk-K32': 'K32'}
    D['arm'] = D.policy.map(lambda p: SN.get(p, 'Threshold switch' if p.startswith('Thresh') else 'Utilization feedback' if p.startswith('UtilFB') else p))
    order = ['Adaptive', 'Slack-only', 'Backlog-only', 'Tuned K128', 'K32', 'Threshold switch', 'Utilization feedback']
    D['o'] = D.arm.map(order.index); D = D.sort_values(['scale', 'o'])
    write('appendix_r4_stress', [{'Cost scale': f'×{r.scale:g}', 'Arm': r.arm, 'DMR (%)': f(r.DMR, 1), 'Busy (%)': f(r.busy, 1),
                                  'Seeds ≥ 99%': f'{int(r.sat)}/{int(r.n)}',
                                  'Backlog peak, mean [max]': f"{f(r.backlog_peak, 0)} [{int(r.backlog_peak_max)}]",
                                  'Backlog boundary': f(r.backlog_boundary, 0), 'Queue wait P99 (ms)': f(r.qwait_p99_ms, 0)} for r in D.itertuples()])
