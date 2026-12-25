"""r5: focused follow-up to the review of r4 (descriptive). Stages, run in this order:

  plan     write results/r5/plan.json once and hash it (before any run)
  time     E5a  isolated timing: every cell of the r4 factorial (M {25,50} x cap {2000,8000} x rho {0.30,0.45} x
                {K128, K512, exact}, seeds 9501-9505) rerun one at a time in this single process, nothing else running
  replay   E5b  the same 120 runs with every charge scaled by the cell's measured-to-charge ratio from E5a
                (ratio of the mean measured time to the mean modeled charge over the five seeds); frozen-charge
                results (r4 E2) are kept side by side
  mech     E5c  K512@base (same draws as K512, base charge only) on the E3 pilot scenarios and seeds
  stressq  E5d  the 50-node cost-stress cases (0.5x, 2x; seeds 9401-9410) rerun with queue logging, all seven arms

Outcomes depend only on the charges, so E5b-E5d may run two processes in parallel; E5a may not.
Every stage reuses r4.job, so the simulation, scenarios, libraries and cost models are those of r4.
"""
import hashlib, json, os, sys, time
import numpy as np, pandas as pd
import r4

OUT = 'results/r5'
FX = [k for k in r4.SCN if k.startswith('fx:')]
POLS = ['Risk-K128', 'Risk-K512', 'Empirical-exact']
CAPS = [2000, 8000]
SEEDS = list(range(9501, 9506))


def write_once(name, obj):
    if os.path.exists(f'{OUT}/{name}'):
        sys.exit(f'{name} exists; it is written once')
    txt = json.dumps(obj, indent=1); open(f'{OUT}/{name}', 'w').write(txt)
    h = hashlib.sha256(txt.encode()).hexdigest(); open(f'{OUT}/{name}.sha256', 'w').write(f'{h}  {name}\n')
    log(f'{name} written, sha256 {h}'); print(h)


def verify(name):
    txt = open(f'{OUT}/{name}').read(); h = hashlib.sha256(txt.encode()).hexdigest()
    assert open(f'{OUT}/{name}.sha256').read().split()[0] == h, f'{name}: hash mismatch'
    return json.loads(txt), h


def log(msg):
    open(f'{OUT}/plan_log.txt', 'a').write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}  {msg}\n")


def run_serial(jobs, path):
    """One process, one run at a time (for isolated timing)."""
    have = set()
    if os.path.exists(path):
        d0 = pd.read_csv(path); have = set(zip(d0.scenario, d0.policy, d0.seed, d0.cap))
    todo = [j for j in jobs if (j[1], j[2], j[3], j[5] or 0) not in have]
    print(f'{len(todo)} runs to do', flush=True)
    for i, j in enumerate(todo):
        r = r4.job(j); cur = pd.read_csv(path) if os.path.exists(path) else None
        new = pd.DataFrame([r])
        (new if cur is None else pd.concat([cur, new], ignore_index=True)).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path); print(f'{i + 1}/{len(todo)}', flush=True)


def scales():
    t = pd.read_csv(f'{OUT}/timing.csv')
    g = t.groupby(['scenario', 'cap', 'policy']).agg(time=('time_mean', 'mean'), charge=('charge_mean', 'mean'))
    return (g.time / g.charge).to_dict()


def main(stage):
    os.makedirs(OUT, exist_ok=True)
    if stage == 'plan':
        write_once('plan.json', dict(
            purpose='r5 follow-up to the review of r4: isolated timing and matched-cost replay of the factorial (M3/M4), '
                    'K512 at base charge (M5), queue diagnostics for the cost-stress cases (M2)',
            E5a=dict(scenarios=FX, caps=CAPS, policies=POLS, seeds=SEEDS, protocol='single process, serial, nothing else '
                     'running; numerical libraries limited to one thread; log_tasks full'),
            E5b=dict(rule='scale = mean over the five seeds of measured time / mean over the five seeds of modeled charge, '
                     'per (scenario, cap, policy), applied to the Risk-cache base cost and the estimator increment '
                     '(the 0.1 ms fixed overhead unchanged); same seeds; reported beside the frozen-charge r4 E2 runs',
                     contrasts='each arm minus K128 at its own scale, seed-paired, 95% percentile bootstrap'),
            E5c=dict(scenarios=['pl:stale_P2', 'pl:scale25_P2'], policy='K512@base', seeds=list(range(9001, 9011)),
                     contrasts=['Exact@base - K512@base', 'Oracle@base - Exact@base', 'K512@base - Risk-K512']),
            E5d=dict(scenario='p2:M50_P2', scales=[0.5, 2.0], seeds=list(range(9401, 9411)),
                     arms='adaptive, best fixed (K128), Risk-K32, slack-only, backlog-only, the two selected r4 controls',
                     check='DMR must reproduce the archived r3 and r4 stress runs'),
            descriptive=True))
        return
    P, h = verify('plan.json')
    if stage == 'time':
        log(f'E5a started, plan sha256 {h}')
        J = [('E5a', s, p, sd, 1.0, c, True, False) for s in P['E5a']['scenarios'] for c in P['E5a']['caps']
             for p in P['E5a']['policies'] for sd in P['E5a']['seeds']]
        run_serial(J, f'{OUT}/timing.csv'); log('E5a finished')
    elif stage == 'replay':
        S = scales(); log(f'E5b started, plan sha256 {h}; scales ' + json.dumps({f'{k[0]}|{k[1]}|{k[2]}': round(v, 4) for k, v in S.items()}))
        J = [('E5b', s, p, sd, round(S[(s, c, p)], 6), c, True, False) for s in P['E5a']['scenarios'] for c in P['E5a']['caps']
             for p in P['E5a']['policies'] for sd in P['E5a']['seeds']]
        _par(J, f'{OUT}/replay.csv'); log('E5b finished')
    elif stage == 'mech':
        log(f'E5c started, plan sha256 {h}')
        J = [('E5c', s, 'K512@base', sd, 1.0, None, False, False) for s in P['E5c']['scenarios'] for sd in P['E5c']['seeds']]
        _par(J, f'{OUT}/mech.csv'); log('E5c finished')
    elif stage == 'stressq':
        log(f'E5d started, plan sha256 {h}')
        p = json.load(open('results/phase2/plan.json')); S4 = json.load(open('results/r4/selection.json'))
        arms = sorted({p['adaptive'], 'Risk-K128', 'Risk-K32', p['slack_only'], p['backlog_only'], S4['thresh'], S4['ufb']})
        J = [('E5d', P['E5d']['scenario'], a, sd, f, None, True, False) for f in P['E5d']['scales'] for a in arms
             for sd in P['E5d']['seeds']]
        _par(J, f'{OUT}/stress_q.csv'); log('E5d finished')


def _par(jobs, path):
    r4.run_jobs(jobs, path)


if __name__ == '__main__':
    main(sys.argv[1])
