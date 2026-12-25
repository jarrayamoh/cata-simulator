"""Check that freshly computed tuning results reproduce the selections recorded in an archived plan.
Usage: python verify_plans.py phase2 | r4"""
import sys, json
import pandas as pd
which = sys.argv[1]
if which == 'phase2':
    import phase2 as p2
    sel, _ = p2.select(pd.read_csv('results/phase2/tune.csv'))
    p = json.load(open('results/phase2/plan.json'))
    for k in ('best_fixed', 'global_fixed', 'adaptive', 'slack_only', 'backlog_only', 'risk_gap'):
        assert sel[k] == p[k], (k, sel[k], p[k])
elif which == 'r4':
    import r4
    d = pd.read_csv('results/r4/runs.csv'); d = d[d.exp == 'E4a']; s = json.load(open('results/r4/selection.json'))
    m = d.groupby(['scenario', 'policy'])[['DMR', 'sched_util']].mean().reset_index()
    for fam, pols in (('thresh', r4.THRESH), ('ufb', r4.UFB)):
        y = m[m.policy.isin(pols)].groupby('policy')[['DMR', 'sched_util']].mean().reset_index()
        assert y[y.DMR <= y.DMR.min() + 0.001].sort_values('sched_util').iloc[0].policy == s[fam], fam
print(which, 'selections reproduced')
