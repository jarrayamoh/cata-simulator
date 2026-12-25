"""r1 (review M16): immutable manifest of code, configuration, seeds, cost model, plan and platform.
Writes MANIFEST.json; SHA256SUMS covers every file of the archive (written by the packaging step)."""
import hashlib, json, glob, os, platform, sys
import numpy as np, pandas as pd, scipy
import qaca_sim as q, experiments as ex, capture as cp, phase2 as p2
from dataclasses import asdict


def h(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


code = {p: h(p) for p in sorted(glob.glob('*.py') + glob.glob('tests/*.py') + glob.glob('*.sh'))}
cfgs = {name: asdict(c) for name, c in {**cp.scenarios(), **{f'phase2:{k}': v for k, v in p2.SC.items()}}.items()}
man = dict(release='1.0.0', simulator=q.SIM_VERSION, base='QACA simulator v3.1.3 (Zenodo 10.5281/zenodo.25308443)',
           python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
           platform=platform.platform(), cpu_count=os.cpu_count(),
           seeds=dict(calibration=ex.CAL_SEEDS, capture=cp.PILOT_SEEDS, pilot='9001-9010 (9001-9005 at 50 nodes)',
                      tuning=p2.TUNE_SEEDS, confirmation=json.load(open('results/phase2/plan.json'))['seeds']),
           cost_fit_sha256=h('results/phase1/cost_fit.json'),
           plan_sha256=open('results/phase2/plan.json.sha256').read().split()[0],
           r3_plan_sha256=open('results/r3/plan.json.sha256').read().split()[0],
           r4_plan_sha256=open('results/r4/plan.json.sha256').read().split()[0],
           r4_selection_sha256=open('results/r4/selection.json.sha256').read().split()[0],
           r5_plan_sha256=open('results/r5/plan.json.sha256').read().split()[0],
           pytest='9.1.1', hardware='2-vCPU Intel Xeon cloud VM, 1 thread per core, 7 GB; BLAS/OpenMP threads 1; two worker processes',
           r4_seeds=dict(factorial='9501-9505', heldout35='9601-9610', stress='9401-9410', window='9401-9405', mechanism='9001-9010', r5_timing_and_replay='9501-9505', r5_stress='9401-9410'),
           code_sha256=code, configs=cfgs)
json.dump(man, open('MANIFEST.json', 'w'), indent=1, default=str)
print('MANIFEST.json written,', len(code), 'code files')
