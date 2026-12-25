# CATA simulator 1.0.0

Code, data and results of the simulation study "Computation–Quality Trade-offs in Deadline-Aware Edge–Cloud Dispatch:
A Simulation Study" by Mohamed Jarraya (manuscript, 2026).

The study asks how much computation a serial edge–cloud dispatcher should spend on estimating placement risk when every
decision is charged its modeled computation time in the simulated clock. The simulator is a copy of the QACA simulator
v3.1.3 (Zenodo, https://doi.org/10.5281/zenodo.25308443), labeled `SIM_VERSION = '3.1-cata-r1'`, with two changes listed
under Files. The published QACA archive is unchanged.

**Quick start**

    pip install -r requirements.txt
    python -m pytest -q tests         # 16 tests, a few seconds
    sh regenerate.sh                  # tables and figures from the frozen results, minutes

The `.sh` scripts need a Unix shell (Linux, macOS, or WSL or Git Bash on Windows) in which `python3` is this environment.

**License and citation.** MIT License (`LICENSE`). Please cite the release as given in `CITATION.cff`.

**Labels.** r1 to r6 are internal revisions made before the first release; r3, r4 and r5 also name result batches in
`results/`. `CHANGELOG.md` gives the history.

## Tables and figures of the paper

| Paper | File |
|---|---|
| Table 1 | qualitative comparison, not generated |
| Table 2 | `results/tables/scenario_table.md` |
| Table 3 | `results/tables/phase1_cost.md` |
| Table 4 | `results/tables/phase1_libsize.md` |
| Table 5 | `results/tables/phase1_costfit.md` |
| Table 6 | `results/tables/phase1_util.md` |
| Table 7 | `results/tables/r5_replay.md` |
| Table 8 | `results/tables/phase1_quality.md` |
| Table 9 | `results/tables/phase1_decomp.md` |
| Table 10 | `results/tables/phase1_pilot.md` |
| Table 11 | `results/tables/phase1_vsK512.md` |
| Table 12 | `results/tables/r4_mechanism.md` |
| Table 13 | `results/tables/phase2_selection.md` |
| Table 14 | `results/tables/phase2_primary.md` |
| Table 15 | `results/tables/phase2_arms.md` |
| Table 16 | `results/tables/phase2_chosenK.md` |
| Table 17 | `results/tables/r4_controls.md` |
| Table 18 | `results/tables/phase2_sensitivity.md` |
| Table 19 | `results/tables/phase2_tradeoff.md` |
| Table A.1 | `results/tables/appendix_pilot_seeds.md` |
| Table A.2 | `results/tables/phase1_perm.md` |
| Table A.3 | `results/tables/phase1_calib.md` |
| Table A.4 | `results/tables/appendix_reliability.md` |
| Table A.5 | `results/tables/appendix_offered_load.md` |
| Table A.6 | `results/tables/appendix_r3_pilot.md` |
| Table A.7 | `results/tables/appendix_r3_phase2.md` |
| Table A.8 | `results/tables/appendix_effects_by_seed.md` |
| Table A.9 | `results/tables/appendix_calibration_nodes.md` |
| Table A.10 | `results/tables/appendix_r4_costval.md` |
| Table A.11 | `results/tables/appendix_r4_timing.md` |
| Table A.12 | `results/tables/appendix_r4_factorial.md` |
| Table A.13 | `results/tables/appendix_r4_queue.md` |
| Table A.14 | `results/tables/appendix_r4_stress.md` |
| Table A.15 | `results/tables/appendix_r4_window.md` |
| Table A.16 | `results/tables/appendix_r5_timing.md` |
| Table A.17 | `results/tables/appendix_r5_replay.md` |
| Table A.18 | `results/tables/appendix_r5_mech.md` |
| Figure 1 | `results/figures/fig1_frontier.pdf`, `.png` |
| Figure 2 | `results/figures/fig2_paired.pdf`, `.png` |
| Figure 3 | `results/figures/fig3_forest.pdf`, `.png` |

## Files

| File | Purpose |
|---|---|
| `qaca_sim.py`, `experiments.py` | Copied simulator (two changes: optional `extra_cost`, monotone-time assertion) |
| `capture.py` | Decision states → `results/phase1/decisions_*.npz` |
| `estimators.py` | Fixed K, exact (vectorized + scalar reference), certified progressive, statistical progressive |
| `bench.py`, `run_bench.sh`, `bench_libsize.py`, `bench_perm.py` | Offline benchmarks → `results/phase1/bench_*.csv` |
| `fit_costs.py` | Cost models and held-out validation → `cost_fit.json`, `cost_validation.csv` |
| `miss_calibration.py` | Miss-probability calibration and fallback share |
| `cata_policies.py` | Estimators as policies; adaptive budget; risk-gap allocation |
| `pilot.py` | Phase 1 system-level pilot → `results/phase1/pilot.csv` |
| `phase2.py` | `tune`, `plan` (written once, hashed), `confirm`, `sensitivity`, `analyze` → `results/phase2/` |
| `make_tables.py`, `make_figures.py` | Tables 2–19 and A.1–A.18 and all figures of the paper → `results/tables`, `results/figures` |
| `make_manifest.py` | `MANIFEST.json` (code hashes, configurations, seeds, versions) |
| `analysis_r2.py` | Post hoc mean-based noninferiority sensitivity (r2) |
| `r3_sensitivity.py` | Predeclared cost sensitivity of near-boundary configurations (r3) |
| `analysis_r4.py` | r4 reanalyses of frozen results → `results/r4a/` |
| `r4.py` | r4 experiments: `plan`, `run1`, `select`, `run2`, `e1q` → `results/r4/` (plan and selection written once and hashed) |
| `r4_analyze.py` | r4 summaries → `results/r4/s_*.csv` |
| `timing_diag.py` | Isolated single-process timing of one configuration (gc on/off); appends to a JSONL file |
| `r5.py`, `r5_analyze.py` | r5 follow-up (`plan`, `time`, `replay`, `mech`, `stressq`) and its summaries → `results/r5/` |
| `smoke_build.sh` | Reduced smoke workflow in a new directory (see below) |
| `verify_plans.py` | Checks that fresh tuning reproduces the archived Phase 2 and r4 selections |
| `regenerate.sh`, `build_all.sh` | The two rebuild commands (see below) |
| `tests/test_estimators.py` | 16 tests |

## Reproduce

Three commands:

    pip install -r requirements.txt
    sh regenerate.sh                  # (a) the tables and figures from the frozen results; minutes
    sh smoke_build.sh /path/to/new    # (c) reduced smoke workflow in a new directory: tests, plan checks, three short
                                      #     simulations compared with archived outcomes, regeneration and
                                      #     comparison with the archived tables; minutes
    sh build_all.sh /path/to/new_dir  # (b) the whole experiment in a new directory with fresh logs; about 10-12 hours on two cores

`regenerate.sh` and `smoke_build.sh` were run by the author on the delivered archive. `build_all.sh` was not run end to
end; its stages were each run during the study, in the order listed.

**What is reproducible.** (i) Simulated outcomes (DMR, busy fractions, queues) are reproducible from the archived
inputs (frozen cost models, plans, libraries) because the simulated clock advances by the modeled charges, not by
measured time. Exact equality was checked only in the pinned environment below; other versions of Python, NumPy or
pandas, or other hardware, may change floating-point results and therefore outcomes.
(ii) Measured times are specific to the hardware, the software versions and what else runs on the host; a rebuild on
other hardware will produce other timings and, through `fit_costs.py`, other cost models and other results.
(iii) `regenerate.sh` rebuilds the tables and figures from frozen outputs. It reruns the per-run
summaries of r2-r5 (analysis_r2, r3 analyze, analysis_r4, r4_analyze, r5_analyze) but reads these archived derived
files as inputs without recomputing them: `results/phase2/summary.json` and `results/phase2/sensitivity_summary.csv`
(from `phase2.py analyze`), `results/phase1/cost_fit.json` and `results/phase1/cost_validation.csv` (from
`fit_costs.py`), and `results/phase1/miss_calibration_summary.csv` (from `miss_calibration.py`). It is a frozen-output
rebuild, not a rebuild from raw per-run rows only; `build_all.sh` recomputes those files.
`smoke_build.sh` copies the same inputs and fails (nonzero exit) if any of its three spot simulations differs from its
archived outcome or if any regenerated table differs from the archived one. Figures are not compared.

`build_all.sh` copies the archived plans and selections with their SHA-256 files as immutable inputs, so the
confirmation stages verify them instead of writing new ones, and `verify_plans.py` checks that the fresh tuning
reproduces the archived selections. Stages can also be run one by one in the order listed in `build_all.sh`.
The r4 calibration cache (`results/r4/calib/`, 1.7 GB) is not shipped; `r4.py` rebuilds it.

**Environment.** Results were produced on a 2-vCPU Intel Xeon cloud virtual machine (1 thread per core, 7 GB memory),
Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, Matplotlib 3.11.2, pytest 9.1.1, with BLAS/OpenMP threads set
to 1. The experiment stages ran two worker processes in parallel, except the isolated timing runs
(`timing_diag.py`, `r5.py time`), which ran one at a time with nothing else running. All times are **measured elapsed wall time**
(`time.perf_counter_ns`), not CPU time; result columns named `cpu_*` hold this wall time for historical reasons.
Timings are specific to this machine; rerun the benchmark and `fit_costs.py` before using the cost models elsewhere.
Under two concurrent processes, measured policy time at 25 and 50 nodes was up to 2.4 times the modeled charge;
alone, 0.88–1.12 times (Tables A.10 and A.11). Simulated outcomes depend only on the modeled charges.

## Known data issues (frozen data kept unchanged)

- `results/r4/runs.csv`, column `qwait_p99_ms`: for E1 the corrected dispatcher queue-wait percentile is in
  `results/r4/runs_e1q.csv` (used by `r4_analyze.py`). For E2, E4b, E4c and E4e, the archived values are the telemetry
  query wait (0 for these policies), not the dispatcher queue wait; no table uses them. Corrected values for the
  factorial cells are in `results/r5/timing.csv` (same charges and outcomes as E2).
- `backlog_end` (r4 and r5 rows) is the dispatcher backlog at the last measured arrival, not at the window boundary;
  `backlog_boundary` (r5 rows only) is the backlog at the window boundary. E5c (`results/r5/mech.csv`) has no queue
  diagnostics.

## Seeds

Calibration 101–103; capture 9001–9004; pilot 9001–9010 (9001–9005 at 50 nodes); tuning 9301–9308;
confirmation 9401–9425 (sensitivity: 9401–9410); r4: factorial 9501–9505, held-out 35 nodes 9601–9610,
stress 9401–9410, longer window 9401–9405, mechanism on the pilot seeds 9001–9010.

## Deviations

1. **Sensitivity stage, first attempt.** The first implementation scaled each policy's cost but not the base charge
   already spent before evaluation; at scale 0.5 this gave negative incremental charges, which the monotone-time
   assertion stopped. The corrected stage scales the Risk-cache base-cost coefficients (plan, choose) and every
   estimator's incremental cost; it does not scale the fixed 0.1 ms dispatch overhead or the 3.2 µs slack charge.
   (The historical entry in `plan_log.txt` says "the whole decision cost"; that wording is imprecise and is clarified
   by a dated r3 entry, the original line being kept as recorded.) The same entry names a file of partial rows,
   `sensitivity_failed_partial.csv`. That file was not found when the archive was assembled: the aborted run writes
   results only every ten runs and stopped within its first runs, and the move command ran silently. Whether any row
   had been written cannot now be established; no row of the failed attempt is used. The plan and the confirmation
   are unchanged, and at scale 1 the corrected code reproduces the confirmation runs.
2. **Cost-sensitivity analysis added after review round 3** (`r3_sensitivity.py`, `results/r3/`). Its plan was written
   and hashed (`results/r3/plan.json.sha256`, `results/r3/plan_log.txt`) before its runs; it is descriptive and not
   part of the original confirmation plan.
3. **r4 experiments** (`r4.py`, `results/r4/`). The plan (sha256 0bcc4aa8…) and the selection of the two new controls
   (sha256 7863b73a…) were written and hashed before the runs that used them (`results/r4/plan_log.txt`). The first
   `run1` was interrupted (its worker recycling recalibrated libraries); completed rows were kept and the stage was
   restarted with a calibration cache, as logged. All r4 results are descriptive.
4. **Added after the r4 plan.** (i) `timing_diag.py`: single configurations rerun alone with gc on/off, because the
   parallel instrumented runs measured much more time than charged (`results/r4/timing_diag.jsonl`). (ii) The first
   analysis pass read the dispatcher queue-wait percentile from the telemetry query-wait column; `r4.py e1q` reran the
   84 deterministic E1 runs to recompute it (`runs_e1q.csv`); all 84 reproduce the first-pass DMR.

5. **r5 follow-up** (`r5.py`, `results/r5/`). Plan hashed before the runs; descriptive.

The plan hashes and `plan_log.txt` files are local records of sequencing, not an external preregistration.

## Version labels and retained logs

The simulator label `SIM_VERSION = '3.1-cata-r1'` names the simulator code that produced every Phase 1–2 result and
was recorded in `plan.json`; it is kept unchanged. Later archive revisions changed only logging (r2: a float64 task-log
option) and made the nonnegative charge explicit in `finish()` (r2, never binding), neither of which changes any
simulated outcome (`pilot_r2.csv` reproduces every outcome of `pilot.csv`). The float64 per-task logs used for
`pilot_r2.csv` were transient: each run's cohort means were computed in memory and only the per-run rows are retained.
Phase 2 retains per-run rows and per-run chosen-K histograms; ordered per-task sequences are not retained. r4 retains
ordered per-task audit traces for seed 9401 at 25 nodes (`results/r4/traces/`: task, arrival, start, dispatch,
completion, node, K, slack, backlog q0, raw and clamped increment, measured time) and per-run rows for every r4 run.
The traces do not contain the residual-pool identifier; a decision-level audit of pool selection is not possible from them.
`results/phase1/pilot.csv` (original) and `pilot_r2.csv` (r2 rerun) are both retained; the plan logs give the dated entries.
