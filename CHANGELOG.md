# Changelog

## 1.0.0 — first public release

Content of the internal archive revision r6, prepared for publication. No simulation was rerun and no result changed.

- The internal manuscript draft and its assembly scripts are not included. `regenerate.sh` and `smoke_build.sh` now stop
  at the tables and figures, and `smoke_build.sh` compares every regenerated table with the archived one.
- `make_figures.py` also writes vector PDF files. Figures are numbered as in the paper (2: per-seed differences,
  3: comparison with every arm), and the notes printed under two figures were removed because the captions repeat them.
- The qualitative comparison with prior work (Table 1 of the paper) is no longer generated here.
- Added `LICENSE`, `CITATION.cff`, this changelog and the table map in the README.

# Internal revisions before the release

The study was reviewed several times before submission. Labels such as "M1" or "R2-1", here and in code comments, name
the points raised in those pre-submission reviews. Table and figure numbers in this part are those of the draft of the time.

## r1 (review round 1)

| Item | Change |
|---|---|
| M1 | `capture.py` stores per-decision speed and tier vectors, task id, Risk-cache's choice and true completion times; four capture seeds; `bench.py` samples decisions stratified across seeds and replays Risk-cache's choice (100% reproduced) |
| M2, M7 | One epoch convention for every policy (evaluate at t0, dispatch at t0 + c); no policy advances time; `World.advance` asserts that time never moves backward |
| M3 | β = 1 (primary) and 10 (stale, Phase 2) documented; pilot adds the primary condition with β = 10 |
| M8 | Nonnegative least-squares cost fits per M, z = 2 fitted separately, held-out validation (`cost_validation.csv`); cost-scale sensitivity 0.5× / 2× |
| M9 | `bench_libsize.py` (fixed pool sizes across M); Phase 2 windows 5 / 15 s at 25 and 50 nodes |
| M10, M14 | Counterfactual decomposition (estimator vs model error); `miss_calibration.py` (miss calibration, fallback share) |
| M12 | Per-pool identically seeded permutations; false eliminations; `bench_perm.py` (five independent permutations) |
| M6, M4 | Phase 2 rerun on new seeds with K(M) lookup, utilization-capped K, slack-only and backlog-only ablations, risk-gap allocation, two held-out scenarios, one-sided noninferiority (Wilcoxon, Holm) |
| M16 | `MANIFEST.json`, `requirements.txt`, K and refinement logs per run, 12 tests with decision-identity checks |

## r2 (review round 2)

| Item | Change |
|---|---|
| R2-1 | `analysis_r2.py`: post hoc mean-based noninferiority sensitivity (paired t, Holm; simultaneous Bonferroni bound) → `results/phase2/mean_sensitivity.csv`; the declared plan and its analysis are unchanged |
| R2-2 | `pilot.py` logs, per measured task, the modeled charge from the run loop and the measured CPU of the same task (float64 task logs, `qaca_sim.run(log_tasks='full')`); full pilot rerun → `results/phase1/pilot_r2.csv` (DMR identical to `pilot.csv` in all 435 runs); `finish()` clamps the increment at zero explicitly |
| R2-3 | Table 7 per-seed ranges; reliability table from `miss_calibration.csv` |
| R2-5 | Chosen-K data are per-run histograms over all decisions (warm-up and drain included); ordered per-task K sequences are not retained for Phase 2. The plan hash and `plan_log.txt` record local sequencing, not an independent timestamp |

## r3 (review round 3)

| Item | Change |
|---|---|
| R3 | `r3_sensitivity.py`: predeclared cost sensitivity of the near-boundary pilot arms (scaled to measured/charge ratio) and of the 50-node Phase 2 arms (0.5× / 2×) → `results/r3/`, plan hashed before the runs |

## r4 (independent review of r3)

| Item | Change |
|---|---|
| M1 | `analysis_r4.py`: net and absolute estimator effects, harmful/beneficial shares, miss transitions, model gap, per capture seed → `results/r4a/A1_*` |
| M2, M9 | Queue and node diagnostics (busy fraction, backlog peak/end, dispatcher queue-wait P99, node compute utilization, reserved occupancy); drain check on every r4 run; 45 s window (E4e) |
| M3 | E1: full-policy measured time vs modeled charge for every Phase 2 arm, cold/warm, P95/P99, by backlog; raw negative increments counted (`_Est.NEG`); ordered audit traces (`results/r4/traces/`); isolated single-process timing with gc on/off (`timing_diag.py`) |
| M4 | E2: factorial M {25, 50} × pool cap {2000, 8000} × ρ {0.30, 0.45} |
| M5 | Calibration for all candidate nodes by tier and rank (`results/r4a/A4_*`); E3 mechanism: true-state oracle and exact choice at base or realistic charge |
| M6 | Direct paired contrasts with K512 (`results/r4a/A2_vs_K512.csv`) |
| M7 | Per-seed paired-difference figure (`fig3_paired.png`); SciPy test settings; exploratory sign test (`A3_*`) |
| M8 | E4: backlog-threshold switch and utilization-feedback control (tuned, selected, hashed), held-out 35-node size with explicit cost interpolation, 50-node stress with slack-only/backlog-only/new controls |
| M10 | Certified evaluator with ε = 0.05 as a policy (E3) |
| M12 | `regenerate.sh` and `build_all.sh`; `verify_plans.py`; pinned pytest; 16 tests (`log_tasks='full'`, cost scale, ties, raw negative increments, explicit cost interpolation); `cost_us` interpolates between fitted sizes and raises outside them instead of falling back to the nearest size |

## r6 (follow-up review of r5)

Reporting and documentation only; no simulation was rerun and no result file changed.

| Item | Change |
|---|---|
| M2 | "Known data issues" section below; A13/A15 headers and caption state the backlog and queue-wait coverage exactly |
| M4, M5 | Manuscript wording (observed mean DMR; charges rescaled to isolated measured times; small observed differences) |
| M12 | `smoke_build.sh` exits nonzero on any mismatch and describes its check as document-XML equality; the derived inputs read by `regenerate.sh` are listed; reproducibility scoped to the pinned environment; runtime 10-12 h throughout |

## r5 (independent review of r4)

| Item | Change |
|---|---|
| M3, M4 | `r5.py time`: every factorial cell (M {25, 50} × cap × ρ × {K128, K512, exact}, seeds 9501–9505) rerun alone in one process (E5a); `r5.py replay`: the same runs with each cell's charges scaled by its isolated measured-to-charge ratio (E5b), beside the frozen-charge runs; offered decision load with charged and measured times |
| M5 | `r5.py mech`: K512@base (same draws as K512, base charge only) on the mechanism scenarios (E5c); equal-charge contrasts |
| M2 | `r5.py stressq`: the 50-node stress cases rerun with queue logging (E5d); backlog at the true window boundary (`backlog_boundary`); `backlog_end` documented as the value at the last measured arrival |
| M12 | `make_figures.py` reads `pilot_r2.csv` (the file a full rebuild writes); `timing_diag.py` appends to `results/r4/timing_diag.jsonl`; `build_all.sh` copies `fig1_offsets.json` and runs r5; new `smoke_build.sh`; Pandoc pinned |

The r5 plan was written and hashed before any r5 run (`results/r5/plan.json`, `results/r5/plan_log.txt`).
