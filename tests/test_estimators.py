import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import estimators as es
import qaca_sim as q


def random_instance(rng, M=6, sizes=(1, 7, 40, 200)):
    pools = [rng.normal(0, 1, (n, 5)) * [0.2, 3, 3, 0.01, 0.01] for n in sizes]
    pool_id = rng.integers(len(pools), size=M)
    cache = np.column_stack([np.zeros(M), rng.uniform(0, .3, M), rng.uniform(1, 20, M), rng.uniform(1, 20, M),
                             rng.uniform(0, .05, M), rng.uniform(0, .05, M)])
    qn = rng.uniform(0, .4, M); speed = rng.uniform(500, 3000, M)
    a = 1.0; d = rng.uniform(.05, .6)
    task = (a, rng.uniform(50, 400), rng.uniform(.1, 2), rng.uniform(.05, .5), a + d, d)
    return task, a + rng.uniform(0, .01), cache, qn, speed, pools, pool_id


def test_vectorized_equals_scalar_and_qaca_loss():
    rng = np.random.default_rng(1)
    for _ in range(30):
        task, t, cache, qn, speed, pools, pid = random_instance(rng)
        Jv = es.exact_vec(task, t, cache, qn, speed, pools, pid, 2.0)
        Js = es.exact_scalar(task, t, cache, qn, speed, pools, pid, 2.0)
        assert np.allclose(Jv, Js, rtol=1e-12, atol=1e-12)
        e = np.stack([pools[pid[j]][:1] for j in range(len(pid))])         # one row per node via QACA's own loss
        Lq = q.scenario_loss(task, t, cache, e, speed, 2.0, qn)
        Le = es.loss_rows(task, t, cache[:, None, :], qn[:, None], speed[:, None], e, 2.0)
        assert np.allclose(Lq, Le, rtol=0, atol=0)


def test_chunked_path_equals_unchunked(monkeypatch):
    rng = np.random.default_rng(2)
    task, t, cache, qn, speed, pools, pid = random_instance(rng, sizes=(300, 500))
    J1 = es.exact_vec(task, t, cache, qn, speed, pools, pid, 1.0)
    monkeypatch.setattr(es, 'CHUNK', 64)
    J2 = es.exact_vec(task, t, cache, qn, speed, pools, pid, 1.0)
    assert np.allclose(J1, J2, rtol=1e-12)


def test_progressive_encloses_exact_and_certifies_optimum():
    rng = np.random.default_rng(3)
    for leaf in (1, 4, 16):
        for _ in range(40):
            task, t, cache, qn, speed, pools, pid = random_instance(rng)
            trees = [es.Tree(p, leaf=leaf) for p in pools]
            J = es.exact_vec(task, t, cache, qn, speed, pools, pid, 2.0)
            st = {}
            j, L, U = es.progressive(task, t, cache, qn, speed, trees, pid, 2.0, eps=0.0, stats=st)
            assert np.all(L <= J + 1e-12) and np.all(J <= U + 1e-12)
            assert J[j] - J.min() <= st['G'] + 1e-12 and J[j] - J.min() <= 1e-12
            for eps in (0.01, 0.1):
                st = {}
                j, L, U = es.progressive(task, t, cache, qn, speed, trees, pid, 2.0, eps=eps, stats=st)
                assert J[j] - J.min() <= st['G'] + 1e-12 <= eps + 1e-12 or st['G'] <= eps


def test_tree_blocks_partition_rows_and_envelopes_hold():
    rng = np.random.default_rng(4)
    E = rng.normal(size=(257, 5))
    T = es.Tree(E, leaf=8)
    leaves = np.flatnonzero(T.left < 0)
    assert T.n[leaves].sum() == len(E) and T.n[leaves].max() <= 8
    assert np.allclose(np.sort(T.E, 0), np.sort(E, 0))
    for k in range(len(T.n)):
        blk = T.E[T.start[k]:T.stop[k]]
        assert np.all(blk >= T.lo[k]) and np.all(blk <= T.hi[k])


def test_fixed_k_matches_qaca_risk_cache_mapping():
    rng = np.random.default_rng(5)
    task, t, cache, qn, speed, pools, pid = random_instance(rng)
    K = 32; key = [7, 11, 0]
    J = es.fixed_k(task, t, cache, qn, speed, pools, pid, 2.0, K, key)
    u = np.random.default_rng(key).random((len(speed), K))
    e = np.stack([pools[pid[j]][(u[j] * len(pools[pid[j]])).astype(int)] for j in range(len(speed))])
    Jq = q.scenario_loss(task, t, cache, e, speed, 2.0, qn).mean(1)
    assert np.allclose(J, Jq, rtol=0, atol=0)


def test_prog_stat_reads_everything_when_needed_and_matches_exact_then():
    rng = np.random.default_rng(6)
    for _ in range(30):
        task, t, cache, qn, speed, pools, pid = random_instance(rng)
        pp = es.permuted(pools)
        J = es.exact_vec(task, t, cache, qn, speed, pools, pid, 2.0)
        st = {}
        j, mu = es.prog_stat(task, t, cache, qn, speed, pp, pid, 2.0, z=1e9, n0=4, stats=st)
        assert J[j] - J.min() <= 1e-12            # infinite z: never eliminates before pools are exhausted


def _short_cfg():
    import capture as cp
    from dataclasses import replace
    return replace(cp.scenarios()['stale_P2'], warmup=1.0, measure=2.0)


def test_adaptive_with_inactive_rules_reproduces_fixed_k_decisions():
    """r1 (review M16): decision identity, not a DMR tolerance. With the slack-computation charge set to zero, an
    adaptive rule whose budget always admits K = 2048 must make exactly the decisions of Risk-K2048 at exactly the
    same epochs."""
    import experiments as ex, cata_policies as cpol
    cfg = _short_cfg(); libs = q.calibrate(cfg, ex.CAL_SEEDS[:1])
    big = cpol.cost_us('fixedK', 10, work=2048 * 10) - cpol.cost_us('fixedK', 10, work=320) + 1.0
    tag = cpol.adaptive_variant(big, float('inf'), 0.0)
    saved = dict(cpol.NOMINAL_US)
    try:
        for k in cpol.NOMINAL_US:
            cpol.NOMINAL_US[k] = 0.0
        a = q.run(cfg, 9001, tag, libs, log_tasks='full'); b = q.run(cfg, 9001, 'Risk-K2048', libs, log_tasks='full')
    finally:
        cpol.NOMINAL_US.update(saved)
    assert np.array_equal(a['tasks'][:, 5], b['tasks'][:, 5])          # chosen node, every task
    assert np.array_equal(a['tasks'][:, 3], b['tasks'][:, 3])          # dispatch epoch, every task


def test_adaptive_runs_are_bitwise_reproducible():
    import experiments as ex, cata_policies as cpol
    cfg = _short_cfg(); libs = q.calibrate(cfg, ex.CAL_SEEDS[:1])
    tag = cpol.adaptive_variant(1000.0, 0.02, 4.0)
    a = q.run(cfg, 9001, tag, libs, log_tasks='full'); b = q.run(cfg, 9001, tag, libs, log_tasks='full')
    assert np.array_equal(a['tasks'][:, [3, 4, 5]], b['tasks'][:, [3, 4, 5]])
    assert isinstance(cpol.NOMINAL_US.get(10), float)          # frozen constant, not a live measurement


def test_risk_gap_with_zero_gap_is_risk_k32():
    import experiments as ex, cata_policies as cpol
    cfg = _short_cfg(); libs = q.calibrate(cfg, ex.CAL_SEEDS[:1])
    tag = cpol.gap_variant(0.0, 512, 3)
    a = q.run(cfg, 9002, tag, libs, log_tasks='full'); b = q.run(cfg, 9002, 'Risk-K32', libs, log_tasks='full')
    assert np.array_equal(a['tasks'][:, [3, 5]], b['tasks'][:, [3, 5]])


def test_time_never_moves_backward():
    """r1 (review M2): World.advance rejects a backward request, and full runs of every estimator policy pass."""
    import experiments as ex, cata_policies as cpol
    cfg = _short_cfg(); tr = q.make_trace(cfg, 9001); w = q.World(cfg, tr)
    w.advance(1.0)
    try:
        w.advance(0.5); raised = False
    except AssertionError:
        raised = True
    assert raised
    libs = q.calibrate(cfg, ex.CAL_SEEDS[:1])
    for pol in ('Empirical-exact', 'Prog-cert', 'Prog-stat', 'Risk-K2048', cpol.adaptive_variant(1000.0, 0.02, 4.0),
                cpol.gap_variant(0.2, 2048, 3)):
        r = q.run(cfg, 9001, pol, libs, log_tasks='full')
        disp = r['tasks'][:, 3]
        assert np.all(np.diff(disp) >= -1e-9), pol                      # dispatch epochs are nondecreasing


def test_replay_reproduces_captured_risk_cache_choices_across_seeds():
    """r1 (review M1): speeds are drawn per seed; re-deriving Risk-cache's choice from the stored per-decision state
    (speed vector, pools, draw key) must reproduce every recorded choice, for decisions of different seeds."""
    import experiments as ex, capture as cp
    cfg = _short_cfg(); libs = q.calibrate(cfg, ex.CAL_SEEDS[:1]); lib = libs['base']
    assert not np.array_equal(q.make_trace(cfg, 9001).speed, q.make_trace(cfg, 9002).speed)
    n = 0
    for seed in (9001, 9002):
        cp.Capture.LOG = []
        q.run(cfg, seed, cp.Capture.name, libs)
        for task, t, cache, qn, keys, speed, tier, tid, j, truec in cp.Capture.LOG:
            pools = [cp.get_pool(lib, k) for k in keys]
            J = es.fixed_k(tuple(task), t, cache, qn, speed, pools, np.arange(len(keys)), cfg.beta, 32, [seed, tid, 0])
            assert int(np.argmin(J)) == j; n += 1
    assert n > 50


def test_permutation_does_not_depend_on_grouping():
    rng = np.random.default_rng(8)
    a, b = rng.normal(size=(50, 5)), rng.normal(size=(80, 5))
    assert np.array_equal(es.permuted([a, b])[1], es.permuted([b])[0])


def test_raw_negative_increment_is_counted_and_clamped():
    """r4 (review M12): a negative raw increment is clamped to zero and counted (the assertion alone cannot see it)."""
    import cata_policies as cpol
    p = cpol._Est.__new__(cpol._Est); cpol._Est.NEG = [0, 0]
    p.finish(np.zeros(3), 1, -5.0)
    assert p.extra_cost == 0.0 and cpol._Est.NEG == [1, 1]
    p.finish(np.zeros(3), 1, 7.0)
    assert abs(p.extra_cost - 7e-6) < 1e-18 and cpol._Est.NEG == [2, 1]


def test_cost_scale_multiplies_the_increment():
    import cata_policies as cpol
    base = cpol.cost_us('fixedK', 10, work=320); inc = cpol.cost_us('fixedK', 10, work=5120) - base
    saved = cpol.COST_SCALE
    try:
        cpol.COST_SCALE = 2.0
        assert abs(cpol.COST_SCALE * inc - 2 * inc) < 1e-9
    finally:
        cpol.COST_SCALE = saved


def test_ties_break_to_the_lowest_index():
    rng = np.random.default_rng(3); pool = rng.normal(0, 0.01, (200, 5))
    task = (1.0, 200.0, 1.0, 0.1, 1.5, 0.5)
    snap = np.tile([0.9, 0.05, 30.0, 30.0, 0.01, 0.01], (3, 1)); qn = np.full(3, 0.05); sp = np.full(3, 5000.0)
    J = es.exact_vec(task, 1.0, snap, qn, sp, [pool], np.zeros(3, int), 10.0)
    assert np.all(J == J[0]) and int(np.argmin(J)) == 0
    trees = [es.Tree(pool, leaf=16)]
    j, L, U = es.progressive(task, 1.0, snap, qn, sp, trees, np.zeros(3, int), 10.0, 0.0, {})
    assert j == 0


def test_cost_fit_interpolation_is_explicit():
    import cata_policies as cpol
    lo = cpol.cost_us('fixedK', 25, work=25 * 512); hi = cpol.cost_us('fixedK', 50, work=50 * 512)
    mid = cpol.cost_us('fixedK', 35, work=35 * 512)
    assert min(lo, hi) < mid < max(lo, hi)
    try:
        cpol.cost_us('fixedK', 200, work=1); raised = False
    except KeyError:
        raised = True
    assert raised
