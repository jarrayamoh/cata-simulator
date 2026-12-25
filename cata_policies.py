"""System-level CATA policies in the (copied) QACA simulator.

Charging. Every policy is charged Risk-cache's modeled decision cost at K = 32 by the unchanged run loop, plus
`extra_cost` = COST_SCALE * (its own fitted cost) - (fitted cost of fixed-K evaluation at K = 32), using the per-M fits
in results/phase1/cost_fit.json. The total charge is clamped to be nonnegative.

Epoch convention (r1, one rule for every policy). A policy evaluates the state visible at the decision-start epoch t
(cache, nominal backlog, pool selection) and the task is dispatched at t + charge. No policy advances the world
itself, so simulated time never moves backward (World.advance asserts this). Tree and permutation construction are
one-time per pool and are not charged per decision; their measured build times are reported separately.
"""
import json, os
import numpy as np
import qaca_sim as q
import estimators as es

_FIT = None
COST_SCALE = 1.0          # sensitivity analysis: every decision cost (the base charge of the run loop, scaled by
                          # phase2.job, and each policy's increment) is multiplied by this; budget rules are not told


def fit():
    global _FIT
    if _FIT is None:
        _FIT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'phase1', 'cost_fit.json')))
    return _FIT


def fit_coeffs(method, M):
    """Coefficients for system size M. r4 (review M8): a size without its own fit is never served by the nearest
    size silently: coefficients are linearly interpolated between the neighbouring fitted sizes, and a size outside
    the fitted range raises."""
    f = fit()[method]
    if str(M) in f:
        return f[str(M)]
    Ms = sorted(int(k) for k in f)
    lo = max([m for m in Ms if m < M], default=None); hi = min([m for m in Ms if m > M], default=None)
    if lo is None or hi is None:
        raise KeyError(f'no cost fit for M = {M} and no bracketing sizes')
    w = (M - lo) / (hi - lo); a, b = f[str(lo)], f[str(hi)]
    return {k: (1 - w) * a[k] + w * b[k] for k in a if k not in ('r2', 'n')}


def cost_us(method, M, **x):
    c = fit_coeffs(method, M)
    return c['a'] + sum(c[k] * x[k] for k in c if k not in ('a', 'r2', 'n'))


class _Est(q.RiskCache):
    """Shared plumbing: per-node pools as selected by the library's stratification rule, with stable pool ids."""
    _reg = {}

    def pools_now(self, t, cache):
        ages = t - cache[:, 0]; qn = self.qnom(t)
        arrs = [self.lib.pool(int(self.tr.tier[j]), ages[j], qn[j]) for j in range(self.M)]
        reg = _Est._reg.setdefault(id(self.lib), {})
        ids = []
        for a in arrs:
            if id(a) not in reg:
                reg[id(a)] = (len(reg), a)
            ids.append(reg[id(a)][0])
        pools = [None] * len(reg)
        for k, (i, a) in reg.items():
            pools[i] = a
        return pools, np.array(ids), qn

    def base_us(self):
        return cost_us('fixedK', work=32 * self.M, M=self.M)

    TRACE = None                  # r4: set to a list to log one ordered record per decision (audit trace)
    NEG = [0, 0]                  # r4: [decisions, raw increments below zero] since the last reset

    def finish(self, J, j, extra_us):
        # r2: explicit nonnegative incremental charge. The base (Risk-cache K = 32) cost was already charged before
        # choose(), so a negative increment would move time backward; World.advance asserts that this never happens.
        # r4: raw negative increments are counted (a clamp to zero would otherwise hide them from the assertion).
        _Est.NEG[0] += 1
        if extra_us < 0:
            _Est.NEG[1] += 1
        self.extra_cost = max(0.0, extra_us * 1e-6)
        if _Est.TRACE is not None:
            _Est.TRACE.append((self.task_id, getattr(self, 'last_K', np.nan), getattr(self, 'last_S', np.nan),
                               getattr(self, 'last_q0', np.nan), float(extra_us), self.extra_cost * 1e6, int(j)))
        self.last_pm = np.nan; self.pm_all = None
        return j


class FixedKPol(_Est):
    name = 'Risk-K'
    Kp = 32                       # the sample size; cfg.K stays 32 so the run loop charges only the K = 32 base

    def choose(self, task, t, view):
        assert self.cfg.K == 32, 'keep cfg.K = 32: Risk-K variants carry their own K'
        K = self.Kp
        pools, pid, qn = self.pools_now(t, view.cache)
        J = es.fixed_k(task, t, view.cache, qn, self.tr.speed, pools, pid, self.cfg.beta, K, [self.seed, self.task_id, 0])
        self.last_K = K
        return self.finish(J, int(np.argmin(J)), COST_SCALE * (cost_us('fixedK', work=K * self.M, M=self.M) - self.base_us()))


class ExactPol(_Est):
    name = 'Empirical-exact'

    def choose(self, task, t, view):
        pools, pid, qn = self.pools_now(t, view.cache)
        rows = int(sum(len(pools[p]) for p in pid))
        J = es.exact_vec(task, t, view.cache, qn, self.tr.speed, pools, pid, self.cfg.beta)
        return self.finish(J, int(np.argmin(J)), COST_SCALE * (cost_us('exact', work=rows, M=self.M) - self.base_us()))


class ProgStatPol(_Est):
    name = 'Prog-stat'
    z = 3.0
    _perm = {}

    def choose(self, task, t, view):
        pools, pid, qn = self.pools_now(t, view.cache)
        pp = ProgStatPol._perm.setdefault(id(self.lib), {})
        for i, p in enumerate(pools):
            if i not in pp:
                pp[i] = es.permuted([p])[0]
        st = {}
        j, mu = es.prog_stat(task, t, view.cache, qn, self.tr.speed, [pp[i] for i in range(len(pools))], pid,
                             self.cfg.beta, self.z, 32, st)
        c = cost_us('prog_stat' if self.z == 3.0 else 'prog_stat_z2', work=st['rows'], stages=st['stages'], M=self.M)
        return self.finish(mu, j, COST_SCALE * (c - self.base_us()))


class ProgStat2Pol(ProgStatPol):
    name = 'Prog-stat-z2'
    z = 2.0


class ProgCertPol(_Est):
    name = 'Prog-cert'
    leaf = 64
    _trees = {}

    def choose(self, task, t, view):
        pools, pid, qn = self.pools_now(t, view.cache)
        tr = ProgCertPol._trees.setdefault(id(self.lib), {})
        for i, p in enumerate(pools):
            if i not in tr:
                tr[i] = es.Tree(p, leaf=self.leaf)
        st = {}
        j, L, U = es.progressive(task, t, view.cache, qn, self.tr.speed, [tr[i] for i in range(len(pools))], pid,
                                 self.cfg.beta, 0.0, st)
        c = cost_us('prog_cert', work=st['rows'], envelopes=st['envelopes'], stages=st['stages'], M=self.M)
        return self.finish(U, j, COST_SCALE * (c - self.base_us()))


KMENU = (32, 64, 128, 256, 512, 1024, 2048)


def fixed_policy(K):
    name = f'Risk-K{K}'
    if name not in q.POLICIES:
        P = type(f'RiskK{K}', (FixedKPol,), dict(name=name, Kp=int(K)))
        q.POLICIES[name] = P; q.COST_MODEL.setdefault('_alias', {})[name] = 'Risk-cache'
    return name


for P in [ExactPol, ProgStatPol, ProgStat2Pol, ProgCertPol]:
    q.POLICIES[P.name] = P
    q.COST_MODEL.setdefault('_alias', {})[P.name] = 'Risk-cache'     # base charge: Risk-cache's modeled cost
for K in KMENU:
    fixed_policy(K)


# ----------------------------------------------------------------------------------------------------------------------
# Phase 2: load- and slack-adaptive sample budget, and a risk-gap (two-stage) allocation baseline
# ----------------------------------------------------------------------------------------------------------------------
NOMINAL_US = {10: 3.21, 25: 3.23, 50: 3.27}   # frozen cost (us) of the slack computation (measure_nominal, 21 Dec 2026);
                                              # never re-measured inside a run, so adaptive runs are reproducible


def measure_nominal(M, reps=2000):
    """Median measured time (us) of the nominal-completion slack computation for M nodes on this machine."""
    import time
    rng = np.random.default_rng(0)
    snap = np.column_stack([np.zeros(M), rng.uniform(0, .3, M), rng.uniform(5, 50, M), rng.uniform(5, 50, M),
                            rng.uniform(0, .05, M), rng.uniform(0, .05, M)])
    sp = rng.uniform(2000, 20000, M); qn = rng.uniform(0, .3, M); task = (1.0, 200.0, 1.0, .1, 1.3, .3)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        S = max(0.0, task[4] - float(q.nominal_completion(task, 1.0, snap, sp, qn).min()))
        ts.append(time.perf_counter_ns() - t0)
    return float(np.median(ts)) / 1e3


class AdaptiveKPol(_Est):
    """K_i = largest K in KMENU whose fitted extra cost over K = 32 fits B_i = min(Bmax, alpha * S_i, Bmax / (1 + eta q0)).
    S_i: optimistic slack D - min_j nominal completion at the decision epoch; q0: tasks that arrived after this one and
    wait at the dispatcher. Parameters are class attributes (set per variant). The rule uses the unscaled cost model."""
    name = 'Risk-adaptive'
    KLOG = None                   # set to a list to log the chosen K of every decision
    Bmax_us = 1000.0
    alpha = float('inf')
    eta = 0.0

    def budget_K(self, task, t, view):
        qn = self.qnom(t)
        S = max(0.0, task[4] - float(q.nominal_completion(task, t, view.cache, self.tr.speed, qn).min()))
        q0 = max(0, int(np.searchsorted(self.tr.arrivals, t, side='right')) - (self.task_id + 1))
        B = min(self.Bmax_us, self.alpha * S * 1e6 if np.isfinite(self.alpha) else np.inf, self.Bmax_us / (1 + self.eta * q0))
        base = cost_us('fixedK', self.M, work=32 * self.M)
        K = 32
        for k in KMENU:
            if cost_us('fixedK', self.M, work=k * self.M) - base <= B:
                K = k
        self.last_K, self.last_S, self.last_q0 = K, S, q0
        if AdaptiveKPol.KLOG is not None:
            AdaptiveKPol.KLOG.append(K)
        return K

    def choose(self, task, t, view):
        assert self.cfg.K == 32
        K = self.budget_K(task, t, view)
        pools, pid, qn = self.pools_now(t, view.cache)
        J = es.fixed_k(task, t, view.cache, qn, self.tr.speed, pools, pid, self.cfg.beta, K, [self.seed, self.task_id, 0])
        nom = NOMINAL_US.get(self.M, NOMINAL_US[50])
        if COST_SCALE == 1.0:           # the confirmation's exact floating-point order
            extra = cost_us('fixedK', self.M, work=K * self.M) + nom - self.base_us()
        else:
            extra = COST_SCALE * (cost_us('fixedK', self.M, work=K * self.M) - self.base_us()) + nom
        return self.finish(J, int(np.argmin(J)), extra)


def adaptive_variant(Bmax_us, alpha, eta):
    tag = f'Risk-adaptive[B={Bmax_us:g},a={alpha:g},e={eta:g}]'
    if tag not in q.POLICIES:
        P = type('AK', (AdaptiveKPol,), dict(name=tag, Bmax_us=float(Bmax_us), alpha=float(alpha), eta=float(eta)))
        q.POLICIES[tag] = P
        q.COST_MODEL.setdefault('_alias', {})[tag] = 'Risk-cache'
    return tag


class RiskGapPol(_Est):
    """Two-stage allocation driven by the estimated risk gap. Stage 1: K = 32 for every node (the Risk-cache draws).
    If at least two nodes lie within `gap` of the stage-1 minimum, the (at most) `top` best of them are re-evaluated
    with Khi fresh draws (independent key) and the best re-evaluated node is chosen. Charge: stage-1 fixed-K cost plus,
    when refining, a second fixed-K call on top*Khi rows (its own intercept)."""
    name = 'Risk-gap'
    RLOG = None                   # set to a list to log, per decision, whether stage 2 ran
    gap = 0.2
    Khi = 512
    top = 3

    def choose(self, task, t, view):
        assert self.cfg.K == 32
        pools, pid, qn = self.pools_now(t, view.cache)
        sp = self.tr.speed; c = view.cache
        J = es.fixed_k(task, t, c, qn, sp, pools, pid, self.cfg.beta, 32, [self.seed, self.task_id, 0])
        cost = cost_us('fixedK', self.M, work=32 * self.M)
        o = np.argsort(J, kind='stable')
        cand = o[:self.top][J[o[:self.top]] <= J[o[0]] + self.gap]
        j = int(o[0]); self.refined = False
        if len(cand) >= 2:
            J2 = es.fixed_k(task, t, c[cand], qn[cand], sp[cand], pools, pid[cand], self.cfg.beta, self.Khi,
                            [self.seed, self.task_id, 1])
            j = int(cand[int(np.argmin(J2))]); self.refined = True
            cost += cost_us('fixedK', self.M, work=len(cand) * self.Khi)
        if RiskGapPol.RLOG is not None:
            RiskGapPol.RLOG.append(self.refined)
        return self.finish(J, j, COST_SCALE * (cost - self.base_us()))


def gap_variant(gap, Khi, top=3):
    tag = f'Risk-gap[g={gap:g},K={Khi},m={top}]'
    if tag not in q.POLICIES:
        P = type('RG', (RiskGapPol,), dict(name=tag, gap=float(gap), Khi=int(Khi), top=int(top)))
        q.POLICIES[tag] = P
        q.COST_MODEL.setdefault('_alias', {})[tag] = 'Risk-cache'
    return tag


def register(tag):
    """Re-create a parameterized policy from its tag (worker processes)."""
    if tag in q.POLICIES:
        return tag
    if tag.startswith('Risk-adaptive['):
        b, a, e = [float(x.split('=')[1]) for x in tag[len('Risk-adaptive['):-1].split(',')]
        return adaptive_variant(b, a, e)
    if tag.startswith('Risk-gap['):
        g, K, m = [x.split('=')[1] for x in tag[len('Risk-gap['):-1].split(',')]
        return gap_variant(float(g), int(K), int(m))
    if tag.startswith('Risk-K'):
        return fixed_policy(int(tag[6:]))
    raise KeyError(tag)


# ----------------------------------------------------------------------------------------------------------------------
# r4 (review round 4): mechanism and control experiments
# ----------------------------------------------------------------------------------------------------------------------
def _true_loss(task, view, t, beta):
    C = view._w.true_completions(t, task[1], task[2], task[3])
    return (C - task[0]) / task[5] + beta * (C > task[4] + q.MISS_TOL)


class OraclePol(_Est):
    """True-state one-step oracle at t0 (perfect information about the current state; not an optimal online policy).
    Charged only the base (K = 32) cost: precision without extra delay."""
    name = 'Oracle@base'

    def choose(self, task, t, view):
        TL = _true_loss(task, view, t, self.cfg.beta)
        return self.finish(TL, int(np.argmin(TL)), 0.0)


class OracleExactCostPol(_Est):
    """The oracle's choice, charged the modeled cost of exact evaluation of the selected pools (realistic delay)."""
    name = 'Oracle@exact-cost'

    def choose(self, task, t, view):
        pools, pid, qn = self.pools_now(t, view.cache)
        rows = int(sum(len(pools[p]) for p in pid))
        TL = _true_loss(task, view, t, self.cfg.beta)
        return self.finish(TL, int(np.argmin(TL)), COST_SCALE * (cost_us('exact', work=rows, M=self.M) - self.base_us()))


class ExactFreePol(_Est):
    """Exact empirical choice charged only the base cost (equal charge with K = 32): precision without delay."""
    name = 'Exact@base'

    def choose(self, task, t, view):
        pools, pid, qn = self.pools_now(t, view.cache)
        J = es.exact_vec(task, t, view.cache, qn, self.tr.speed, pools, pid, self.cfg.beta)
        return self.finish(J, int(np.argmin(J)), 0.0)


class ProgCertEpsPol(ProgCertPol):
    """Certified progressive evaluator with a positive tolerance eps (stops when the regret certificate <= eps)."""
    name = 'Prog-cert-eps0.05'
    eps = 0.05

    def choose(self, task, t, view):
        pools, pid, qn = self.pools_now(t, view.cache)
        tr = ProgCertPol._trees.setdefault(id(self.lib), {})
        for i, p in enumerate(pools):
            if i not in tr:
                tr[i] = es.Tree(p, leaf=self.leaf)
        st = {}
        j, L, U = es.progressive(task, t, view.cache, qn, self.tr.speed, [tr[i] for i in range(len(pools))], pid,
                                 self.cfg.beta, self.eps, st)
        c = cost_us('prog_cert', work=st['rows'], envelopes=st['envelopes'], stages=st['stages'], M=self.M)
        return self.finish(U, j, COST_SCALE * (c - self.base_us()))


class ThresholdKPol(_Est):
    """Backlog-threshold switch: K = Khi while at most theta tasks wait at the dispatcher, else K = 32."""
    name = 'Thresh'
    Khi = 512
    theta = 2

    def choose(self, task, t, view):
        q0 = max(0, int(np.searchsorted(self.tr.arrivals, t, side='right')) - (self.task_id + 1))
        K = self.Khi if q0 <= self.theta else 32
        self.last_K, self.last_q0 = K, q0
        pools, pid, qn = self.pools_now(t, view.cache)
        J = es.fixed_k(task, t, view.cache, qn, self.tr.speed, pools, pid, self.cfg.beta, K, [self.seed, self.task_id, 0])
        return self.finish(J, int(np.argmin(J)), COST_SCALE * (cost_us('fixedK', self.M, work=K * self.M) - self.base_us()))


class UtilFeedbackPol(_Est):
    """Utilization feedback: an exponentially weighted estimate u of the dispatcher's busy fraction (time constant
    tau = 1 s) from its own modeled per-decision charges; K is halved when u exceeds the target and doubled when u is
    below 0.7 x target, within 32 ... 2048, starting at 128. Uses only the policy's own charge model."""
    name = 'UtilFB'
    target = 0.35
    tau = 1.0

    def choose(self, task, t, view):
        if not hasattr(self, '_u'):
            self._u, self._tl, self._K = 0.0, t, 128
        cm = q.COST_MODEL['Risk-cache']
        base_s = self.cfg.dispatch_overhead + cm['plan'][0] + cm['plan'][1] * self.M + cm['choose'][0] + cm['choose'][1] * self.M
        self._u *= np.exp(-(t - self._tl) / self.tau); self._tl = t
        if self._u > self.target:
            self._K = max(32, self._K // 2)
        elif self._u < 0.7 * self.target:
            self._K = min(2048, self._K * 2)
        K = self._K; self.last_K = K
        pools, pid, qn = self.pools_now(t, view.cache)
        J = es.fixed_k(task, t, view.cache, qn, self.tr.speed, pools, pid, self.cfg.beta, K, [self.seed, self.task_id, 0])
        inc = cost_us('fixedK', self.M, work=K * self.M) - self.base_us()
        self._u += (base_s + inc * 1e-6) / self.tau
        return self.finish(J, int(np.argmin(J)), COST_SCALE * inc)


class FixedKFreePol(FixedKPol):
    """r5 (review M5): K = 512 with the same draws as Risk-K512, charged only the base cost (equal charge with Exact@base)."""
    name = 'K512@base'
    Kp = 512

    def choose(self, task, t, view):
        pools, pid, qn = self.pools_now(t, view.cache)
        J = es.fixed_k(task, t, view.cache, qn, self.tr.speed, pools, pid, self.cfg.beta, self.Kp, [self.seed, self.task_id, 0])
        self.last_K = self.Kp
        return self.finish(J, int(np.argmin(J)), 0.0)


for P in [OraclePol, OracleExactCostPol, ExactFreePol, ProgCertEpsPol, FixedKFreePol]:
    q.POLICIES[P.name] = P
    q.COST_MODEL.setdefault('_alias', {})[P.name] = 'Risk-cache'


def thresh_variant(Khi, theta):
    tag = f'Thresh[K={Khi},q={theta}]'
    if tag not in q.POLICIES:
        q.POLICIES[tag] = type('TK', (ThresholdKPol,), dict(name=tag, Khi=int(Khi), theta=int(theta)))
        q.COST_MODEL.setdefault('_alias', {})[tag] = 'Risk-cache'
    return tag


def ufb_variant(target):
    tag = f'UtilFB[u={target:g}]'
    if tag not in q.POLICIES:
        q.POLICIES[tag] = type('UF', (UtilFeedbackPol,), dict(name=tag, target=float(target)))
        q.COST_MODEL.setdefault('_alias', {})[tag] = 'Risk-cache'
    return tag


_register_r3 = register


def register(tag):                                     # noqa: F811  (extends the earlier registry)
    if tag in q.POLICIES:
        return tag
    if tag.startswith('Thresh['):
        K, th = [int(x.split('=')[1]) for x in tag[7:-1].split(',')]
        return thresh_variant(K, th)
    if tag.startswith('UtilFB['):
        return ufb_variant(float(tag[9:-1]))
    return _register_r3(tag)


def cap_library(lib, cap, seed=2027):
    """r4 (review M4): a copy of a Library in which every pool keeps at most `cap` rows (a fixed permuted prefix)."""
    import copy
    L = copy.copy(lib)
    def c(a):
        return a if len(a) <= cap else a[np.random.default_rng(seed).permutation(len(a))[:cap]]
    L.full = {k: c(v) for k, v in lib.full.items()}; L.ta = {k: c(v) for k, v in lib.ta.items()}
    L.t = {k: c(v) for k, v in lib.t.items()}
    return L
