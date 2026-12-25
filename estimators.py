"""Phase 1 (feasibility): three ways to estimate the finite empirical risk J_j = mean_r loss(C_jr) of every node.

1. fixed_k      Fixed-budget Monte Carlo: K residual rows per node drawn with replacement (QACA's Risk-cache rule:
                keyed uniforms mapped to rows by floor(u * N_j)).
2. exact_vec    Exhaustive empirical risk over every row of every node's pool, vectorized with NumPy. Nodes that use
                the same pool are evaluated together; work is chunked to bound memory.
3. progressive  Certified progressive refinement (a prototype of the CATA idea): each pool is organized offline as a
                binary tree of residual blocks (median split on the component with the largest normalized spread);
                online, block envelopes give deterministic risk intervals [L_j, U_j]; blocks of nodes that can still
                win are refined level by level (split, or evaluated exactly at leaves) until the regret certificate
                G = U_inc - min_j L_j <= eps or everything is exact.

exact_scalar is a slow reference used only by the tests. All estimators use the same loss as qaca_sim.scenario_loss
at one common decision epoch t (the offline benchmark holds t fixed; elapsed decision time is charged in the
system-level runs).
"""
import numpy as np

RATE_FLOOR = 0.5
MISS_TOL = 1e-12
CHUNK = 1 << 21                 # elements per vectorized block (bounds memory to a few tens of MB)


# ----------------------------------------------------------------------------------------------------------------------
# loss
# ----------------------------------------------------------------------------------------------------------------------
def loss_rows(task, t, snap, qn, speed, e, beta):
    """Loss of residual rows e (..., 5) for nodes whose snapshot rows snap (..., 6), qn (...) and speed (...)
    broadcast against e's leading dimensions. Identical arithmetic to qaca_sim.scenario_loss."""
    a, w, b, o, D, d = task
    tail = t + np.maximum(0.0, qn + e[..., 0])
    up = np.maximum(RATE_FLOOR, snap[..., 2] + e[..., 1])
    dn = np.maximum(RATE_FLOOR, snap[..., 3] + e[..., 2])
    lu = np.maximum(0.0, snap[..., 4] + e[..., 3])
    ld = np.maximum(0.0, snap[..., 5] + e[..., 4])
    c = np.maximum(t + lu + b / up, tail) + w / speed + ld + o / dn
    return (c - a) / d + beta * (c > D + MISS_TOL)


def corners(lo, hi):
    """Residual corners giving the smallest and the largest completion time for a block with componentwise
    envelope [lo, hi]: completion increases in backlog (0) and propagation delays (3, 4) and decreases in rates (1, 2)."""
    cmin = np.stack([lo[..., 0], hi[..., 1], hi[..., 2], lo[..., 3], lo[..., 4]], -1)
    cmax = np.stack([hi[..., 0], lo[..., 1], lo[..., 2], hi[..., 3], hi[..., 4]], -1)
    return cmin, cmax


# ----------------------------------------------------------------------------------------------------------------------
# 1. fixed-K Monte Carlo
# ----------------------------------------------------------------------------------------------------------------------
def fixed_k(task, t, cache, qn, speed, pools, pool_id, beta, K, key):
    M = len(speed)
    u = np.random.default_rng(key).random((M, K))
    e = np.empty((M, K, 5))
    for j in range(M):
        arr = pools[pool_id[j]]
        e[j] = arr[(u[j] * len(arr)).astype(np.int64)]
    L = loss_rows(task, t, cache[:, None, :], qn[:, None], speed[:, None], e, beta)
    return L.mean(1)


# ----------------------------------------------------------------------------------------------------------------------
# 2. exhaustive empirical risk
# ----------------------------------------------------------------------------------------------------------------------
def exact_vec(task, t, cache, qn, speed, pools, pool_id, beta):
    M = len(speed)
    J = np.empty(M)
    for pid in np.unique(pool_id):
        nodes = np.flatnonzero(pool_id == pid)
        E = pools[pid]; N = len(E)
        per = max(1, CHUNK // max(N, 1))                        # nodes per block
        if per >= 1 and N <= CHUNK:
            for s in range(0, len(nodes), per):
                nd = nodes[s:s + per]
                L = loss_rows(task, t, cache[nd, None, :], qn[nd, None], speed[nd, None], E[None, :, :], beta)
                J[nd] = L.mean(1)
        else:                                                    # a pool larger than one block: split the rows
            for j in nodes:
                tot = 0.0
                for s in range(0, N, CHUNK):
                    tot += loss_rows(task, t, cache[j], qn[j], speed[j], E[s:s + CHUNK], beta).sum()
                J[j] = tot / N
    return J


def exact_scalar(task, t, cache, qn, speed, pools, pool_id, beta):
    """Reference: one scenario at a time in plain Python (tests only)."""
    a, w, b, o, D, d = task
    J = np.empty(len(speed))
    for j in range(len(speed)):
        s = 0.0
        for e in pools[pool_id[j]]:
            tail = t + max(0.0, qn[j] + e[0])
            up = max(RATE_FLOOR, cache[j, 2] + e[1]); dn = max(RATE_FLOOR, cache[j, 3] + e[2])
            lu = max(0.0, cache[j, 4] + e[3]); ld = max(0.0, cache[j, 5] + e[4])
            c = max(t + lu + b / up, tail) + w / speed[j] + ld + o / dn
            s += (c - a) / d + beta * (1.0 if c > D + MISS_TOL else 0.0)
        J[j] = s / len(pools[pool_id[j]])
    return J


# ----------------------------------------------------------------------------------------------------------------------
# 3. progressive certified refinement over residual-block trees
# ----------------------------------------------------------------------------------------------------------------------
class Tree:
    """Binary tree over the rows of one pool. Rows are permuted so that every block is a contiguous range
    [start, stop); each block stores its componentwise min and max. Leaves hold at most `leaf` rows."""

    def __init__(self, E, leaf=32):
        E = np.asarray(E, float)
        scale = E.std(0) + 1e-12
        order = np.arange(len(E))
        starts, stops, lo, hi, left, right = [], [], [], [], [], []

        def build(idx_lo, idx_hi):
            k = len(starts)
            starts.append(idx_lo); stops.append(idx_hi); left.append(-1); right.append(-1)
            blk = E[order[idx_lo:idx_hi]]
            lo.append(blk.min(0)); hi.append(blk.max(0))
            n = idx_hi - idx_lo
            if n > leaf:
                comp = int(np.argmax((blk.max(0) - blk.min(0)) / scale))
                sub = order[idx_lo:idx_hi]
                sub = sub[np.argsort(E[sub, comp], kind='stable')]
                order[idx_lo:idx_hi] = sub
                mid = idx_lo + n // 2
                left[k] = build(idx_lo, mid); right[k] = build(mid, idx_hi)
            return k

        import sys
        sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
        build(0, len(E))
        self.E = E[order]
        self.start = np.array(starts); self.stop = np.array(stops)
        self.n = self.stop - self.start
        self.lo = np.array(lo); self.hi = np.array(hi)
        self.left = np.array(left); self.right = np.array(right)
        self.cmin, self.cmax = corners(self.lo, self.hi)
        self.N = len(E)


def progressive(task, t, cache, qn, speed, trees, pool_id, beta, eps=0.0, stats=None):
    """Level-synchronous certified refinement. Returns (chosen node, L, U). With eps = 0 it stops only when the
    certificate proves the incumbent exactly optimal for the empirical risk (or all contending blocks are exact)."""
    M = len(speed)
    tr = [trees[p] for p in pool_id]
    # frontier: per node, arrays of block ids that are not yet exact; exact part kept as a running sum
    front = [np.array([0]) for _ in range(M)]
    exact_sum = np.zeros(M)
    bl = np.zeros(M); bu = np.zeros(M)

    def bounds(j):
        T = tr[j]; f = front[j]
        if len(f) == 0:
            return 0.0, 0.0
        lmin = loss_rows(task, t, cache[j], qn[j], speed[j], T.cmin[f], beta)
        lmax = loss_rows(task, t, cache[j], qn[j], speed[j], T.cmax[f], beta)
        return float((T.n[f] * lmin).sum()), float((T.n[f] * lmax).sum())

    Ninv = np.array([1.0 / tr[j].N for j in range(M)])
    for j in range(M):
        bl[j], bu[j] = bounds(j)
    stages = envelopes = rows = 0
    envelopes += 2 * M
    while True:
        L = (exact_sum + bl) * Ninv; U = (exact_sum + bu) * Ninv
        inc = int(np.argmin(U)); G = U[inc] - L.min()
        cont = np.flatnonzero((L <= U[inc]) & np.array([len(f) > 0 for f in front]))
        if G <= eps or len(cont) == 0:
            stop = 'certificate' if G <= eps else 'exhausted'
            break
        stages += 1
        for j in cont:
            T = tr[j]; f = front[j]
            leafm = T.left[f] < 0
            lf = f[leafm]
            if len(lf):                                            # exact evaluation of all leaf blocks at once
                ln = T.n[lf]; tot = int(ln.sum())
                idx = np.repeat(T.start[lf] - np.concatenate([[0], np.cumsum(ln)[:-1]]), ln) + np.arange(tot)
                exact_sum[j] += loss_rows(task, t, cache[j], qn[j], speed[j], T.E[idx], beta).sum()
                rows += tot
            inner = f[~leafm]
            front[j] = np.concatenate([T.left[inner], T.right[inner]])
            bl[j], bu[j] = bounds(j); envelopes += 2 * len(front[j])
    if stats is not None:
        stats.update(stages=stages, envelopes=envelopes, rows=rows, G=float(G), stop=stop)
    return inc, L, U


# ----------------------------------------------------------------------------------------------------------------------
# 3b. progressive sampling without replacement with statistical elimination (uncertified)
# ----------------------------------------------------------------------------------------------------------------------
def permuted(pools, seed=2027):
    """Fixed random row order per pool (offline). A prefix of the permuted pool is a sample without replacement.
    r1: every pool gets its own generator seeded identically, so a pool's order does not depend on which other pools
    are permuted with it; the offline benchmark and the system policies therefore read the same rows."""
    return [p[np.random.default_rng(seed).permutation(len(p))] for p in pools]


def prog_stat(task, t, cache, qn, speed, ppools, pool_id, beta, z=3.0, n0=32, stats=None):
    """Doubling batches per node; node j's interval is mean +- z * se with the finite-population correction, so
    it collapses to the exact empirical risk once the whole pool is read. Nodes whose lower limit exceeds the smallest
    upper limit are eliminated. Heuristic (no simultaneous coverage guarantee); reported as such."""
    M = len(speed)
    N = np.array([len(ppools[p]) for p in pool_id], float)
    n = np.zeros(M); s1 = np.zeros(M); s2 = np.zeros(M)
    active = np.ones(M, bool); target = n0; stages = 0
    while True:
        stages += 1
        for j in np.flatnonzero(active & (n < N)):
            hi = int(min(target, N[j])); lo = int(n[j])
            l = loss_rows(task, t, cache[j], qn[j], speed[j], ppools[pool_id[j]][lo:hi], beta)
            s1[j] += l.sum(); s2[j] += (l * l).sum(); n[j] = hi
        mean = s1 / n
        var = np.maximum(0.0, s2 / n - mean * mean) * n / np.maximum(n - 1, 1)
        se = np.sqrt(var / n * np.maximum(0.0, 1 - n / N))
        lo_, hi_ = mean - z * se, mean + z * se
        best_hi = hi_[active].min()
        active &= lo_ <= best_hi
        if active.sum() == 1 or np.all(n[active] >= N[active]):
            break
        target *= 2
    j = int(np.flatnonzero(active)[np.argmin(mean[active])])
    if stats is not None:
        stats.update(stages=stages, rows=int(n.sum()), active=active.copy(),
                     stop='single' if active.sum() == 1 else 'exhausted')
    return j, mean
