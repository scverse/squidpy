"""Exact randomisation moments of Moran's I and the Pearson type III p-value built on them.

Under randomisation the denominator of Moran's I is fixed, and its numerator is a quadratic assignment statistic
``sum_ij a_ij z_pi(i) z_pi(j)`` with ``A = (W + W') / 2`` (zero diagonal) and ``pi`` a uniform random permutation. Its k-th
raw moment is a sum over the set partitions of the ``2k`` index positions: the sum of A over index tuples with exactly that
equality pattern, times the same sum for ``z z'``, divided by ``n (n - 1) ... (n - m + 1)`` for ``m`` distinct indices
(Mielke 1979; Hubert 1987). Exact-pattern sums follow from unrestricted ones by Moebius inversion on the partition lattice.
For ``z z'`` the unrestricted sums are products of power sums ``sum z^s``, so each graph reduces to a few coefficients and
each feature costs O(nnz). For A they are contractions of at most three edges, all O(nnz) except the triangle term, which
is O(nnz * degree).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import cache
from math import factorial, prod

import numba
import numpy as np
from numba import njit
from scipy import sparse, stats

from squidpy._utils import NDArrayA

__all__ = [
    "depth_join_moments",
    "feature_sums",
    "graph_coefficients",
    "join_count_sf",
    "join_moments",
    "moments_from_power_sums",
    "pearson3_pval",
    "triangles",
]

Coefficients = dict[int, dict[tuple[int, ...], float]]


@cache
def _set_partitions(m: int) -> tuple[tuple[int, ...], ...]:
    """Set partitions of ``range(m)`` as restricted growth strings."""
    return ((),) if m == 0 else tuple((*p, b) for p in _set_partitions(m - 1) for b in range(len(set(p)) + 1))


@cache
def _mobius(p: tuple[int, ...], q: tuple[int, ...]) -> int:
    """Moebius function of the partition lattice; 0 unless ``p`` refines ``q``."""
    pairs = set(zip(p, q, strict=True))
    if len(pairs) > len(set(p)):
        return 0
    return prod((-1) ** (c - 1) * factorial(c - 1) for c in Counter(b for _, b in pairs).values())


def _contract(terms: dict[str, float], rows: dict[int, NDArrayA], q: tuple[int, ...]) -> float:
    """Sum over all values of ``q``'s blocks of ``prod_t a[q(2t), q(2t+1)]`` for symmetric ``a`` with zero diagonal."""
    edges: Counter[tuple[int, int]] = Counter()
    for u, v in zip(q[::2], q[1::2], strict=True):
        if u == v:
            return 0.0
        edges[min(u, v), max(u, v)] += 1
    adj: dict[int, list[int]] = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    total, seen = 1.0, set()
    for start in adj:
        if start in seen:
            continue
        comp, stack = {start}, [start]
        while stack:
            for y in adj[stack.pop()]:
                if y not in comp:
                    comp.add(y)
                    stack.append(y)
        seen |= comp
        mults = [m for e, m in edges.items() if e[0] in comp]
        if len(mults) == 1:  # one edge, possibly repeated
            total *= terms[f"sum{mults[0]}"]
        elif len(mults) == 2:  # path of two edges
            total *= float(rows[mults[0]] @ rows[mults[1]])
        elif len(comp) == 4:  # star or path of three edges
            total *= terms["star" if max(len(adj[v]) for v in comp) == 3 else "path"]
        else:
            total *= terms["triangle"]
    return total


def graph_coefficients(w: sparse.spmatrix | NDArrayA) -> Coefficients:
    """Coefficients of the power-sum polynomials for the first three raw moments of ``z' W z`` under randomisation."""
    w = sparse.csr_matrix(w, dtype=np.float64)
    a = sparse.csr_matrix((w + w.T) / 2.0)
    a.setdiag(0)
    a.eliminate_zeros()
    n = a.shape[0]
    powers = {m: a.power(m) for m in (1, 2, 3)}
    rows = {m: np.asarray(p.sum(1)).ravel() for m, p in powers.items()}
    terms = {f"sum{m}": float(p.sum()) for m, p in powers.items()}
    terms |= {"star": float((rows[1] ** 3).sum()), "path": float(rows[1] @ (a @ rows[1]))}
    terms["triangle"] = float(a.multiply(a @ a).sum())
    coef = {}
    for k in (1, 2, 3):
        parts = _set_partitions(2 * k)
        ge = {q: _contract(terms, rows, q) for q in parts}
        # E = sum_p exactA_p exactB_p / n_(|p|), exact_p = sum_q mu(p, q) ge_q; B's unrestricted sums are power-sum products
        v = {p: sum(_mobius(p, q) * ge[q] for q in parts) / prod(n - i for i in range(len(set(p)))) for p in parts}
        u: dict[tuple[int, ...], float] = defaultdict(float)
        for q in parts:
            u[tuple(sorted(Counter(q).values()))] += sum(_mobius(p, q) * v[p] for p in parts)
        coef[k] = dict(u)
    return coef


def moments_from_power_sums(
    sums: NDArrayA, n: int, coef: Coefficients, s0: float
) -> tuple[NDArrayA, NDArrayA, NDArrayA, NDArrayA]:
    """Exact mean, variance and skewness of Moran's I under randomisation from each feature's centred power sums
    (rows s = 1..6), plus the effective number of observations ``(sum z^2)^2 / sum z^4`` (the nonzero count for 0/1
    features)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.sqrt(sums[1] / n)  # scaled to sum z^2 = n
        p = {s: sums[s - 1] / scale**s for s in range(1, 7)}
        m1, m2, m3 = (sum(c * prod(p[s] for s in lam) for lam, c in coef[k].items()) / s0**k for k in (1, 2, 3))
        var = m2 - m1**2
        skew = (m3 - 3 * m1 * m2 + 2 * m1**3) / var**1.5
        n_eff = n**2 / p[4]
    return m1, var, skew, n_eff


def pearson3_pval(score: NDArrayA, expected: float, var: NDArrayA, skew: NDArrayA, two_tailed: bool) -> NDArrayA:
    """P(I >= score) under a Pearson type III (gamma) law with the given mean, variance and skewness.

    With ``two_tailed``, twice the smaller tail. The gamma's short tail is bounded, so that side, and features with
    absolute skewness below 0.01, get the normal tail.
    """
    z = (score - expected) / np.sqrt(var)
    shape = 4.0 / np.maximum(np.abs(skew), 0.01) ** 2
    x = np.sign(skew) * z * np.sqrt(shape) + shape  # standardised gamma variate, oriented along the skew
    normal = np.abs(skew) < 0.01
    upper = np.where(normal, stats.norm.sf(z), np.where(skew > 0, stats.gamma.sf(x, shape), stats.gamma.cdf(x, shape)))
    if not two_tailed:
        return upper
    gamma_side = (z * skew > 0) & ~normal
    p = np.where(gamma_side, stats.gamma.sf(np.abs(z) * np.sqrt(shape) + shape, shape), stats.norm.sf(np.abs(z)))
    return np.minimum(2 * p, 1.0)


@njit(cache=True)
def _triangles(indptr: NDArrayA, indices: NDArrayA) -> NDArrayA:  # pragma: no cover - numba
    out = []
    for i in range(len(indptr) - 1):
        for a in range(indptr[i], indptr[i + 1]):
            j = indices[a]
            if j <= i:
                continue
            for b in range(a + 1, indptr[i + 1]):
                k = indices[b]
                lo, hi = indptr[j], indptr[j + 1]
                while lo < hi:  # binary search for k among j's neighbours
                    mid = (lo + hi) // 2
                    if indices[mid] < k:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo < indptr[j + 1] and indices[lo] == k:
                    out.append((i, j, k))
    res = np.empty((len(out), 3), np.int64)
    for t in range(len(out)):
        res[t, 0], res[t, 1], res[t, 2] = out[t]
    return res


def triangles(adj: sparse.csr_matrix) -> NDArrayA:
    """Triangles ``(i < j < k)`` of a binary symmetric graph."""
    adj = sparse.csr_matrix(adj)
    adj.sort_indices()
    return _triangles(adj.indptr, adj.indices)


BLOCK = 8
"""Features that share one pass over the graph in the residual modes of :func:`feature_sums`."""


@njit(parallel=True, cache=True)
def feature_sums(  # noqa: PLR0917  # pragma: no cover - numba: flat positional arguments only
    wptr: NDArrayA,
    wind: NDArrayA,
    wdat: NDArrayA,
    aptr: NDArrayA,
    aind: NDArrayA,
    cptr: NDArrayA,
    cind: NDArrayA,
    cval: NDArrayA,
    dptr: NDArrayA,
    dind: NDArrayA,
    lib_idx: NDArrayA,
    ulib: NDArrayA,
    uw: NDArrayA,
    mode: int,
    out: NDArrayA,
) -> None:
    """Per feature (CSC column of observations x features ``c``): ``out[f]`` = (z'Wz, sums of z^s for s = 1..6, nonzero
    count, pairs in A among the nonzero observations, sum of their A-degrees), with z the centred values.

    ``mode`` 0: the column itself, summed over its nonzeros only, O(nnz * degree). 1: its residual on the centred log
    library size; 2: its NB Pearson residual (theta 100, clipped at sqrt(n)). A residual where the count is 0 depends on
    the library size only, so it is computed per unique library size ``ulib`` (``uw`` observations each, observation i
    has ``ulib[lib_idx[i]]``) and the power sums cost O(#unique + nnz). z'Wz needs the dense residual: BLOCK features
    share one pass over W, O(n + nnz(W)) per block. Nonzero observations are those in the CSC pattern ``d``.
    """
    n, n_feat = wptr.shape[0] - 1, cptr.shape[0] - 1
    s0 = 0.0
    rows = np.zeros(n)  # row + column sums of W, for the centring of mode 0
    for i in range(n):
        for e in range(wptr[i], wptr[i + 1]):
            s0 += wdat[e]
            rows[i] += wdat[e]
            rows[wind[e]] += wdat[e]
    n_tasks = 4 * numba.get_num_threads()
    if mode == 0:
        per = max(1, -(-n_feat // n_tasks))
        for task in numba.prange(-(-n_feat // per)):
            z = np.zeros(n)  # values at the current feature's nonzeros, else 0 (reset after each feature)
            for f in range(task * per, min(n_feat, (task + 1) * per)):
                _sparse_feature(f, n, s0, rows, wptr, wind, wdat, cptr, cind, cval, z, out)
    else:
        n_blocks = -(-n_feat // BLOCK)
        per = max(1, -(-n_blocks // n_tasks))
        for task in numba.prange(-(-n_blocks // per)):
            zb = np.empty((n, BLOCK))  # the block's centred residuals, observations x features
            base = np.empty((ulib.shape[0], BLOCK))
            for blk in range(task * per, min(n_blocks, (task + 1) * per)):
                _residual_block(
                    blk * BLOCK, n, wptr, wind, wdat, cptr, cind, cval, lib_idx, ulib, uw, mode, zb, base, out
                )
    per = max(1, -(-n_feat // n_tasks))
    for task in numba.prange(-(-n_feat // per)):
        mark = np.zeros(n, np.bool_)
        for f in range(task * per, min(n_feat, (task + 1) * per)):
            joins = degsum = 0.0
            for t in range(dptr[f], dptr[f + 1]):
                mark[dind[t]] = True
            for t in range(dptr[f], dptr[f + 1]):
                i = dind[t]
                degsum += aptr[i + 1] - aptr[i]
                for e in range(aptr[i], aptr[i + 1]):
                    joins += mark[aind[e]]
            for t in range(dptr[f], dptr[f + 1]):
                mark[dind[t]] = False
            out[f, 7], out[f, 8], out[f, 9] = dptr[f + 1] - dptr[f], joins / 2, degsum


@njit(cache=True)
def _sparse_feature(f, n, s0, rows, wptr, wind, wdat, cptr, cind, cval, z, out):  # type: ignore[no-untyped-def]  # noqa: PLR0913, PLR0917  # pragma: no cover
    lo, hi = cptr[f], cptr[f + 1]
    mu = 0.0
    for t in range(lo, hi):
        mu += cval[t]
        z[cind[t]] = cval[t]
    mu /= n
    q = lin = 0.0
    sums = np.zeros(6)
    for t in range(lo, hi):
        i, v = cind[t], cval[t]
        acc = 0.0
        for e in range(wptr[i], wptr[i + 1]):
            acc += wdat[e] * z[wind[e]]
        q += v * acc
        lin += v * rows[i]
        d, dk = v - mu, 1.0
        for k in range(6):
            dk *= d
            sums[k] += dk
    dk = 1.0
    for k in range(6):
        dk *= -mu
        sums[k] += (n - (hi - lo)) * dk
    for t in range(lo, hi):
        z[cind[t]] = 0.0
    out[f, 0] = q - mu * lin + mu * mu * s0  # sum_ij w_ij (x_i - mu)(x_j - mu)
    out[f, 1:7] = sums


@njit(cache=True)
def _residual(v, u, b, ulib, mode, rate, clip, base):  # type: ignore[no-untyped-def]  # noqa: PLR0913, PLR0917  # pragma: no cover
    """Residual of count (mode 2) or value (mode 1) ``v`` at an observation with library size index ``u``."""
    if mode == 1:
        return base[u, b] + v
    m = ulib[u] * rate
    return min(max((v - m) / np.sqrt(m + m * m / 100.0), -clip), clip)


@njit(cache=True)
def _residual_block(f0, n, wptr, wind, wdat, cptr, cind, cval, lib_idx, ulib, uw, mode, zb, base, out):  # type: ignore[no-untyped-def]  # noqa: PLR0913, PLR0917  # pragma: no cover
    n_u, nb = ulib.shape[0], min(BLOCK, cptr.shape[0] - 1 - f0)
    clip = np.sqrt(n)
    llib = np.log(ulib)
    lmean = (uw * llib).sum() / n
    lcc = (uw * (llib - lmean) ** 2).sum()
    zbar = np.zeros(BLOCK)
    rate = np.zeros(BLOCK)
    base[:] = 0.0  # unused block columns stay 0
    for b in range(nb):
        lo, hi = cptr[f0 + b], cptr[f0 + b + 1]
        if mode == 1:  # x - mean - beta * lc, lc the centred log library size
            tot = beta = 0.0
            for t in range(lo, hi):
                tot += cval[t]
                beta += cval[t] * (llib[lib_idx[cind[t]]] - lmean)
            for u in range(n_u):
                base[u, b] = -tot / n - beta / lcc * (llib[u] - lmean)
        else:
            tot = 0.0
            for t in range(lo, hi):
                tot += cval[t]
            rate[b] = tot / (uw * ulib).sum()
            if tot > 0:  # no counts: residual 0, a constant feature
                for u in range(n_u):
                    m = ulib[u] * rate[b]
                    base[u, b] = max(-m / np.sqrt(m + m * m / 100.0), -clip)
        mean = 0.0
        for u in range(n_u):
            mean += uw[u] * base[u, b]
        for t in range(lo, hi):
            u = lib_idx[cind[t]]
            mean += _residual(cval[t], u, b, ulib, mode, rate[b], clip, base) - base[u, b]
        zbar[b] = mean / n
        sums = np.zeros(6)
        for u in range(n_u):
            d, dk = base[u, b] - zbar[b], 1.0
            for k in range(6):
                dk *= d
                sums[k] += uw[u] * dk
        for t in range(lo, hi):
            u = lib_idx[cind[t]]
            d, e, dk, ek = (
                _residual(cval[t], u, b, ulib, mode, rate[b], clip, base) - zbar[b],
                base[u, b] - zbar[b],
                1.0,
                1.0,
            )
            for k in range(6):
                dk *= d
                ek *= e
                sums[k] += dk - ek
        out[f0 + b, 1:7] = sums
    for i in range(n):
        u = lib_idx[i]
        for b in range(BLOCK):
            zb[i, b] = base[u, b] - zbar[b]
    for b in range(nb):
        for t in range(cptr[f0 + b], cptr[f0 + b + 1]):
            i = cind[t]
            zb[i, b] = _residual(cval[t], lib_idx[i], b, ulib, mode, rate[b], clip, base) - zbar[b]
    q = np.zeros(BLOCK)
    acc = np.empty(BLOCK)
    for i in range(n):
        acc[:] = 0.0
        for e in range(wptr[i], wptr[i + 1]):
            w, j = wdat[e], wind[e]
            for b in range(BLOCK):
                acc[b] += w * zb[j, b]
        for b in range(BLOCK):
            q[b] += zb[i, b] * acc[b]
    for b in range(nb):
        out[f0 + b, 0] = q[b]


@njit(parallel=True, cache=True)
def depth_join_moments(  # noqa: PLR0917  # pragma: no cover - numba: flat positional arguments only
    aptr: NDArrayA, aind: NDArrayA, tri: NDArrayA, lib_idx: NDArrayA, ulib: NDArrayA, uw: NDArrayA, m: NDArrayA
) -> NDArrayA:
    """Sums of pi_i pi_j over pairs, pi_i ((A pi)_i^2 - (A pi^2)_i) / 2 and pi_i pi_j pi_k over triangles, with
    ``pi_i = 1 - exp(-c lib_i)`` the chance that observation i is nonzero and ``c`` per feature so that they sum to
    ``m``. Where ``m > n / 2`` pi is the chance of being zero instead (the minority class). Library sizes enter through
    their unique values ``ulib`` (counts ``uw``, ``lib = ulib[lib_idx]``), so ``c`` costs O(#unique) per feature.
    """
    n = lib_idx.shape[0]
    out = np.zeros((m.shape[0], 3))
    total = (ulib * uw).sum()
    for f in numba.prange(m.shape[0]):
        c = m[f] / total  # 1 - exp(-x) <= x: starts at or below the root of the concave f(c) = m, so Newton rises to it
        for _ in range(200):
            val = der = 0.0
            for u in range(ulib.shape[0]):
                e = np.exp(-c * ulib[u])
                val += uw[u] * (1.0 - e)
                der += uw[u] * ulib[u] * e
            step = (m[f] - val) / der
            c += step
            if step <= 1e-15 * c:
                break
        pu = 1.0 - np.exp(-c * ulib)
        if m[f] > n / 2:
            pu = 1.0 - pu
        pi = np.empty(n)
        for i in range(n):
            pi[i] = pu[lib_idx[i]]
        pairs = centred = 0.0
        for i in range(n):
            s1 = s2 = 0.0
            for e in range(aptr[i], aptr[i + 1]):
                p = pi[aind[e]]
                s1 += p
                s2 += p * p
            pairs += pi[i] * s1
            centred += pi[i] * (s1 * s1 - s2)
        t3 = 0.0
        for t in range(tri.shape[0]):
            t3 += pi[tri[t, 0]] * pi[tri[t, 1]] * pi[tri[t, 2]]
        out[f, 0], out[f, 1], out[f, 2] = pairs / 2, centred / 2, t3
    return out


def join_moments(sums: NDArrayA, m: NDArrayA, n: int) -> tuple[NDArrayA, NDArrayA, NDArrayA]:
    """Expected neighbouring pairs, chains of three (exactly two pairs) and triangles among ``m`` (minority class)
    observations, from the sums of :func:`depth_join_moments` (or their uniform closed form). Finite-population
    factors make uniform ``pi = m / n`` exact for ``m`` observations placed at random."""
    m = np.asarray(m, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        f2 = np.where(m > 1, (m - 1) / m * n / (n - 1), 0)
        f3 = np.where(m > 2, (m - 1) * (m - 2) / m**2 * n * n / ((n - 1) * (n - 2)), 0)
    pairs, centred, tri3 = sums.T
    return pairs * f2, (centred - 3 * tri3) * f3, tri3 * f3


def join_count_sf(joins: NDArrayA, mean: NDArrayA, chains: NDArrayA, tri: NDArrayA, kmax: int = 128) -> NDArrayA:
    """P(J >= joins) for J, the number of neighbouring pairs among the nonzero observations, from its expected pairs,
    chains and triangles (:func:`join_moments`).

    Below one expected pair, J is a compound Poisson count of lone pairs, chains (2 pairs) and triangles (3 pairs);
    above it, J is Poisson. In permutation checks (grids of 3k to 100k observations) a plain Poisson count
    underestimated P(J >= 3) up to 3x below one expected pair, because it misses triangles, and the clump counts
    overstated the variance above it; the two together stayed within 1.17x of exact up to 21 expected pairs. Tails
    beyond ``kmax`` pairs are bounded by P(J >= kmax).
    """
    sparse_regime = mean < 1
    rate3, rate2 = np.where(sparse_regime, tri, 0), np.where(sparse_regime, chains, 0)
    rates = np.stack([np.maximum(mean - 2 * rate2 - 3 * rate3, 0), rate2, rate3])  # clump sizes 1, 2, 3
    pmf = np.zeros((kmax, np.size(mean)))
    pmf[0] = np.exp(-rates.sum(0))
    for j in range(1, kmax):  # Panjer recursion: j p_j = sum_s s rate_s p_(j - s)
        pmf[j] = sum(s * rates[s - 1] * pmf[j - s] for s in (1, 2, 3) if j >= s) / j
    k = np.clip(np.asarray(joins, dtype=np.int64), 0, kmax - 1)
    below = np.cumsum(pmf, axis=0) - pmf  # P(J < j)
    return np.clip(1 - below[k, np.arange(np.size(mean))], 0.0, 1.0)
