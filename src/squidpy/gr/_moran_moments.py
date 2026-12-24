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
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from itertools import permutations
from math import factorial, prod
from typing import Any

import numpy as np
from numba import njit
from scipy import sparse, stats

from squidpy._utils import NDArrayA

__all__ = [
    "depth_join_moments",
    "feature_sums",
    "graph_coefficients",
    "join_count_sf",
    "johnson_pval",
    "join_moments",
    "lib_pairs",
    "moments_from_power_sums",
    "pearson3_pval",
    "run_tasks",
    "triangles",
]

Coefficients = dict[int, dict[tuple[int, ...], float]]


@cache
def _set_partitions(m: int) -> tuple[tuple[int, ...], ...]:
    """Set partitions of ``range(m)`` as restricted growth strings."""
    return ((),) if m == 0 else tuple((*p, b) for p in _set_partitions(m - 1) for b in range(len(set(p)) + 1))


def _coarsenings(p: tuple[int, ...]) -> list[tuple[tuple[int, ...], int]]:
    """Partitions ``q`` coarser than ``p`` with the Moebius function ``mu(p, q)`` of the partition lattice."""
    out = []
    for sigma in _set_partitions(len(set(p))):
        seen: dict[int, int] = {}
        q = tuple(seen.setdefault(sigma[b], len(seen)) for b in p)
        out.append((q, prod((-1) ** (c - 1) * factorial(c - 1) for c in Counter(sigma).values())))
    return out


def _components(q: tuple[int, ...]) -> tuple[Any, ...] | None:
    """Connected components of the multigraph with one edge per index pair of ``q``, each in canonical form
    (sorted ``(u, v, multiplicity)``, smallest over vertex relabellings); None if ``q`` puts an edge on the diagonal."""
    edges: Counter[tuple[int, int]] = Counter()
    for u, v in zip(q[::2], q[1::2], strict=True):
        if u == v:
            return None
        edges[min(u, v), max(u, v)] += 1
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    out, seen = [], set()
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
        lab = {x: i for i, x in enumerate(sorted(comp))}
        out.append(_canonical(tuple(sorted((lab[u], lab[v], m) for (u, v), m in edges.items() if u in comp))))
    return tuple(sorted(out))


@cache
def _canonical(edges: tuple[tuple[int, int, int], ...]) -> tuple[tuple[int, int, int], ...]:
    """Smallest relabelling of a connected pattern's ``(u, v, multiplicity)`` edges over all vertex orders."""
    n_vert = 1 + max(max(u, v) for u, v, _ in edges)
    return min(
        tuple(sorted((min(perm[u], perm[v]), max(perm[u], perm[v]), m) for u, v, m in edges))
        for perm in permutations(range(n_vert))
    )


@cache
def _moment_structure(k: int) -> tuple[list[tuple[int, ...]], list[Any], NDArrayA]:
    """The part of the k-th moment that doesn't depend on the graph.

    Returns the integer partitions ``lam`` of 2k, the distinct component multisets ``sig`` of the partitions of the 2k
    index positions, and ``c[m, lam, sig]`` such that the coefficient of ``prod_s p_s`` (s in lam) is
    ``sum_m c[m, lam] @ graph_sums / (n (n - 1) ... (n - m + 1))``: the exact-pattern sum of A for a partition with m
    blocks is ``sum_q mu(p, q) graph_sum(q)`` over coarser q, and the same holds for ``z z'`` with power-sum products.
    """
    parts = _set_partitions(2 * k)
    lams: dict[tuple[int, ...], int] = {}
    sigs: dict[Any, int] = {}
    lam_of, sig_of = {}, {}
    for q in parts:
        lam_of[q] = lams.setdefault(tuple(sorted(Counter(q).values())), len(lams))
        comp = _components(q)
        sig_of[q] = -1 if comp is None else sigs.setdefault(comp, len(sigs))
    c = np.zeros((2 * k + 1, len(lams), len(sigs)))
    for p in parts:
        by_lam, by_sig = np.zeros(len(lams)), np.zeros(len(sigs))
        for q, mu in _coarsenings(p):
            by_lam[lam_of[q]] += mu
            if sig_of[q] >= 0:
                by_sig[sig_of[q]] += mu
        c[len(set(p))] += np.outer(by_lam, by_sig)
    return list(lams), list(sigs), c


def _graph_sum(powers: dict[int, sparse.csr_matrix], edges: tuple[tuple[int, int, int], ...]) -> float:
    """Sum over all vertex assignments of ``prod a_uv^mult`` for a connected pattern with at most four edges: a tree, a
    4-cycle, or a triangle with at most one pendant edge. ``powers[m]`` is the elementwise m-th power of A."""
    n_vert = 1 + max(max(u, v) for u, v, _ in edges)
    if len(edges) == n_vert - 1:  # tree: pass messages from the leaves to vertex 0
        adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for u, v, m in edges:
            adj[u].append((v, m))
            adj[v].append((u, m))

        def message(v: int, parent: int) -> NDArrayA:
            out = np.ones(powers[1].shape[0])
            for w, m in adj[v]:
                if w != parent:
                    out = out * (powers[m] @ message(w, v))
            return out

        return float(message(0, -1).sum())
    if len(edges) == 4 and n_vert == 4 and all(sum(x in e[:2] for e in edges) == 2 for x in range(4)):  # 4-cycle
        a2 = powers[1] @ powers[1]
        return float(a2.multiply(a2).sum())
    mult = {(u, v): m for u, v, m in edges}
    deg = Counter(x for e in mult for x in e)
    i, j, k = (x for x in range(n_vert) if deg[x] >= 2)
    weight = np.ones(powers[1].shape[0])
    for (u, v), m in mult.items():  # the pendant edge hangs off the triangle vertex ``i``
        if deg[u] == 1 or deg[v] == 1:
            anchor = v if deg[u] == 1 else u
            weight = np.asarray(powers[m].sum(1)).ravel()
            i, j, k = anchor, *(x for x in (i, j, k) if x != anchor)
    get = lambda x, y: powers[mult[min(x, y), max(x, y)]]  # noqa: E731
    return float(weight @ np.asarray((get(i, j) @ get(j, k)).multiply(get(k, i)).sum(1)).ravel())


def graph_coefficients(w: sparse.spmatrix | NDArrayA, kmax: int = 4) -> Coefficients:
    """Coefficients of the power-sum polynomials for the first ``kmax`` raw moments of ``z' W z`` under randomisation."""
    w = sparse.csr_matrix(w, dtype=np.float64)
    a = sparse.csr_matrix((w + w.T) / 2.0)
    a.setdiag(0)
    a.eliminate_zeros()
    n = a.shape[0]
    powers = {m: a.power(m) for m in range(1, kmax + 1)}
    value: dict[Any, float] = {}
    coef = {}
    for k in range(1, kmax + 1):
        lams, sigs, c = _moment_structure(k)
        for sig in sigs:
            for comp in sig:
                if comp not in value:
                    value[comp] = _graph_sum(powers, comp)
        ge = np.array([prod(value[comp] for comp in sig) for sig in sigs])
        falling = np.cumprod([1.0, *(float(n - i) for i in range(2 * k))])  # n (n - 1) ... (n - m + 1), 0 if m > n
        u = sum(c[m] @ ge / falling[m] for m in range(1, 2 * k + 1) if falling[m])
        coef[k] = dict(zip(lams, u, strict=True))
    return coef


def moments_from_power_sums(
    sums: NDArrayA, n: int, coef: Coefficients, s0: float
) -> tuple[NDArrayA, NDArrayA, NDArrayA, NDArrayA, NDArrayA]:
    """Exact mean, variance, skewness and excess kurtosis of Moran's I under randomisation from each feature's centred
    power sums (rows s = 1..8), plus the effective number of observations ``(sum z^2)^2 / sum z^4`` (the nonzero count
    for 0/1 features)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.sqrt(sums[1] / n)  # scaled to sum z^2 = n
        p = {s: sums[s - 1] / scale**s for s in range(1, 9)}
        m1, m2, m3, m4 = (sum(c * prod(p[s] for s in lam) for lam, c in coef[k].items()) / s0**k for k in (1, 2, 3, 4))
        var = m2 - m1**2
        skew = (m3 - 3 * m1 * m2 + 2 * m1**3) / var**1.5
        kurt = (m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4) / var**2 - 3
        n_eff = n**2 / p[4]
    return m1, var, skew, kurt, n_eff


def pearson3_pval(score: NDArrayA, expected: float, var: NDArrayA, skew: NDArrayA, two_tailed: bool) -> NDArrayA:
    """P(I >= score) under a Pearson type III (gamma) law with the given mean, variance and skewness.

    With ``two_tailed``, twice the smaller tail. The gamma's short tail is bounded, so that side, and features with
    absolute skewness below 0.01, get the normal tail.
    """
    z = (score - expected) / np.sqrt(var)
    shape = 4.0 / np.maximum(np.abs(skew), 0.01) ** 2
    normal = np.abs(skew) < 0.01
    if not two_tailed:  # the upper tail is the gamma's long side only for positive skew
        return np.where(normal | (skew < 0), stats.norm.sf(z), stats.gamma.sf(z * np.sqrt(shape) + shape, shape))
    gamma_side = (z * skew > 0) & ~normal
    p = np.where(gamma_side, stats.gamma.sf(np.abs(z) * np.sqrt(shape) + shape, shape), stats.norm.sf(np.abs(z)))
    return np.minimum(2 * p, 1.0)


def _lognormal_omega(skew2: NDArrayA) -> NDArrayA:
    """``exp(sigma^2)`` of the lognormal with squared skewness ``skew2``: the root of ``(w - 1) (w + 2)^2 = skew2``."""
    t = np.cbrt(1 + skew2 / 2 + np.sqrt(skew2 + skew2**2 / 4))
    return t + 1 / t - 1


def _johnson_su(skew2: NDArrayA, kurt: NDArrayA) -> tuple[NDArrayA, NDArrayA]:
    """Johnson S_U law ``sinh((Z - gamma) / delta)`` with squared skewness ``skew2`` and kurtosis ``kurt`` (not excess):
    ``omega = exp(1 / delta^2)`` and ``cosh(2 gamma / delta)``.

    For a given omega the kurtosis fixes ``c = cosh(2 gamma / delta)`` through a quadratic; the skewness then falls
    from that of the lognormal with this kurtosis (c infinite) to 0 at the symmetric law, so omega follows by bisection.
    """

    def cosh2(w: NDArrayA) -> NDArrayA:
        k = w**2 * (w**4 + 2 * w**3 + 3 * w**2 - 3)
        qa, qb, qc = 2 * (k - kurt * w**2), 4 * w * (w * (w + 2) - kurt), 3 * (2 * w + 1) - k - 2 * kurt
        return (-qb + np.sqrt(np.maximum(qb**2 - 4 * qa * qc, 0.0))) / (2 * qa)

    hi = np.sqrt(np.sqrt(2 * kurt - 2) - 1)  # the symmetric law with this kurtosis
    lo, top = np.ones_like(hi), hi  # lo: the lognormal with this kurtosis, w^4 + 2 w^3 + 3 w^2 - 3 = kurt
    for _ in range(60):
        w = (lo + top) / 2
        below = w**4 + 2 * w**3 + 3 * w**2 - 3 < kurt
        lo, top = np.where(below, w, lo), np.where(below, top, w)
    lo = top
    for _ in range(60):
        w = (lo + hi) / 2
        c = np.maximum(cosh2(w), 1.0)
        sh = np.sqrt((c - 1) / 2)
        b1 = w * (w - 1) * (w * (w + 2) * (3 * sh + 4 * sh**3) + 3 * sh) ** 2 / (2 * (w * c + 1) ** 3)
        low = b1 < skew2  # too little skewness: omega is too large
        lo, hi = np.where(low, lo, w), np.where(low, w, hi)
    w = (lo + hi) / 2
    return w, np.maximum(cosh2(w), 1.0)


def johnson_pval(
    score: NDArrayA, expected: float, var: NDArrayA, skew: NDArrayA, kurt: NDArrayA, *, two_tailed: bool
) -> NDArrayA:
    """P(I >= score) under a Johnson S_U law with the given mean, variance, skewness and excess kurtosis.

    S_U needs more kurtosis than the lognormal with that skewness has; below it, the shifted lognormal (the S_U limit)
    is used, so the tail is never lighter than the lognormal's. With ``two_tailed``, twice the smaller tail. The
    lognormal's short tail is bounded, so that side gets the normal tail, and so do features with absolute skewness
    below 0.01 unless their kurtosis calls for S_U.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        skew2 = np.maximum(
            np.nan_to_num(skew, nan=0.0) ** 2, 0.01**2
        )  # near-symmetric laws are fitted at |skew| = 0.01
        w0 = _lognormal_omega(skew2)
        su = kurt > (w0**4 + 2 * w0**3 + 3 * w0**2 - 6) * (1 + 1e-6)
        normal = ~(np.abs(skew) >= 0.01) & ~su
        mirror = np.where((skew < 0) & ~normal, -1.0, 1.0)  # to positive skewness
        z = (score - expected) / np.sqrt(var) * mirror
        w, c = _johnson_su(skew2, np.where(su, kurt + 3, 4.0))
        sh = np.sqrt((c - 1) / 2)  # sinh(-gamma / delta) > 0
        u = np.sqrt(w) * sh + z * np.sqrt((w - 1) * (w * c + 1) / 2)
        arg_su = (np.arcsinh(u) - np.arcsinh(sh)) / np.sqrt(np.log(w))
        arg = np.sqrt(w0) + z * np.sqrt(w0 * (w0 - 1))
        upper_ln = stats.norm.sf(np.log(np.maximum(arg, 1e-300)) / np.sqrt(np.log(w0)))
        long_side = np.where(su, stats.norm.sf(arg_su), upper_ln)  # P(Z' >= z) in the mirrored law
        short_su = stats.norm.cdf(arg_su)
    up = (skew >= 0) & ~normal  # is the upper tail of I the long side?
    upper = np.where(normal, stats.norm.sf(z), np.where(up, long_side, np.where(su, short_su, stats.norm.sf(-z))))
    if not two_tailed:
        return upper
    lower = np.where(normal, stats.norm.cdf(z), np.where(up, np.where(su, short_su, stats.norm.cdf(z)), long_side))
    return np.minimum(2 * np.minimum(upper, lower), 1.0)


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


def lib_pairs(w: sparse.csr_matrix, lib_idx: NDArrayA, n_lib: int) -> sparse.csr_matrix:
    """Weights of ``w`` summed by the library size indices of both ends: ``L' W L`` for the n x #unique indicator L."""
    ind = sparse.csr_matrix((np.ones(len(lib_idx)), (np.arange(len(lib_idx)), lib_idx)), shape=(len(lib_idx), n_lib))
    return sparse.csr_matrix(ind.T @ w @ ind)


def run_tasks(task: Callable[..., None], n_items: int, n_threads: int, *args: Any) -> None:
    """Run ``task(lo, hi, *args)`` over ``4 * n_threads`` contiguous ranges of ``range(n_items)`` on a thread pool.

    Each item is computed by one task in a fixed order, so results don't depend on ``n_threads``. The tasks are
    ``nogil`` numba functions: their cache loads in milliseconds, unlike ``parallel=True`` ones.
    """
    edges = np.linspace(0, n_items, 4 * n_threads + 1).astype(np.int64)
    with ThreadPoolExecutor(n_threads) as pool:
        list(pool.map(lambda k: task(edges[k], edges[k + 1], *args), range(len(edges) - 1)))


@njit(nogil=True, cache=True)
def feature_sums(  # noqa: PLR0913, PLR0917  # pragma: no cover - numba: flat positional arguments only
    lo,
    hi,
    wptr,
    wind,
    wdat,
    wlib,
    tptr,
    tind,
    tdat,
    tlib,
    eptr,
    eind,
    edat,
    aptr,
    aind,
    cptr,
    cind,
    cval,
    dptr,
    dind,
    lib_idx,
    ulib,
    uw,
    mode,
    out,
):  # type: ignore[no-untyped-def]
    """For features ``lo:hi`` (CSC columns of ``c``): ``out[f]`` = (z'Wz, sums of z^s for s = 1..8, nonzero count,
    pairs in A among the nonzero observations, sum of their A-degrees), with z the centred feature.

    ``mode`` 0: the values; 1: their residual on the centred log library size; 2: the NB Pearson residual of counts
    (theta 100, clipped at sqrt(n)). Where the value is 0, z depends on the library size only: z = beta[u] for an
    observation with library size ``ulib[u]`` (``uw[u]`` observations; observation i has ``u = lib_idx[i]``), plus
    delta at the nonzeros. So z'Wz = beta'E beta + delta'(W + W')beta + delta'W delta, with E the weights summed by
    library size pairs (:func:`lib_pairs`), ``wlib`` / ``tlib`` the library size index of each edge's far end in W
    and W' (CSR ``t``), and the power sums go over the unique library sizes: O(nnz(E) + nnz * degree) per feature,
    nothing per observation. Mode 0 is the case of one library size and beta = -mean. Nonzero observations are those
    in the CSC pattern ``d``.
    """
    n, n_u = wptr.shape[0] - 1, ulib.shape[0]
    clip = np.sqrt(n)
    llib = np.log(ulib)
    lmean = (uw * llib).sum() / n
    lcc = (uw * (llib - lmean) ** 2).sum()
    lsum = (uw * ulib).sum()
    delta = np.zeros(n)  # delta at the current feature's nonzeros, else 0 (reset after each feature)
    mark = np.zeros(n, np.bool_)
    beta = np.empty(n_u)
    zeros = uw.copy()  # observations per library size where the current feature is 0
    for f in range(lo, hi):
        c0, c1 = cptr[f], cptr[f + 1]
        if mode != 2 and c1 - c0 == n and cval[c0:c1].min() == cval[c0:c1].max():  # constant: no residual left
            out[f, :9] = np.nan
            _joins(f, aptr, aind, dptr, dind, mark, out)
            continue
        tot = slope = 0.0
        for t in range(c0, c1):
            tot += cval[t]
            if mode == 1:
                slope += cval[t] * (llib[lib_idx[cind[t]]] - lmean)
        rate = tot / lsum
        for u in range(n_u):  # residual where the value is 0
            if mode == 0:
                beta[u] = -tot / n
            elif mode == 1:
                beta[u] = -tot / n - slope / lcc * (llib[u] - lmean)
            else:
                m = ulib[u] * rate
                beta[u] = max(-m / np.sqrt(m + m * m / 100.0), -clip) if tot > 0 else 0.0
        mean = 0.0
        for u in range(n_u):
            mean += uw[u] * beta[u]
        for t in range(c0, c1):
            i = cind[t]
            u = lib_idx[i]
            if mode == 2:
                m = ulib[u] * rate
                r = min(max((cval[t] - m) / np.sqrt(m + m * m / 100.0), -clip), clip)
            else:
                r = beta[u] + cval[t]
            delta[i] = r - beta[u]
            mean += delta[i]
        mean /= n
        for u in range(n_u):
            beta[u] -= mean
        for t in range(c0, c1):
            zeros[lib_idx[cind[t]]] -= 1
        sums = np.zeros(8)  # zero class per library size plus the nonzeros, each centred: no cancellation
        for u in range(n_u):
            dk = 1.0
            for k in range(8):
                dk *= beta[u]
                sums[k] += zeros[u] * dk
        for t in range(c0, c1):
            zeros[lib_idx[cind[t]]] += 1
        q = 0.0
        if c1 - c0 == n:  # no zeros: the split would cancel (beta ~ -mean, delta ~ value), so sum z directly
            for t in range(c0, c1):
                i = cind[t]
                delta[i] += beta[lib_idx[i]]
                dk = 1.0
                for k in range(8):
                    dk *= delta[i]
                    sums[k] += dk
            for i in range(n):
                acc = 0.0
                for e in range(wptr[i], wptr[i + 1]):
                    acc += wdat[e] * delta[wind[e]]
                q += delta[i] * acc
        else:
            for u in range(n_u):
                acc = 0.0
                for e in range(eptr[u], eptr[u + 1]):
                    acc += edat[e] * beta[eind[e]]
                q += beta[u] * acc
            for t in range(c0, c1):
                i = cind[t]
                b, dl = beta[lib_idx[i]], delta[i]
                dk = 1.0
                for k in range(8):
                    dk *= b + dl
                    sums[k] += dk
                acc = 0.0
                for e in range(wptr[i], wptr[i + 1]):
                    acc += wdat[e] * (beta[wlib[e]] + delta[wind[e]])
                for e in range(tptr[i], tptr[i + 1]):
                    acc += tdat[e] * beta[tlib[e]]
                q += dl * acc
        for t in range(c0, c1):
            delta[cind[t]] = 0.0
        out[f, 0] = q
        out[f, 1:9] = sums
        _joins(f, aptr, aind, dptr, dind, mark, out)


@njit(nogil=True, cache=True)
def _joins(f, aptr, aind, dptr, dind, mark, out):  # type: ignore[no-untyped-def]  # noqa: PLR0913, PLR0917  # pragma: no cover
    """Nonzero count, pairs in A among the nonzero observations and the sum of their A-degrees, into ``out[f, 9:]``."""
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
    out[f, 9], out[f, 10], out[f, 11] = dptr[f + 1] - dptr[f], joins / 2, degsum


BLOCK = 8
"""Features that share one pass over the graph for the first centred term of :func:`depth_join_moments`."""


@njit(nogil=True, cache=True)
def depth_join_moments(  # noqa: PLR0913, PLR0917  # pragma: no cover - numba: flat positional arguments only
    lo,
    hi,
    m,
    n,
    ulib,
    uw,
    eptr,
    eind,
    edat,
    aptr,
    alib,
    lib_idx,
    tri_u,
    tri_c,
    out,
):  # type: ignore[no-untyped-def]
    """For features ``lo:hi``: sums of pi_i pi_j over pairs, pi_i ((A pi)_i^2 - (A pi^2)_i) / 2 and pi_i pi_j pi_k
    over triangles, with ``pi_i = 1 - exp(-c lib_i)`` the chance that observation i is nonzero and ``c`` per feature
    so that they sum to ``m``; where ``m > n / 2``, pi is the chance of being zero (the minority class).

    pi depends on the library size only, so pairs and the second centred term go through E, the pair counts by
    library size (:func:`lib_pairs` of A), and triangles through their unique library size triples ``tri_u`` (counts
    ``tri_c``). The first centred term needs each observation's neighbour sum (``alib``: library size index of each
    neighbour in A), O(nnz(A)) per BLOCK features, and only feeds the compound Poisson below one expected pair, so it
    is skipped above 2.
    """
    n_u = ulib.shape[0]
    total = (ulib * uw).sum()
    p = np.empty(n_u)
    pb = np.zeros((n_u, BLOCK))  # features waiting for the first centred term; BLOCK of them share one pass over A
    waiting = np.empty(BLOCK, np.int64)
    n_wait = 0
    for f in range(lo, hi):
        c = m[f] / total  # 1 - exp(-x) <= x: starts at or below the root of the concave f(c) = m, so Newton rises to it
        for _ in range(200):
            val = der = 0.0
            for u in range(n_u):
                e = np.exp(-c * ulib[u])
                val += uw[u] * (1.0 - e)
                der += uw[u] * ulib[u] * e
            step = (m[f] - val) / der
            c += step
            if step <= 1e-15 * c:
                break
        for u in range(n_u):
            p[u] = 1.0 - np.exp(-c * ulib[u])
            if m[f] > n / 2:
                p[u] = 1.0 - p[u]
        pairs = sq_far = 0.0
        for u in range(n_u):
            a1 = a2 = 0.0
            for e in range(eptr[u], eptr[u + 1]):
                q = p[eind[e]]
                a1 += edat[e] * q
                a2 += edat[e] * q * q
            pairs += p[u] * a1
            sq_far += p[u] * a2
        t3 = 0.0
        for t in range(tri_c.shape[0]):
            t3 += tri_c[t] * p[tri_u[t, 0]] * p[tri_u[t, 1]] * p[tri_u[t, 2]]
        out[f, 0], out[f, 1], out[f, 2] = pairs / 2, -sq_far / 2, t3
        if pairs / 2 < 2:
            pb[:, n_wait] = p
            waiting[n_wait] = f
            n_wait += 1
        if n_wait == BLOCK or (f == hi - 1 and n_wait > 0):
            _near_block(n, aptr, alib, lib_idx, pb, waiting, n_wait, out)
            pb[:] = 0.0
            n_wait = 0


@njit(nogil=True, cache=True)
def _near_block(n, aptr, alib, lib_idx, pb, waiting, n_wait, out):  # type: ignore[no-untyped-def]  # noqa: PLR0913, PLR0917  # pragma: no cover
    """Add sum_i pi_i (A pi)_i^2 / 2 for the waiting features (columns of ``pb``), in one pass over A."""
    s1 = np.empty(BLOCK)
    sq_near = np.zeros(BLOCK)
    for i in range(n):
        s1[:] = 0.0
        for e in range(aptr[i], aptr[i + 1]):
            u = alib[e]
            for b in range(BLOCK):
                s1[b] += pb[u, b]
        u = lib_idx[i]
        for b in range(BLOCK):
            sq_near[b] += pb[u, b] * s1[b] * s1[b]
    for b in range(n_wait):
        out[waiting[b], 1] += sq_near[b] / 2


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
    tail = np.cumsum(pmf[::-1], axis=0)[::-1]  # summed upward: no 1 - cumsum cancellation for tiny tails
    beyond = 1 - pmf.sum(0)  # mass at kmax and above; below ~kmax * eps it is rounding, not mass
    beyond = np.where(beyond > 1e-13, beyond, 0.0)
    return np.clip(tail[k, np.arange(np.size(mean))] + beyond, 0.0, 1.0)
