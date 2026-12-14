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

import numpy as np
from scipy import sparse, stats

from squidpy._utils import NDArrayA

__all__ = ["graph_coefficients", "join_count_sf", "pearson3_pval", "randomisation_moments"]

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


def _power_sums(x: sparse.spmatrix | NDArrayA) -> tuple[dict[int, NDArrayA], NDArrayA]:
    """Power sums 1..6 of each centred column of ``x`` (observations x features), scaled to ``sum z^2 = n``; O(nnz)."""
    n = x.shape[0]
    if sparse.issparse(x):
        x = sparse.csc_matrix(x, dtype=np.float64)
        mu = np.asarray(x.sum(0)).ravel() / n
        dev = x.data - np.repeat(mu, np.diff(x.indptr))
        n_zero = n - np.diff(x.indptr)
        col = np.repeat(np.arange(x.shape[1]), np.diff(x.indptr))
        p = {s: np.bincount(col, dev**s, minlength=x.shape[1]) + n_zero * (-mu) ** s for s in range(1, 7)}
    else:
        z = np.asarray(x, dtype=np.float64)
        z = z - z.mean(0)
        p = {s: (z**s).sum(0) for s in range(1, 7)}
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.sqrt(p[2] / n)
        return {s: v / scale**s for s, v in p.items()}, p[2]


def randomisation_moments(
    x: sparse.spmatrix | NDArrayA, coef: Coefficients, s0: float
) -> tuple[NDArrayA, NDArrayA, NDArrayA, NDArrayA]:
    """Exact mean, variance and skewness of Moran's I under randomisation for each column of ``x``, plus the effective
    number of observations ``(sum z^2)^2 / sum z^4`` (the nonzero count for 0/1 features)."""
    p, _ = _power_sums(x)
    m1, m2, m3 = (sum(c * prod(p[s] for s in lam) for lam, c in coef[k].items()) / s0**k for k in (1, 2, 3))
    var = m2 - m1**2
    with np.errstate(divide="ignore", invalid="ignore"):
        skew = (m3 - 3 * m1 * m2 + 2 * m1**3) / var**1.5
        n_eff = x.shape[0] ** 2 / p[4]
    return m1, var, skew, n_eff


def pearson3_pval(score: NDArrayA, expected: float, var: NDArrayA, skew: NDArrayA, two_tailed: bool) -> NDArrayA:
    """Tail probability of ``score`` on its side of ``expected``, from a Pearson type III (gamma) law with the given
    mean, variance and skewness.

    The gamma law is used on the side the skew points to. Its other tail is bounded, so that side, and features with
    absolute skewness below 0.01, get the normal tail.
    """
    z = (score - expected) / np.sqrt(var)
    shape = 4.0 / np.maximum(np.abs(skew), 0.01) ** 2
    gamma_side = (z * skew > 0) & (np.abs(skew) >= 0.01)
    p = np.where(gamma_side, stats.gamma.sf(np.abs(z) * np.sqrt(shape) + shape, shape), stats.norm.sf(np.abs(z)))
    return np.minimum(2 * p, 1.0) if two_tailed else p


def join_count_sf(joins: NDArrayA, m: NDArrayA, adj: sparse.csr_matrix, kmax: int = 128) -> NDArrayA:
    """P(J >= joins) for J, the number of neighbouring pairs among ``m`` observations placed at random on ``adj``.

    J is approximated as a compound Poisson count of clumps of 1, 2 and 3 pairs that matches the exact mean and
    variance of J, with triangles at their exact expected count. In permutation checks a plain Poisson count
    underestimated P(J >= 3) up to 3x when few pairs are expected (it misses the triangles), and clump counts taken
    as independent overstated the variance once several pairs are expected. Tails beyond ``kmax`` pairs are bounded
    by P(J >= kmax), so the expected number of pairs should stay well below ``kmax``.
    """
    n = adj.shape[0]
    deg = np.asarray(adj.sum(axis=1)).ravel()
    edges = adj.nnz / 2
    triangles = adj.multiply(adj @ adj).sum() / 6
    adjacent = (deg * (deg - 1) / 2).sum()  # unordered pairs of edges that share an observation
    m = np.asarray(m, dtype=np.float64)
    pick = [np.prod([(m - i) / (n - i) for i in range(k)], axis=0) for k in (2, 3, 4)]  # all of k given obs are chosen
    mean = edges * pick[0]
    var = mean + 2 * adjacent * pick[1] + (edges * (edges - 1) - 2 * adjacent) * pick[2] - mean**2
    rate3 = triangles * pick[1]
    rate2 = np.maximum((var - mean - 6 * rate3) / 2, 0)  # clump of s pairs adds s to the mean and s^2 to the variance
    rate3 = np.where(var - mean - 6 * rate3 < 0, np.maximum((var - mean) / 6, 0), rate3)
    rate1 = np.maximum(mean - 2 * rate2 - 3 * rate3, 0)
    rates = np.stack([rate1, rate2, rate3])
    pmf = np.zeros((kmax, m.size))
    pmf[0] = np.exp(-rates.sum(0))
    for j in range(1, kmax):  # Panjer recursion: j p_j = sum_s s rate_s p_(j - s)
        pmf[j] = sum(s * rates[s - 1] * pmf[j - s] for s in (1, 2, 3) if j >= s) / j
    k = np.clip(np.asarray(joins, dtype=np.int64), 0, kmax - 1)
    below = np.cumsum(pmf, axis=0) - pmf  # P(J < j)
    return np.clip(1 - below[k, np.arange(m.size)], 0.0, 1.0)
