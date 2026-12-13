"""Exact randomisation moments of Moran's I and the Pearson type III p-value built on them.

Under randomisation the denominator of Moran's I is fixed, and its numerator is a quadratic assignment statistic
``sum_ij a_ij z_pi(i) z_pi(j)`` with ``A = (W + W') / 2`` (zero diagonal) and ``pi`` a uniform random permutation. Its k-th
raw moment is a sum over the set partitions of the ``2k`` index positions: the sum of A over index tuples with exactly that
equality pattern, times the same sum for ``z z'``, divided by ``n (n - 1) ... (n - m + 1)`` for ``m`` distinct indices
(Mielke 1979; Hubert 1987). Exact-pattern sums follow from unrestricted ones by Moebius inversion on the partition lattice.
For ``z z'`` the unrestricted sums are products of power sums ``sum z^s``, so each graph reduces to a few coefficients and
each gene costs O(n). For A they are contractions of at most three edges, all O(nnz) except the triangle term, which is
O(nnz * degree).
"""

from __future__ import annotations

from collections import defaultdict
from functools import cache
from math import factorial

import numpy as np
from scipy import sparse, stats

from squidpy._utils import NDArrayA

__all__ = ["graph_coefficients", "randomisation_var_skew", "pearson3_pval"]


@cache
def _set_partitions(m: int) -> tuple[tuple[int, ...], ...]:
    """Set partitions of ``range(m)`` as restricted growth strings."""
    out: list[tuple[int, ...]] = []

    def rec(prefix: list[int], k: int) -> None:
        if len(prefix) == m:
            out.append(tuple(prefix))
            return
        for b in range(k + 1):
            rec([*prefix, b], max(k, b + 1))

    rec([], 0)
    return tuple(out)


def _blocks(p: tuple[int, ...]) -> list[list[int]]:
    d: dict[int, list[int]] = defaultdict(list)
    for pos, b in enumerate(p):
        d[b].append(pos)
    return list(d.values())


def _mobius(p: tuple[int, ...], q: tuple[int, ...]) -> int:
    """Moebius function of the partition lattice; 0 unless ``p`` refines ``q``."""
    if any(len({q[i] for i in blk}) > 1 for blk in _blocks(p)):
        return 0
    out = 1
    for qb in _blocks(q):
        c = len({p[i] for i in qb})
        out *= (-1) ** (c - 1) * factorial(c - 1)
    return out


def _contract(a: sparse.csr_matrix, rows: dict[int, NDArrayA], sums: dict[int, float], q: tuple[int, ...]) -> float:
    """Sum over all values of ``q``'s blocks of ``prod_t a[q(2t), q(2t+1)]`` for symmetric ``a`` with zero diagonal."""
    edges: dict[tuple[int, int], int] = defaultdict(int)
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
            total *= sums[mults[0]]
        elif len(comp) == 3 and len(mults) == 2:  # path of two edges
            total *= float(rows[mults[0]] @ rows[mults[1]])
        elif len(comp) == 4:  # star or path of three edges
            star = max(len(adj[v]) for v in comp) == 3
            total *= float((rows[1] ** 3).sum() if star else rows[1] @ (a @ rows[1]))
        else:  # triangle
            total *= float(a.multiply(a @ a).sum())
    return total


def graph_coefficients(w: sparse.spmatrix | NDArrayA) -> dict[int, dict[tuple[int, ...], float]]:
    """Coefficients of the power-sum polynomials for the first three raw moments of ``z' W z`` under randomisation."""
    a = sparse.csr_matrix((w + w.T) / 2.0, dtype=np.float64)
    a.setdiag(0)
    a.eliminate_zeros()
    n = a.shape[0]
    powers = {m: a.power(m) for m in (1, 2, 3)}
    rows = {m: np.asarray(p.sum(1)).ravel() for m, p in powers.items()}
    sums = {m: float(p.sum()) for m, p in powers.items()}
    coef = {}
    for k in (1, 2, 3):
        parts = _set_partitions(2 * k)
        ge = {q: _contract(a, rows, sums, q) for q in parts}
        # E = sum_p exactA_p exactB_p / n_(|p|), exact_p = sum_q mu(p, q) ge_q; B's unrestricted sums are power-sum products
        v = {
            p: sum(_mobius(p, q) * ge[q] for q in parts) / np.prod(n - np.arange(len(set(p)), dtype=float))
            for p in parts
        }
        u: dict[tuple[int, ...], float] = defaultdict(float)
        for q in parts:
            u[tuple(sorted(len(b) for b in _blocks(q)))] += sum(_mobius(p, q) * v[p] for p in parts)
        coef[k] = dict(u)
    return coef


def randomisation_var_skew(
    z: NDArrayA, coef: dict[int, dict[tuple[int, ...], float]], s0: float
) -> tuple[NDArrayA, NDArrayA]:
    """Exact variance and skewness of Moran's I under randomisation for each column of ``z`` (observations x features)."""
    z = z - z.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = z / np.sqrt((z * z).mean(0))  # sum z^2 = n, so I = z' W z / s0
    p = {s: (z**s).sum(0) for s in range(1, 7)}
    m1, m2, m3 = (
        sum(c * np.prod([p[s] for s in lam], axis=0) for lam, c in coef[k].items()) / s0**k for k in (1, 2, 3)
    )
    var = m2 - m1**2
    with np.errstate(divide="ignore", invalid="ignore"):
        skew = (m3 - 3 * m1 * m2 + 2 * m1**3) / var**1.5
    return var, skew


def pearson3_pval(score: NDArrayA, expected: float, var: NDArrayA, skew: NDArrayA, two_tailed: bool) -> NDArrayA:
    """Tail probability of ``score`` under a Pearson type III (gamma) law with the given mean, variance and skewness.

    One-tailed p-values take the tail on the side of ``score``, as ``pval_norm`` does. Skewness below 0.01 in absolute
    value falls back to the normal tail.
    """
    z = (score - expected) / np.sqrt(var)
    sign = np.where(skew < 0, -1.0, 1.0)
    shape = 4.0 / np.maximum(np.abs(skew), 0.01) ** 2
    x = sign * z * np.sqrt(shape) + shape
    same, other = (
        stats.gamma.sf(x, shape),
        stats.gamma.cdf(x, shape),
    )  # tails in the direction of the skew and against it
    upper = np.where(sign > 0, same, other)
    lower = np.where(sign > 0, other, same)
    normal = np.abs(skew) < 0.01
    upper[normal], lower[normal] = stats.norm.sf(z[normal]), stats.norm.cdf(z[normal])
    p = np.minimum(upper, lower)
    return np.minimum(2 * p, 1.0) if two_tailed else p
