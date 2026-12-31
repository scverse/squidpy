"""Functions for point patterns spatial statistics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numba.types as nt
import numpy as np
import pandas as pd
from anndata import AnnData
from scanpy import logging as logg
from scanpy.metrics import gearys_c, morans_i
from scipy import stats
from scipy.sparse import csr_matrix, issparse, spmatrix
from scipy.spatial import cKDTree
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize
from spatialdata import SpatialData
from statsmodels.stats.multitest import multipletests

from squidpy._compat import old_positionals
from squidpy._constants._pkg_constants import Key
from squidpy._docs import d, inject_docs
from squidpy._utils import (
    NDArrayA,
    RNGLike,
    SeedLike,
    Signal,
    SigQueue,
    deprecated_params,
    deprecated_randomness_param,
    get_n_numba_threads,
    get_n_processes,
    parallelize,
    thread_map,
)
from squidpy._validators import assert_key_in_adata, assert_positive, normalize_choice
from squidpy.gr._utils import (
    _assert_categorical_obs,
    _assert_connectivity_key,
    _assert_spatial_basis,
    _save_data,
    extract_adata_if_sdata,
)

__all__ = ["spatial_autocorr", "co_occurrence"]


it = nt.int32
ft = nt.float32
tt = nt.UniTuple
ip = np.int32
fp = np.float32
bl = nt.boolean


@d.dedent
@inject_docs(key=Key.obsp.spatial_conn())
@old_positionals(
    "connectivity_key",
    "genes",
    "mode",
    "transformation",
    "n_perms",
    "two_tailed",
    "corr_method",
    "attr",
    "layer",
    "seed",
    "use_raw",
    "copy",
    "n_jobs",
    "backend",
    "show_progress_bar",
)
@deprecated_randomness_param
def spatial_autocorr(
    adata: AnnData | SpatialData,
    *,
    connectivity_key: str = Key.obsp.spatial_conn(),
    genes: str | int | Sequence[str] | Sequence[int] | None = None,
    mode: Literal["moran", "geary"] = "moran",
    transformation: bool = True,
    n_perms: int | None = None,
    two_tailed: bool = False,
    corr_method: str | None = "fdr_bh",
    attr: Literal["obs", "X", "obsm"] = "X",
    layer: str | None = None,
    rng: SeedLike | RNGLike | None = None,
    use_raw: bool = False,
    copy: bool = False,
    n_jobs: int | None = None,
    backend: str = "loky",
    show_progress_bar: bool = True,
    table_key: str | None = None,
    geary_randomization: bool = False,
) -> pd.DataFrame | None:
    """
    Calculate Global Autocorrelation Statistic (Moran’s I  or Geary's C).

    See :cite:`pysal` for reference.

    .. versionchanged:: 1.8.2
        The analytic (normality-assumption) variance for Geary's C was corrected; previously the
        Moran's I variance was reused for ``mode = 'geary'``. As a result, ``'var_norm'`` and
        ``'pval_norm'`` for Geary's C differ from earlier versions. Permutation-based p-values
        (``'pval_sim'``, ``'pval_z_sim'``) are unaffected.
        See `#1183 <https://github.com/scverse/squidpy/issues/1183>`_.

    %(seed_versionchanged)s

    %(rng_versionchanged)s

    Parameters
    ----------
    %(adata)s
    %(table_key)s
    %(conn_key)s
    genes
        Depending on the ``attr``:

            - if ``attr = 'X'``, it corresponds to genes stored in :attr:`anndata.AnnData.var_names`.
              If `None`, it's computed :attr:`anndata.AnnData.var` ``['highly_variable']``,
              if present. Otherwise, it's computed for all genes.
            - if ``attr = 'obs'``, it corresponds to a list of columns in :attr:`anndata.AnnData.obs`.
              If `None`, use all numerical columns.
            - if ``attr = 'obsm'``, it corresponds to indices in :attr:`anndata.AnnData.obsm` ``['{{layer}}']``.
              If `None`, all indices are used.

    mode
        Mode of score calculation:

            - `'moran'` - `Moran's I autocorrelation <https://en.wikipedia.org/wiki/Moran%27s_I>`_.
            - `'geary'` - `Geary's C autocorrelation <https://en.wikipedia.org/wiki/Geary%27s_C>`_.

    transformation
        If `True`, weights in :attr:`anndata.AnnData.obsp` ``['{key}']`` are row-normalized,
        advised for analytic p-value calculation.
    %(n_perms)s
        If ``None``, no simulations are run.
    geary_randomization
        For ``mode="geary"``, also compute ``var_rand``, the exact variance over all assignments
        of each feature to the fixed graph, and ``pval_rand``, a normal approximation using
        that variance. Unlike ``pval_norm``, this accounts for feature kurtosis. The default
        alternative is positive spatial autocorrelation (small C); use ``two_tailed=True``
        for either direction. The graph is converted to float64 before normalization.
        Requires at least four observations, a zero diagonal and
        finite nonnegative weights with a positive sum. Untestable features get NaN
        p-values. Normal tails may be inaccurate for small samples or very sparse features.
    two_tailed
        If `True`, p-values are two-tailed, otherwise they are one-tailed.
    %(corr_method)s
    use_raw
        Whether to access :attr:`anndata.AnnData.raw`. Only used when ``attr = 'X'``.
    layer
        Depending on ``attr``:
        Layer in :attr:`anndata.AnnData.layers` to use. If `None`, use :attr:`anndata.AnnData.X`.
    attr
        Which attribute of :class:`~anndata.AnnData` to access. See ``genes`` parameter for more information.
    %(rng)s
    %(copy)s
    %(parallelize)s

    Returns
    -------
    If ``copy = True``, returns a :class:`pandas.DataFrame` with the following keys:

        - `'I' or 'C'` - Moran's I or Geary's C statistic.
        - `'pval_norm'` - p-value under normality assumption.
        - `'var_norm'` - variance of `'score'` under normality assumption.
        - `'{{p_val}}_{{corr_method}}'` - the corrected p-values if ``corr_method != None`` .

    If ``geary_randomization=True``, also returns:

        - ``var_rand`` - variance of Geary's C under random reassignment to the graph.
        - ``pval_rand`` - normal approximation using that variance, NaN for zero variance.

    If ``n_perms != None``, additionally returns the following columns:

        - `'pval_z_sim'` - p-value based on standard normal approximation from permutations.
        - `'pval_sim'` - p-value based on permutations.
        - `'var_sim'` - variance of `'score'` from permutations.

    Otherwise, modifies the ``adata`` with the following key:

        - :attr:`anndata.AnnData.uns` ``['moranI']`` - the above mentioned dataframe, if ``mode = 'moran'``.
        - :attr:`anndata.AnnData.uns` ``['gearyC']`` - the above mentioned dataframe, if ``mode = 'geary'``.
    """
    adata = extract_adata_if_sdata(adata, table_key=table_key)
    _assert_connectivity_key(adata, key=connectivity_key)

    def extract_X(adata: AnnData, genes: str | Sequence[str] | None) -> tuple[NDArrayA | spmatrix, Sequence[Any]]:
        if genes is None:
            if "highly_variable" in adata.var:
                genes = adata[:, adata.var["highly_variable"]].var_names.values
            else:
                genes = adata.var_names.values
        elif isinstance(genes, str):
            genes = [genes]

        if not use_raw:
            subset = adata[:, genes]
            return (subset.X if layer is None else subset.layers[layer]).T, genes
        if adata.raw is None:
            raise AttributeError("No `.raw` attribute found. Try specifying `use_raw=False`.")
        genes = list(set(genes) & set(adata.raw.var_names))
        return adata.raw[:, genes].X.T, genes

    def extract_obs(adata: AnnData, cols: str | Sequence[str] | None) -> tuple[NDArrayA | spmatrix, Sequence[Any]]:
        if cols is None:
            df = adata.obs.select_dtypes(include=np.number)
            return df.T.to_numpy(), df.columns
        if isinstance(cols, str):
            cols = [cols]
        return adata.obs[cols].T.to_numpy(), cols

    def extract_obsm(adata: AnnData, ixs: int | Sequence[int] | None) -> tuple[NDArrayA | spmatrix, Sequence[Any]]:
        assert_key_in_adata(adata, layer, attr="obsm")
        if ixs is None:
            ixs = list(np.arange(adata.obsm[layer].shape[1]))
        ixs = list(np.ravel([ixs]))

        return adata.obsm[layer][:, ixs].T, ixs

    attr = normalize_choice(attr, ("obs", "X", "obsm"), name="attr")
    if attr == "X":
        vals, index = extract_X(adata, genes)  # type: ignore
    elif attr == "obs":
        vals, index = extract_obs(adata, genes)  # type: ignore
    else:
        vals, index = extract_obsm(adata, genes)  # type: ignore

    mode = normalize_choice(mode, ("moran", "geary"), name="mode")
    params = {"mode": mode, "transformation": transformation, "two_tailed": two_tailed}

    if mode == "moran":
        params["func"] = morans_i
        params["stat"] = "I"
        params["expected"] = -1.0 / (adata.shape[0] - 1)  # expected score
        params["ascending"] = False
    elif mode == "geary":
        params["func"] = gearys_c
        params["stat"] = "C"
        params["expected"] = 1.0
        params["ascending"] = True
    else:
        raise NotImplementedError(f"Mode `{mode}` is not yet implemented.")

    g = adata.obsp[connectivity_key].copy()
    if geary_randomization:
        if mode != "geary":
            raise ValueError("geary_randomization requires mode='geary'.")
        if g.shape[0] < 4:
            raise ValueError("Geary randomization requires at least 4 observations.")
        g = csr_matrix(g, dtype=np.float64)
        if np.any(g.diagonal() != 0):
            raise ValueError("Geary randomization requires a zero diagonal.")
        if not np.isfinite(g.data).all() or np.any(g.data < 0) or not np.any(g.data > 0):
            raise ValueError("Expected finite, nonnegative weights with a positive sum.")
    if transformation:  # row-normalize
        normalize(g, norm="l1", axis=1, copy=False)

    score = params["func"](g, vals)  # type: ignore

    n_jobs = get_n_processes(n_jobs)
    start = logg.info(f"Calculating {mode}'s statistic for `{n_perms}` permutations using `{n_jobs}` core(s)")
    if n_perms is not None:
        assert_positive(n_perms, name="n_perms")
        perms = list(np.arange(n_perms))
        rngs = np.random.default_rng(rng).spawn(n_perms)

        score_perms = parallelize(
            _score_helper,
            collection=perms,
            extractor=np.concatenate,
            n_jobs=n_jobs,
            backend=backend,
            show_progress_bar=show_progress_bar,
        )(mode=mode, g=g, vals=vals, rngs=rngs)
    else:
        score_perms = None

    with np.errstate(divide="ignore"):
        pval_results = _p_value_calc(score, score_perms, g, params)

    data_dict: dict[str, Any] = {str(params["stat"]): score, **pval_results}
    df = pd.DataFrame(data_dict, index=index)

    if corr_method is not None:
        for pv in filter(lambda x: "pval" in x, df.columns):
            _, pvals_adj, _, _ = multipletests(df[pv].values, alpha=0.05, method=corr_method)
            df[f"{pv}_{corr_method}"] = pvals_adj

    if geary_randomization:
        var_rand = _geary_randomization_variance(vals, _g_moments(g))
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (score - 1.0) / np.sqrt(np.where(var_rand > 0, var_rand, np.nan))
        p_rand = 2 * stats.norm.sf(np.abs(z)) if two_tailed else stats.norm.cdf(z)
        df["var_rand"] = var_rand
        df["pval_rand"] = p_rand
        if corr_method is not None:
            # A feature may have zero permutation variance even if it is nonconstant.
            valid = np.isfinite(p_rand)
            adjusted = np.full(len(df), np.nan)
            if valid.any():
                adjusted[valid] = multipletests(p_rand[valid], alpha=0.05, method=corr_method)[1]
            df[f"pval_rand_{corr_method}"] = adjusted

    df.sort_values(by=params["stat"], ascending=params["ascending"], inplace=True)

    if copy:
        logg.info("Finish", time=start)
        return df

    mode_str = str(params["mode"])
    stat_str = str(params["stat"])
    _save_data(adata, attr="uns", key=mode_str + stat_str, data=df, time=start)


def _score_helper(
    perms: Sequence[int],
    mode: Literal["moran", "geary"],
    g: spmatrix,
    vals: NDArrayA,
    rngs: Sequence[np.random.Generator],
    *,
    queue: SigQueue | None = None,
) -> pd.DataFrame:
    score_perms = np.empty((len(perms), vals.shape[0]))
    func = morans_i if mode == "moran" else gearys_c

    for i, p in enumerate(perms):
        rng = rngs[p]
        idx_shuffle = rng.permutation(g.shape[0])
        score_perms[i, :] = func(g[idx_shuffle, :], vals)

        if queue is not None:
            queue.put(Signal.UPDATE)

    if queue is not None:
        queue.put(Signal.FINISH)

    return score_perms


def _occur_count(spatial: NDArrayA, thresholds: NDArrayA, labs: NDArrayA, k: int, n_jobs: int) -> NDArrayA:
    """Count ordered pairs ``i != j`` with ``|x_i - x_j| <= thresholds[r]``, per label pair and threshold.

    One KD-tree per label and dual-tree counting (:meth:`scipy.spatial.cKDTree.count_neighbors`):
    memory stays linear in the number of points, and groups of points entirely within, or entirely
    beyond, a radius are counted at once instead of pair by pair. Tree builds and label pairs run in
    ``n_jobs`` threads (both release the GIL).
    """
    trees = thread_map(lambda c: cKDTree(spatial[labs == c]), range(k), n_jobs=n_jobs)
    pairs = [(a, b) for a in range(k) for b in range(a, k)]  # counts are symmetric in the label pair

    def count(pair: tuple[int, int]) -> NDArrayA:
        a, b = pair
        c = trees[a].count_neighbors(trees[b], thresholds, cumulative=True)
        return c - trees[a].n if a == b else c  # each point is at distance 0 from itself

    counts = np.zeros((k, k, len(thresholds)), dtype=np.int64)
    for (a, b), c in zip(pairs, thread_map(count, pairs, n_jobs=n_jobs), strict=True):
        counts[a, b] = counts[b, a] = c
    return counts


def _occur_prob(counts: NDArrayA) -> NDArrayA:
    """``occ[i, c, r] = P(i | c, r) / P(i | r)``; 0 where a label has no pairs at ``r``."""
    row_sums = counts.sum(axis=0)
    probs = row_sums / row_sums.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        occ = counts.transpose(1, 0, 2) / row_sums[None] / probs[:, None]
    return np.nan_to_num(occ, nan=0.0, posinf=0.0)


@d.dedent
@old_positionals("cluster_key", "spatial_key", "interval", "copy")
@deprecated_params({"n_splits": "1.10.0", "backend": "1.10.0", "show_progress_bar": "1.10.0"})
def co_occurrence(
    adata: AnnData | SpatialData,
    *,
    cluster_key: str,
    spatial_key: str = Key.obsm.spatial,
    interval: int | NDArrayA = 50,
    copy: bool = False,
    table_key: str | None = None,
    n_jobs: int | None = None,
) -> tuple[NDArrayA, NDArrayA] | None:
    """
    Compute co-occurrence probability of clusters.

    Parameters
    ----------
    %(adata)s
    %(table_key)s
    %(cluster_key)s
    %(spatial_key)s
    interval
        Distances interval at which co-occurrence is computed. If :class:`int`, uniformly spaced interval
        of the given size will be used.
    %(copy)s
    %(n_jobs_threads)s

    Returns
    -------
    If ``copy = True``, returns the co-occurrence probability and the distance thresholds intervals.

    Otherwise, modifies the ``adata`` with the following keys:

        - :attr:`anndata.AnnData.uns` ``['{cluster_key}_co_occurrence']['occ']`` - the co-occurrence probabilities
          across interval thresholds.
        - :attr:`anndata.AnnData.uns` ``['{cluster_key}_co_occurrence']['interval']`` - the distance thresholds
          computed at ``interval``.
    """
    adata = extract_adata_if_sdata(adata, table_key=table_key)
    _assert_categorical_obs(adata, key=cluster_key)
    _assert_spatial_basis(adata, key=spatial_key)

    spatial = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
    original_clust = adata.obs[cluster_key]
    labs = original_clust.cat.codes.to_numpy().astype(ip)
    if (labs < 0).any():
        raise ValueError(f"`adata.obs[{cluster_key!r}]` contains missing values.")

    # create intervals thresholds
    if isinstance(interval, int):
        thresh_min, thresh_max = _find_min_max(spatial)
        interval = np.linspace(thresh_min, thresh_max, num=interval, dtype=np.float64)
    else:
        interval = np.array(sorted(interval), dtype=np.float64, copy=True)
    if len(interval) <= 1:
        raise ValueError(f"Expected interval to be of length `>= 2`, found `{len(interval)}`.")

    n_jobs = get_n_numba_threads(n_jobs)
    start = logg.info(
        f"Calculating co-occurrence probabilities for `{len(interval)}` intervals using `{n_jobs}` thread(s)"
    )
    k = len(original_clust.cat.categories)
    out = _occur_prob(_occur_count(spatial[:, :2], interval[1:], labs, k, n_jobs))

    if copy:
        logg.info("Finish", time=start)
        return out, interval

    _save_data(
        adata, attr="uns", key=Key.uns.co_occurrence(cluster_key), data={"occ": out, "interval": interval}, time=start
    )


def _find_min_max(spatial: NDArrayA) -> tuple[float, float]:
    coord_sum = np.sum(spatial, axis=1)
    min_idx, min_idx2 = np.argpartition(coord_sum, 2)[:2]
    max_idx = np.argmax(coord_sum)
    # fmt: off
    thres_max = pairwise_distances(spatial[min_idx, :].reshape(1, -1), spatial[max_idx, :].reshape(1, -1))[0, 0] / 2.0
    thres_min = pairwise_distances(spatial[min_idx, :].reshape(1, -1), spatial[min_idx2, :].reshape(1, -1))[0, 0]
    # fmt: on

    return thres_min.astype(fp), thres_max.astype(fp)


def _p_value_calc(
    score: NDArrayA,
    sims: NDArrayA | None,
    weights: spmatrix | NDArrayA,
    params: dict[str, Any],
) -> dict[str, Any]:
    """
    Handle p-value calculation for spatial autocorrelation function.

    Parameters
    ----------
    score
        (n_features,).
    sims
        (n_simulations, n_features).
    params
        Object to store relevant function parameters.

    Returns
    -------
    pval_norm
        p-value under normality assumption
    pval_sim
        p-values based on permutations
    pval_z_sim
        p-values based on standard normal approximation from permutations
    """
    p_norm, var_norm = _analytic_pval(score, weights, params)
    results = {"pval_norm": p_norm, "var_norm": var_norm}

    if sims is None:
        return results

    n_perms = sims.shape[0]
    large_perm = (sims >= score).sum(axis=0)
    # subtract total perm for negative values
    large_perm[(n_perms - large_perm) < large_perm] = n_perms - large_perm[(n_perms - large_perm) < large_perm]
    # get p-value based on permutation
    p_sim: NDArrayA = (large_perm + 1) / (n_perms + 1)

    # get p-value based on standard normal approximation from permutations
    e_score_sim = sims.sum(axis=0) / n_perms
    se_score_sim = sims.std(axis=0)
    z_sim = (score - e_score_sim) / se_score_sim
    p_z_sim = np.empty(z_sim.shape)

    p_z_sim[z_sim > 0] = 1 - stats.norm.cdf(z_sim[z_sim > 0])
    p_z_sim[z_sim <= 0] = stats.norm.cdf(z_sim[z_sim <= 0])

    var_sim = np.var(sims, axis=0)

    results["pval_z_sim"] = p_z_sim
    results["pval_sim"] = p_sim
    results["var_sim"] = var_sim

    return results


def _geary_randomization_variance(vals: NDArrayA | spmatrix, moments: tuple[float, float, float]) -> NDArrayA:
    """Exact permutation variance of Geary's C for each feature (Cliff & Ord, 1981).

    See https://github.com/pysal/esda/blob/main/esda/geary.py (VC_rand).
    Compute centered moments one row at a time, counting implicit zeros
    without materializing the full dense feature-by-observation matrix.
    """
    n_features, n = vals.shape
    rows = None
    if issparse(vals):
        rows = csr_matrix(vals)
        if not rows.has_canonical_format:
            rows = rows.copy()
            rows.sum_duplicates()

    k = np.full(n_features, np.nan)
    for i in range(n_features):
        if rows is None:
            x = np.asarray(vals[i], dtype=np.float64).ravel()
        else:
            x = rows.data[rows.indptr[i] : rows.indptr[i + 1]].astype(np.float64, copy=False)
        zeros = n - x.size
        if not x.size or (not zeros and np.all(x == x[0])):
            continue
        mu = x.sum() / n
        d2 = np.square(x - mu)
        ss = d2.sum() + zeros * mu**2
        if ss > 0:
            k[i] = n * (np.square(d2).sum() + zeros * mu**4) / ss**2

    s0, s1, s2 = moments
    a = (n - 1) * s1 * (n**2 - 3 * n + 3 - (n - 1) * k)
    b = (n - 1) * s2 * (n**2 + 3 * n - 6 - (n**2 - n + 2) * k) / 4
    c = s0**2 * (n**2 - 3 - (n - 1) ** 2 * k)
    numerator = a - b + c
    # A degenerate permutation distribution may leave a small roundoff residual.
    tol = 64 * np.finfo(float).eps * (np.abs(a) + np.abs(b) + np.abs(c))
    numerator[np.abs(numerator) <= tol] = 0.0
    return numerator / (n * (n - 2) * (n - 3) * s0**2)


def _analytic_pval(score: NDArrayA, g: spmatrix | NDArrayA, params: dict[str, Any]) -> tuple[NDArrayA, float]:
    """
    Analytic p-value computation.

    See `Moran's I <https://pysal.org/esda/_modules/esda/moran.html#Moran>`_ and
    `Geary's C <https://pysal.org/esda/_modules/esda/geary.html#Geary>`_ implementation.
    """
    s0, s1, s2 = _g_moments(g)
    n = g.shape[0]
    s02 = s0 * s0

    match params["mode"]:
        case "geary":
            # Geary's C and Moran's I have different sampling variances under the
            # normality assumption (Cliff & Ord 1981). Use the Geary's C variance
            # (matching pysal/esda ``Geary``); reusing Moran's variance here gives a
            # miscalibrated analytic p-value (see #1183).
            Vscore_norm = ((2 * s1 + s2) * (n - 1) - 4 * s02) / (2 * (n + 1) * s02)
        case "moran":
            # Moran's I normality variance (Cliff & Ord 1981; pysal/esda ``Moran``).
            n2 = n * n
            v_num = n2 * s1 - n * s2 + 3 * s02
            v_den = (n - 1) * (n + 1) * s02
            Vscore_norm = v_num / v_den - (1.0 / (n - 1)) ** 2
        case mode:
            raise AssertionError(f"Unexpected mode `{mode}`.")

    seScore_norm = Vscore_norm ** (1 / 2.0)

    z_norm = (score - params["expected"]) / seScore_norm
    p_norm = np.empty(score.shape)
    p_norm[z_norm > 0] = 1 - stats.norm.cdf(z_norm[z_norm > 0])
    p_norm[z_norm <= 0] = stats.norm.cdf(z_norm[z_norm <= 0])

    if params["two_tailed"]:
        p_norm *= 2.0

    return p_norm, Vscore_norm


def _g_moments(w: spmatrix | NDArrayA) -> tuple[float, float, float]:
    """
    Compute moments of adjacency matrix for analytic p-value calculation.

    See `pysal <https://pysal.org/libpysal/_modules/libpysal/weights/weights.html#W>`_ implementation.
    """
    # s0
    s0 = w.sum()

    # s1
    t = w.transpose() + w
    t2 = t.multiply(t) if isinstance(t, spmatrix) else t * t
    s1 = t2.sum() / 2.0

    # s2
    s2array: NDArrayA = np.array(w.sum(1) + w.sum(0).transpose()) ** 2
    s2 = s2array.sum()

    return s0, s1, s2
