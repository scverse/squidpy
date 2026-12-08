"""Functions for point patterns spatial statistics."""

from __future__ import annotations

import threading
import warnings
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from typing import Any, Literal

import numba.types as nt
import numpy as np
import pandas as pd
from anndata import AnnData
from fast_array_utils import graph
from numba import njit, prange
from scanpy import logging as logg
from scipy import stats
from scipy.sparse import spmatrix
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize
from spatialdata import SpatialData
from statsmodels.stats.multitest import multipletests

from squidpy._compat import SKIP_OWN_FRAMES, old_positionals
from squidpy._constants._pkg_constants import Key
from squidpy._docs import d, inject_docs
from squidpy._utils import (
    NDArrayA,
    RNGLike,
    SeedLike,
    deprecated_params,
    deprecated_randomness_param,
    get_n_numba_threads,
    numba_threads,
    progress_bar,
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


# TODO: turn the ``fast_array_utils.graph`` literals in the docstring into :func: links once it is released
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
@deprecated_params({"backend": "1.10.0"})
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
    working_memory: int | str | None = None,
    show_progress_bar: bool = True,
    table_key: str | None = None,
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

    .. versionchanged:: 1.9.0
        The statistics come from ``fast_array_utils.graph.morans_i`` and ``fast_array_utils.graph.gearys_c``.
        This changes the results as follows.

        - Permutations move the values over the fixed graph (``P W P^T``), the randomization null of :cite:`pysal`.
          Before, only the rows of the graph were shuffled. With this null and its random stream, ``'var_sim'``,
          ``'pval_sim'`` and ``'pval_z_sim'`` differ from earlier versions. ``'I'``, ``'C'``,
          ``'var_norm'`` and ``'pval_norm'`` don't use the permutations, so the null doesn't change them.
        - ``'pval_sim'`` counts the permutations that tie with the observed score in both tails.
        - With ``two_tailed = True``, ``'pval_sim'`` and ``'pval_z_sim'`` are doubled too (at most 1).
          Before, only ``'pval_norm'`` was.
        - Upper-tail p-values are computed with the survival function, so they no longer round to 0
          from a z-score of about 8.3. ``'pval_z_sim'`` is NaN where ``'var_sim'`` is 0.
        - Features that are constant or contain NaN get NaN p-values with a warning. The correction of
          the p-values leaves them out, so the corrected p-values of the other features can change.
        - Integer and boolean graphs are row-normalized with ``transformation = True``, and their
          ``'var_norm'`` is computed in float64.
        - CSC and dense graphs are accepted. Before, they raised an error.
        - ``n_jobs`` is a number of numba threads, and `None` uses all ``NUMBA_NUM_THREADS`` threads
          instead of one process. ``backend`` has no effect.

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
        If `None`, only p-values under normality assumption are computed.
    two_tailed
        If `True`, the p-values ``'pval_norm'``, ``'pval_sim'`` and ``'pval_z_sim'`` are two-tailed
        (twice the one-tailed p-value, at most 1), otherwise they are one-tailed.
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
    %(n_jobs_threads)s
        Called from a thread other than the main thread, such as a thread pool or the threaded scheduler
        of dask, the computation runs on that thread alone.
    working_memory
        Memory for the buffers that a larger budget makes faster, as an int (bytes) or a str such as ``"2GiB"``.
        Half of it holds a block of features and the rest a batch of permutations.
        With `None`, the blocks hold up to 384 MiB and the batches 128 permutations, which takes about 1 KiB
        per cell. For example, Moran's I of 100 genes on 8.7M cells with 100 permutations peaks at about
        10 GiB with `None` and at 4.5 GiB with ``"1GiB"``. For large data, pass a budget such as ``"2GiB"``.
        The results don't depend on it. See ``fast_array_utils.graph.morans_i`` for details.
    show_progress_bar
        Whether to show a progress bar over the permutations. It advances once per batch of up to 128
        permutations, so with ``n_perms = 100`` it jumps from 0 to 100 in one step.

    Returns
    -------
    If ``copy = True``, returns a :class:`pandas.DataFrame` with the following keys:

        - `'I' or 'C'` - Moran's I or Geary's C statistic.
        - `'pval_norm'` - p-value under normality assumption.
        - `'var_norm'` - variance of `'score'` under normality assumption.
        - `'{{p_val}}_{{corr_method}}'` - the corrected p-values if ``corr_method != None`` .

    If ``n_perms != None``, additionally returns the following columns:

        - `'pval_z_sim'` - p-value based on standard normal approximation from permutations.
        - `'pval_sim'` - p-value based on permutations.
        - `'var_sim'` - variance of `'score'` from permutations.

    Features that are constant or contain NaN get NaN statistics and p-values, with a warning,
    and the correction of the p-values leaves them out.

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
            return subset.X if layer is None else subset.layers[layer], genes
        if adata.raw is None:
            raise AttributeError("No `.raw` attribute found. Try specifying `use_raw=False`.")
        genes = list(set(genes) & set(adata.raw.var_names))
        return adata.raw[:, genes].X, genes

    def extract_obs(adata: AnnData, cols: str | Sequence[str] | None) -> tuple[NDArrayA | spmatrix, Sequence[Any]]:
        if cols is None:
            df = adata.obs.select_dtypes(include=np.number)
            return df.to_numpy(), df.columns
        if isinstance(cols, str):
            cols = [cols]
        return adata.obs[cols].to_numpy(), cols

    def extract_obsm(adata: AnnData, ixs: int | Sequence[int] | None) -> tuple[NDArrayA | spmatrix, Sequence[Any]]:
        assert_key_in_adata(adata, layer, attr="obsm")
        if ixs is None:
            ixs = list(np.arange(adata.obsm[layer].shape[1]))
        ixs = list(np.ravel([ixs]))

        return adata.obsm[layer][:, ixs], ixs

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
        params["func"] = graph.morans_i
        params["stat"] = "I"
        params["expected"] = -1.0 / (adata.shape[0] - 1)  # expected score
        params["ascending"] = False
    elif mode == "geary":
        params["func"] = graph.gearys_c
        params["stat"] = "C"
        params["expected"] = 1.0
        params["ascending"] = True
    else:
        raise NotImplementedError(f"Mode `{mode}` is not yet implemented.")

    g = adata.obsp[connectivity_key]
    if not np.issubdtype(g.dtype, np.floating):  # in an int or bool graph, `_g_moments` overflows or ORs
        g = g.astype(np.float64)
    if transformation:  # row-normalize, into a copy (in place, `normalize` would skip a CSC graph)
        g = normalize(g, norm="l1", axis=1)

    n_jobs = get_n_numba_threads(n_jobs)
    # fast-array-utils runs serially off the main thread, where the caller is assumed to parallelize
    on_main = threading.current_thread() is threading.main_thread()
    threads = f"`{n_jobs}` thread(s)" if on_main else "1 thread (called from a non-main thread)"
    start = logg.info(f"Calculating {mode}'s statistic for `{n_perms}` permutations using {threads}")
    if n_perms is not None:
        assert_positive(n_perms, name="n_perms")
    with numba_threads(n_jobs), _perm_progress(n_perms, show=show_progress_bar) as progress:
        res = params["func"](  # type: ignore
            g, vals, n_perms=n_perms or 0, rng=rng, working_memory=working_memory, progress=progress
        )
    score = res.statistic
    if n_undefined := int(np.isnan(score).sum()):
        warnings.warn(
            f"{n_undefined} variables were constant or contain NaN, will return nan for these.",
            UserWarning,
            skip_file_prefixes=SKIP_OWN_FRAMES,
        )

    # a constant feature has a NaN score; one whose permutations all score alike has `var_sim == 0`
    with np.errstate(divide="ignore", invalid="ignore"):
        pval_results = _p_value_calc(score, res.perm, g, params)

    data_dict: dict[str, Any] = {str(params["stat"]): score, **pval_results}
    df = pd.DataFrame(data_dict, index=index)

    if corr_method is not None:
        for pv in filter(lambda x: "pval" in x, df.columns):
            pvals = df[pv].to_numpy(dtype=np.float64)
            # correct the defined p-values among themselves: `multipletests` would spread a NaN over all
            defined = np.isfinite(pvals)
            adj = np.full(pvals.shape, np.nan)
            if defined.any():
                _, adj[defined], _, _ = multipletests(pvals[defined], alpha=0.05, method=corr_method)
            df[f"{pv}_{corr_method}"] = adj

    df.sort_values(by=params["stat"], ascending=params["ascending"], inplace=True)

    if copy:
        logg.info("Finish", time=start)
        return df

    mode_str = str(params["mode"])
    stat_str = str(params["stat"])
    _save_data(adata, attr="uns", key=mode_str + stat_str, data=df, time=start)


@contextmanager
def _perm_progress(n_perms: int | None, *, show: bool) -> Generator[Callable[[int], object] | None]:
    """A bar over the permutations and the ``progress`` callback that advances it, or `None` without a bar.

    ``fast_array_utils.graph`` calls it with the number of permutations done so far.
    """
    if not show or not n_perms:
        yield None
        return
    with progress_bar(total=n_perms, unit="permutation") as pbar:
        yield lambda n_done: pbar.update(n_done - pbar.n)


@njit(parallel=True, fastmath=True, cache=True)
def _occur_count(  # noqa: PLR0917, numba requires positional arguments
    spatial_x: NDArrayA, spatial_y: NDArrayA, thresholds: NDArrayA, label_idx: NDArrayA, n: int, k: int, l_val: int
) -> NDArrayA:
    # Allocate a 2D array to store a flat local result per point.
    k2 = k * k
    local_results = np.zeros((n, l_val * k2), dtype=np.int32)

    for i in prange(n):
        for j in range(n):
            if i == j:
                continue
            dx = spatial_x[i] - spatial_x[j]
            dy = spatial_y[i] - spatial_y[j]
            d2 = dx * dx + dy * dy

            pair = label_idx[i] * k + label_idx[j]  # fixed in r-loop
            base = pair * l_val  # first cell for that pair

            for r in range(l_val):
                if d2 <= thresholds[r]:
                    local_results[i][base + r] += 1

    # reduction and reshape stay the same
    result_flat = local_results.sum(axis=0)
    result: NDArrayA = result_flat.reshape(k, k, l_val)

    return result


@njit(parallel=True, fastmath=True, cache=True)
def _co_occurrence_helper(v_x: NDArrayA, v_y: NDArrayA, v_radium: NDArrayA, labs: NDArrayA) -> NDArrayA:
    """
    Fast co-occurrence probability computation using the new numba-accelerated counting.

    Parameters
    ----------
    v_x : np.ndarray, float64
         x-coordinates.
    v_y : np.ndarray, float64
         y-coordinates.
    v_radium : np.ndarray, float64
         Distance thresholds (in ascending order).
    labs : np.ndarray
         Cluster labels (as integers).

    Returns
    -------
    occ_prob : np.ndarray
         A 3D array of shape (k, k, len(v_radium)-1) containing the co-occurrence probabilities.
    labs_unique : np.ndarray
         Array of unique labels.
    """
    n = len(v_x)
    labs_unique = np.unique(labs)
    k = len(labs_unique)
    # l_val is the number of bins; here we assume the thresholds come from v_radium[1:].
    l_val = len(v_radium) - 1
    # Compute squared thresholds from the interval (skip the first value)
    thresholds = (v_radium[1:]) ** 2

    # Compute co-occurence counts.
    counts = _occur_count(v_x, v_y, thresholds, labs, n, k, l_val)

    occ_prob = np.zeros((k, k, l_val), dtype=np.float64)
    row_sums = counts.sum(axis=0)
    totals = row_sums.sum(axis=0)

    for r in prange(l_val):
        probs = row_sums[:, r] / totals[r]
        for c in range(k):
            for i in range(k):
                if probs[i] != 0.0 and row_sums[c, r] != 0.0:
                    occ_prob[i, c, r] = (counts[c, i, r] / row_sums[c, r]) / probs[i]

    return occ_prob


@d.dedent
@old_positionals("cluster_key", "spatial_key", "interval", "copy")
@deprecated_params({"n_splits": "1.10.0", "n_jobs": "1.10.0", "backend": "1.10.0", "show_progress_bar": "1.10.0"})
def co_occurrence(
    adata: AnnData | SpatialData,
    *,
    cluster_key: str,
    spatial_key: str = Key.obsm.spatial,
    interval: int | NDArrayA = 50,
    copy: bool = False,
    table_key: str | None = None,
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

    spatial = adata.obsm[spatial_key].astype(fp)
    original_clust = adata.obs[cluster_key]
    labs = original_clust.cat.codes.to_numpy().astype(ip)  # same mapping, without a per-cell loop
    if (labs < 0).any():
        # code -1 would index out of bounds in the kernel (the old per-cell dict raised KeyError)
        raise ValueError(f"`adata.obs[{cluster_key!r}]` contains missing values.")

    # create intervals thresholds
    if isinstance(interval, int):
        thresh_min, thresh_max = _find_min_max(spatial)
        interval = np.linspace(thresh_min, thresh_max, num=interval, dtype=fp)
    else:
        interval = np.array(sorted(interval), dtype=fp, copy=True)
    if len(interval) <= 1:
        raise ValueError(f"Expected interval to be of length `>= 2`, found `{len(interval)}`.")

    spatial_x = spatial[:, 0]
    spatial_y = spatial[:, 1]

    # Compute co-occurrence probabilities using the fast numba routine.
    out = _co_occurrence_helper(spatial_x, spatial_y, interval, labs)
    start = logg.info(f"Calculating co-occurrence probabilities for `{len(interval)}` intervals")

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
    sims: graph.PermStats | None,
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
        Permutation null per feature, from ``fast_array_utils.graph``.
    weights
        The spatial connectivity graph, used for the analytic (normality) p-value.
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

    # the smaller tail, ties counted in both: a sparse feature tied by most permutations is not significant
    large_perm = np.minimum(sims.count_ge, sims.count_le)
    # a constant feature has no score, so no permutation p-value either
    p_sim: NDArrayA = np.where(np.isnan(score), np.nan, (large_perm + 1) / (sims.n_perms + 1))

    # get p-value based on standard normal approximation from permutations
    var_sim = sims.var
    # no z-score where every permutation scores alike
    z_sim = np.where(var_sim > 0, (score - sims.mean) / np.sqrt(var_sim), np.nan)
    p_z_sim = stats.norm.sf(np.abs(z_sim))  # the smaller tail

    if params["two_tailed"]:
        p_sim = np.minimum(2.0 * p_sim, 1.0)
        p_z_sim *= 2.0

    results["pval_z_sim"] = p_z_sim
    results["pval_sim"] = p_sim
    results["var_sim"] = var_sim

    return results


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
    # the smaller tail; `sf` keeps it above 0 far into the tail, where `1 - cdf` rounds to 0 from z = 8.3
    p_norm = stats.norm.sf(np.abs(z_norm))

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
