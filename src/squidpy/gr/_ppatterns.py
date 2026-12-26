"""Functions for point patterns spatial statistics."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any, Literal

import numba.types as nt
import numpy as np
import pandas as pd
from anndata import AnnData
from scanpy import logging as logg
from scanpy.metrics import gearys_c, morans_i
from scipy import stats
from scipy.sparse import csc_matrix, csr_matrix, spmatrix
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
from squidpy.gr._moran_moments import (
    depth_join_moments,
    feature_sums,
    graph_coefficients,
    johnson_pval,
    join_count_sf,
    join_moments,
    lib_pairs,
    moments_from_power_sums,
    run_tasks,
    triangles,
)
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
    residualize: Literal["log_total_counts", "nb_pearson"] | None = None,
    counts_layer: str | None = None,
    rng: SeedLike | RNGLike | None = None,
    use_raw: bool = False,
    copy: bool = False,
    n_jobs: int | None = None,
    backend: str = "loky",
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
        If `True`, p-values are two-tailed, otherwise they are one-tailed.
    %(corr_method)s
    use_raw
        Whether to access :attr:`anndata.AnnData.raw`. Only used when ``attr = 'X'``.
    layer
        Depending on ``attr``:
        Layer in :attr:`anndata.AnnData.layers` to use. If `None`, use :attr:`anndata.AnnData.X`.
    attr
        Which attribute of :class:`~anndata.AnnData` to access. See ``genes`` parameter for more information.
    residualize
        Remove sequencing depth before computing Moran's I. Needs ``mode = 'moran'``, ``attr = 'X'``,
        ``use_raw = False`` and no ``n_perms``.

            - `'log_total_counts'` - residuals of the values in ``layer`` (log-normalised) after regressing out log
              total counts, taken from ``counts_layer`` or :attr:`anndata.AnnData.obs` ``['total_counts']``.
            - `'nb_pearson'` (recommended) - analytic negative binomial Pearson residuals of ``counts_layer``, with mean
              ``total_counts * gene share`` and overdispersion 100, clipped at ``sqrt(n_obs)`` (Lause et al. 2021).
    counts_layer
        Layer in :attr:`anndata.AnnData.layers` with raw counts. Required for ``residualize = 'nb_pearson'``.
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

    If ``mode = 'moran'``, additionally returns the following columns:

        - `'var_rand'` - exact variance of `'I'` under randomisation.
        - `'skew_rand'` - exact skewness of `'I'` under randomisation.
        - `'kurt_rand'` - exact excess kurtosis of `'I'` under randomisation.
        - `'n_eff'` - effective number of observations, ``(sum z^2)^2 / sum z^4``; for a 0/1 feature, about the size of
          its smaller class.
        - `'n_pairs'` - expected number of neighbouring pairs among ``n_eff`` observations placed at random. It says
          how far the null distribution of `'I'` is from smooth: below 0.25 it is mostly a point mass at "no
          neighbouring pairs".
        - `'pval_rand'` - p-value without permutations, for positive autocorrelation (``P(I >= observed)``) or, with
          ``two_tailed``, for either direction. Unlike `'pval_norm'`, the one-tailed value does not switch to the lower
          tail when `'I'` is below its expectation. Where ``n_eff >= 10`` and ``n_pairs >= 0.25`` (`'test'` is
          `'moments'`) it comes from a Johnson S_U law matched to the exact randomisation mean, variance, skewness
          and kurtosis, or from a shifted lognormal where the kurtosis is too small for S_U. Against permutations this
          tail stayed within 1.5 times the nominal rate down to 1e-4. Where ``n_pairs < 10`` the kurtosis is raised
          with the tail depth (by 0.135 per decade of the p-value below about 3e-3, one- or two-tailed as requested),
          which lowered the rate at 1e-4 of these features from 1.2 to 1.6 to 0.6 to 1.35 times nominal, and the
          p-value is floored at 1e-5: such features are tied at the floor and cannot be ranked by it.
          Sparser features (`'join_count'`) are tested on whether the observations of their smaller class (nonzero or
          zero) are neighbours more often than at random, ignoring the values: the tail of the number of neighbouring
          pairs within that class (compound Poisson over lone pairs, chains and triangles). For 0/1 features `'I'`
          reduces to this join count. It is used where at most 20 such pairs are expected at random; features below the
          cut-offs with more, constant features and graphs with self-loops get NaN (`'test'` is `'none'`). Without
          ``residualize`` all observations are taken as equally likely to be nonzero. With it, each observation's
          chance follows its library size, ``1 - exp(-c * total_counts)`` scaled to the observed count; otherwise
          deep observations, which cluster, would make depth look like spatial structure.
        - `'p_min'` - lower bound on the smallest join-count p-value the feature could reach with its class size.
        - `'testable'` - whether ``p_min <= 0.05``, or `'test'` is `'moments'`. A feature that is not testable was
          observed too rarely to be called spatial on this graph at any arrangement.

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
    if residualize is not None:
        residualize = normalize_choice(residualize, ("log_total_counts", "nb_pearson"), name="residualize")
        if mode != "moran" or attr != "X" or use_raw:
            raise ValueError("`residualize` needs `mode='moran'`, `attr='X'` and `use_raw=False`.")
        if n_perms is not None:
            raise ValueError("`residualize` doesn't take `n_perms`; `pval_rand` needs no permutations.")
        lib = _library_size(adata, method=residualize, counts_layer=counts_layer, layer=layer)
    else:
        lib = None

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
    if transformation:  # row-normalize
        normalize(g, norm="l1", axis=1, copy=False)

    n_threads = get_n_numba_threads(n_jobs)
    if mode == "moran":  # one pass gives the score and everything the randomisation columns need
        counts = adata[:, index].layers[counts_layer] if residualize == "nb_pearson" else None
        sums = _moran_sums(g, vals, counts=counts, lib=lib, residualize=residualize, n_threads=n_threads)
        with np.errstate(divide="ignore", invalid="ignore"):
            score = adata.n_obs / g.sum() * sums[:, 0] / sums[:, 2]
    else:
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
    if mode == "moran":
        pval_results |= _randomisation_columns(
            g, sums, score, expected=params["expected"], two_tailed=two_tailed, lib=lib, n_threads=n_threads
        )

    data_dict: dict[str, Any] = {str(params["stat"]): score, **pval_results}
    df = pd.DataFrame(data_dict, index=index)

    if corr_method is not None:
        for pv in filter(lambda x: x.startswith("pval"), df.columns):
            ok = df[pv].notna().to_numpy()
            pvals_adj = np.full(len(df), np.nan)
            if ok.any():
                pvals_adj[ok] = multipletests(df[pv].to_numpy()[ok], alpha=0.05, method=corr_method)[1]
            df[f"{pv}_{corr_method}"] = pvals_adj

    df.sort_values(by=params["stat"], ascending=params["ascending"], inplace=True)

    if copy:
        logg.info("Finish", time=start)
        return df

    mode_str = str(params["mode"])
    stat_str = str(params["stat"])
    _save_data(adata, attr="uns", key=mode_str + stat_str, data=df, time=start)


# Where the three-moment fit held in permutation checks (hex grids of 300 to 100k spots, 10^6 permutations): at least
# 10 effective observations, and at least 0.25 expected neighbouring pairs among them. Below 0.5 pairs the fit held only
# down to p = 1e-5 on HD 8 um (10^8 permutations), so p is floored there; a gate of 0.5 would drop 0.8% of real calls.
_MIN_EFFECTIVE_N, _MIN_NEIGHBOUR_PAIRS = 10, 0.25
# Below 10 expected pairs the S_U tail with the exact kurtosis is too light: the kurtosis that matches the exact tail
# grows with the tail depth. Fitted on deep single-gene shuffles (263 genes, 75th percentile): factor 1 + 0.135 per
# decade of p below 2.8e-3. p-values below 1e-5 are still reported as 1e-5 there (not checked further).
_FLOOR_PAIRS, _P_FLOOR = 10, 1e-5
_KURT_SLOPE, _KURT_FROM = 0.135, 2.55


def _moment_pval(
    score: NDArrayA,
    expected: float,
    var: NDArrayA,
    skew: NDArrayA,
    kurt: NDArrayA,
    *,
    sparse: NDArrayA,
    two_tailed: bool,
) -> NDArrayA:
    """Moment-based p-value; for ``sparse`` features the kurtosis grows with the tail depth and p is floored."""
    p = johnson_pval(score, expected, var, skew, kurt, two_tailed=two_tailed)
    factor = 1 + _KURT_SLOPE * np.clip(-np.log10(np.maximum(p, 1e-300)) - _KURT_FROM, 0, None)
    factor = np.where(sparse & np.isfinite(factor), factor, 1.0)
    p = johnson_pval(score, expected, var, skew, kurt * factor, two_tailed=two_tailed)
    return np.where(sparse, np.maximum(p, _P_FLOOR), p)


def _library_size(adata: AnnData, *, method: str, counts_layer: str | None, layer: str | None) -> NDArrayA:
    """Total counts per observation, for depth residuals and the depth-aware join count."""
    if counts_layer is not None:
        assert_key_in_adata(adata, counts_layer, attr="layers")
        lib = np.asarray(adata.layers[counts_layer].sum(axis=1), dtype=np.float64).ravel()
    elif method == "log_total_counts" and "total_counts" in adata.obs:
        lib = adata.obs["total_counts"].to_numpy(dtype=np.float64)
    else:
        raise ValueError(f"`residualize={method!r}` needs `counts_layer`.")
    if not (np.isfinite(lib) & (lib > 0)).all():
        raise ValueError("Total counts must be positive and finite; remove empty observations first.")
    if method == "nb_pearson" and layer is not None:
        raise ValueError("`residualize='nb_pearson'` reads `counts_layer`; don't pass `layer`.")
    return lib


def _lib_index(lib: NDArrayA | None, n: int) -> tuple[NDArrayA, NDArrayA, NDArrayA]:
    """Unique library sizes, each observation's index into them and their counts; one size for no library."""
    if lib is None:
        return np.ones(1), np.zeros(n, dtype=np.int32), np.full(1, float(n))
    ulib, idx, cnt = np.unique(lib, return_inverse=True, return_counts=True)
    return ulib, idx.astype(np.int32), cnt.astype(np.float64)


def _moran_sums(
    g: spmatrix,
    vals: NDArrayA | spmatrix,
    *,
    counts: spmatrix | NDArrayA | None,
    lib: NDArrayA | None,
    residualize: str | None,
    n_threads: int = 1,
) -> NDArrayA:
    """:func:`feature_sums` per feature (rows of ``vals``), on the values or their depth residuals."""
    ptr, ind = partial(np.asarray, dtype=np.int64), partial(np.asarray, dtype=np.int32)
    w = csr_matrix(g, dtype=np.float64)
    wt = csr_matrix(w.T)
    adj = csr_matrix((g + g.T) != 0, dtype=np.float64)
    det = csc_matrix(vals.T, dtype=np.float64, copy=True)  # copies: eliminate_zeros must not touch the input
    det.sum_duplicates()
    det.eliminate_zeros()  # nonzero pattern: the observed values, before any residuals
    c = det if counts is None else csc_matrix(counts, dtype=np.float64, copy=True)
    c.sum_duplicates()
    c.eliminate_zeros()
    ulib, lib_idx, uw = _lib_index(lib, w.shape[0])
    e = lib_pairs(w, lib_idx, len(ulib))
    out = np.empty((det.shape[1], 12))
    run_tasks(
        feature_sums, det.shape[1], n_threads,
        ptr(w.indptr), ind(w.indices), w.data, lib_idx[w.indices], ptr(wt.indptr), ind(wt.indices), wt.data,
        lib_idx[wt.indices], ptr(e.indptr), ind(e.indices), e.data, ptr(adj.indptr), ind(adj.indices),
        ptr(c.indptr), ind(c.indices), c.data, ptr(det.indptr), ind(det.indices), lib_idx, ulib, uw,
        {None: 0, "log_total_counts": 1, "nb_pearson": 2}[residualize], out,
    )  # fmt: skip
    return out


def _randomisation_columns(
    g: spmatrix,
    sums: NDArrayA,
    score: NDArrayA,
    *,
    expected: float,
    two_tailed: bool,
    lib: NDArrayA | None,
    n_threads: int = 1,
) -> dict[str, NDArrayA]:
    """Randomisation moments, trust scores and the permutation-free p-value per feature, from :func:`_moran_sums`."""
    n_feat, n = len(score), g.shape[0]
    out = {
        k: np.full(n_feat, np.nan)
        for k in ("var_rand", "skew_rand", "kurt_rand", "n_eff", "n_pairs", "pval_rand", "p_min")
    }
    out["test"] = np.full(n_feat, "none", dtype=object)
    if n < 6:  # too few observations for the moment-based p-value
        out["testable"] = np.zeros(n_feat, dtype=bool)
        return out
    if g.diagonal().any():
        logg.warning("The graph has self-loops; `var_rand`, `skew_rand` and `pval_rand` are NaN")
        out["testable"] = np.zeros(n_feat, dtype=bool)
        return out
    _, out["var_rand"], out["skew_rand"], out["kurt_rand"], out["n_eff"] = moments_from_power_sums(
        sums[:, 1:9].T, n, graph_coefficients(g), g.sum()
    )
    adj = csr_matrix((g + g.T) != 0, dtype=np.float64)
    pair_rate = adj.nnz / (n * (n - 1))  # chance that two random observations are neighbours
    out["n_pairs"] = out["n_eff"] * (out["n_eff"] - 1) / 2 * pair_rate
    by_moments = (out["n_eff"] >= _MIN_EFFECTIVE_N) & (out["n_pairs"] >= _MIN_NEIGHBOUR_PAIRS)
    pm = _moment_pval(
        score,
        expected,
        out["var_rand"],
        out["skew_rand"],
        out["kurt_rand"],
        sparse=out["n_pairs"] < _FLOOR_PAIRS,
        two_tailed=two_tailed,
    )

    # Join count within the minority class (nonzero or zero observations), for features below the cut-offs
    m, joins, degsum = sums[:, 9], sums[:, 10], sums[:, 11]
    minority = np.minimum(m, n - m)
    cand = ~by_moments & (minority > 0) & np.isfinite(score)
    # pairs among zeros = all pairs - pairs touching a nonzero observation
    joins = np.where(m > n / 2, adj.nnz / 2 - degsum + joins, joins)
    deg = np.diff(adj.indptr)
    max_joins = np.minimum(minority * (minority - 1) / 2, np.floor(minority * deg.max() / 2))
    tri = triangles(adj)
    js = np.full((n_feat, 3), np.nan)
    if lib is None:  # all observations equally likely to be nonzero: closed form
        p = minority[cand] / n
        js[cand] = np.c_[p**2 * adj.nnz / 2, p**3 * (deg * (deg - 1.0)).sum() / 2, p**3 * len(tri)]
    elif cand.any():  # with depth removed, the chance of being nonzero follows depth
        ulib, lib_idx, uw = _lib_index(lib, n)
        e = lib_pairs(adj, lib_idx, len(ulib))
        tri_u, tri_c = np.unique(np.sort(lib_idx[tri], axis=1).reshape(-1, 3), axis=0, return_counts=True)
        sel = np.empty((int(cand.sum()), 3))
        run_tasks(
            depth_join_moments, len(sel), n_threads, m[cand], n, ulib, uw, e.indptr, e.indices, e.data,
            adj.indptr, lib_idx[adj.indices], lib_idx, tri_u.astype(np.int32), tri_c.astype(np.float64), sel,
        )  # fmt: skip
        js[cand] = sel
    mean, chains, tri3 = join_moments(js, minority, n)
    tiled = (np.tile(v, 3) for v in (mean, chains, tri3))
    upper, above_next, p_min = np.split(join_count_sf(np.r_[joins, joins + 1, max_joins], *tiled), 3)
    # either class clustering means positive autocorrelation; two-tailed takes twice the smaller tail
    pj = np.minimum(2 * np.minimum(upper, 1 - above_next), 1.0) if two_tailed else upper
    join_count = cand & (mean <= 20)  # range checked against exact placements
    if two_tailed:
        p_min = np.minimum(2 * p_min, 1.0)
    out["p_min"] = np.where(join_count, p_min, np.nan)
    out["pval_rand"] = np.where(by_moments, pm, np.where(join_count, pj, np.nan))
    out["test"][by_moments], out["test"][join_count] = "moments", "join_count"
    out["testable"] = by_moments | (out["p_min"] <= 0.05)
    return out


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
