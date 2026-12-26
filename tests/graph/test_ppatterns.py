from __future__ import annotations

import warnings
from itertools import permutations
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData
from pandas.testing import assert_frame_equal
from scipy import stats

from squidpy._constants._pkg_constants import Key
from squidpy.gr import co_occurrence, spatial_autocorr
from squidpy.gr._moran_moments import (
    graph_coefficients,
    johnson_pval,
    join_count_sf,
    moments_from_power_sums,
)
from squidpy.gr._ppatterns import _find_min_max, _moran_sums, _occur_count

MORAN_K = "moranI"
GEARY_C = "gearyC"


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_spatial_autocorr_seq_par(dummy_adata: AnnData, mode: str):
    """Check whether spatial autocorr results are the same for seq. and parallel computation."""
    spatial_autocorr(dummy_adata, mode=mode)
    dummy_adata.var["highly_variable"] = np.random.choice([True, False], size=dummy_adata.var_names.shape)
    df = spatial_autocorr(dummy_adata, mode=mode, copy=True, n_jobs=1, rng=np.random.default_rng(42), n_perms=50)
    df_parallel = spatial_autocorr(
        dummy_adata, mode=mode, copy=True, n_jobs=2, rng=np.random.default_rng(42), n_perms=50
    )

    idx_df = df.index.values
    idx_adata = dummy_adata[:, dummy_adata.var.highly_variable.values].var_names.values

    if mode == "moran":
        UNS_KEY = MORAN_K
    elif mode == "geary":
        UNS_KEY = GEARY_C
    assert UNS_KEY in dummy_adata.uns.keys()
    assert "pval_sim_fdr_bh" in df
    assert "pval_norm_fdr_bh" in dummy_adata.uns[UNS_KEY]
    n_rand = 10 if mode == "moran" else 0  # randomisation columns and the corrected pval_rand
    assert dummy_adata.uns[UNS_KEY].columns.shape == (4 + n_rand,)
    assert df.columns.shape == (9 + n_rand,)
    # test pval_norm same
    # will need to increase the tolerance because numba parallel computations might not be exactly the same
    # these pval_norms don't use the seed anyway so the difference is not due to the seed
    # see https://github.com/scverse/squidpy/issues/1030 for more details
    np.testing.assert_allclose(df["pval_norm"].values, df_parallel["pval_norm"].values, atol=1e-12)
    # test highly variable
    assert dummy_adata.uns[UNS_KEY].shape != df.shape
    # assert idx are sorted and contain same elements
    assert not np.array_equal(idx_df, idx_adata)
    np.testing.assert_array_equal(sorted(idx_df), sorted(idx_adata))
    # check parallel gives same results
    # each permutation now gets its own seed (spawned from a SeedSequence), so the
    # simulated p-values no longer depend on how the permutations are split across jobs
    np.testing.assert_allclose(df["pval_sim"].values, df_parallel["pval_sim"].values, atol=1e-12)
    np.testing.assert_allclose(df["pval_z_sim"].values, df_parallel["pval_z_sim"].values, atol=1e-12)
    np.testing.assert_allclose(df["var_sim"].values, df_parallel["var_sim"].values, atol=1e-12)


@pytest.mark.parametrize("mode", ["moran", "geary"])
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_spatial_autocorr_reproducibility(dummy_adata: AnnData, n_jobs: int, mode: str):
    """Check spatial autocorr reproducibility results."""
    rng = np.random.RandomState(42)
    spatial_autocorr(dummy_adata, mode=mode)
    dummy_adata.var["highly_variable"] = rng.choice([True, False], size=dummy_adata.var_names.shape)
    # seed will work only when multiprocessing/loky
    df_1 = spatial_autocorr(dummy_adata, mode=mode, copy=True, n_jobs=n_jobs, rng=np.random.default_rng(42), n_perms=50)
    df_2 = spatial_autocorr(dummy_adata, mode=mode, copy=True, n_jobs=n_jobs, rng=np.random.default_rng(42), n_perms=50)

    idx_df = df_1.index.values
    idx_adata = dummy_adata[:, dummy_adata.var["highly_variable"].values].var_names.values

    if mode == "moran":
        UNS_KEY = MORAN_K
    elif mode == "geary":
        UNS_KEY = GEARY_C
    assert UNS_KEY in dummy_adata.uns.keys()
    # assert fdr correction in adata.uns
    assert "pval_sim_fdr_bh" in df_1
    assert "pval_norm_fdr_bh" in dummy_adata.uns[UNS_KEY]
    # test pval_norm same
    # will need to increase the tolerance because numba parallel computations might not be exactly the same
    # see https://github.com/scverse/squidpy/issues/1030 for more details about the tolerance
    # these pval_norms don't use the seed anyway so the difference is not due to the seed
    np.testing.assert_allclose(df_1["pval_norm"].values, df_2["pval_norm"].values, atol=1e-12)
    np.testing.assert_allclose(df_1["var_norm"].values, df_2["var_norm"].values, atol=1e-12)
    n_rand = 10 if mode == "moran" else 0
    assert dummy_adata.uns[UNS_KEY].columns.shape == (4 + n_rand,)
    assert df_2.columns.shape == (9 + n_rand,)
    # test highly variable
    assert dummy_adata.uns[UNS_KEY].shape != df_1.shape
    # assert idx are sorted and contain same elements
    assert not np.array_equal(idx_df, idx_adata)
    np.testing.assert_array_equal(sorted(idx_df), sorted(idx_adata))
    # check parallel gives same results
    assert_frame_equal(df_1, df_2)


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_spatial_autocorr_n_jobs_invariance(dummy_adata: AnnData, mode: str):
    """The number of workers must not change the permutation-based results (seed spawned per permutation)."""
    kw = {"mode": mode, "copy": True, "rng": 42, "n_perms": 50}
    df_serial = spatial_autocorr(dummy_adata, n_jobs=1, **kw)
    df_parallel = spatial_autocorr(dummy_adata, n_jobs=2, **kw)

    # align on the gene index in case the stat-based sort order ties differently
    df_parallel = df_parallel.loc[df_serial.index]
    for col in ["pval_sim", "pval_z_sim", "var_sim"]:
        np.testing.assert_allclose(df_serial[col].values, df_parallel[col].values, atol=1e-12)


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_spatial_autocorr_var_norm_formula(dummy_adata: AnnData, mode: str):
    """Analytic ``var_norm`` must use the variance matching the chosen statistic.

    Regression test for #1183: Geary's C and Moran's I have different sampling
    variances under the normality assumption (Cliff & Ord 1981). Reusing Moran's
    variance for Geary's C produced a miscalibrated analytic p-value.
    """
    from sklearn.preprocessing import normalize

    from squidpy.gr._ppatterns import _g_moments

    uns_key = MORAN_K if mode == "moran" else GEARY_C
    spatial_autocorr(dummy_adata, mode=mode, transformation=True, n_perms=None, rng=np.random.default_rng(0))
    var_norm = float(dummy_adata.uns[uns_key]["var_norm"].iloc[0])

    # Reconstruct the exact (row-standardised) weight matrix the routine used.
    g = dummy_adata.obsp["spatial_connectivities"].copy()
    normalize(g, norm="l1", axis=1, copy=False)
    s0, s1, s2 = _g_moments(g)
    n = g.shape[0]
    s02 = s0 * s0
    moran_var = (n * n * s1 - n * s2 + 3 * s02) / ((n - 1) * (n + 1) * s02) - (1.0 / (n - 1)) ** 2
    geary_var = ((2 * s1 + s2) * (n - 1) - 4 * s02) / (2 * (n + 1) * s02)

    expected = moran_var if mode == "moran" else geary_var
    np.testing.assert_allclose(var_norm, expected, rtol=1e-10)
    if mode == "geary":
        # the two formulas differ here, so the test would fail if Moran's were reused
        assert not np.isclose(geary_var, moran_var, rtol=1e-3)


@pytest.mark.parametrize(
    "attr,layer,genes",
    [
        ("X", None, None),
        ("obs", None, None),
        ("obs", None, "foo"),
        ("obsm", "spatial", None),
        ("obsm", "spatial", [1, 0]),
    ],
)
def test_spatial_autocorr_attr(dummy_adata: AnnData, attr: Literal["X", "obs", "obsm"], layer: str, genes: Any):
    if attr == "obs":
        if isinstance(genes, str):
            dummy_adata.obs[genes] = np.random.RandomState(42).normal(size=(dummy_adata.n_obs,))
            index = [genes]
        else:
            index = dummy_adata.obs.select_dtypes(include=np.number).columns
    elif attr == "X":
        index = dummy_adata.var_names if genes is None else genes
    elif attr == "obsm":
        index = np.arange(dummy_adata.obsm[layer].shape[1]) if genes is None else genes

    spatial_autocorr(dummy_adata, attr=attr, mode="moran", layer=layer, genes=genes)

    df = dummy_adata.uns[MORAN_K]
    np.testing.assert_array_equal(
        np.isfinite(df.select_dtypes("number").drop(columns="p_min")), True
    )  # p_min is NaN without zeros
    np.testing.assert_array_equal(sorted(df.index), sorted(index))


def test_randomisation_moments_match_enumeration() -> None:
    """Exact mean, variance, skewness and kurtosis of Moran's I equal those over all permutations of 8 observations
    (8, so that the pattern of four disjoint edges enters the fourth moment)."""
    rng = np.random.default_rng(0)
    n = 8
    w = sp.random(n, n, density=0.5, random_state=1, format="csr")
    w.setdiag(0)
    w.eliminate_zeros()
    w = sp.csr_matrix(sp.diags(1 / np.asarray(w.sum(1)).ravel()) @ w)
    z = np.column_stack([rng.normal(size=n), [0, 0, 0, 0, 0, 0, 3.0, 1.0], rng.poisson(0.7, n).astype(float)])
    zc = z - z.mean(0)
    scores = np.array(
        [n / w.sum() * (zc[list(p)] * (w @ zc[list(p)])).sum(0) / (zc * zc).sum(0) for p in permutations(range(n))]
    )
    coef = graph_coefficients(w)
    for x in (z.T, sp.csr_matrix(z.T)):  # features x observations, through the kernel's dense and sparse paths
        sums = _moran_sums(w, x, counts=None, lib=None, residualize=None)
        np.testing.assert_allclose(n / w.sum() * sums[:, 0] / sums[:, 2], scores[0], rtol=1e-10)
        mean, var, skew, kurt, _ = moments_from_power_sums(sums[:, 1:9].T, n, coef, w.sum())
        np.testing.assert_allclose(mean, scores.mean(0), rtol=1e-10)
        np.testing.assert_allclose(var, scores.var(0), rtol=1e-10)
        np.testing.assert_allclose(skew, stats.skew(scores), rtol=1e-10)
        np.testing.assert_allclose(kurt + 3, stats.kurtosis(scores, fisher=False), rtol=1e-9)


def test_johnson_pval_matches_scipy() -> None:
    """Johnson S_U matched to skewness and kurtosis; the shifted lognormal below the lognormal's kurtosis."""
    z = np.array([-3.0, -1.0, 0.5, 2.0, 6.0, 12.0])
    for a, b in ((-0.3, 1.5), (-2.0, 2.5), (-5.0, 3.0), (1.0, 2.0)):  # a > 0: negative skewness
        m, v, sk, ku = stats.johnsonsu.stats(a, b, moments="mvsk")
        want = stats.johnsonsu.sf(m + z * np.sqrt(v), a, b)
        got = johnson_pval(m + z * np.sqrt(v), m, np.full(6, v), np.full(6, sk), np.full(6, ku), two_tailed=False)
        np.testing.assert_allclose(got, want, rtol=1e-6)
        two = johnson_pval(m + z * np.sqrt(v), m, np.full(6, v), np.full(6, sk), np.full(6, ku), two_tailed=True)
        np.testing.assert_allclose(two, np.minimum(2 * np.minimum(want, 1 - want), 1), rtol=1e-6)
    sigma = 0.4  # lognormal: its own kurtosis is the boundary, and less kurtosis gives the same p
    m, v, sk, ku = stats.lognorm.stats(sigma, moments="mvsk")
    for kurt in (ku, ku / 2):
        got = johnson_pval(m + z[2:] * np.sqrt(v), m, np.full(4, v), np.full(4, sk), np.full(4, kurt), two_tailed=False)
        np.testing.assert_allclose(got, stats.lognorm.sf(m + z[2:] * np.sqrt(v), sigma), rtol=1e-5)
    # the lognormal's bounded side (upper tail under negative skewness) and near-zero skewness: normal
    np.testing.assert_allclose(
        johnson_pval(np.array([3.0]), 0.0, np.ones(1), np.full(1, -0.5), np.zeros(1), two_tailed=False),
        stats.norm.sf(3),
    )
    np.testing.assert_allclose(
        johnson_pval(np.array([3.0]), 0.0, np.ones(1), np.full(1, -0.001), np.zeros(1), two_tailed=False),
        stats.norm.sf(3),
    )
    # near-zero skewness with excess kurtosis: the S_U tail, heavier than the normal
    p = johnson_pval(np.full(2, 4.0), 0.0, np.ones(2), np.array([0.001, -0.001]), np.ones(2), two_tailed=False)
    assert (p > 3 * stats.norm.sf(4)).all()
    np.testing.assert_allclose(p[0], p[1], rtol=0.1)  # fitted at skewness +0.01 and -0.01


def test_join_count_sf_tiny_tail() -> None:
    """Tails far below 1e-16 stay positive (Poisson with mean 0.01: P(J >= 8) = 0.01^8 / 8! e^-0.01 to first order)."""
    p = join_count_sf(np.array([8]), np.array([0.01]), np.zeros(1), np.zeros(1))
    np.testing.assert_allclose(p, stats.poisson.sf(7, 0.01), rtol=1e-6)


def test_spatial_autocorr_shift_invariant(dummy_adata: AnnData) -> None:
    """Moran's I and its moments ignore a constant shift, also when the mean is 1e4 times the spread."""
    x = np.random.default_rng(0).normal(size=dummy_adata.n_obs)
    dummy_adata.X[:, 0], dummy_adata.X[:, 1] = x, x + 1e4
    df = spatial_autocorr(dummy_adata, mode="moran", genes=["0", "1"], copy=True)
    cols = ["I", "var_rand", "skew_rand", "n_eff", "pval_rand"]
    np.testing.assert_allclose(df.loc["1", cols].astype(float), df.loc["0", cols].astype(float), rtol=1e-6)


def test_spatial_autocorr_degenerate_inputs(dummy_adata: AnnData) -> None:
    """Non-integer constants and graphs of fewer than 6 observations get NaN, not noise or an error."""
    dummy_adata.X[:, 0] = 0.1
    df = spatial_autocorr(dummy_adata, mode="moran", genes="0", copy=True)
    assert df[["I", "pval_rand", "skew_rand"]].isna().all(axis=None)
    small = dummy_adata[:5].copy()
    small.obsp[Key.obsp.spatial_conn()] = sp.csr_matrix(np.roll(np.eye(5), 1, axis=1) + np.roll(np.eye(5), -1, axis=1))
    assert spatial_autocorr(small, mode="moran", copy=True)["pval_rand"].isna().all()


def test_spatial_autocorr_sparse_features(dummy_adata: AnnData) -> None:
    """Sparse 0/1 features get the join-count p-value on their smaller class, dense ones the moment-based p."""
    dummy_adata.X[:, :2] = 1.0
    dummy_adata.X[:195, 0] = 0  # 5 ones
    dummy_adata.X[:5, 1] = 0  # 5 zeros
    df = spatial_autocorr(dummy_adata, mode="moran", copy=True)
    assert (df.loc[["0", "1"], "test"] == "join_count").all()
    assert (df.drop(index=["0", "1"])["test"] == "moments").all()
    assert df["pval_rand"].between(0, 1).all()
    np.testing.assert_allclose(df.loc["0", "p_min"], df.loc["1", "p_min"])  # same class size, same graph
    assert spatial_autocorr(dummy_adata, mode="moran", genes="0", copy=True)["pval_rand_fdr_bh"].notna().all()


def test_spatial_autocorr_pval_floor(dummy_adata: AnnData, monkeypatch: pytest.MonkeyPatch) -> None:
    """the moment-based p p is floored at 1e-5 below _FLOOR_PAIRS neighbouring pairs."""
    dummy_adata.X[:, 0] = dummy_adata.obsm[Key.obsm.spatial][:, 0]  # smooth gradient, p far below 1e-5
    assert spatial_autocorr(dummy_adata, mode="moran", genes="0", copy=True).at["0", "pval_rand"] < 1e-5
    monkeypatch.setattr("squidpy.gr._ppatterns._FLOOR_PAIRS", np.inf)
    assert spatial_autocorr(dummy_adata, mode="moran", genes="0", copy=True).at["0", "pval_rand"] == 1e-5


def test_spatial_autocorr_sparse_kurtosis_factor(dummy_adata: AnnData, monkeypatch: pytest.MonkeyPatch) -> None:
    """Below _FLOOR_PAIRS the kurtosis grows with the tail depth, so small p get larger and p above ~3e-3 stay."""
    dummy_adata.X[:, 0] = dummy_adata.obsm[Key.obsm.spatial][:, 0] + np.random.default_rng(0).normal(
        0, 40, dummy_adata.n_obs
    )
    monkeypatch.setattr("squidpy.gr._ppatterns._P_FLOOR", 0.0)
    monkeypatch.setattr("squidpy.gr._ppatterns._FLOOR_PAIRS", np.inf)
    with_factor = spatial_autocorr(dummy_adata, mode="moran", copy=True)["pval_rand"]
    monkeypatch.setattr("squidpy.gr._ppatterns._KURT_SLOPE", 0.0)
    without = spatial_autocorr(dummy_adata, mode="moran", copy=True)["pval_rand"]
    deep, shallow = without < 1e-3, without > 3e-3
    assert deep.any() and shallow.any()
    assert (with_factor[deep] > without[deep]).all()
    np.testing.assert_array_equal(with_factor[shallow], without[shallow])


@pytest.mark.parametrize("two_tailed", [False, True])
def test_moment_pval_monotone_with_kurtosis_factor(two_tailed: bool) -> None:
    """The kurtosis factor depends on p, but p still falls as the score grows (no rank inversions)."""
    from squidpy.gr._ppatterns import _moment_pval

    z = np.linspace(0, 40, 4001)
    for skew, kurt in ((0.8, 2.0), (2.0, 12.0), (4.0, 60.0), (7.4, 150.0)):
        p = _moment_pval(
            z,
            0.0,
            np.ones_like(z),
            np.full_like(z, skew),
            np.full_like(z, kurt),
            sparse=np.ones_like(z, bool),
            two_tailed=two_tailed,
        )
        assert (np.diff(p) <= 1e-15).all()


def test_spatial_autocorr_self_loops(dummy_adata: AnnData) -> None:
    dummy_adata.obsp[Key.obsp.spatial_conn()].setdiag(1)
    df = spatial_autocorr(dummy_adata, mode="moran", copy=True)
    assert df["pval_rand"].isna().all()
    assert (df["test"] == "none").all()


@pytest.mark.parametrize("residualize", ["log_total_counts", "nb_pearson"])
def test_spatial_autocorr_residualize_removes_depth(dummy_adata: AnnData, residualize: str) -> None:
    """Genes that only follow a spatially smooth library size are spatial before depth removal and not after."""
    rng = np.random.default_rng(0)
    lib = 200 + 2 * dummy_adata.obsm[Key.obsm.spatial][:, 0]  # library size grows along x
    counts = rng.poisson(np.outer(lib, np.full(dummy_adata.n_vars, 20 / dummy_adata.n_vars))).astype(float)
    dummy_adata.layers["counts"] = counts
    dummy_adata.X = np.log1p(counts)
    plain = spatial_autocorr(dummy_adata, mode="moran", copy=True)
    adjusted = spatial_autocorr(dummy_adata, mode="moran", copy=True, residualize=residualize, counts_layer="counts")
    assert plain["I"].median() > 0.3
    assert abs(adjusted["I"].median()) < 0.05


def test_spatial_autocorr_join_count_follows_depth(dummy_adata: AnnData) -> None:
    """With depth removed, sparse genes detected more often in deep observations are not called spatial."""
    rng = np.random.default_rng(0)
    lib = 200 + 8 * dummy_adata.obsm[Key.obsm.spatial][:, 0]  # deep observations sit together
    counts = rng.poisson(np.outer(lib, np.full(dummy_adata.n_vars, 2e-5))).astype(float)
    counts[:, 0] = rng.poisson(lib / 50)  # keeps every observation nonzero for the depth model
    dummy_adata.layers["counts"] = counts
    dummy_adata.X = counts
    df = spatial_autocorr(dummy_adata, mode="moran", copy=True, residualize="nb_pearson", counts_layer="counts")
    sparse = df[df["test"] == "join_count"]
    assert len(sparse) > 50
    assert (sparse["pval_rand"] < 0.05).mean() < 0.15


def test_spatial_autocorr_residualize_needs_counts(dummy_adata: AnnData) -> None:
    with pytest.raises(ValueError, match="counts_layer"):
        spatial_autocorr(dummy_adata, mode="moran", residualize="nb_pearson")


def test_co_occurrence(adata: AnnData):
    """
    check co_occurrence score and shape
    """
    co_occurrence(adata, cluster_key="leiden")

    # assert occurrence in adata.uns
    assert "leiden_co_occurrence" in adata.uns.keys()
    assert "occ" in adata.uns["leiden_co_occurrence"].keys()
    assert "interval" in adata.uns["leiden_co_occurrence"].keys()

    # assert shapes
    arr = adata.uns["leiden_co_occurrence"]["occ"]
    assert arr.ndim == 3
    assert arr.shape[2] == 49
    assert arr.shape[1] == arr.shape[0] == adata.obs["leiden"].unique().shape[0]


def test_co_occurrence_reproducibility(adata: AnnData):
    """Check co_occurrence reproducibility results."""
    arr_1, interval_1 = co_occurrence(adata, cluster_key="leiden", copy=True)
    arr_2, interval_2 = co_occurrence(adata, cluster_key="leiden", copy=True)

    np.testing.assert_array_equal(sorted(interval_1), sorted(interval_2))
    np.testing.assert_allclose(arr_1, arr_2)


def test_co_occurrence_matches_brute_force(adata: AnnData):
    """Pair counts equal a direct count over all pairs; an unused category keeps its (zero) row."""
    cats = adata.obs["leiden"].cat.categories
    adata.obs["leiden"] = adata.obs["leiden"].cat.add_categories("unused").cat.reorder_categories(["unused", *cats])
    occ, interval = co_occurrence(adata, cluster_key="leiden", copy=True)

    xy = adata.obsm[Key.obsm.spatial].astype(np.float64)
    labs = adata.obs["leiden"].cat.codes.to_numpy()
    k = len(cats) + 1
    d2 = ((xy[:, None] - xy[None]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    pair = labs[:, None] * k + labs[None, :]
    counts = np.stack([np.bincount(pair[d2 <= t * t], minlength=k * k).reshape(k, k) for t in interval[1:]], axis=-1)
    np.testing.assert_array_equal(_occur_count(xy, interval[1:], labs, k, 1), counts)

    assert occ.shape == (k, k, len(interval) - 1)
    assert not occ[0].any() and not occ[:, 0].any()
    with np.errstate(divide="ignore", invalid="ignore"):
        p_i_given_c = counts / counts.sum(axis=1, keepdims=True)  # [c, i, r]
        p_i = counts.sum(axis=0) / counts.sum(axis=(0, 1))  # [i, r]
        expected = p_i_given_c.transpose(1, 0, 2) / p_i[:, None]
    np.testing.assert_allclose(occ, np.nan_to_num(expected, nan=0.0, posinf=0.0))


def test_co_occurrence_n_jobs(adata: AnnData, monkeypatch: pytest.MonkeyPatch):
    pool_sizes = []

    def thread_map(fn, items, *, n_jobs):
        pool_sizes.append(n_jobs)
        return [fn(item) for item in items]

    serial, _ = co_occurrence(adata, cluster_key="leiden", copy=True, n_jobs=1)
    monkeypatch.setattr("squidpy.gr._ppatterns.thread_map", thread_map)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", FutureWarning)
        parallel, _ = co_occurrence(adata, cluster_key="leiden", copy=True, n_jobs=2)
    assert len(record) == 0
    assert set(pool_sizes) == {2}
    np.testing.assert_array_equal(serial, parallel)


def test_co_occurrence_translation_invariant():
    # at x ~ 1e7 float32 spacing is 1: 10.3 would round to 10 and cross the 10.2 cutoff
    xy = np.array([[0, 0], [10.3, 0], [0, 5], [30, 0]])
    obs = pd.DataFrame({"cell_type": pd.Categorical(["a", "a", "b", "b"])})
    adata = AnnData(np.zeros((4, 1)), obs=obs, obsm={Key.obsm.spatial: xy})
    interval = np.array([0, 10.2, 20])
    occ, _ = co_occurrence(adata, cluster_key="cell_type", interval=interval, copy=True)
    adata.obsm[Key.obsm.spatial] = xy + [1e7, 0]
    shifted, _ = co_occurrence(adata, cluster_key="cell_type", interval=interval, copy=True)
    np.testing.assert_allclose(shifted, occ)


def test_co_occurrence_missing_labels_raise(adata: AnnData):
    # code -1 matches no category, so those cells would otherwise be dropped silently
    adata.obs["leiden"] = adata.obs["leiden"].copy()
    adata.obs.loc[adata.obs_names[:3], "leiden"] = np.nan
    with pytest.raises(ValueError, match=r"contains missing values"):
        co_occurrence(adata, cluster_key="leiden", copy=True)


@pytest.mark.parametrize("size", [1, 3])
def test_co_occurrence_explicit_interval(adata: AnnData, size: int):
    minn, maxx = _find_min_max(adata.obsm[Key.obsm.spatial])
    interval = np.linspace(minn, maxx, size)
    if size == 1:
        with pytest.raises(ValueError, match=r"Expected interval to be of length"):
            _ = co_occurrence(adata, cluster_key="leiden", copy=True, interval=interval)
    else:
        _, interval_1 = co_occurrence(adata, cluster_key="leiden", copy=True, interval=interval)

        assert interval is not interval_1
        np.testing.assert_allclose(interval, interval_1)  # allclose because in the func, we use f32


def test_use_raw(dummy_adata: AnnData):
    var_names = [str(i) for i in range(10)]
    raw = dummy_adata[:, dummy_adata.var_names[: len(var_names)]].copy()
    raw.var_names = var_names
    dummy_adata.raw = raw

    df = spatial_autocorr(dummy_adata, use_raw=True, copy=True)

    np.testing.assert_equal(sorted(df.index), sorted(var_names))
