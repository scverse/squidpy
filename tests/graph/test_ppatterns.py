from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from pandas.testing import assert_frame_equal

from squidpy._constants._pkg_constants import Key
from squidpy.gr import co_occurrence, spatial_autocorr
from squidpy.gr._ppatterns import _analytic_pval, _find_min_max, _occur_count, _p_value_calc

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
    assert dummy_adata.uns[UNS_KEY].columns.shape == (4,)
    assert df.columns.shape == (9,)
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
    assert dummy_adata.uns[UNS_KEY].columns.shape == (4,)
    assert df_2.columns.shape == (9,)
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
    np.testing.assert_array_equal(np.isfinite(df), True)
    np.testing.assert_array_equal(sorted(df.index), sorted(index))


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


class _DirtyEmptyNumpy:
    """NumPy proxy that fills floating-point ``empty`` buffers with a non-NaN sentinel."""

    def empty(self, *args: Any, **kwargs: Any) -> np.ndarray:
        arr = np.empty(*args, **kwargs)
        if np.issubdtype(arr.dtype, np.floating):
            arr.fill(42.0)
        return arr

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)


@pytest.mark.parametrize("mode", ["moran", "geary"])
@pytest.mark.parametrize("two_tailed", [False, True])
def test_analytic_pval_nan_score(
    dummy_adata: AnnData,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["moran", "geary"],
    two_tailed: bool,
):
    """NaN scores must yield NaN in pval_norm and pval_z_sim, not uninitialized memory."""
    monkeypatch.setattr("squidpy.gr._ppatterns.np", _DirtyEmptyNumpy())

    weights = dummy_adata.obsp["spatial_connectivities"]
    expected = -1.0 / (weights.shape[0] - 1) if mode == "moran" else 1.0
    params = {"mode": mode, "expected": expected, "two_tailed": two_tailed}
    score = np.array([np.nan, expected + 0.1, expected - 0.1, np.nan])

    p_norm, _ = _analytic_pval(score, weights, params)
    assert np.isnan(p_norm[0])
    assert np.isnan(p_norm[3])
    assert np.all(np.isfinite(p_norm[[1, 2]]))
    assert np.all((p_norm[[1, 2]] >= 0.0) & (p_norm[[1, 2]] <= 1.0))

    rng = np.random.default_rng(0)
    sims = rng.normal(loc=expected, scale=0.05, size=(10, score.shape[0]))
    sims[:, 0] = np.nan
    sims[:, 3] = 0.0  # zero-variance permutations also produce NaN z_sim
    results = _p_value_calc(score, sims, weights, params)
    assert np.isnan(results["pval_norm"][0])
    assert np.isnan(results["pval_norm"][3])
    assert np.isnan(results["pval_z_sim"][0])
    assert np.isnan(results["pval_z_sim"][3])
    assert np.all(np.isfinite(results["pval_z_sim"][[1, 2]]))


@pytest.mark.parametrize("mode", ["moran", "geary"])
@pytest.mark.parametrize("n_perms", [None, 10])
def test_spatial_autocorr_constant_features_nan_pval(
    dummy_adata: AnnData,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["moran", "geary"],
    n_perms: int | None,
):
    """Constant features with NaN scores must produce NaN pval_norm and pval_z_sim."""
    monkeypatch.setattr("squidpy.gr._ppatterns.np", _DirtyEmptyNumpy())

    adata = dummy_adata.copy()
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.array(adata.X, copy=True)
    X[:, 0] = 0.0
    X[:, 1] = 5.0
    adata.X = X

    const_genes = list(adata.var_names[:2])
    var_genes = list(adata.var_names[2:6])
    stat_col = "I" if mode == "moran" else "C"

    df = spatial_autocorr(
        adata,
        mode=mode,
        genes=const_genes + var_genes,
        n_perms=n_perms,
        n_jobs=1,
        rng=np.random.default_rng(0),
        copy=True,
    )

    assert df.loc[const_genes, stat_col].isna().all()
    assert df.loc[const_genes, "pval_norm"].isna().all()
    assert df.loc[const_genes, "pval_norm_fdr_bh"].isna().all()
    assert np.all(np.isfinite(df.loc[var_genes, "pval_norm"]))
    assert np.all(np.isfinite(df.loc[var_genes, "pval_norm_fdr_bh"]))
    if n_perms is not None:
        assert df.loc[const_genes, "pval_z_sim"].isna().all()
        assert df.loc[const_genes, "pval_z_sim_fdr_bh"].isna().all()
        assert np.all(np.isfinite(df.loc[var_genes, "pval_z_sim"]))
        assert np.all(np.isfinite(df.loc[var_genes, "pval_z_sim_fdr_bh"]))


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_spatial_autocorr_all_constant_features(
    dummy_adata: AnnData,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["moran", "geary"],
):
    """All-constant features must return NaN p-values and FDR values without raising."""
    monkeypatch.setattr("squidpy.gr._ppatterns.np", _DirtyEmptyNumpy())

    adata = dummy_adata.copy()
    adata.X = np.zeros_like(adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X)
    genes = list(adata.var_names[:3])
    stat_col = "I" if mode == "moran" else "C"

    df = spatial_autocorr(adata, mode=mode, genes=genes, n_perms=None, n_jobs=1, copy=True)

    assert df[stat_col].isna().all()
    assert df["pval_norm"].isna().all()
    assert df["pval_norm_fdr_bh"].isna().all()
