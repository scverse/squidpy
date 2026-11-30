from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from pandas.testing import assert_frame_equal

from squidpy._constants._pkg_constants import Key
from squidpy.gr import co_occurrence, spatial_autocorr, spatial_neighbors_radius
from squidpy.gr._ppatterns import _find_min_max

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


def test_co_occurrence_radius_graph():
    adata = AnnData(np.zeros((5, 1)), obs=pd.DataFrame({"cell_type": pd.Categorical(["T", "M", "M", "T", "M"])}))
    adata.obsm["spatial"] = np.array([[0, 0], [4, 0], [8, 0], [15, 0], [25, 0]])
    spatial_neighbors_radius(adata, radius=20, set_diag=True)
    interval = np.array([0, 4, 10, 20])
    expected, expected_interval = co_occurrence(adata, cluster_key="cell_type", interval=interval, copy=True)
    actual, actual_interval = co_occurrence(
        adata,
        cluster_key="cell_type",
        interval=interval,
        connectivity_key="spatial_connectivities",
        graph_radius=20,
        copy=True,
    )
    np.testing.assert_array_equal(actual_interval, expected_interval)
    np.testing.assert_allclose(actual, expected)


def test_co_occurrence_radius_graph_respects_library():
    # Identical copies have identical within-library counts, so pooling doubles
    # every count and leaves the co-occurrence ratios unchanged.
    adata = AnnData(
        np.zeros((6, 1)),
        obs=pd.DataFrame(
            {"cell_type": pd.Categorical(["T", "M", "M"] * 2), "library": pd.Categorical(["A"] * 3 + ["B"] * 3)}
        ),
    )
    adata.obsm["spatial"] = np.array([[0, 0], [4, 0], [8, 0]] * 2)
    spatial_neighbors_radius(adata, radius=8, library_key="library")
    interval = np.array([0, 4, 8])
    expected, _ = co_occurrence(adata[:3], cluster_key="cell_type", interval=interval, copy=True)
    actual, _ = co_occurrence(
        adata,
        cluster_key="cell_type",
        interval=interval,
        connectivity_key="spatial_connectivities",
        graph_radius=8,
        copy=True,
    )
    all_pairs, _ = co_occurrence(adata, cluster_key="cell_type", interval=interval, copy=True)
    np.testing.assert_allclose(actual, expected)
    assert not np.allclose(all_pairs, expected)

    with pytest.raises(ValueError, match="exceeds"):
        co_occurrence(
            adata,
            cluster_key="cell_type",
            interval=np.array([0, 9]),
            connectivity_key="spatial_connectivities",
            graph_radius=8,
            copy=True,
        )


def test_co_occurrence_reproducibility(adata: AnnData):
    """Check co_occurrence reproducibility results."""
    arr_1, interval_1 = co_occurrence(adata, cluster_key="leiden", copy=True)
    arr_2, interval_2 = co_occurrence(adata, cluster_key="leiden", copy=True)

    np.testing.assert_array_equal(sorted(interval_1), sorted(interval_2))
    np.testing.assert_allclose(arr_1, arr_2)


def test_co_occurrence_missing_labels_raise(adata: AnnData):
    # a missing label has code -1, which the kernel would count as a phantom cluster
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
