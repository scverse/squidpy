from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest
from anndata import AnnData
from pandas.testing import assert_frame_equal

from squidpy._constants._pkg_constants import Key
from squidpy.gr import co_occurrence, spatial_autocorr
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


def test_spatial_autocorr_progress_bar_without_ipywidgets(dummy_adata: AnnData, monkeypatch, capsys):
    """In Jupyter without ipywidgets the bar falls back to text instead of raising."""
    import sys

    import tqdm.auto
    import tqdm.notebook

    monkeypatch.setattr(tqdm.auto, "tqdm", tqdm.notebook.tqdm)  # what `tqdm.auto` picks in a Jupyter kernel
    monkeypatch.setattr(tqdm.notebook, "IProgress", None)
    monkeypatch.setitem(sys.modules, "ipywidgets", None)

    spatial_autocorr(dummy_adata, n_perms=10, rng=0, copy=True)
    assert "10/10" in capsys.readouterr().err


@pytest.mark.parametrize("transformation", [True, False])
@pytest.mark.parametrize(("dtype", "weight"), [(np.bool_, 1), (np.int64, 10**6)])
def test_spatial_autocorr_graph_dtype(dummy_adata: AnnData, dtype: type, weight: int, transformation: bool):
    """Boolean and integer graphs give the result of the same float graph (no logical OR, no int64 overflow)."""
    key = Key.obsp.spatial_conn()
    ref = dummy_adata.copy()
    ref.obsp[key] = (ref.obsp[key] > 0).astype(np.float64) * weight
    other = dummy_adata.copy()
    other.obsp[key] = ref.obsp[key].astype(dtype)

    kw = {"mode": "moran", "transformation": transformation, "copy": True}
    assert_frame_equal(spatial_autocorr(other, **kw), spatial_autocorr(ref, **kw))


def _ring_graph(n: int):
    """Each cell linked to its two ring neighbours: every cell has the same in- and out-degree."""
    import scipy.sparse as sps

    i = np.arange(n)
    rows, cols = np.r_[i, i], np.r_[(i + 1) % n, (i - 1) % n]
    return sps.csr_matrix((np.ones(2 * n), (rows, cols)), shape=(n, n))


@pytest.mark.parametrize("mode", ["moran", "geary"])
def test_spatial_autocorr_two_tailed(dummy_adata: AnnData, mode: str):
    """``two_tailed`` doubles every p-value, capped at 1."""
    kw = {"mode": mode, "copy": True, "rng": 0, "n_perms": 50, "corr_method": None}
    one = spatial_autocorr(dummy_adata, two_tailed=False, **kw)
    two = spatial_autocorr(dummy_adata, two_tailed=True, **kw).loc[one.index]
    for col in ("pval_norm", "pval_sim", "pval_z_sim"):
        np.testing.assert_allclose(two[col], np.minimum(2 * one[col], 1), rtol=1e-12, err_msg=col)
    if mode == "moran":
        assert (two["pval_sim"] == 1).any()  # the cap is exercised


@pytest.mark.parametrize(("mode", "stat"), [("moran", "I"), ("geary", "C")])
def test_spatial_autocorr_far_tail_and_degenerate_null(mode: str, stat: str):
    """A strongly autocorrelated feature keeps a p-value above 0, and a feature whose permutations all
    score alike gets no z-test."""
    import scipy.sparse as sps
    from scipy import stats

    n = 400
    X = np.zeros((n, 2))
    X[:, 0] = np.sin(np.arange(n) * 2 * np.pi / n)  # smooth along the ring: z far above 8.3
    X[5, 1] = 4.0  # one non-zero cell of a regular graph: every permutation gives the same score
    adata = AnnData(sps.csr_matrix(X))
    adata.var_names = ["smooth", "solo"]
    adata.obsp[Key.obsp.spatial_conn()] = _ring_graph(n)

    df = spatial_autocorr(adata, mode=mode, n_perms=20, rng=0, copy=True)
    expected = -1 / (n - 1) if mode == "moran" else 1.0
    z = np.abs(df.loc["smooth", stat] - expected) / np.sqrt(df.loc["smooth", "var_norm"])
    assert 8.3 < z < 37
    assert df.loc["smooth", "pval_norm"] > 0
    np.testing.assert_allclose(df.loc["smooth", "pval_norm"], stats.norm.sf(z), rtol=1e-6)
    assert df.loc["solo", "var_sim"] == 0
    assert np.isnan(df.loc["solo", "pval_z_sim"])


@pytest.mark.parametrize("n_perms", [None, 20])
def test_spatial_autocorr_constant_feature(dummy_adata: AnnData, n_perms: int | None):
    """A constant feature warns and gets NaN p-values, and the correction of the others leaves it out."""
    dummy_adata.X[:, 0] = 1.0
    const = dummy_adata.var_names[0]
    with pytest.warns(UserWarning, match=r"^1 variables were constant or contain NaN"):
        df = spatial_autocorr(dummy_adata, n_perms=n_perms, rng=0, copy=True)

    pval_cols = [c for c in df.columns if "pval" in c]
    assert df.loc[const, ["I", *pval_cols]].isna().all()
    assert df.drop(index=const)[pval_cols].notna().all().all()


@pytest.mark.parametrize("fmt", ["csc", "dense"])
def test_spatial_autocorr_graph_format(dummy_adata: AnnData, fmt: str):
    """CSC and dense graphs give the CSR result, and row normalization leaves the caller's graph alone."""
    key = Key.obsp.spatial_conn()
    kw = {"mode": "moran", "copy": True, "rng": 42, "n_perms": 50}
    other = dummy_adata.copy()
    other.obsp[key] = other.obsp[key].tocsc() if fmt == "csc" else other.obsp[key].toarray()
    before = other.obsp[key].copy()

    assert_frame_equal(spatial_autocorr(other, **kw), spatial_autocorr(dummy_adata, **kw))
    after = other.obsp[key]
    np.testing.assert_array_equal(*(g.toarray() if fmt == "csc" else g for g in (after, before)))


def test_spatial_autocorr_off_main_thread(dummy_adata: AnnData):
    """Called from a worker thread, the computation runs serially there and gives the same result."""
    from concurrent.futures import ThreadPoolExecutor

    kw = {"copy": True, "rng": 42, "n_perms": 50}
    with ThreadPoolExecutor(1) as pool:
        df = pool.submit(spatial_autocorr, dummy_adata, **kw).result()
    assert_frame_equal(df, spatial_autocorr(dummy_adata, **kw))
