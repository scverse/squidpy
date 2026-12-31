from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest
from anndata import AnnData
from scipy import sparse, stats
from sklearn.preprocessing import normalize
from statsmodels.stats.multitest import multipletests

from squidpy.gr import spatial_autocorr
from squidpy.gr._ppatterns import _g_moments, _geary_randomization_variance


def _fixture() -> AnnData:
    adata = AnnData(np.array([[0, 7], [0, 4], [0, 2], [0, 1], [1, 1], [6, 1]], dtype=float))
    # Directed weights, unequal degrees and an isolated vertex.
    graph = np.zeros((6, 6))
    graph[[0, 0, 1, 2, 3, 4, 4], [1, 2, 2, 3, 4, 0, 3]] = [1, 3, 2, 1, 1, 2, 3]
    adata.obsp["spatial_connectivities"] = sparse.csr_matrix(graph)
    return adata


def _all_geary_scores(x, w):
    y = x[np.array(list(permutations(range(len(x)))))]
    diffs = y[:, :, None] - y[:, None, :]
    return (len(x) - 1) * (w * diffs**2).sum((1, 2)) / (2 * w.sum() * ((x - x.mean()) ** 2).sum())


@pytest.mark.parametrize("storage", ["dense", "csr", "csc"])
@pytest.mark.parametrize("transform", [False, True])
@pytest.mark.parametrize("two_tailed", [False, True])
def test_randomization_against_exhaustive_permutations(storage, transform, two_tailed):
    adata = _fixture()
    w = adata.obsp["spatial_connectivities"].toarray()
    if transform:
        w = normalize(w, norm="l1")
    expected = np.array([_all_geary_scores(x, w) for x in adata.X.T])
    if storage != "dense":
        adata.X = getattr(sparse, storage + "_matrix")(adata.X)
    kw = {"mode": "geary", "transformation": transform, "two_tailed": two_tailed, "copy": True}
    result = spatial_autocorr(adata, geary_randomization=True, **kw).loc[adata.var_names]
    default = spatial_autocorr(adata, **kw).loc[adata.var_names]
    assert "pval_rand" not in default
    np.testing.assert_allclose(result[default.columns], default)
    np.testing.assert_allclose(result["C"], expected[:, 0])
    np.testing.assert_allclose(result["var_rand"], expected.var(axis=1))
    z = (expected[:, 0] - 1) / expected.std(axis=1)
    p = 2 * stats.norm.sf(abs(z)) if two_tailed else stats.norm.cdf(z)
    np.testing.assert_allclose(result["pval_rand"], p)
    np.testing.assert_allclose(result["pval_rand_fdr_bh"], multipletests(p, method="fdr_bh")[1])


def test_geary_variance_sums_duplicate_indices_without_mutating_input():
    w = _fixture().obsp["spatial_connectivities"]
    # Two entries in column 0 represent a single observation with value 3.
    vals = sparse.csr_matrix(([1.0, 2.0, 1.0], [0, 0, 4], [0, 3]), shape=(1, 6))
    original = vals.copy()
    expected = _all_geary_scores(np.array([3.0, 0, 0, 0, 1, 0]), w.toarray()).var()

    variance = _geary_randomization_variance(vals, _g_moments(w))

    np.testing.assert_allclose(variance, [expected])
    np.testing.assert_array_equal(vals.data, original.data)
    np.testing.assert_array_equal(vals.indices, original.indices)
    np.testing.assert_array_equal(vals.indptr, original.indptr)


def test_geary_variance_constant_features_in_sparse_matrix():
    adata = _fixture()
    w = adata.obsp["spatial_connectivities"]
    # The first zero row is empty, the second stores one explicit zero.
    zeros = sparse.csr_matrix(([0.0], [2], [0, 0, 1]), shape=(2, 6))
    vals = sparse.vstack([zeros, np.full((1, 6), 0.1), adata.X.T[:1]], format="csr")
    expected = _all_geary_scores(adata.X[:, 0], w.toarray()).var()

    with np.errstate(divide="raise", invalid="raise"):
        variance = _geary_randomization_variance(vals, _g_moments(w))

    np.testing.assert_allclose(variance, [np.nan, np.nan, np.nan, expected], equal_nan=True)


def test_geary_fixed_direction_and_zero_randomization_variance():
    adata = _fixture()
    adata.X = np.array([[1, 1], [0, 0], [0, 1], [0, 0], [0, 1], [0, 0]], dtype=float)
    adata.obsp["spatial_connectivities"] = sparse.csr_matrix(np.roll(np.eye(6), 1, axis=0))
    result = spatial_autocorr(adata, mode="geary", geary_randomization=True, copy=True).loc[adata.var_names]
    # A single 1 on a ring gives the identical score under every permutation.
    assert result["var_rand"].iloc[0] == 0
    assert np.isnan(result["pval_rand"].iloc[0])
    assert np.isnan(result["pval_rand_fdr_bh"].iloc[0])
    # Alternating 1, 0 is negative spatial autocorrelation. A test for positive
    # autocorrelation must not select the smaller tail post hoc.
    assert result["pval_rand"].iloc[1] > 0.9
    assert result["pval_rand_fdr_bh"].iloc[1] == result["pval_rand"].iloc[1]


def test_geary_invalid_graph_and_mode():
    adata = _fixture()
    with pytest.raises(ValueError, match="geary"):
        spatial_autocorr(adata, mode="moran", geary_randomization=True)
    with pytest.raises(ValueError, match="at least 4"):
        spatial_autocorr(adata[:3].copy(), mode="geary", geary_randomization=True)
    adata.obsp["spatial_connectivities"].setdiag(1)
    with pytest.raises(ValueError, match="diagonal"):
        spatial_autocorr(adata, mode="geary", geary_randomization=True)


@pytest.mark.parametrize("weight", [-1.0, np.nan, np.inf, 0.0])
def test_geary_invalid_weights(weight):
    adata = _fixture()
    adata.obsp["spatial_connectivities"].data[:] = weight
    with pytest.raises(ValueError, match="weights"):
        spatial_autocorr(adata, mode="geary", geary_randomization=True)


def test_geary_single_feature_and_integer_weights():
    adata = _fixture()
    w = adata.obsp["spatial_connectivities"].astype(int)
    adata.obsp["spatial_connectivities"] = w
    expected = _all_geary_scores(adata.X[:, 0], normalize(w.toarray(), norm="l1"))
    spatial_autocorr(adata, mode="geary", genes=adata.var_names[0], geary_randomization=True, corr_method=None)
    result = adata.uns["gearyC"]
    assert list(result.index) == [adata.var_names[0]]
    assert list(result.columns) == ["C", "pval_norm", "var_norm", "var_rand", "pval_rand"]
    np.testing.assert_allclose(result["C"], expected[0])
    np.testing.assert_allclose(result["var_rand"], expected.var())


def test_geary_all_zero_permutation_variances():
    adata = _fixture()
    adata.X = np.eye(6, 2)
    adata.obsp["spatial_connectivities"] = sparse.csr_matrix(np.roll(np.eye(6), 1, axis=0))
    result = spatial_autocorr(adata, mode="geary", geary_randomization=True, copy=True)
    assert (result["var_rand"] == 0).all()
    assert result[["pval_rand", "pval_rand_fdr_bh"]].isna().all().all()
