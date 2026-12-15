from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from pandas.testing import assert_frame_equal

from squidpy._constants._pkg_constants import Key
from squidpy.gr import sepal, spatial_neighbors_grid, spatial_neighbors_radius

UNS_KEY = "sepal_score"


def test_sepal_seq_par(adata: AnnData):
    """Check whether sepal results are the same for seq. and parallel computation."""
    spatial_neighbors_grid(adata)
    rng = np.random.default_rng(42)
    adata.var["highly_variable"] = rng.choice([True, False], size=adata.var_names.shape, p=[0.005, 0.995])

    sepal(adata, max_neighs=6)

    df = sepal(adata, max_neighs=6, copy=True)
    df_parallel = sepal(adata, max_neighs=6, copy=True, n_jobs=2)

    idx_df = df.index.values
    idx_adata = adata[:, adata.var.highly_variable.values].var_names.values

    assert UNS_KEY in adata.uns.keys()
    assert df.columns.shape == (1,)
    # test highly variable
    assert adata.uns[UNS_KEY].shape == df.shape
    # assert idx are sorted and contain same elements
    assert not np.array_equal(idx_df, idx_adata)
    np.testing.assert_array_equal(sorted(idx_df), sorted(idx_adata))
    # check parallel gives same results
    assert_frame_equal(df, df_parallel)


def test_sepal_square_seq_par(adata_squaregrid: AnnData):
    """Test sepal for square grid."""
    adata = adata_squaregrid
    spatial_neighbors_radius(adata, radius=1.0)
    rng = np.random.default_rng(42)
    adata.var["highly_variable"] = rng.choice([True, False], size=adata.var_names.shape)

    sepal(adata, max_neighs=4)
    df_parallel = sepal(adata, copy=True, max_neighs=4, n_jobs=2)

    idx_df = df_parallel.index.values
    idx_adata = adata[:, adata.var.highly_variable.values].var_names.values

    assert UNS_KEY in adata.uns.keys()
    assert df_parallel.columns.shape == (1,)
    # test highly variable
    assert adata.uns[UNS_KEY].shape == df_parallel.shape
    # assert idx are sorted and contain same elements
    assert not np.array_equal(idx_df, idx_adata)
    np.testing.assert_array_equal(sorted(idx_df), sorted(idx_adata))
    # check parallel gives same results
    assert_frame_equal(adata.uns[UNS_KEY], df_parallel)


def test_sepal_dense(adata: AnnData):
    """Check whether sepal results are identical for sparse and dense data."""
    spatial_neighbors_grid(adata)
    rng = np.random.default_rng(42)
    adata.var["highly_variable"] = rng.choice([True, False], size=adata.var_names.shape, p=[0.05, 0.95])

    # Compute sepal score for sparse data
    df_sparse = sepal(adata, max_neighs=6, copy=True)

    # Convert to dense and compute sepal score
    adata.X = adata.X.toarray()
    df_dense = sepal(adata, max_neighs=6, copy=True)

    # Assert results are identical
    assert_frame_equal(df_sparse, df_dense)


def _square_scores(adata: AnnData) -> pd.DataFrame:
    return sepal(adata, max_neighs=4, n_jobs=1, copy=True, show_progress_bar=False)


def test_sepal_stored_zeros(adata_squaregrid: AnnData):
    """Pruning a graph in place leaves explicit zeros behind; they are not edges, and must stay in ``adata.obsp``."""
    adata = adata_squaregrid
    spatial_neighbors_radius(adata, radius=1.0)
    adj = adata.obsp[Key.obsp.spatial_conn()]
    adj.data[0] = 0
    pruned = adj.copy()
    expected = adata.copy()
    expected.obsp[Key.obsp.spatial_conn()].eliminate_zeros()

    assert_frame_equal(_square_scores(adata), _square_scores(expected))
    np.testing.assert_array_equal(adata.obsp[Key.obsp.spatial_conn()].data, pruned.data)


def test_sepal_duplicate_entries_count_once(adata_squaregrid: AnnData):
    """scipy defines a repeated ``(i, j)`` as one edge, so it must not fill the free slot of a border node."""
    adata = adata_squaregrid
    spatial_neighbors_radius(adata, radius=1.0)
    expected = _square_scores(adata)

    adj = adata.obsp[Key.obsp.spatial_conn()]
    i = np.flatnonzero(np.diff(adj.indptr) == 3)[0]
    pos = adj.indptr[i]
    indptr = adj.indptr.copy()
    indptr[i + 1 :] += 1
    dup = sp.csr_matrix(
        (np.insert(adj.data, pos, adj.data[pos]), np.insert(adj.indices, pos, adj.indices[pos]), indptr),
        shape=adj.shape,
    )
    adata.obsp[Key.obsp.spatial_conn()] = dup.copy()

    assert_frame_equal(_square_scores(adata), expected)
    np.testing.assert_array_equal(adata.obsp[Key.obsp.spatial_conn()].indices, dup.indices)
