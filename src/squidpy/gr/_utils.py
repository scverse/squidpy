"""Graph utilities."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
from anndata import AnnData
from anndata.utils import make_index_unique
from fast_array_utils.types import CSBase
from pandas import CategoricalDtype, Series
from pandas.api.types import infer_dtype
from scanpy import logging as logg
from scipy.sparse import csc_matrix, csr_matrix, issparse, spmatrix
from spatialdata import SpatialData

from squidpy._compat import ArrayView, SparseCSCView, SparseCSRView
from squidpy._docs import d
from squidpy._utils import NDArrayA
from squidpy._validators import assert_non_empty_sequence


def extract_adata_if_sdata(adata: AnnData | SpatialData, *, table_key: str | None = None) -> AnnData:
    """Resolve a :class:`~spatialdata.SpatialData` to an :class:`~anndata.AnnData`.

    If *adata* is already an :class:`~anndata.AnnData` it is returned as-is.
    When a :class:`~spatialdata.SpatialData` is passed, *table_key* is required
    and looked up via ``sdata.tables[table_key]``.

    Parameters
    ----------
    adata
        An :class:`~anndata.AnnData` or :class:`~spatialdata.SpatialData`.
    table_key
        Key in :attr:`spatialdata.SpatialData.tables` where the table is stored.
        Only used when *adata* is a :class:`~spatialdata.SpatialData`.

    Returns
    -------
    The resolved :class:`~anndata.AnnData`.
    """
    if isinstance(adata, SpatialData):
        if table_key is None:
            raise TypeError("missing required keyword-only argument: 'table_key'")
        if table_key not in adata.tables:
            raise ValueError(
                f"Table {table_key!r} not found in SpatialData. Available tables: {list(adata.tables.keys())}"
            )
        return adata.tables[table_key]
    return adata


def _assert_categorical_obs(adata: AnnData, *, key: str) -> None:
    if key not in adata.obs:
        raise KeyError(f"Cluster key `{key}` not found in `adata.obs`.")

    if not isinstance(adata.obs[key].dtype, CategoricalDtype):
        raise TypeError(f"Expected `adata.obs[{key!r}]` to be `categorical`, found `{infer_dtype(adata.obs[key])}`.")


def _assert_connectivity_key(adata: AnnData, *, key: str) -> None:
    if key not in adata.obsp:
        key_added = key.replace("_connectivities", "")
        raise KeyError(
            f"Spatial connectivity key `{key}` not found in `adata.obsp`. "
            f"Please run `squidpy.gr.spatial_neighbors(..., key_added={key_added!r})` first."
        )


def _as_canonical_csr(adj: Any, *, key: str) -> CSBase:
    """Coerce a connectivity graph to canonical CSR without stored zeros, copying before mutating."""
    if not issparse(adj):
        raise TypeError(f"Expected `adata.obsp[{key!r}]` to be a sparse matrix, found `{type(adj).__name__}`.")
    # CSC has `indices`/`indptr` too, but column-wise: without this the counts come out transposed
    adj = adj.tocsr()
    # The kernels count every stored entry as an edge, so drop stored zeros and merge duplicates.
    # Copy first: `tocsr()` returns the caller's own matrix when it is already CSR.
    if not adj.has_canonical_format or (adj.data == 0).any():
        adj = adj.copy()
        adj.sum_duplicates()
        adj.eliminate_zeros()
    return adj


def _assert_spatial_basis(adata: AnnData, *, key: str) -> None:
    if key not in adata.obsm:
        raise KeyError(f"Spatial basis `{key}` not found in `adata.obsm`.")


def _save_data(adata: AnnData, *, attr: str, key: str, data: Any, prefix: bool = True, time: Any | None = None) -> None:
    obj = getattr(adata, attr)
    obj[key] = data

    if prefix:
        logg.info(f"Adding `adata.{attr}[{key!r}]`")
    else:
        logg.info(f"       `adata.{attr}[{key!r}]`")
    if time is not None:
        logg.info("Finish", time=time)


def _extract_expression(
    adata: AnnData, *, genes: Sequence[str] | None = None, use_raw: bool = False, layer: str | None = None
) -> tuple[NDArrayA | spmatrix, Sequence[str]]:
    if use_raw and adata.raw is None:
        logg.warning("AnnData object has no attribute `raw`. Setting `use_raw=False`")
        use_raw = False

    if genes is None and "highly_variable" in adata.var:
        # should we use `adata.raw.var["highly_variable"]` if `use_raw=True`?
        genes = adata.var_names.values[adata.var["highly_variable"].values]

    if use_raw:
        genes = list(set(adata.raw.var_names) & set(genes))  # type: ignore[arg-type]
        genes = assert_non_empty_sequence(genes, name="genes")
        res = adata.raw[:, genes].X
    else:
        genes = assert_non_empty_sequence(genes, name="genes")

        if layer is None:
            res = adata[:, genes].X
        elif layer not in adata.layers:
            raise KeyError(f"Layer `{layer}` not found in `adata.layers`.")
        else:
            res = adata[:, genes].layers[layer]
            if isinstance(res, AnnData):
                res = res.X
            elif not isinstance(res, np.ndarray | spmatrix):
                raise TypeError(f"Invalid expression type `{type(res).__name__}`.")

    # handle views
    if isinstance(res, ArrayView):
        return np.asarray(res), genes
    if isinstance(res, SparseCSRView | SparseCSCView):
        mro = type(res).mro()
        if csr_matrix in mro:
            return csr_matrix(res), genes
        if csc_matrix in mro:
            return csc_matrix(res), genes
        raise TypeError(f"Unable to handle type `{type(res)}`.")

    return res, genes


@contextmanager
@d.dedent
def _genesymbols(
    adata: AnnData,
    *,
    key: str | None = None,
    use_raw: bool = False,
    make_unique: bool = False,
) -> AnnData:
    """
    Set gene names from a column in :attr:`anndata.AnnData.var`.

    Parameters
    ----------
    %(adata)s
    key
        Key in :attr:`anndata.AnnData.var` where the gene symbols are stored. If `None`, this operation is a no-op.
    use_raw
        Whether to change the gene names in :attr:`anndata.AnnData.raw`.
    make_unique
        Whether to make the newly assigned gene names unique.
    Yields
    ------
    The same ``adata`` with modified :attr:`anndata.AnnData.var_names`, depending on ``use_raw``.
    """

    def key_present() -> bool:
        if use_raw:
            if adata.raw is None:
                raise AttributeError("No `.raw` attribute found. Try specifying `use_raw=False`.")
            return key in adata.raw.var
        return key in adata.var

    if key is None:
        yield adata
    elif not key_present():
        raise KeyError(f"Unable to find gene symbols in `adata.{'raw.' if use_raw else ''}var[{key!r}]`.")
    else:
        adata_orig = adata
        if use_raw:
            adata = adata.raw

        var_names = adata.var_names.copy()
        try:
            # TODO(michalk8): doesn't update varm (niche)
            adata.var.index = make_index_unique(adata.var[key]) if make_unique else adata.var[key]
            yield adata_orig
        finally:
            # in principle we assume the callee doesn't change the index
            # otherwise, would need to check whether it has been changed and add an option to determine what to do
            adata.var.index = var_names


def _group_offsets(cats: Series) -> tuple[NDArrayA, NDArrayA]:
    """Group a categorical into a CSR-like ``(offsets, members)`` pair, in category order.

    ``members[offsets[g]:offsets[g + 1]]`` holds the ascending row positions of category ``g``.
    Unused categories are empty; rows with a missing label join no group.
    """
    # pandas' grouper beats argsort on the codes, and unlike it tolerates missing labels
    per_group = cats.groupby(cats, observed=False).indices
    members = [np.asarray(per_group.get(c, ()), dtype=np.int64) for c in cats.cat.categories]
    offsets = np.concatenate(([0], np.cumsum([len(m) for m in members]))).astype(np.int64)
    return offsets, np.concatenate(members) if members else np.empty(0, dtype=np.int64)
