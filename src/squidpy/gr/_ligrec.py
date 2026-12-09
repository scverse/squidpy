"""Permutation test function as described in CellPhoneDB 2.0."""

from __future__ import annotations

from abc import ABC
from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from anndata import AnnData
from numba import njit, prange
from numba.typed import List
from numba_progress import ProgressBar
from numpy.typing import NDArray
from scanpy import logging as logg
from scipy.sparse import csc_matrix
from spatialdata import SpatialData

from squidpy._compat import old_positionals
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
)
from squidpy._validators import assert_positive, check_tuple_needles, normalize_choice
from squidpy.gr._utils import (
    _assert_categorical_obs,
    _genesymbols,
    _save_data,
    extract_adata_if_sdata,
)

__all__ = ["ligrec", "PermutationTest"]

type StrSeq = Sequence[str]
type SeqTuple = Sequence[tuple[str, str]]
type Interaction_t = pd.DataFrame | Mapping[str, StrSeq] | StrSeq | tuple[StrSeq, StrSeq] | SeqTuple

type Cluster_t = StrSeq | tuple[StrSeq, StrSeq] | SeqTuple

SOURCE = "source"
TARGET = "target"


class TempResult(NamedTuple):
    """Result of the permutation analysis, both of shape ``(n_interactions, n_interaction_clusters)``."""

    means: NDArray[np.float64]
    """Mean of the two interacting means, `0` where either of them is `0`."""
    pvalues: NDArray[np.float64]
    """Fraction of permutations scoring above the observed statistic, `NaN` where not tested."""


def _fdr_correct(
    pvals: pd.DataFrame,
    corr_method: str,
    corr_axis: Literal["interactions", "clusters"],
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Correct p-values for FDR along specific axis in ``pvals``."""
    from pandas.core.arrays.sparse import SparseArray
    from statsmodels.stats.multitest import multipletests

    def fdr(pvals: pd.Series) -> SparseArray:
        _, qvals, _, _ = multipletests(
            np.nan_to_num(pvals.values, copy=True, nan=1.0),
            method=corr_method,
            alpha=alpha,
            is_sorted=False,
            returnsorted=False,
        )
        qvals[np.isnan(pvals.values)] = np.nan

        return SparseArray(qvals, dtype=qvals.dtype, fill_value=np.nan)

    corr_axis = normalize_choice(corr_axis, ("interactions", "clusters"), name="corr_axis")

    if corr_axis == "clusters":
        # clusters are in columns
        pvals = pvals.apply(fdr)
    elif corr_axis == "interactions":
        pvals = pvals.T.apply(fdr).T
    else:
        raise NotImplementedError(f"FDR correction for `{corr_axis}` is not implemented.")

    return pvals


@d.get_full_description(base="PT")
@d.get_sections(base="PT", sections=["Parameters"])
@d.dedent
class PermutationTestABC(ABC):
    """
    Class for receptor-ligand interaction testing.

    The expected workflow is::

        pt = PermutationTest(adata).prepare()
        res = pt.test("clusters")

    Parameters
    ----------
    %(adata)s
    use_raw
        Whether to access :attr:`anndata.AnnData.raw`.
    """

    def __init__(self, adata: AnnData, use_raw: bool = True):
        if not isinstance(adata, AnnData):
            raise TypeError(f"Expected `adata` to be of type `anndata.AnnData`, found `{type(adata).__name__}`.")
        if not adata.n_obs:
            raise ValueError("No cells are in `adata.obs_names`.")
        if not adata.n_vars:
            raise ValueError("No genes are in `adata.var_names`.")

        self._adata = adata
        if use_raw:
            if adata.raw is None:
                raise AttributeError("No `.raw` attribute found. Try specifying `use_raw=False`.")
            if adata.raw.n_obs != adata.n_obs:
                raise ValueError(f"Expected `{adata.n_obs}` cells in `.raw` object, found `{adata.raw.n_obs}`.")
            adata = adata.raw

        self._data = pd.DataFrame.sparse.from_spmatrix(
            csc_matrix(adata.X), index=adata.obs_names, columns=adata.var_names
        ).fillna(0.0)

        self._interactions: pd.DataFrame | None = None
        self._filtered_data: pd.DataFrame | None = None

    @d.get_full_description(base="PT_prepare")
    @d.get_sections(base="PT_prepare", sections=["Parameters", "Returns"])
    @inject_docs(src=SOURCE, tgt=TARGET)
    def prepare(self, interactions: Interaction_t, complex_policy: Literal["min", "all"] = "min") -> PermutationTestABC:
        """
        Prepare self for running the permutation test.

        Parameters
        ----------
        interactions
            Interaction to test. The type can be one of:

                - :class:`pandas.DataFrame` - must contain at least 2 columns named `{src!r}` and `{tgt!r}`.
                - :class:`dict` - dictionary with at least 2 keys named `{src!r}` and `{tgt!r}`.
                - :class:`typing.Sequence` - Either a sequence of :class:`str`, in which case all combinations are
                  produced, or a sequence of :class:`tuple` of 2 :class:`str` or a :class:`tuple` of 2 sequences.

            If `None`, the interactions are extracted from :doc:`omnipath <omnipath:api>`. Protein complexes can be specified by
            delimiting the components with `'_'`, such as `'alpha_beta_gamma'`.
        complex_policy
            Policy on how to handle complexes. Valid options are:

                - `'min'` - select the gene with the minimum average expression over all cells, once per
                  complex. Note that :cite:`cellphonedb` instead takes the minimum per cluster and per
                  permutation, so means and p-values of complexes can differ.
                - `'all'` - select all possible combinations between `{src!r}` and `{tgt!r}` complexes.

        Returns
        -------
        Sets the following attributes and returns :attr:`self`:

            - :attr:`interactions` - filtered interactions whose `{src!r}` and `{tgt!r}` are both in the data.
        """
        complex_policy = normalize_choice(complex_policy, ("min", "all"), name="complex_policy")

        if isinstance(interactions, Mapping):
            interactions = pd.DataFrame(interactions)

        if isinstance(interactions, pd.DataFrame):
            if SOURCE not in interactions.columns:
                raise KeyError(f"Column `{SOURCE!r}` is not in `interactions`.")
            if TARGET not in interactions.columns:
                raise KeyError(f"Column `{TARGET!r}` is not in `interactions`.")

            self._interactions = interactions.copy()
        elif isinstance(interactions, Iterable):
            interactions = tuple(interactions)
            if not len(interactions):
                raise ValueError("No interactions were specified.")

            if isinstance(interactions[0], str):
                interactions = list(product(interactions, repeat=2))
            elif len(interactions) == 2:
                interactions = tuple(zip(*interactions, strict=False))

            if not all(len(i) == 2 for i in interactions):
                raise ValueError("Not all interactions are of length `2`.")

            self._interactions = pd.DataFrame(interactions, columns=[SOURCE, TARGET])
        else:
            raise TypeError(
                f"Expected either a `pandas.DataFrame`, `dict` or `iterable`, found `{type(interactions).__name__}`"
            )
        if TYPE_CHECKING:
            assert isinstance(self.interactions, pd.DataFrame)

        if self.interactions.empty:
            raise ValueError("The interactions are empty")

        # first uppercase, then drop duplicates
        self._data.columns = self._data.columns.str.upper()
        self.interactions[SOURCE] = self.interactions[SOURCE].str.upper()
        self.interactions[TARGET] = self.interactions[TARGET].str.upper()

        logg.debug("DEBUG: Removing duplicate interactions")
        self.interactions.dropna(subset=(SOURCE, TARGET), inplace=True, how="any")
        self.interactions.drop_duplicates(subset=(SOURCE, TARGET), inplace=True, keep="first")

        logg.debug("DEBUG: Removing duplicate genes in the data")
        n_genes_prior = self._data.shape[1]
        self._data = self._data.loc[:, ~self._data.columns.duplicated()]
        if self._data.shape[1] != n_genes_prior:
            logg.warning(f"Removed `{n_genes_prior - self._data.shape[1]}` duplicate gene(s)")

        self._filter_interactions_complexes(complex_policy)
        self._filter_interactions_by_genes()
        self._trim_data()

        # this is necessary because of complexes
        self.interactions.drop_duplicates(subset=(SOURCE, TARGET), inplace=True, keep="first")

        return self

    @d.get_full_description(base="PT_test")
    @d.get_sections(base="PT_test", sections=["Parameters"])
    @d.dedent
    @inject_docs(src=SOURCE, tgt=TARGET)
    @deprecated_params({"numba_parallel": "1.10.0", "backend": "1.10.0"})
    @deprecated_randomness_param
    def test(
        self,
        cluster_key: str,
        *,
        clusters: Cluster_t | None = None,
        n_perms: int = 1000,
        threshold: float = 0.01,
        rng: SeedLike | RNGLike | None = None,
        corr_method: str | None = None,
        corr_axis: Literal["interactions", "clusters"] = "interactions",
        alpha: float = 0.05,
        copy: bool = False,
        key_added: str | None = None,
        n_jobs: int | None = None,
        show_progress_bar: bool = True,
    ) -> Mapping[str, pd.DataFrame] | None:
        """
        Perform the permutation test as described in :cite:`cellphonedb`.

        Parameters
        ----------
        %(cluster_key)s
        clusters
            Clusters from :attr:`anndata.AnnData.obs` ``['{{cluster_key}}']``. Can be specified either as a sequence
            of :class:`tuple` or just a sequence of cluster names, in which case all combinations considered.
        %(n_perms)s
        threshold
            Do not perform permutation test if any of the interacting components is being expressed
            in less than ``threshold`` percent of cells within a given cluster.
        %(rng)s
        %(corr_method)s
        corr_axis
            Axis over which to perform the FDR correction. Only used when ``corr_method != None``. Valid options are:

                - `'interactions'` - correct interactions by performing FDR correction across the clusters.
                - `'clusters'` - correct clusters by performing FDR correction across the interactions.
        alpha
            Significance level for FDR correction. Only used when ``corr_method != None``.
        %(copy)s
        key_added
            Key in :attr:`anndata.AnnData.uns` where the result is stored if ``copy = False``.
            If `None`, ``'{{cluster_key}}_ligrec'`` will be used.
        n_jobs
            Number of numba threads used for the permutations. Peak memory grows linearly with it.
            If `None`, numba's default thread count (usually all cores) is used; negative values
            count down from the maximum.
        %(show_progress_bar)s

        Returns
        -------
        %(ligrec_test_returns)s
        """
        assert_positive(n_perms, name="n_perms")
        _assert_categorical_obs(self._adata, key=cluster_key)

        if corr_method is not None:
            corr_axis = normalize_choice(corr_axis, ("interactions", "clusters"), name="corr_axis")

        if len(self._adata.obs[cluster_key].cat.categories) <= 1:
            raise ValueError(
                f"Expected at least `2` clusters, found `{len(self._adata.obs[cluster_key].cat.categories)}`."
            )
        if TYPE_CHECKING:
            assert isinstance(self.interactions, pd.DataFrame)
            assert isinstance(self._filtered_data, pd.DataFrame)

        interactions = self.interactions[[SOURCE, TARGET]]
        self._filtered_data["clusters"] = self._adata.obs.copy()[cluster_key].astype("string").astype("category").values

        if clusters is None:
            clusters = list(map(str, self._adata.obs[cluster_key].cat.categories))
        if all(isinstance(c, str) for c in clusters):
            clusters = list(product(clusters, repeat=2))  # type: ignore[assignment]
        clusters = sorted(
            check_tuple_needles(
                clusters,  # type: ignore[arg-type]
                self._filtered_data["clusters"].cat.categories,
                msg="Invalid cluster `{0!r}`.",
                reraise=True,
            )
        )
        clusters_flat = list({c for cs in clusters for c in cs})

        data = self._filtered_data.loc[np.isin(self._filtered_data["clusters"], clusters_flat), :]
        data["clusters"] = data["clusters"].cat.remove_unused_categories()
        cat = data["clusters"].cat

        cluster_mapper = dict(zip(cat.categories, range(len(cat.categories)), strict=False))
        gene_mapper = dict(zip(data.columns[:-1], range(len(data.columns) - 1), strict=False))  # -1 for 'clusters'

        data.columns = [gene_mapper[c] if c != "clusters" else c for c in data.columns]
        clusters_ = np.array([[cluster_mapper[c1], cluster_mapper[c2]] for c1, c2 in clusters], dtype=np.uint32)

        data["clusters"] = cat.rename_categories(cluster_mapper)
        # much faster than applymap (tested on 1M interactions)
        interactions_ = np.vectorize(lambda g: gene_mapper[g])(interactions.values)

        n_threads = get_n_numba_threads(n_jobs)
        start = logg.info(
            f"Running `{n_perms}` permutations on `{len(interactions)}` interactions "
            f"and `{len(clusters)}` cluster combinations using `{n_threads}` thread(s)"
        )
        analysis = _analysis(
            data,
            interactions_,
            clusters_,
            threshold=threshold,
            n_perms=n_perms,
            rng=np.random.default_rng(rng),
            n_jobs=n_threads,
            show_progress_bar=show_progress_bar,
        )
        index = pd.MultiIndex.from_frame(interactions, names=[SOURCE, TARGET])
        columns = pd.MultiIndex.from_tuples(clusters, names=["cluster_1", "cluster_2"])
        res: dict[str, pd.DataFrame] = {
            "means": pd.DataFrame(
                {c: pd.arrays.SparseArray(analysis.means[:, i], fill_value=0) for i, c in enumerate(columns)},
                index=index,
            ),
            "pvalues": pd.DataFrame(
                {c: pd.arrays.SparseArray(analysis.pvalues[:, i], fill_value=np.nan) for i, c in enumerate(columns)},
                index=index,
            ),
            "metadata": self.interactions[self.interactions.columns.difference([SOURCE, TARGET])],
        }
        res["metadata"].index = res["means"].index.copy()

        if corr_method is not None:
            logg.info(
                f"Performing FDR correction across the `{corr_axis}` using method `{corr_method}` at level `{alpha}`"
            )
            res["pvalues"] = _fdr_correct(res["pvalues"], corr_method, corr_axis, alpha=alpha)

        if copy:
            logg.info("Finish", time=start)
            return res

        _save_data(self._adata, attr="uns", key=Key.uns.ligrec(cluster_key, key_added), data=res, time=start)
        return None

    def _trim_data(self) -> None:
        """Subset genes :attr:`_data` to those present in interactions."""
        if TYPE_CHECKING:
            assert isinstance(self._data, pd.DataFrame)
            assert isinstance(self.interactions, pd.DataFrame)

        logg.debug("DEBUG: Removing genes not in any interaction")
        self._filtered_data = self._data.loc[:, list(set(self.interactions[SOURCE]) | set(self.interactions[TARGET]))]

    def _filter_interactions_by_genes(self) -> None:
        """Subset :attr:`interactions` to only those for which we have the data."""
        if TYPE_CHECKING:
            assert isinstance(self.interactions, pd.DataFrame)

        logg.debug("DEBUG: Removing interactions with no genes in the data")
        self._interactions = self.interactions[
            self.interactions[SOURCE].isin(self._data.columns) & self.interactions[TARGET].isin(self._data.columns)
        ]

        if self.interactions.empty:
            raise ValueError("After filtering by genes, no interactions remain.")

    @inject_docs(src=SOURCE, tgt=TARGET)
    def _filter_interactions_complexes(self, complex_policy: Literal["min", "all"]) -> None:
        """
        Filter the :attr:`interactions` by extracting genes from complexes.

        Parameters
        ----------
        complex_policy
            Policy on how to handle complexes. Valid options are:

                - `'min'` - select the gene with the minimum average expression over all cells, once per
                  complex. Note that :cite:`cellphonedb` instead takes the minimum per cluster and per
                  permutation, so means and p-values of complexes can differ.
                - `'all'` - select all possible combinations between `{src!r}` and `{tgt!r}` complexes.

        Returns
        -------
        Nothing, just updates the following fields:

            - :attr:`interactions` - filtered interactions whose `{src!r}` and `{tgt!r}` are both in the data.

        Note that for ``complex_policy='all'``, all pairwise comparisons within a complex are created,
        but no filtering happens at this stage - genes not present in the data are filtered at a later stage.
        """

        def find_min_gene_in_complex(_complex: str | None) -> str | None:
            # TODO(michalk8): how can this happen?
            if _complex is None:
                return None
            if "_" not in _complex:
                return _complex
            complexes = [c for c in _complex.split("_") if c in self._data.columns]
            if not len(complexes):
                return None
            if len(complexes) == 1:
                return complexes[0]

            df = self._data[complexes].mean()
            try:
                return str(df.index[df.argmin()])
            except ValueError as e:
                if "attempt to get argmin of an empty sequence" in str(e):
                    return str(df.index[0])
                else:
                    logg.error(e)

        if TYPE_CHECKING:
            assert isinstance(self._interactions, pd.DataFrame)
            assert isinstance(self.interactions, pd.DataFrame)

        if complex_policy == "min":
            logg.debug("DEBUG: Selecting genes from complexes based on minimum average expression")
            self.interactions[SOURCE] = self.interactions[SOURCE].apply(find_min_gene_in_complex)
            self.interactions[TARGET] = self.interactions[TARGET].apply(find_min_gene_in_complex)
        elif complex_policy == "all":
            logg.debug("DEBUG: Creating all gene combinations within complexes")
            src = self.interactions.pop(SOURCE).apply(lambda s: str(s).split("_")).explode()
            src.name = SOURCE
            tgt = self.interactions.pop(TARGET).apply(lambda s: str(s).split("_")).explode()
            tgt.name = TARGET

            self._interactions = pd.merge(self.interactions, src, how="left", left_index=True, right_index=True)
            self._interactions = pd.merge(self.interactions, tgt, how="left", left_index=True, right_index=True)
        else:
            raise NotImplementedError(f"Complex policy {complex_policy!r} is not implemented.")

    @property
    def interactions(self) -> pd.DataFrame | None:
        """The interactions."""  # noqa: D401
        return self._interactions

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__}"
            f"[n_interaction={len(self.interactions) if self.interactions is not None else None}]>"
        )

    def __str__(self) -> str:
        return repr(self)


@d.dedent
class PermutationTest(PermutationTestABC):
    """
    %(PT.full_desc)s

    Parameters
    ----------
    %(PT.parameters)s
    """  # noqa: D400

    @d.get_sections(base="PT_prepare_full", sections=["Parameters"])
    @d.dedent
    def prepare(
        self,
        interactions: Interaction_t | None = None,
        complex_policy: Literal["min", "all"] = "min",
        interactions_params: Mapping[str, Any] = MappingProxyType({}),
        transmitter_params: Mapping[str, Any] = MappingProxyType({"categories": "ligand"}),
        receiver_params: Mapping[str, Any] = MappingProxyType({"categories": "receptor"}),
        **_: Any,
    ) -> PermutationTest:
        """
        %(PT_prepare.full_desc)s

        Parameters
        ----------
        %(PT_prepare.parameters)s
        interactions_params
            Keyword arguments for :func:`omnipath.interactions.import_intercell_network` defining the interactions.
            These datasets from :cite:`omnipath` are used by default: `omnipath`, `pathwayextra`, `kinaseextra` and
            `ligrecextra`.
        transmitter_params
            Keyword arguments for :func:`omnipath.interactions.import_intercell_network` defining the transmitter
            side of intercellular connections.
        receiver_params
            Keyword arguments for :func:`omnipath.interactions.import_intercell_network` defining the receiver
            side of intercellular connections.

        Returns
        -------
        %(PT_prepare.returns)s
        """  # noqa: D400
        if interactions is None:
            from omnipath.interactions import import_intercell_network

            start = logg.info("Fetching interactions from `omnipath`")
            interactions = import_intercell_network(
                interactions_params=interactions_params,
                transmitter_params=transmitter_params,
                receiver_params=receiver_params,
            )
            if TYPE_CHECKING:
                assert isinstance(interactions, pd.DataFrame)

            logg.info(f"Fetched `{len(interactions)}` interactions\n    Finish", time=start)

            # we don't really care about these
            if SOURCE in interactions.columns:
                interactions.pop(SOURCE)
            if TARGET in interactions.columns:
                interactions.pop(TARGET)
            interactions.rename(
                columns={"genesymbol_intercell_source": SOURCE, "genesymbol_intercell_target": TARGET}, inplace=True
            )

            interactions[SOURCE] = interactions[SOURCE].str.replace("^COMPLEX:", "", regex=True)
            interactions[TARGET] = interactions[TARGET].str.replace("^COMPLEX:", "", regex=True)

        _ = super().prepare(interactions, complex_policy=complex_policy)
        return self


@d.dedent
@old_positionals(
    "cluster_key",
    "interactions",
    "complex_policy",
    "threshold",
    "corr_method",
    "corr_axis",
    "use_raw",
    "copy",
    "key_added",
    "gene_symbols",
)
@deprecated_params({"numba_parallel": "1.10.0", "backend": "1.10.0"})
@deprecated_randomness_param
def ligrec(
    adata: AnnData | SpatialData,
    *,
    cluster_key: str,
    interactions: Interaction_t | None = None,
    complex_policy: Literal["min", "all"] = "min",
    threshold: float = 0.01,
    corr_method: str | None = None,
    corr_axis: Literal["interactions", "clusters"] = "clusters",
    use_raw: bool = True,
    copy: bool = False,
    key_added: str | None = None,
    gene_symbols: str | None = None,
    n_perms: int = 1000,
    rng: SeedLike | RNGLike | None = None,
    clusters: Cluster_t | None = None,
    alpha: float = 0.05,
    n_jobs: int | None = None,
    show_progress_bar: bool = True,
    interactions_params: Mapping[str, Any] = MappingProxyType({}),
    transmitter_params: Mapping[str, Any] = MappingProxyType({"categories": "ligand"}),
    receiver_params: Mapping[str, Any] = MappingProxyType({"categories": "receptor"}),
    table_key: str | None = None,
) -> Mapping[str, pd.DataFrame] | None:
    """
    %(PT_test.full_desc)s

    Parameters
    ----------
    %(PT.parameters)s
    %(table_key)s
    %(PT_prepare_full.parameters)s
    %(PT_test.parameters)s
    gene_symbols
        Key in :attr:`anndata.AnnData.var` to use instead of :attr:`anndata.AnnData.var_names`.

    Returns
    -------
    %(ligrec_test_returns)s
    """  # noqa: D400
    adata = extract_adata_if_sdata(adata, table_key=table_key)
    with _genesymbols(adata, key=gene_symbols, use_raw=use_raw, make_unique=False):
        return (  # type: ignore[no-any-return]
            PermutationTest(adata, use_raw=use_raw)
            .prepare(
                interactions,
                complex_policy=complex_policy,
                interactions_params=interactions_params,
                transmitter_params=transmitter_params,
                receiver_params=receiver_params,
            )
            .test(
                cluster_key=cluster_key,
                clusters=clusters,
                n_perms=n_perms,
                threshold=threshold,
                rng=rng,
                corr_method=corr_method,
                corr_axis=corr_axis,
                alpha=alpha,
                copy=copy,
                key_added=key_added,
                n_jobs=n_jobs,
                show_progress_bar=show_progress_bar,
            )
        )


@njit(parallel=True, cache=True)
def _score_permutations(  # noqa: PLR0917, numba requires positional arguments
    data: NDArrayA,
    clustering: NDArrayA,
    rngs: list[np.random.Generator],
    inv_counts: NDArrayA,
    mean_obs: NDArrayA,
    interactions: NDArrayA,
    interaction_clusters: NDArrayA,
    valid: NDArrayA,
    progress: ProgressBar,
) -> NDArrayA:
    """Shuffle and score one permutation per RNG in ``rngs``; return accumulated p-value counts.

    ``rngs`` must be a :class:`numba.typed.List`, so that it can be indexed inside ``prange``.
    """
    n_perms = len(rngs)
    n_cells = data.shape[0]
    n_genes = data.shape[1]
    n_cls = mean_obs.shape[0]
    n_inter = interactions.shape[0]
    n_cpairs = interaction_clusters.shape[0]

    counts = np.zeros((n_inter, n_cpairs), dtype=np.int64)
    for p in prange(n_perms):
        perm = clustering.copy()
        # explicit int64 index: under prange the loop var is uint64 and indexing the typed list
        # would otherwise trigger a (harmless) uint64->int64 NumbaTypeSafetyWarning
        rngs[np.int64(p)].shuffle(perm)

        groups = np.zeros((n_cls, n_genes), dtype=np.float64)
        for cell in range(n_cells):
            cl = perm[cell]
            for g in range(n_genes):
                groups[cl, g] += data[cell, g]
        for k in range(n_cls):
            inv_c = inv_counts[k]
            for g in range(n_genes):
                groups[k, g] *= inv_c

        # this permutation's 0/1 indicators; the temporary is needed because numba only recognizes
        # whole-array in-place updates as a reduction - `counts[i, j] += 1` here would race instead
        local_counts = np.zeros((n_inter, n_cpairs), dtype=np.int64)
        for i in range(n_inter):
            rec = interactions[i, 0]
            lig = interactions[i, 1]
            for j in range(n_cpairs):
                if valid[i, j]:
                    a = interaction_clusters[j, 0]
                    b = interaction_clusters[j, 1]
                    shuf = groups[a, rec] + groups[b, lig]
                    obs = mean_obs[a, rec] + mean_obs[b, lig]
                    if shuf > obs:
                        local_counts[i, j] = 1
        counts += local_counts
        progress.update(1)

    return counts


@d.dedent
def _analysis(
    data: pd.DataFrame,
    interactions: NDArrayA,
    interaction_clusters: NDArrayA,
    *,
    rng: np.random.Generator,
    threshold: float = 0.1,
    n_perms: int = 1000,
    n_jobs: int = 1,
    show_progress_bar: bool = True,
) -> TempResult:
    """
    Run the analysis as described in :cite:`cellphonedb`.

    Parameters
    ----------
    data
        Array of shape `(n_cells, n_genes)`.
    interactions
        Array of shape `(n_interactions, 2)`.
    interaction_clusters
        Array of shape `(n_interaction_clusters, 2)`.
    threshold
        Percentage threshold for removing lowly expressed genes in clusters.
    %(n_perms)s
    %(rng)s
    n_jobs
        Number of numba threads to use. Each thread holds two `(n_interactions, n_interaction_clusters)`
        :class:`numpy.int64` arrays (its private reduction copy plus the per-permutation indicators),
        so peak memory grows linearly with it.
    show_progress_bar
        Whether to show the progress bar.

    Returns
    -------
    Tuple of the following format:

        - `'means'` - array of shape `(n_interactions, n_interaction_clusters)` containing the means.
        - `'pvalues'` - array of shape `(n_interactions, n_interaction_clusters)` containing the p-values.
    """
    # int cluster ids the kernel indexes `groups`/`mean_obs` rows with
    clustering = np.array(data["clusters"].values, dtype=np.int32)
    # densify gene columns to float64 so the kernel does pure float math (no sparse/mixed dtypes)
    data = data.astype({c: np.float64 for c in data.columns if c != "clusters"})
    groups = data.groupby("clusters", observed=True)

    mean_obs = groups.mean().values  # (n_clusters, n_genes)
    # see https://github.com/scverse/squidpy/pull/991#issuecomment-2888506296
    # for why we need to cast to int64 here
    mask = groups.apply(
        lambda c: ((c > 0).astype(np.int64).sum() / len(c)) >= threshold
    ).values  # (n_clusters, n_genes)

    # float sizes so `1.0 / max(...)` is a true reciprocal, not integer division that would zero the means
    cluster_sizes = groups.size().values.astype(np.float64)
    inv_counts = 1.0 / np.maximum(cluster_sizes, 1)

    # contiguous C-order float64 (n_cells, n_genes) for cache-friendly kernel access
    data_arr = np.array(data[data.columns.difference(["clusters"])].values, dtype=np.float64, order="C")

    # the kernel indexes with these, so keep the dtype in one place
    interactions_i32 = np.array(interactions, dtype=np.int32)
    clusters_i32 = np.array(interaction_clusters, dtype=np.int32)
    rec = interactions_i32[:, 0]
    lig = interactions_i32[:, 1]
    c1 = clusters_i32[:, 0]
    c2 = clusters_i32[:, 1]

    # all of shape (n_interactions, n_interaction_clusters), as are `valid` and the kernel's counts
    m_rec = mean_obs[c1, :][:, rec].T
    m_lig = mean_obs[c2, :][:, lig].T
    nonzero = (m_rec > 0) & (m_lig > 0)
    valid = nonzero & mask[c1, :][:, rec].T & mask[c2, :][:, lig].T
    res_means = np.where(nonzero, (m_rec + m_lig) / 2.0, 0.0)

    # one independent RNG per permutation; a numba typed list so the kernel can index it in prange
    rngs = List(rng.spawn(n_perms))

    # the whole permutation loop runs in a single numba call; ``n_jobs`` sets its thread count and
    # the kernel updates ``progress`` (a numba_progress proxy) once per permutation
    with (
        numba_threads(n_jobs),
        ProgressBar(total=n_perms, unit="permutation", disable=not show_progress_bar) as progress,
    ):
        pval_counts = _score_permutations(
            data_arr,
            clustering,
            rngs,
            inv_counts,
            mean_obs,
            interactions_i32,
            clusters_i32,
            valid,
            progress,
        )

    # float counts before dividing, so p-values are fractions and not truncated to 0
    pvalues = pval_counts.astype(np.float64) / n_perms
    pvalues[~valid] = np.nan

    return TempResult(means=res_means, pvalues=pvalues)
