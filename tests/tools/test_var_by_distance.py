from __future__ import annotations

import numpy as np
import pytest
from anndata import AnnData

from squidpy.tl import var_by_distance


@pytest.fixture()
def adata_custom_spatial() -> AnnData:
    adata = AnnData(np.ones((4, 1)))
    adata.obs_names = ["cell_3", "cell_1", "cell_4", "cell_2"]
    adata.obs["cluster"] = ["anchor", "other", "other", "other"]
    adata.obs["sample"] = "sample_1"
    adata.obsm["custom_spatial"] = np.array([[10.0, 10.0], [13.0, 14.0], [16.0, 18.0], [10.0, 30.0]])
    return adata


class TestVarDist:
    def test_custom_spatial_key_without_default(self, adata_custom_spatial: AnnData):
        df = var_by_distance(
            adata_custom_spatial,
            groups="anchor",
            cluster_key="cluster",
            spatial_key="custom_spatial",
            copy=True,
        )

        np.testing.assert_allclose(df["anchor_raw"], [0.0, 5.0, 10.0, 20.0])
        assert df.index.equals(adata_custom_spatial.obs_names)

    @pytest.mark.parametrize("groups", ["anchor", [[10.0, 10.0]]])
    def test_custom_spatial_key_overrides_default(self, adata_custom_spatial: AnnData, groups):
        # Different anchor positions catch reading either observations or anchors from the default key.
        adata_custom_spatial.obsm["spatial"] = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])
        df = var_by_distance(
            adata_custom_spatial,
            groups=groups,
            cluster_key="cluster" if isinstance(groups, str) else None,
            library_key="sample",
            spatial_key="custom_spatial",
            copy=True,
        )

        column = "anchor_raw" if isinstance(groups, str) else "custom_anchor_raw"
        np.testing.assert_allclose(df[column], [0.0, 5.0, 10.0, 20.0])
        assert df.index.equals(adata_custom_spatial.obs_names)

    @pytest.mark.parametrize("cluster_key", [None, "cluster"])
    @pytest.mark.parametrize("library_key", [None, "sample"])
    def test_coordinate_anchor(self, adata_custom_spatial: AnnData, cluster_key: str | None, library_key: str | None):
        df = var_by_distance(
            adata_custom_spatial,
            groups=[[10.0, 10.0]],
            cluster_key=cluster_key,
            library_key=library_key,
            spatial_key="custom_spatial",
            copy=True,
        )

        annotation_columns = [key for key in (cluster_key, library_key) if key is not None]
        assert df.columns.tolist() == [*annotation_columns, "custom_anchor", "custom_anchor_raw"]
        np.testing.assert_allclose(df["custom_anchor_raw"], [0.0, 5.0, 10.0, 20.0])
        assert df.index.equals(adata_custom_spatial.obs_names)

    def test_custom_spatial_key_nan_alignment(self, adata_custom_spatial: AnnData):
        adata_custom_spatial.obsm["spatial"] = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])
        adata_custom_spatial.obsm["custom_spatial"][1] = np.nan
        df = var_by_distance(
            adata_custom_spatial,
            groups="anchor",
            cluster_key="cluster",
            spatial_key="custom_spatial",
            copy=True,
        )

        np.testing.assert_allclose(df["anchor_raw"], [0.0, np.nan, 10.0, 20.0])
        assert df.index.equals(adata_custom_spatial.obs_names)
        assert np.isnan(df.loc["cell_1", "anchor"])

    @pytest.mark.parametrize("groups", ["Endothelial", ["Endothelial", "Epithelial", "Fibroblast"]])
    @pytest.mark.parametrize("cluster_key", ["Cluster"])
    @pytest.mark.parametrize("covariates", ["category", ["category", "cell_size"], None])
    @pytest.mark.parametrize("library_key", ["point"])
    def test_design_matrix_several_slides(
        self,
        adata_mibitof: AnnData,
        groups: str | list[str],
        cluster_key: str,
        library_key: str | None,
        covariates: str | list[str] | None,
    ):
        df = var_by_distance(
            adata_mibitof,
            cluster_key=cluster_key,
            groups=groups,
            library_key=library_key,
            covariates=covariates,
            copy=True,
        )

        if not isinstance(groups, list):
            groups = [groups]
        if not isinstance(covariates, list) and covariates is not None:
            covariates = [covariates]
        n_covariates = len(covariates) if covariates is not None else 0
        slides = 1 if isinstance(library_key, str) else 0

        assert len(df) == adata_mibitof.n_obs  # correct amount of rows
        assert len(df.columns) == 1 + 2 * len(groups) + slides + n_covariates  # correct amount of columns

        for anchor in groups:
            assert df[anchor].min() == 0 and df[anchor].max() <= 1  # correct normalized range
        assert df.Cluster.dtype.name == "category"  # correct dtype

        if library_key is not None:
            assert df[library_key].nunique() > 1  # more than one slide

        if covariates is not None:
            assert df[covariates].equals(
                adata_mibitof.obs[covariates]
            )  # covariate column in design matrix match covariate column in .obs

        for anchor in groups:
            anchor_ids_adata = adata_mibitof.obs.index[adata_mibitof.obs[cluster_key] == anchor].tolist()
            anchor_ids_design_matrix = df.index[df["Cluster"] == anchor].tolist()
            zero_dist_ids = df.index[df[f"{anchor}_raw"] == 0.0].tolist()
            nan_ids = df.index[df[anchor].isna()].tolist()

            assert anchor_ids_adata == anchor_ids_design_matrix  # anchor point indices match before and after
            assert anchor_ids_adata == zero_dist_ids  # anchor point indices have zero values in anchor_raw column
            assert (
                nan_ids <= zero_dist_ids
            )  # zero value indices must be subset of indices with NaN values in anchor column

    def test_normalization_is_per_slide(self, adata_mibitof: AnnData):
        """Each slide is scaled to its own maximum distance, so every slide reaches a normalized distance of 1.

        This is what makes distances comparable across slides; a regression to global (cross-slide)
        normalization would leave the slide with the smaller maximum below 1.
        """
        cluster_key, library_key, anchor = "Cluster", "point", "Endothelial"
        df = var_by_distance(adata_mibitof, cluster_key=cluster_key, groups=anchor, library_key=library_key, copy=True)

        per_slide_max = df.groupby(library_key, observed=True)[anchor].max().dropna()
        assert len(per_slide_max) > 1  # more than one slide contributes
        assert np.allclose(per_slide_max.to_numpy(), 1.0)  # every slide stretched to exactly 1

        # raw distances are untouched, on different per-slide scales (not all 1)
        raw_max = df.groupby(library_key, observed=True)[f"{anchor}_raw"].max().dropna()
        assert not np.allclose(raw_max.to_numpy(), 1.0)

    @pytest.mark.parametrize("groups", ["Spinal cord"])
    @pytest.mark.parametrize("cluster_key", ["celltype_mapped_refined"])
    @pytest.mark.parametrize("library_key", [None])
    def test_design_matrix_single_slide(
        self,
        adata_seqfish: AnnData,
        groups: str,
        cluster_key: str,
        library_key: str | None,
    ):
        df = var_by_distance(adata_seqfish, groups=groups, cluster_key=cluster_key, library_key=library_key, copy=True)

        assert len(df) == adata_seqfish.n_obs  # correct amount of rows
        assert len(df.columns) == len([groups]) * 2 + len([cluster_key])  # correct amount of columns

        anchor_ids = adata_seqfish.obs.index[adata_seqfish.obs[cluster_key] == groups]
        nan_ids = df.index[df[groups].isna()]

        assert anchor_ids.equals(nan_ids)  # nan ids match anchor point ids
