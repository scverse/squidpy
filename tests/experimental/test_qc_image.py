from __future__ import annotations

import copy

import numpy as np
import pytest
import spatialdata as sd
import spatialdata_plot as sdp
from spatialdata import get_extent
from spatialdata.models import Labels2DModel
from spatialdata.transformations import Translation, set_transformation

import squidpy as sq
from tests.conftest import PlotTester, PlotTesterMeta

_ = sdp

# Large tile size to keep tests fast (fewer tiles = less computation).
_FAST_TILE = (1000, 1000)


@pytest.fixture(scope="session")
def _sdata_hne_with_tissue():
    """Load the Visium H&E dataset once and pre-compute the tissue mask.

    The tissue mask is the most expensive setup step (~16 s).  Pre-computing
    it here and deepcopying per test avoids paying that cost repeatedly.
    """
    sdata = sq.datasets.visium_hne_sdata()
    sq.experimental.im.detect_tissue(sdata, image_key="hne", scale="scale0", inplace=True, new_labels_key="hne_tissue")
    return sdata


@pytest.fixture()
def sdata_hne(_sdata_hne_with_tissue):
    """Per-test deep copy so each test gets a fresh SpatialData with tissue mask."""
    return copy.deepcopy(_sdata_hne_with_tissue)


def test_qc_image_accepts_a_bare_metric_string(sdata_hne) -> None:
    """A single metric name, not wrapped in a list.

    `QCMetric` was a `StrEnum`, but the guard was `isinstance(m, QCMetric)`, which is False
    for the plain string the member compares equal to. So this raised `TypeError` while
    the docs advertised the string form.
    """
    sq.experimental.im.qc_image(sdata_hne, image_key="hne", tile_size=_FAST_TILE, metrics="tenengrad", progress=False)
    assert any("tenengrad" in name for name in sdata_hne.tables["qc_img_hne"].var_names)


@pytest.mark.parametrize(
    ("metrics", "match"),
    [(["not_a_metric"], r"Unknown metrics \['not_a_metric'\]"), (5, r"Unknown metrics \[5\]\. Available")],
    ids=["unknown_name", "not_iterable"],
)
def test_qc_image_names_the_unknown_metric(sdata_hne, metrics, match) -> None:
    with pytest.raises(ValueError, match=match):
        sq.experimental.im.qc_image(sdata_hne, image_key="hne", tile_size=_FAST_TILE, metrics=metrics, progress=False)


class TestQCImage(PlotTester, metaclass=PlotTesterMeta):
    def test_plot_calc_qc_image_hne(self, sdata_hne):
        """Test QC image overlay with a single sharpness metric."""
        sq.experimental.im.qc_image(
            sdata_hne,
            image_key="hne",
            tile_size=_FAST_TILE,
            metrics=["tenengrad"],
            progress=False,
        )

        (
            sdata_hne.pl.render_images()
            .pl.render_shapes("qc_img_hne_grid", color="qc_outlier", groups="True", palette="red", fill_alpha=1.0)
            .pl.show()
        )

    def test_plot_calc_qc_image_not_hne(self, sdata_hne):
        """Test QC image overlay with is_hne=False default metrics."""
        sq.experimental.im.qc_image(
            sdata_hne,
            image_key="hne",
            tile_size=_FAST_TILE,
            is_hne=False,
            metrics=None,
            progress=False,
        )

        (
            sdata_hne.pl.render_images()
            .pl.render_shapes("qc_img_hne_grid", color="qc_outlier", groups="True", palette="red", fill_alpha=1.0)
            .pl.show()
        )

    def test_plot_plot_qc_image(self, sdata_hne):
        """Test QC image plotting function."""
        sq.experimental.im.qc_image(
            sdata_hne,
            image_key="hne",
            tile_size=_FAST_TILE,
            metrics=["tenengrad"],
            progress=False,
        )

        sq.experimental.pl.qc_image(
            sdata_hne,
            image_key="hne",
        )


def test_qc_image_hne_metric_without_hne_flag(sdata_hne):
    """Test that H&E metrics raise ValueError when is_hne=False."""
    with pytest.raises(ValueError, match="H&E-specific metrics"):
        sq.experimental.im.qc_image(
            sdata_hne,
            image_key="hne",
            tile_size=_FAST_TILE,
            is_hne=False,
            metrics=["hematoxylin_mean"],
        )


def test_qc_image_default_metrics_hne(sdata_hne):
    """Test that default H&E metrics produce expected var_names."""
    sq.experimental.im.qc_image(
        sdata_hne,
        image_key="hne",
        tile_size=_FAST_TILE,
        metrics=None,
        is_hne=True,
        progress=False,
    )
    adata = sdata_hne.tables["qc_img_hne"]
    expected = {
        "qc_tenengrad",
        "qc_var_of_laplacian",
        "qc_entropy",
        "qc_brightness_mean",
        "qc_hematoxylin_mean",
        "qc_eosin_mean",
    }
    assert set(adata.var_names) == expected


def test_qc_image_default_metrics_generic(sdata_hne):
    """Test that default generic metrics produce expected var_names."""
    sq.experimental.im.qc_image(
        sdata_hne,
        image_key="hne",
        tile_size=_FAST_TILE,
        metrics=None,
        is_hne=False,
        progress=False,
    )
    adata = sdata_hne.tables["qc_img_hne"]
    expected = {
        "qc_tenengrad",
        "qc_var_of_laplacian",
        "qc_entropy",
        "qc_brightness_mean",
    }
    assert set(adata.var_names) == expected


def test_qc_image_rgb_metric(sdata_hne):
    """Test running a single RGB metric."""
    sq.experimental.im.qc_image(
        sdata_hne,
        image_key="hne",
        tile_size=_FAST_TILE,
        is_hne=True,
        metrics=["hematoxylin_mean"],
        detect_tissue=False,
        detect_outliers=False,
        progress=False,
    )
    adata = sdata_hne.tables["qc_img_hne"]
    assert "qc_hematoxylin_mean" in adata.var_names


def test_qc_image_outlier_detection_with_tissue(sdata_hne):
    """Test that outlier detection with tissue classification populates expected columns."""
    sq.experimental.im.qc_image(
        sdata_hne,
        image_key="hne",
        tile_size=_FAST_TILE,
        metrics=["tenengrad"],
        detect_outliers=True,
        detect_tissue=True,
        progress=False,
    )
    adata = sdata_hne.tables["qc_img_hne"]
    assert "qc_outlier" in adata.obs.columns
    assert "is_tissue" in adata.obs.columns
    assert "is_background" in adata.obs.columns
    assert "unfocus_score" in adata.obs.columns
    assert set(adata.obs["qc_outlier"].cat.categories) == {"False", "True"}
    # At least some tiles should be classified as tissue
    assert (adata.obs["is_tissue"] == "True").any()


def test_qc_image_outlier_detection_without_tissue(sdata_hne):
    """Test outlier detection without tissue classification scores all tiles."""
    sq.experimental.im.qc_image(
        sdata_hne,
        image_key="hne",
        tile_size=_FAST_TILE,
        metrics=["tenengrad"],
        detect_outliers=True,
        detect_tissue=False,
        progress=False,
    )
    adata = sdata_hne.tables["qc_img_hne"]
    assert "qc_outlier" in adata.obs.columns
    assert "unfocus_score" in adata.obs.columns
    # Without tissue detection, these columns should not exist
    assert "is_tissue" not in adata.obs.columns
    assert "is_background" not in adata.obs.columns
    # All tiles should have a valid unfocus score (no NaNs)
    assert not np.any(np.isnan(adata.obs["unfocus_score"].values))


@pytest.mark.parametrize("scale", ["scale0", "scale1", "scale3"])
def test_qc_image_grid_covers_image_at_any_scale(sdata_hne, scale):
    """Grid and tile centres are in scale0 pixels and land on the image in global coordinates at any level."""
    set_transformation(sdata_hne.images["hne"], Translation([100, 50], axes=("x", "y")), to_coordinate_system="global")
    sq.experimental.im.qc_image(
        sdata_hne,
        image_key="hne",
        scale=scale,
        tile_size=_FAST_TILE,
        metrics=["brightness_mean"],
        detect_outliers=False,
        detect_tissue=False,
        progress=False,
    )
    grid = get_extent(sdata_hne.shapes["qc_img_hne_grid"], coordinate_system="global")
    image = get_extent(sdata_hne.images["hne"], coordinate_system="global")
    for ax in ("x", "y"):
        np.testing.assert_allclose(grid[ax], image[ax])
    adata = sdata_hne.tables["qc_img_hne"]
    assert adata.uns["qc_image"]["scale"] == scale
    # x first, in scale0 pixels: the right-most centre lies within one tile of the right edge
    w0 = image["x"][1] - image["x"][0]
    tile_x = _FAST_TILE[1] * w0 / adata.uns["qc_image"]["image_width"]
    assert w0 - tile_x <= adata.obsm["spatial"][:, 0].max() < w0


def test_qc_image_reads_mask_at_the_grid_resolution(sdata_hne):
    """A single-scale full-resolution mask classifies tiles of a coarser QC level by the area they cover."""
    h, w = sdata_hne.images["hne"]["scale0"].image.shape[1:]
    left = np.zeros((h, w), dtype=np.uint8)
    left[:, : w // 3] = 1
    sdata_hne.labels["left"] = Labels2DModel.parse(left, dims=("y", "x"))
    sq.experimental.im.qc_image(
        sdata_hne,
        image_key="hne",
        scale="scale1",
        tile_size=(500, 500),
        tissue_mask_key="left",
        metrics=["brightness_mean"],
        progress=False,
        preview=False,
    )
    grid = sdata_hne.shapes["qc_img_hne_grid"]
    covered = (np.clip(w // 3, grid.pixel_x0, grid.pixel_x1) - grid.pixel_x0) / (grid.pixel_x1 - grid.pixel_x0)
    is_tissue = sdata_hne.tables["qc_img_hne"].obs["is_tissue"] == "True"
    np.testing.assert_array_equal(is_tissue.to_numpy(), (covered > 0.5).to_numpy())


def test_pl_qc_image_after_zarr_roundtrip(sdata_hne, tmp_path):
    sq.experimental.im.qc_image(
        sdata_hne,
        image_key="hne",
        tile_size=_FAST_TILE,
        metrics=["brightness_mean", "tenengrad"],
        detect_outliers=False,
        detect_tissue=False,
        progress=False,
    )
    # The plot reads only the grid and the table
    sd.SpatialData(shapes=dict(sdata_hne.shapes), tables=dict(sdata_hne.tables)).write(tmp_path / "qc.zarr")
    sq.experimental.pl.qc_image(sd.read_zarr(tmp_path / "qc.zarr"), image_key="hne")


def test_qc_image_compute_only(sdata_hne):
    """Test compute-only mode without outlier detection."""
    sq.experimental.im.qc_image(
        sdata_hne,
        image_key="hne",
        tile_size=_FAST_TILE,
        metrics=["tenengrad", "brightness_mean"],
        detect_outliers=False,
        detect_tissue=False,
        progress=False,
    )
    adata = sdata_hne.tables["qc_img_hne"]
    assert set(adata.var_names) == {"qc_tenengrad", "qc_brightness_mean"}
    # No outlier-related columns
    assert "qc_outlier" not in adata.obs.columns
    assert "unfocus_score" not in adata.obs.columns
    # Spatial coordinates should still be present
    assert "centroid_y" in adata.obs.columns
    assert "spatial" in adata.obsm
