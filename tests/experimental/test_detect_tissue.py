from __future__ import annotations

import numpy as np
import pytest
import spatialdata_plot as sdp
from sklearn.linear_model import LogisticRegression

import squidpy as sq
from squidpy._utils import numba_threads
from squidpy.types import FelzenszwalbParams, WekaParams
from tests.conftest import PlotTester, PlotTesterMeta

_ = sdp


class TestDetectTissue(PlotTester, metaclass=PlotTesterMeta):
    # test segmentation methods

    def test_plot_detect_tissue_otsu(self, sdata_hne):
        """Test OTSU tissue detection."""
        sq.experimental.im.detect_tissue(
            sdata_hne,
            image_key="hne",
            method="otsu",
        )

        sdata_hne.pl.render_labels("hne_tissue").pl.show()

    def test_plot_detect_tissue_felzenszwalb(self, sdata_hne):
        """Test OTSU tissue detection."""
        sq.experimental.im.detect_tissue(
            sdata_hne,
            image_key="hne",
            method="felzenszwalb",
        )

        sdata_hne.pl.render_labels("hne_tissue").pl.show()

    def test_plot_detect_tissue_weka(self, sdata_hne):
        """Test OTSU tissue detection."""
        sq.experimental.im.detect_tissue(
            sdata_hne,
            image_key="hne",
            method="weka",
            # We'll have to manually correct for the Visium frame here - nothing's perfect.
            border_margin_px=1500,
        )

        sdata_hne.pl.render_labels("hne_tissue").pl.show()

    # testing method parameters
    def test_plot_detect_tissue_using_felzenszwalb_params(self, sdata_hne):
        """Test tissue detection using Felzenszwalb parameters."""
        sq.experimental.im.detect_tissue(
            sdata_hne,
            image_key="hne",
            method="felzenszwalb",
            # yields smaller mask
            method_params=FelzenszwalbParams(
                grid_rows=4,
                grid_cols=4,
            ),
        )

        sdata_hne.pl.render_labels("hne_tissue").pl.show()

    def test_plot_detect_tissue_using_weka_params(self, sdata_hne):
        """Test tissue detection using Weka parameters."""
        sq.experimental.im.detect_tissue(
            sdata_hne,
            image_key="hne",
            method="weka",
            method_params=WekaParams(
                # Cripple RF estimators to see effect
                rf_estimators=1,
            ),
        )

        sdata_hne.pl.render_labels("hne_tissue").pl.show()

    # testing parameters

    def test_plot_detect_tissue_using_border_margins(self, sdata_hne):
        """Test tissue detection using border margins."""
        sq.experimental.im.detect_tissue(
            sdata_hne,
            image_key="hne",
            method="otsu",
            border_margin_px=(
                3000,  # top
                4500,  # bottom
                3500,  # left
                4000,  # right
            ),
        )

        sdata_hne.pl.render_labels("hne_tissue").pl.show()

    def test_plot_detect_tissue_using_mask_smoothing(self, sdata_hne):
        """Test tissue detection using mask smoothing."""
        sq.experimental.im.detect_tissue(
            sdata_hne,
            image_key="hne",
            method="felzenszwalb",
            mask_smoothing_cycles=5,  # closes holes
        )

        sdata_hne.pl.render_labels("hne_tissue").pl.show()

    def test_plot_detect_tissue_using_close_holes_smaller_than_frac(self, sdata_hne):
        """Test tissue detection using close holes smaller than a fraction of the image area."""
        sq.experimental.im.detect_tissue(
            sdata_hne,
            image_key="hne",
            method="felzenszwalb",
            close_holes_smaller_than_frac=0.1,  # closes all holes
        )

        sdata_hne.pl.render_labels("hne_tissue").pl.show()

    def test_detect_tissue_using_manual_scale(self, sdata_hne):
        """Test tissue detection using a manual scale."""
        sq.experimental.im.detect_tissue(
            sdata_hne,
            image_key="hne",
            method="otsu",
            scale="scale3",
        )

        sdata_hne.pl.render_labels("hne_tissue").pl.show()


@pytest.mark.parametrize(
    ("corners", "expected"),
    [
        (False, (False,) * 4),
        (np.bool_(False), (False,) * 4),
        (0, (False,) * 4),
        (1, (True,) * 4),
        (np.array(False), (False,) * 4),
        ([True, True, False, False], (True, True, False, False)),
        (np.array([False, True, False, False]), (False, True, False, False)),
    ],
)
def test_normalize_corners(corners, expected) -> None:
    from squidpy.experimental.im._detect_tissue import _normalize_corners

    assert _normalize_corners(corners) == expected


def test_normalize_corners_rejects_generator() -> None:
    from squidpy.experimental.im._detect_tissue import _normalize_corners

    with pytest.raises(ValueError, match="sequence of 4 bools"):
        _normalize_corners(c for c in [False] * 4)


def test_weka_border_margin_is_not_a_params_key() -> None:
    from squidpy._params import resolve_params

    # the margin is detect_tissue's own `border_margin_px` argument only
    with pytest.raises(ValueError, match="Unknown `method_params` field"):
        resolve_params({"border_margin_px": 20}, WekaParams)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"corners_are_background": "False"}, TypeError, "not a string"),  # `bool("False")` is True
        ({"corners_are_background": (True, False)}, ValueError, "sequence of 4 bools"),
        ({"corners_are_background": np.ones((2, 2), dtype=bool)}, ValueError, "sequence of 4 bools"),
        ({"corner_size_pct": 0.0}, ValueError, "`corner_size_pct` must be in"),
        ({"method": "bogus"}, ValueError, "Expected `method` to be one of"),
        ({"method": None}, ValueError, "Expected `method` to be one of"),
    ],
    ids=["string", "wrong_length", "not_flat", "zero_corner_size", "unknown_method", "none_method"],
)
def test_invalid_corners_raise(sdata_hne, kwargs, error, match) -> None:
    with pytest.raises(error, match=match):
        sq.experimental.im.detect_tissue(sdata_hne, image_key="hne", inplace=False, **kwargs)


@pytest.mark.parametrize(
    ("i", "rows", "cols"),
    [
        (0, slice(None, 2), slice(None, 2)),
        (1, slice(None, 2), slice(-2, None)),
        (2, slice(-2, None), slice(None, 2)),
        (3, slice(-2, None), slice(-2, None)),
    ],
    ids=["top_left", "top_right", "bottom_left", "bottom_right"],
)
def test_corner_mask_lights_only_its_corner(i, rows, cols) -> None:
    from squidpy.experimental.im._detect_tissue import _corner_mask

    mask = _corner_mask((10, 10), tuple(j == i for j in range(4)), 0.2)
    assert mask[rows, cols].all()
    assert mask.sum() == 4


def test_weka_mask_does_not_depend_on_thread_count(sdata_hne) -> None:
    # rng is fixed on purpose: the default None draws a new seed per call, so masks are only comparable with a seed.
    def run():
        return sq.experimental.im.detect_tissue(
            sdata_hne, image_key="hne", method="weka", method_params={"rng": 0}, inplace=False
        )

    with numba_threads(1):
        one_thread = run()
    np.testing.assert_array_equal(run(), one_thread)


def test_fit_logreg_matches_sklearn() -> None:
    from squidpy.experimental.im._detect_tissue import _fit_logreg

    rng = np.random.default_rng(0)
    X = rng.normal(size=(10_000, 5))
    y = (X @ rng.normal(size=5) + rng.normal(size=10_000) > 0).astype(float)
    ref = LogisticRegression(tol=1e-10, max_iter=10_000).fit(X, y)
    np.testing.assert_allclose(_fit_logreg(X, y), np.append(ref.coef_[0], ref.intercept_), atol=1e-6)
