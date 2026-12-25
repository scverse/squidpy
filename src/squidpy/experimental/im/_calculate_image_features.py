"""Experimental feature extraction module.

Extracts per-cell features from segmentation masks using cp_measure and
squidpy-specific metrics (summary statistics, GLCM texture, intensity
histograms).  Large images are automatically tiled so that each tile is
processed independently.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal, NamedTuple

import anndata as ad
import numpy as np
import pandas as pd
import xarray as xr
from cp_measure.featurizer import featurize, make_featurizer_config
from skimage import measure
from skimage.feature import graycomatrix, graycoprops
from spatialdata import SpatialData, rasterize
from spatialdata._logging import logger as logg
from spatialdata.models import TableModel, get_channel_names
from spatialdata.transformations import get_transformation
from threadpoolctl import threadpool_limits

from squidpy._validators import normalize_choice
from squidpy.experimental.im._tiling import (
    CellInfo,
    _run_tiled,
    build_tile_specs,
    compute_cell_info,
    compute_cell_info_tiled,
    extract_labels_tile_lazy,
    extract_tile_lazy,
    yx_size,
)

__all__ = ["calculate_image_features"]

# squidpy-native texture/histogram tuning.
_GLCM_LEVELS = 32  # gray levels for the GLCM: balances texture resolution vs matrix sparsity
_HIST_BINS = 16  # bins for the per-cell intensity histogram

# cp_measure feature name -> make_featurizer_config keyword(s). Groups follow cp_measure's defaults, so
# the radial Zernikes are their own opt-in group.
_CPMEASURE_FLAGS: dict[str, dict[str, bool]] = {
    "cp_measure:intensity": {"intensity": True},
    "cp_measure:sizeshape": {"sizeshape": True},
    "cp_measure:texture": {"texture": True},
    "cp_measure:granularity": {"granularity": True},
    "cp_measure:zernike": {"zernike": True},
    "cp_measure:feret": {"feret": True},
    "cp_measure:radial": {"radial_distribution": True},
    "cp_measure:radial_zernikes": {"radial_zernikes": True},
    "cp_measure:correlation": {
        "correlation_pearson": True,
        "correlation_costes": True,
        "correlation_manders_fold": True,
        "correlation_rwc": True,
        "correlation_overlap": True,
    },
    "cp_measure:correlation_pearson": {"correlation_pearson": True},
    "cp_measure:correlation_costes": {"correlation_costes": True},
    "cp_measure:correlation_manders_fold": {"correlation_manders_fold": True},
    "cp_measure:correlation_rwc": {"correlation_rwc": True},
    "cp_measure:correlation_overlap": {"correlation_overlap": True},
}

# cp_measure granularity samples each crop on a 1/4 then 1/16 grid anchored at the crop
# origin and estimates background with an opening reaching ~320 px. Tiles that request it
# are aligned to that grid (1 / (subsample_size * image_sample_size) at cp_measure's
# defaults) and padded for context; on real images this makes the lower granularity bins
# match an untiled run closely.
_GRANULARITY_ALIGN = 16
_GRANULARITY_PAD = 256

# cp_measure correlation features need >=2 channels (they correlate channel pairs).
_CP_CORRELATION_KEYS = frozenset(_CPMEASURE_FLAGS["cp_measure:correlation"])

# cp_measure groups with per-channel (or channel-pair) columns; sizeshape, zernike and feret
# are channel-independent and run from the labels alone.
_CP_PER_CHANNEL = _CP_CORRELATION_KEYS | {
    "intensity",
    "texture",
    "granularity",
    "radial_distribution",
    "radial_zernikes",
}

_SQUIDPY_FLAGS = frozenset({"squidpy:summary", "squidpy:texture", "squidpy:histogram"})


# ---------------------------------------------------------------------------
# Feature parsing
# ---------------------------------------------------------------------------


class _ParsedFeatures(NamedTuple):
    cp_flags: dict[str, bool] | None  # kwargs for make_featurizer_config; {} is cp_measure's default set
    squidpy: frozenset[str]  # requested "squidpy:*" flags


def _parse_features(features: list[str] | str | None) -> _ParsedFeatures:
    """Parse user-facing feature names; ``None`` is cp_measure's default feature set."""
    if features is None:
        return _ParsedFeatures({}, frozenset())
    if isinstance(features, str):
        features = [features]
    for f in features:
        if f not in _CPMEASURE_FLAGS and f not in _SQUIDPY_FLAGS:
            raise ValueError(f"Unknown feature: '{f}'. Available: {sorted(_SQUIDPY_FLAGS | set(_CPMEASURE_FLAGS))}.")
    cp_flags = {k: v for f in features for k, v in _CPMEASURE_FLAGS.get(f, {}).items()}
    return _ParsedFeatures(cp_flags or None, _SQUIDPY_FLAGS.intersection(features))


def _image_requiring_features(parsed: _ParsedFeatures) -> list[str]:
    """User-facing flags in the request that need pixel data (all of them are per-channel)."""
    cp = parsed.cp_flags
    if cp is None:
        return sorted(parsed.squidpy)
    # Empty cp_flags means all cp_measure groups, which include the per-channel ones.
    cp_needs = [
        flag
        for flag, kwargs in _CPMEASURE_FLAGS.items()
        if kwargs.keys() & _CP_PER_CHANNEL and (not cp or kwargs.keys() <= cp.keys())
    ]
    return [*cp_needs, *sorted(parsed.squidpy)]


# ---------------------------------------------------------------------------
# cp_measure config builder
# ---------------------------------------------------------------------------


def _build_cp_config(
    cp_flags: dict[str, bool], channel_names: list[str], *, image_dtype: np.dtype | None = None, scaled: bool = True
) -> dict[str, Any]:
    """Build a cp_measure featurizer config from parsed flags.

    Empty ``cp_flags`` (the default-all case) gives cp_measure's default feature set.
    Otherwise only the explicitly requested features are turned on. ``scaled`` says whether
    the image reaches cp_measure as floats scaled to 0-1 (see ``intensity_range``).
    """
    integer = image_dtype is not None and np.dtype(image_dtype).kind in "ui"
    if integer and not scaled:
        # cp_measure scales integer images by their dtype range and sets the Costes grid itself.
        costes = {}
    else:
        # For float input cp_measure's Costes needs the acquisition grid: the integer dtype's maximum,
        # else 65535 as for 16-bit data.
        scale_max = min(int(np.iinfo(image_dtype).max), 2**32 - 1) if integer else 65535
        costes = {"correlation_costes_params": {"scale_max": scale_max}}
    config = make_featurizer_config(channel_names, **costes)
    if not cp_flags:
        return config
    # Every on/off switch cp_measure knows starts off, then the requested ones are enabled.
    switches = dict.fromkeys((k for k, v in config.items() if isinstance(v, bool)), False)
    return make_featurizer_config(channel_names, **{**switches, **cp_flags}, **costes)


# ---------------------------------------------------------------------------
# Per-tile dispatcher
# ---------------------------------------------------------------------------

# Coordinate-valued feature columns (prefixes) by the axis they measure. Tiles are
# featurized on crops, so these come out crop-local and are shifted by the crop origin.
_Y_POSITION_COLS = (
    "Center_Y",
    "BoundingBoxMinimum_Y",
    "BoundingBoxMaximum_Y",
    "Location_CenterMassIntensity_Y__",
    "Location_MaxIntensity_Y__",
)
_X_POSITION_COLS = (
    "Center_X",
    "BoundingBoxMinimum_X",
    "BoundingBoxMaximum_X",
    "Location_CenterMassIntensity_X__",
    "Location_MaxIntensity_X__",
)


def _shift_positions(df: pd.DataFrame, dy: int, dx: int) -> pd.DataFrame:
    """Shift coordinate-valued feature columns by ``(dy, dx)`` pixels (in place)."""
    for col in df.columns:
        if col.startswith(_Y_POSITION_COLS):
            df[col] += dy
        elif col.startswith(_X_POSITION_COLS):
            df[col] += dx
    return df


def _featurize_tile(
    tile_image: np.ndarray,
    tile_labels: np.ndarray,
    parsed: _ParsedFeatures,
    channel_names: list[str],
    *,
    cp_config: dict[str, Any] | None = None,
    channel_ranges: tuple[np.ndarray, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Compute all requested features for a single tile.

    ``tile_image`` is ``(C, H, W)``, with ``C == 0`` for a run without an image;
    ``tile_labels`` is ``(H, W)`` with only owned cells.  ``cp_config`` is the
    pre-built cp_measure config (``None`` when no cp_measure features are
    requested).  Returns a DataFrame indexed by cell label ID, one column per
    feature.
    """
    cell_ids = np.unique(tile_labels)
    cell_ids = cell_ids[cell_ids != 0]
    if len(cell_ids) == 0:
        return pd.DataFrame()

    feature_blocks: list[pd.DataFrame] = []

    if cp_config is not None:
        feature_blocks.append(_compute_cp_measure_features(tile_image, tile_labels, cp_config, channel_ranges))

    if parsed.squidpy:
        feature_blocks.append(_compute_squidpy_per_cell(tile_labels, tile_image, parsed.squidpy, channel_names))

    feature_blocks = [df for df in feature_blocks if not df.empty]
    if not feature_blocks:
        return pd.DataFrame(index=cell_ids)

    return pd.concat(feature_blocks, axis=1).reindex(cell_ids)


def _channel_ranges(
    image_da: xr.DataArray,
    channel_names: list[str],
    intensity_range: Literal["auto"] | dict[str, tuple[float, float]] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-channel ``(low, 1 / (high - low))``, each shaped ``(C, 1, 1)``, that scale cp_measure's input to 0-1.

    ``"auto"`` takes 0 and the 99.9th percentile of each channel, from a strided sample of about a million pixels
    of the whole image, so that every tile is scaled the same way.
    """
    if intensity_range is None:
        return None
    if isinstance(intensity_range, str):
        normalize_choice(intensity_range, ("auto",), name="intensity_range")
        h, w = yx_size(image_da)
        step = max(1, int(np.sqrt(h * w / 1e6)))
        # ponytail: the strided read decompresses every chunk once; sample a coarse pyramid level if this shows up
        sample = image_da.isel(y=slice(None, None, step), x=slice(None, None, step)).values
        high = np.percentile(sample.reshape(sample.shape[0], -1), 99.9, axis=1)
        low = np.zeros_like(high)
    else:
        missing = [c for c in channel_names if c not in intensity_range]
        if missing:
            raise ValueError(f"`intensity_range` has no range for channel(s) {missing}.")
        low, high = np.array([intensity_range[c] for c in channel_names], dtype=float).T
    high = np.where(high > low, high, low + 1)  # an empty channel stays at 0
    return low[:, None, None].astype(np.float32), (1 / (high - low))[:, None, None].astype(np.float32)


def _compute_cp_measure_features(
    tile_image: np.ndarray,
    tile_labels: np.ndarray,
    cp_config: dict[str, Any],
    channel_ranges: tuple[np.ndarray, np.ndarray] | None,
) -> pd.DataFrame:
    """cp_measure features for a tile, indexed by original label ID.

    Columns keep cp_measure's raw CellProfiler names (CamelCase / ``__channel``). With ``channel_ranges``
    (from :func:`_channel_ranges`) the tile is first scaled to 0-1 per channel.
    """
    if channel_ranges is not None:
        low, inv = channel_ranges
        tile_image = tile_image.astype(np.float32)  # one buffer, scaled in place
        tile_image -= low
        tile_image *= inv
        np.clip(tile_image, 0, 1, out=tile_image)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Batched API: image (B, C, Y, X), masks (B, M, Y, X). cp_measure uses numba when it is installed,
        # relabels sparse IDs itself and reports the original ones.
        data, columns, rows = featurize(tile_image[np.newaxis], tile_labels[np.newaxis, np.newaxis], cp_config)
    return pd.DataFrame(data, index=[label for _, _, label in rows], columns=columns)


# ---------------------------------------------------------------------------
# squidpy per-cell features
# ---------------------------------------------------------------------------


def _compute_squidpy_per_cell(
    labels: np.ndarray,
    image: np.ndarray,
    flags: frozenset[str],
    channel_names: list[str],
) -> pd.DataFrame:
    """Compute the requested ``squidpy:*`` features per cell within a tile."""
    regions = measure.regionprops(labels)
    n_channels = image.shape[0]
    rows: dict[int, dict[str, float]] = {}

    for region in regions:
        lid = region.label
        bbox = region.bbox  # (min_row, min_col, max_row, max_col)
        cell_features: dict[str, float] = {}

        img_crop = image[:, bbox[0] : bbox[2], bbox[1] : bbox[3]]
        mask_crop = labels[bbox[0] : bbox[2], bbox[1] : bbox[3]] == lid

        for ch_idx in range(n_channels):
            ch_name = channel_names[ch_idx]
            ch_crop = img_crop[ch_idx].astype(np.float32)
            masked_vals = ch_crop[mask_crop]

            if len(masked_vals) == 0:
                continue

            if "squidpy:summary" in flags:
                for stat, fn in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
                    cell_features[f"summary_{stat}__{ch_name}"] = float(fn(masked_vals))

            if "squidpy:texture" in flags:
                cell_features.update(_glcm_features(ch_crop, mask_crop, ch_name))

            if "squidpy:histogram" in flags:
                cell_features.update(_histogram_features(masked_vals, ch_name))

        rows[lid] = cell_features

    return pd.DataFrame.from_dict(rows, orient="index")


def _glcm_features(channel_crop: np.ndarray, mask: np.ndarray, ch_name: str) -> dict[str, float]:
    """GLCM texture features for a single channel within a cell's bbox."""
    ch = channel_crop.copy()
    # Zero out non-cell pixels so they don't affect GLCM
    ch[~mask] = 0
    ch_min, ch_max = float(ch[mask].min()), float(ch[mask].max())
    if ch_max > ch_min:
        ch = (ch - ch_min) / (ch_max - ch_min)
    else:
        ch = np.zeros_like(ch)
    chan_quant = np.clip((ch * (_GLCM_LEVELS - 1)).round().astype(np.uint8), 0, _GLCM_LEVELS - 1)
    chan_quant[~mask] = 0

    try:
        glcm = graycomatrix(chan_quant, distances=[1], angles=[0], levels=_GLCM_LEVELS, symmetric=True, normed=True)
        return {
            f"texture_contrast__{ch_name}": float(graycoprops(glcm, "contrast")[0, 0]),
            f"texture_dissimilarity__{ch_name}": float(graycoprops(glcm, "dissimilarity")[0, 0]),
            f"texture_homogeneity__{ch_name}": float(graycoprops(glcm, "homogeneity")[0, 0]),
            f"texture_energy__{ch_name}": float(graycoprops(glcm, "energy")[0, 0]),
            f"texture_ASM__{ch_name}": float(graycoprops(glcm, "ASM")[0, 0]),
            f"texture_correlation__{ch_name}": float(graycoprops(glcm, "correlation")[0, 0]),
        }
    except (ValueError, IndexError):
        return {}


def _histogram_features(masked_vals: np.ndarray, ch_name: str) -> dict[str, float]:
    """Per-cell intensity histogram features."""
    lo, hi = float(masked_vals.min()), float(masked_vals.max())
    hist, _ = np.histogram(masked_vals, bins=_HIST_BINS, range=(lo, hi if hi > lo else lo + 1))
    hist = hist.astype(np.float32)
    hist_sum = hist.sum()
    if hist_sum > 0:
        hist = hist / hist_sum
    return {f"histogram_bin{b}__{ch_name}": float(v) for b, v in enumerate(hist)}


# ---------------------------------------------------------------------------
# Coordinate-system aware alignment
# ---------------------------------------------------------------------------


def _shared_coordinate_system(sdata: SpatialData, *, image_key: str, labels_key: str) -> str:
    img_t = get_transformation(sdata.images[image_key], get_all=True)
    lbl_t = get_transformation(sdata.labels[labels_key], get_all=True)
    shared = set(img_t) & set(lbl_t)
    if not shared:
        raise ValueError(
            f"Image '{image_key}' and labels '{labels_key}' share no coordinate "
            f"system (image: {sorted(img_t)}, labels: {sorted(lbl_t)})."
        )
    return "global" if "global" in shared else sorted(shared)[0]


def _relative_affine(sdata: SpatialData, *, image_key: str, labels_key: str, cs: str) -> np.ndarray:
    """Return the 3x3 affine mapping labels-pixel-coords to image-pixel-coords.

    Uses ``(x, y)`` axis order to match :mod:`spatialdata` convention.
    """
    t_img = get_transformation(sdata.images[image_key], to_coordinate_system=cs)
    t_lbl = get_transformation(sdata.labels[labels_key], to_coordinate_system=cs)
    # image_pixel <- global <- labels_pixel
    m_img_to_global = t_img.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
    m_lbl_to_global = t_lbl.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
    m_global_to_img = np.linalg.inv(m_img_to_global)
    return m_global_to_img @ m_lbl_to_global


def _rasterize_to_grid(element: Any, image_da: xr.DataArray, cs: str) -> xr.DataArray:
    """Rasterize a spatialdata element onto ``image_da``'s pixel grid (as labels)."""
    result = rasterize(
        element,
        ["x", "y"],
        min_coordinate=[0, 0],
        max_coordinate=[int(image_da.sizes["x"]), int(image_da.sizes["y"])],
        target_coordinate_system=cs,
        target_unit_to_pixels=1.0,
        return_regions_as_labels=True,
    )
    if isinstance(result, xr.DataArray):
        return result
    return xr.DataArray(np.asarray(result), dims=["y", "x"])


def _rasterize_to_image_grid(element: Any, image_da: xr.DataArray, cs: str) -> xr.DataArray:
    """Rasterize labels onto the image grid, warning that laziness is lost."""
    logg.warning(
        f"Materializing labels onto the image grid via spatialdata.rasterize in '{cs}'. "
        f"Lazy behavior is lost for this run."
    )
    return _rasterize_to_grid(element, image_da, cs)


def _decompose_pixel_translation(affine: np.ndarray, atol: float = 1e-6) -> tuple[int, int] | None:
    """If ``affine`` is identity-plus-integer-translation, return ``(tx, ty)``; else None.

    ``affine`` is a 3x3 matrix in (x, y) axis order.
    """
    rotscale = affine[:2, :2]
    if not np.allclose(rotscale, np.eye(2), atol=atol):
        return None
    tx, ty = float(affine[0, 2]), float(affine[1, 2])
    if not (abs(tx - round(tx)) < atol and abs(ty - round(ty)) < atol):
        return None
    return int(round(tx)), int(round(ty))


def _classify_boundary_cells(
    labels_da: xr.DataArray,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
) -> tuple[list[int], int]:
    """Return ``(partial_cell_ids, n_fully_outside)`` for the crop rectangle.

    Streams per-cell bounding boxes from the (post-alignment) ``labels_da`` that
    gets tiled, so frames stay consistent and the full array is never
    materialized.  Returns early when the crop covers the whole array.  Partial
    cells (bbox straddling the crop edge) are returned by ID so the caller can
    drop them - their clipped pixels would otherwise yield wrong features.
    """
    lbl_h, lbl_w = yx_size(labels_da)
    if y0 <= 0 and x0 <= 0 and y1 >= lbl_h and x1 >= lbl_w:
        return [], 0

    partial_ids: list[int] = []
    fully_outside = 0
    for ci in compute_cell_info_tiled(labels_da).values():
        by0, bx0 = ci.bbox_y0, ci.bbox_x0
        by1, bx1 = by0 + ci.bbox_h, bx0 + ci.bbox_w
        if by1 <= y0 or by0 >= y1 or bx1 <= x0 or bx0 >= x1:
            fully_outside += 1
        elif not (by0 >= y0 and by1 <= y1 and bx0 >= x0 and bx1 <= x1):
            partial_ids.append(ci.label)
    return partial_ids, fully_outside


def _align_to_image_grid(
    sdata: SpatialData,
    *,
    image_key: str,
    labels_key: str,
    image_da: xr.DataArray,
    labels_da: xr.DataArray,
    align_mode: Literal["strict", "rasterize"],
) -> tuple[xr.DataArray, xr.DataArray, tuple[int, int]]:
    """Crop image and labels to their pixel-grid overlap, honoring transforms.

    Cells falling outside the overlap rectangle are dropped (logged). Under
    ``align_mode='strict'`` a non-pixel-aligned relative transform raises; under
    ``'rasterize'`` the labels are resampled onto the image grid. Also returns
    the ``(y, x)`` origin of the labels crop in the labels' pixel grid.
    """
    cs = _shared_coordinate_system(sdata, image_key=image_key, labels_key=labels_key)
    affine = _relative_affine(sdata, image_key=image_key, labels_key=labels_key, cs=cs)

    # Integer-pixel offset of labels relative to image. (tx, ty) means labels
    # pixel (0, 0) lands at image pixel (tx, ty) in (x, y) order. Identity
    # decomposes to (0, 0), so it needs no separate case.
    decomposed = _decompose_pixel_translation(affine)
    if decomposed is not None:
        tx, ty = decomposed
    elif align_mode == "strict":
        raise ValueError(
            f"Image '{image_key}' and labels '{labels_key}' have different pixel grids "
            f"in coordinate system '{cs}'. Relative affine (x,y) =\n{affine}\n"
            f"Pass align_mode='rasterize' to resample labels onto the image grid "
            f"(via spatialdata.rasterize), or pre-align with `spatialdata.rasterize`."
        )
    elif isinstance(sdata.labels[labels_key], xr.DataTree):
        # spatialdata.rasterize does not accept a multiscale element. Rather
        # than silently mis-resample, ask the user to pre-align or pass a
        # single-scale labels element.
        raise ValueError(
            f"align_mode='rasterize' is not supported for multiscale labels "
            f"('{labels_key}') under a non-integer transform in coordinate system '{cs}'. "
            f"Pre-align with `spatialdata.rasterize` and pass the resulting single-scale "
            f"labels, or supply single-scale labels."
        )
    else:
        labels_da = _rasterize_to_image_grid(sdata.labels[labels_key], image_da, cs)
        tx, ty = 0, 0

    # Overlap rectangle in image-pixel coords.
    img_h, img_w = yx_size(image_da)
    lbl_h, lbl_w = yx_size(labels_da)

    img_y0 = max(0, ty)
    img_x0 = max(0, tx)
    img_y1 = min(img_h, lbl_h + ty)
    img_x1 = min(img_w, lbl_w + tx)
    if img_y1 <= img_y0 or img_x1 <= img_x0:
        raise ValueError(f"Image '{image_key}' and labels '{labels_key}' do not overlap in coordinate system '{cs}'.")

    lbl_y0 = img_y0 - ty
    lbl_x0 = img_x0 - tx
    lbl_y1 = img_y1 - ty
    lbl_x1 = img_x1 - tx

    image_crop = image_da.isel(y=slice(img_y0, img_y1), x=slice(img_x0, img_x1))
    labels_crop = labels_da.isel(y=slice(lbl_y0, lbl_y1), x=slice(lbl_x0, lbl_x1))

    # Drop cells that fall (partially) outside the overlap: fully-outside cells
    # vanish with the crop; partial cells are zeroed so their clipped pixels
    # don't produce truncated features.
    partial_ids, cells_outside = _classify_boundary_cells(labels_da, lbl_y0, lbl_x0, lbl_y1, lbl_x1)
    if partial_ids:
        labels_crop = labels_crop.where(~labels_crop.isin(partial_ids), 0)
    if cells_outside or partial_ids:
        logg.warning(
            f"Dropped {cells_outside} cell(s) fully and {len(partial_ids)} cell(s) partially outside the image extent."
        )

    return image_crop, labels_crop, (lbl_y0, lbl_x0)


# ---------------------------------------------------------------------------
# Input preparation (lazy - returns xarray DataArrays, not numpy)
# ---------------------------------------------------------------------------


def _select_scale_array(element: xr.DataTree | xr.DataArray, scale: str | None) -> xr.DataArray:
    """Pick the single-scale DataArray from a (possibly multiscale) element (stays lazy)."""
    if not isinstance(element, xr.DataTree):
        return element
    if scale is None:
        raise ValueError("`scale` must be provided for multiscale (DataTree) elements.")
    if scale not in element:
        raise ValueError(f"Scale '{scale}' not found. Available: {list(element.keys())}")
    return element[scale].ds["image"]


def _validate_inputs(
    sdata: SpatialData,
    *,
    image_key: str | None,
    labels_key: str | None,
    shapes_key: str | None,
    scale: str | None,
) -> None:
    """Run structural input validation (no data loading).

    Feature-dependent rules (whether an image is required at all) live in
    :func:`calculate_image_features`, which has the parsed feature set.
    """
    if labels_key is None and shapes_key is None:
        raise ValueError("Provide either `labels_key` or `shapes_key`.")
    if labels_key is not None and shapes_key is not None:
        raise ValueError("Use either `labels_key` or `shapes_key`, not both.")
    if labels_key is not None and labels_key not in sdata.labels:
        raise ValueError(f"Labels key '{labels_key}' not found, valid keys: {list(sdata.labels.keys())}")
    if shapes_key is not None and shapes_key not in sdata.shapes:
        raise ValueError(f"Shapes key '{shapes_key}' not found, valid keys: {list(sdata.shapes.keys())}")
    if labels_key is not None and isinstance(sdata.labels[labels_key], xr.DataTree) and scale is None:
        raise ValueError("When using multi-scale labels, please specify the scale.")
    if image_key is not None:
        if image_key not in sdata.images:
            raise ValueError(f"Image key '{image_key}' not found, valid keys: {list(sdata.images.keys())}")
        if isinstance(sdata.images[image_key], xr.DataTree) and scale is None:
            raise ValueError("When using multi-scale images, please specify the scale.")


def _prepare_lazy(
    sdata: SpatialData,
    *,
    image_key: str | None,
    labels_key: str | None,
    shapes_key: str | None,
    scale: str | None,
    channels: list[str] | None,
    align_mode: Literal["strict", "rasterize"],
) -> tuple[xr.DataArray | None, xr.DataArray, list[str], tuple[int, int]]:
    """Return lazy image and labels DataArrays, channel names, and the labels origin.

    ``image_da`` is ``None`` (and ``channel_names`` empty) for a labels-only
    run with no ``image_key``.  The origin is the ``(y, x)`` offset of
    ``labels_da`` in the labels' pixel grid (non-zero only when alignment
    crops).  Does NOT call ``.compute()`` - arrays stay lazy for on-demand
    tile reads.  For the shapes->labels path, labels are materialized but
    wrapped in a DataArray for a uniform interface.
    """
    _validate_inputs(sdata, image_key=image_key, labels_key=labels_key, shapes_key=shapes_key, scale=scale)

    align_mode = normalize_choice(align_mode, ("strict", "rasterize"), name="align_mode")

    image_da = None
    if image_key is not None:
        image_da = _select_scale_array(sdata.images[image_key], scale)
        if "c" not in image_da.dims:
            image_da = image_da.expand_dims("c")

    # Labels DataArray (lazy for labels_key, materialized for shapes_key).
    if labels_key is not None:
        labels_da = _select_scale_array(sdata.labels[labels_key], scale)
    else:
        # shapes_key requires an image to size the rasterization grid (enforced
        # by calculate_image_features), so image_da is not None here.
        try:
            labels_da = _rasterize_to_grid(sdata.shapes[shapes_key], image_da, "global")
        except ValueError as e:
            raise ValueError(
                "Failed to rasterize shapes; geometries may be empty or unsupported. "
                "Filter out empty/non-polygon geometries or choose a different shapes_key."
            ) from e

    # Align labels to the image pixel grid via SpatialData transformations.
    # Only meaningful with a real labels element + an image; the shapes->labels
    # path already rasterized onto the image grid (identity transform -> no-op).
    origin = (0, 0)
    if image_da is not None and labels_key is not None:
        image_da, labels_da, origin = _align_to_image_grid(
            sdata,
            image_key=image_key,
            labels_key=labels_key,
            image_da=image_da,
            labels_da=labels_da,
            align_mode=align_mode,
        )

    if image_da is None:
        return image_da, labels_da, [], origin

    # Resolve channel names through spatialdata's canonical accessor so we
    # honor c_coords set at parse time. Always cast to str.
    all_ch = [str(v) for v in get_channel_names(sdata.images[image_key])]
    if len(all_ch) != image_da.sizes["c"]:
        # Multiscale element where get_channel_names may report from a
        # different scale than image_da. Fall back to positional naming.
        all_ch = [str(i) for i in range(image_da.sizes["c"])]

    ch_names: list[str]
    if channels is not None:
        selected_idx: list[int] = []
        ch_names = []
        for ch in channels:
            if not isinstance(ch, str):
                raise TypeError(
                    f"channels must contain strings (channel names); got {type(ch).__name__} {ch!r}. "
                    f"Available channel names: {all_ch}."
                )
            if ch not in all_ch:
                raise ValueError(f"Channel '{ch}' not found. Available: {all_ch}")
            selected_idx.append(all_ch.index(ch))
            ch_names.append(ch)
        image_da = image_da.isel(c=selected_idx)
    else:
        ch_names = all_ch

    return image_da, labels_da, ch_names, origin


def _compute_centroids(labels_da: xr.DataArray) -> dict[int, CellInfo]:
    """Compute cell centroids and bounding boxes on the featurized labels grid."""
    # Small enough to fit in memory - direct regionprops
    n_pixels = labels_da.sizes.get("y", 1) * labels_da.sizes.get("x", 1)
    if n_pixels <= 4096 * 4096:
        lbl_np = labels_da.values
        if lbl_np.ndim > 2:
            lbl_np = lbl_np.squeeze()
        return compute_cell_info(lbl_np)

    # Large - tiled centroid computation
    logg.info("Computing centroids in tiled mode (large labels).")
    return compute_cell_info_tiled(labels_da)


def _stack_tiles(tile_dfs: list[pd.DataFrame], drop_constant: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Stack per-tile float32 features into one label-sorted matrix; return ``(labels, X, columns)``.

    Fills a single preallocated array instead of concat -> sort -> cast, which
    copied the full table three times. With ``drop_constant``, zero-variance
    columns (all-NaN, or NaN-free with a single value) are found from per-tile
    min/max and never copied. Skipped for a single cell, where every column is
    trivially constant.
    """
    # Peak is tiles + output (~2 copies); freeing tiles while filling would halve it if ever needed.
    columns = list(dict.fromkeys(c for df in tile_dfs for c in df.columns))
    blocks = [(df if list(df.columns) == columns else df.reindex(columns=columns)).to_numpy() for df in tile_dfs]
    labels = np.concatenate([df.index.to_numpy() for df in tile_dfs])

    keep = np.ones(len(columns), dtype=bool)
    if drop_constant and len(labels) > 1:
        # min/max propagate NaN (so a NaN-mixed column never compares equal);
        # nanmax is NaN only where a column is all-NaN.
        col_min = np.min([b.min(axis=0) for b in blocks], axis=0)
        col_max = np.max([b.max(axis=0) for b in blocks], axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
            all_nan = np.isnan(np.nanmax([np.nanmax(b, axis=0) for b in blocks], axis=0))
        keep = ~(all_nan | (col_min == col_max))
        if not keep.all():
            logg.warning(f"Dropped {int((~keep).sum())} constant feature(s) with no variance across cells.")

    order = np.argsort(labels, kind="stable")
    rows = np.empty_like(order)
    rows[order] = np.arange(len(order))  # output row of each stacked cell
    X = np.empty((len(labels), int(keep.sum())), dtype=np.float32)
    start = 0
    for b in blocks:
        X[rows[start : start + len(b)]] = b[:, keep]
        start += len(b)
    return labels[order], X, [c for c, k in zip(columns, keep, strict=True) if k]


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------


def calculate_image_features(
    sdata: SpatialData,
    *,
    image_key: str | None = None,
    labels_key: str | None = None,
    shapes_key: str | None = None,
    scale: str | None = None,
    channels: list[str] | None = None,
    features: list[str] | str | None = None,
    tile_size: int = 1024,
    align_mode: Literal["strict", "rasterize"] = "strict",
    key_added: str | None = None,
    invalid_as_zero: bool = False,
    intensity_range: Literal["auto"] | dict[str, tuple[float, float]] | None = "auto",
    drop_constant_features: bool = True,
    n_jobs: int = 1,
    inplace: bool = True,
) -> ad.AnnData | None:
    """
    Calculate per-cell features from segmentation masks.

    Uses `cp_measure <https://github.com/afermg/cp_measure>`_ for
    CellProfiler-derived features and squidpy-specific per-cell metrics
    (summary statistics, GLCM texture, intensity histograms).  Large images are
    automatically tiled into ``tile_size x tile_size`` chunks with overlap so
    that every cell is fully contained in exactly one tile.

    Parameters
    ----------
    sdata
        SpatialData object.
    image_key
        Key in ``sdata.images``. Required for ``shapes_key`` and for every feature
        except the cp_measure shape groups (``"cp_measure:sizeshape"``,
        ``"cp_measure:zernike"``, ``"cp_measure:feret"``), which run from the
        labels alone.
    labels_key
        Key in ``sdata.labels`` with segmentation masks.
    shapes_key
        Key in ``sdata.shapes`` (rasterized to labels internally).
    scale
        Scale level for multi-scale data.
    channels
        Subset of channel names to use, matching those returned by
        :func:`spatialdata.models.get_channel_names`. ``None`` uses all
        channels. Integer indices are not accepted -- always pass names.
    features
        Which features to compute.  ``None`` (the default) computes cp_measure's
        default feature set, which needs an image.  Otherwise a flag string or a
        list of them, from two groups:

        - **cp_measure** -- ``"cp_measure:intensity"``, ``"cp_measure:sizeshape"``,
          ``"cp_measure:texture"``, ``"cp_measure:granularity"``,
          ``"cp_measure:zernike"``, ``"cp_measure:feret"``, ``"cp_measure:radial"``,
          ``"cp_measure:radial_zernikes"``, ``"cp_measure:correlation"`` (or a single
          correlation kind via ``"cp_measure:correlation_<pearson|costes|manders_fold|rwc|overlap>"``).
          The default set leaves the radial Zernikes out.
          Columns keep cp_measure's native CellProfiler names (e.g. ``Area``,
          ``Intensity_MeanIntensity__<channel>``). Correlation features need
          an image with >=2 channels.
        - **squidpy per-cell** -- ``"squidpy:summary"`` (per-channel mean / std /
          min / max), ``"squidpy:texture"`` (per-channel GLCM contrast,
          dissimilarity, homogeneity, energy, ASM, correlation), and
          ``"squidpy:histogram"`` (per-channel intensity histogram).

        Size/shape and intensity statistics come from cp_measure
        (``"cp_measure:sizeshape"``, ``"cp_measure:intensity"``).
    tile_size
        Side length of the tiling grid (pixels). With ``"cp_measure:granularity"``
        each tile is padded by 256 px of image context, so prefer
        ``tile_size >= 2048`` there to keep the extra reads small.
    align_mode
        How to handle image/labels whose pixel grids do not match (via their
        SpatialData transformations).

        * ``"strict"``: require the relative transform between image
          and labels to be identity or an integer-pixel translation; raise
          otherwise with a hint pointing to :func:`spatialdata.rasterize`.
        * ``"rasterize"``: resample labels onto the image pixel grid using
          :func:`spatialdata.rasterize` when not pixel-aligned (logs a warning
          because this materializes the full label grid). Not supported for
          multiscale labels under a non-integer transform -- pre-align instead.

        Cells falling outside the image/labels overlap are dropped (logged at
        INFO).
    key_added
        Key under which to store the result in ``sdata.tables``. If ``None``, the key is
        derived from the region and, when an image is used, the image key:
        ``f"morphology_{labels_key or shapes_key}_{image_key}"``
        (or ``f"morphology_{labels_key or shapes_key}"`` for a run without an
        image). This keeps per-region / per-image runs from clobbering each other.
    invalid_as_zero
        If ``True``, replace ``inf``/``NaN`` with zero. ``False`` keeps
        them, so undefined features stay distinguishable from genuine zeros.
    intensity_range
        How the image is scaled to 0-1 before cp_measure, which, like CellProfiler, works on 0-1 images: its
        texture features quantize them into 256 gray levels. ``"auto"`` (default) maps each channel from 0 to its
        99.9th percentile, estimated once on the whole image, and clips above it. Without this, a 16-bit image is
        mapped by its full dtype range, and a channel that uses a small part of it (common for fluorescence) falls
        into one or two gray levels in most cells, whose texture is then undefined (``NaN``). A mapping of channel
        name to ``(low, high)`` sets the ranges explicitly; ``None`` passes the image unchanged, and cp_measure
        then maps 8- to 32-bit integer images by their dtype range and takes float images as they are. Only cp_measure
        features are affected; their intensities are on the scaled 0-1 range.
    drop_constant_features
        If ``True``, drop zero-variance feature columns (they break
        scaling/PCA downstream). Applied per call and skipped for a single cell;
        when comparing samples, prefer dropping constants on the concatenated
        table so column sets stay aligned.
    n_jobs
        Number of worker processes for tile featurization (``-1`` uses all
        cores). ``1`` runs serially in-process; ``0`` and values below ``-1``
        raise. cp_measure is GIL-bound, so
        ``n_jobs > 1`` uses a ``dask.distributed.LocalCluster``; if an active
        ``dask.distributed.Client`` is already in scope it is used instead and
        ``n_jobs`` is ignored.
    inplace
        If ``True``, store result in ``sdata.tables``.  Otherwise return it.

    Notes
    -----
    Cells dropped during alignment (fully/partially outside the image) and
    constant features removed by ``drop_constant_features`` are logged at
    WARNING level.

    Positional features (cp_measure ``Center_*``, ``BoundingBox*``,
    ``Location_*``) are in pixel units of the labels
    grid at ``scale`` (the image grid when labels are resampled via
    ``align_mode="rasterize"`` or ``shapes_key``), independent of ``tile_size``.
    ``"cp_measure:granularity"`` depends on the image around each cell. Tiles
    that compute it are aligned to its sampling grid and padded, which keeps
    the lower (fine-granule) bins close to an untiled run; the higher bins
    depend on image context far beyond any tile (as they do across CellProfiler
    fields of view) and still vary with ``tile_size``.

    With ``n_jobs > 1`` a ``LocalCluster`` is started, which spawns worker
    processes. On macOS/Windows (spawn start method) the calling code must be
    guarded by ``if __name__ == "__main__":`` (the standard Python multiprocessing
    requirement), or run from a notebook. For repeated calls or multi-node
    scale-out, create and reuse your own ``Client`` so the worker pool is started
    once. Worker BLAS/OpenMP threads are pinned to 1 to avoid oversubscription.

    Returns
    -------
    :class:`~anndata.AnnData` when ``inplace=False``, otherwise ``None``.

    Examples
    --------
    >>> import squidpy as sq
    >>> sq.experimental.im.calculate_image_features(
    ...     sdata,
    ...     image_key="image",
    ...     labels_key="cells",
    ...     features=["cp_measure:sizeshape", "cp_measure:intensity", "squidpy:summary"],
    ... )  # doctest: +SKIP

    cp_measure's default feature set (needs an image):

    >>> sq.experimental.im.calculate_image_features(
    ...     sdata, image_key="image", labels_key="cells", features=None
    ... )  # doctest: +SKIP

    Size and shape need no image:

    >>> sq.experimental.im.calculate_image_features(
    ...     sdata, labels_key="cells", features=["cp_measure:sizeshape"]
    ... )  # doctest: +SKIP

    That table is stored in ``sdata.tables["morphology_cells"]`` (the key is
    derived from the region/image keys; see ``key_added``).
    """
    # --- Parse & validate ---
    parsed = _parse_features(features)
    if parsed.cp_flags is None and not parsed.squidpy:
        raise ValueError(
            "No features requested. Pass a non-empty `features` list "
            "(e.g. ['cp_measure:sizeshape']), or `features=None` for cp_measure's default set."
        )

    # cp_measure's shape groups run from the labels alone; everything else needs
    # an image.  Reject the cases that genuinely cannot proceed.
    needs_image = _image_requiring_features(parsed)
    if image_key is None:
        if needs_image:
            raise ValueError(f"Features {needs_image} require pixel data; pass `image_key`.")
        if shapes_key is not None:
            raise ValueError("`shapes_key` requires `image_key` (rasterization needs the image grid).")
        if channels is not None:
            raise ValueError("`channels` selection requires `image_key`.")

    image_da, labels_da, channel_names, origin = _prepare_lazy(
        sdata,
        image_key=image_key,
        labels_key=labels_key,
        shapes_key=shapes_key,
        scale=scale,
        channels=channels,
        align_mode=align_mode,
    )

    # Warn when per-channel features would be named by positional index because
    # the image carries the default integer channel names (0, 1, ...).
    if needs_image and channel_names == [str(i) for i in range(len(channel_names))]:
        logg.warning(
            f"Image '{image_key}' has positional channel names {channel_names}; per-channel "
            f"features will be index-named (e.g. 'Intensity_MeanIntensity__0'). Assign marker names via "
            f"`Image2DModel.parse(..., c_coords=[...])` for marker-named features."
        )

    # Correlation-only cp_measure with a single channel produces no features and
    # would crash cp_measure downstream; fail fast with an actionable message.
    if parsed.cp_flags and set(parsed.cp_flags) <= _CP_CORRELATION_KEYS and len(channel_names) < 2:
        raise ValueError(
            f"cp_measure correlation features require >=2 channels; got {len(channel_names)}. "
            f"Request other cp_measure features or pass an image with >=2 channels."
        )

    # Build cp_measure config once; the same dict is reused for every tile.
    cp_config = (
        _build_cp_config(
            parsed.cp_flags,
            channel_names,
            image_dtype=None if image_da is None else image_da.dtype,
            scaled=intensity_range is not None,
        )
        if parsed.cp_flags is not None
        else None
    )
    # one intensity range per channel for the whole image, so that every tile is scaled alike
    channel_ranges = None
    if cp_config is not None and image_da is not None:
        channel_ranges = _channel_ranges(image_da, channel_names, intensity_range)

    # --- Warmup: compute centroids without materializing full arrays ---
    cell_info = _compute_centroids(labels_da)
    if not cell_info:
        raise ValueError("No cells found in labels (all zeros).")

    H, W = yx_size(labels_da)

    # --- Tile ---
    # overlap_margin="auto" crops each tile to its owned cells' bounding boxes (+1 px);
    # not exposed -- a fixed margin either truncates boundary cells or wastes reads.
    granularity = parsed.cp_flags is not None and (not parsed.cp_flags or parsed.cp_flags.get("granularity", False))
    specs = build_tile_specs(
        (H, W),
        cell_info,
        tile_size=tile_size,
        overlap_margin="auto",
        pad=_GRANULARITY_PAD if granularity else 1,
        align=_GRANULARITY_ALIGN if granularity else 1,
    )
    total_tiles = len(specs)
    logg.info(f"Tiling input into {total_tiles} tile(s) of size {tile_size} px.")

    # Clamp BLAS/OpenMP per tile (tiny per-cell arrays oversubscribe otherwise);
    # the clamp lives inside the fn so it also reaches worker processes.
    def _process_one(spec, image_da, labels_da):
        with threadpool_limits(limits=1):
            if image_da is None:
                tile_lbl = extract_labels_tile_lazy(labels_da, spec)
                tile_img = np.empty((0, *tile_lbl.shape), np.float32)  # no channels: cp_measure shape groups only
            else:
                tile_img, tile_lbl = extract_tile_lazy(image_da, labels_da, spec)
            df = _featurize_tile(
                tile_img, tile_lbl, parsed, channel_names, cp_config=cp_config, channel_ranges=channel_ranges
            )
        # Report positions in the labels' pixel grid, not the tile crop's. The output
        # is float32, so cast here: half the memory and transfer per tile.
        return _shift_positions(df, origin[0] + spec.crop[0], origin[1] + spec.crop[1]).astype(np.float32)

    # cp_measure is GIL-bound, so kind="processes" (an active Client wins if set).
    results = _run_tiled(
        specs, _process_one, n_jobs=n_jobs, kind="processes", scatter=(image_da, labels_da), desc="tiles"
    )

    tile_dfs = [df for df in results if not df.empty]

    if not tile_dfs:
        raise ValueError("No features computed for any tile.")

    labels, arr, columns = _stack_tiles(tile_dfs, drop_constant_features)

    # --- Build AnnData ---
    # Exactly one of labels_key / shapes_key is set (enforced in _validate_inputs).
    region_key_value = labels_key or shapes_key

    if invalid_as_zero:
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    adata = ad.AnnData(X=arr)
    adata.var_names = columns

    adata.uns["spatialdata_attrs"] = {
        "region": region_key_value,
        "region_key": "region",
        "instance_key": "label_id",
    }
    adata.obs["region"] = pd.Categorical.from_codes(np.zeros(len(adata), dtype=np.int8), categories=[region_key_value])

    if shapes_key is not None and len(sdata.shapes[shapes_key]) == len(adata):
        adata.obs["label_id"] = sdata.shapes[shapes_key].index.values
    else:
        adata.obs["label_id"] = labels
    # obs_names are the cell's label-image ID (the label_id), as str for AnnData.
    adata.obs_names = adata.obs["label_id"].astype(str).values

    if inplace:
        # Key off the region (always set) plus the image key when present, so
        # image-derived tables are distinct from a labels-only one and all
        # "morphology_*" tables group together in sdata.tables.
        if key_added is None:
            suffix = f"_{image_key}" if image_key is not None else ""
            key_added = f"morphology_{region_key_value}{suffix}"
        sdata.tables[key_added] = TableModel.parse(adata)
        logg.info(f"Added {adata.n_obs} cells x {adata.n_vars} features to sdata.tables['{key_added}'].")
        return None
    return adata
