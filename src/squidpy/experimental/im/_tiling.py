"""Cell-aware tiling for large images.

Splits a label image into overlapping tiles such that every cell is fully
contained in exactly one tile.  Cells are assigned to tiles by centroid:
the tile whose non-overlapping base region contains the centroid owns the
cell.  Non-owned cells are zeroed out in each tile's mask so that
downstream processing never double-counts.

All functions accept pre-computed centroid dicts and image shapes; they
never materialize the full image or label array.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import xarray as xr
from skimage.measure import regionprops

from squidpy._utils import get_n_processes, thread_map
from squidpy._validators import assert_non_negative, assert_positive


def yx_size(da: xr.DataArray) -> tuple[int, int]:
    """``(height, width)`` of a DataArray, falling back to its last two axes."""
    return int(da.sizes.get("y", da.shape[-2])), int(da.sizes.get("x", da.shape[-1]))


def _as_2d(arr: np.ndarray) -> np.ndarray:
    """Drop singleton leading dims so a labels array is 2-D."""
    return arr.squeeze() if arr.ndim > 2 else arr


def _materialize(da_slice: xr.DataArray) -> np.ndarray:
    """Materialize a crop to numpy with the synchronous scheduler.

    Tiles already run on a thread pool, so each read stays on its tile's thread
    instead of going through dask's own pool. No-op for numpy-backed arrays.
    """
    return da_slice.compute(scheduler="synchronous").values


@dataclass(frozen=True)
class CellInfo:
    """Centroid and bounding box for a single label."""

    label: int
    centroid_y: float
    centroid_x: float
    bbox_h: int  # height of bounding box
    bbox_w: int  # width of bounding box
    bbox_y0: int = 0  # top edge (row) of bounding box
    bbox_x0: int = 0  # left edge (col) of bounding box


@dataclass(frozen=True)
class TileSpec:
    """Specification for a single tile.

    Attributes
    ----------
    base
        The non-overlapping region ``(y0, x0, y1, x1)`` used for centroid
        ownership.  Tiles partition the image into a grid of base regions.
    crop
        The region ``(y0, x0, y1, x1)`` that contains every owned cell.
        This is the actual slice extracted from the image/labels.
    owned_ids
        Label IDs whose centroid falls inside ``base``.  Only these labels
        are kept in the tile's mask; all others are zeroed out.
    """

    base: tuple[int, int, int, int]
    crop: tuple[int, int, int, int]
    owned_ids: frozenset[int]


# Centroid computation


def compute_cell_info(labels: np.ndarray) -> dict[int, CellInfo]:
    """Compute centroid and bounding-box size for every label from a numpy array.

    Parameters
    ----------
    labels
        2-D integer label image where 0 is background.

    Returns
    -------
    Mapping from label ID to :class:`CellInfo`.
    """
    props = regionprops(labels)
    info: dict[int, CellInfo] = {}
    for p in props:
        min_row, min_col, max_row, max_col = p.bbox
        info[p.label] = CellInfo(
            label=p.label,
            centroid_y=p.centroid[0],
            centroid_x=p.centroid[1],
            bbox_h=max_row - min_row,
            bbox_w=max_col - min_col,
            bbox_y0=min_row,
            bbox_x0=min_col,
        )
    return info


@dataclass
class _Accum:
    """Per-label running totals while streaming chunks (a cell may span chunks)."""

    sum_y: float = 0.0  # centroid_y * area, summed across chunks (for area-weighted centroid)
    sum_x: float = 0.0
    area: float = 0.0
    min_y: float = np.inf
    max_y: float = -np.inf
    min_x: float = np.inf
    max_x: float = -np.inf


def compute_cell_info_tiled(
    labels_da: xr.DataArray,
    chunk_size: int = 4096,
) -> dict[int, CellInfo]:
    """Compute per-label centroids and bounding boxes without materializing the full array.

    The labels are read in ``chunk_size`` blocks. This chunking is internal to the
    scan and is independent of the featurization tiles from :func:`build_tile_specs`.
    A label spanning a block boundary is partitioned across blocks; its centroid is
    recovered as the area-weighted mean of the per-block centroids and its bounding
    box as the union of the per-block boxes.

    Parameters
    ----------
    labels_da
        2-D (y, x) dask-backed xarray DataArray.
    chunk_size
        Side length in pixels of each read block.
    """
    height, width = yx_size(labels_da)
    accums: dict[int, _Accum] = {}

    for y0 in range(0, height, chunk_size):
        for x0 in range(0, width, chunk_size):
            chunk = _as_2d(labels_da.isel(y=slice(y0, y0 + chunk_size), x=slice(x0, x0 + chunk_size)).values)
            for prop in regionprops(chunk):
                a = accums.setdefault(prop.label, _Accum())
                area = float(prop.area)
                a.area += area
                a.sum_y += (prop.centroid[0] + y0) * area
                a.sum_x += (prop.centroid[1] + x0) * area
                a.min_y, a.max_y = min(a.min_y, prop.bbox[0] + y0), max(a.max_y, prop.bbox[2] + y0)
                a.min_x, a.max_x = min(a.min_x, prop.bbox[1] + x0), max(a.max_x, prop.bbox[3] + x0)

    return {
        lid: CellInfo(
            label=lid,
            centroid_y=a.sum_y / a.area,
            centroid_x=a.sum_x / a.area,
            bbox_h=int(a.max_y - a.min_y),
            bbox_w=int(a.max_x - a.min_x),
            bbox_y0=int(a.min_y),
            bbox_x0=int(a.min_x),
        )
        for lid, a in accums.items()
        if lid != 0
    }


# Tile spec building


def build_tile_specs(
    grid_shape: tuple[int, int],
    cell_info: dict[int, CellInfo],
    *,
    tile_size: int = 2048,
    overlap_margin: int | Literal["auto"] = "auto",
    pad: int = 1,
    align: int = 1,
) -> list[TileSpec]:
    """Build tile specifications from pre-computed centroids.

    No pixel data is needed, only the grid dimensions and centroid dict.

    Parameters
    ----------
    grid_shape
        ``(height, width)`` of the full-resolution labels grid.
    cell_info
        Pre-computed centroids from :func:`compute_cell_info` or
        :func:`compute_cell_info_tiled`.
    tile_size
        Side length of the non-overlapping base grid cells.
    overlap_margin
        ``"auto"`` crops each tile to the union of its owned cells' bounding
        boxes plus ``pad`` pixels, so every owned cell is whole and has
        background around its boundary (edge and radial features need 1 px).
        An integer instead adds that fixed margin around the base region.
    pad
        Context in pixels around the owned cells for ``overlap_margin="auto"``.
    align
        Snap each crop's origin down, and its size up, to multiples of
        ``align`` pixels, for features that sample the crop on a grid anchored
        at its origin.

    Returns
    -------
    List of :class:`TileSpec`, one per grid cell that owns at least one
    label.  Empty tiles (no cells) are omitted.
    """
    height, width = grid_shape
    assert_positive(tile_size, name="tile_size")

    margin = None if overlap_margin == "auto" else int(overlap_margin)
    if margin is not None:
        assert_non_negative(margin, name="overlap_margin")

    cell_to_tile: dict[int, tuple[int, int]] = {}
    for lid, cell in cell_info.items():
        tile_row = min(int(cell.centroid_y) // tile_size, (height - 1) // tile_size)
        tile_col = min(int(cell.centroid_x) // tile_size, (width - 1) // tile_size)
        cell_to_tile[lid] = (tile_row, tile_col)

    tile_to_cells: dict[tuple[int, int], set[int]] = {}
    for lid, key in cell_to_tile.items():
        tile_to_cells.setdefault(key, set()).add(lid)

    specs: list[TileSpec] = []
    for (row, col), owned in sorted(tile_to_cells.items()):
        by0 = row * tile_size
        bx0 = col * tile_size
        by1 = min(by0 + tile_size, height)
        bx1 = min(bx0 + tile_size, width)

        if margin is None:
            cells = [cell_info[lid] for lid in owned]
            cy0 = max(min(c.bbox_y0 for c in cells) - pad, 0)
            cx0 = max(min(c.bbox_x0 for c in cells) - pad, 0)
            cy1 = min(max(c.bbox_y0 + c.bbox_h for c in cells) + pad, height)
            cx1 = min(max(c.bbox_x0 + c.bbox_w for c in cells) + pad, width)
        else:
            cy0 = max(by0 - margin, 0)
            cx0 = max(bx0 - margin, 0)
            cy1 = min(by1 + margin, height)
            cx1 = min(bx1 + margin, width)

        if align > 1:
            cy0, cx0 = cy0 - cy0 % align, cx0 - cx0 % align
            cy1 = min(cy1 + (cy0 - cy1) % align, height)
            cx1 = min(cx1 + (cx0 - cx1) % align, width)

        specs.append(
            TileSpec(
                base=(by0, bx0, by1, bx1),
                crop=(cy0, cx0, cy1, cx1),
                owned_ids=frozenset(owned),
            )
        )

    return specs


# Tile extraction


def extract_tile_lazy(
    image_da: xr.DataArray,
    labels_da: xr.DataArray,
    spec: TileSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a tile from dask-backed xarray arrays.

    Materializes only the tile's crop region (~2k x 2k), not the full image.

    Parameters
    ----------
    image_da
        ``(c, y, x)`` dask-backed DataArray.
    labels_da
        ``(y, x)`` dask-backed DataArray.
    spec
        Tile specification.

    Returns
    -------
    tile_image
        ``(C, crop_h, crop_w)`` numpy array.
    tile_labels
        ``(crop_h, crop_w)`` numpy array with non-owned cells zeroed.
    """
    cy0, cx0, cy1, cx1 = spec.crop
    tile_image = _materialize(image_da.isel(y=slice(cy0, cy1), x=slice(cx0, cx1)))
    return tile_image, extract_labels_tile_lazy(labels_da, spec)


def extract_labels_tile_lazy(
    labels_da: xr.DataArray,
    spec: TileSpec,
) -> np.ndarray:
    """Extract a labels-only tile from a dask-backed DataArray.

    Like :func:`extract_tile_lazy` but skips the image entirely.
    Materializes only the crop region.

    Parameters
    ----------
    labels_da
        ``(y, x)`` dask-backed DataArray.
    spec
        Tile specification.

    Returns
    -------
    ``(crop_h, crop_w)`` numpy array with non-owned cells zeroed.
    """
    cy0, cx0, cy1, cx1 = spec.crop
    tile_labels = _as_2d(_materialize(labels_da.isel(y=slice(cy0, cy1), x=slice(cx0, cx1))).copy())
    _zero_non_owned(tile_labels, spec.owned_ids)
    return tile_labels


def _zero_non_owned(tile_labels: np.ndarray, owned_ids: frozenset[int]) -> None:
    """Zero out labels not in *owned_ids* (in-place).

    Uses a boolean lookup table indexed by label ID for O(n) per-pixel
    cost when label IDs are dense.  Falls back to :func:`numpy.isin`
    when the maximum label ID is large relative to the tile size, so
    sparse-but-large ID spaces (e.g. globally-unique segmentation IDs
    from multi-FOV pipelines) don't allocate an oversized LUT.
    """
    if tile_labels.size == 0:
        return

    if not owned_ids:
        tile_labels[:] = 0
        return

    max_id = int(tile_labels.max())
    # LUT is cheaper than np.isin only when max_id fits in roughly one
    # tile's worth of bool entries; above that, the alloc dominates.
    if max_id < tile_labels.size:
        lut = np.zeros(max_id + 1, dtype=bool)
        for lid in owned_ids:
            if lid <= max_id:
                lut[lid] = True
        tile_labels[~lut[tile_labels]] = 0
    else:
        owned_arr = np.fromiter(owned_ids, dtype=tile_labels.dtype, count=len(owned_ids))
        tile_labels[~np.isin(tile_labels, owned_arr)] = 0


def _run_tiled(
    specs: Sequence[Any],
    process_fn: Callable[[Any], Any],
    *,
    n_jobs: int | None = 1,
    desc: str = "tiles",
) -> list[Any]:
    """Run ``process_fn(spec)`` over tile ``specs`` on ``n_jobs`` threads; return results in spec order.

    ``n_jobs``: ``1``/`None` is serial, ``-1`` all available cores, ``0`` and ``< -1`` raise.
    The per-tile work has to release the GIL for the threads to scale.
    """
    workers = min(get_n_processes(n_jobs), len(specs))  # never more threads than tiles
    return thread_map(process_fn, specs, n_jobs=max(workers, 1), show_progress_bar=True, unit=desc)
