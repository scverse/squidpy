"""Emergent-seam detection for tile-boundary cut cells.

The MAD-based ``is_outlier`` gate in :func:`~squidpy.experimental.tl.calculate_tiling_qc`
flags cells whose boundary is unusually straight.  In dense tissue with a wide inter-FOV
gap -- and when a cut leaves only one segmentable half -- that signal is swamped: most real
cut cells are missed and interior cells are flagged instead.

This module adds a complementary, geometry-only detector that needs neither the FOV size
nor tile overlap, and works on single-sided cuts:

1. For every cell, collect **all** long, cardinal (axis-aligned) flat boundary runs, together
   with the depth of background lying just beyond each one.
2. Seam lines **emerge** as the coordinates where many such runs align -- a consensus over
   many cells -- with a wide inter-FOV gap spreading a seam into a band.  A peak counts as a
   seam when its aligned-edge count is too large to arise from edges scattered uniformly
   along the axis, so a weakly-populated seam is judged on its own evidence rather than
   against the strongest peak present.
3. A cell is flagged ``is_seam_cut`` iff any of its cardinal edges lies in a detected seam
   band and faces it.  Membership does not require a wide gap: once the seam's location is
   known, a close-gap or single-sided cut on that line counts too.

**Which edges vote** depends on what the data supports.  In packed tissue an ordinary facet
faces a neighbour one membrane away, so a wide background gap is rare and isolates the seam;
in sparse tissue nearly every edge faces open background and the gap says nothing, so all
edges vote and the alignment consensus carries detection alone.  The split between the two
gap classes and the choice of channel are both read off the observed gap distribution
(:func:`gap_channel`), never set by hand.

**No absolute-pixel thresholds.**  Every length scale is expressed as a ratio and resolved
at runtime against the data's own length scale ``D`` (the median cell equivalent diameter)
and the observed gap distribution, so the same defaults transfer across resolutions, cell
sizes and FOV pitches.

**Gaps must be probed on unmasked pixels.**  The caller measures background beyond an edge on
an occupancy array that includes cells belonging to *other* processing tiles.  Probing a
tile-masked array instead makes every neighbour dropped by masking look like open background,
which manufactures a seam along each processing tile border -- a detection result that would
depend on ``tile_size`` rather than on the data.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import poisson
from skimage.filters import threshold_otsu

if TYPE_CHECKING:
    from collections.abc import Mapping


# Defaults of the public seam knobs on `calculate_tiling_qc`; kept here so the stitcher can
# rehydrate tables written without them.
DEFAULT_EDGE_LENGTH_RATIO = 0.25
DEFAULT_PROBE_RATIO = 0.6
DEFAULT_GAP_SELECTIVITY_MAX = 0.25
DEFAULT_ALPHA = 0.01

# Fixed knobs.  The two pixel-grid constants describe the raster, not the tissue: scaling them
# with cell size would accept curved edges on large cells.  The four ``*_ratio`` slacks are
# fractions of the data's length scale ``D`` (median cell equivalent diameter).
_FLAT_TOL = 1.5
"""Maximum deviation (px) from a single coordinate for a run to count as flat."""
_BIN_WIDTH = 2.0
"""Seam histogram bin width (px)."""
_CLUSTER_RATIO = 1.4
"""Histogram peaks within this multiple of ``D`` merge into one seam band (spans the gap)."""
_BAND_MARGIN_RATIO = 0.15
"""Extra seam-band half-width, as a fraction of ``D``."""
_FLAG_TOL_RATIO = 0.25
"""Slack added to the band half-width when testing edge membership, as a fraction of ``D``."""
_FACE_SLACK_RATIO = 0.15
"""Slack allowing an edge slightly past the band centre to still face the seam, fraction of ``D``."""


def seam_params(
    *,
    edge_length_ratio: float = DEFAULT_EDGE_LENGTH_RATIO,
    probe_ratio: float = DEFAULT_PROBE_RATIO,
    gap_selectivity_max: float = DEFAULT_GAP_SELECTIVITY_MAX,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, float]:
    """All ten seam-detection values, as recorded in ``.uns["tiling_qc"]["seam_params"]``.

    The four public knobs come from :func:`~squidpy.experimental.tl.calculate_tiling_qc`; the
    rest are the module constants.  Recording all of them lets
    :func:`~squidpy.experimental.tl.assign_stitch_groups` extract cut edges with exactly the
    thresholds the cells were flagged with.
    """
    return {
        "edge_length_ratio": float(edge_length_ratio),
        "probe_ratio": float(probe_ratio),
        "gap_selectivity_max": float(gap_selectivity_max),
        "alpha": float(alpha),
        "flat_tol": _FLAT_TOL,
        "bin_width": _BIN_WIDTH,
        "cluster_ratio": _CLUSTER_RATIO,
        "band_margin_ratio": _BAND_MARGIN_RATIO,
        "flag_tol_ratio": _FLAG_TOL_RATIO,
        "face_slack_ratio": _FACE_SLACK_RATIO,
    }


@dataclass(frozen=True, slots=True)
class SeamScale:
    """Seam-detection values resolved against the data's length scale ``D`` (pixels).

    The ratios are dimensionless by design, but every consumer needs them in pixels.
    Resolving once and passing this object keeps the arithmetic -- and the ``max(3, ...)``
    floors -- in a single place, so seam *detection* and the stitcher's edge *extraction*
    cannot resolve the same knob to two different pixel values.
    """

    diameter: float
    min_len: int
    probe_depth: int
    flag_tol: float
    face_slack: float
    cluster_gap: float
    band_margin: float
    flat_tol: float
    bin_width: float
    alpha: float
    gap_selectivity_max: float


def resolve_seam_scale(params: Mapping[str, float], diameter: float) -> SeamScale:
    """Resolve a :func:`seam_params` dict against ``D`` (median cell diameter).

    Keys missing from ``params`` fall back to the current defaults.
    """
    p = {**seam_params(), **{k: float(v) for k, v in params.items()}}
    diameter = float(diameter)
    return SeamScale(
        diameter=diameter,
        min_len=max(3, int(round(p["edge_length_ratio"] * diameter))),
        probe_depth=max(3, int(round(p["probe_ratio"] * diameter))),
        flag_tol=p["flag_tol_ratio"] * diameter,
        face_slack=p["face_slack_ratio"] * diameter,
        cluster_gap=p["cluster_ratio"] * diameter,
        band_margin=p["band_margin_ratio"] * diameter,
        flat_tol=p["flat_tol"],
        bin_width=p["bin_width"],
        alpha=p["alpha"],
        gap_selectivity_max=p["gap_selectivity_max"],
    )


def _dominant_flat_line(extreme: np.ndarray, present: np.ndarray, flat_tol: float) -> tuple[float, int, int]:
    """Longest flat run on one side of a cell, at *any* coordinate (not just the extreme).

    A cut leaves a straight boundary that is a plateau in the per-index extreme coordinate --
    but that plateau need not be at the cell's outermost point (a wide cell can have a partial
    cut plus other geometry).  Every distinct extreme value is a candidate line; the one whose
    within-``flat_tol`` run of consecutive present indices is longest wins, returned as
    ``(coord, start, length)``.

    All candidates are tested in one pass: the (candidate x index) membership matrix is
    flattened with a False separator column, so a single run-length scan over the flat array
    finds the longest run of any candidate.  This sits in the innermost loop of the seam pass
    -- four sides for every cell in the dataset -- so the per-candidate Python scan it replaces
    was a measurable share of the runtime.
    """
    cand = np.unique(np.round(extreme[present]))
    if cand.size == 0:
        return 0.0, 0, 0
    on = (np.abs(extreme[None, :] - cand[:, None]) <= flat_tol) & present[None, :]
    padded = np.zeros((on.shape[0], on.shape[1] + 1), dtype=np.int8)
    padded[:, :-1] = on
    diffs = np.diff(np.concatenate(([np.int8(0)], padded.ravel())))
    starts = np.flatnonzero(diffs == 1)
    if starts.size == 0:
        return 0.0, 0, 0
    lengths = np.flatnonzero(diffs == -1) - starts
    best = int(lengths.argmax())  # ties resolve to the lowest candidate, then leftmost run
    row, col = divmod(int(starts[best]), padded.shape[1])
    return float(cand[row]), col, int(lengths[best])


def _probe_gap(
    occupancy: np.ndarray, *, axis: str, coord: int, side: int, run_lo: int, run_hi: int, probe_depth: int
) -> float:
    """Median count of consecutive background pixels just outside a flat edge (tile-local coords).

    ``occupancy`` must mark **every** cell in the neighbourhood, not only the ones owned by the
    current processing tile -- otherwise a neighbour dropped by tile masking reads as background
    and an ordinary membrane is mistaken for a seam gap.
    """
    height, width = occupancy.shape
    step = 1 if side == -1 else -1
    # .tolist() keeps the sampled positions identical while making each `occupancy[y, x]`
    # a fast int index rather than a numpy-scalar one.
    idxs = np.linspace(run_lo, run_hi - 1, min(9, max(1, run_hi - run_lo))).astype(int).tolist()
    depths = []
    for t in idxs:
        d = 0
        for k in range(1, probe_depth + 1):
            y, x = (t, coord + step * k) if axis == "v" else (coord + step * k, t)
            if not (0 <= y < height and 0 <= x < width) or occupancy[y, x]:
                break
            d += 1
        depths.append(d)
    return float(median(depths)) if depths else 0.0


def cell_flat_edges(
    mask: np.ndarray,
    *,
    occupancy: np.ndarray,
    bbox: tuple[int, int, int, int],
    origin: tuple[int, int],
    min_len: int,
    flat_tol: float,
    probe_depth: int,
) -> list[dict[str, Any]]:
    """All cardinal flat boundary runs of one cell (multiple per cell; global coordinates).

    ``occupancy`` is the boolean occupancy of the surrounding crop **including cells not owned
    by the current tile** -- see :func:`_probe_gap`.

    Returns a list of ``{"axis": "v"|"h", "coord": float, "span": int, "side": +1|-1, "gap": float}``
    -- one per side (right/left/bottom/top) whose longest flat run reaches ``min_len``.  ``gap`` is
    the background depth just beyond the edge (used later to separate seam cuts from touching facets).
    Length filtering against the data scale and gap thresholding are applied by the caller.
    """
    y0, x0, _, _ = bbox
    oy, ox = origin
    height, width = mask.shape
    rows = mask.any(1)
    cols = mask.any(0)
    rightmost = np.where(rows, width - 1 - mask[:, ::-1].argmax(1), np.nan).astype(float)
    leftmost = np.where(rows, mask.argmax(1), np.nan).astype(float)
    bottommost = np.where(cols, height - 1 - mask[::-1, :].argmax(0), np.nan).astype(float)
    topmost = np.where(cols, mask.argmax(0), np.nan).astype(float)

    out: list[dict[str, Any]] = []
    for axis, extreme, present, side in [
        ("v", rightmost, rows, -1),
        ("v", leftmost, rows, +1),
        ("h", bottommost, cols, -1),
        ("h", topmost, cols, +1),
    ]:
        if int(present.sum()) < min_len:
            continue
        c, s, ln = _dominant_flat_line(extreme, present, flat_tol)
        if ln < min_len:
            continue
        c_round = int(round(c))
        if axis == "v":  # perp = x (column); parallel/along-seam = y (row)
            perp_local, run_lo, run_hi = x0 + c_round, y0 + s, y0 + s + ln
            coord_global, ext_lo, ext_hi = ox + perp_local, oy + run_lo, oy + run_hi
        else:  # perp = y (row); parallel/along-seam = x (column)
            perp_local, run_lo, run_hi = y0 + c_round, x0 + s, x0 + s + ln
            coord_global, ext_lo, ext_hi = oy + perp_local, ox + run_lo, ox + run_hi
        gap = _probe_gap(
            occupancy, axis=axis, coord=perp_local, side=side, run_lo=run_lo, run_hi=run_hi, probe_depth=probe_depth
        )
        out.append(
            {
                "axis": axis,
                "coord": float(coord_global),
                "span": int(ln),
                "side": int(side),
                "gap": gap,
                "extent": (float(ext_lo), float(ext_hi)),
            }
        )
    return out


def _otsu_gap_split(gaps: np.ndarray) -> float:
    """Otsu split of the observed edge-gap distribution (returns the threshold in pixels).

    The two classes are physical: an edge either faces a neighbour across a thin membrane, or
    it faces open background.  Taking the split from the data replaces a hand-set multiple of
    an estimated membrane width, and adapts to imaging resolution and segmentation style.

    Gaps are small integer pixel depths, which skimage histograms one-bin-per-value, so there
    is no bin count to tune.  The ``+ 0.5`` puts the threshold between the two integer classes,
    matching the ``>=`` test in :func:`gap_channel`.
    """
    g = np.rint(gaps[np.isfinite(gaps)]).astype(int)
    if g.size == 0:
        return float("inf")
    if np.unique(g).size < 2:
        # A single distinct gap has no split; treat every edge as below threshold so the
        # caller falls back to the all-edges channel rather than filtering on noise.
        return float(g[0] + 1)
    return float(threshold_otsu(g)) + 0.5


def gap_channel(edges: list[dict[str, Any]], *, gap_selectivity_max: float) -> tuple[float, float, bool]:
    """Choose the edge channel the data supports.

    Returns ``(threshold, selectivity, use_wide_gap)`` -- the data-derived gap split, the
    fraction of edges above it, and whether that split is selective enough to filter on.
    The wide-gap channel is used only while at most ``gap_selectivity_max`` of the edges
    pass the split, i.e. only while the split actually discriminates: in packed tissue an
    ordinary facet faces a neighbour one membrane away, so a wide gap is rare (3-5% measured
    on CosMx breast); in sparse tissue almost every edge faces open background (45-48%).
    """
    gaps = np.array([e["gap"] for e in edges], dtype=float)
    if gaps.size == 0:
        return float("inf"), 0.0, False
    thresh = _otsu_gap_split(gaps)
    selectivity = float(np.mean(gaps >= thresh))
    return thresh, selectivity, selectivity <= gap_selectivity_max


def _min_significant_count(n_edges: int, n_bins: int, window: int, alpha: float) -> float:
    """Smallest smoothed bin count not explainable by uniformly scattered edges.

    Under the null the edges are spread uniformly along the axis, so the count in a
    ``2*window+1`` bin neighbourhood is Poisson with mean ``n_edges*(2*window+1)/n_bins``.
    The threshold is that distribution's upper tail at ``alpha``, Bonferroni-corrected over
    the bins tested.  Both inputs come from the data, so the test transfers across datasets
    where a fixed height ratio would not.
    """
    if n_edges == 0 or n_bins == 0:
        return float("inf")
    lam = n_edges * (2 * window + 1) / n_bins
    return float(max(3.0, poisson.isf(alpha / n_bins, lam) + 1))


def detect_seams(
    edges: list[dict[str, Any]],
    extent_x: int,
    extent_y: int,
    scale: SeamScale,
    channel: tuple[float, float, bool] | None = None,
) -> dict[str, list[tuple[float, float, int]]]:
    """Locate seam bands per axis from the aligned edges the data supports.

    Two channels carry the seam signal in different tissue regimes, and the selectivity of the
    gap split decides which one is used (:func:`gap_channel`):

    * **wide-gap edges** -- in packed tissue an ordinary facet faces a neighbour one membrane
      away, so a wide gap is rare and isolates the seam cleanly.
    * **all edges** -- in sparse tissue nearly every edge faces open background, so the gap
      carries no information about seams and the alignment consensus carries detection alone.

    A peak becomes a seam when its aligned-edge count is too large to arise from edges
    scattered uniformly along the axis (:func:`_min_significant_count`), so a weakly-populated
    seam is judged on its own significance rather than against the strongest peak on its axis.

    Pass ``channel`` when the caller has already run :func:`gap_channel` (it is also useful as
    a diagnostic), to avoid a second pass over every edge in the dataset.

    Returns ``{"v": [(centre, half_width, count), ...], "h": [...]}``.
    """
    d = scale.diameter
    bin_w = scale.bin_width
    gap_thresh, _selectivity, use_wide_gap = (
        channel if channel is not None else gap_channel(edges, gap_selectivity_max=scale.gap_selectivity_max)
    )

    out: dict[str, list[tuple[float, float, int]]] = {}
    for axis, extent in (("v", extent_x), ("h", extent_y)):
        coords = np.array(
            [e["coord"] for e in edges if e["axis"] == axis and (not use_wide_gap or e["gap"] >= gap_thresh)]
        )
        if coords.size == 0:
            out[axis] = []
            continue
        bins = np.arange(0, extent + bin_w, bin_w)
        hist, _ = np.histogram(coords, bins=bins)
        # Smooth only for sub-pixel wobble (small window); the CLUSTER step below is what
        # widens a seam across the inter-FOV gap -- over-smoothing here collapses the gap's
        # twin peaks into one narrow band and loses the far-side cells.
        win = max(1, int(round((0.12 * d) / bin_w)))
        smooth = np.convolve(hist, np.ones(2 * win + 1), mode="same")
        height = _min_significant_count(coords.size, hist.size, win, scale.alpha)
        peaks, _ = find_peaks(smooth, height=height, distance=1)
        if peaks.size == 0:
            out[axis] = []
            continue
        centres = bins[peaks] + bin_w / 2
        counts = smooth[peaks].astype(float)
        order = np.argsort(centres)
        centres, counts = centres[order], counts[order]
        # Peaks closer together than `cluster_gap` belong to one seam: a wide inter-FOV gap
        # puts one peak on each of its sides.
        splits = np.flatnonzero(np.diff(centres) > scale.cluster_gap) + 1
        bands = []
        for cl in np.split(np.arange(centres.size), splits):
            cc, ww = centres[cl], counts[cl]
            bands.append(
                (
                    float(np.average(cc, weights=ww)),
                    float((cc.max() - cc.min()) / 2 + scale.band_margin),
                    int(ww.sum()),
                )
            )
        out[axis] = bands
    return out


def seam_offset(
    edge: dict[str, Any],
    bands: list[tuple[float, float, int]],
    scale: SeamScale,
) -> float | None:
    """Distance from ``edge`` to the seam band it lies on and faces, or ``None`` if it does neither.

    This is the definition of "this edge is a seam cut", and both stages must apply it
    identically: :func:`flag_cells_on_seams` decides which cells `calculate_tiling_qc` marks,
    and the stitcher decides which edges may be paired.  Sharing one predicate is what makes
    those two agree -- when it lived in both modules the copies drifted apart silently.
    """
    best: float | None = None
    for centre, half, _cnt in bands:
        signed = centre - edge["coord"]
        if abs(signed) > half + scale.flag_tol:
            continue
        faces = (signed >= -scale.face_slack) if edge["side"] == -1 else (signed <= scale.face_slack)
        if faces and (best is None or abs(signed) < best):
            best = abs(signed)
    return best


def flag_cells_on_seams(
    edges_by_cell: dict[int, list[dict[str, Any]]],
    seams: dict[str, list[tuple[float, float, int]]],
    scale: SeamScale,
) -> dict[int, float]:
    """Return ``{cell_id: seam_dist}`` for every cell with a cardinal edge on and facing a seam.

    Once a seam is detected, membership does **not** require a wide gap -- a genuine two-sided
    cut whose other half sits close still counts, because its edge lies on the seam consensus.
    """
    flagged: dict[int, float] = {}
    for cid, edges in edges_by_cell.items():
        dists = [d for e in edges if (d := seam_offset(e, seams[e["axis"]], scale)) is not None]
        if dists:
            flagged[cid] = min(dists)
    return flagged
