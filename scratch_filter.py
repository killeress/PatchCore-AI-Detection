"""Flag scratch rescues in place, keeping every anomaly tile for audit."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
import logging
import math
from numbers import Integral
import time
from typing import TYPE_CHECKING

import cv2
import numpy as np

from capi_config import (
    DEFAULT_SCRATCH_MATCH_DONOR_MIN_SCORE,
    DEFAULT_SCRATCH_MATCH_RADIUS_PRODUCT_PX,
    normalize_scratch_match_donor_min_score,
    normalize_scratch_match_radius,
)
from capi_cuda_diagnostics import cuda_stage, trace_call
from capi_preprocess import map_image_coord_to_product
from capi_station_adapter import StationAdapter

if TYPE_CHECKING:
    from capi_inference import ImageResult, TileInfo

logger = logging.getLogger("capi.scratch")

_THR_CLAMP = 0.9999
_INVALID_PEAK_SOURCES = frozenset({"aoi_roi_empty", "aoi_insufficient_coverage"})


def _is_int(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _skip_reason(tile: TileInfo) -> str:
    if tile.is_bomb:
        return "bomb"
    if getattr(tile, "is_aoi_coord_below_threshold", False):
        return "below threshold"
    context = tile.decision_context or {}
    coverage = context.get("aoi_crop_coverage") or {}
    if (getattr(tile, "insufficient_coverage", False) or coverage.get("insufficient_coverage")
            or coverage.get("status") == "insufficient_coverage"):
        return "insufficient_coverage"
    residual = (context.get("aoi_dust_residual") or {}).get("status")
    if residual in ("remaining", "unconfirmed"):
        return f"ROI residual {residual}"
    return ""


def _has_aoi_judgment_roi(tile: TileInfo) -> bool:
    if getattr(tile, "aoi_roi_mask", None) is not None:
        return True
    roi = (tile.decision_context or {}).get("aoi_judgment_roi")
    return isinstance(roi, dict) and bool(roi.get("enabled"))


def _single_heatmap_component(anomaly_map) -> bool:
    if anomaly_map is None:
        return False
    arr = np.asarray(anomaly_map)
    if arr.ndim != 2 or arr.size == 0:
        return False
    binary = (np.isfinite(arr) & (arr > 0)).astype(np.uint8)
    if not np.any(binary):
        return False
    count, _ = cv2.connectedComponents(binary, connectivity=8)
    return (count - 1) == 1


def _has_confirmed_single_defect(tile: TileInfo, anomaly_map=None) -> bool:
    detail_text = str(getattr(tile, "dust_detail_text", "") or "")
    if "OMIT_OVEREXPOSED" in detail_text:
        return False
    # Prefer explicit per-region / two-stage breakdowns when OMIT saw dust.
    breakdowns = [
        regions for regions in (tile.dust_region_details, tile.dust_two_stage_features)
        if regions
    ]
    if breakdowns:
        return all(
            sum(not region.get("is_dust", False) for region in regions) <= 1
            for regions in breakdowns
        )
    # When OMIT ran cleanly (NO_DUST fast path), dust_region_details stays None;
    # verify from the ROI-limited above-threshold heatmap that only one region exists.
    if "NO_DUST" in detail_text:
        return _single_heatmap_component(anomaly_map)
    return False


def _can_share(tile: TileInfo, anomaly_map=None) -> bool:
    if (_skip_reason(tile) or tile.is_suspected_dust_or_scratch or tile.is_in_exclude_zone
            or tile.is_bright_spot_detection or tile.is_half_spot_detection
            or tile.zone in ("bright_spot", "half_spot") or tile.bomb_remaining_points
            or (tile.edge_light_leak_result or {}).get("rescue_applied")):
        return False
    return _has_aoi_judgment_roi(tile) and _has_confirmed_single_defect(tile, anomaly_map)


def _peak_product_xy(
    result: ImageResult,
    tile: TileInfo,
    resolution: tuple[int, int],
) -> tuple[int, int] | None:
    px = getattr(tile, "anomaly_peak_x", -1)
    py = getattr(tile, "anomaly_peak_y", -1)
    if not (_is_int(px) and _is_int(py)) or px < 0 or py < 0:
        return None
    if getattr(tile, "anomaly_peak_source", "") in _INVALID_PEAK_SOURCES:
        return None
    bounds = getattr(result, "raw_bounds", None) or getattr(result, "otsu_bounds", None)
    if not bounds or len(bounds) != 4:
        return None
    x1, y1, x2, y2 = bounds
    if x2 <= x1 or y2 <= y1:
        return None
    return map_image_coord_to_product(
        int(px), int(py), bounds, resolution, getattr(result, "panel_polygon", None),
    )


def _product_distance(a: TileInfo, b: TileInfo) -> float:
    return math.dist((a.aoi_product_x, a.aoi_product_y), (b.aoi_product_x, b.aoi_product_y))


def _unique_neighbors(points, xs, index, radius):
    """Return nearby indices in order, or none on competing screens or differing codes."""
    x = xs[index]
    _, anchor_code, _, anchor = points[index]
    neighbors = []
    screens = set()
    for j in range(bisect_left(xs, x - radius), bisect_right(xs, x + radius)):
        screen, code, _, candidate = points[j]
        if _product_distance(anchor, candidate) > radius:
            continue
        if code != anchor_code or screen in screens:
            return []
        screens.add(screen)
        neighbors.append(j)
    return neighbors


def _position_groups(results, station, resolution, radius):
    """Find isolated cliques with one anchor per lighting, matching code, and diameter <= radius."""
    if not radius or not resolution or len(results) < 2:
        return []
    width, height = resolution
    if width <= 0 or height <= 0:
        return []
    by_panel = defaultdict(list)
    anomaly_maps = {}
    for result in results:
        screen = station.image_prefix(result.image_path.name)
        if screen not in station.inference_prefixes:
            continue
        for tile, _, anomaly_map in (result.anomaly_tiles or ()):
            anomaly_maps[id(tile)] = anomaly_map
        for tile in result.tiles:
            if not tile.is_aoi_coord_tile or str(tile.aoi_coordinate_space or "product").lower() != "product":
                continue
            code = (tile.aoi_defect_code or "").strip().upper()
            x, y = tile.aoi_product_x, tile.aoi_product_y
            if (not code or code == "BOMB_FORCE" or not _is_int(x) or not _is_int(y)
                    or not (0 <= x <= width and 0 <= y <= height) or (x, y) == (0, 0)):
                continue
            if tile.aoi_source_prefix and station.image_prefix(tile.aoi_source_prefix) != screen:
                continue
            by_panel[result.image_path.parent].append((screen, code, result, tile))

    groups = []
    for points in by_panel.values():
        points.sort(key=lambda p: (int(p[3].aoi_product_x), int(p[3].aoi_product_y), p[0], int(p[3].tile_id)))
        xs = [int(tile.aoi_product_x) for _, _, _, tile in points]
        neighbors = [_unique_neighbors(points, xs, i, radius) for i in range(len(points))]
        for i, group in enumerate(neighbors):
            if len(group) < 2 or i != group[0]:
                continue
            # Every member must see the same group. Adjacent A-B-C chains
            # with distant endpoints are left to individual review.
            if any(neighbors[j] != group for j in group):
                continue
            members = []
            for j in group:
                _, _, result, tile = points[j]
                if id(tile) not in anomaly_maps or not _can_share(tile, anomaly_maps[id(tile)]):
                    continue
                peak_xy = _peak_product_xy(result, tile, (width, height))
                if peak_xy is None:
                    logger.debug(
                        "[scratch] %s tile#%s: excluded from cross-screen sharing (missing valid peak)",
                        result.image_path.name, tile.tile_id,
                    )
                    continue
                members.append((result.image_path.name, tile, peak_xy))
            if len(members) > 1:
                groups.append(members)
    return groups


class ScratchFilter:
    def __init__(self, classifier, safety_multiplier: float = 1.1):
        self._classifier = classifier
        self._safety = float(safety_multiplier)
        raw = classifier.conformal_threshold * self._safety
        self.effective_threshold = min(raw, _THR_CLAMP)

    def apply_to_image_result(self, image_result: ImageResult) -> None:
        self.apply_to_panel_results(
            [image_result],
            station=StationAdapter(),
            product_resolution=None,
            radius_product_px=0,
        )

    def apply_to_panel_results(
        self,
        results: list[ImageResult],
        *,
        station: StationAdapter,
        product_resolution,
        radius_product_px: int = DEFAULT_SCRATCH_MATCH_RADIUS_PRODUCT_PX,
        donor_min_score: float = DEFAULT_SCRATCH_MATCH_DONOR_MIN_SCORE,
    ) -> None:
        radius = normalize_scratch_match_radius(radius_product_px)
        peak_radius = int(math.ceil(radius * 1.5))
        donor_min = normalize_scratch_match_donor_min_score(donor_min_score)
        donor_threshold = min(max(self.effective_threshold, donor_min), _THR_CLAMP)

        # The classifier is cached across panels. Matches and prior decisions
        # must be local to this invocation, including when reusing result objects.
        for result in results:
            result.scratch_filter_count = 0
            result.scratch_elapsed_ms = 0.0
            for tile, _, _ in (result.anomaly_tiles or ()):
                tile.scratch_filtered = False
                tile.scratch_score = 0.0
                tile.scratch_infer_ms = None
                if tile.decision_context:
                    tile.decision_context.pop("scratch_same_position", None)

        # Pass 1: score every reviewable tile independently so every peer keeps
        # its own local_score for audit and results never depend on image order.
        for result in results:
            if result.anomaly_tiles:
                self._classify_image(result, station)

        # Pass 2: propagate high-confidence direct hits to isolated peers whose
        # actual PatchCore peaks also agree within `radius` product pixels.
        for members in _position_groups(results, station, product_resolution, radius):
            donors = [
                (name, tile, peak_xy)
                for name, tile, peak_xy in members
                if tile.scratch_infer_ms is not None
                and tile.scratch_filtered
                and tile.scratch_score > donor_threshold
            ]
            if not donors:
                if any(tile.scratch_filtered for _, tile, _ in members):
                    logger.debug(
                        "[scratch] group direct hit below donor_threshold=%.6f; peers kept individual",
                        donor_threshold,
                    )
                continue
            for peer_name, peer, peer_peak in members:
                if peer.scratch_filtered or peer.scratch_infer_ms is None:
                    continue
                matching = [
                    (src_name, src_tile, src_peak, math.dist(peer_peak, src_peak))
                    for src_name, src_tile, src_peak in donors
                    if math.dist(peer_peak, src_peak) <= peak_radius
                ]
                if not matching:
                    nearest_peak_dist = min(
                        math.dist(peer_peak, src_peak) for _, _, src_peak in donors
                    )
                    logger.info(
                        "[scratch] %s tile#%s AOI(%s:%s,%s) kept NG: peak_distance=%.2f>%d product_px",
                        peer_name, peer.tile_id, peer.aoi_defect_code,
                        peer.aoi_product_x, peer.aoi_product_y,
                        nearest_peak_dist, peak_radius,
                    )
                    continue
                src_name, src_tile, src_peak, peak_dist = min(
                    matching,
                    key=lambda item: (
                        -item[1].scratch_score,
                        item[3],
                        _product_distance(peer, item[1]),
                        item[0],
                        int(item[1].tile_id),
                    ),
                )
                self._inherit(
                    peer_name, peer, peer_peak,
                    src_name, src_tile, src_peak,
                    peak_dist, radius, peak_radius, donor_threshold,
                )

        for result in results:
            tiles = [tile for tile, _, _ in (result.anomaly_tiles or ())]
            if not tiles:
                continue
            result.scratch_filter_count = sum(tile.scratch_filtered for tile in tiles)
            classified = sum(tile.scratch_infer_ms is not None for tile in tiles)
            inherited = sum("scratch_same_position" in (tile.decision_context or {}) for tile in tiles)
            logger.info(
                "[scratch] %s: filtered=%d/%d classified=%d inherited=%d image=%.1fms "
                "(thr=%.6f donor_thr=%.6f)",
                result.image_path.name, result.scratch_filter_count, len(tiles), classified,
                inherited, result.scratch_elapsed_ms, self.effective_threshold, donor_threshold,
            )

    @trace_call("scratch-image")
    def _classify_image(self, image_result, station):
        img_name = image_result.image_path.name
        if station.image_prefix(img_name).upper().startswith("B0F"):
            logger.info("[scratch] %s: B0F 黑畫面跳過刮痕分類", img_name)
            return
        t_image_start = time.perf_counter()
        for tile, _, _ in image_result.anomaly_tiles:
            reason = _skip_reason(tile)
            if reason:
                logger.info("[scratch] %s tile#%s: skipped (%s)", img_name, tile.tile_id, reason)
                continue
            t0 = time.perf_counter()
            try:
                classifier_image = getattr(tile, "original_image", None)
                if classifier_image is None:
                    classifier_image = tile.image
                # Keep the full tile context and scale for scratch classification,
                # even when anomaly judgment is restricted to an AOI ROI.
                with cuda_stage("scratch-tile", tile=getattr(tile, "tile_id", None),
                                input_shape=list(classifier_image.shape), batch=1):
                    score = float(self._classifier.predict(classifier_image))
                if not 0 <= score <= 1:
                    raise ValueError(f"invalid scratch probability {score}")
            except Exception as e:
                logger.warning("[scratch] %s tile#%s classifier failed: %s",
                               img_name, getattr(tile, "tile_id", "?"), e)
                continue
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tile.scratch_score = score
            tile.scratch_infer_ms = elapsed_ms
            if score > self.effective_threshold:
                tile.scratch_filtered = True
                logger.debug("[scratch] %s tile#%s FLIP NG→OK score=%.6f (%.1fms)",
                             img_name, getattr(tile, "tile_id", "?"), score, elapsed_ms)
            else:
                logger.debug("[scratch] %s tile#%s KEEP NG   score=%.6f (%.1fms)",
                             img_name, getattr(tile, "tile_id", "?"), score, elapsed_ms)
        image_result.scratch_elapsed_ms = (time.perf_counter() - t_image_start) * 1000.0

    def _inherit(
        self,
        name: str,
        tile: TileInfo,
        peer_peak: tuple[int, int],
        source_name: str,
        source: TileInfo,
        source_peak: tuple[int, int],
        peak_distance: float,
        radius: int,
        peak_radius: int,
        donor_threshold: float,
    ) -> None:
        distance = _product_distance(tile, source)
        tile.scratch_filtered = True
        tile.decision_context = dict(tile.decision_context or {}, scratch_same_position={
            "source_image": source_name,
            "source_tile_id": int(source.tile_id),
            "source_product_xy": [int(source.aoi_product_x), int(source.aoi_product_y)],
            "source_peak_product_xy": [int(source_peak[0]), int(source_peak[1])],
            "peer_peak_product_xy": [int(peer_peak[0]), int(peer_peak[1])],
            "source_score": source.scratch_score,
            "threshold": self.effective_threshold,
            "donor_threshold": donor_threshold,
            "distance_product_px": round(distance, 3),
            "peak_distance_product_px": round(peak_distance, 3),
            "radius_product_px": radius,
            "peak_radius_product_px": peak_radius,
            "local_score": tile.scratch_score if tile.scratch_infer_ms is not None else None,
        })
        logger.info(
            "[scratch] %s tile#%s AOI(%s:%s,%s) inherited from %s tile#%s AOI(%s,%s) "
            "aoi_dist=%.2f/%d peak_dist=%.2f/%d product_px source_score=%.6f "
            "donor_thr=%.6f local_score=%.6f",
            name, tile.tile_id, tile.aoi_defect_code, tile.aoi_product_x, tile.aoi_product_y,
            source_name, source.tile_id, source.aoi_product_x, source.aoi_product_y,
            distance, radius, peak_distance, peak_radius,
            source.scratch_score, donor_threshold, tile.scratch_score,
        )
