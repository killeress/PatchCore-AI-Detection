"""CPU-only side-white observations; never produces a formal verdict."""

from pathlib import Path
import re
import time
import copy
import logging
from typing import Optional

import cv2
import numpy as np

from capi_config import normalize_side_white_params
try:
    from capi_nas_state import file_write_intent
except Exception:
    from contextlib import nullcontext
    def file_write_intent(path):
        return nullcontext(None)

ALGORITHM = "side-white-cv-v8"
logger = logging.getLogger("capi.side_white")
_SIDE_NAME = re.compile(r"^(.*?)SW0F00000(_?\d{6})?$", re.IGNORECASE)
_FRONT_NAME = re.compile(r"^(.*?)W0F00000(_?\d{6})?$", re.IGNORECASE)
_IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
_PANEL_EDGES = ("top", "right", "bottom", "left")


def inspect_side_white_folder(folder, output_dir, *, rotate_180=False, params=None, context=None,
                              side_name=None, include_all_candidates=False):
    """Shared live/rerun path; missing images and inspection failures replace stale results."""
    payload = {"algorithm": ALGORITHM, "shadow_only": True, "status": "NO_IMAGE",
               "bomb_source_prefix": "W0F00000", "candidates": [], "artifacts": {},
               "mapping": {"status": "unavailable"}, "processing_ms": 0,
               "reason": "此筆沒有側拍白畫面 SW0F00000"}
    try:
        params = normalize_side_white_params(params)
        payload["parameters"] = dict(params)
        payload["evidence_context"] = {k: v for k, v in (context or {}).items() if k != "config"}
        payload["bombs"], _ = _bomb_geometry(context or {}, None, None, (1, 1), params)
        side, front = find_side_white_pair(Path(folder), side_name=side_name)
        if side is not None:
            try:
                omit, detector, omit_info = load_omit_evidence(folder, side, context or {}, rotate_180)
            except Exception as exc:
                omit, detector = None, None
                omit_info = {"status": "unavailable", "reason": f"OMIT 載入失敗：{exc}"}
            payload = inspect_side_white_image(side, front, Path(output_dir), rotate_180=rotate_180,
                                               params=params, context=context, omit_image=omit,
                                               dust_detector=detector, omit_info=omit_info,
                                               include_all_candidates=include_all_candidates)
    except Exception as exc:
        payload.update(status="ERROR", reason=str(exc))
    return payload


def find_side_white_pair(folder: Path, *, side_name=None):
    """Prefer exact acquisition names, then a unique white pair for the same glass."""
    files = [p for p in Path(folder).iterdir()
             if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS]
    sides = [p for p in files if _SIDE_NAME.fullmatch(p.stem)]
    if not sides:
        return None, None
    choices = sides if side_name is None else [p for p in sides if p.name == side_name]
    if not choices:
        return None, None
    side = max(choices, key=lambda p: (p.stat().st_mtime_ns, p.name))
    match = _SIDE_NAME.fullmatch(side.stem)
    front_stem = (match[1] + "W0F00000" + (match[2] or "")).upper()
    fronts = [p for p in files if p.stem.upper() == front_stem]
    if len(fronts) > 1:
        logger.warning("[SIDE_WHITE_PAIR] side=%s status=unavailable reason=ambiguous_exact_front fronts=%s",
                       side, [p.name for p in fronts])
        return side, None
    front = fronts[0] if fronts else None
    pairing = "exact_acquisition"
    if front is None:
        # Front and side exposures are sequential, so their HHMMSS can differ.
        # Only fall back when this glass has one shot per camera; a lone old
        # front must not be reused for a newer side in a multi-acquisition folder.
        same_glass_sides = [p for p in sides
                            if _SIDE_NAME.fullmatch(p.stem)[1].casefold() == match[1].casefold()]
        front_pattern = re.compile(re.escape(match[1]) + r"W0F00000(?:_?\d{6})?", re.IGNORECASE)
        fronts = [p for p in files if front_pattern.fullmatch(p.stem)]
        if len(same_glass_sides) == 1 and len(fronts) == 1:
            front = fronts[0]
            pairing = "unique_sequential_pair"
    logger.log(logging.INFO if front else logging.WARNING,
               "[SIDE_WHITE_PAIR] side=%s front=%s status=%s method=%s",
               side, front, "paired" if front else "unavailable",
               pairing if front else "missing_or_ambiguous_front")
    return side, front


class PanelLocalizationError(ValueError):
    def __init__(self, reason, diagnostics):
        super().__init__(reason)
        self.diagnostics = diagnostics


def _curved_panel_edge(edge, start, end, radius, limit):
    """Recover a shallow, smooth bow, not arbitrary failed straight-line fits.

    Fit every sample; validate each eighth of the edge as well as the whole
    edge. Never discard a damaged interval to manufacture a good residual.
    The endpoint chord is used for corners; the curve is retained for masking.
    """
    length = float(np.linalg.norm(end - start))
    direction = (end - start) / length
    normal = np.array([-direction[1], direction[0]])
    position = (edge - start) @ direction / length
    offset = (edge - start) @ normal
    coefficients = np.polyfit(position, offset, 2)
    residual = np.abs(offset - np.polyval(coefficients, position))
    curve_p95 = float(np.percentile(residual, 95))
    segment_p95 = max(float(np.percentile(part, 95)) for part in np.array_split(residual, 8))
    # Quadratic midpoint-to-chord distance; cap the bow by search range and
    # edge length so strongly distorted panels cannot silently pass mapping.
    bow = float(abs(coefficients[0]) / 4)
    bow_limit = min(radius * .5, length * .015)
    curve_limit = limit * .5
    t = np.linspace(0, 1, 65)
    curve_offsets = np.polyval(coefficients, t)
    accepted = (limit < bow <= bow_limit and segment_p95 <= curve_limit
                and float(residual.max()) <= limit
                and float(np.abs(curve_offsets).max()) < radius * .9)
    diagnostics = {"curve_residual_p95_px": curve_p95, "curve_limit_px": curve_limit,
                   "curve_segment_p95_max_px": segment_p95, "bow_px": bow,
                   "bow_limit_px": bow_limit, "curve_accepted": bool(accepted)}
    if not accepted:
        return None, None, diagnostics
    curve = start + t[:, None] * (end - start) + curve_offsets[:, None] * normal
    chord = np.cross(np.r_[curve[0], 1], np.r_[curve[-1], 1])
    chord /= np.linalg.norm(chord[:2])
    return chord, curve, diagnostics


def _ordered_panel_corners(outline):
    top, bottom = np.array_split(outline[np.argsort(outline[:, 1])], 2)
    return np.array([top[np.argmin(top[:, 0])], top[np.argmax(top[:, 0])],
                     bottom[np.argmax(bottom[:, 0])], bottom[np.argmin(bottom[:, 0])]], np.float32)


def _panel_background_threshold(blurred, otsu):
    border = np.concatenate((blurred[0], blurred[-1], blurred[:, 0], blurred[:, -1]))
    background = float(np.median(border))
    mad = float(np.median(np.abs(border - background)))
    # Use this frame's background noise and contrast. A quarter of the Otsu gap
    # keeps headroom for a shadow while staying above the typical dark surround.
    return int(np.ceil(background + max(3 * 1.4826 * mad, (otsu - background) * .25)))


def _shadow_panel_outline(blurred, seed, coarse, threshold, failure, radius):
    """Grow the same Otsu component into dim panel pixels above the surrounding background."""
    _, mask = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)
    _, _, _, (x, y, w, h) = cv2.floodFill(mask, None, tuple(map(int, seed[0, 0])), 127, flags=8)
    if x == 0 or y == 0 or x + w == blurred.shape[1] or y + h == blurred.shape[0]:
        return None
    component = cv2.compare(mask[y:y + h, x:x + w], 127, cv2.CMP_EQ)
    # Ignore holes already inside the bright seed. A newly enclosed dark gap
    # means the growth reached a surrounding fixture through a bright bridge.
    cv2.drawContours(component, [seed], -1, 255, cv2.FILLED, offset=(-x, -y))
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y))
    grown = contours[0]
    area = cv2.contourArea(grown)
    if area - cv2.countNonZero(component) > .2 * (area - cv2.contourArea(seed)):
        return None
    outline = cv2.approxPolyDP(grown, .015 * cv2.arcLength(grown, True), True).reshape(-1, 2)
    if len(outline) != 4 or not cv2.isContourConvex(outline):
        return None
    if failure.get("edge"):
        # Retry only when the new contour actually extends outward on the
        # failed edge. A notch, excessive bow, or a failed line fit by itself
        # is not evidence that Otsu clipped the panel.
        old, new = _ordered_panel_corners(coarse), _ordered_panel_corners(outline)
        i = _PANEL_EDGES.index(failure["edge"])
        ends = [i, (i + 1) % 4]
        dx, dy = old[ends[1]] - old[i]
        outward = np.array([dy, -dx]) / np.hypot(dx, dy)
        if np.max((new[ends] - old[ends]) @ outward) < radius * .5:
            return None
    return outline


def detect_panel_quad(gray: np.ndarray, *, source_name="", view="unknown", rotate_180=False,
                      localization=None) -> np.ndarray:
    """Return TL/TR/BR/BL; optionally expose validated curved boundary evidence."""
    def fail(reason, stage, **metrics):
        diagnostics = {"source_image": source_name, "view": view, "stage": stage,
                       "image_size": [gray.shape[1], gray.shape[0]],
                       "rotation_applied": bool(rotate_180), **metrics}
        if stage == "edge_fit":
            reason += (f"（{metrics['edge']} 邊，p95={metrics['residual_p95_px']:.2f}px，"
                       f"門檻={metrics['limit_px']:.2f}px）")
        raise PanelLocalizationError(reason, diagnostics)

    blurred = cv2.GaussianBlur(gray, (9, 9), 1.5)
    otsu, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else None
    radius = max(8, min(65, min(gray.shape) * .025))
    side_view = view in {"unknown", "side", "side_omit"}
    shadow_threshold = _panel_background_threshold(blurred, otsu) if side_view else None

    def fit(outline):
        quad, edges, boundary = _fit_panel_outline(blurred, outline, radius, shadow_threshold, fail)
        if localization is not None:
            localization.update(edges=edges, boundary=boundary.tolist(),
                                method="bounded_curved_edges" if len(boundary) > 4 else "straight_edges")
        for edge in edges:
            if edge["model"] == "quadratic":
                logger.info("[SIDE_WHITE_LOCALIZATION] source=%s view=%s rotation=%s "
                            "status=curved_edge details=%s", source_name, view, rotate_180, edge)
        return quad

    try:
        if contour is None or cv2.contourArea(contour) < gray.size * .05:
            fail("找不到完整白畫面面板", "foreground")
        coarse = cv2.approxPolyDP(contour, .015 * cv2.arcLength(contour, True), True).reshape(-1, 2)
        return fit(coarse)
    except PanelLocalizationError as first:
        if (side_view and shadow_threshold < otsu
                and first.diagnostics["stage"] in {"coarse_quad", "edge_fit", "edge_contrast"}):
            outline = _shadow_panel_outline(blurred, contour, coarse, shadow_threshold, first.diagnostics, radius)
            if outline is not None:
                try:
                    quad = fit(outline)
                except PanelLocalizationError as second:
                    first.diagnostics["adaptive_failure"] = second.diagnostics
                else:
                    info = {"method": "background_relative", "otsu_threshold": otsu,
                            "threshold": shadow_threshold, "initial_stage": first.diagnostics["stage"]}
                    if localization is not None:
                        localization["coarse_localization"] = info
                    logger.info("[SIDE_WHITE_LOCALIZATION] source=%s view=%s status=recovered details=%s",
                                source_name, view, info)
                    return quad
        logger.warning("[SIDE_WHITE_LOCALIZATION] status=failed reason=%s details=%s", first, first.diagnostics)
        raise


def _min_segment_edge_support(profiles, peaks, radius, shadow_threshold):
    """Fraction of dark-to-light samples in the least supported eighth of the edge."""
    # A sharp step dominates the brightness ramp on either side of the peak.
    # Profiles are sampled about every half pixel, from outside the panel inward.
    span = min(6, int(radius / 2))
    indices = np.clip(peaks[:, None] + np.array([-3, -1, 1, 3]) * span, 0, profiles.shape[1] - 1)
    outer, before, after, inner = np.take_along_axis(profiles, indices, axis=1).T
    contrast = after - before - np.maximum(np.abs(before - outer), np.abs(inner - after))
    # On a soft optical edge the total rise can still dominate any excess of
    # the outside sample above the measured background threshold.
    outside = profiles[:, :4].mean(axis=1)
    inside = profiles[:, -4:].mean(axis=1)
    broad_step = (inside > shadow_threshold) & (inside - outside >= np.maximum(1, 2 * (outside - shadow_threshold)))
    supported = (contrast >= 1) | broad_step
    return float(supported.reshape(8, -1).mean(axis=1).min())


def _fit_panel_outline(blurred, coarse, radius, shadow_threshold, fail):
    if len(coarse) != 4 or not cv2.isContourConvex(coarse):
        fail("面板邊界不是完整四邊形", "coarse_quad", vertices=len(coarse))
    quad = _ordered_panel_corners(coarse)
    lines, curves, edge_diagnostics = [], [], []
    gray_float = blurred.astype(np.float32)
    offsets = np.linspace(-radius, radius, int(radius * 4) + 1)
    for index in range(4):
        start, end = quad[index], quad[(index + 1) % 4]
        direction = end - start
        direction /= np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        centers = start + (end - start) * np.linspace(.07, .93, 400)[:, None]
        samples = centers[:, None, :] + offsets[None, :, None] * normal
        profiles = cv2.remap(gray_float, samples[:, :, 0].astype(np.float32),
                             samples[:, :, 1].astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
        gradient = np.abs(np.gradient(profiles, axis=1))
        peaks = gradient[:, 4:-4].argmax(axis=1) + 4
        edge = samples[np.arange(len(samples)), peaks].astype(np.float32)
        vx, vy, x, y = cv2.fitLine(edge, cv2.DIST_HUBER, 0, .01, .01).ravel()
        line = np.array([-vy, vx, vy * x - vx * y])
        residual_p95 = float(np.percentile(np.abs(edge @ line[:2] + line[2]), 95))
        limit = max(3, radius * .1)
        metrics = dict(edge=_PANEL_EDGES[index],
                       residual_p95_px=residual_p95, limit_px=limit, samples=len(edge), radius_px=radius)
        curve = None
        if residual_p95 > limit:
            chord, curve, curve_metrics = _curved_panel_edge(edge, start, end, radius, limit)
            metrics.update(curve_metrics)
            if chord is None:
                fail("面板邊線不穩定，無法可靠定位", "edge_fit", **metrics)
            line = chord
        if shadow_threshold is not None:
            metrics["min_segment_support"] = _min_segment_edge_support(profiles, peaks, radius, shadow_threshold)
            if metrics["min_segment_support"] < .5:
                fail("面板邊線缺乏穩定的明暗交界", "edge_contrast", **metrics)
        lines.append(line)
        curves.append(curve)
        edge_diagnostics.append({"model": "quadratic" if curve is not None else "line", **metrics})
    intersections = [np.cross(lines[(i - 1) % 4], lines[i]) for i in range(4)]
    if any(abs(point[2]) < 1e-6 for point in intersections):
        fail("面板邊線無法相交", "intersection")
    quad = np.array([point[:2] / point[2] for point in intersections], np.float32)
    if (not np.isfinite(quad).all() or not cv2.isContourConvex(quad)
            or np.any(quad < -2) or np.any(quad[:, 0] > blurred.shape[1] + 1)
            or np.any(quad[:, 1] > blurred.shape[0] + 1)):
        fail("面板邊界超出影像或形狀無效", "quad_validation", polygon=quad.tolist())
    if any(curve is not None for curve in curves):
        # Keep actual bowed pixels in the inspection region. A quadrilateral
        # alone would cut off an outward bow or include background in an inward one.
        boundary = np.concatenate([
            np.vstack([quad[i], curve[1:-1]]) if curve is not None else quad[i:i + 1]
            for i, curve in enumerate(curves)
        ]).astype(np.float32)
        if (not np.isfinite(boundary).all() or np.any(boundary < -2)
                or np.any(boundary[:, 0] > blurred.shape[1] + 1)
                or np.any(boundary[:, 1] > blurred.shape[0] + 1)):
            fail("面板曲線超出影像或形狀無效", "boundary_validation")
    else:
        boundary = quad
    return quad, edge_diagnostics, boundary


def _validated_front_quad(polygon, image_size):
    quad = np.asarray(polygon, np.float32)
    size = np.asarray(image_size, np.float64)
    if (size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0)
            or quad.shape != (4, 2) or not np.isfinite(quad).all()
            or not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 1
            or np.any(quad < -2) or np.any(quad > size + 1)):
        raise ValueError("正拍四角或原圖尺寸無效")
    # Preserve the formal TL/TR/BR/BL order; never silently reorder arbitrary geometry.
    if (quad[:2, 1].mean() >= quad[2:, 1].mean()
            or quad[[0, 3], 0].mean() >= quad[[1, 2], 0].mean()
            or cv2.contourArea(quad, oriented=True) <= 0):
        raise ValueError("正拍四角順序不是 TL/TR/BR/BL")
    return quad


def _file_signature(path):
    stat = Path(path).stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def snapshot_front_geometries(results, *, rotate_180=False):
    """Copy verified geometry from this inference before queued I/O can outlive it."""
    snapshots = []
    for result in results or []:
        source_path = getattr(result, "image_path", None)
        if not source_path:
            continue
        path = Path(source_path)
        if not _FRONT_NAME.fullmatch(path.stem) or _SIDE_NAME.fullmatch(path.stem):
            continue
        polygon = getattr(result, "panel_polygon", None)
        if polygon is None:
            continue
        try:
            quad = _validated_front_quad(polygon, result.image_size)
            snapshots.append({"source_image": path.name, "source_path": str(path.resolve()),
                              "image_size": list(result.image_size), "polygon": quad.tolist(),
                              "rotation_applied": bool(rotate_180),
                              "coordinate_space": "front_detection_pixels",
                              "file_signature": _file_signature(path)})
        except (ValueError, TypeError, OSError, cv2.error) as exc:
            logger.warning("[SIDE_WHITE_GEOMETRY] source=%s status=rejected reason=%s", path, exc)
    return snapshots


def _front_quad_for_mapping(side_path, front_path, front, context, rotate_180):
    """Reuse only the exact paired image's validated same-inference geometry."""
    _, paired_front = find_side_white_pair(side_path.parent, side_name=side_path.name)
    if paired_front is None or paired_front.resolve() != front_path.resolve():
        raise ValueError("正側拍無法確認同次配對，拒絕套用正拍四角")
    snapshots = context.get("front_geometries") or []
    if not snapshots:
        return detect_panel_quad(front, source_name=front_path.name, view="front",
                                 rotate_180=rotate_180), "independent_detection"
    matches = [item for item in snapshots if item.get("source_image") == front_path.name
               and Path(item.get("source_path", "")).resolve() == front_path.resolve()]
    if len(matches) != 1:
        raise ValueError("配對正拍與本次正式推論的來源圖不一致或四角來源不唯一")
    saved = matches[0]
    if saved.get("coordinate_space") != "front_detection_pixels":
        raise ValueError("正式正拍四角的座標系無效")
    if not isinstance(saved.get("rotation_applied"), bool) or saved["rotation_applied"] != bool(rotate_180):
        raise ValueError(f"正拍四角旋轉方向不一致：正式={saved.get('rotation_applied')}，側拍={rotate_180}")
    if saved.get("image_size") != [front.shape[1], front.shape[0]]:
        raise ValueError(f"正拍尺寸與正式定位不一致：正式={saved.get('image_size')}，目前={list(front.shape[::-1])}")
    if saved.get("file_signature") != _file_signature(front_path):
        raise ValueError("正拍來源檔已變更，拒絕沿用先前四角")
    quad = _validated_front_quad(saved.get("polygon"), saved["image_size"])
    logger.info("[SIDE_WHITE_GEOMETRY] source=%s status=reused method=formal_inference rotation=%s size=%s polygon=%s",
                front_path, rotate_180, saved["image_size"], quad.tolist())
    return quad, "formal_inference"


def _candidates(gray, quad, params, *, limit=100, force_mask=None, panel_boundary=None):
    mask = np.zeros_like(gray)
    boundary = quad if panel_boundary is None else np.asarray(panel_boundary, np.float32)
    if len(boundary) == 4:
        cv2.fillConvexPoly(mask, np.rint(boundary).astype(np.int32), 255)
    else:
        cv2.fillPoly(mask, [np.rint(boundary).astype(np.int32)], 255)
    # Only remove the immediate transition; defects near the border remain eligible.
    kernel_size = 2 * params["edge_margin_px"] + 1
    valid = cv2.erode(mask, np.ones((kernel_size, kernel_size), np.uint8)) > 0
    x, y, w, h = cv2.boundingRect(quad)
    from capi_mark_detector import detect_panel_mark
    mark = detect_panel_mark(gray[y:y + h, x:x + w], include_debug=False)
    exclusions = []
    if mark.get("found"):
        box = mark["bbox"]
        mx, my, mw, mh = [int(box[k]) for k in ("x", "y", "width", "height")]
        mx, my = mx + x, my + y
        valid[max(0, my - 5):my + mh + 5, max(0, mx - 5):mx + mw + 5] = False
        exclusions.append({"type": "mark", "bbox": [mx, my, mw, mh]})

    source = gray.astype(np.float32)
    smooth = cv2.GaussianBlur(source, (0, 0), 2)
    foreground = (mask > 0).astype(np.float32)
    background = cv2.GaussianBlur(source * foreground, (0, 0), 24) / np.maximum(
        cv2.GaussianBlur(foreground, (0, 0), 24), 1e-6)
    residual = smooth - background
    # Estimate each edge's common illumination profile in panel coordinates.
    # Only the background correction is warped; detection retains source pixels.
    width = max(2, int(np.linalg.norm(quad[1] - quad[0])))
    height = max(2, int(np.linalg.norm(quad[3] - quad[0])))
    rect = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    to_rect = cv2.getPerspectiveTransform(quad, rect)
    flat = cv2.warpPerspective(residual, to_rect, (width, height))
    correction = np.zeros_like(flat)
    band = min(80, height // 5, width // 5)
    for row in list(range(band)) + list(range(height - band, height)):
        correction[row, :] = np.median(flat[row, width // 10:width * 9 // 10])
    adjusted = flat - correction
    for col in list(range(band)) + list(range(width - band, width)):
        correction[:, col] += np.median(adjusted[height // 10:height * 9 // 10, col])
    residual -= cv2.warpPerspective(correction, np.linalg.inv(to_rect), (gray.shape[1], gray.shape[0]))
    # High-contrast printing / tape in the two conventional corner pairs.
    # Exclude bounded components, never an entire corner ROI or edge strip.
    dark = ((-residual > 7) & valid).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 15), np.uint8))
    nc, _, boxes, centers = cv2.connectedComponentsWithStats(dark)
    uv = cv2.perspectiveTransform(centers.astype(np.float32).reshape(-1, 1, 2), to_rect).reshape(-1, 2)
    for i in range(1, nc):
        bx, by, bw, bh, area = [int(v) for v in boxes[i]]
        u, v = uv[i] / [width, height]
        mark_corner = (u < .18 and v > .65) or (u > .82 and v < .35)
        tape_corner = (u > .88 and v > .92) or (u < .12 and v < .08)
        if (area >= 50 and 20 <= bw <= width * .12 and 10 <= bh <= height * .1
                and bw > bh * 1.2 and (mark_corner or tape_corner)):
            padding = 12 if mark_corner else 5
            valid[max(0, by - padding):by + bh + padding, max(0, bx - padding):bx + bw + padding] = False
            exclusions.append({"type": "corner_print" if mark_corner else "corner_tape",
                               "bbox": [bx, by, bw, bh]})
    if force_mask is not None:
        valid |= (force_mask > 0) & (mask > 0)
    # Robust noise estimate prevents ordinary texture from becoming thousands of candidates.
    values = residual[valid]
    if not values.size:
        raise ValueError("白畫面沒有有效檢測區域")
    noise = float(np.median(np.abs(values - np.median(values))) * 1.4826)
    threshold = max(params["min_contrast_gray"], noise * params["noise_sigma_factor"])
    binary = ((np.abs(residual) > threshold) & valid).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    binary[~valid] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    found = []
    for index in range(1, count):
        bx, by, bw, bh, area = [int(v) for v in stats[index]]
        forced = force_mask is not None and np.any(force_mask[by:by + bh, bx:bx + bw][labels[by:by + bh, bx:bx + bw] == index])
        if area < params["min_area_px"] or (area > mask.size * .008 and not forced):
            continue
        region = labels[by:by + bh, bx:bx + bw] == index
        local = residual[by:by + bh, bx:bx + bw]
        weights = np.abs(local) * region
        yy, xx = np.indices(weights.shape)
        center = [float(bx + (xx * weights).sum() / weights.sum()),
                  float(by + (yy * weights).sum() / weights.sum())]
        context = residual[max(0, by - 16):by + bh + 16, max(0, bx - 16):bx + bw + 16]
        positive, negative = float(context.max()), float(-context.min())
        kind = "bright_dark_pair" if min(positive, negative) > threshold else (
            "bright_spot" if float(local[region].mean()) > 0 else "dark_spot")
        if max(bw, bh) / max(1, min(bw, bh)) >= 4:
            kind = "line"
        contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        # Simplification can collapse a thin component to a two-point segment.
        simplified = cv2.approxPolyDP(contour, 1.5, True)
        if cv2.contourArea(simplified) > 0:
            contour = simplified
        contour = contour.reshape(-1, 2) + [bx, by]
        found.append({"kind": kind, "side_xy": center, "side_bbox": [bx, by, bw, bh],
                      "side_contour": contour.tolist(), "area_px": area,
                      "contrast_gray": round(float(np.abs(local[region]).max()), 2)})
        if limit is None:
            found[-1]["_mask"] = region.astype(np.uint8)
    found.sort(key=lambda item: -item["contrast_gray"])
    truncated = limit is not None and len(found) > limit
    if limit is not None:
        found = found[:limit]
    for index, item in enumerate(found, 1):
        item["id"] = index
    return found, residual, exclusions, threshold, truncated


def _preview(gray, quad):
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 255)
    level = max(1, float(np.percentile(gray[mask > 0], 99)))
    return cv2.cvtColor(np.clip(gray.astype(np.float32) * (225 / level), 0, 255).astype(np.uint8),
                        cv2.COLOR_GRAY2BGR)


def _candidate_preview_scope(payload):
    """Select annotations by AOI proximity without changing any detection evidence."""
    from capi_side_report import candidate_preview_reason, compare_side_record, retained_candidate_contours

    radius = normalize_side_white_params(payload.get("parameters"))["csjbl_preview_radius_product_px"]
    coords = {}
    for point in payload.get("evidence_context", {}).get("aoi_csjbl_points", []):
        coords.setdefault(point.get("image_prefix", ""), []).append(point)
    comparison = compare_side_record(
        {"payload": payload, "status": payload["status"], "aoi_machine_coords": coords}, tolerance=radius)
    selected = {candidate_id for point in comparison["points"]
                for candidate_id in point["retained_candidate_ids"]}
    guarded = {candidate_id for point in comparison["points"]
               for candidate_id in point["guard_candidate_ids"]} - selected
    candidates = payload.get("candidates", [])
    retained = retained_candidate_contours(payload)
    return {"scope": "csjbl_nearby", "tolerance_product_px": radius,
            "candidate_ids": [c["id"] for c in candidates if c["id"] in selected and c["id"] in retained],
            "guard_candidate_ids": [c["id"] for c in candidates if c["id"] in guarded and c["id"] in retained],
            "total": len(selected & retained.keys()), "guard_total": len(guarded & retained.keys()),
            "reference_total": len(retained.keys() - selected - guarded), "reason": candidate_preview_reason(comparison)}


def _save_preview(path, image):
    scale = min(1, 1800 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise OSError("無法產生側拍檢測預覽")
    with file_write_intent(path) as intent:
        encoded.tofile(str(path))
        if intent is not None:
            intent["succeeded"] = True
    return str(path.resolve())


def snapshot_context(config, edge_config, parsed):
    """Copy mutable per-product settings before scheduling background work."""
    from capi_inference import resolve_product_resolution
    model_id = parsed.get("model_id", "")
    zones, warning = [], ""
    if edge_config is not None:
        grouped = getattr(edge_config, "all_exclude_zones_by_product", {})
        if grouped:
            code = model_id[5].upper() if len(model_id) > 5 else ""
            zones = copy.deepcopy(grouped.get(code, []))
            if code not in grouped:
                warning = "此產品沒有對應的不檢測區域設定，未套用其他產品區域"
        else:
            zones = [vars(z).copy() for z in getattr(edge_config, "exclude_zones", [])]
    bombs = ([copy.deepcopy(parsed["bomb_info"])] if parsed.get("bomb_info") is not None else
             [b.to_dict() for b in getattr(config, "bomb_defects", [])])
    return {"config": copy.deepcopy(config), "zones": zones, "zone_warning": warning,
            "bombs": bombs, "bomb_source": "client" if parsed.get("bomb_info") is not None else "config",
            "bomb_match_tolerance": getattr(config, "bomb_match_tolerance", None),
            "zone_coordinate_space": "front_detection_pixels", "bomb_coordinate_space": "product_detection_coordinates",
            "product_resolution": list(parsed.get("_resolved_product_resolution") or
                                       resolve_product_resolution(model_id, getattr(config, "model_resolution_map", None)))}


def prepare_aoi_context(context, coords, ng_details="", images=(), *, rotate_180=False, formal_results=()):
    """Gate automatic inspection and bind MARK evidence to the same inference."""
    from capi_side_report import csjbl_points, inference_mark_evidence
    points, _ = csjbl_points(coords, ng_details)
    if not points:
        return None
    context = dict(context or {})
    if "front_geometries" not in context:
        context["front_geometries"] = snapshot_front_geometries(formal_results, rotate_180=rotate_180)
    return {**context, "aoi_scope": "with_csjbl",
            "aoi_csjbl_points": copy.deepcopy(points),
            "inference_marks": inference_mark_evidence(images), "mark_rotation_applied": bool(rotate_180)}


def load_omit_evidence(folder, side_path, context, rotate_180):
    """Pair side-camera SPINIGBI with SW0F00000; never substitute front OMIT."""
    from capi_inference import CAPIInferencer
    info = {"status": "unavailable", "coordinate_space": "side_detection_pixels"}
    config = context.get("config")
    if config is None:
        return None, None, {**info, "reason": "沒有 OMIT 偵測設定快照"}
    detector = CAPIInferencer.__new__(CAPIInferencer)
    detector.config = config
    files = sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS)
    side_name = _SIDE_NAME.fullmatch(Path(side_path).stem)
    if side_name is None:
        return None, None, {**info, "reason": "側拍白畫面檔名無法辨識"}
    prefix, acquisition = side_name[1].casefold(), (side_name[2] or "").lstrip("_")
    matches, exact = [], []
    for path in files:
        name = re.fullmatch(r"(.*?)SPINIGBI\s*(_?\d{6})?", path.stem, re.IGNORECASE)
        if name and name[1].casefold() == prefix:
            matches.append(path)
            if acquisition and (name[2] or "").lstrip("_") == acquisition:
                exact.append(path)
    choices = exact or matches
    if len(choices) != 1:
        return None, None, {**info, "reason": "缺少側拍 OMIT（SPINIGBI）或無法唯一配對"}
    same_glass_sides = [p for p in files if (match := _SIDE_NAME.fullmatch(p.stem))
                        and match[1].casefold() == prefix]
    if not exact and len(same_glass_sides) != 1:
        return None, None, {**info, "reason": "同片有多次側拍拍攝，OMIT 時間不符，無法確認同次影像"}
    path = choices[0]
    info.update(image=path.name, pairing="exact_acquisition" if exact else "unique_side_omit")
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        return None, None, {**info, "reason": "側拍 OMIT 無法讀取"}
    if rotate_180:
        raw = cv2.rotate(raw, cv2.ROTATE_180)
    info["size"] = [raw.shape[1], raw.shape[0]]
    side = cv2.imdecode(np.fromfile(str(side_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if side is None or side.shape != raw.shape:
        return raw, None, {**info, "reason": "側拍白畫面／OMIT 尺寸不一致或無法讀取，未自動縮放屏蔽"}
    if rotate_180:
        side = cv2.rotate(side, cv2.ROTATE_180)
    try:
        quad = detect_panel_quad(side, source_name=side_path.name, view="side_omit",
                                 rotate_180=rotate_180)
    except (ValueError, cv2.error) as exc:
        return raw, None, {**info, "reason": f"側拍面板範圍無法辨識：{exc}"}
    overexposed, _, _, reason = detector.check_omit_overexposure(raw, panel_polygon=quad)
    info.update(status="unavailable" if overexposed else "available", exposure_detail=reason,
                reason=f"側拍 OMIT 過曝：{reason}" if overexposed else
                "側拍白畫面／SPINIGBI 使用同相機像素座標與相同旋轉；不依賴正拍映射")
    return raw, None if overexposed else detector.check_dust_or_scratch_feature, info


def _transform(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def _raw_points(points, shape, rotated):
    points = np.asarray(points, np.float32)
    return ((np.array(shape[:2][::-1]) - 1 - points) if rotated else points).tolist()


def _bomb_geometry(context, front_quad, transform, shape, params):
    """Bomb coordinates are product coordinates in the existing detection orientation."""
    from capi_image_naming import canonical_image_prefix
    bombs, force = [], np.zeros(shape, np.uint8)
    resolution = context.get("product_resolution", [0, 0])
    matrix = None
    if transform is not None and min(resolution) > 0:
        w, h = resolution
        product = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        matrix = np.linalg.inv(transform) @ cv2.getPerspectiveTransform(product, front_quad)
    for definition in context.get("bombs", []):
        # SW0F00000 inspects only white-screen evidence. Other screens' bombs
        # must not create missed results, force regions, or exempt candidates.
        if canonical_image_prefix(definition.get("image_prefix", "")).upper() != "W0F00000":
            continue
        coords = definition.get("coordinates", [])
        kind = definition.get("defect_type", "")
        groups = ([[p] for p in coords] if kind == "point" else
                  [coords[i:i + 2] for i in range(0, len(coords) - 1, 2)])
        for points in groups:
            bomb = {"id": len(bombs) + 1, "type": kind, "product_coordinates": points,
                    "image_prefix": definition.get("image_prefix", ""),
                    "defect_code": definition.get("defect_code", ""),
                    "status": "unavailable", "candidate_ids": [], "reason": "無法映射正拍炸彈座標"}
            bombs.append(bomb)
            if not params["bomb_check_enabled"]:
                bomb["reason"] = "炸彈比對未啟用"
                continue
            if matrix is None or kind not in ("point", "line") or len(points) != (1 if kind == "point" else 2):
                continue
            pts = np.asarray(points, np.float32)
            if pts.shape != (len(points), 2) or not np.isfinite(pts).all() or np.any(pts < 0) or np.any(pts > resolution):
                bomb["reason"] = "炸彈產品座標超出範圍"
                continue
            mapped = _transform(pts, matrix)
            tolerance = params["bomb_tolerance_product_px"]
            offsets = np.array([[-tolerance, -tolerance], [tolerance, -tolerance],
                                [tolerance, tolerance], [-tolerance, tolerance]], np.float32)
            hull = cv2.convexHull(_transform((pts[:, None, :] + offsets).reshape(-1, 2), matrix)).reshape(-1, 2)
            bomb.update(status="missed", reason="側拍未檢出符合位置與形態的候選",
                        side_points=mapped.tolist(), side_tolerance_polygon=hull.tolist())
            if params["bomb_force_detection_enabled"]:
                cv2.fillConvexPoly(force, np.rint(hull).astype(np.int32), 255)
    return bombs, force


def _match_bombs(candidates, bombs):
    for candidate in candidates:
        candidate["bomb_ids"] = []
        contour = np.asarray(candidate["side_contour"], np.float32)
        for bomb in bombs:
            if bomb["status"] == "unavailable":
                continue
            polygon = np.asarray(bomb["side_tolerance_polygon"], np.float32)
            # Use the candidate center (same contract as formal bomb matching).
            # Testing contour vertices misses bombs fully enclosed by a candidate,
            # and lets a long neighbouring region match on a single touching vertex.
            if cv2.pointPolygonTest(polygon, tuple(map(float, candidate["side_xy"])), False) < 0:
                continue
            if bomb["type"] == "line":
                # Position alone must not turn a nearby bright dot into a line bomb.
                rect = cv2.minAreaRect(contour)
                long, short = max(rect[1]), min(rect[1])
                if long / max(1, short) < 3:
                    continue
                _, vectors = cv2.PCACompute(contour, mean=None)
                direction = np.diff(np.asarray(bomb["side_points"]), axis=0)[0]
                if abs(float(vectors[0] @ direction)) / max(1e-6, float(np.linalg.norm(direction))) < .85:
                    continue
            candidate["bomb_ids"].append(bomb["id"])
            bomb["candidate_ids"].append(candidate["id"])
            bomb.update(status="matched", reason="側拍異常證據符合炸彈位置及形態")


def _zone_mask(context, shape, transform, params):
    mask, zones = np.zeros(shape, np.uint8), []
    if transform is None or not params["apply_exclusions"]:
        return mask, zones
    inverse = np.linalg.inv(transform)
    for index, zone in enumerate(context.get("zones", []), 1):
        if not zone.get("enabled", True):
            continue
        x, y, w, h = [float(zone.get(k, 0)) for k in ("x", "y", "w", "h")]
        if w <= 0 or h <= 0:
            continue
        # Existing CV zones use detection-image pixels, already in the configured orientation.
        polygon = _transform([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], inverse)
        cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 255)
        zones.append({"name": zone.get("name", f"不檢測區域 {index}"), "side_polygon": polygon.tolist(),
                      "front_bbox": [x, y, w, h]})
    return mask, zones


def _crop_bounds(points, shape, padding):
    x, y, w, h = cv2.boundingRect(np.asarray(points, np.float32))
    return max(0, x - padding), max(0, y - padding), min(shape[1], x + w + padding), min(shape[0], y + h + padding)


def _panel(image, bounds, title, contour=None, mask=None, mask_color=(0, 220, 220), remaining_contours=(),
           *, contour_color=(184, 163, 148), annotate=None):
    """Fixed-size letterboxed panel; image pixels and annotations share one transform."""
    from capi_side_report import is_candidate_polygon

    canvas = np.full((350, 400, 3), 20, np.uint8)
    cv2.putText(canvas, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, (230, 230, 230), 1)
    if image is None or bounds is None:
        cv2.putText(canvas, "Unavailable", (95, 185), cv2.FONT_HERSHEY_SIMPLEX, .7, (150, 150, 150), 1)
        return canvas
    x1, y1, x2, y2 = bounds
    crop = image[y1:y2, x1:x2].copy()
    if not crop.size:
        return canvas
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    if mask is not None:
        colored = crop.copy()
        colored[mask > 0] = mask_color
        crop = cv2.addWeighted(crop, .55, colored, .45, 0)
    if is_candidate_polygon(contour):
        cv2.polylines(crop, [np.rint(np.asarray(contour) - [x1, y1]).astype(np.int32)], True, contour_color, 1)
    for remaining in remaining_contours:
        cv2.polylines(crop, [np.rint(np.asarray(remaining) - [x1, y1]).astype(np.int32)], True, (80, 240, 80), 1)
    scale = min(400 / crop.shape[1], 315 / crop.shape[0])
    source_size = [crop.shape[1], crop.shape[0]]
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))))
    if annotate is not None:
        annotate(crop, [x1, y1, *source_size])
    left, top = (400 - crop.shape[1]) // 2, 35 + (315 - crop.shape[0]) // 2
    canvas[top:top + crop.shape[0], left:left + crop.shape[1]] = crop
    return canvas


def _candidate_comparison(item, side, front, omit, mask=None, *, payload=None, comparison=None, retained=None):
    """Use the formal match/guard colours and show the AOI-to-candidate distance."""
    from capi_side_report import annotation_color, draw_side_annotations, is_candidate_polygon, retained_candidate_contours

    related = [p for p in (comparison or {}).get("points", []) if item["id"] in p["candidate_ids"]]
    hit = any(item["id"] in p["retained_candidate_ids"] for p in related)
    guarded = any(item["id"] in p["guard_candidate_ids"] for p in related)
    key = "candidate" if hit else "guard" if guarded else "reference"
    color = annotation_color(key)
    bounds = dict(item["crop_bounds"])
    # Include the actual AOI even if the old candidate crop excluded it.
    for kind, image in (("side", side), ("front", front)):
        contour = item.get(kind + "_contour")
        if image is not None and contour:
            points = list(contour)
            for point in related:
                points.extend((np.asarray(point[kind + "_xy"]) + [-32, -32],
                               np.asarray(point[kind + "_xy"]) + [32, 32]))
            bounds[kind] = _crop_bounds(points, image.shape, 16)

    if retained is None:
        retained = retained_candidate_contours(payload or {"candidates": [item]})
    remaining = retained.get(item["id"], [])

    def overlay(kind):
        def draw(image, crop_bounds):
            height, width = image.shape[:2]
            scale = np.array([width / crop_bounds[2], height / crop_bounds[3]])
            contour = item.get(kind + "_contour")
            if not remaining and is_candidate_polygon(contour):
                pixels = np.rint((np.asarray(contour) - crop_bounds[:2]) * scale).astype(np.int32)
                cv2.polylines(image, [pixels], True, color, 1, cv2.LINE_AA)
            draw_side_annotations(image, payload, {**comparison, "points": related}, kind,
                                  crop_bounds, full=False, candidate_ids=[item["id"]], retained=retained)
        return draw

    contextual = payload is not None and comparison is not None
    aligned = omit is not None and omit.shape[:2] == side.shape[:2]
    panels = [_panel(side, bounds["side"], f"Side #{item['id']}",
                     annotate=overlay("side") if contextual else None),
              _panel(front, bounds.get("front"), "Front (estimated)",
                     None if contextual else item.get("front_contour"), contour_color=color,
                     annotate=overlay("front") if contextual and front is not None and item.get("front_contour") else None),
              _panel(omit if aligned else None, item["crop_bounds"].get("omit"), "Side OMIT",
                     item["side_contour"], contour_color=color),
              _panel(omit if aligned and mask is not None else None, item["crop_bounds"].get("omit"),
                     "Side OMIT surface mask", item["side_contour"], mask, contour_color=color)]
    image = np.hstack(panels)
    if contextual:
        footer = np.full((32, image.shape[1], 3), 20, np.uint8)
        distances = [(p["id"], d["distance_product_px"]) for p in related
                     for d in p["retained_candidate_distances"] if d["candidate_id"] == item["id"]]
        text = " / ".join(f"A{pid} to #{item['id']}: {distance:.2f} product px" for pid, distance in distances[:4])
        if len(distances) > 4:
            text += f" (+{len(distances) - 4} AOI; see table)"
        text += (" | " if text else "") + f"match={comparison['match_tolerance']:g}; guard={comparison['release_guard_radius']:g} product px"
        text += " | " + ("AOI HIT - NG" if hit else "POSITION CHECK - NG" if guarded else "REFERENCE / FILTERED")
        cv2.putText(footer, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
        image = np.vstack((image, footer))
    return image


def _mask_regions(mask, origin):
    """Keep holes: an OMIT ring must not claim evidence for its empty centre."""
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    return [{"contour": (contour.reshape(-1, 2) + origin).tolist(),
             "holes": [(child.reshape(-1, 2) + origin).tolist() for j, child in enumerate(contours)
                       if hierarchy[0, j, 3] == i]}
            for i, contour in enumerate(contours) if hierarchy[0, i, 3] == -1]


def _omit_halo_mask(side, residual, item, comparison, bounds, remaining, core, threshold, panel_quad):
    """Remove only positive residual caused by an OMIT-supported dark object's blur.

    Reconstruct the surface locally, then apply the *change* in residual so the
    original illumination correction remains intact. Never clear dark support or
    use this interior approximation near a panel edge.
    """
    x, y, w, h = item["side_bbox"]
    empty = np.zeros((h, w), bool)
    if panel_quad is None:
        return empty
    # Five sigma covers the background kernel; edge profiles span another 80 px.
    padding = 128
    if any(cv2.pointPolygonTest(np.asarray(panel_quad, np.float32), (float(px), float(py)), True) < padding + 80
           for px, py in ((x, y), (x + w - 1, y), (x, y + h - 1), (x + w - 1, y + h - 1))):
        return empty
    fx1, fy1, fx2, fy2 = bounds
    _, labels = cv2.connectedComponents((comparison > 0).astype(np.uint8))
    cy, cx = np.nonzero(core)
    touching = np.unique(labels[cy + y - fy1, cx + x - fx1])
    touching = touching[touching != 0]
    if not touching.size:
        return empty
    x1, y1 = max(0, fx1 - padding), max(0, fy1 - padding)
    x2, y2 = min(side.shape[1], fx2 + padding), min(side.shape[0], fy2 + padding)
    source = side[y1:y2, x1:x2]
    fill = np.zeros(source.shape, np.uint8)
    fill[fy1-y1:fy2-y1, fx1-x1:fx2-x1] = np.isin(labels, touching).astype(np.uint8) * 255
    reconstructed = cv2.inpaint(source, fill, 3, cv2.INPAINT_TELEA)
    delta = reconstructed.astype(np.float32) - source.astype(np.float32)
    correction = cv2.GaussianBlur(delta, (0, 0), 2) - cv2.GaussianBlur(delta, (0, 0), 24)
    original = residual[y:y+h, x:x+w]
    corrected = original + correction[y-y1:y-y1+h, x-x1:x-x1+w]
    return remaining & (original > threshold) & (np.abs(corrected) <= threshold)


def _candidate_evidence(item, side, front, omit, detector, omit_info, transform, zone_mask, residual, params,
                        *, mark_mask=None, detection_threshold=None, panel_quad=None, composite_context=None):
    """Evaluate actual CV support pixels, not the candidate bounding rectangle."""
    x, y, w, h = item["side_bbox"]
    support = item.pop("_mask").astype(bool)
    remaining = support & (zone_mask[y:y + h, x:x + w] == 0)
    item["excluded_area_px"] = int(np.count_nonzero(support & ~remaining))
    item["mark_excluded_area_px"] = 0
    if mark_mask is not None:
        mark_local = mark_mask[y:y + h, x:x + w] > 0
        item["mark_excluded_area_px"] = int(np.count_nonzero(support & mark_local))
        remaining &= ~mark_local
    item["dust"] = {"status": "unavailable", "reason": omit_info.get("reason", "缺少 OMIT"), "overlap_ratio": None}
    item["crop_bounds"] = {"side": list(_crop_bounds(item["side_contour"], side.shape, params["crop_padding_px"]))}
    mask, front_bounds = None, None
    dust_local = np.zeros((h, w), bool)
    if front is not None and transform is not None:
        front_bounds = _crop_bounds(item["front_contour"], front.shape, params["crop_padding_px"])
        item["crop_bounds"]["front"] = list(front_bounds)
    aligned = omit is not None and omit.shape[:2] == side.shape[:2]
    omit_bounds = item["crop_bounds"]["side"] if aligned else None
    if aligned:
        item["crop_bounds"]["omit"] = list(omit_bounds)
    if aligned and detector is not None and omit_info.get("status") != "unavailable":
        fx1, fy1, fx2, fy2 = omit_bounds
        if fx2 > fx1 and fy2 > fy1:
            try:
                _, mask, _, detail = detector(omit[fy1:fy2, fx1:fx2])
                if mask is None or mask.shape != (fy2 - fy1, fx2 - fx1) or not np.isfinite(mask).all():
                    raise ValueError("OMIT 遮罩尺寸無效")
                mask = (mask > 0).astype(np.uint8) * 255
                margin = params["mapping_margin_px"]
                comparison = cv2.dilate(mask, np.ones((margin * 2 + 1, margin * 2 + 1), np.uint8)) if margin else mask
                yy, xx = np.nonzero(support)
                mx, my = xx + x - fx1, yy + y - fy1
                in_crop = (mx >= 0) & (my >= 0) & (mx < mask.shape[1]) & (my < mask.shape[0])
                if not in_crop.all():
                    raise ValueError("側拍候選超出 OMIT 有效範圍")
                dust_local[yy, xx] = comparison[my, mx] > 0
                compared_area = int(np.count_nonzero(remaining))
                overlap_area = int(np.count_nonzero(dust_local & remaining))
                base_local = np.zeros((h, w), bool)
                base_local[yy, xx] = mask[my, mx] > 0
                ratio = float(overlap_area / max(1, compared_area))
                threshold = detection_threshold if detection_threshold is not None else params["min_contrast_gray"]
                core = remaining & (residual[y:y+h, x:x+w] < -threshold)
                core_area = int(np.count_nonzero(core))
                core_ratio = float(np.count_nonzero(core & dust_local) / max(1, core_area))
                core_match = core_area >= params["min_area_px"] and core_ratio >= params["dust_overlap_ratio"]
                suspected = ratio >= params["dust_overlap_ratio"] or core_match
                item["dust"].update(status="suspected" if suspected else "clear", reason=str(detail),
                                    overlap_ratio=round(ratio, 4), margin_px=margin,
                                    mask_overlap_ratio=round(float(np.count_nonzero(base_local & remaining) / max(1, compared_area)), 4),
                                    compared_area_px=compared_area, overlap_area_px=overlap_area,
                                    uncovered_area_px=compared_area - overlap_area,
                                    core_area_px=core_area, core_overlap_ratio=round(core_ratio, 4) if core_area else None,
                                    match_basis="support" if ratio >= params["dust_overlap_ratio"] else "dark_core" if core_match else "none",
                                    halo_removed_area_px=0)
                if suspected:
                    halo = (_omit_halo_mask(side, residual, item, comparison, omit_bounds, remaining, core,
                                           threshold, panel_quad) if core_match else np.zeros_like(remaining))
                    item["dust"]["halo_removed_area_px"] = int(np.count_nonzero(halo & ~dust_local))
                    # Only direct OMIT coverage may authorize a point-level OK;
                    # inferred halo pixels must never become positive evidence.
                    item["dust"]["suppressed_regions"] = _mask_regions(dust_local & remaining, [x, y])
                    remaining &= ~(dust_local | halo)
                    item["dust"]["status"] = "suppressed"
            except Exception as exc:
                item["dust"].update(status="unavailable", reason=f"灰塵證據無法產生：{exc}")
    elif omit is not None and not aligned:
        item["dust"]["reason"] = "側拍白畫面／OMIT 尺寸不一致，未自動縮放屏蔽"
    count, labels, stats, _ = cv2.connectedComponentsWithStats(remaining.astype(np.uint8))
    accepted = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= params["min_area_px"]]
    remaining = np.isin(labels, accepted) if accepted else np.zeros_like(remaining)
    item["remaining_area_px"] = int(remaining.sum())
    item["remaining_contrast_gray"] = round(float(np.abs(residual[y:y + h, x:x + w][remaining]).max()), 2) if remaining.any() else 0
    contours, _ = cv2.findContours(remaining.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    item["remaining_contours"] = [(c.reshape(-1, 2) + [x, y]).tolist() for c in contours]
    item["disposition"] = ("retained" if remaining.any() else
                           "mark_suppressed" if item["mark_excluded_area_px"] == int(support.sum()) else
                           "dust_suppressed" if item["dust"]["status"] == "suppressed" else "excluded")
    if composite_context is not None:
        composite_context["mask"] = mask
        return None  # Formal colours and AOI evidence are available after every candidate is filtered.
    return _candidate_comparison(item, side, front, omit, mask)


def inspect_side_white_image(side_path: Path, front_path: Optional[Path], output_dir: Path,
                             *, rotate_180: bool = False, params: Optional[dict] = None,
                             context: Optional[dict] = None, omit_image=None, dust_detector=None,
                             omit_info: Optional[dict] = None, include_all_candidates: bool = False) -> dict:
    """Detect in camera pixels, then map contours; missing mapping never implies OK."""
    started = time.perf_counter()
    side_path = Path(side_path)
    front_path = Path(front_path) if front_path else None
    payload = {"algorithm": ALGORITHM, "shadow_only": True, "status": "ERROR",
               "bomb_source_prefix": "W0F00000",
               "side_image": Path(side_path).name, "front_image": Path(front_path).name if front_path else "",
               "rotation_applied": bool(rotate_180), "coordinate_space": "detection_image_pixels",
               "candidates": [], "mapping": {"status": "unavailable"}, "artifacts": {}}
    context = context or {}
    omit_info = dict(omit_info or {"status": "unavailable", "reason": "缺少 OMIT"})
    omit_info["coordinate_space"] = "side_detection_pixels"
    if omit_image is not None:
        omit_info["size"] = [omit_image.shape[1], omit_image.shape[0]]
    payload["evidence_context"] = {k: v for k, v in context.items() if k != "config"}
    payload["omit"] = omit_info
    config = context.get("config")
    payload["dust_parameters"] = {k: v for k, v in vars(config).items() if k.startswith("dust_")} if config else {}
    try:
        params = normalize_side_white_params(params)
        payload["parameters"] = dict(params)
        payload["bombs"], _ = _bomb_geometry(context, None, None, (1, 1), params)
        side = cv2.imdecode(np.fromfile(str(side_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if side is None:
            raise ValueError("側拍圖片無法讀取")
        if rotate_180:
            side = cv2.rotate(side, cv2.ROTATE_180)
        localization = {}
        quad = detect_panel_quad(side, source_name=side_path.name, view="side", rotate_180=rotate_180,
                                 localization=localization)
        payload["localization"] = localization
        panel_boundary = np.asarray(localization["boundary"], np.float32)
        payload.update(side_size=[side.shape[1], side.shape[0]], side_polygon=quad.tolist())
        front, front_quad, transform = None, None, None
        if front_path:
            try:
                front = cv2.imdecode(np.fromfile(str(front_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if front is None:
                    raise ValueError("正拍圖片無法讀取")
                if rotate_180:
                    front = cv2.rotate(front, cv2.ROTATE_180)
                front_quad, geometry_source = _front_quad_for_mapping(
                    side_path, front_path, front, context, rotate_180)
                transform = cv2.getPerspectiveTransform(quad, front_quad)
                payload["front_size"] = [front.shape[1], front.shape[0]]
                payload["mapping"] = {"status": "estimated", "method": "panel_border_homography",
                                      "front_geometry_source": geometry_source,
                                      "front_image": front_path.name, "rotation_applied": bool(rotate_180),
                                      "matrix": transform.tolist(), "front_polygon": front_quad.tolist(),
                                      "reason": "面板邊界估算；尚未做同設備多點校正，無全域精度保證"}
            except (ValueError, OSError, cv2.error) as exc:
                front_quad, transform = None, None
                payload["mapping"]["reason"] = f"正拍 {front_path.name} 定位／映射失敗：{exc}"
                payload["mapping"]["diagnostics"] = getattr(exc, "diagnostics", {
                    "source_image": front_path.name, "view": "front", "stage": "geometry_validation",
                    "rotation_applied": bool(rotate_180)})
                logger.warning("[SIDE_WHITE_MAPPING] side=%s front=%s rotation=%s status=unavailable reason=%s details=%s",
                               side_path, front_path, rotate_180, exc, payload["mapping"]["diagnostics"])
        else:
            payload["mapping"]["reason"] = "缺少同次拍攝的正拍白畫面，僅保留側拍座標"
            logger.warning("[SIDE_WHITE_MAPPING] side=%s front=none rotation=%s status=unavailable reason=%s",
                           side_path, rotate_180, payload["mapping"]["reason"])
        bombs, force_mask = _bomb_geometry(context, front_quad, transform, side.shape, params)
        candidates, residual, exclusions, threshold, _ = _candidates(
            side, quad, params, limit=None, force_mask=force_mask, panel_boundary=panel_boundary)
        _match_bombs(candidates, bombs)
        zone_mask, zones = _zone_mask(context, side.shape, transform, params)
        from capi_side_report import mapped_inference_marks
        marks = mapped_inference_marks(payload)
        mark_mask = np.zeros(side.shape, np.uint8)
        if marks:
            front_mark_mask = np.zeros(front.shape, np.uint8)
            for mark in marks:
                x, y, w, h = mark["front_bbox"]
                x1, y1, x2, y2 = np.ceil([x, y, x + w, y + h]).astype(int)
                front_mark_mask[y1:y2, x1:x2] = 255
            mark_mask = cv2.warpPerspective(front_mark_mask, np.linalg.inv(transform),
                                           side.shape[::-1], flags=cv2.INTER_NEAREST)
        payload.update(candidates=candidates, exclusions=exclusions, configured_zones=zones,
                       inference_mark_regions=marks, bombs=bombs, threshold_gray=round(threshold, 3))
        payload["exclusion_status"] = ("disabled" if not params["apply_exclusions"] else
                                       "unavailable" if transform is None else "applied")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        # Filtering and bomb matching run on every candidate. Only image generation is capped.
        composites = {}
        composite_contexts = []
        for item in candidates:
            point = np.array(item["side_xy"], np.float32)
            item["side_raw_xy"] = ((np.array(side.shape[::-1]) - 1 - point) if rotate_180 else point).tolist()
            item["front_xy"] = None
            item["front_raw_xy"] = None
            if transform is not None:
                mapped = cv2.perspectiveTransform(point.reshape(1, 1, 2), transform)[0, 0]
                item["front_xy"] = mapped.tolist()
                item["front_raw_xy"] = ((np.array(front.shape[::-1]) - 1 - mapped) if rotate_180 else mapped).tolist()
                contour = np.array(item["side_contour"], np.float32).reshape(-1, 1, 2)
                item["front_contour"] = cv2.perspectiveTransform(contour, transform).reshape(-1, 2).tolist()
            support = item["_mask"]
            composite_context = {}
            _candidate_evidence(item, side, front, omit_image, dust_detector, omit_info,
                                transform, zone_mask, residual, params, mark_mask=mark_mask,
                                detection_threshold=threshold, panel_quad=panel_boundary,
                                composite_context=composite_context)
            item["excluded_zone_names"] = []
            if item["excluded_area_px"]:
                bx, by, bw, bh = item["side_bbox"]
                for zone in zones:
                    local_mask = np.zeros((bh, bw), np.uint8)
                    polygon = np.asarray(zone["side_polygon"], np.float32) - [bx, by]
                    cv2.fillConvexPoly(local_mask, np.rint(polygon).astype(np.int32), 255)
                    if np.any((support > 0) & (local_mask > 0)):
                        item["excluded_zone_names"].append(zone["name"])
            if len(composite_contexts) < 100:
                key = f"candidate_{item['id']}"
                item["composite_key"] = key
                composite_contexts.append((item, composite_context["mask"]))
        for bomb in bombs:
            matched = [c for c in candidates if bomb["id"] in c["bomb_ids"]]
            bomb["overlaps_exclusion"] = any(c["excluded_area_px"] > 0 for c in matched)
            bomb["overlaps_dust"] = any((c["dust"].get("overlap_ratio") or 0) > 0 for c in matched)
            if bomb.get("side_points"):
                bomb["side_raw_points"] = _raw_points(bomb["side_points"], side.shape, rotate_180)
                # Report zone conflict even when there is no detected candidate.
                path_mask = np.zeros_like(zone_mask)
                points = np.rint(bomb["side_points"]).astype(int)
                if bomb["type"] == "point":
                    cv2.circle(path_mask, tuple(points[0]), 1, 255, -1)
                else:
                    cv2.line(path_mask, tuple(points[0]), tuple(points[1]), 255, 1)
                bomb["overlaps_exclusion"] |= bool(np.any((path_mask > 0) & (zone_mask > 0)))
        summary = {"raw": len(candidates), "retained": sum(c["disposition"] == "retained" and not c["bomb_ids"] for c in candidates),
                   "excluded": sum(c["disposition"] == "excluded" for c in candidates),
                   "mark_suppressed": sum(c["disposition"] == "mark_suppressed" for c in candidates),
                   "dust_suppressed": sum(c["disposition"] == "dust_suppressed" for c in candidates),
                   "dust_suspected": sum(c["dust"]["status"] == "suspected" for c in candidates),
                   "bomb_candidates": sum(bool(c["bomb_ids"]) for c in candidates),
                   "bomb_matched": sum(b["status"] == "matched" for b in bombs), "bomb_total": len(bombs)}
        payload.update(summary=summary, truncated=False, composites_truncated=len(candidates) > 100,
                       status="CANDIDATES" if summary["retained"] else "FILTERED" if candidates else "NO_CANDIDATES")
        side_view = _preview(side, quad)
        front_view = _preview(front, front_quad) if transform is not None else None
        residual_view = cv2.cvtColor(np.clip(128 + residual * 10, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        payload["candidate_display"] = _candidate_preview_scope(payload)
        from capi_side_report import compare_side_record, draw_side_annotations, retained_candidate_contours
        comparison = compare_side_record({"payload": payload, "status": payload["status"]},
                                         params["csjbl_preview_radius_product_px"])
        retained = retained_candidate_contours(payload)
        for item, mask in composite_contexts:
            key = item["composite_key"]
            composite = _candidate_comparison(item, side, front, omit_image, mask,
                                             payload=payload, comparison=comparison, retained=retained)
            composites[key] = _save_preview(output_dir / f"{key}.jpg", composite)
        payload["artifacts"].update(composites)
        payload["candidate_comparison_version"] = 3
        views = {"side": side_view, "residual": residual_view, "front": front_view}
        all_views = {}
        if include_all_candidates:
            all_views = {name + "_all": view for name, view in views.items()}
        # Unannotated, unadjusted copies: report crops must show the defect as captured.
        side_clean = side
        front_clean = front if front_view is not None else None
        omit_view = omit_image if omit_image is not None and omit_image.shape == side.shape else None
        for name, view in {**views, **all_views, "side_clean": side_clean, "front_clean": front_clean,
                           "omit": omit_view}.items():
            if view is not None:
                # Show the panel at a useful size; coordinates remain those of the full image.
                preview_quad = front_quad if name.startswith("front") else panel_boundary
                bx, by, bw, bh = cv2.boundingRect(preview_quad)
                left, top = max(0, bx - 20), max(0, by - 20)
                crop = view[top:min(view.shape[0], by + bh + 20), left:min(view.shape[1], bx + bw + 20)]
                payload.setdefault("preview_bounds", {})[name] = [left, top, crop.shape[1], crop.shape[0]]
                if name in {"side", "front", "residual", "side_all", "front_all", "residual_all"}:
                    # Annotate after thumbnail resizing, so labels stay readable on large captures.
                    resize = min(1, 1800 / max(crop.shape[:2]))
                    crop = (cv2.resize(crop, None, fx=resize, fy=resize, interpolation=cv2.INTER_AREA)
                            if resize < 1 else crop.copy())
                    draw_side_annotations(crop, payload, comparison, "front" if name.startswith("front") else "side",
                                          payload["preview_bounds"][name], all_candidates=name.endswith("_all"))
                payload["artifacts"][name] = _save_preview(output_dir / (name + ".jpg"), crop)
        payload["preview_annotation_version"] = 4
    except (ValueError, OSError, cv2.error) as exc:
        payload["status"] = "ERROR"
        payload["reason"] = str(exc)
        payload["diagnostics"] = getattr(exc, "diagnostics", {})
        logger.warning("[SIDE_WHITE_INSPECTION] side=%s front=%s rotation=%s status=ERROR reason=%s details=%s",
                       side_path, front_path, rotate_180, exc, payload["diagnostics"])
    for item in payload["candidates"]:
        item.pop("_mask", None)
        if "side_raw_xy" not in item:
            point = np.asarray(item["side_xy"], np.float32)
            item["side_raw_xy"] = ((np.array(payload["side_size"]) - 1 - point) if rotate_180 else point).tolist()
        item.setdefault("front_raw_xy", None)
    payload["processing_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return payload
