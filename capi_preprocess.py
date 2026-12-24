"""共用前處理：訓練 / 推論皆使用此模組。

從 capi_inference.py 抽出 Otsu / panel polygon / tile 切分 / zone 分類，
讓訓練端與推論端走同一套邏輯。
"""
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Iterable, Any, Callable
import logging
import time
import numpy as np
import cv2
from capi_image_orientation import read_detection_image
from capi_image_preprocess_lab import apply_preprocess_method, normalize_preprocess_pipeline
from capi_image_naming import CAPI_LIGHTING_PREFIXES, canonical_image_prefix
from capi_boundary_refinement import refine_panel_polygon_from_raw


logger = logging.getLogger("capi.preprocess")


# AOI product-coordinate mapping uses this legacy fallback when the model or
# inference record does not carry an explicit product resolution.
DEFAULT_PRODUCT_RESOLUTION = (1920, 1080)


def rect_polygon_from_bounds(
    bounds: Optional[Tuple[int, int, int, int]],
) -> Optional[np.ndarray]:
    """Build the same inclusive rectangular panel polygon used by inference."""
    if bounds is None:
        return None
    x1, y1, x2, y2 = (int(value) for value in bounds)
    if x2 <= x1 or y2 <= y1:
        return None
    return np.array(
        [[x1, y1], [x2 - 1, y1], [x2 - 1, y2 - 1], [x1, y2 - 1]],
        dtype=np.float32,
    )


def resolve_aoi_inward_shift_axes(
    img_x: int,
    img_y: int,
    bounds: Tuple[int, int, int, int],
    tile_size: int,
) -> str:
    """Return the panel axis that an AOI tile is allowed to shift inward on."""
    half = int(tile_size) // 2
    x1, y1, x2, y2 = (int(value) for value in bounds)
    near_top_or_bottom = (img_y - y1 < half) or (y2 - img_y < half)
    near_left_or_right = (img_x - x1 < half) or (x2 - img_x < half)
    if near_top_or_bottom and not near_left_or_right:
        return "y"
    if near_left_or_right and not near_top_or_bottom:
        return "x"
    return "xy"


def _aoi_mapping_geometry(raw_bounds, panel_polygon):
    """Detect area contamination and protrusions along a single image axis."""
    if panel_polygon is None:
        return None, 1.0, False
    polygon = np.asarray(panel_polygon, dtype=np.float32).reshape(-1, 2)
    if (polygon.shape != (4, 2) or not np.isfinite(polygon).all()
            or not cv2.isContourConvex(polygon)):
        return None, 1.0, False
    width = max(1, raw_bounds[2] - raw_bounds[0])
    height = max(1, raw_bounds[3] - raw_bounds[1])
    coverage = abs(float(cv2.contourArea(polygon))) / (width * height)
    span = np.ptp(polygon, axis=0)
    # A 9% bottom protrusion still passes the historical 90% area check.
    # Use the polygon when either raw axis includes >5% extra extent; small
    # boundary refinement differences retain the existing linear mapping.
    contaminated = coverage < 0.90 or span[0] / width < 0.95 or span[1] / height < 0.95
    return polygon, coverage, bool(contaminated)


def map_image_coord_to_product(
    image_x: int,
    image_y: int,
    raw_bounds: Tuple[int, int, int, int],
    product_resolution: Tuple[int, int],
    panel_polygon: Optional[np.ndarray] = None,
) -> Tuple[int, int]:
    """Report image peaks using the same contaminated-bound correction as AOI crops."""
    width, height = product_resolution
    x1, y1, x2, y2 = raw_bounds
    px = (float(image_x) - x1) * width / max(1, x2 - x1)
    py = (float(image_y) - y1) * height / max(1, y2 - y1)
    try:
        polygon, _coverage, contaminated = _aoi_mapping_geometry(raw_bounds, panel_polygon)
        if polygon is not None and contaminated:
            target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
            transform = cv2.getPerspectiveTransform(polygon, target)
            mapped = cv2.perspectiveTransform(
                np.array([[[float(image_x), float(image_y)]]], dtype=np.float32), transform,
            )[0, 0]
            if np.isfinite(mapped).all():
                px, py = float(mapped[0]), float(mapped[1])
    except (cv2.error, TypeError, ValueError):
        pass
    return max(0, min(width, int(round(px)))), max(0, min(height, int(round(py))))


def map_product_coord_to_image(
    px: int,
    py: int,
    raw_bounds: Tuple[int, int, int, int],
    product_resolution: Optional[Tuple[int, int]] = None,
    panel_polygon: Optional[np.ndarray] = None,
) -> Tuple[int, int]:
    """Map a product AOI coordinate using the formal inference mapping.

    The linear mapping is retained as the first choice.  When a valid panel
    polygon shows that the linear point is outside a contaminated/raw bound,
    the same four-corner perspective correction as production inference is
    used instead.  Keeping this helper shared prevents NG training crops from
    being sampled from a different coordinate system than validation.
    """
    product_width, product_height = product_resolution or DEFAULT_PRODUCT_RESOLUTION
    x_start, y_start, x_end, y_end = (int(value) for value in raw_bounds)
    product_img_width = x_end - x_start
    product_img_height = y_end - y_start
    if product_width <= 0 or product_height <= 0:
        product_width, product_height = DEFAULT_PRODUCT_RESOLUTION

    img_x = int(px * product_img_width / product_width + x_start)
    img_y = int(py * product_img_height / product_height + y_start)

    if panel_polygon is None:
        return img_x, img_y

    try:
        polygon, polygon_coverage, raw_bounds_contaminated = _aoi_mapping_geometry(
            raw_bounds, panel_polygon,
        )
        if polygon is None:
            return img_x, img_y

        raw_distance = float(cv2.pointPolygonTest(
            polygon, (float(img_x), float(img_y)), True,
        ))
        if raw_distance >= -1.0 and not raw_bounds_contaminated:
            return img_x, img_y

        source = np.array([
            [0.0, 0.0],
            [float(product_width), 0.0],
            [float(product_width), float(product_height)],
            [0.0, float(product_height)],
        ], dtype=np.float32)
        transform = cv2.getPerspectiveTransform(source, polygon)
        mapped = cv2.perspectiveTransform(
            np.array([[[float(px), float(py)]]], dtype=np.float32),
            transform,
        )[0, 0]
        if not np.isfinite(mapped).all():
            return img_x, img_y

        polygon_x = int(round(float(mapped[0])))
        polygon_y = int(round(float(mapped[1])))
        polygon_distance = float(cv2.pointPolygonTest(
            polygon, (float(polygon_x), float(polygon_y)), True,
        ))
        if polygon_distance < -1.0:
            return img_x, img_y

        logger.warning(
            "AOI mapping corrected by panel polygon: product=(%d,%d) "
            "raw=(%d,%d) raw_dist=%.1fpx coverage=%.3f polygon=(%d,%d)",
            px, py, img_x, img_y, raw_distance, polygon_coverage,
            polygon_x, polygon_y,
        )
        return polygon_x, polygon_y
    except (cv2.error, TypeError, ValueError):
        return img_x, img_y


@dataclass
class PreprocessConfig:
    tile_size: int = 512
    tile_stride: int = 512
    otsu_offset: int = 5
    enable_panel_polygon: bool = True
    edge_threshold_px: int = 768  # compatibility only; grid zones also check full tile clearance
    coverage_min: float = 0.3
    # Edge 取樣 anchor 仍可往 panel 外推半個 tile，但實際 ROI 會再依 polygon 往產品
    # 內側推回來，避免 edge.pt 學到黑色背景邊界。
    # None → tile_size // 2；0 → 關閉額外 edge anchor。
    outer_edge_extend: Optional[int] = None
    image_preprocess_pipeline: List[Dict[str, Any]] = field(default_factory=list)
    cache_processed_image: bool = False
    generate_grid_tiles: bool = True
    preprocess_after_tiling: bool = False
    product_resolution: Optional[Tuple[int, int]] = None
    grid_canonicalization_enabled: bool = False
    grid_samples_per_cell: int = 3
    rotate_180: bool = False
    large_panel_raw_boundary_enabled: bool = False
    large_panel_min_width_ratio: float = 0.85
    large_panel_min_height_ratio: float = 0.80
    raw_boundary_max_edge_residual_p95_ratio: float = 0.03
    image_preprocess_pipelines: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    aoi_only_fast_path_enabled: bool = False
    # Recover only after legacy detection fails, before producing final tiles.
    recover_failed_raw_boundary: bool = False
    # Refine a successful coarse polygon from raw pixels before creating masks.
    raw_gradient_refinement_enabled: bool = False

    def __post_init__(self):
        from capi_dog import validate_execution_mode
        validate_execution_mode(self.image_preprocess_pipeline, self.image_preprocess_pipelines,
                                after_tiling=self.preprocess_after_tiling)
        if self.outer_edge_extend is None:
            self.outer_edge_extend = self.tile_size // 2


def panel_boundary_config_for_station(profile: str, *, for_training: bool = False) -> Dict[str, Any]:
    """Shared raw-boundary settings for inference and training preprocessing."""
    settings = {
        "large_panel_raw_boundary_enabled": profile in ("capi", "aapi"),
        "large_panel_min_width_ratio": 0.75 if profile == "capi" else 0.85,
        "large_panel_min_height_ratio": 0.60 if profile == "capi" else 0.80,
        "raw_boundary_max_edge_residual_p95_ratio": 0.04 if profile == "capi" else 0.03,
        "raw_gradient_refinement_enabled": profile == "capi",
    }
    if for_training:
        settings["recover_failed_raw_boundary"] = profile in ("capi", "aapi")
    return settings


def image_preprocess_pipeline_for_zone(
    config: PreprocessConfig,
    zone: Optional[str],
) -> List[Dict[str, Any]]:
    """Return a zone-specific tile pipeline, with legacy shared fallback."""
    pipelines = getattr(config, "image_preprocess_pipelines", None) or {}
    if zone in ("inner", "edge") and zone in pipelines:
        return list(pipelines[zone] or [])
    return list(getattr(config, "image_preprocess_pipeline", None) or [])


def _refine_raw_polygon(image, polygon, config, *, source_name=""):
    # Small products have a separate dim-band recovery path; its outer edge
    # must not be pulled back to a stronger inner brightness transition.
    if (config.enable_panel_polygon and config.raw_gradient_refinement_enabled
            and not _use_robust_panel_boundary(config)):
        return refine_panel_polygon_from_raw(image, polygon, source_name=source_name)
    return polygon


@dataclass
class TileResult:
    tile_id: int
    x1: int; y1: int; x2: int; y2: int
    image: np.ndarray
    mask: Optional[np.ndarray]
    coverage: float
    zone: str  # "inner" | "edge" | "outside"
    center_dist_to_edge: float
    original_image: Optional[np.ndarray] = field(default=None, repr=False)
    preprocess_pipeline: List[Dict[str, Any]] = field(default_factory=list)
    # 4 個 outer-extension 角 + 4 個 inner-edge 角；訓練 wizard 的「corners-only」
    # panel 模式只收 is_corner=True 的 tile（只給 edge 模型補強用）。
    is_corner: bool = False
    preprocess_steps: List[Dict[str, Any]] = field(default_factory=list)
    preprocess_total_ms: float = 0.0


@dataclass
class PanelPreprocessResult:
    image_path: Path
    lighting: str
    foreground_bbox: Tuple[int, int, int, int]
    panel_polygon: Optional[np.ndarray]
    tiles: List[TileResult] = field(default_factory=list)
    polygon_detection_failed: bool = False
    preprocess_steps: List[Dict[str, Any]] = field(default_factory=list)
    preprocess_total_ms: float = 0.0
    processed_image: Optional[np.ndarray] = field(default=None, repr=False)


LIGHTING_PREFIXES = CAPI_LIGHTING_PREFIXES
BOUNDARY_REFERENCE_PRIORITY = ("W0F00000", "STANDARD", "U0F00000", "G0F00000", "R0F00000", "WGF50500")
BOUNDARY_GRAY_BAND_SHIFT_PARAMS = {
    "low_threshold": 105,
    "high_threshold": 110,
    "dark_shift": 10,
    "bright_shift": 10,
    "band_mode": "keep",
}
BOUNDARY_DETECTION_SCALE = 0.5
BOUNDARY_DOWNSCALE_MIN_SPAN_TILES = 4
BOUNDARY_GAUSSIAN_KERNEL = (5, 5)
BOUNDARY_GAUSSIAN_SIGMA = 1.0
LARGE_PANEL_SIDE_ENDPOINT_TRIM_RATIO = 0.15
SKIP_EXACT = ("Optics.log",)

EDGE_MARGIN = 20
SAMPLE_STEP = 50
OUTLIER_SIGMA = 3.0
MIN_EDGE_LEN_RATIO = 1.0
MIN_POLYGON_AREA_RATIO = 0.9
MIN_SAMPLES_PER_EDGE = 5
EDGE_ENDPOINT_TRIM_RATIO = 0.05
MAX_EDGE_RESIDUAL_P95_RATIO = 0.03
MIN_EDGE_RESIDUAL_P95_PX = 8.0
EDGE_RESIDUAL_COMPARISON_EPSILON_PX = 0.1
SMALL_PRODUCT_MAX_RESOLUTION = (1366, 768)
# Half-tile edge extension has IoU ~= 1/3 with the original edge row. If
# polygon inward-shift makes it overlap more than this, it is not a new sample.
EDGE_EXTENSION_DUPLICATE_IOU = 0.36
LOW_CONTRAST_SIDE_MAX_EXTEND_PX = 128
SIDE_EDGE_STABILIZE_SPAN_PX = 32
LOW_CONTRAST_EDGE_WINDOW_PX = 8
LOW_CONTRAST_EDGE_MIN_STEP = 3.0


def is_small_product_resolution(product_resolution: Optional[Tuple[int, int]]) -> bool:
    """True for the small-panel family that needs robust boundary detection."""
    if not product_resolution:
        return False
    try:
        width, height = product_resolution
        return int(width) <= SMALL_PRODUCT_MAX_RESOLUTION[0] and int(height) <= SMALL_PRODUCT_MAX_RESOLUTION[1]
    except Exception:
        return False


def _use_robust_panel_boundary(config: PreprocessConfig) -> bool:
    return is_small_product_resolution(getattr(config, "product_resolution", None))


def _boundary_detection_gray(
    image: np.ndarray,
    config: PreprocessConfig,
) -> np.ndarray:
    """Boundary detection uses a gray-band-shift contrast split only for edge finding."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    pipeline = getattr(config, "image_preprocess_pipeline", None) or []
    params = BOUNDARY_GRAY_BAND_SHIFT_PARAMS

    try:
        normalized = normalize_preprocess_pipeline(pipeline)
    except Exception:
        normalized = []

    for step in normalized:
        if step.get("method") != "gray_band_shift":
            continue
        params = step.get("params") or params
        break

    try:
        if getattr(config, "aoi_only_fast_path_enabled", False) and gray.dtype == np.uint8:
            # This mapping depends only on pixel value. Evaluate the same method
            # on all 256 values instead of computing unused full-image statistics.
            ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
            lut = apply_preprocess_method(ramp, "gray_band_shift", params)["image"]
            return cv2.LUT(gray, lut)
        result = apply_preprocess_method(gray, "gray_band_shift", params)
        return result["image"]
    except Exception:
        return gray


def _has_low_contrast_boundary_step(profile: np.ndarray, boundary: int, *, rising: bool) -> bool:
    """A dim band needs a local edge, not just a gradual illumination halo.

    The background-relative threshold selects a candidate; it cannot establish
    that the candidate is a physical boundary. Compare short windows on either
    side so a broad brightness ramp does not become a filled panel extension.
    """
    window = LOW_CONTRAST_EDGE_WINDOW_PX
    if boundary < window or boundary + window > len(profile):
        return False
    before = float(np.median(profile[boundary-window:boundary]))
    after = float(np.median(profile[boundary:boundary+window]))
    contrast = after - before if rising else before - after
    return contrast >= LOW_CONTRAST_EDGE_MIN_STEP


def _find_low_contrast_upper_boundary(
    gray: np.ndarray,
    bbox: Tuple[int, int, int, int],
    tile_size: int,
) -> int:
    """Find a dim top band missed by Otsu but attached to the bright panel area."""
    x1, y1, x2, _y2 = bbox
    if y1 <= 0 or x2 - x1 < 32:
        return y1

    search_px = min(max(80, int(tile_size) // 2), y1)
    y0 = y1 - search_px
    width = x2 - x1
    pad = max(20, width // 20)
    xl = min(x2 - 1, x1 + pad)
    xr = max(xl + 1, x2 - pad)
    roi = gray[y0:y1, xl:xr]
    if roi.shape[0] < 16 or roi.shape[1] < 32:
        return y1

    profile = np.median(roi, axis=1).astype(np.float32)
    bg_count = max(5, min(30, len(profile) // 4))
    bg_rows = profile[:bg_count]
    bg = float(np.median(bg_rows))
    mad = float(np.median(np.abs(bg_rows - bg)))
    delta = max(3.0, min(16.0, 3.0 * mad + 2.0))

    above = (profile > bg + delta).astype(np.uint8)
    if not np.any(above):
        return y1
    kernel = np.ones((1, 5), np.uint8)
    closed = cv2.morphologyEx(above.reshape(1, -1), cv2.MORPH_CLOSE, kernel).ravel() > 0

    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for idx, val in enumerate(closed):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, len(closed)))

    min_run = max(8, min(24, len(profile) // 12))
    max_gap = max(12, min(24, len(profile) // 10))
    for run_start, run_end in runs:
        if run_end - run_start < min_run:
            continue
        if (len(profile) - run_end <= max_gap
                and _has_low_contrast_boundary_step(profile, run_start, rising=True)):
            return y0 + run_start
    return y1


def _find_low_contrast_side_boundary(
    gray: np.ndarray,
    bbox: Tuple[int, int, int, int],
    tile_size: int,
    side: str,
) -> int:
    """Find a dim left/right band missed by Otsu but attached to the panel."""
    x1, y1, x2, y2 = bbox
    img_w = gray.shape[1]
    if y2 - y1 < 32 or x2 <= x1:
        return x1 if side == "left" else x2

    if side == "left":
        search_px = min(max(80, int(tile_size) // 2), x1)
        if search_px <= 0:
            return x1
        x0, x_end = x1 - search_px, x1
    elif side == "right":
        search_px = min(max(80, int(tile_size) // 2), img_w - x2)
        if search_px <= 0:
            return x2
        x0, x_end = x2, x2 + search_px
    else:
        raise ValueError("side must be 'left' or 'right'")

    height = y2 - y1
    pad = max(20, height // 20)
    yt = min(y2 - 1, y1 + pad)
    yb = max(yt + 1, y2 - pad)
    roi = gray[yt:yb, x0:x_end]
    if roi.shape[0] < 32 or roi.shape[1] < 16:
        return x1 if side == "left" else x2

    profile = np.median(roi, axis=0).astype(np.float32)
    bg_count = max(5, min(30, len(profile) // 4))
    bg_cols = profile[:bg_count] if side == "left" else profile[-bg_count:]
    bg = float(np.median(bg_cols))
    mad = float(np.median(np.abs(bg_cols - bg)))
    delta = max(3.0, min(16.0, 3.0 * mad + 2.0))

    above = (profile > bg + delta).astype(np.uint8)
    if not np.any(above):
        return x1 if side == "left" else x2
    kernel = np.ones((1, 5), np.uint8)
    closed = cv2.morphologyEx(above.reshape(1, -1), cv2.MORPH_CLOSE, kernel).ravel() > 0

    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for idx, val in enumerate(closed):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, len(closed)))

    min_run = max(8, min(24, len(profile) // 12))
    max_gap = max(12, min(24, len(profile) // 10))
    for run_start, run_end in runs:
        if run_end - run_start < min_run:
            continue
        if side == "left" and len(profile) - run_end <= max_gap:
            candidate = x0 + run_start
            if x1 - candidate > LOW_CONTRAST_SIDE_MAX_EXTEND_PX:
                return x1
            if _has_low_contrast_boundary_step(profile, run_start, rising=True):
                return candidate
        if side == "right" and run_start <= max_gap:
            candidate = x0 + run_end
            if candidate - x2 > LOW_CONTRAST_SIDE_MAX_EXTEND_PX:
                return x2
            if _has_low_contrast_boundary_step(profile, run_end, rising=False):
                return candidate
    return x1 if side == "left" else x2


def filter_panel_lighting_files(
    folder: Path,
    image_files: Optional[Iterable[Path]] = None,
    prefix_resolver: Optional[Callable[[str], str]] = None,
    allowed_prefixes: Optional[Iterable[str]] = None,
) -> Dict[str, Path]:
    """從 panel folder 過濾出支援的獨立 lighting 圖。

    只保留支援的 lighting prefix 圖；其他（S* 側拍 / B0F 黑屏 /
    PINIGBI / OMIT / Optics.log）自然被忽略。

    Returns: {"G0F00000": Path, ...}，缺哪個 lighting 就少哪個 key。
    """
    def _is_newer(candidate: Path, current: Path) -> bool:
        try:
            cand_key = (candidate.stat().st_mtime_ns, candidate.name)
            curr_key = (current.stat().st_mtime_ns, current.name)
        except OSError:
            cand_key = (0, candidate.name)
            curr_key = (0, current.name)
        return cand_key > curr_key

    resolve_prefix = prefix_resolver or canonical_image_prefix
    allowed = set(allowed_prefixes or LIGHTING_PREFIXES)
    result: Dict[str, Path] = {}
    entries = image_files if image_files is not None else folder.iterdir()
    for entry in entries:
        entry = Path(entry)
        if not entry.is_file():
            continue
        name = entry.name
        if name in SKIP_EXACT:
            continue
        lighting = resolve_prefix(name)
        if lighting in allowed:
            if lighting not in result or _is_newer(entry, result[lighting]):
                result[lighting] = entry
            continue
    return result


def isolate_panel_foreground(
    binary: np.ndarray,
    *,
    min_area: Optional[float] = 1000,
) -> Tuple[Optional[Tuple[int, int, int, int]], np.ndarray]:
    """Keep the main panel contour, excluding disconnected lamps/reflections.

    The same foreground must define both the bbox and the polygon edge samples.
    Preserve holes inside the panel and leave the caller's mask untouched.
    """
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, np.zeros_like(binary)
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if min_area is not None and area <= min_area:
        return None, np.zeros_like(binary)

    x, y, width, height = cv2.boundingRect(contour)
    bounds = (x, y, x + width, y + height)
    panel_mask = np.zeros_like(binary)
    cv2.drawContours(panel_mask, [contour], -1, 255, thickness=cv2.FILLED)
    cv2.bitwise_and(binary, panel_mask, dst=panel_mask)
    ignored = sum(
        1 for other in contours
        if min_area is None or cv2.contourArea(other) > min_area
    ) - 1
    if ignored:
        logger.info(
            "[boundary] panel_foreground bbox=%s area=%.1f ignored_components=%d",
            bounds, area, ignored,
        )
    return bounds, panel_mask


def detect_panel_polygon(
    image: np.ndarray,
    config: PreprocessConfig,
    *,
    side_endpoint_trim_ratio: float = EDGE_ENDPOINT_TRIM_RATIO,
    isolate_largest_contour: bool = False,
    max_edge_residual_p95_ratio: float = MAX_EDGE_RESIDUAL_P95_RATIO,
) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]:
    """Otsu binarize → 最大連通輪廓 bbox → polyfit 4 角 polygon。

    Returns:
        (bbox, polygon)
        bbox = (x1, y1, x2, y2)，若 binarize 失敗回 (None, None)
        polygon = (4,2) float32 [TL, TR, BR, BL]，偵測失敗或 enable_panel_polygon=False 回 None
    """
    if image is None or image.size == 0:
        return None, None

    gray = _boundary_detection_gray(image, config)
    if _use_robust_panel_boundary(config):
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((15, 15), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        panel_bounds, binary = isolate_panel_foreground(binary)
        if panel_bounds is None:
            return None, None

        img_h, img_w = binary.shape[:2]
        raw_x1, raw_y1, raw_x2, raw_y2 = panel_bounds
        top_y = _find_low_contrast_upper_boundary(
            gray,
            (raw_x1, raw_y1, raw_x2, raw_y2),
            config.tile_size,
        )
        left_x = _find_low_contrast_side_boundary(
            gray,
            (raw_x1, raw_y1, raw_x2, raw_y2),
            config.tile_size,
            "left",
        )
        right_x = _find_low_contrast_side_boundary(
            gray,
            (raw_x1, raw_y1, raw_x2, raw_y2),
            config.tile_size,
            "right",
        )
        if top_y < raw_y1:
            binary[top_y:raw_y1, left_x:right_x] = 255
        if left_x < raw_x1:
            binary[top_y:raw_y2, left_x:raw_x1] = 255
        if right_x > raw_x2:
            binary[top_y:raw_y2, raw_x2:right_x] = 255
        raw_x1 = left_x
        raw_y1 = top_y
        raw_x2 = right_x

        offset = max(0, int(config.otsu_offset))
        x1 = max(0, raw_x1 + offset)
        y1 = max(0, raw_y1 + offset)
        x2 = min(img_w, raw_x2 - offset)
        y2 = min(img_h, raw_y2 - offset)
        if x1 >= x2 or y1 >= y2:
            x1, y1, x2, y2 = 0, 0, img_w, img_h
    else:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        panel_bounds, binary = isolate_panel_foreground(binary, min_area=None)
        if panel_bounds is None:
            return None, None
        raw_x1, raw_y1, raw_x2, raw_y2 = panel_bounds
        offset = config.otsu_offset
        x1, y1, x2, y2 = (
            raw_x1 + offset, raw_y1 + offset, raw_x2 - offset, raw_y2 - offset,
        )
    bbox = (x1, y1, x2, y2)

    if not config.enable_panel_polygon:
        return bbox, None

    polygon = _polyfit_polygon(
        binary,
        bbox,
        config.tile_size,
        stabilize_near_vertical_edges=_use_robust_panel_boundary(config),
        side_endpoint_trim_ratio=side_endpoint_trim_ratio,
        isolate_largest_contour=isolate_largest_contour,
        max_edge_residual_p95_ratio=max_edge_residual_p95_ratio,
    )
    return bbox, polygon


def detect_panel_boundary(
    image: np.ndarray,
    config: PreprocessConfig,
    *,
    source_name: str = "",
    isolate_largest_contour: bool = False,
) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]:
    """Detect the panel boundary from the raw image, independent of model preprocessing."""
    if image is None or image.size == 0:
        return None, None

    started = time.perf_counter()
    img_h, img_w = image.shape[:2]
    robust_boundary = _use_robust_panel_boundary(config)
    can_downscale = (
        not robust_boundary
        and min(img_h, img_w)
        >= BOUNDARY_DOWNSCALE_MIN_SPAN_TILES * max(1, int(config.tile_size))
    )
    requested_scale = BOUNDARY_DETECTION_SCALE if can_downscale else 1.0

    if requested_scale < 1.0:
        scaled_w = max(1, int(round(img_w * requested_scale)))
        scaled_h = max(1, int(round(img_h * requested_scale)))
        boundary_image = cv2.resize(
            image,
            (scaled_w, scaled_h),
            interpolation=cv2.INTER_AREA,
        )
    else:
        scaled_w, scaled_h = img_w, img_h
        boundary_image = image

    # Small-product detection already applies its own blur before Otsu.  The
    # regular path needs this dedicated low-pass step so display pixel grids or
    # model sharpening cannot destabilize first/last-foreground edge samples.
    if not robust_boundary:
        boundary_image = cv2.GaussianBlur(
            boundary_image,
            BOUNDARY_GAUSSIAN_KERNEL,
            sigmaX=BOUNDARY_GAUSSIAN_SIGMA,
        )
    normalize_ms = (time.perf_counter() - started) * 1000.0

    scale_x = scaled_w / float(img_w)
    scale_y = scaled_h / float(img_h)
    scaled_cfg = replace(
        config,
        tile_size=max(1, int(round(config.tile_size * min(scale_x, scale_y)))),
        tile_stride=max(1, int(round(config.tile_stride * min(scale_x, scale_y)))),
        otsu_offset=max(0, int(round(config.otsu_offset * min(scale_x, scale_y)))),
    )

    detect_started = time.perf_counter()
    bbox, polygon = detect_panel_polygon(
        boundary_image,
        scaled_cfg,
        side_endpoint_trim_ratio=LARGE_PANEL_SIDE_ENDPOINT_TRIM_RATIO,
        isolate_largest_contour=isolate_largest_contour,
        max_edge_residual_p95_ratio=(
            config.raw_boundary_max_edge_residual_p95_ratio
        ),
    )
    detect_ms = (time.perf_counter() - detect_started) * 1000.0

    if bbox is not None and (scale_x != 1.0 or scale_y != 1.0):
        bbox = (
            int(round(bbox[0] / scale_x)),
            int(round(bbox[1] / scale_y)),
            int(round(bbox[2] / scale_x)),
            int(round(bbox[3] / scale_y)),
        )
    if polygon is not None and (scale_x != 1.0 or scale_y != 1.0):
        polygon = polygon.astype(np.float32, copy=True)
        polygon[:, 0] /= scale_x
        polygon[:, 1] /= scale_y

    polygon = _refine_raw_polygon(image, polygon, config, source_name=source_name)

    if polygon is not None:
        status = "ok"
    elif not config.enable_panel_polygon and bbox is not None:
        status = "bbox_only"
    else:
        status = "polygon_failed"
    logger.info(
        "[boundary] source=%s input=raw scale=%.2f gaussian=%s "
        "normalize=%.1fms detect=%.1fms status=%s bbox=%s",
        source_name or "-",
        min(scale_x, scale_y),
        "internal" if robust_boundary else "5x5",
        normalize_ms,
        detect_ms,
        status,
        bbox,
    )
    return bbox, polygon


def _detect_large_panel_boundary_file(
    image_path: Path,
    config: PreprocessConfig,
) -> Tuple[
    Optional[Tuple[int, int, int, int]],
    Optional[np.ndarray],
    Optional[bool],
]:
    image = read_detection_image(image_path, cv2.IMREAD_GRAYSCALE, config.rotate_180)
    if image is None:
        raise FileNotFoundError(f"無法載入圖片: {image_path}")
    return _detect_large_panel_raw_boundary(
        image,
        config,
        source_name=image_path.name,
    )


def _detect_large_panel_raw_boundary(
    image: np.ndarray,
    config: PreprocessConfig,
    *,
    source_name: str = "",
) -> Tuple[
    Optional[Tuple[int, int, int, int]],
    Optional[np.ndarray],
    Optional[bool],
]:
    """Return boundary plus occupancy eligibility; None means detection failed."""
    bbox, polygon = detect_panel_boundary(
        image,
        config,
        source_name=source_name,
        isolate_largest_contour=True,
    )
    if bbox is None:
        return None, None, None

    img_h, img_w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    width_ratio = max(0, x2 - x1) / float(max(1, img_w))
    height_ratio = max(0, y2 - y1) / float(max(1, img_h))
    min_width_ratio = float(config.large_panel_min_width_ratio)
    min_height_ratio = float(config.large_panel_min_height_ratio)
    if (
        width_ratio < min_width_ratio
        or height_ratio < min_height_ratio
    ):
        logger.info(
            "[boundary] source=%s large_panel_raw_boundary=no "
            "reason=small_occupancy "
            "width_ratio=%.3f(min=%.3f) height_ratio=%.3f(min=%.3f)",
            source_name or "-",
            width_ratio,
            min_width_ratio,
            height_ratio,
            min_height_ratio,
        )
        return bbox, polygon, False

    logger.info(
        "[boundary] source=%s large_panel_raw_boundary=yes "
        "width_ratio=%.3f(min=%.3f) height_ratio=%.3f(min=%.3f)",
        source_name or "-",
        width_ratio,
        min_width_ratio,
        height_ratio,
        min_height_ratio,
    )
    return bbox, polygon, True


def _can_recover_raw_boundary(
    config: PreprocessConfig,
    polygon: Optional[np.ndarray],
    bbox: Optional[Tuple[int, int, int, int]],
) -> bool:
    """Occupancy is not edge quality; only reuse a validated quadrilateral."""
    return bool(
        config.recover_failed_raw_boundary
        and config.enable_panel_polygon
        and not _use_robust_panel_boundary(config)
        and bbox is not None
        and bbox[2] > bbox[0] and bbox[3] > bbox[1]
        and polygon is not None
        and polygon.shape == (4, 2)
        and np.isfinite(polygon).all()
        and cv2.isContourConvex(polygon.astype(np.float32))
    )


def detect_panel_geometry(
    image: np.ndarray,
    config: PreprocessConfig,
    *,
    processed_image: Optional[np.ndarray] = None,
    source_name: str = "",
) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]:
    """Detect raw large-panel geometry, with the same single-image fallback as preprocessing."""
    recovery_polygon = None
    if config.large_panel_raw_boundary_enabled:
        bbox, polygon, large_occupancy = _detect_large_panel_raw_boundary(
            image, config, source_name=source_name,
        )
        if large_occupancy and bbox is not None and (
            polygon is not None or not config.enable_panel_polygon
        ):
            return bbox, polygon
        if large_occupancy is False:
            recovery_polygon = polygon
    bbox, polygon = detect_panel_polygon(
        processed_image if processed_image is not None else image, config,
    )
    polygon = _refine_raw_polygon(image, polygon, config, source_name=source_name)
    if polygon is None and _can_recover_raw_boundary(config, recovery_polygon, bbox):
        polygon = recovery_polygon.copy()
        logger.info("[boundary] raw recovery source=%s reason=legacy_polygon_failed", source_name or "-")
    return bbox, polygon


def _polyfit_polygon(
    binary_mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    tile_size: int,
    stabilize_near_vertical_edges: bool = False,
    side_endpoint_trim_ratio: float = EDGE_ENDPOINT_TRIM_RATIO,
    isolate_largest_contour: bool = False,
    max_edge_residual_p95_ratio: float = MAX_EDGE_RESIDUAL_P95_RATIO,
) -> Optional[np.ndarray]:
    """Fit four panel edges, optionally excluding disconnected foreground."""
    H, W = binary_mask.shape[:2]
    xmin, ymin, xmax, ymax = bbox
    if isolate_largest_contour:
        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            return None
        panel_contour = max(contours, key=cv2.contourArea)
        panel_mask = np.zeros_like(binary_mask)
        cv2.drawContours(panel_mask, [panel_contour], -1, 255, cv2.FILLED)
        binary_mask = cv2.bitwise_and(binary_mask, panel_mask)

        # AAPI 大面板的 bbox 可能包含外部亮點；只使用面板輪廓範圍。
        x, y, w, h = cv2.boundingRect(panel_contour)
        xmin, ymin = max(xmin, x), max(ymin, y)
        xmax, ymax = min(xmax, x + w), min(ymax, y + h)
    if xmax - xmin < 2 * EDGE_MARGIN or ymax - ymin < 2 * EDGE_MARGIN:
        return None

    tops, bots, lefts, rights = [], [], [], []
    for x in range(xmin + EDGE_MARGIN, xmax - EDGE_MARGIN, SAMPLE_STEP):
        if 0 <= x < W:
            ys = np.where(binary_mask[:, x] > 0)[0]
            if len(ys):
                tops.append((x, int(ys[0])))
                bots.append((x, int(ys[-1])))
    for y in range(ymin + EDGE_MARGIN, ymax - EDGE_MARGIN, SAMPLE_STEP):
        if 0 <= y < H:
            xs = np.where(binary_mask[y, :] > 0)[0]
            if len(xs):
                lefts.append((int(xs[0]), y))
                rights.append((int(xs[-1]), y))

    if min(len(tops), len(bots), len(lefts), len(rights)) < MIN_SAMPLES_PER_EDGE:
        return None

    def _trim_edge_endpoints(pts, trim_ratio=EDGE_ENDPOINT_TRIM_RATIO):
        # bbox 角落會混入相鄰斜邊；只用每邊中央區段評估直線品質。
        trim = int(round(len(pts) * trim_ratio))
        if trim <= 0 or len(pts) - 2 * trim < MIN_SAMPLES_PER_EDGE:
            return pts
        return pts[trim:-trim]

    def _trim_side_points(pts):
        if not stabilize_near_vertical_edges:
            return pts
        trim = min(max(64, int(tile_size) // 4), max(0, (ymax - ymin) // 4))
        trimmed = [p for p in pts if ymin + trim <= p[1] <= ymax - trim]
        return trimmed if len(trimmed) >= MIN_SAMPLES_PER_EDGE else pts

    def fit(pts, horizontal):
        arr = np.array(pts, dtype=float)
        ind, dep = (arr[:, 0], arr[:, 1]) if horizontal else (arr[:, 1], arr[:, 0])
        if stabilize_near_vertical_edges and not horizontal:
            q10, q90 = np.percentile(dep, [10, 90])
            if q90 - q10 <= SIDE_EDGE_STABILIZE_SPAN_PX:
                # Keep a coherent camera tilt. Flattening every narrow x-span
                # hides a genuine slanted edge on otherwise clean small panels.
                slope, intercept = np.polyfit(ind, dep, 1)
                residual_p95 = float(np.percentile(np.abs(dep - (slope * ind + intercept)), 95))
                drift = abs(float(slope)) * float(np.ptp(ind))
                if drift <= 2.0 or residual_p95 > max(1.0, (q90 - q10) * 0.25):
                    return 0.0, float(np.median(dep))
        try:
            a, b = np.polyfit(ind, dep, 1)
        except (np.linalg.LinAlgError, ValueError):
            return None
        residuals = dep - (a * ind + b)
        sigma = float(residuals.std())
        if sigma > 0:
            keep = np.abs(residuals) < OUTLIER_SIGMA * sigma
            if keep.sum() >= 3:
                try:
                    a, b = np.polyfit(ind[keep], dep[keep], 1)
                except (np.linalg.LinAlgError, ValueError):
                    pass
        residuals = np.abs(dep - (a * ind + b))
        residual_p95 = float(np.percentile(residuals, 95))
        residual_limit = max(
            MIN_EDGE_RESIDUAL_P95_PX,
            float(tile_size) * float(max_edge_residual_p95_ratio),
        )
        residual_reject_limit = (
            residual_limit + EDGE_RESIDUAL_COMPARISON_EPSILON_PX
        )
        if residual_p95 > residual_reject_limit:
            logger.warning(
                "[boundary] reject non-linear %s edge: residual_p95=%.1fpx > %.1fpx (%d samples)",
                "horizontal" if horizontal else "vertical",
                residual_p95,
                residual_reject_limit,
                len(arr),
            )
            return None
        return float(a), float(b)

    top_points = _trim_edge_endpoints(tops)
    bottom_points = _trim_edge_endpoints(bots)
    side_lefts = _trim_side_points(
        _trim_edge_endpoints(lefts, side_endpoint_trim_ratio)
    )
    side_rights = _trim_side_points(
        _trim_edge_endpoints(rights, side_endpoint_trim_ratio)
    )
    top_l, bot_l = fit(top_points, True), fit(bottom_points, True)
    left_l, right_l = fit(side_lefts, False), fit(side_rights, False)
    if None in (top_l, bot_l, left_l, right_l):
        return None

    def intersect(h, v):
        a_h, b_h = h; a_v, b_v = v
        denom = 1.0 - a_h * a_v
        if abs(denom) < 1e-9:
            return None
        y = (a_h * b_v + b_h) / denom
        x = a_v * y + b_v
        return (x, y)

    TL, TR, BR, BL = intersect(top_l, left_l), intersect(top_l, right_l), intersect(bot_l, right_l), intersect(bot_l, left_l)
    if None in (TL, TR, BR, BL):
        return None

    polygon = np.array([TL, TR, BR, BL], dtype=np.float32)

    tol = 50
    if (polygon[:, 0].min() < -tol or polygon[:, 0].max() > W + tol or
            polygon[:, 1].min() < -tol or polygon[:, 1].max() > H + tol):
        return None

    min_edge_len = tile_size * MIN_EDGE_LEN_RATIO
    for i in range(4):
        if float(np.linalg.norm(polygon[(i + 1) % 4] - polygon[i])) < min_edge_len:
            return None

    bbox_area = float((xmax - xmin) * (ymax - ymin))
    poly_area = float(cv2.contourArea(polygon))
    if bbox_area <= 0 or poly_area < bbox_area * MIN_POLYGON_AREA_RATIO:
        return None

    return polygon


def classify_anchor_zone(
    anchor_xy: Tuple[float, float],
    polygon: Optional[np.ndarray],
    edge_distance_px: float,
) -> Tuple[str, float]:
    """依 anchor 到 panel polygon 的 signed distance 分 INNER / EDGE。"""
    if polygon is None:
        return "inner", float("inf")

    signed_distance = float(cv2.pointPolygonTest(
        np.asarray(polygon, dtype=np.float32),
        (float(anchor_xy[0]), float(anchor_xy[1])),
        True,
    ))
    zone = "edge" if signed_distance <= float(edge_distance_px) else "inner"
    return zone, signed_distance


def build_tile_polygon_mask(
    tile_rect: Tuple[int, int, int, int],
    polygon: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Return a 0/255 uint8 polygon mask when a tile crosses outside the panel."""
    if polygon is None:
        return None
    x1, y1, x2, y2 = tile_rect
    tile_w = x2 - x1
    tile_h = y2 - y1
    if tile_w <= 0 or tile_h <= 0:
        return None
    mask = np.zeros((tile_h, tile_w), np.uint8)
    shifted = np.asarray(polygon, dtype=np.float32).copy()
    shifted[:, 0] -= x1
    shifted[:, 1] -= y1
    cv2.fillPoly(mask, [shifted.astype(np.int32)], 255)
    coverage = float((mask > 0).sum()) / (tile_w * tile_h)
    return mask if coverage < 1.0 - 1e-6 else None


def classify_tile_zone(
    tile_rect: Tuple[int, int, int, int],
    polygon: Optional[np.ndarray],
    config: PreprocessConfig,
) -> Tuple[str, float, float, Optional[np.ndarray]]:
    """依中心及完整 tile 與邊界的距離決定 zone，並計算 coverage / mask。

    Returns: (zone, coverage, center_dist_to_edge, mask)
        - zone: "inner" | "edge" | "outside"
        - mask: tile 內 polygon 的 binary mask（uint8 0/255），fully inside 時 None
        - polygon=None → fallback ("inner", 1.0, inf, None)
    """
    x1, y1, x2, y2 = tile_rect
    tile_w = x2 - x1
    tile_h = y2 - y1

    if polygon is None:
        return "inner", 1.0, float("inf"), None

    # tile 內生成 polygon mask
    mask = np.zeros((tile_h, tile_w), np.uint8)
    shifted = polygon.copy()
    shifted[:, 0] -= x1
    shifted[:, 1] -= y1
    cv2.fillPoly(mask, [shifted.astype(np.int32)], 255)
    coverage = float((mask > 0).sum()) / (tile_w * tile_h)

    if coverage < config.coverage_min:
        return "outside", coverage, 0.0, mask

    # 訓練圖沒有缺陷點，以 tile 中心作為與推論缺陷中心等價的 anchor。
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    # bbox grid 會受 otsu_offset 向產品內縮，既有中心規則需補回這段偵測偏移；
    # 完整切片的跨邊與擬合容差另於下方檢查。AOI 缺陷中心不經 bbox grid。
    grid_edge_distance = config.tile_size / 2.0 + max(
        0.0, float(getattr(config, "otsu_offset", 0)),
    )
    zone, signed_center_dist = classify_anchor_zone(
        (cx, cy), polygon, grid_edge_distance,
    )
    if zone == "inner":
        # A square's corner can cross a slanted edge even when its centre is
        # more than half a tile from the polygon. Classify before inward shift
        # and zone-specific preprocessing so such samples never train INNER.
        fit_ratio = MAX_EDGE_RESIDUAL_P95_RATIO
        if config.large_panel_raw_boundary_enabled:
            fit_ratio = max(fit_ratio, config.raw_boundary_max_edge_residual_p95_ratio)
        edge_clearance = max(0.0, float(config.otsu_offset)) + max(
            MIN_EDGE_RESIDUAL_P95_PX, float(config.tile_size) * fit_ratio,
        )
        corners = ((x1, y1), (x2 - 1, y1), (x2 - 1, y2 - 1), (x1, y2 - 1))
        corner_distance = min(
            cv2.pointPolygonTest(
                np.asarray(polygon, dtype=np.float32), (float(x), float(y)), True,
            )
            for x, y in corners
        )
        if coverage < 1.0 or corner_distance <= edge_clearance:
            zone = "edge"
    center_dist = abs(signed_center_dist)
    output_mask = mask if coverage < 1.0 - 1e-6 else None
    return zone, coverage, center_dist, output_mask


def classify_aoi_tile_zone(
    anchor_xy: Tuple[float, float],
    initial_tile_rect: Tuple[int, int, int, int],
    final_tile_rect: Tuple[int, int, int, int],
    panel_polygon: Optional[np.ndarray],
    config: PreprocessConfig,
    *,
    fallback_polygon: Optional[np.ndarray] = None,
) -> Tuple[str, Optional[np.ndarray]]:
    """Classify an AOI crop into ``inner`` or ``edge`` using training's zone rules.

    When a detected ``panel_polygon`` is present, apply ``classify_tile_zone()``
    (including station ``fit_ratio``, ``otsu_offset``, and four-corner clearance)
    to both the pre-shift centered crop and the final crop so inference matches
    training's INNER/EDGE split. When ``panel_polygon`` is ``None``, fall back to
    half-tile anchor distance against ``fallback_polygon`` while still computing
    the tile polygon mask via ``classify_tile_zone()``.
    """
    polygon = panel_polygon if panel_polygon is not None else fallback_polygon
    if polygon is not None:
        polygon = np.asarray(polygon, dtype=np.float32)

    final_zone, _, _, mask = classify_tile_zone(final_tile_rect, polygon, config)
    if polygon is None:
        return "inner", mask

    half = config.tile_size // 2
    anchor_zone, _ = classify_anchor_zone(anchor_xy, polygon, half)
    if panel_polygon is None:
        return anchor_zone, mask

    if initial_tile_rect == final_tile_rect:
        initial_zone = final_zone
    else:
        initial_zone, _, _, _ = classify_tile_zone(initial_tile_rect, polygon, config)

    zone = (
        "inner"
        if (anchor_zone == "inner" and initial_zone == "inner" and final_zone == "inner")
        else "edge"
    )
    return zone, mask


def _clamp_tile_origin(tx: int, ty: int, img_w: int, img_h: int,
                       tile_size: int) -> Tuple[int, int]:
    """Clamp a tile origin so the tile stays inside the image when possible."""
    max_x = max(0, img_w - tile_size)
    max_y = max(0, img_h - tile_size)
    return max(0, min(int(tx), max_x)), max(0, min(int(ty), max_y))


def _clamp_tile_origin_keep_anchor(
    tx: int,
    ty: int,
    anchor_xy: Tuple[int, int],
    img_w: int,
    img_h: int,
    tile_size: int,
    anchor_margin_px: int = 0,
) -> Tuple[int, int]:
    """Keep the anchor's image-clipped neighbourhood inside the crop."""
    tx, ty = _clamp_tile_origin(tx, ty, img_w, img_h, tile_size)
    lo_x, hi_x, lo_y, hi_y = _aoi_tile_origin_bounds(
        anchor_xy, img_w, img_h, tile_size, anchor_margin_px,
    )
    return max(lo_x, min(tx, hi_x)), max(lo_y, min(ty, hi_y))


def _aoi_tile_origin_bounds(
    anchor_xy: Tuple[int, int], img_w: int, img_h: int, tile_size: int, margin: int,
) -> Tuple[int, int, int, int]:
    """Origins that retain a square AOI neighbourhood, clipped only at the image."""
    margin = max(0, min(int(margin), (tile_size - 1) // 2))
    ax = max(0, min(int(anchor_xy[0]), img_w - 1))
    ay = max(0, min(int(anchor_xy[1]), img_h - 1))
    width, height = min(tile_size, img_w), min(tile_size, img_h)
    return (
        max(0, min(img_w - 1, ax + margin) - width + 1),
        min(img_w - width, max(0, ax - margin)),
        max(0, min(img_h - 1, ay + margin) - height + 1),
        min(img_h - height, max(0, ay - margin)),
    )


def _tile_polygon_coverage(
    tile_rect: Tuple[int, int, int, int],
    polygon: Optional[np.ndarray],
) -> float:
    """Return polygon coverage ratio inside a tile rectangle."""
    if polygon is None:
        return 1.0
    x1, y1, x2, y2 = tile_rect
    tile_w = max(0, x2 - x1)
    tile_h = max(0, y2 - y1)
    if tile_w <= 0 or tile_h <= 0:
        return 0.0
    mask = np.zeros((tile_h, tile_w), np.uint8)
    shifted = np.asarray(polygon, dtype=np.float32).copy()
    shifted[:, 0] -= x1
    shifted[:, 1] -= y1
    cv2.fillPoly(mask, [shifted.astype(np.int32)], 255)
    return float(np.count_nonzero(mask)) / float(tile_w * tile_h)


def _tile_corner_signed_distances(
    tx: int,
    ty: int,
    tile_size: int,
    polygon: np.ndarray,
) -> List[float]:
    poly = np.asarray(polygon, dtype=np.float32)
    # Use inclusive pixel corners. A tile ending on the polygon boundary is valid.
    x2 = tx + tile_size - 1
    y2 = ty + tile_size - 1
    corners = ((tx, ty), (x2, ty), (x2, y2), (tx, y2))
    return [
        float(cv2.pointPolygonTest(poly, (float(x), float(y)), True))
        for x, y in corners
    ]


def _resolve_aoi_inward_polygon_tile(
    anchor_xy: Tuple[int, int], polygon: np.ndarray, image_shape: Tuple[int, int],
    tile_size: int, original: Tuple[int, int], target_coverage: float,
    shift_axes: str, anchor_margin_px: int,
) -> Tuple[int, int, float, bool]:
    """Find the nearest integer origin in a convex panel's feasible region.

    Containing the AOI neighbourhood bounds the search to at most tile_size**2
    origins. Each polygon edge defines a half-plane for the entire crop, so all
    candidates can be checked without rasterizing a mask for every origin.
    """
    img_h, img_w = image_shape[:2]
    width, height = min(tile_size, img_w), min(tile_size, img_h)
    lo_x, hi_x, lo_y, hi_y = _aoi_tile_origin_bounds(
        anchor_xy, img_w, img_h, tile_size, anchor_margin_px,
    )
    xs = np.arange(lo_x, hi_x + 1)[None, :]
    ys = np.arange(lo_y, hi_y + 1)[:, None]
    distance_sq = (xs - original[0]) ** 2 + (ys - original[1]) ** 2
    clearance = np.full(distance_sq.shape, np.inf)
    poly = np.asarray(polygon, dtype=np.float64)
    winding = 1.0 if cv2.contourArea(polygon, oriented=True) > 0 else -1.0
    crossed_axes = set()
    for start, end in zip(poly, np.roll(poly, -1, axis=0)):
        edge = end - start
        normal = winding * np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        # The least favourable of the four inclusive pixel corners.
        corner_offset = min(0.0, normal[0] * (width - 1)) + min(0.0, normal[1] * (height - 1))
        if np.dot(normal, np.asarray(original) - start) + corner_offset < -0.5:
            crossed_axes.add("x" if abs(normal[0]) > abs(normal[1]) else "y")
        clearance = np.minimum(
            clearance,
            normal[0] * (xs - start[0]) + normal[1] * (ys - start[1]) + corner_offset,
        )

    def score(x, y):
        coverage = _tile_polygon_coverage((x, y, x + width, y + height), polygon)
        corners = ((x, y), (x + width - 1, y),
                   (x + width - 1, y + height - 1), (x, y + height - 1))
        min_distance = min(cv2.pointPolygonTest(polygon, p, True) for p in corners)
        return coverage, min_distance

    fits = clearance >= -0.5
    axes_to_try = [shift_axes] if shift_axes == "xy" else [shift_axes, "xy"]
    for axes in axes_to_try:
        candidates = fits.copy()
        if axes == "x":
            candidates &= ys == original[1]
        elif axes == "y":
            candidates &= xs == original[0]
        # Rasterization and distances at polygon vertices can reject a candidate
        # within the half-pixel tolerance. Check the next nearest in that case.
        while np.any(candidates):
            index = int(np.argmin(np.where(candidates, distance_sq, np.inf)))
            row, col = np.unravel_index(index, candidates.shape)
            x, y = int(xs[0, col]), int(ys[row, 0])
            coverage, min_distance = score(x, y)
            if coverage >= target_coverage and min_distance >= -0.5:
                return x, y, coverage, (x, y) != original
            candidates[row, col] = False
            fits[row, col] = False

    # A real edge defect can be closer to the panel edge than the safety margin.
    # Keep its neighbourhood and minimize the worst boundary protrusion, then
    # movement. The caller's existing polygon mask handles the remaining outside.
    # A sloping top/bottom edge must not cause a large sideways move merely to
    # gain a few pixels of coverage when the protected margin cannot fit inside.
    # Correct the axes of the crossed panel edges, including a missed corner.
    fallback_axes = crossed_axes or set(shift_axes)
    allowed = np.ones(clearance.shape, dtype=bool)
    if "x" not in fallback_axes:
        allowed &= xs == np.clip(original[0], lo_x, hi_x)
    if "y" not in fallback_axes:
        allowed &= ys == np.clip(original[1], lo_y, hi_y)
    best_clearance = np.max(np.where(allowed, clearance, -np.inf))
    candidates = allowed & np.isclose(clearance, best_clearance, rtol=0.0, atol=1e-6)
    index = int(np.argmin(np.where(candidates, distance_sq, np.inf)))
    row, col = np.unravel_index(index, candidates.shape)
    x, y = int(xs[0, col]), int(ys[row, 0])
    coverage, _ = score(x, y)
    logger.debug(
        "[inward-roi] retained AOI neighbourhood anchor=%s margin=%s origin=%s coverage=%.4f",
        anchor_xy, anchor_margin_px, (x, y), coverage,
    )
    return x, y, coverage, (x, y) != original


def resolve_inward_polygon_tile(
    anchor_xy: Tuple[int, int],
    polygon: Optional[np.ndarray],
    image_shape: Tuple[int, int],
    tile_size: int,
    initial_origin: Optional[Tuple[int, int]] = None,
    target_coverage: float = 0.999,
    keep_anchor_inside: bool = False,
    shift_axes: str = "xy",
    anchor_margin_px: int = 32,
) -> Tuple[int, int, float, bool]:
    """Resolve a tile origin that stays inside the product polygon when possible.

    ``anchor_xy`` is the AOI point or the synthetic edge-sampling center. The
    returned tile is first clamped to the image. With ``keep_anchor_inside``,
    convex panels use the nearest feasible integer origin while retaining
    ``anchor_margin_px`` image pixels around the AOI (default 32). If no full
    tile fits, preserve this neighbourhood and minimize boundary protrusion.
    Other samples retain the iterative polygon-centroid correction.

    ``shift_axes`` can be "xy", "x", or "y". AOI single-edge samples use this
    to avoid correcting the unrelated axis when only one panel edge is close.
    If a single-axis attempt cannot fit the polygon, retry both axes: the raw
    bounding box used for the axis hint may include foreground outside the panel.

    Returns: ``(tx, ty, coverage, shifted)``.
    """
    allowed_axes = set(shift_axes or "xy")
    if not allowed_axes or allowed_axes - {"x", "y"}:
        raise ValueError("shift_axes must be one of 'xy', 'x', or 'y'")
    allow_x = "x" in allowed_axes
    allow_y = "y" in allowed_axes

    img_h, img_w = image_shape[:2]
    half = tile_size // 2
    if initial_origin is None:
        tx = int(anchor_xy[0]) - half
        ty = int(anchor_xy[1]) - half
    else:
        tx, ty = int(initial_origin[0]), int(initial_origin[1])
    tx, ty = _clamp_tile_origin(tx, ty, img_w, img_h, tile_size)
    original = (tx, ty)
    if keep_anchor_inside:
        tx, ty = _clamp_tile_origin_keep_anchor(
            tx, ty, anchor_xy, img_w, img_h, tile_size, anchor_margin_px,
        )

    if polygon is None or len(polygon) < 3:
        return tx, ty, 1.0, (tx, ty) != original

    poly = np.asarray(polygon, dtype=np.float32)
    centroid = poly.mean(axis=0)

    def _score(origin: Tuple[int, int]) -> Tuple[float, float]:
        ox, oy = origin
        cov = _tile_polygon_coverage((ox, oy, ox + tile_size, oy + tile_size), poly)
        min_dist = min(_tile_corner_signed_distances(ox, oy, tile_size, poly))
        return cov, min_dist

    best = (tx, ty)
    best_cov, best_dist = _score(best)
    if best_cov >= target_coverage and best_dist >= -0.5:
        return tx, ty, best_cov, best != original

    if keep_anchor_inside and cv2.isContourConvex(poly):
        return _resolve_aoi_inward_polygon_tile(
            anchor_xy, poly, image_shape, tile_size, original,
            target_coverage, "".join(sorted(allowed_axes)), anchor_margin_px,
        )

    for _ in range(64):
        distances = _tile_corner_signed_distances(tx, ty, tile_size, poly)
        min_dist = min(distances)
        if min_dist >= -0.5:
            cov = _tile_polygon_coverage((tx, ty, tx + tile_size, ty + tile_size), poly)
            if cov >= target_coverage:
                return tx, ty, cov, (tx, ty) != original

        x2 = tx + tile_size - 1
        y2 = ty + tile_size - 1
        corners = np.array(((tx, ty), (x2, ty), (x2, y2), (tx, y2)), dtype=np.float32)
        bad = [corners[i] for i, dist in enumerate(distances) if dist < 0.5]
        if not bad:
            bad = [corners[int(np.argmin(distances))]]
        direction = np.zeros(2, dtype=np.float32)
        for corner in bad:
            direction += centroid - corner
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-6:
            break

        step = max(1.0, min(float(tile_size), 1.0 - min_dist))
        delta = direction / norm * step
        dx = int(round(float(delta[0])))
        dy = int(round(float(delta[1])))
        if dx == 0 and abs(delta[0]) > 1e-6:
            dx = 1 if delta[0] > 0 else -1
        if dy == 0 and abs(delta[1]) > 1e-6:
            dy = 1 if delta[1] > 0 else -1
        if not allow_x:
            dx = 0
        if not allow_y:
            dy = 0
        if dx == 0 and dy == 0:
            break

        if keep_anchor_inside:
            ntx, nty = _clamp_tile_origin_keep_anchor(
                tx + dx, ty + dy, anchor_xy, img_w, img_h, tile_size, anchor_margin_px,
            )
        else:
            ntx, nty = _clamp_tile_origin(tx + dx, ty + dy, img_w, img_h, tile_size)
        if (ntx, nty) == (tx, ty):
            break
        tx, ty = ntx, nty

        cov, dist = _score((tx, ty))
        if (cov, dist) > (best_cov, best_dist):
            best = (tx, ty)
            best_cov, best_dist = cov, dist

    if (not allow_x or not allow_y) and (
        best_cov < target_coverage or best_dist < -0.5
    ):
        fallback_x, fallback_y, fallback_cov, _ = resolve_inward_polygon_tile(
            anchor_xy=anchor_xy,
            polygon=poly,
            image_shape=image_shape,
            tile_size=tile_size,
            initial_origin=original,
            target_coverage=target_coverage,
            keep_anchor_inside=keep_anchor_inside,
            shift_axes="xy",
            anchor_margin_px=anchor_margin_px,
        )
        fallback_dist = min(_tile_corner_signed_distances(
            fallback_x, fallback_y, tile_size, poly,
        ))
        if (fallback_cov, fallback_dist) > (best_cov, best_dist):
            logger.info(
                "[inward-roi] axes=%s->xy anchor=%s origin=%s->%s "
                "coverage=%.4f->%.4f",
                shift_axes, anchor_xy, best, (fallback_x, fallback_y),
                best_cov, fallback_cov,
            )
            best = (fallback_x, fallback_y)
            best_cov = fallback_cov

    return best[0], best[1], best_cov, best != original


def _strict_tile_outside_count(
    tx: int,
    ty: int,
    width: int,
    height: int,
    polygon: np.ndarray,
) -> Tuple[bool, int, float]:
    """Check whether an axis-aligned integer crop stays strictly inside polygon.

    Requires both zero outside pixels under ``build_tile_polygon_mask`` and all
    four inclusive corner pixel centres on or inside ``polygon`` (min_dist >= 0).
    """
    mask = build_tile_polygon_mask((tx, ty, tx + width, ty + height), polygon)
    outside_px = 0 if mask is None else int(np.count_nonzero(mask == 0))
    corners = (
        (tx, ty),
        (tx + width - 1, ty),
        (tx + width - 1, ty + height - 1),
        (tx, ty + height - 1),
    )
    min_dist = min(
        float(cv2.pointPolygonTest(polygon, (float(cx), float(cy)), True))
        for cx, cy in corners
    )
    return (outside_px == 0 and min_dist >= 0.0), outside_px, min_dist


def resolve_strict_aoi_inward_tile(
    anchor_xy: Tuple[int, int],
    polygon: Optional[np.ndarray],
    image_shape: Tuple[int, int],
    tile_size: int,
    *,
    initial_origin: Optional[Tuple[int, int]] = None,
    shift_axes: str = "xy",
    roi_polygon: Optional[np.ndarray] = None,
    anchor_margin_px: int = 32,
) -> Dict[str, Any]:
    """Pick the nearest axis-aligned integer crop with zero outside-panel pixels.

    Never resamples image pixels. When a tilted edge prevents covering both the
    entire in-panel AOI judgment ROI and zero outside pixels simultaneously,
    gracefully relaxes coverage in priority order:
      1. 0 outside pixels + full in-panel ROI (when ``roi_polygon`` is given)
      2. 0 outside pixels + ``anchor_margin_px`` defect neighbourhood
      3. 0 outside pixels + AOI anchor pixel itself
      4. Fallback minimum-protrusion crop flagged ``insufficient_coverage=True``
         so callers keep the tile as NG for manual review.
    """
    allowed_axes = set(shift_axes or "xy")
    if not allowed_axes or allowed_axes - {"x", "y"}:
        raise ValueError("shift_axes must be one of 'xy', 'x', or 'y'")
    axes_key = "".join(sorted(allowed_axes))

    img_h, img_w = image_shape[:2]
    width, height = min(tile_size, img_w), min(tile_size, img_h)
    ax, ay = int(anchor_xy[0]), int(anchor_xy[1])
    if initial_origin is None:
        raw_x, raw_y = ax - tile_size // 2, ay - tile_size // 2
    else:
        raw_x, raw_y = int(initial_origin[0]), int(initial_origin[1])
    orig_x, orig_y = _clamp_tile_origin(raw_x, raw_y, img_w, img_h, tile_size)

    if polygon is None or len(polygon) < 3 or width <= 0 or height <= 0:
        return {
            "x": orig_x, "y": orig_y, "shifted": False, "outside_px": 0,
            "roi_valid_px": 0, "roi_clipped_px": 0,
            "status": "in_panel", "insufficient_coverage": False,
        }

    poly = np.asarray(polygon, dtype=np.float32)

    valid_roi = None
    rx1 = ry1 = rx2 = ry2 = 0
    roi_valid_px = 0
    roi_need_bounds = None
    if roi_polygon is not None:
        roi_pts = np.asarray(roi_polygon, dtype=np.float32).reshape(-1, 2)
        if len(roi_pts) >= 3 and np.isfinite(roi_pts).all():
            rx1 = max(0, int(np.floor(float(roi_pts[:, 0].min()))))
            ry1 = max(0, int(np.floor(float(roi_pts[:, 1].min()))))
            rx2 = min(img_w, int(np.ceil(float(roi_pts[:, 0].max()))) + 1)
            ry2 = min(img_h, int(np.ceil(float(roi_pts[:, 1].max()))) + 1)
            if rx2 > rx1 and ry2 > ry1:
                roi_m = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
                contour = np.rint(roi_pts - [rx1, ry1]).astype(np.int32)
                cv2.fillConvexPoly(roi_m, cv2.convexHull(contour), 1)
                panel_m = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
                cv2.fillPoly(panel_m, [(poly - [rx1, ry1]).astype(np.int32)], 1)
                valid_roi = (roi_m > 0) & (panel_m > 0)
                roi_valid_px = int(np.count_nonzero(valid_roi))
                if roi_valid_px > 0:
                    vy, vx = np.nonzero(valid_roi)
                    need_x1 = min(rx1 + int(vx.min()), ax)
                    need_x2 = max(rx1 + int(vx.max()), ax)
                    need_y1 = min(ry1 + int(vy.min()), ay)
                    need_y2 = max(ry1 + int(vy.max()), ay)
                    roi_need_bounds = (
                        max(0, need_x2 - width + 1),
                        min(img_w - width, need_x1),
                        max(0, need_y2 - height + 1),
                        min(img_h - height, need_y1),
                    )

    def _roi_clipped(tx: int, ty: int) -> int:
        if valid_roi is None or roi_valid_px == 0:
            return 0
        ox1 = max(0, tx - rx1)
        oy1 = max(0, ty - ry1)
        ox2 = min(rx2 - rx1, tx + width - rx1)
        oy2 = min(ry2 - ry1, ty + height - ry1)
        covered = int(np.count_nonzero(valid_roi[oy1:oy2, ox1:ox2])) if (ox2 > ox1 and oy2 > oy1) else 0
        return roi_valid_px - covered

    def _make_result(tx: int, ty: int, status: str, outside_px: int, insufficient: bool = False) -> Dict[str, Any]:
        return {
            "x": int(tx),
            "y": int(ty),
            "shifted": (int(tx), int(ty)) != (orig_x, orig_y),
            "outside_px": int(outside_px),
            "roi_valid_px": int(roi_valid_px),
            "roi_clipped_px": int(_roi_clipped(tx, ty)),
            "status": status,
            "insufficient_coverage": bool(insufficient),
        }

    orig_ok, orig_out, _ = _strict_tile_outside_count(orig_x, orig_y, width, height, poly)
    anchor_in_orig = orig_x <= ax < orig_x + width and orig_y <= ay < orig_y + height
    if orig_ok and anchor_in_orig and _roi_clipped(orig_x, orig_y) == 0:
        return _make_result(orig_x, orig_y, "in_panel", 0)

    if cv2.isContourConvex(poly):
        all_lo_x, all_hi_x, all_lo_y, all_hi_y = _aoi_tile_origin_bounds(
            (ax, ay), img_w, img_h, tile_size, 0,
        )
        if all_lo_x <= all_hi_x and all_lo_y <= all_hi_y:
            xs = np.arange(all_lo_x, all_hi_x + 1)[None, :]
            ys = np.arange(all_lo_y, all_hi_y + 1)[:, None]
            distance_sq = (xs - orig_x) ** 2 + (ys - orig_y) ** 2
            clearance = np.full(distance_sq.shape, np.inf, dtype=np.float64)
            poly64 = np.asarray(poly, dtype=np.float64)
            winding = 1.0 if cv2.contourArea(poly, oriented=True) > 0 else -1.0
            for start, end in zip(poly64, np.roll(poly64, -1, axis=0)):
                edge = end - start
                edge_len = float(np.linalg.norm(edge))
                if edge_len <= 1e-12:
                    continue
                normal = winding * np.array([-edge[1], edge[0]]) / edge_len
                corner_offset = min(0.0, normal[0] * (width - 1)) + min(0.0, normal[1] * (height - 1))
                clearance = np.minimum(
                    clearance,
                    normal[0] * (xs - start[0]) + normal[1] * (ys - start[1]) + corner_offset,
                )
            fits = clearance >= -1e-6
            axes_to_try = [axes_key] if axes_key == "xy" else [axes_key, "xy"]

            def _search_bounds(bx1: int, bx2: int, by1: int, by2: int) -> Optional[Tuple[int, int]]:
                sx1, sx2 = max(all_lo_x, bx1), min(all_hi_x, bx2)
                sy1, sy2 = max(all_lo_y, by1), min(all_hi_y, by2)
                if sx1 > sx2 or sy1 > sy2:
                    return None
                c_slice = slice(sx1 - all_lo_x, sx2 - all_lo_x + 1)
                r_slice = slice(sy1 - all_lo_y, sy2 - all_lo_y + 1)
                sub_fits = fits[r_slice, c_slice]
                if not np.any(sub_fits):
                    return None
                sub_dist = distance_sq[r_slice, c_slice]
                for axes in axes_to_try:
                    candidates = sub_fits.copy()
                    if axes == "x":
                        if not (sy1 <= orig_y <= sy2):
                            continue
                        row_keep = np.zeros(candidates.shape[0], dtype=bool)
                        row_keep[orig_y - sy1] = True
                        candidates &= row_keep[:, None]
                    elif axes == "y":
                        if not (sx1 <= orig_x <= sx2):
                            continue
                        col_keep = np.zeros(candidates.shape[1], dtype=bool)
                        col_keep[orig_x - sx1] = True
                        candidates &= col_keep[None, :]
                    while np.any(candidates):
                        index = int(np.argmin(np.where(candidates, sub_dist, np.inf)))
                        r_idx, c_idx = np.unravel_index(index, candidates.shape)
                        cx, cy = sx1 + int(c_idx), sy1 + int(r_idx)
                        ok, _out_px, _md = _strict_tile_outside_count(cx, cy, width, height, poly)
                        if ok:
                            return cx, cy
                        candidates[r_idx, c_idx] = False
                        fits[cy - all_lo_y, cx - all_lo_x] = False
                return None

            # Tier 1: 0 outside pixels + full in-panel ROI (when ROI is active).
            if roi_need_bounds is not None:
                found = _search_bounds(*roi_need_bounds)
                if found is not None:
                    return _make_result(found[0], found[1], "shifted_full_roi", 0)

            # Tier 2a: 0 outside pixels + defect safety margin.
            if anchor_margin_px > 0:
                m_bounds = _aoi_tile_origin_bounds((ax, ay), img_w, img_h, tile_size, anchor_margin_px)
                found = _search_bounds(*m_bounds)
                if found is not None:
                    status = "shifted_anchor_margin" if roi_need_bounds is not None else "shifted_in_panel"
                    return _make_result(found[0], found[1], status, 0)

            # Tier 2b: 0 outside pixels + AOI anchor pixel itself.
            found = _search_bounds(all_lo_x, all_hi_x, all_lo_y, all_hi_y)
            if found is not None:
                return _make_result(found[0], found[1], "shifted_anchor_only", 0)
    else:
        fx, fy, _fcov, _fshifted = resolve_inward_polygon_tile(
            anchor_xy=(ax, ay), polygon=poly, image_shape=(img_h, img_w),
            tile_size=tile_size, initial_origin=(orig_x, orig_y),
            target_coverage=1.0, keep_anchor_inside=True,
            shift_axes=axes_key, anchor_margin_px=anchor_margin_px,
        )
        ok, _out_px, _md = _strict_tile_outside_count(fx, fy, width, height, poly)
        if ok and fx <= ax < fx + width and fy <= ay < fy + height:
            status = "shifted_full_roi" if (roi_need_bounds is not None and _roi_clipped(fx, fy) == 0) else "shifted_in_panel"
            return _make_result(fx, fy, status, 0)

    # Tier 3: no 0-outside crop can even contain the AOI anchor. Keep the raw
    # minimum-protrusion crop as evidence and flag for manual review (safe NG).
    fb_x, fb_y, _fb_cov, _fb_shifted = resolve_inward_polygon_tile(
        anchor_xy=(ax, ay), polygon=poly, image_shape=(img_h, img_w),
        tile_size=tile_size, initial_origin=(orig_x, orig_y),
        keep_anchor_inside=True, shift_axes=axes_key,
        anchor_margin_px=anchor_margin_px,
    )
    _fb_ok, fb_out, _fb_md = _strict_tile_outside_count(fb_x, fb_y, width, height, poly)
    return _make_result(fb_x, fb_y, "insufficient_coverage", fb_out, insufficient=True)


def preprocess_panel_image(
    image_path: Path,
    lighting: str,
    config: PreprocessConfig,
    reference_polygon: Optional[np.ndarray] = None,
    reference_bbox: Optional[Tuple[int, int, int, int]] = None,
    reference_grid_bbox: Optional[Tuple[int, int, int, int]] = None,
) -> PanelPreprocessResult:
    """單張 lighting 圖完整前處理。

    預設維持既有流程：模型影像前處理後才偵測 boundary。
    large_panel_raw_boundary_enabled 讓符合占比門檻的 CAPI/AAPI 大面板
    先從 raw image 抓邊。
    reference_grid_bbox 僅固定切圖格線，不取代各光源的 AOI foreground_bbox。
    """
    img = read_detection_image(image_path, cv2.IMREAD_GRAYSCALE, config.rotate_180)
    if img is None:
        raise FileNotFoundError(f"無法讀取圖片: {image_path}")
    original_img = img.copy()

    bbox = None
    detected_polygon = None
    recovery_polygon = None
    if getattr(config, "large_panel_raw_boundary_enabled", False):
        if reference_bbox is not None:
            bbox = reference_bbox
        else:
            boundary_cfg = (
                replace(config, enable_panel_polygon=False)
                if reference_polygon is not None
                else config
            )
            (
                candidate_bbox,
                candidate_polygon,
                large_occupancy,
            ) = _detect_large_panel_raw_boundary(
                original_img, boundary_cfg, source_name=image_path.name
            )
            if large_occupancy:
                bbox = candidate_bbox
                detected_polygon = candidate_polygon
            elif large_occupancy is False:
                recovery_polygon = candidate_polygon

        large_panel_raw_boundary_usable = bbox is not None and (
            reference_polygon is not None
            or not config.enable_panel_polygon
            or detected_polygon is not None
        )
        if not large_panel_raw_boundary_usable:
            bbox = None
            detected_polygon = None

    normalized_pipeline: List[Dict[str, Any]] = []
    preprocess_steps: List[Dict[str, Any]] = []
    preprocess_total_ms = 0.0
    if config.image_preprocess_pipeline and not getattr(config, "preprocess_after_tiling", False):
        from capi_image_preprocess_lab import apply_preprocess_pipeline, describe_preprocess_pipeline
        logger.info("[preprocess] pipeline: %s", describe_preprocess_pipeline(config.image_preprocess_pipeline))
        pipeline_result = apply_preprocess_pipeline(img, config.image_preprocess_pipeline)
        img = pipeline_result["image"]
        normalized_pipeline = pipeline_result["pipeline"]
        preprocess_steps = pipeline_result["steps"]
        preprocess_total_ms = float(pipeline_result.get("total_elapsed_ms") or 0.0)
        for step in pipeline_result["steps"]:
            logger.info(
                "[preprocess] step %d %s params=%s elapsed=%.3fms stats=%s",
                step["index"], step["method_label"], step["applied_params"],
                float(step.get("elapsed_ms") or 0.0), step["stats"],
            )

    if bbox is None:
        if reference_polygon is not None:
            # Legacy behavior: share the reference polygon but detect each
            # lighting's bbox from its model-preprocessed image.
            bbox_only_cfg = replace(config, enable_panel_polygon=False)
            bbox, _ = detect_panel_polygon(img, bbox_only_cfg)
            polygon = reference_polygon
        else:
            bbox, polygon = detect_panel_polygon(img, config)
            polygon = _refine_raw_polygon(
                original_img, polygon, config, source_name=image_path.name,
            )
    else:
        polygon = (
            reference_polygon
            if reference_polygon is not None
            else detected_polygon
        )
    # Single-image previews and NG geometry must recover before canonicalization
    # or slicing. Folder processing selects its shared legacy reference first.
    if polygon is None and _can_recover_raw_boundary(config, recovery_polygon, bbox):
        polygon = recovery_polygon.copy()
        logger.info("[boundary] raw recovery source=%s reason=legacy_polygon_failed", image_path.name)
    polygon_failed = config.enable_panel_polygon and polygon is None

    if bbox is None:
        return PanelPreprocessResult(
            image_path=image_path,
            lighting=lighting,
            foreground_bbox=(0, 0, 0, 0),
            panel_polygon=None,
            tiles=[],
            polygon_detection_failed=True,
            preprocess_steps=preprocess_steps,
            preprocess_total_ms=preprocess_total_ms,
            processed_image=img if config.cache_processed_image else None,
        )

    if getattr(config, "grid_canonicalization_enabled", False):
        if polygon is None:
            logger.warning(
                "[grid] %s: panel polygon unavailable; skip tiles",
                image_path.name,
            )
            return PanelPreprocessResult(
                image_path=image_path,
                lighting=lighting,
                foreground_bbox=bbox,
                panel_polygon=None,
                tiles=[],
                polygon_detection_failed=True,
                preprocess_steps=preprocess_steps,
                preprocess_total_ms=preprocess_total_ms,
                processed_image=img if config.cache_processed_image else None,
            )
        from capi_grid_canonicalization import (
            GRID_CANONICALIZATION_VERSION,
            canonicalize_panel_grid,
        )

        grid_started = time.perf_counter()
        grid_result = canonicalize_panel_grid(
            img,
            polygon,
            config.product_resolution,
            config.grid_samples_per_cell,
        )
        grid_elapsed_ms = (time.perf_counter() - grid_started) * 1000.0
        img = grid_result.image
        preprocess_steps.append({
            "index": len(preprocess_steps) + 1,
            "method": "grid_canonicalization",
            "method_label": "產品 Pixel Grid 標準化",
            "requested_params": {
                "version": GRID_CANONICALIZATION_VERSION,
                "product_resolution": list(grid_result.product_resolution),
                "samples_per_cell": grid_result.samples_per_cell,
                "coordinate_preserving": True,
            },
            "applied_params": {
                "version": GRID_CANONICALIZATION_VERSION,
                "product_resolution": list(grid_result.product_resolution),
                "samples_per_cell": grid_result.samples_per_cell,
                "coordinate_preserving": True,
            },
            "elapsed_ms": grid_elapsed_ms,
            "stats": {
                "canonical_size": list(grid_result.canonical_size),
                "rectified_size": list(grid_result.rectified_size),
            },
        })
        preprocess_total_ms += grid_elapsed_ms
        logger.info(
            "[grid] %s product=%sx%s samples=%s canonical=%sx%s elapsed=%.1fms",
            image_path.name,
            grid_result.product_resolution[0],
            grid_result.product_resolution[1],
            grid_result.samples_per_cell,
            grid_result.canonical_size[0],
            grid_result.canonical_size[1],
            grid_elapsed_ms,
        )

    tiles = []
    if config.generate_grid_tiles:
        # Lightings share polygon geometry, so they must also share the grid
        # origin/span. Keep the per-lighting foreground bbox for AOI mapping.
        grid_bbox = reference_grid_bbox if reference_grid_bbox is not None else bbox
        gx1, gy1, gx2, gy2 = grid_bbox
        if not (0 <= gx1 < gx2 <= img.shape[1] and 0 <= gy1 < gy2 <= img.shape[0]):
            logger.warning(
                "[grid] %s: reference bbox %s outside image %s; using local bbox",
                image_path.name, grid_bbox, img.shape[:2],
            )
            grid_bbox = bbox
        tiles = _generate_tiles(
            img,
            grid_bbox,
            polygon,
            config,
            original_img=original_img,
            preprocess_pipeline=normalized_pipeline,
        )
        if getattr(config, "preprocess_after_tiling", False):
            tile_steps = [
                step
                for tile in tiles
                for step in tile.preprocess_steps
            ]
            preprocess_steps.extend(tile_steps)
            preprocess_total_ms += sum(tile.preprocess_total_ms for tile in tiles)
    return PanelPreprocessResult(
        image_path=image_path,
        lighting=lighting,
        foreground_bbox=bbox,
        panel_polygon=polygon,
        tiles=tiles,
        polygon_detection_failed=polygon_failed,
        preprocess_steps=preprocess_steps,
        preprocess_total_ms=preprocess_total_ms,
        processed_image=img if config.cache_processed_image else None,
    )


def _preprocess_panel_folder_legacy(
    files: Dict[str, Path],
    reference_files: Dict[str, Path],
    config: PreprocessConfig,
    boundary_reference_priority: Iterable[str],
) -> Dict[str, "PanelPreprocessResult"]:
    """Run the original preprocess-then-boundary reference selection."""
    ref_lighting = next(
        (cand for cand in boundary_reference_priority if cand in reference_files),
        None,
    )
    if ref_lighting is None:
        return {}

    reuse_failed = (
        getattr(config, "aoi_only_fast_path_enabled", False)
        and not config.generate_grid_tiles
        and not config.grid_canonicalization_enabled
    )
    failed_candidates = {}

    def signature(path):
        try:
            stat = path.stat()
            return stat.st_size, stat.st_mtime_ns
        except OSError:
            return None

    def process_candidate(lighting):
        path = reference_files[lighting]
        stamp = signature(path) if reuse_failed else None
        result = preprocess_panel_image(path, lighting, config)
        if (
            reuse_failed and stamp is not None and files.get(lighting) == path
            and result.polygon_detection_failed
        ):
            failed_candidates[lighting] = (stamp, result)
        return result

    ref_result = process_candidate(ref_lighting)
    if ref_result.polygon_detection_failed:
        for cand in boundary_reference_priority:
            if cand == ref_lighting or cand not in reference_files:
                continue
            fallback_result = process_candidate(cand)
            if not fallback_result.polygon_detection_failed:
                ref_lighting = cand
                ref_result = fallback_result
                break

    # A successful reference changes subsequent calls' polygon/masks. Reuse is
    # equivalent only when every candidate failed and reference_polygon is None.
    if ref_result.panel_polygon is not None:
        failed_candidates.clear()

    logger.info(
        "[boundary] reference=%s file=%s polygon=%s",
        ref_lighting,
        ref_result.image_path.name,
        None
        if ref_result.panel_polygon is None
        else np.round(ref_result.panel_polygon, 1).tolist(),
    )

    results: Dict[str, PanelPreprocessResult] = {}
    if ref_lighting in files:
        results[ref_lighting] = ref_result
    for lighting, path in files.items():
        if lighting == ref_lighting:
            continue
        cached = failed_candidates.pop(lighting, None)
        if cached is not None and cached[0] == signature(path):
            results[lighting] = cached[1]
            logger.info("[boundary] reuse failed candidate=%s file=%s", lighting, path.name)
            continue
        results[lighting] = preprocess_panel_image(
            path,
            lighting,
            config,
            reference_polygon=ref_result.panel_polygon,
            reference_grid_bbox=(
                ref_result.foreground_bbox
                if config.generate_grid_tiles and ref_result.panel_polygon is not None
                else None
            ),
        )
    return results


def preprocess_panel_folder(
    folder: Path,
    config: PreprocessConfig,
    image_files: Optional[Iterable[Path]] = None,
    boundary_reference_files: Optional[Iterable[Path]] = None,
    prefix_resolver: Optional[Callable[[str], str]] = None,
    allowed_prefixes: Optional[Iterable[str]] = None,
    boundary_reference_priority: Optional[Iterable[str]] = None,
) -> Dict[str, "PanelPreprocessResult"]:
    """處理整個 panel folder 的獨立 lighting 圖。

    流程：filter 出目標 lighting → 依各站台的光源優先序選
          reference polygon → 所有目標 lighting 套同一個 reference。
          boundary_reference_files 可提供只抓邊、不加入回傳結果的候選圖。
    """
    files = filter_panel_lighting_files(
        folder,
        image_files=image_files,
        prefix_resolver=prefix_resolver,
        allowed_prefixes=allowed_prefixes,
    )
    if not files:
        return {}

    reference_files = (
        filter_panel_lighting_files(
            folder,
            image_files=boundary_reference_files,
            prefix_resolver=prefix_resolver,
            allowed_prefixes=allowed_prefixes,
        )
        if boundary_reference_files is not None
        else files
    )
    if not reference_files:
        reference_files = files

    reference_priority = tuple(
        boundary_reference_priority or BOUNDARY_REFERENCE_PRIORITY
    )
    if not getattr(config, "large_panel_raw_boundary_enabled", False):
        return _preprocess_panel_folder_legacy(
            files,
            reference_files,
            config,
            reference_priority,
        )

    # 先用 raw-image boundary-only 路徑選 reference；候選圖不跑模型前處理。
    # W0F00000 對低對比前後景較穩，因此仍優先使用。
    ref_lighting = None
    ref_bbox = None
    ref_polygon = None
    bbox_only_ref_lighting = None
    bbox_only_ref_bbox = None
    for cand in reference_priority:
        if cand not in reference_files:
            continue
        candidate_bbox, candidate_polygon, large_occupancy = (
            _detect_large_panel_boundary_file(reference_files[cand], config)
        )
        if large_occupancy is False:
            logger.info(
                "[boundary] large-panel raw boundary skipped; "
                "using legacy flow for this panel"
            )
            legacy_results = _preprocess_panel_folder_legacy(
                files,
                reference_files,
                replace(config, large_panel_raw_boundary_enabled=False),
                reference_priority,
            )
            # Occupancy selects the usual processing path; it is not a measure
            # of edge-fit quality. A padded camera frame can still contain a
            # valid raw quadrilateral. Recover only after every legacy reference
            # failed, so working lines retain their existing polygon and pixels.
            if (
                _can_recover_raw_boundary(config, candidate_polygon, candidate_bbox)
                and legacy_results
                and all(result.polygon_detection_failed for result in legacy_results.values())
            ):
                recovered = 0
                recovery_grid_bbox = next(
                    (result.foreground_bbox for result in legacy_results.values()
                     if result.foreground_bbox[2] > result.foreground_bbox[0]
                     and result.foreground_bbox[3] > result.foreground_bbox[1]),
                    None,
                )
                for lighting, result in legacy_results.items():
                    x1, y1, x2, y2 = result.foreground_bbox
                    if x2 <= x1 or y2 <= y1:
                        continue
                    if config.generate_grid_tiles or config.grid_canonicalization_enabled:
                        # Rebuild from the original image with the recovered
                        # reference. Updating only metadata leaves stale tile
                        # geometry, masks and canonicalized pixels in training.
                        legacy_results[lighting] = preprocess_panel_image(
                            files[lighting], lighting,
                            replace(config, large_panel_raw_boundary_enabled=False),
                            reference_polygon=candidate_polygon.copy(),
                            reference_grid_bbox=recovery_grid_bbox,
                        )
                    else:
                        result.panel_polygon = candidate_polygon.copy()
                        result.polygon_detection_failed = False
                    recovered += 1
                if recovered:
                    logger.info(
                        "[boundary] raw recovery reference=%s file=%s "
                        "reason=legacy_polygons_failed recovered=%d polygon=%s",
                        cand, reference_files[cand].name, recovered,
                        np.round(candidate_polygon, 1).tolist(),
                    )
            return legacy_results
        if (
            large_occupancy
            and candidate_bbox is not None
            and bbox_only_ref_lighting is None
        ):
            bbox_only_ref_lighting = cand
            bbox_only_ref_bbox = candidate_bbox
        if large_occupancy and (
            not config.enable_panel_polygon or candidate_polygon is not None
        ):
            ref_lighting = cand
            ref_bbox = candidate_bbox
            ref_polygon = candidate_polygon
            break

    if ref_lighting is None:
        if bbox_only_ref_lighting is not None:
            ref_lighting = bbox_only_ref_lighting
            ref_bbox = bbox_only_ref_bbox
            logger.info(
                "[boundary] large-panel raw polygons unavailable; "
                "using bbox-only reference=%s file=%s bbox=%s",
                ref_lighting,
                reference_files[ref_lighting].name,
                ref_bbox,
            )
        else:
            logger.info(
                "[boundary] large-panel raw boundary unavailable; "
                "using legacy flow"
            )
            return _preprocess_panel_folder_legacy(
                files,
                reference_files,
                replace(config, large_panel_raw_boundary_enabled=False),
                reference_priority,
            )

    logger.info(
        "[boundary] reference=%s file=%s polygon=%s",
        ref_lighting,
        reference_files[ref_lighting].name,
        None if ref_polygon is None else np.round(ref_polygon, 1).tolist(),
    )

    results: Dict[str, PanelPreprocessResult] = {}
    ordered_lightings = list(files)
    if ref_lighting in files:
        ordered_lightings.remove(ref_lighting)
        ordered_lightings.insert(0, ref_lighting)
    for lighting in ordered_lightings:
        cached_reference_bbox = (
            ref_bbox
            if files[lighting] == reference_files[ref_lighting]
            else None
        )
        results[lighting] = preprocess_panel_image(
            files[lighting],
            lighting,
            config,
            reference_polygon=ref_polygon,
            reference_bbox=cached_reference_bbox,
            reference_grid_bbox=(
                ref_bbox
                if config.generate_grid_tiles and ref_polygon is not None
                else None
            ),
        )
    return results


def _generate_tiles(
    img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    polygon: Optional[np.ndarray],
    config: PreprocessConfig,
    original_img: Optional[np.ndarray] = None,
    preprocess_pipeline: Optional[List[Dict[str, Any]]] = None,
) -> List[TileResult]:
    """在 bbox 範圍內走格子 + edge anchors，切 tile 並分類 zone。

    內圈 tile 仍以 bbox grid 為基礎；任何 edge tile 若有 polygon，會先往產品
    內側推到完整落在 polygon 內。``outer_edge_extend`` 現在只提供額外 edge
    anchor，不再讓訓練樣本看見 panel 外黑色背景。
    """
    x1, y1, x2, y2 = bbox
    ts = config.tile_size
    half = ts // 2
    img_h, img_w = img.shape[:2]

    def positions(lo: int, hi: int) -> List[int]:
        span = hi - lo - ts
        if span < 0:
            return []
        if span == 0:
            return [lo]
        stride = max(1, int(config.tile_stride))
        count = int(np.ceil(span / stride)) + 1
        return [
            int(round(lo + span * i / (count - 1)))
            for i in range(count)
        ]

    xs = positions(x1, x2)
    ys = positions(y1, y2)

    extend = max(0, int(config.outer_edge_extend))
    push_top = min(extend, max(0, y1))
    push_bottom = min(extend, max(0, img_h - y2))
    push_left = min(extend, max(0, x1))
    push_right = min(extend, max(0, img_w - x2))

    top_ty = (y1 - push_top) if push_top > 0 else None
    bottom_ty = (y2 - ts + push_bottom) if push_bottom > 0 else None
    left_tx = (x1 - push_left) if push_left > 0 else None
    right_tx = (x2 - ts + push_right) if push_right > 0 else None

    extra_xs = []
    if left_tx is not None:
        extra_xs.append(left_tx)
    extra_xs.extend(xs)
    if right_tx is not None:
        extra_xs.append(right_tx)

    tiles: List[TileResult] = []
    emitted_positions = set()
    emitted_edge_rects: List[Tuple[int, int, int, int]] = []
    tid = 0

    inner_corner_xs = {xs[0], xs[-1]} if xs else set()
    inner_corner_ys = {ys[0], ys[-1]} if ys else set()
    outer_corner_xs = {x for x in (left_tx, right_tx) if x is not None}
    outer_corner_ys = {y for y in (top_ty, bottom_ty) if y is not None}

    def _is_corner(tx: int, ty: int) -> bool:
        return ((tx in inner_corner_xs and ty in inner_corner_ys)
                or (tx in outer_corner_xs and ty in outer_corner_ys))

    def _resolve_edge_origin(tx: int, ty: int) -> Tuple[int, int, bool]:
        if polygon is None:
            return tx, ty, False
        anchor = (tx + half, ty + half)
        rx, ry, _cov, shifted = resolve_inward_polygon_tile(
            anchor_xy=anchor,
            polygon=polygon,
            image_shape=(img_h, img_w),
            tile_size=ts,
            initial_origin=(tx, ty),
        )
        return rx, ry, shifted

    def _emit(tx: int, ty: int, zone: str, cov: float, dist: float, mask,
              is_corner_override: Optional[bool] = None,
              dedupe_edge_overlap: bool = False) -> None:
        nonlocal tid
        if (tx, ty) in emitted_positions:
            return
        rect = (tx, ty, tx + ts, ty + ts)
        if zone == "edge" and dedupe_edge_overlap:
            if any(_rect_iou(rect, prev) >= EDGE_EXTENSION_DUPLICATE_IOU
                   for prev in emitted_edge_rects):
                return
        emitted_positions.add((tx, ty))
        tile_img = img[ty:ty + ts, tx:tx + ts].copy()
        # This stays aligned even when img is already in canonical grid coordinates.
        before_tile_preprocess = tile_img.copy() if config.preprocess_after_tiling else None
        tile_pipeline = image_preprocess_pipeline_for_zone(config, zone)
        tile_preprocess_steps: List[Dict[str, Any]] = []
        tile_preprocess_total_ms = 0.0
        if getattr(config, "preprocess_after_tiling", False) and tile_pipeline:
            from capi_image_preprocess_lab import apply_preprocess_pipeline
            pipeline_result = apply_preprocess_pipeline(
                tile_img,
                tile_pipeline,
                **({"mask": mask} if mask is not None else {}),
            )
            tile_img = pipeline_result["image"]
            tile_preprocess_steps = pipeline_result["steps"]
            tile_preprocess_total_ms = float(
                pipeline_result.get("total_elapsed_ms") or 0.0
            )

        tiles.append(TileResult(
            tile_id=tid,
            x1=tx, y1=ty, x2=tx + ts, y2=ty + ts,
            image=tile_img,
            mask=mask,
            coverage=cov,
            zone=zone,
            center_dist_to_edge=dist,
            original_image=(
                before_tile_preprocess if before_tile_preprocess is not None
                else original_img[ty:ty + ts, tx:tx + ts].copy()
                if original_img is not None else None
            ),
            preprocess_pipeline=(
                list(tile_pipeline)
                if getattr(config, "preprocess_after_tiling", False)
                else list(preprocess_pipeline or [])
            ),
            is_corner=_is_corner(tx, ty) if is_corner_override is None else is_corner_override,
            preprocess_steps=tile_preprocess_steps,
            preprocess_total_ms=tile_preprocess_total_ms,
        ))
        if zone == "edge":
            emitted_edge_rects.append(rect)
        tid += 1

    def _rect_iou(
        a: Tuple[int, int, int, int],
        b: Tuple[int, int, int, int],
    ) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        iw = max(0, min(ax2, bx2) - max(ax1, bx1))
        ih = max(0, min(ay2, by2) - max(ay1, by1))
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        denom = area_a + area_b - inter
        return float(inter) / float(denom) if denom > 0 else 0.0

    for ty0 in ys:
        for tx0 in xs:
            zone, cov, dist, mask = classify_tile_zone((tx0, ty0, tx0 + ts, ty0 + ts), polygon, config)
            if zone == "outside":
                continue
            anchor_zone = zone
            # Polygon 偵測失敗時以 bbox 首末排作為中心恰在半個 tile 的 fallback。
            if polygon is None and (
                tx0 == xs[0] or tx0 == xs[-1] or ty0 == ys[0] or ty0 == ys[-1]
            ):
                anchor_zone = "edge"
            anchor_dist = dist
            tx, ty = tx0, ty0
            is_corner = _is_corner(tx0, ty0)
            needs_inward_shift = anchor_zone == "edge" or (
                polygon is not None and cov < 1.0 - 1e-6
            )
            if needs_inward_shift:
                tx, ty, _shifted = _resolve_edge_origin(tx0, ty0)
                _shifted_zone, cov, _shifted_dist, mask = classify_tile_zone(
                    (tx, ty, tx + ts, ty + ts), polygon, config,
                )
                if cov >= 1.0 - 1e-6:
                    mask = None
            _emit(
                tx, ty, anchor_zone, cov, anchor_dist, mask,
                is_corner_override=is_corner,
            )

    extension_positions: List[Tuple[int, int, bool]] = []
    if top_ty is not None:
        extension_positions.extend(
            (tx, top_ty, tx in outer_corner_xs and top_ty in outer_corner_ys)
            for tx in extra_xs
        )
    if bottom_ty is not None:
        extension_positions.extend(
            (tx, bottom_ty, tx in outer_corner_xs and bottom_ty in outer_corner_ys)
            for tx in extra_xs
        )
    if left_tx is not None:
        extension_positions.extend(
            (left_tx, ty, left_tx in outer_corner_xs and ty in outer_corner_ys)
            for ty in ys
        )
    if right_tx is not None:
        extension_positions.extend(
            (right_tx, ty, right_tx in outer_corner_xs and ty in outer_corner_ys)
            for ty in ys
        )

    for tx0, ty0, is_corner in extension_positions:
        tx, ty, shifted = _resolve_edge_origin(tx0, ty0)
        _zone, cov, dist, mask = classify_tile_zone((tx, ty, tx + ts, ty + ts), polygon, config)
        if cov >= 1.0 - 1e-6:
            mask = None
        _emit(
            tx, ty, "edge", cov, dist, mask,
            is_corner_override=is_corner,
            dedupe_edge_overlap=shifted,
        )

    return tiles
