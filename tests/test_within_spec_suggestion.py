import cv2
import numpy as np
import pytest
import json
from pathlib import Path

from capi_web import (
    _candidate_dust_overlap,
    _detect_dot_components,
    _detect_dot_components_auto,
    _detect_dot_components_debug_polarity,
    _detect_white_halo_components,
    _evaluate_within_spec_suggestion,
    _evaluate_within_spec_suggestion_detail,
    _format_within_spec_inference_note,
    _format_within_spec_panel_summary,
    _unmeasured_aoi_peaks,
    _within_spec_auto_visual_output,
    _flush_within_spec_visual_jobs,
)


def test_candidate_dust_overlap_uses_component_pixels_instead_of_whole_bbox():
    candidate = {
        "x": 0,
        "y": 0,
        "w": 10,
        "h": 10,
        "center_x": 5,
        "center_y": 5,
    }
    candidate_mask = np.zeros((10, 10), dtype=np.uint8)
    candidate_mask[:, :2] = 255
    dust_mask = candidate_mask > 0

    rejected = _candidate_dust_overlap(candidate, dust_mask, candidate_mask)

    assert rejected is not None
    assert rejected["dust_overlap_ratio"] == 1.0
    assert rejected["dust_overlap_basis"] == "component"


@pytest.mark.parametrize(("threshold_percent", "overlapping_pixels", "excluded"), [
    (25, 4, True), (25.01, 4, False), (0, 0, False), (0, 1, True),
])
def test_candidate_dust_overlap_threshold_boundaries(threshold_percent, overlapping_pixels, excluded):
    candidate = {"x": 0, "y": 0, "w": 4, "h": 4, "center_x": 2, "center_y": 2}
    dust_mask = np.zeros((4, 4), dtype=bool)
    dust_mask[0, :overlapping_pixels] = True
    result = _candidate_dust_overlap(candidate, dust_mask, threshold_percent=threshold_percent)
    assert (result is not None) is excluded


def _rules(*, screen_limit=1, tile_limit=1, threshold_mm=0.3, white_enabled=False, segmentation_method="background_diff"):
    return {
        "default": {
            "dot_detection": {
                "preprocess_method": "gaussian",
                "preprocess_params": {"kernel_size": 7, "sigma": 1.0},
                "segmentation_method": segmentation_method,
                "diff_threshold": 8,
                "hysteresis_low_threshold": 2,
                "hysteresis_high_threshold": 4,
                "hysteresis_edge_width_percent": 3.0,
                "hysteresis_edge_extra_threshold": 2,
                "hysteresis_second_low_threshold": 3,
                "hysteresis_second_high_threshold": 4,
                "hysteresis_second_edge_width_percent": 9.5,
                "hysteresis_second_edge_extra_threshold": 2,
                "hysteresis_switch_count_threshold": 5,
                "hysteresis_second_max_count": 5,
                "hysteresis_edge_suppress_percent": 0.0,
                "background_kernel": 31,
                "min_area_px": 2,
                "max_area_px": 1000,
                "morph_open": 1,
                "size_metric": "bbox_max",
                "unit_per_px": 0.02,
            },
            "screens": {
                "W0F00000": {
                    "black_dot": {
                        "enabled": True,
                        "defect_code": "C1111",
                        "area_threshold_mm": threshold_mm,
                        "screen_count_limit": screen_limit,
                        "tile_count_threshold": tile_limit,
                    },
                    "white_dot": {
                        "enabled": white_enabled,
                        "defect_code": "W1111",
                        "area_threshold_mm": threshold_mm,
                        "screen_count_limit": screen_limit,
                        "tile_count_threshold": tile_limit,
                    },
                }
            },
        }
    }


def _detail(image_path, *, defect_code="OTHER", tile_size=96, is_bomb=0, model_id=""):
    return {
        "model_id": model_id,
        "machine_no": "UNKNOWN",
        "images": [
            {
                "image_name": "W0F00000.png",
                "image_path": str(image_path),
                "tiles": [
                    {
                        "x": 0,
                        "y": 0,
                        "width": tile_size,
                        "height": tile_size,
                        "is_anomaly": 1,
                        "is_dust": 0,
                        "is_bomb": is_bomb,
                        "is_exclude_zone": 0,
                        "scratch_filtered": 0,
                        "is_aoi_coord": 1,
                        "aoi_defect_code": defect_code,
                    }
                ],
            }
        ],
    }


def _write_black_dot_image(path, centers):
    image = np.full((96, 96, 3), 128, dtype=np.uint8)
    for center in centers:
        cv2.circle(image, center, 3, (60, 60, 60), -1)
    cv2.imwrite(str(path), image)


def _write_white_dot_image(path, centers):
    image = np.full((96, 96, 3), 128, dtype=np.uint8)
    for center in centers:
        cv2.circle(image, center, 3, (210, 210, 210), -1)
    cv2.imwrite(str(path), image)


def _panel_edge_detail(path, image, boxes):
    assert cv2.imwrite(str(path), image)
    h, w = image.shape[:2]
    detail = _detail(path)
    record = detail["images"][0]
    record["panel_polygon"] = [[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]
    tile = record["tiles"][0]
    record["tiles"] = [dict(tile, tile_id=i, x=x, y=y, width=tw, height=th)
                       for i, (x, y, tw, th) in enumerate(boxes)]
    return detail


@pytest.mark.parametrize("deferred", [False, True])
def test_panel_black_dot_across_tiles_uses_one_full_measurement(tmp_path, deferred):
    image = np.full((160, 240, 3), 160, np.uint8)
    cv2.circle(image, (111, 72), 8, (30, 30, 30), -1)
    # This dot is visible in the enlarged window but does not intersect either target tile.
    cv2.circle(image, (122, 120), 3, (30, 30, 30), -1)
    path = tmp_path / "W0F00000.png"
    detail = _panel_edge_detail(path, image, [(32, 32, 80, 80), (112, 32, 80, 80)])
    rules = _rules(threshold_mm=0.23)
    jobs = [] if deferred else None
    result = _evaluate_within_spec_suggestion_detail(detail, rules, visual_output_dir=tmp_path,
        visual_url_prefix="/test", deferred_visual_jobs=jobs)
    if deferred:
        _flush_within_spec_visual_jobs(jobs)
    full_tile = _panel_edge_detail(path, image, [(48, 16, 128, 96)])
    reference = _evaluate_within_spec_suggestion_detail(full_tile, rules)["panel_totals"][0]
    panel, = result["panel_totals"]
    assert panel["total_count"] == 1 and panel["max_tile_count"] == 1
    assert panel["max_size_mm"] == reference["max_size_mm"] > 0.23
    assert not panel["within"] and result["suggestion"] is None
    assert not result["missed_dot_tiles"]
    first, second = [v["candidates"][0] for v in result["visuals"]]
    assert first["image_bbox"] == second["image_bbox"]
    assert first["image_bbox"][0] < 112 < first["image_bbox"][2]
    assert first["size_px"] > max(first["w"], second["w"])
    assert [t["types"]["black_dot"]["panel_count"] for t in result["dot_evidence"]] == [1, 0]
    json.dumps(result)


def test_panel_black_dot_keeps_compact_spot_but_filters_corner_stripe(tmp_path):
    image = np.full((160, 190, 3), 160, np.uint8)
    cv2.circle(image, (114, 57), 3, (40, 40, 40), -1)
    cv2.line(image, (118, 82), (118, 118), (40, 40, 40), 2)
    cv2.line(image, (118, 118), (83, 118), (40, 40, 40), 2)
    detail = _panel_edge_detail(tmp_path / "W0F00000.png", image, [(40, 40, 80, 80)])
    rules = _rules(threshold_mm=1)
    rules["default"]["dot_detection"].update(edge_margin_px=8, min_aspect_ratio=0.1)
    result = _evaluate_within_spec_suggestion_detail(detail, rules)
    assert result["panel_totals"][0]["total_count"] == 1
    rejected = next(step["rejected"]["black_dot"] for step in result["steps"] if "rejected" in step)
    assert any(dot["reason"] == "edge_aligned_stripe" for dot in rejected)
    assert result["suggestion"]


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("contrast", [0, 12])
def test_source_measurement_distinguishes_a_dark_mark_from_a_fading_panel_corner(tmp_path, transpose, contrast):
    y, x = np.indices((204, 204), dtype=np.float32)
    # A rounded, dimming panel on a dark surround. The optional mark angles into its side.
    radius = 34
    distance = radius - np.hypot(np.maximum(x - (162 - radius), 0), np.maximum(y - (172 - radius), 0))
    background = (104 - .4 * np.maximum(y - 90, 0) - .16 * np.maximum(x - 115, 0)
                  - 1.9 * np.maximum(x - 155, 0))
    mark_y = 136 + .3 * (x - 154)
    mark = contrast * np.exp(-.5 * (((x - 154) / 4.5)**2 + ((y - mark_y) / 2.5)**2))
    brightness = 2 + (background - mark - 2) * np.clip((distance + 1) / 3, 0, 1)
    gray = np.rint(brightness).clip(0, 255).astype(np.uint8)
    polygon = np.array([[12, 10], [158, 10], [158, 159], [12, 159]])
    boxes = [(28, 32, 128, 128), (29, 32, 128, 128)]
    if transpose:
        gray, polygon = gray.T, polygon[:, ::-1]
        boxes = [(y, x, h, w) for x, y, w, h in boxes]
    detail = _panel_edge_detail(tmp_path / "W0F00000.png", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), boxes)
    detail["images"][0]["panel_polygon"] = polygon.tolist()
    rules = _rules(threshold_mm=.2)
    rules["default"]["dot_detection"].update(background_kernel=49, diff_threshold=3, morph_open=2,
        min_area_px=30, min_aspect_ratio=.1, edge_margin_px=8, size_metric="bbox_diagonal", unit_per_px=.0245)

    result = _evaluate_within_spec_suggestion_detail(detail, rules)
    layers = [tile["types"]["black_dot"] for tile in result["dot_evidence"]]
    if not contrast:
        assert [layer["detected"] for layer in layers] == [0, 0]
        return
    assert [layer["detected"] for layer in layers] == [1, 1]
    first, second = [layer["dots"][0] for layer in layers]
    assert first["measurement_source"] == "original_image"
    assert first["image_bbox"] == second["image_bbox"]
    assert first["image_bbox"][1 if transpose else 0] <= 148  # The faint end is over 3 gray levels deep.
    assert first["image_bbox"][3 if transpose else 2] == 159  # Last pixel is on the polygon, beyond both cuts.
    assert first["size_mm"] == second["size_mm"] > .2
    assert result["panel_totals"][0]["total_count"] == 1


def test_panel_black_dot_requires_the_actual_polygon(tmp_path):
    image = np.full((150, 180, 3), 160, np.uint8)
    cv2.circle(image, (117, 43), 5, (40, 40, 40), -1)
    detail = _panel_edge_detail(tmp_path / "W0F00000.png", image, [(40, 30, 80, 80)])
    # The dot is inside this quadrilateral's bounding box but outside its sloping side.
    detail["images"][0]["panel_polygon"] = [[20, 20], [90, 20], [148, 125], [20, 125]]
    result = _evaluate_within_spec_suggestion_detail(detail, _rules())
    assert not result["panel_totals"] and result["suggestion"] is None
    assert any(dot["reason"] == "outside_panel_polygon" for step in result["steps"]
               for dot in step.get("rejected", {}).get("black_dot", []))


def test_panel_black_dot_at_source_boundary_is_visible_but_unmeasured(tmp_path):
    image = np.full((128, 128, 3), 160, np.uint8)
    for xy in [(100, 64), (127, 86)]:
        cv2.circle(image, xy, 5, (30, 30, 30), -1)
    detail = _panel_edge_detail(tmp_path / "W0F00000.png", image, [(64, 32, 64, 80)])
    result = _evaluate_within_spec_suggestion_detail(detail, _rules(threshold_mm=1, screen_limit=5))
    layer = result["dot_evidence"][0]["types"]["black_dot"]
    assert layer["detected"] == 2 and layer["kept"] == 1
    clipped, = [p for p in layer["dots"] if p["status"] == "source_image_incomplete"]
    assert clipped["size_mm"] is None
    assert result["panel_totals"][0]["total_count"] == 1
    assert result["suggestion"] is None
    assert "原圖邊界處尺寸不完整" in _format_within_spec_panel_summary(result)


def test_panel_edge_black_dot_restores_legacy_geometry_only_when_missing(tmp_path):
    image = np.full((130, 160, 3), 160, np.uint8)
    cv2.circle(image, (99, 65), 5, (30, 30, 30), -1)
    detail = _panel_edge_detail(tmp_path / "W0F00000.png", image, [(20, 20, 80, 80)])
    polygon = detail["images"][0].pop("panel_polygon")
    calls = []
    def boundary(image_bgr, path):
        calls.append(path)
        return None, polygon
    result = _evaluate_within_spec_suggestion_detail(detail, _rules(), legacy_panel_boundary=boundary)
    assert result["panel_totals"][0]["total_count"] == 1 and len(calls) == 1
    detail["images"][0]["panel_polygon"] = None
    result = _evaluate_within_spec_suggestion_detail(detail, _rules(), legacy_panel_boundary=boundary)
    assert not result["panel_totals"] and len(calls) == 1


def _with_aoi_roi(detail, bounds=(38, 38, 58, 58), *, enabled=True):
    x1, y1, x2, y2 = bounds
    detail["images"][0]["tiles"][0]["decision_context"] = json.dumps({
        "aoi_judgment_roi": {"enabled": enabled, "radius_product_px": (x2-x1)//2,
                             "tile_polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]}
    })
    return detail


def test_panel_black_dot_joins_two_tile_fragments_and_matches_both_aoi_peaks(tmp_path):
    image = np.full((150, 170, 3), 160, np.uint8)
    for a, b in [((94, 52), (111, 52)), ((111, 52), (111, 70)), ((111, 70), (94, 70))]:
        cv2.line(image, a, b, (35, 35, 35), 3)
    cv2.circle(image, (70, 45), 4, (35, 35, 35), -1)
    detail = _panel_edge_detail(tmp_path / "W0F00000.png", image, [(40, 30, 60, 80)])
    _with_aoi_roi(detail, (52, 18, 59, 44))
    tile = detail["images"][0]["tiles"][0]
    context = json.loads(tile["decision_context"])
    context["aoi_real_regions"] = {"count": 2, "peaks_image_xy": [[98, 52], [98, 70]]}
    tile["decision_context"] = json.dumps(context)
    result = _evaluate_within_spec_suggestion_detail(detail, _rules(threshold_mm=1))
    assert result["suggestion"] and not result["missed_dot_tiles"]
    dot, = result["dot_evidence"][0]["types"]["black_dot"]["dots"]
    assert dot["image_bbox"][2] > 110 and dot["size_mm"] > .35


@pytest.mark.parametrize("mask_type", ["dust", "mark"])
def test_panel_black_dot_uses_complete_geometry_for_exclusions(tmp_path, mask_type):
    image = np.full((150, 170, 3), 160, np.uint8)
    cv2.circle(image, (104, 72), 8, (30, 30, 30), -1)
    detail = _panel_edge_detail(tmp_path / "W0F00000.png", image, [(40, 32, 60, 80)])
    record = detail["images"][0]
    if mask_type == "mark":
        record["mark_bbox"] = "100,55,20,35"  # Contains the dot center, entirely outside the tile.
    else:
        record["tiles"][0]["_runtime_dust_mask"] = np.ones((80, 60), np.uint8)
    result = _evaluate_within_spec_suggestion_detail(detail, _rules(threshold_mm=1))
    layer = result["dot_evidence"][0]["types"]["black_dot"]
    if mask_type == "mark":
        assert layer["no_detect"] == 1 and layer["kept"] == 0
    else:
        assert layer["dust"] == 0 and layer["kept"] == 1


@pytest.mark.parametrize("method", ["background_diff", "adaptive_mean", "hysteresis", "morph_hat", "auto"])
def test_panel_black_dot_recovers_sliver_before_minimum_area(tmp_path, method):
    image = np.full((160, 160, 3), 160, np.uint8)
    cv2.circle(image, (102, 70), 6, (30, 30, 30), -1)
    detail = _panel_edge_detail(tmp_path / "W0F00000.png", image, [(40, 30, 60, 80)])
    rules = _rules(threshold_mm=1, segmentation_method=method)
    rules["default"]["dot_detection"].update(min_area_px=40, edge_margin_px=8)
    result = _evaluate_within_spec_suggestion_detail(detail, rules)
    dot, = result["dot_evidence"][0]["types"]["black_dot"]["dots"]
    assert dot["image_bbox"][2] > 104 and dot["size_mm"] > 0.2


def test_panel_black_dot_grows_source_window_and_keeps_perpendicular_stroke(tmp_path):
    image = np.full((180, 360, 3), 160, np.uint8)
    cv2.line(image, (96, 72), (230, 72), (30, 30, 30), 3)
    detail = _panel_edge_detail(tmp_path / "W0F00000.png", image, [(40, 30, 60, 80)])
    rules = _rules(threshold_mm=1)
    rules["default"]["dot_detection"].update(max_area_px=5000, min_aspect_ratio=.45)
    result = _evaluate_within_spec_suggestion_detail(detail, rules)
    dot, = result["dot_evidence"][0]["types"]["black_dot"]["dots"]
    assert dot["image_bbox"][2] >= 230 and dot["size_mm"] > 2.6


def test_panel_black_dot_hysteresis_keeps_panel_edge_seeds_for_source_measurement(tmp_path):
    image = np.full((140, 170, 3), 160, np.uint8)
    cv2.circle(image, (99, 72), 5, (35, 35, 35), -1)
    detail = _panel_edge_detail(tmp_path / "W0F00000.png", image, [(40, 30, 60, 80)])
    rules = _rules(threshold_mm=1, segmentation_method="hysteresis")
    rules["default"]["dot_detection"].update(edge_margin_px=8, hysteresis_edge_suppress_percent=18)
    result = _evaluate_within_spec_suggestion_detail(detail, rules)
    dot, = result["dot_evidence"][0]["types"]["black_dot"]["dots"]
    assert dot["image_bbox"][2] > 100


def test_panel_black_dot_without_calibration_cannot_release(tmp_path):
    image = np.full((140, 170, 3), 160, np.uint8)
    cv2.circle(image, (99, 72), 5, (35, 35, 35), -1)
    detail = _panel_edge_detail(tmp_path / "W0F00000.png", image, [(40, 30, 60, 80)])
    rules = _rules()
    rules["default"]["dot_detection"]["unit_per_px"] = 0
    result = _evaluate_within_spec_suggestion_detail(detail, rules)
    dot, = result["dot_evidence"][0]["types"]["black_dot"]["dots"]
    assert dot["status"] == "size_calibration_missing" and result["suggestion"] is None


@pytest.mark.parametrize("mode", ["background_diff", "hysteresis", "morph_hat", "adaptive_mean", "auto"])
@pytest.mark.parametrize("white", [False, True])
def test_within_spec_aoi_roi_ignores_outside_dot_counts(tmp_path, mode, white):
    path = tmp_path / "W0F00000.png"
    writer = _write_white_dot_image if white else _write_black_dot_image
    writer(path, [(48, 48), (16, 16), (78, 78)])
    rules = _rules(white_enabled=white, segmentation_method=mode, threshold_mm=1)
    if white:
        rules["default"]["screens"]["W0F00000"]["black_dot"]["enabled"] = False
    full = _evaluate_within_spec_suggestion_detail(_with_aoi_roi(_detail(path), enabled=False), rules)
    scoped = _evaluate_within_spec_suggestion_detail(_with_aoi_roi(_detail(path)), rules)
    assert full["panel_totals"][0]["total_count"] == 3
    assert scoped["panel_totals"][0]["total_count"] == 1
    assert scoped["suggestion"] is not None


def test_within_spec_aoi_roi_outside_only_does_not_convert_ng(tmp_path):
    path = tmp_path / "W0F00000.png"
    _write_black_dot_image(path, [(16, 16)])
    result = _evaluate_within_spec_suggestion_detail(_with_aoi_roi(_detail(path)), _rules())
    assert result["suggestion"] is None
    assert len(result["missed_dot_tiles"]) == 1


def test_within_spec_aoi_roi_keeps_full_crossing_defect_size(tmp_path):
    path = tmp_path / "W0F00000.png"
    image = np.full((96, 96, 3), 128, np.uint8)
    cv2.circle(image, (58, 48), 9, (30, 30, 30), -1)
    cv2.imwrite(str(path), image)
    rules = _rules(threshold_mm=.25)
    full = _evaluate_within_spec_suggestion_detail(_detail(path), rules)
    scoped = _evaluate_within_spec_suggestion_detail(_with_aoi_roi(_detail(path), (40, 40, 52, 56)), rules)
    assert scoped["panel_totals"][0]["max_size_mm"] == full["panel_totals"][0]["max_size_mm"]
    assert scoped["panel_totals"][0]["max_size_mm"] > .25
    assert scoped["suggestion"] is None


@pytest.mark.parametrize("crosses", [False, True])
def test_within_spec_aoi_roi_scopes_non_dot_residues(tmp_path, crosses):
    path = tmp_path / "W0F00000.png"
    image = np.full((96, 96, 3), 128, np.uint8)
    cv2.circle(image, (48, 48), 3, (60, 60, 60), -1)
    cv2.rectangle(image, (5, 56 if crosses else 75), (90, 60 if crosses else 79), (20, 20, 20), -1)
    cv2.imwrite(str(path), image)
    rules = _rules()
    rules["default"]["dot_detection"]["non_dot_residue_min_area_px"] = 100
    result = _evaluate_within_spec_suggestion_detail(_with_aoi_roi(_detail(path)), rules)
    assert bool(result["non_dot_residues"]) is crosses
    assert (result["suggestion"] is None) is crosses


def test_within_spec_aoi_roi_invalid_polygon_blocks_panel_conversion(tmp_path):
    path = tmp_path / "W0F00000.png"
    _write_black_dot_image(path, [(48, 48)])
    detail = _with_aoi_roi(_detail(path))
    good = dict(detail["images"][0]["tiles"][0])
    detail["images"][0]["tiles"].append(good)
    detail["images"][0]["tiles"][0]["decision_context"] = json.dumps({
        "aoi_judgment_roi": {"enabled": True}})
    result = _evaluate_within_spec_suggestion_detail(detail, _rules())
    assert result["evaluated_tile_count"] == 1
    assert len(result["missed_dot_tiles"]) == 1
    assert result["suggestion"] is None


@pytest.mark.parametrize("deferred", [False, True])
def test_within_spec_aoi_roi_visuals_match_decision(tmp_path, deferred):
    path = tmp_path / "W0F00000.png"
    _write_black_dot_image(path, [(48, 48), (16, 16)])
    jobs = [] if deferred else None
    result = _evaluate_within_spec_suggestion_detail(
        _with_aoi_roi(_detail(path)), _rules(), visual_output_dir=tmp_path / "visuals",
        visual_url_prefix="/test", deferred_visual_jobs=jobs)
    if deferred:
        _flush_within_spec_visual_jobs(jobs)
    visual = result["visuals"][0]
    assert visual["aoi_judgment_roi"]["radius_product_px"] == 10
    mask = cv2.imread(str(tmp_path / "visuals" / Path(visual["urls"]["mask_url"]).name))
    assert mask.shape == (120, 96, 3)
    assert np.max(mask[24+16, 16]) == 0
    assert np.min(mask[24+48, 48]) == 255
    crop = cv2.imread(str(tmp_path / "visuals" / Path(visual["urls"]["crop_url"]).name))
    original = cv2.imread(str(path))
    # No cross, tint or caption over the central defect.
    assert np.array_equal(crop[24+45:24+52, 45:52], original[45:52, 45:52])


def test_within_spec_aoi_roi_restores_shifted_scaled_polygon():
    from capi_web import _within_spec_aoi_roi_for_tile
    tile = {"x": -10, "y": 100, "decision_context": {"aoi_judgment_roi": {
        "enabled": True, "radius_product_px": 25,
        "tile_polygon": [[10, 5], [30, 5], [30, 25], [10, 25]]}}}
    mask, roi = _within_spec_aoi_roi_for_tile(tile, (50, 50), (0, 100, 100, 200))
    assert mask[5, 0] and mask[5, 10]
    assert not mask[5, 11] and not mask[25, 25]
    assert roi["radius_product_px"] == 25


def test_within_spec_aoi_roi_selects_component_pixels_not_bbox():
    from capi_web import _components_intersecting_roi
    mask = np.zeros((64, 64), np.uint8)
    cv2.circle(mask, (32, 32), 20, 255, 1)
    roi = np.zeros_like(mask)
    roi[30:35, 30:35] = 1
    assert not np.any(_components_intersecting_roi(mask, roi))


def test_within_spec_aoi_roi_incomplete_edge_component_blocks_conversion(tmp_path):
    path = tmp_path / "W0F00000.png"
    image = np.full((96, 96, 3), 128, np.uint8)
    cv2.circle(image, (48, 48), 3, (60, 60, 60), -1)
    cv2.rectangle(image, (0, 55), (50, 60), (20, 20, 20), -1)
    cv2.imwrite(str(path), image)
    rules = _rules(threshold_mm=2)
    rules["default"]["dot_detection"]["non_dot_residue_enabled"] = False
    result = _evaluate_within_spec_suggestion_detail(_with_aoi_roi(_detail(path)), rules)
    assert result["suggestion"] is None
    assert any(r["reason"] == "aoi_roi_incomplete_component" for r in result["non_dot_residues"])


def test_within_spec_aoi_roi_hysteresis_switch_counts_only_inside():
    image = np.full((128, 128, 3), 128, np.uint8)
    for xy in [(64, 64), (20, 20), (60, 20), (100, 20), (20, 100), (100, 100)]:
        cv2.circle(image, xy, 4, (60, 60, 60), -1)
    roi = np.zeros((128, 128), np.uint8)
    roi[50:78, 50:78] = 1
    detected = _detect_dot_components_auto(
        image, polarity="black", segmentation_method="hysteresis", diff_threshold=8,
        background_kernel=31, min_area=2, max_area=5000, morph_open=0,
        size_metric="bbox_max", unit_per_px=.02, defect_threshold=.3,
        hysteresis_switch_count_threshold=2, evaluation_mask=roi, include_visuals=False)
    assert detected["thresholds"]["hysteresis_group1_count"] == 1
    assert not detected["thresholds"]["hysteresis_group2_attempted"]


def test_within_spec_aoi_roi_halo_ignores_outside_seed():
    image = np.full((128, 128, 3), 128, np.uint8)
    cv2.circle(image, (24, 24), 16, (160, 160, 160), -1)
    cv2.circle(image, (24, 24), 4, (30, 30, 30), -1)
    roi = np.zeros((128, 128), np.uint8)
    roi[55:75, 55:75] = 1
    detected = _detect_dot_components_auto(
        image, polarity="white", segmentation_method="halo", diff_threshold=4,
        background_kernel=31, min_area=2, max_area=5000, morph_open=0,
        size_metric="bbox_max", unit_per_px=.02, defect_threshold=.3,
        evaluation_mask=roi, include_visuals=False)
    assert not detected["candidates"]


def test_within_spec_suggestion_does_not_filter_by_defect_code(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    _write_black_dot_image(image_path, [(48, 48)])

    suggestion = _evaluate_within_spec_suggestion(
        _detail(image_path, defect_code="P9999"),
        _rules(),
    )

    assert suggestion is not None
    assert suggestion["suggested"] is True
    assert suggestion["category"] == "within_spec"
    assert suggestion["matches"][0]["aoi_defect_codes"] == ["P9999"]


def test_within_spec_suggestion_accepts_counts_equal_to_limits(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    _write_black_dot_image(image_path, [(32, 48), (64, 48)])

    suggestion = _evaluate_within_spec_suggestion(
        _detail(image_path),
        _rules(screen_limit=2, tile_limit=2),
    )

    assert suggestion is not None
    match = suggestion["matches"][0]
    assert match["screen_count"] == 2
    assert match["screen_count_limit"] == 2
    assert match["max_tile_count"] == 2
    assert match["tile_count_threshold"] == 2


def test_within_spec_suggestion_rejects_counts_over_limits(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    _write_black_dot_image(image_path, [(32, 48), (64, 48)])

    suggestion = _evaluate_within_spec_suggestion(
        _detail(image_path),
        _rules(screen_limit=1, tile_limit=2),
    )

    assert suggestion is None


def test_within_spec_suggestion_rotates_source_before_using_inference_tile_coordinates(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    image = np.full((96, 192, 3), 128, dtype=np.uint8)
    cv2.circle(image, (144, 48), 3, (60, 60, 60), -1)
    assert cv2.imwrite(str(image_path), image)

    unrotated = _evaluate_within_spec_suggestion_detail(
        _detail(image_path),
        _rules(),
        rotate_180=False,
    )
    rotated = _evaluate_within_spec_suggestion_detail(
        _detail(image_path),
        _rules(),
        rotate_180=True,
    )

    assert unrotated["suggestion"] is None
    assert rotated["suggestion"] is not None
    assert rotated["panel_summary"]["total_dot_count"] == 1
    assert rotated["parameter_snapshot"]["input_rotation_degrees"] == 180


def test_within_spec_suggestion_uses_model_rule_before_default(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    _write_black_dot_image(image_path, [(48, 48)])
    rules = _rules(threshold_mm=0.001)
    rules["MODEL_A"] = _rules(threshold_mm=0.3)["default"]

    detail = _evaluate_within_spec_suggestion_detail(
        _detail(image_path, model_id="MODEL_A"),
        rules,
    )

    assert detail["suggestion"] is not None
    assert detail["rule_selection"]["matched_machine_key"] == "MODEL_A"
    assert detail["rule_selection"]["fallback_used"] is False


def test_within_spec_suggestion_uses_requested_machine_when_model_missing(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    _write_black_dot_image(image_path, [(48, 48)])
    rules = _rules(threshold_mm=0.001)
    rules["CAPI0703"] = _rules(threshold_mm=0.3)["default"]

    detail = _evaluate_within_spec_suggestion_detail(
        _detail(image_path, model_id="UNKNOWN_MODEL"),
        rules,
        machine_id="CAPI0703",
    )

    assert detail["suggestion"] is not None
    assert detail["rule_selection"]["candidate_keys"][:2] == ["UNKNOWN_MODEL", "CAPI0703"]
    assert detail["rule_selection"]["matched_machine_key"] == "CAPI0703"


def test_within_spec_suggestion_falls_back_to_default_when_machine_missing(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    _write_black_dot_image(image_path, [(48, 48)])

    detail = _evaluate_within_spec_suggestion_detail(
        _detail(image_path, model_id="UNKNOWN_MODEL"),
        _rules(),
    )

    assert detail["suggestion"] is not None
    assert detail["rule_selection"]["matched_machine_key"] == "default"
    assert detail["rule_selection"]["fallback_used"] is True


def test_within_spec_suggestion_skips_bomb_tiles(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    _write_black_dot_image(image_path, [(48, 48)])

    detail = _evaluate_within_spec_suggestion_detail(
        _detail(image_path, is_bomb=1),
        _rules(),
    )

    assert detail["suggestion"] is None
    assert detail["skipped_tiles"]["bomb"] == 1


def test_within_spec_suggestion_off_mode_disables_judgment(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    _write_black_dot_image(image_path, [(48, 48)])

    detail = _evaluate_within_spec_suggestion_detail(
        _detail(image_path),
        _rules(segmentation_method="off"),
    )

    assert detail["suggestion"] is None
    assert detail["target_tile_count"] == 0
    assert detail["evaluated_tile_count"] == 0
    assert detail["parameter_snapshot"]["dot_detection"]["effective"]["segmentation_method"] == "off"
    assert any(step["message"] == "規格內判定已關閉，停止判定" for step in detail["steps"])


def test_within_spec_suggestion_classifies_white_dot_tile(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    _write_white_dot_image(image_path, [(48, 48)])

    suggestion = _evaluate_within_spec_suggestion(
        _detail(image_path),
        _rules(white_enabled=True),
    )

    assert suggestion is not None
    assert suggestion["matches"][0]["dot_type"] == "white_dot"


@pytest.mark.parametrize(("mode", "black_status", "white_status", "panel_count"), [
    ("dust", "dust_mask_overlap", "dust_mask_overlap", 0),
    ("mark", "kept", "no_detect_mask_overlap", 1),
    ("clear", "kept", "kept", 1),
])
def test_within_spec_preserves_both_measured_dot_types_for_display(tmp_path, mode, black_status, white_status, panel_count):
    path = tmp_path / "W0F00000.png"
    image = np.full((96, 96, 3), 128, dtype=np.uint8)
    cv2.circle(image, (24, 48), 3, (60, 60, 60), -1)
    cv2.circle(image, (72, 48), 5, (210, 210, 210), -1)
    assert cv2.imwrite(str(path), image)
    source = _detail(path)
    if mode == "dust":
        source["images"][0]["tiles"][0]["_runtime_dust_mask"] = np.ones((96, 96), dtype=np.uint8)
    if mode == "mark":
        source["images"][0].update(mark_bbox="62,38,20,20", within_spec_no_detect={"mark_padding_px": 0})

    result = _evaluate_within_spec_suggestion_detail(source, _rules(white_enabled=True))
    tile, = result["dot_evidence"]
    assert result["panel_summary"]["total_dot_count"] == panel_count
    for kind, x, status in [("black_dot", 24, black_status), ("white_dot", 72, white_status)]:
        layer = tile["types"][kind]
        dot, = layer["dots"]
        assert layer["detected"] == 1
        assert layer["kept"] == int(status == "kept")
        assert dot["x"] <= x < dot["x"] + dot["w"]
        assert dot["status"] == status
        assert dot["size_mm"] > 0
    for text in (_format_within_spec_panel_summary(result), result["suggestion"]["reason"]):
        assert "黑點偵測 1 點" in text and "白點偵測 1 點" in text
    if mode == "clear":
        assert tile["panel_dot_type"] == "white_dot"
        black, white = result["panel_summary"]["dot_detection_lines"]
        assert "計入 Panel 0 點" in black and "計入 Panel 1 點" in white


def test_within_spec_zero_white_dot_limit_means_not_allowed(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    _write_white_dot_image(image_path, [(48, 48)])

    rules = _rules(white_enabled=True)
    white_rule = rules["default"]["screens"]["W0F00000"]["white_dot"]
    white_rule["screen_count_limit"] = 0
    white_rule["tile_count_threshold"] = 0

    detail = _evaluate_within_spec_suggestion_detail(
        _detail(image_path),
        rules,
    )

    assert detail["suggestion"] is None
    assert detail["panel_summary"]["total_dot_count"] == 1
    assert detail["panel_totals"][0]["dot_type"] == "white_dot"
    assert detail["panel_totals"][0]["total_count"] == 1
    assert detail["panel_totals"][0]["screen_count_limit"] == 0
    assert detail["panel_totals"][0]["tile_count_threshold"] == 0
    assert detail["panel_totals"][0]["within"] is False
    assert not any(
        step.get("dot_type") == "white_dot"
        and step["message"] == "略過點類規則：門檻或數量設定無效"
        for step in detail["steps"]
    )


def _without_visual_metadata(value):
    if isinstance(value, dict):
        return {
            key: _without_visual_metadata(item)
            for key, item in value.items()
            if key not in ("visuals", "visual", "captured_at")
        }
    if isinstance(value, list):
        return [_without_visual_metadata(item) for item in value]
    return value


@pytest.mark.parametrize("method", ["background_diff", "hysteresis", "morph_hat", "adaptive_mean", "halo", "auto", "off"])
@pytest.mark.parametrize("case", ["dots", "dust", "mark", "missed"])
def test_deferred_visuals_preserve_decisions_and_pixels(tmp_path, monkeypatch, method, case):
    import capi_web

    path = tmp_path / "W0F00000.png"
    image = np.full((96, 96, 3), 128, dtype=np.uint8)
    if case != "missed":
        cv2.circle(image, (32, 48), 3, (60, 60, 60), -1)
        cv2.circle(image, (64, 48), 3, (210, 210, 210), -1)
    assert cv2.imwrite(str(path), image)
    detail = _detail(path)
    if case == "dust":
        detail["images"][0]["tiles"][0]["_runtime_dust_mask"] = np.ones((96, 96), np.uint8)
    elif case == "mark":
        detail["images"][0]["mark_bbox"] = "0,0,96,96"
        detail["images"][0]["within_spec_no_detect"] = {"mark_padding_px": 0}
    rules = _rules(white_enabled=True, segmentation_method=method)
    expected = _evaluate_within_spec_suggestion_detail(
        detail, rules, visual_output_dir=tmp_path / "before", visual_url_prefix="/before",
    )
    calls = []
    original_detect = capi_web._detect_dot_components_auto

    def detect(*args, **kwargs):
        calls.append(kwargs)
        return original_detect(*args, **kwargs)

    monkeypatch.setattr(capi_web, "_detect_dot_components_auto", detect)
    jobs = []
    actual = _evaluate_within_spec_suggestion_detail(
        detail, rules, visual_output_dir=tmp_path / "after", visual_url_prefix="/after",
        deferred_visual_jobs=jobs,
    )
    assert _without_visual_metadata(actual) == _without_visual_metadata(expected)
    json.dumps(actual)  # Raster data must stay outside persisted judgment detail.
    assert not (tmp_path / "after").exists()
    detection_count = len(calls)
    if jobs:
        assert actual["visuals"][0]["pending"] is True
    _flush_within_spec_visual_jobs(jobs)
    assert jobs == []
    assert len(calls) == detection_count  # Saving must not repeat dot detection.
    assert _without_visual_metadata(actual) == _without_visual_metadata(expected)
    assert len(actual["visuals"]) == len(expected["visuals"])
    for old, new in zip(expected["visuals"], actual["visuals"]):
        assert {k: v for k, v in old.items() if k != "urls"} == {k: v for k, v in new.items() if k != "urls"}
        assert old["urls"].keys() == new["urls"].keys()
        for key in old["urls"]:
            old_image = cv2.imread(str(tmp_path / "before" / Path(old["urls"][key]).name), cv2.IMREAD_UNCHANGED)
            new_image = cv2.imread(str(tmp_path / "after" / Path(new["urls"][key]).name), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(new_image, old_image)


def test_deferred_visual_failure_does_not_change_judgment(tmp_path, monkeypatch):
    path = tmp_path / "W0F00000.png"
    _write_black_dot_image(path, [(48, 48)])
    jobs = []
    result = _evaluate_within_spec_suggestion_detail(
        _detail(path), _rules(), visual_output_dir=tmp_path / "visuals",
        visual_url_prefix="/visuals", deferred_visual_jobs=jobs,
    )
    expected = _without_visual_metadata(result)
    def fail(**kwargs):
        raise OSError("disk unavailable")
    monkeypatch.setattr("capi_web._save_within_spec_dot_visuals", fail)
    _flush_within_spec_visual_jobs(jobs)
    assert not jobs
    assert _without_visual_metadata(result) == expected
    assert result["visuals"][0] == {"error": "disk unavailable"}


def test_within_spec_detail_saves_visuals_and_panel_totals(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    visual_dir = tmp_path / "visuals"
    _write_black_dot_image(image_path, [(48, 48)])

    detail = _evaluate_within_spec_suggestion_detail(
        _detail(image_path),
        _rules(),
        visual_output_dir=visual_dir,
        visual_url_prefix="/heatmaps/test/within_spec",
    )

    assert detail["suggestion"] is not None
    assert detail["panel_summary"]["total_dot_count"] == 1
    assert detail["panel_totals"][0]["dot_type"] == "black_dot"
    assert detail["parameter_snapshot"]["matched_machine_key"] == "default"
    assert detail["parameter_snapshot"]["dot_detection"]["effective"]["diff_threshold"] == 8
    assert detail["parameter_snapshot"]["preprocess"]["params"]["kernel_size"] == 7
    assert detail["parameter_snapshot"]["screen_rules_used"]["W0F00000"]["black_dot"]["area_threshold_mm"] == 0.3
    assert detail["parameter_snapshot"]["full_rules"]["default"]["dot_detection"]["size_metric"] == "bbox_max"
    assert "W0F00000 白點　規則未啟用" in detail["panel_summary"]["dot_detection_lines"]
    assert detail["visuals"][0]["urls"]["overlay_url"].startswith("/heatmaps/test/within_spec/")
    assert any(p.name.endswith("_overlay.png") for p in visual_dir.iterdir())


def test_within_spec_rejects_aoi_ng_tile_when_dot_detector_misses(tmp_path):
    image_path = tmp_path / "WGF50500.png"
    visual_dir = tmp_path / "visuals"
    image = np.full((64, 128, 3), 128, dtype=np.uint8)
    cv2.circle(image, (96, 32), 3, (60, 60, 60), -1)
    cv2.imwrite(str(image_path), image)

    rules = _rules(screen_limit=2, tile_limit=1, white_enabled=True)
    rules["default"]["screens"]["WGF50500"] = rules["default"]["screens"].pop("W0F00000")
    detail = {
        "model_id": "GN156HRAAPF0S",
        "images": [
            {
                "image_name": "WGF50500.png",
                "image_path": str(image_path),
                "tiles": [
                    {
                        "tile_id": 0,
                        "x": 0,
                        "y": 0,
                        "width": 64,
                        "height": 64,
                        "is_anomaly": 1,
                        "is_dust": 0,
                        "is_bomb": 0,
                        "is_exclude_zone": 0,
                        "scratch_filtered": 0,
                        "is_aoi_coord": 1,
                        "aoi_defect_code": "C1111",
                        "aoi_product_x": 1444,
                        "aoi_product_y": 724,
                        "aoi_image_x": 32,
                        "aoi_image_y": 32,
                    },
                    {
                        "tile_id": 1,
                        "x": 64,
                        "y": 0,
                        "width": 64,
                        "height": 64,
                        "is_anomaly": 1,
                        "is_dust": 0,
                        "is_bomb": 0,
                        "is_exclude_zone": 0,
                        "scratch_filtered": 0,
                        "is_aoi_coord": 1,
                        "aoi_defect_code": "C1111",
                        "aoi_product_x": 1545,
                        "aoi_product_y": 933,
                        "aoi_image_x": 96,
                        "aoi_image_y": 32,
                    },
                ],
            }
        ],
    }

    result = _evaluate_within_spec_suggestion_detail(
        detail,
        rules,
        visual_output_dir=visual_dir,
        visual_url_prefix="/heatmaps/test/within_spec",
    )

    assert result["suggestion"] is None
    assert result["panel_summary"]["target_tile_count"] == 2
    assert result["panel_summary"]["evaluated_tile_count"] == 1
    assert result["panel_summary"]["total_dot_count"] == 1
    assert result["panel_summary"]["fallback_count"] == 0
    assert result["panel_summary"]["missed_dot_tile_count"] == 1
    assert result["missed_dot_tiles"][0]["screen"] == "WGF50500"
    assert result["missed_dot_tiles"][0]["tile_id"] == 0
    assert result["missed_dot_tiles"][0]["is_aoi_coord"] is True
    assert result["panel_totals"][0]["screen"] == "WGF50500"
    assert result["panel_totals"][0]["total_count"] == 1
    assert result["matches"][0]["screen_count"] == 1
    assert any(
        step["message"] == "tile 點偵測未命中：不符合規格內"
        for step in result["steps"]
    )
    assert any(
        step["message"] == "點偵測未命中：不建議規格內"
        for step in result["steps"]
    )


def test_within_spec_counts_dust_mask_candidate_as_zero_point(tmp_path):
    image_path = tmp_path / "WGF50500.png"
    visual_dir = tmp_path / "visuals"
    image = np.full((64, 64, 3), 128, dtype=np.uint8)
    cv2.circle(image, (32, 32), 3, (60, 60, 60), -1)
    cv2.imwrite(str(image_path), image)

    dust_mask = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(dust_mask, (32, 32), 7, 255, -1)

    rules = _rules(screen_limit=2, tile_limit=1, white_enabled=True)
    rules["default"]["screens"]["WGF50500"] = rules["default"]["screens"].pop("W0F00000")
    detail = {
        "model_id": "GN156HRAAPF0S",
        "images": [
            {
                "image_name": "WGF50500.png",
                "image_path": str(image_path),
                "tiles": [
                    {
                        "tile_id": 0,
                        "x": 0,
                        "y": 0,
                        "width": 64,
                        "height": 64,
                        "is_anomaly": 1,
                        "is_dust": 0,
                        "is_bomb": 0,
                        "is_exclude_zone": 0,
                        "scratch_filtered": 0,
                        "is_aoi_coord": 1,
                        "aoi_defect_code": "C1111",
                        "aoi_product_x": 704,
                        "aoi_product_y": 120,
                        "aoi_image_x": 32,
                        "aoi_image_y": 32,
                        "_runtime_dust_mask": dust_mask,
                    },
                ],
            }
        ],
    }

    result = _evaluate_within_spec_suggestion_detail(
        detail,
        rules,
        visual_output_dir=visual_dir,
        visual_url_prefix="/visuals",
    )

    assert result["suggestion"] is not None
    assert result["panel_summary"]["target_tile_count"] == 1
    assert result["panel_summary"]["evaluated_tile_count"] == 1
    assert result["panel_summary"]["total_dot_count"] == 0
    assert result["panel_summary"]["missed_dot_tile_count"] == 0
    assert result["panel_summary"]["candidate_summary"]["raw_candidate_count"] == 1
    assert result["panel_summary"]["candidate_summary"]["final_candidate_count"] == 0
    assert result["panel_summary"]["candidate_summary"]["dust_mask_filtered_count"] == 1
    assert result["panel_totals"][0]["total_count"] == 0
    assert result["panel_totals"][0]["within"] is True
    assert any(
        step["message"] == "tile 點候選皆落在灰塵遮罩：以 0 點納入 Panel 判定"
        for step in result["steps"]
    )
    assert not any(
        step["message"] == "tile 點偵測未命中：不符合規格內"
        for step in result["steps"]
    )
    rejected_step = next(
        step for step in result["steps"]
        if step["message"] == "點候選被過濾" and step["tile_id"] == 0
    )
    assert rejected_step["rejected"]["black_dot"][0]["reason"] == "dust_mask_overlap"
    assert rejected_step["rejected"]["black_dot"][0]["center_in_dust"] is True
    dust_visual = next(visual for visual in result["visuals"] if visual["tile_id"] == 0)
    assert dust_visual["dust_mask_filtered_count"] == 1
    urls = dust_visual["urls"]
    assert urls["dust_mask_url"].endswith("_dust_mask.png")
    assert urls["dust_overlay_url"].endswith("_dust_overlay.png")
    assert (visual_dir / Path(urls["dust_mask_url"]).name).is_file()
    assert (visual_dir / Path(urls["dust_overlay_url"]).name).is_file()


@pytest.mark.parametrize(("model_id", "threshold_percent", "expected_count", "deferred"), [
    ("UNKNOWN", 25, 0, False), ("MODEL_A", 50, 1, False), ("MODEL_A", 50, 1, True),
])
def test_within_spec_dust_threshold_applies_to_panel_and_visuals(
    tmp_path, model_id, threshold_percent, expected_count, deferred,
):
    path = tmp_path / "W0F00000.png"
    _write_black_dot_image(path, [(32, 48), (64, 48)])
    detail = _detail(path, model_id=model_id)
    mask = np.zeros((96, 96), dtype=np.uint8)
    mask[:, :32] = 255  # Partial coverage of the first dot, excluding its center.
    mask[48, 64] = 255  # Only the center of the second dot is covered.
    detail["images"][0]["tiles"][0]["_runtime_dust_mask"] = mask
    rules = _rules(screen_limit=0)
    rules["MODEL_A"] = _rules(screen_limit=0)["default"]
    rules["MODEL_A"]["dot_detection"]["dust_mask_overlap_threshold_percent"] = 50
    jobs = [] if deferred else None

    result = _evaluate_within_spec_suggestion_detail(
        detail, rules, visual_output_dir=tmp_path, visual_url_prefix="/visuals", deferred_visual_jobs=jobs,
    )
    if deferred:
        _flush_within_spec_visual_jobs(jobs)

    assert result["panel_totals"][0]["total_count"] == expected_count
    assert result["panel_totals"][0]["within"] is (expected_count == 0)
    assert result["visuals"][0]["count"] == expected_count
    assert result["visuals"][0]["dust_mask_filtered_count"] == 2 - expected_count
    effective = result["parameter_snapshot"]["dot_detection"]["effective"]
    assert effective["dust_mask_overlap_threshold_percent"] == threshold_percent
    rejected = next(step["rejected"]["black_dot"] for step in result["steps"] if "rejected" in step)
    assert any(dot["center_in_dust"] and dot["dust_overlap_ratio"] < 0.25 for dot in rejected)
    assert all(dot["dust_mask_overlap_threshold_percent"] == threshold_percent for dot in rejected)


@pytest.mark.parametrize("deferred", [False, True])
def test_within_spec_keeps_unmeasured_aoi_shadow_ng_after_dust_filter(tmp_path, deferred):
    # Same geometry as the reported failure: a low-contrast shadow and a
    # separate compact dust dot. The model peak is in source-image coordinates.
    path = tmp_path / "W0F00000.png"
    y, x = np.indices((96, 144))
    shadow = 2 * np.exp(-((x - 72)**2 + (y - 48)**2) / (2 * 9**2))
    image = np.rint(128 - shadow).astype(np.uint8)
    cv2.circle(image, (96, 29), 3, 60, -1)
    cv2.imwrite(str(path), image)
    detail = _with_aoi_roi(_detail(path), (12, 12, 84, 84))
    tile = detail["images"][0]["tiles"][0]
    tile.update(x=24, tile_id=0)
    mask = np.zeros((96, 96), dtype=np.uint8)
    cv2.circle(mask, (72, 29), 7, 255, -1)
    tile["_runtime_dust_mask"] = mask
    context = json.loads(tile["decision_context"])
    context["aoi_dust_residual"] = {
        "status": "remaining", "reason": "residual_score_at_or_above_threshold",
        "remaining_image_xy": [72, 48],
    }
    tile["decision_context"] = json.dumps(context)
    rules = _rules()
    rules["default"]["dot_detection"]["diff_threshold"] = 3
    jobs = [] if deferred else None
    result = _evaluate_within_spec_suggestion_detail(
        detail, rules, visual_output_dir=tmp_path, visual_url_prefix="/visuals", deferred_visual_jobs=jobs,
    )
    if deferred:
        _flush_within_spec_visual_jobs(jobs)
    assert result["candidate_summary"]["dust_mask_filtered_count"] == 1
    assert result["candidate_summary"]["final_candidate_count"] == 0
    assert result["panel_totals"] == []
    assert result["suggestion"] is None
    assert result["missed_dot_tiles"][0]["aoi_dust_residual"]["peak_crop_xy"] == [48, 48]
    assert "未量到殘留位置" in _format_within_spec_panel_summary(result)
    visual = result["visuals"][0]
    assert "保留 NG" in visual["unmeasured_residual_reason"]
    overlay = cv2.imread(str(tmp_path / Path(visual["urls"]["dust_overlay_url"]).name))
    assert tuple(overlay[24 + 48, 48 + 8]) == (0, 0, 255)


def test_aoi_peak_tolerance_uses_only_measured_component_pixels():
    mask = np.zeros((12, 12), np.uint8)
    mask[3, 2] = 255
    mask[4:7, 1:4] = 255
    mask[6:8, 9:11] = 255  # A filtered component still present in the raw mask.
    measured_dot = {"x": 1, "y": 3, "w": 3, "h": 4, "area_px": 10, "size_mm": 0.151}
    detected = {"mask": mask, "candidates": [measured_dot]}

    # The rightmost measured pixel on row 6 is x=3. On row 3 it is only x=2.
    peaks = [[4, 6], [5, 6], [4, 7], [5, 3], [6, 6], [9, 6], None]
    assert _unmeasured_aoi_peaks(detected, peaks) == [[5, 3], [6, 6], [9, 6], None]


@pytest.mark.parametrize(("status", "peak", "can_pass"), [
    ("remaining", [48, 48], True),   # Measured dot at the residual peak, within spec.
    ("remaining", [54, 48], True),   # Two pixels from the measured edge.
    ("remaining", [42, 42], False),  # A different in-spec dot cannot explain the peak.
    ("remaining", None, False),
    ("unconfirmed", None, False),
    ("clear", None, True),
])
def test_within_spec_checks_residual_against_measured_dot(tmp_path, status, peak, can_pass):
    path = tmp_path / "W0F00000.png"
    _write_black_dot_image(path, [(48, 48)])
    detail = _with_aoi_roi(_detail(path))
    tile = detail["images"][0]["tiles"][0]
    # Even a second, fully measured tile cannot clear an unexplained peak.
    detail["images"][0]["tiles"].append(dict(tile, tile_id=1))
    tile["decision_context"] = dict(json.loads(tile["decision_context"]),
                                    aoi_dust_residual={"status": status, "remaining_image_xy": peak})
    result = _evaluate_within_spec_suggestion_detail(detail, _rules(screen_limit=2))
    assert (result["suggestion"] is not None) is can_pass
    assert result["panel_summary"]["missed_dot_tile_count"] == int(not can_pass)
    assert result["panel_totals"][0]["within"] is True


def test_within_spec_residual_inside_configured_no_detect_zone(tmp_path):
    path = tmp_path / "W0F00000.png"
    _write_black_dot_image(path, [(48, 48)])
    detail = _with_aoi_roi(_detail(path))
    image = detail["images"][0]
    image["mark_bbox"] = "38,38,5,5"
    image["within_spec_no_detect"] = {"mark_padding_px": 0}
    tile = image["tiles"][0]
    tile["decision_context"] = dict(json.loads(tile["decision_context"]),
                                    aoi_dust_residual={"status": "remaining", "remaining_image_xy": [40, 40]})
    result = _evaluate_within_spec_suggestion_detail(detail, _rules())
    assert result["suggestion"] is not None
    assert result["panel_totals"][0]["total_count"] == 1


@pytest.mark.parametrize(("dust_centers", "missing"), [
    ([(32, 32), (64, 64)], [[32, 32], [64, 64]]),
    ([(64, 64)], [[64, 64]]),
    ([], []),
])
def test_within_spec_measures_each_final_aoi_real_region(tmp_path, dust_centers, missing):
    from types import SimpleNamespace
    from capi_tile_diagnostics import tile_decision_context

    path = tmp_path / "W0F00000.png"
    image = np.full((96, 112), 128, np.uint8)
    for center in [(48, 32), (80, 64)]:
        cv2.circle(image, center, 3, 60, -1)
    cv2.imwrite(str(path), image)
    detail = _with_aoi_roi(_detail(path), (12, 12, 84, 84))
    tile = detail["images"][0]["tiles"][0]
    tile.update(x=16, tile_id=0)
    native = SimpleNamespace(
        x=16, y=0, width=96, height=96, decision_context=json.loads(tile["decision_context"]),
        dust_heatmap_binary=np.zeros((48, 48), np.uint8),
        dust_region_details=[
            {"peak_yx": (16, 16), "is_dust": False},
            {"peak_yx": (12, 30), "is_dust": True},
            {"peak_yx": (33, 35), "real_feature_peak_yx": (32, 32), "is_dust": False},
        ],
    )
    tile["decision_context"] = json.dumps(tile_decision_context(native))
    mask = np.zeros((96, 96), dtype=np.uint8)
    for center in dust_centers:
        cv2.circle(mask, center, 7, 255, -1)
    tile["_runtime_dust_mask"] = mask
    result = _evaluate_within_spec_suggestion_detail(detail, _rules(screen_limit=2, tile_limit=2))
    assert result["candidate_summary"]["raw_candidate_count"] == 2
    assert result["candidate_summary"]["dust_mask_filtered_count"] == len(dust_centers)
    assert (result["suggestion"] is None) == bool(missing)
    if missing:
        regions = result["missed_dot_tiles"][0]["aoi_real_regions"]
        assert regions["peaks_image_xy"] == [[48, 32], [80, 64]]
        assert regions["unmeasured_crop_xy"] == missing
        summary = _format_within_spec_panel_summary(result)
        if len(missing) == 2:
            assert "PatchCore 熱圖峰值（2 處）與規格內找點未重疊，保留 NG" in summary
        else:
            assert "PatchCore 2 個熱圖峰值中有 1 個未與規格內找點重疊，保留 NG" in summary
    else:
        assert result["panel_totals"][0]["total_count"] == 2


def test_within_spec_historical_real_regions_do_not_share_one_saved_peak(tmp_path):
    path = tmp_path / "W0F00000.png"
    _write_black_dot_image(path, [(48, 48)])
    detail = _with_aoi_roi(_detail(path))
    tile = detail["images"][0]["tiles"][0]
    tile.update(tile_id=0, peak_x=48, peak_y=48,
                dust_detail_text="LOW_COV_FEATURE: 0dust+0real PER_REGION: 2real+0dust -> REAL_NG")
    result = _evaluate_within_spec_suggestion_detail(detail, _rules())
    assert result["suggestion"] is None
    assert result["missed_dot_tiles"][0]["aoi_real_regions"]["unmeasured_crop_xy"] == [None]


@pytest.mark.parametrize("record_mode", ["real_regions", "legacy_core_outside_zero_overlap", "legacy_core_outside_no_text"])
@pytest.mark.parametrize(("threshold_mm", "peak_xy", "expected_outcome"), [
    (0.35, [48, 48], "within_spec"),
    (0.05, [48, 48], "over_spec"),
    (0.35, [54, 48], "within_spec"),  # The measured dot ends at x=52.
    (0.05, [54, 48], "over_spec"),
    (0.35, [24, 24], "unmeasured"),
])
def test_within_spec_grid_real_defect_evaluates_measured_dot_instead_of_dust_unconfirmed(
    tmp_path, record_mode, threshold_mm, peak_xy, expected_outcome,
):
    path = tmp_path / "W0F00000.png"
    _write_black_dot_image(path, [(48, 48)])
    detail = _with_aoi_roi(_detail(path), (12, 12, 84, 84))
    tile = detail["images"][0]["tiles"][0]
    tile.update(tile_id=0, peak_x=peak_xy[0], peak_y=peak_xy[1])
    context = json.loads(tile["decision_context"])
    if record_mode == "real_regions":
        context["aoi_real_regions"] = {"count": 1, "peaks_image_xy": [peak_xy]}
        tile["dust_detail_text"] = "PER_REGION: 1real+0dust -> REAL_NG"
    else:
        context["aoi_dust_residual"] = {
            "method": "grid_original_roi",
            "status": "unconfirmed",
            "reason": "core_outside_precise_dust",
            "core_pixels": 462,
            "dust_overlap_pixels": 0,
            "peak_crop_xy": None,
        }
        if record_mode == "legacy_core_outside_zero_overlap":
            tile["dust_detail_text"] = (
                "PER_REGION: 1real+0dust -> REAL_NG "
                "GRID_ORIGINAL_ROI: unconfirmed core_outside_precise_dust core=0/462 -> KEEP_NG"
            )
    tile["decision_context"] = json.dumps(context)

    result = _evaluate_within_spec_suggestion_detail(detail, _rules(threshold_mm=threshold_mm))
    assert not any("Pixel Grid 灰塵證據不足" in step.get("message", "") for step in result["steps"])
    if expected_outcome == "within_spec":
        assert result["suggestion"] is not None
        assert result["panel_summary"]["evaluated_tile_count"] == 1
        assert result["panel_summary"]["missed_dot_tile_count"] == 0
        assert result["panel_totals"][0]["within"] is True
    elif expected_outcome == "over_spec":
        assert result["suggestion"] is None
        assert result["panel_summary"]["evaluated_tile_count"] == 1
        assert result["panel_summary"]["missed_dot_tile_count"] == 0
        assert result["panel_totals"][0]["within"] is False
    else:
        assert result["suggestion"] is None
        assert result["panel_summary"]["evaluated_tile_count"] == 0
        assert result["panel_summary"]["missed_dot_tile_count"] == 1
        assert "PatchCore 熱圖峰值（1 處）與規格內找點未重疊，保留 NG" in _format_within_spec_panel_summary(result)


@pytest.mark.parametrize(("tolerance_px", "can_pass"), [
    (2, False),
    (12, True),
])
def test_within_spec_custom_aoi_peak_tolerance_px(tmp_path, tolerance_px, can_pass):
    path = tmp_path / "W0F00000.png"
    _write_black_dot_image(path, [(48, 48)])
    detail = _with_aoi_roi(_detail(path), (12, 12, 84, 84))
    tile = detail["images"][0]["tiles"][0]
    tile["decision_context"] = json.dumps(dict(
        json.loads(tile["decision_context"]),
        aoi_real_regions={"count": 1, "peaks_image_xy": [[58, 48]]},
    ))
    rules = _rules()
    rules["default"]["dot_detection"]["aoi_peak_tolerance_px"] = tolerance_px
    result = _evaluate_within_spec_suggestion_detail(detail, rules)
    assert result["parameter_snapshot"]["dot_detection"]["effective"]["aoi_peak_tolerance_px"] == tolerance_px
    assert (result["suggestion"] is not None) is can_pass


def test_within_spec_grid_partial_dust_overlap_still_blocks_as_unconfirmed(tmp_path):
    path = tmp_path / "W0F00000.png"
    _write_black_dot_image(path, [(48, 48)])
    detail = _with_aoi_roi(_detail(path), (12, 12, 84, 84))
    tile = detail["images"][0]["tiles"][0]
    tile.update(
        tile_id=0,
        peak_x=48,
        peak_y=48,
        dust_detail_text="PER_REGION: 0real+1dust -> DUST GRID_ORIGINAL_ROI: unconfirmed core_outside_precise_dust core=120/462 -> KEEP_NG",
    )
    context = json.loads(tile["decision_context"])
    context["aoi_dust_residual"] = {
        "method": "grid_original_roi",
        "status": "unconfirmed",
        "reason": "core_outside_precise_dust",
        "core_pixels": 462,
        "dust_overlap_pixels": 120,
    }
    tile["decision_context"] = json.dumps(context)

    result = _evaluate_within_spec_suggestion_detail(detail, _rules(threshold_mm=0.35))
    assert result["suggestion"] is None
    assert result["panel_summary"]["evaluated_tile_count"] == 0
    assert result["panel_summary"]["missed_dot_tile_count"] == 1
    assert any(step["message"] == "Pixel Grid 灰塵證據不足，保留 NG" for step in result["steps"])


def test_within_spec_ignores_dot_candidate_inside_mark_bbox(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    visual_dir = tmp_path / "visuals"
    _write_black_dot_image(image_path, [(48, 48)])

    detail = _detail(image_path)
    detail["images"][0]["mark_bbox"] = "40,40,20,20"
    detail["images"][0]["within_spec_no_detect"] = {"mark_padding_px": 0}

    result = _evaluate_within_spec_suggestion_detail(
        detail,
        _rules(),
        visual_output_dir=visual_dir,
        visual_url_prefix="/visuals",
    )

    assert result["suggestion"] is None
    assert result["panel_summary"]["target_tile_count"] == 1
    assert result["panel_summary"]["evaluated_tile_count"] == 0
    assert result["panel_summary"]["missed_dot_tile_count"] == 0
    assert result["panel_summary"]["candidate_summary"]["raw_candidate_count"] == 1
    assert result["panel_summary"]["candidate_summary"]["final_candidate_count"] == 0
    assert result["panel_summary"]["candidate_summary"]["no_detect_mask_filtered_count"] == 1
    assert result["skipped_tiles"]["no_detect_mask"] == 1
    assert any(
        step["message"] == "tile 點候選落在 MARK/不檢測區：略過規格內判定"
        for step in result["steps"]
    )
    visual = result["visuals"][0]
    assert visual["no_detect_mask_filtered_count"] == 1
    assert "no_detect_mask_url" in visual["urls"]
    assert "no_detect_overlay_url" in visual["urls"]
    assert (visual_dir / Path(visual["urls"]["no_detect_mask_url"]).name).is_file()
    assert (visual_dir / Path(visual["urls"]["no_detect_overlay_url"]).name).is_file()


def test_within_spec_all_zero_runtime_dust_mask_does_not_break_visuals(tmp_path):
    image_path = tmp_path / "WGF50500.png"
    visual_dir = tmp_path / "visuals"
    image = np.full((64, 64, 3), 128, dtype=np.uint8)
    cv2.circle(image, (32, 32), 3, (60, 60, 60), -1)
    cv2.imwrite(str(image_path), image)

    rules = _rules(screen_limit=1, tile_limit=1, white_enabled=True)
    rules["default"]["screens"]["WGF50500"] = rules["default"]["screens"].pop("W0F00000")
    detail = {
        "model_id": "GN156HRAAPF0S",
        "images": [
            {
                "image_name": "WGF50500.png",
                "image_path": str(image_path),
                "tiles": [
                    {
                        "tile_id": 0,
                        "x": 0,
                        "y": 0,
                        "width": 64,
                        "height": 64,
                        "is_anomaly": 1,
                        "is_dust": 0,
                        "is_bomb": 0,
                        "is_exclude_zone": 0,
                        "scratch_filtered": 0,
                        "is_aoi_coord": 1,
                        "aoi_defect_code": "C1111",
                        "aoi_product_x": 704,
                        "aoi_product_y": 120,
                        "aoi_image_x": 32,
                        "aoi_image_y": 32,
                        "_runtime_dust_mask": np.zeros((64, 64), dtype=np.uint8),
                    },
                ],
            }
        ],
    }

    result = _evaluate_within_spec_suggestion_detail(
        detail,
        rules,
        visual_output_dir=visual_dir,
        visual_url_prefix="/visuals",
    )

    assert result["panel_summary"]["evaluated_tile_count"] == 1
    assert result["panel_summary"]["total_dot_count"] == 1
    visual = result["visuals"][0]
    assert visual["dust_mask_filtered_count"] == 0
    urls = visual["urls"]
    assert urls["dust_mask_url"].endswith("_dust_mask.png")
    assert urls["dust_overlay_url"].endswith("_dust_overlay.png")
    assert (visual_dir / Path(urls["dust_mask_url"]).name).is_file()
    assert (visual_dir / Path(urls["dust_overlay_url"]).name).is_file()


def test_within_spec_no_detect_zone_filters_non_dot_residue_rejections(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    image = np.full((128, 128, 3), 128, dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (127, 5), (60, 60, 60), -1)
    cv2.circle(image, (64, 64), 3, (60, 60, 60), -1)
    cv2.imwrite(str(image_path), image)

    detail = _detail(image_path, tile_size=128)
    detail["images"][0]["tiles"][0]["tile_id"] = 0
    detail["images"][0]["within_spec_no_detect"] = {
        "cv_edge_exclude_zones": [
            {"enabled": True, "x": 0, "y": 0, "w": 128, "h": 8},
        ],
    }

    rules = _rules(screen_limit=1, tile_limit=1, threshold_mm=0.5, segmentation_method="hysteresis")
    rules["default"]["dot_detection"]["max_area_px"] = 50000

    result = _evaluate_within_spec_suggestion_detail(
        detail,
        rules,
        visual_output_dir=tmp_path / "visuals",
        visual_url_prefix="/visuals",
    )

    assert result["suggestion"] is not None
    assert result["panel_summary"]["non_dot_residue_count"] == 0
    rejected_step = next(
        step for step in result["steps"]
        if step["message"] == "點候選被過濾" and step["tile_id"] == 0
    )
    no_detect_rejections = [
        item for item in rejected_step["rejected"]["black_dot"]
        if item["reason"] == "no_detect_mask_overlap"
    ]
    assert any(item.get("source_reason") == "aspect_ratio_below_min" for item in no_detect_rejections)
    assert result["visuals"][0]["no_detect_mask_filtered_rejected_count"] >= 1
    assert "no_detect_mask_url" in result["visuals"][0]["urls"]


def test_within_spec_rejects_large_non_dot_residue(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    image = np.full((128, 128, 3), 128, dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (127, 5), (60, 60, 60), -1)
    cv2.circle(image, (64, 64), 3, (60, 60, 60), -1)
    cv2.imwrite(str(image_path), image)

    rules = _rules(screen_limit=2, tile_limit=1, threshold_mm=0.5, segmentation_method="hysteresis")
    rules["default"]["dot_detection"]["max_area_px"] = 50000

    detail = _evaluate_within_spec_suggestion_detail(
        _detail(image_path, tile_size=128),
        rules,
        visual_output_dir=tmp_path / "visuals",
        visual_url_prefix="/visuals",
    )

    assert detail["suggestion"] is None
    assert detail["panel_totals"][0]["within"] is True
    assert detail["panel_summary"]["non_dot_residue_count"] == 1
    residue = detail["non_dot_residues"][0]
    assert residue["screen"] == "W0F00000"
    assert residue["reason"] == "aspect_ratio_below_min"
    assert residue["area_px"] >= 500
    assert residue["long_side_px"] >= 80
    assert detail["visuals"][0]["non_dot_residues"][0]["reason"] == "aspect_ratio_below_min"
    assert detail["visuals"][0]["thresholds"]["hysteresis_selected_group"] in (1, 2)
    classified_step = next(
        step for step in detail["steps"]
        if step["message"] == "tile 點類分類完成"
    )
    assert "hysteresis_group2_attempted" in classified_step["detection"]["black_dot"]["thresholds"]
    overlay_name = Path(detail["visuals"][0]["urls"]["overlay_url"]).name
    overlay = cv2.imread(str(tmp_path / "visuals" / overlay_name))
    assert overlay is not None
    red_pixels = (overlay[:, :, 2] > 180) & (overlay[:, :, 1] < 80) & (overlay[:, :, 0] < 80)
    assert int(red_pixels.sum()) > 0
    summary = _format_within_spec_panel_summary(detail)
    assert "非點狀殘留" in summary
    assert "結果=NG" in summary
    assert any(
        step["message"] == "非點狀殘留命中：不建議規格內"
        for step in detail["steps"]
    )


def test_within_spec_dust_mask_filters_non_dot_residue_rejections(tmp_path):
    image_path = tmp_path / "W0F00000.png"
    image = np.full((128, 128, 3), 128, dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (127, 5), (60, 60, 60), -1)
    cv2.circle(image, (64, 64), 3, (60, 60, 60), -1)
    cv2.imwrite(str(image_path), image)

    dust_mask = np.zeros((128, 128), dtype=np.uint8)
    dust_mask[0:8, :] = 255

    detail = _detail(image_path, tile_size=128)
    detail["images"][0]["tiles"][0]["tile_id"] = 0
    detail["images"][0]["tiles"][0]["_runtime_dust_mask"] = dust_mask

    rules = _rules(screen_limit=1, tile_limit=1, threshold_mm=0.5, segmentation_method="hysteresis")
    rules["default"]["dot_detection"]["max_area_px"] = 50000

    result = _evaluate_within_spec_suggestion_detail(
        detail,
        rules,
        visual_output_dir=tmp_path / "visuals",
        visual_url_prefix="/visuals",
    )

    assert result["suggestion"] is not None
    assert result["panel_summary"]["non_dot_residue_count"] == 0
    rejected_step = next(
        step for step in result["steps"]
        if step["message"] == "點候選被過濾" and step["tile_id"] == 0
    )
    dust_rejections = [
        item for item in rejected_step["rejected"]["black_dot"]
        if item["reason"] == "dust_mask_overlap"
    ]
    assert any(item.get("source_reason") == "aspect_ratio_below_min" for item in dust_rejections)
    assert result["visuals"][0]["dust_mask_filtered_rejected_count"] >= 1
    assert "dust_mask_url" in result["visuals"][0]["urls"]


def test_dot_detection_hysteresis_expands_low_contrast_boundary():
    image = np.full((96, 96, 3), 128, dtype=np.uint8)
    cv2.circle(image, (48, 48), 9, (123, 123, 123), -1)
    cv2.circle(image, (48, 48), 3, (80, 80, 80), -1)

    strict = _detect_dot_components(
        image,
        polarity="black",
        diff_threshold=20,
        background_kernel=31,
        min_area=1,
        max_area=5000,
        morph_open=0,
        size_metric="bbox_max",
        unit_per_px=1.0,
        defect_threshold=0.0,
        include_visuals=False,
    )
    hysteresis = _detect_dot_components(
        image,
        polarity="black",
        diff_threshold=20,
        background_kernel=31,
        min_area=1,
        max_area=5000,
        morph_open=0,
        size_metric="bbox_max",
        unit_per_px=1.0,
        defect_threshold=0.0,
        segmentation_method="hysteresis",
        hysteresis_low_threshold=4,
        hysteresis_high_threshold=20,
        include_visuals=False,
    )

    assert strict["candidates"]
    assert hysteresis["candidates"]
    assert hysteresis["candidates"][0]["size_px"] > strict["candidates"][0]["size_px"]
    assert hysteresis["thresholds"]["hysteresis_low_threshold"] == 4
    assert hysteresis["thresholds"]["hysteresis_high_threshold"] == 20


def test_dot_detection_hysteresis_v2_switches_to_second_group_when_group1_empty():
    image = np.full((96, 96, 3), 128, dtype=np.uint8)
    cv2.circle(image, (48, 48), 6, (120, 120, 120), -1)

    detected = _detect_dot_components(
        image,
        polarity="black",
        diff_threshold=30,
        background_kernel=31,
        min_area=5,
        max_area=5000,
        morph_open=0,
        size_metric="bbox_max",
        unit_per_px=1.0,
        defect_threshold=0.0,
        segmentation_method="hysteresis",
        hysteresis_low_threshold=20,
        hysteresis_high_threshold=30,
        hysteresis_edge_width_percent=3.0,
        hysteresis_edge_extra_threshold=2,
        hysteresis_second_low_threshold=3,
        hysteresis_second_high_threshold=4,
        hysteresis_second_edge_width_percent=9.5,
        hysteresis_second_edge_extra_threshold=2,
        hysteresis_switch_count_threshold=5,
        hysteresis_second_max_count=5,
        hysteresis_edge_suppress_percent=0.0,
        include_visuals=False,
    )

    assert detected["candidates"]
    assert detected["candidates"][0]["polarity"] == "black"
    assert detected["thresholds"]["hysteresis_group1_count"] == 0
    assert detected["thresholds"]["hysteresis_group2_count"] >= 1
    assert detected["thresholds"]["hysteresis_selected_group"] == 2
    assert detected["thresholds"]["hysteresis_group2_attempted"] is True
    assert detected["thresholds"]["hysteresis_group2_adopted"] is True
    assert detected["thresholds"]["hysteresis_switch_reason"] == "group1_empty"
    assert detected["thresholds"]["hysteresis_group2_reject_reason"] == ""


def test_dot_detection_hysteresis_v2_records_second_group_reject_reason():
    image = np.full((128, 128, 3), 128, dtype=np.uint8)
    for center in ((24, 24), (64, 24), (104, 24), (24, 64), (64, 64), (104, 64)):
        cv2.circle(image, center, 5, (118, 118, 118), -1)

    detected = _detect_dot_components(
        image,
        polarity="black",
        diff_threshold=4,
        background_kernel=31,
        min_area=5,
        max_area=5000,
        morph_open=0,
        size_metric="bbox_max",
        unit_per_px=1.0,
        defect_threshold=0.0,
        segmentation_method="hysteresis",
        hysteresis_low_threshold=2,
        hysteresis_high_threshold=3,
        hysteresis_edge_width_percent=3.0,
        hysteresis_edge_extra_threshold=2,
        hysteresis_second_low_threshold=3,
        hysteresis_second_high_threshold=4,
        hysteresis_second_edge_width_percent=3.0,
        hysteresis_second_edge_extra_threshold=2,
        hysteresis_switch_count_threshold=2,
        hysteresis_second_max_count=1,
        hysteresis_edge_suppress_percent=0.0,
        include_visuals=False,
    )

    assert detected["thresholds"]["hysteresis_group1_count"] > 2
    assert detected["thresholds"]["hysteresis_group2_count"] > 1
    assert detected["thresholds"]["hysteresis_selected_group"] == 1
    assert detected["thresholds"]["hysteresis_group2_attempted"] is True
    assert detected["thresholds"]["hysteresis_group2_adopted"] is False
    assert detected["thresholds"]["hysteresis_switch_reason"] == "group1_count_above_switch"
    assert detected["thresholds"]["hysteresis_group2_reject_reason"] == "group2_count_above_max2"


def test_dot_detection_hysteresis_v2_switch_count_uses_filtered_candidates():
    image = np.full((128, 128, 3), 128, dtype=np.uint8)
    cv2.circle(image, (64, 64), 5, (105, 105, 105), -1)
    for y in (5, 30, 55, 80, 105):
        cv2.rectangle(image, (124, y), (127, min(127, y + 12)), (118, 118, 118), -1)

    detected = _detect_dot_components(
        image,
        polarity="black",
        diff_threshold=4,
        background_kernel=31,
        min_area=5,
        max_area=5000,
        morph_open=0,
        size_metric="bbox_max",
        unit_per_px=1.0,
        defect_threshold=0.0,
        min_aspect_ratio=0.45,
        edge_margin=8,
        segmentation_method="hysteresis",
        hysteresis_low_threshold=2,
        hysteresis_high_threshold=3,
        hysteresis_edge_width_percent=0.0,
        hysteresis_edge_extra_threshold=0,
        hysteresis_second_low_threshold=3,
        hysteresis_second_high_threshold=4,
        hysteresis_second_edge_width_percent=0.0,
        hysteresis_second_edge_extra_threshold=0,
        hysteresis_switch_count_threshold=0,
        hysteresis_second_max_count=1,
        hysteresis_edge_suppress_percent=0.0,
        include_visuals=False,
    )

    thresholds = detected["thresholds"]
    assert thresholds["hysteresis_group1_count"] == 1
    assert thresholds["hysteresis_group2_count"] == 1
    assert thresholds["hysteresis_selected_group"] == 2
    assert thresholds["hysteresis_group2_adopted"] is True
    assert len(detected["candidates"]) == 1
    assert detected["candidates"][0]["aspect_ratio"] == 1.0
    assert any(r["reason"] == "aspect_ratio_below_min" for r in detected["rejected_candidates"])


def test_dot_detection_morph_hat_expands_low_contrast_dark_dot():
    image = np.full((96, 96, 3), 128, dtype=np.uint8)
    cv2.circle(image, (48, 48), 9, (123, 123, 123), -1)
    cv2.circle(image, (48, 48), 3, (80, 80, 80), -1)

    strict = _detect_dot_components(
        image,
        polarity="black",
        diff_threshold=20,
        background_kernel=31,
        min_area=1,
        max_area=5000,
        morph_open=0,
        size_metric="bbox_max",
        unit_per_px=1.0,
        defect_threshold=0.0,
        include_visuals=False,
    )
    morph_hat = _detect_dot_components(
        image,
        polarity="black",
        diff_threshold=20,
        background_kernel=31,
        min_area=1,
        max_area=5000,
        morph_open=0,
        size_metric="bbox_max",
        unit_per_px=1.0,
        defect_threshold=0.0,
        segmentation_method="morph_hat",
        hysteresis_low_threshold=4,
        hysteresis_high_threshold=20,
        include_visuals=False,
    )

    assert strict["candidates"]
    assert morph_hat["segmentation_method"] == "morph_hat"
    assert morph_hat["candidates"]
    assert morph_hat["candidates"][0]["size_px"] > strict["candidates"][0]["size_px"]


def test_dot_detection_adaptive_mean_detects_low_contrast_black_and_white_dots():
    black_image = np.full((96, 96, 3), 128, dtype=np.uint8)
    white_image = np.full((96, 96, 3), 128, dtype=np.uint8)
    cv2.circle(black_image, (48, 48), 6, (120, 120, 120), -1)
    cv2.circle(white_image, (48, 48), 6, (136, 136, 136), -1)

    common = {
        "diff_threshold": 4,
        "background_kernel": 31,
        "min_area": 5,
        "max_area": 5000,
        "morph_open": 0,
        "size_metric": "bbox_max",
        "unit_per_px": 1.0,
        "defect_threshold": 0.0,
        "segmentation_method": "adaptive_mean",
        "include_visuals": False,
    }
    black = _detect_dot_components(black_image, polarity="black", **common)
    white = _detect_dot_components(white_image, polarity="white", **common)

    assert black["segmentation_method"] == "adaptive_mean"
    assert white["segmentation_method"] == "adaptive_mean"
    assert black["candidates"]
    assert white["candidates"]
    assert black["candidates"][0]["size_px"] >= 10
    assert white["candidates"][0]["size_px"] >= 10


def test_dot_detection_filters_line_and_edge_components():
    image = np.full((96, 96, 3), 128, dtype=np.uint8)
    cv2.rectangle(image, (0, 10), (2, 80), (60, 60, 60), -1)
    cv2.circle(image, (48, 48), 4, (60, 60, 60), -1)

    detected = _detect_dot_components(
        image,
        polarity="black",
        diff_threshold=20,
        background_kernel=31,
        min_area=1,
        max_area=5000,
        morph_open=0,
        size_metric="bbox_max",
        unit_per_px=1.0,
        defect_threshold=0.0,
        min_aspect_ratio=0.45,
        edge_margin=4,
        include_visuals=False,
    )

    assert len(detected["candidates"]) == 1
    candidate = detected["candidates"][0]
    assert 43 <= candidate["x"] <= 49
    assert candidate["aspect_ratio"] >= 0.45
    assert any(
        rejected["reason"] == "aspect_ratio_below_min"
        and rejected["x"] == 0
        for rejected in detected["rejected_candidates"]
    )


def test_white_halo_detection_measures_area_around_dark_seed():
    image = np.full((128, 128, 3), 80, dtype=np.uint8)
    cv2.circle(image, (64, 64), 28, (90, 90, 90), -1)
    cv2.circle(image, (64, 64), 3, (55, 55, 55), -1)

    halo = _detect_white_halo_components(
        image,
        diff_threshold=2,
        background_kernel=31,
        min_area=50,
        max_area=10000,
        morph_open=0,
        size_metric="bbox_max",
        unit_per_px=1.0,
        defect_threshold=0.0,
        min_aspect_ratio=0.25,
        edge_margin=4,
        include_visuals=False,
    )

    assert halo["segmentation_method"] == "halo"
    assert halo["candidates"]
    assert halo["candidates"][0]["size_px"] > 30


def test_dot_detection_auto_selects_white_halo_around_dark_seed():
    image = np.full((128, 128, 3), 80, dtype=np.uint8)
    cv2.circle(image, (64, 64), 28, (83, 83, 83), -1)
    cv2.circle(image, (64, 64), 3, (55, 55, 55), -1)

    auto = _detect_dot_components_auto(
        image,
        polarity="white",
        segmentation_method="auto",
        diff_threshold=4,
        background_kernel=31,
        min_area=20,
        max_area=10000,
        morph_open=0,
        size_metric="bbox_max",
        unit_per_px=1.0,
        defect_threshold=0.0,
        min_aspect_ratio=0.45,
        edge_margin=4,
        hysteresis_low_threshold=2,
        hysteresis_high_threshold=4,
        include_visuals=False,
    )

    assert auto["segmentation_method"] == "auto:halo"
    assert auto["candidates"]
    assert auto["candidates"][0]["size_px"] > 30
    assert any(item["segmentation_method"] == "halo" for item in auto["auto_candidates"])


def test_dot_detection_debug_auto_polarity_selects_white_halo():
    image = np.full((128, 128, 3), 80, dtype=np.uint8)
    cv2.circle(image, (64, 64), 28, (83, 83, 83), -1)
    cv2.circle(image, (64, 64), 3, (55, 55, 55), -1)

    detected = _detect_dot_components_debug_polarity(
        image,
        polarity="auto",
        segmentation_method="auto",
        diff_threshold=4,
        background_kernel=31,
        min_area=20,
        max_area=10000,
        morph_open=0,
        size_metric="bbox_max",
        unit_per_px=1.0,
        defect_threshold=0.0,
        min_aspect_ratio=0.45,
        edge_margin=4,
        hysteresis_low_threshold=2,
        hysteresis_high_threshold=4,
        include_visuals=False,
    )

    assert detected["detected_polarity"] == "white"
    assert detected["segmentation_method"] == "auto:white:halo"
    assert detected["candidates"]
    assert detected["candidates"][0]["polarity"] == "white"
    assert any(item["segmentation_method"] == "white:halo" for item in detected["auto_candidates"])


def test_dot_detection_debug_auto_keeps_rejected_candidates_from_nonwinning_polarity():
    image = np.full((128, 128, 3), 128, dtype=np.uint8)
    cv2.circle(image, (64, 64), 3, (60, 60, 60), -1)
    cv2.rectangle(image, (0, 0), (14, 59), (190, 190, 190), -1)

    detected = _detect_dot_components_debug_polarity(
        image,
        polarity="auto",
        segmentation_method="background_diff",
        diff_threshold=8,
        background_kernel=31,
        min_area=10,
        max_area=50000,
        morph_open=1,
        size_metric="bbox_diagonal",
        unit_per_px=0.02,
        defect_threshold=0.3,
        min_aspect_ratio=0.0,
        edge_margin=8,
        include_visuals=False,
    )

    assert detected["detected_polarity"] == "black"
    assert detected["candidates"][0]["polarity"] == "black"
    assert set(detected["polarity_results"]) == {"black", "white"}
    assert detected["polarity_results"]["black"]["detected_polarity"] == "black"
    assert detected["polarity_results"]["white"]["detected_polarity"] == "white"
    assert any(
        rejected["reason"] == "edge_margin"
        and rejected.get("source_polarity") == "white"
        and rejected.get("expected_polarity") == "white"
        for rejected in detected["rejected_candidates"]
    )


def test_within_spec_auto_visual_output_uses_heatmap_url(tmp_path):
    visual_dir, visual_prefix = _within_spec_auto_visual_output(str(tmp_path), "PANEL:001")

    assert visual_dir.parent.name == "within_spec_inference"
    assert visual_dir.name.startswith("PANEL_001_")
    assert visual_prefix.startswith("/heatmaps/within_spec_inference/PANEL_001_")


def test_within_spec_panel_summary_lists_all_screens():
    detail = {
        "panel_totals": [
            {
                "screen": "W0F00000",
                "dot_label": "黑點",
                "max_size_mm": 0.1952,
                "threshold_mm": 0.3,
                "total_count": 1,
                "screen_count_limit": 3,
                "max_tile_count": 1,
                "tile_count_threshold": 2,
                "within": True,
            },
            {
                "screen": "WGF50500",
                "dot_label": "黑點",
                "max_size_mm": 0.18,
                "threshold_mm": 0.3,
                "total_count": 1,
                "screen_count_limit": 3,
                "max_tile_count": 1,
                "tile_count_threshold": 2,
                "within": True,
            },
        ],
    }

    summary = _format_within_spec_panel_summary(detail)

    assert "W0F00000 黑點" in summary
    assert "WGF50500 黑點" in summary
    assert summary.count("結果=OK") == 2


def test_within_spec_panel_summary_shows_failed_comparison_operator():
    detail = {
        "panel_totals": [
            {
                "screen": "R0F00000",
                "dot_label": "黑點",
                "max_size_mm": 0.2817,
                "threshold_mm": 0.3,
                "total_count": 7,
                "screen_count_limit": 2,
                "max_tile_count": 7,
                "tile_count_threshold": 1,
                "within": False,
            },
        ],
    }

    summary = _format_within_spec_panel_summary(detail)

    assert "最大尺寸 0.2817mm <= 0.3000mm [OK]" in summary
    assert "畫面總點數 7 > 2 [NG]" in summary
    assert "單Tile最大點數 7 > 1 [NG]" in summary
    assert "結果=NG" in summary


def test_within_spec_inference_note_formats_panel_results_on_separate_lines():
    within_spec_info = {
        "converted": False,
        "status": "not_within_spec",
        "reason": "",
        "detail": {
            "rule_selection": {"matched_machine_key": "GN156HRAAPF0S"},
            "panel_summary": {"target_tile_count": 2, "evaluated_tile_count": 2},
            "panel_totals": [
                {
                    "screen": "W0F00000",
                    "dot_label": "黑點",
                    "max_size_mm": 0.2113,
                    "threshold_mm": 0.35,
                    "total_count": 1,
                    "screen_count_limit": 2,
                    "max_tile_count": 1,
                    "tile_count_threshold": 1,
                    "within": True,
                },
                {
                    "screen": "R0F00000",
                    "dot_label": "黑點",
                    "max_size_mm": 0.2817,
                    "threshold_mm": 0.35,
                    "total_count": 7,
                    "screen_count_limit": 2,
                    "max_tile_count": 7,
                    "tile_count_threshold": 1,
                    "within": False,
                },
            ],
        },
    }

    note = _format_within_spec_inference_note(within_spec_info, "http://example/within-spec-logs")
    lines = note.splitlines()

    assert lines[0] == "[WITHIN_SPEC_INFERENCE] 原始 AI=NG，已執行規格內檢查，結果=not_within_spec"
    assert lines[1] == "  matched_machine=GN156HRAAPF0S；target_tiles=2；evaluated_tiles=2"
    assert lines[2].startswith("  - W0F00000 黑點：")
    assert lines[3].startswith("  - R0F00000 黑點：")
    assert "畫面總點數 7 > 2 [NG]" in lines[3]
    assert lines[4] == "  明細：http://example/within-spec-logs"


def test_within_spec_inference_note_includes_missed_aoi_dot_tiles():
    within_spec_info = {
        "converted": False,
        "status": "not_within_spec",
        "reason": "",
        "detail": {
            "rule_selection": {"matched_machine_key": "GN156HRAAPF0S"},
            "panel_summary": {"target_tile_count": 3, "evaluated_tile_count": 2},
            "panel_totals": [
                {
                    "screen": "WGF50500",
                    "dot_label": "黑點",
                    "max_size_mm": 0.2347,
                    "threshold_mm": 0.3,
                    "total_count": 1,
                    "screen_count_limit": 2,
                    "max_tile_count": 1,
                    "tile_count_threshold": 1,
                    "within": True,
                },
            ],
            "missed_dot_tiles": [
                {
                    "screen": "WGF50500",
                    "tile_id": 0,
                    "is_aoi_coord": True,
                    "aoi_product_x": 704,
                    "aoi_product_y": 120,
                },
            ],
        },
    }

    note = _format_within_spec_inference_note(within_spec_info, "http://example/within-spec-logs")

    assert "[WITHIN_SPEC_INFERENCE]" in note
    assert "WGF50500 AOI點未檢出：數量 1 > 0 [NG]；tile 0 AOI(704,120)；結果=NG" in note


@pytest.mark.parametrize("profile,name,expected", [
    ("aapi", "T865PE91AK69W0F00000051331.tif", "W0F00000"),
    ("aapi", "overview_T865PE91AK69W0F00000051331.tif", "W0F00000"),
    ("aapi", "T865PE91AK69STANDARD051333.tif", "STANDARD"),
    ("aapi", "T865PE91AK69U0F00000051332.tif", "U0F00000"),
    ("aapi", "T865PE91AK69WGF25250051332.tif", "WGF25250"),
    ("aapi", "T865PE91AK69W0F00010051332.tif", "W0F00010"),
    ("capi", "W0F00000_001.png", "W0F00000"),
    ("capi", "U0F00000051332.tif", "U0F00000"),
])
def test_within_spec_uses_station_lighting(profile, name, expected):
    from capi_config import CAPIConfig
    from capi_station_adapter import create_station_adapter
    from capi_web import _within_spec_screen_code
    screens = CAPIConfig().within_spec_judgment_rules["default"]["screens"]
    assert _within_spec_screen_code(name, screens, create_station_adapter(profile)) == expected


def test_aapi_white_screen_does_not_release_using_standard_threshold(tmp_path):
    from copy import deepcopy
    from capi_station_adapter import create_station_adapter
    image_path = tmp_path / "T865PE91AK69W0F00000051331.png"
    _write_black_dot_image(image_path, [(48, 48)])
    detail = _detail(image_path)
    detail["images"][0]["image_name"] = image_path.name
    rules = _rules(threshold_mm=0.05)
    screens = rules["default"]["screens"]
    screens["STANDARD"] = deepcopy(screens["W0F00000"])
    screens["STANDARD"]["black_dot"]["area_threshold_mm"] = 0.3
    result = _evaluate_within_spec_suggestion_detail(
        detail, rules, station_adapter=create_station_adapter("aapi"),
    )
    assert result["evaluated_tile_count"] == 1
    assert result["panel_totals"][0]["screen"] == "W0F00000"
    assert result["panel_totals"][0]["within"] is False
    assert result["suggestion"] is None


@pytest.mark.parametrize("screen,within", [("U0F00000", False), ("STANDARD", True)])
def test_capi_within_spec_keeps_u0f_and_standard_thresholds_separate(tmp_path, screen, within):
    from copy import deepcopy
    from capi_station_adapter import create_station_adapter

    image_path = tmp_path / f"{screen}_085943.png"
    _write_black_dot_image(image_path, [(48, 48)])
    detail = _detail(image_path)
    detail["images"][0]["image_name"] = image_path.name
    rules = _rules(threshold_mm=0.05)
    screens = rules["default"]["screens"]
    screens["U0F00000"] = deepcopy(screens["W0F00000"])
    screens["STANDARD"] = deepcopy(screens["W0F00000"])
    screens["STANDARD"]["black_dot"]["area_threshold_mm"] = 0.3
    result = _evaluate_within_spec_suggestion_detail(
        detail, rules, station_adapter=create_station_adapter("capi"),
    )
    assert result["evaluated_tile_count"] == 1
    assert result["panel_totals"][0]["screen"] == screen
    assert result["panel_totals"][0]["within"] is within


def test_aapi_screen_defaults_migrate_and_remain_independent():
    from capi_config import CAPIConfig
    raw = {"default": {"screens": {"W0F00000": {"black_dot": {"area_threshold_mm": 0.18}}}}}
    rules = CAPIConfig._normalize_within_spec_judgment_rules(raw)
    screens = rules["default"]["screens"]
    assert screens["W0F00000"]["black_dot"]["area_threshold_mm"] == 0.18
    for code in ("U0F00000", "WGF25250", "W0F00010"):
        assert screens[code]["black_dot"]["area_threshold_mm"] == 0.3
        screens[code]["black_dot"]["area_threshold_mm"] = 0.12
    assert screens["STANDARD"]["black_dot"]["area_threshold_mm"] == 0.3
    restored = CAPIConfig._normalize_within_spec_judgment_rules(rules)
    assert restored["default"]["screens"]["U0F00000"]["black_dot"]["area_threshold_mm"] == 0.12


@pytest.mark.parametrize("station", ["AAPI", "CAPI"])
def test_aapi_screen_settings_visibility(station):
    from jinja2 import Environment
    template = (Path(__file__).resolve().parents[1] / "templates" / "settings.html").read_text(encoding="utf-8")
    screen_list = template.split("const WITHIN_SPEC_STANDARD_SCREENS = [", 1)[1].split("];", 1)[0]
    rendered = Environment().from_string(screen_list).render(station_name=station)
    assert "U0F00000" in rendered
    for code in ("WGF25250", "W0F00010"):
        assert (code in rendered) == (station == "AAPI")


def test_within_spec_review_resolves_aapi_from_host(monkeypatch):
    from capi_config import CAPIConfig
    from capi_web import _within_spec_screen_code
    monkeypatch.setattr("capi_web._get_host_identity", lambda: "aapi36")
    screens = CAPIConfig().within_spec_judgment_rules["default"]["screens"]
    assert _within_spec_screen_code("T865PE91AK69W0F00000051331.tif", screens) == "W0F00000"
