import json
import logging
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from capi_aoi_alignment import TiltedPanel, measure_panel_tilt_deg, tile_image_pixel
from capi_config import CAPIConfig
from capi_heatmap import (
    HeatmapManager,
    build_dust_iou_debug_image,
    build_two_stage_debug_image,
    normalize_heatmap_for_display,
)
from capi_inference import AOIReportDefect, CAPIInferencer, ExclusionRegion, ImageResult
from capi_preprocess import PreprocessConfig, build_tile_polygon_mask
from capi_server import _iter_qjpg_defect_records
from scratch_filter import ScratchFilter


RESOLUTION = (600, 400)
SIZE = 128

T369_POLYGON = np.array(
    [
        [1036.699951171875, 1157.4000244140625],
        [5533.7998046875, 1142.9000244140625],
        [5544.0, 3947.60009765625],
        [1049.5999755859375, 3971.300048828125],
    ],
    dtype=np.float32,
)
T369_RAW_BOUNDS = (1039, 1144, 5541, 3970)
T369_IMAGE_SHAPE = (4384, 6576)
T369_RESOLUTION = (1920, 1200)


def fixture_geometry(degrees):
    # Independent ground truth: 1 camera sample per product pixel, rotated about the photo centre.
    product = np.float32([[0, 0], [600, 0], [600, 400], [0, 400]])
    affine = cv2.getRotationMatrix2D((300, 200), -degrees, 1)
    affine[:, 2] += [100, 100]
    quad = cv2.transform(product[None], affine)[0]
    return affine, quad


def build(degrees, points, skip=False, radius=12, min_tilt_deg=0.2):
    matrix, q = fixture_geometry(degrees)
    raw = np.random.default_rng(18).integers(0, 180, (600, 800), dtype=np.uint8)
    bounds = cv2.boundingRect(q)
    x, y, w, h = bounds
    bounds = (x, y, x + w, y + h)
    result = ImageResult(
        Path("WGF50500.tif"), (800, 600), bounds, [], [], 0, 0, 0,
        raw_bounds=bounds, panel_polygon=q,
    )
    inf = CAPIInferencer.__new__(CAPIInferencer)
    inf.config = CAPIConfig(
        tile_size=SIZE,
        aoi_judgment_roi_enabled=True,
        aoi_judgment_radius_px=radius,
        edge_aoi_min_tilt_deg=min_tilt_deg,
    )
    ds = [AOIReportDefect("PCDK2", *pt, "WGF50500") for pt in points]
    inf._create_aoi_centered_tiles_v2(
        raw, result, ds, RESOLUTION, PreprocessConfig(tile_size=SIZE),
        is_skip_file=skip,
    )
    return inf, result, raw, matrix


@pytest.mark.parametrize("angle,log_expected", [
    (0, False), (.19, False), (-.19, False),
    (.2, True), (-.2, True), (1.0, True), (-1.0, True),
])
def test_edge_tiles_never_resample_pixels_and_log_tilt_diagnostic(caplog, angle, log_expected):
    caplog.set_level(logging.INFO, logger="capi.inference")
    _, result, raw, _ = build(angle, [(25, 140), (300, 200), (575, 200)])
    assert [t.zone for t in result.tiles] == ["edge", "inner", "edge"]
    assert all(t.alignment is None for t in result.tiles)
    for t in result.tiles:
        np.testing.assert_array_equal(t.image, raw[t.y:t.y + SIZE, t.x:t.x + SIZE])
        np.testing.assert_array_equal(t.original_image, raw[t.y:t.y + SIZE, t.x:t.x + SIZE])
        assert "edge_aoi_alignment" not in (t.decision_context or {})
    assert "[EDGE_AOI_ALIGN]" not in caplog.text
    assert ("[EDGE_AOI_TILT]" in caplog.text) is log_expected


def test_unusable_geometry_and_binary_tiles():
    _, q = fixture_geometry(1)
    for polygon in (None, np.zeros((4, 2)), q[::-1], q * 2, np.full((4, 2), np.nan)):
        assert TiltedPanel.from_polygon(polygon, (600, 800), RESOLUTION, SIZE, .2) is None
        assert measure_panel_tilt_deg(polygon, (600, 800)) is None
    _, result, _, _ = build(1, [(0, 140)], skip=True)
    assert result.tiles[0].alignment is None
    assert result.tiles[0].zone == "bright_spot"
    assert not result.tiles[0].insufficient_coverage


def test_threshold_persists_in_settings(tmp_path):
    from capi_database import CAPIDatabase

    cfg = CAPIConfig.from_dict({"edge_aoi_min_tilt_deg": .45})
    db = CAPIDatabase(tmp_path / "settings.db")
    db.init_config_from_yaml(cfg)
    assert db.get_config_param("edge_aoi_min_tilt_deg")["decoded_value"] == .45
    cfg.apply_db_overrides([{"param_name": "edge_aoi_min_tilt_deg", "decoded_value": .7}])
    assert CAPIConfig.from_dict(cfg.to_dict()).edge_aoi_min_tilt_deg == .7
    with pytest.raises(ValueError):
        cfg.apply_db_overrides([{"param_name": "edge_aoi_min_tilt_deg", "decoded_value": -1}])


def test_logged_wgf50500_shifts_to_zero_outside_pixels_without_resampling(caplog):
    caplog.set_level(logging.INFO, logger="capi.inference")
    raw = np.zeros(T369_IMAGE_SHAPE, dtype=np.uint8)
    raw[3440:3952, 4200:4712] = (
        (np.arange(512)[:, None] * 7 + np.arange(512)[None, :] * 13) % 251
    ).astype(np.uint8)
    result = ImageResult(
        Path("WGF50500_081708.tif"),
        (T369_IMAGE_SHAPE[1], T369_IMAGE_SHAPE[0]),
        T369_RAW_BOUNDS, [], [], 0, 0, 0,
        raw_bounds=T369_RAW_BOUNDS,
        panel_polygon=T369_POLYGON,
    )
    inf = CAPIInferencer.__new__(CAPIInferencer)
    inf.config = CAPIConfig(
        tile_size=512,
        aoi_judgment_roi_enabled=True,
        aoi_judgment_radius_px=50,
        edge_aoi_min_tilt_deg=0.2,
    )
    inf._map_aoi_coords = lambda px, py, rb, res, panel_polygon=None: (
        (4456, 3808) if (px, py) == (1457, 1131)
        else CAPIInferencer._map_aoi_coords(inf, px, py, rb, res, panel_polygon=panel_polygon)
    )
    inf._create_aoi_centered_tiles_v2(
        raw, result,
        [AOIReportDefect("C1111", 1457, 1131, "WGF50500")],
        T369_RESOLUTION, PreprocessConfig(tile_size=512),
    )
    tile = result.tiles[0]
    assert tile.zone == "edge"
    assert tile.alignment is None
    assert (tile.x, tile.y) == (4200, 3440)
    assert tile.mask is None
    assert build_tile_polygon_mask((tile.x, tile.y, tile.x + 512, tile.y + 512), T369_POLYGON) is None
    assert not tile.insufficient_coverage
    np.testing.assert_array_equal(tile.image, raw[3440:3952, 4200:4712])
    np.testing.assert_array_equal(tile.original_image, raw[3440:3952, 4200:4712])
    cov = tile.decision_context["aoi_crop_coverage"]
    assert cov["status"] == "shifted_full_roi"
    assert cov["outside_px"] == 0
    assert cov["roi_clipped_px"] == 0
    assert cov["tilt_deg"] == pytest.approx(-0.2395, abs=1e-3)
    assert "[EDGE_AOI_TILT]" in caplog.text
    assert "[EDGE_AOI_ALIGN]" not in caplog.text


@pytest.mark.parametrize("ay,expected_status", [
    (1150, "shifted_anchor_margin"),
    (1170, "shifted_anchor_margin"),
    (1190, "shifted_anchor_only"),
])
def test_near_slanted_edge_roi_gracefully_relaxes_without_false_insufficient_coverage(
    ay, expected_status,
):
    raw = np.full(T369_IMAGE_SHAPE, 120, dtype=np.uint8)
    result = ImageResult(
        Path("WGF50500_081708.tif"),
        (T369_IMAGE_SHAPE[1], T369_IMAGE_SHAPE[0]),
        T369_RAW_BOUNDS, [], [], 0, 0, 0,
        raw_bounds=T369_RAW_BOUNDS,
        panel_polygon=T369_POLYGON,
    )
    inf = CAPIInferencer.__new__(CAPIInferencer)
    inf.config = CAPIConfig(
        tile_size=512,
        aoi_judgment_roi_enabled=True,
        aoi_judgment_radius_px=50,
        edge_aoi_min_tilt_deg=0.2,
    )
    inf._create_aoi_centered_tiles_v2(
        raw, result,
        [AOIReportDefect("C1111", 1457, ay, "WGF50500")],
        T369_RESOLUTION, PreprocessConfig(tile_size=512),
    )
    tile = result.tiles[0]
    assert tile.alignment is None
    assert tile.mask is None
    assert not tile.insufficient_coverage
    assert tile.x <= tile.aoi_image_x < tile.x + 512
    assert tile.y <= tile.aoi_image_y < tile.y + 512
    cov = tile.decision_context["aoi_crop_coverage"]
    assert cov["outside_px"] == 0
    assert cov["status"] == expected_status
    assert cov["roi_clipped_px"] > 0


def test_insufficient_coverage_stays_ng_across_postprocess_and_within_spec(tmp_path, monkeypatch):
    import capi_web
    from test_within_spec_suggestion import _detail, _rules

    raw = np.full((2000, 2400), 120, dtype=np.uint8)
    polygon = np.array([[700, 500], [1900, 500], [1700, 1500], [500, 1500]], dtype=np.float32)
    bounds = (500, 500, 1900, 1500)
    result = ImageResult(
        Path("WGF50500_corner.png"), (2400, 2000), bounds, [], [], 0, 0, 0,
        raw_bounds=bounds, panel_polygon=polygon,
    )
    inf = CAPIInferencer.__new__(CAPIInferencer)
    inf.config = CAPIConfig(
        tile_size=512,
        aoi_judgment_roi_enabled=True,
        aoi_judgment_radius_px=25,
        anomaly_threshold=0.5,
    )
    inf._create_aoi_centered_tiles_v2(
        raw, result,
        [AOIReportDefect("C1111", 0, 999, "WGF50500")],
        (1400, 1000), PreprocessConfig(tile_size=512),
    )
    tile = result.tiles[0]
    assert tile.insufficient_coverage is True
    assert tile.alignment is None
    assert tile.mask is not None
    assert tile.decision_context["aoi_crop_coverage"]["status"] == "insufficient_coverage"
    np.testing.assert_array_equal(tile.image, raw[tile.y:tile.y + 512, tile.x:tile.x + 512])

    # Low score inside ROI must still keep NG (not downgraded to track-only OK).
    tile.score_threshold = 0.5
    low_map = np.full((512, 512), 0.1, dtype=np.float32)
    result.anomaly_tiles = [(tile, 0.1, low_map)]
    inf._apply_aoi_judgment_roi([result], (1400, 1000))
    assert tile.is_aoi_coord_below_threshold is False

    # OMIT dust detection must not flip insufficient_coverage to DUST -> OK.
    monkeypatch.setattr(
        inf, "_check_dust_or_scratch_feature_with_context",
        lambda *args, **kwargs: (True, np.full((512, 512), 255, np.uint8), 1.0, "DUST"),
    )
    inf._apply_omit_dust_postprocess([result], raw, False, "", cpu_workers=1, product_resolution=(1400, 1000))
    assert tile.is_suspected_dust_or_scratch is False
    assert "INSUFFICIENT_COVERAGE -> REVIEW_NG" in tile.dust_detail_text

    # Scratch filter must not flip insufficient_coverage to OK.
    fake_clf = SimpleNamespace(conformal_threshold=0.1, predict=lambda _img: 0.99)
    ScratchFilter(fake_clf, safety_multiplier=1.0).apply_to_image_result(result)
    assert tile.scratch_filtered is False

    # Heatmap banner/header explicitly marks insufficient coverage for review.
    texts = []
    real_put = cv2.putText
    monkeypatch.setattr(cv2, "putText", lambda img, text, *a, **kw: (texts.append(text), real_put(img, text, *a, **kw))[1])
    HeatmapManager(tmp_path).save_tile_heatmap(
        tmp_path, "WGF50500_corner.png", tile.tile_id, tile.image, result.anomaly_tiles[0][2],
        0.1, tile_info=tile, score_threshold=0.5,
    )
    assert any("COVERAGE INSUFFICIENT" in t for t in texts)
    assert any("Insufficient Coverage" in t for t in texts)

    # Within-spec review must keep NG instead of evaluating and passing as OK.
    img_path = tmp_path / "W0F00000.png"
    assert cv2.imwrite(str(img_path), raw)
    detail = _detail(img_path, tile_size=512)
    detail["images"][0]["tiles"][0].update(
        x=tile.x, y=tile.y, decision_context=json.dumps(tile.decision_context),
    )
    review = capi_web._evaluate_within_spec_suggestion_detail(detail, _rules())
    assert len(review["missed_dot_tiles"]) == 1
    assert "檢測範圍不足" in review["missed_dot_tiles"][0]["reason"]


def test_raw_crop_omit_and_qjpg_share_exact_coordinates(monkeypatch):
    inf, result, raw, _ = build(-0.5, [(30, 180)])
    tile = result.tiles[0]
    assert tile.alignment is None
    assert tile.mask is None
    np.testing.assert_array_equal(tile.original_image, raw[tile.y:tile.y + SIZE, tile.x:tile.x + SIZE])
    lx, ly = tile.aoi_image_x - tile.x, tile.aoi_image_y - tile.y
    heat = np.zeros((SIZE, SIZE), np.float32)
    heat[ly, lx] = 0.8
    heat[0 if ly > 30 else -1, 0 if lx > 30 else -1] = 1.0
    result.anomaly_tiles = [(tile, 1.0, heat)]
    inf._apply_aoi_judgment_roi([result], RESOLUTION)
    _, score, limited = result.anomaly_tiles[0]
    assert score == pytest.approx(0.8)
    assert (tile.anomaly_peak_x, tile.anomaly_peak_y) == (tile.aoi_image_x, tile.aoi_image_y)
    assert np.count_nonzero(limited) == 1
    from capi_preprocess import map_image_coord_to_product

    qpx, qpy = map_image_coord_to_product(
        tile.anomaly_peak_x, tile.anomaly_peak_y, result.raw_bounds, RESOLUTION, result.panel_polygon,
    )
    assert abs(qpx - 30) <= 1 and abs(qpy - 180) <= 1
    assert any(f"{qpx:05d}{qpy:05d}" in r for r in _iter_qjpg_defect_records([result], RESOLUTION, inf.config))

    omit = raw + 30
    monkeypatch.setattr(
        inf, "_check_dust_or_scratch_feature_with_context",
        lambda *args, **kwargs: (False, np.zeros((SIZE, SIZE), np.uint8), 0.0, ""),
    )
    inf._apply_omit_dust_postprocess([result], omit, False, "", cpu_workers=1, product_resolution=RESOLUTION)
    np.testing.assert_array_equal(tile.omit_crop_image, omit[tile.y:tile.y + SIZE, tile.x:tile.x + SIZE])

    u, v = SIZE - 8, SIZE - 5
    mx, my = tile_image_pixel(tile, u, v)
    mark = ExclusionRegion("mark", mx - 1, my - 1, mx + 2, my + 2)
    weights, changed = inf._apply_no_detect_region_weighting(tile, np.ones_like(heat), [mark])
    assert changed and weights[v, u] == 0 and weights[v - 10, u] == 1


def test_legacy_saved_edge_alignment_omit_mismatch_and_within_spec(tmp_path, monkeypatch):
    import capi_web
    from test_within_spec_suggestion import _detail, _rules

    affine, q = fixture_geometry(8)
    raw = np.full((600, 800), 128, dtype=np.uint8)
    panel = TiltedPanel.from_polygon(q, raw.shape, RESOLUTION, SIZE, 0.2)
    assert panel is not None
    crop = panel.crop_at((0, 330), SIZE)
    quad = crop.footprint()

    inf, result, _, _ = build(0, [(100, 200)])
    tile = result.tiles[0]
    tile.alignment = crop
    result.anomaly_tiles = [(tile, 1.0, np.ones((SIZE, SIZE), np.float32))]
    inf._apply_omit_dust_postprocess([result], raw[::2, ::2], False, "", cpu_workers=1)
    assert tile.omit_crop_image is None and not tile.is_suspected_dust_or_scratch
    assert "OMIT_GEOMETRY_MISMATCH" in tile.dust_detail_text

    # Historical DB record containing edge_aoi_alignment still resolves camera coords.
    expected = np.rint(cv2.transform(np.float32([[[8, 330]]]), affine)[0, 0]).astype(int)
    photo = raw.copy()
    cv2.circle(photo, tuple(expected), 3, 40, -1)
    path = tmp_path / "W0F00000.png"
    assert cv2.imwrite(str(path), photo)
    detail = _detail(path, tile_size=SIZE)
    record = detail["images"][0]["tiles"][0]
    native = np.zeros((SIZE, SIZE), np.uint8)
    lx, ly = np.rint(crop.product_to_local((8, 330))).astype(int)
    cv2.circle(native, (lx, ly), 3, 255, -1)
    x0, y0 = (int(round(v)) for v in quad[0])
    ctx = {
        "edge_aoi_alignment": {
            "tilt_deg": panel.angle_deg,
            "threshold_deg": panel.threshold_deg,
            "source_quad": quad.tolist(),
            "aoi_tile_xy": crop.product_to_local((0, 330)).tolist(),
        },
    }
    record.update(x=x0, y=y0, decision_context=json.dumps(ctx), _runtime_dust_mask=native)
    masks = []
    detect = capi_web._detect_dot_components_auto
    monkeypatch.setattr(
        capi_web, "_detect_dot_components_auto",
        lambda image, **kwargs: (masks.append(kwargs["evaluation_mask"]), detect(image, **kwargs))[1],
    )
    review = capi_web._evaluate_within_spec_suggestion_detail(detail, _rules())
    bx, by, _, _ = review["dot_evidence"][0]["crop_box"]
    assert masks[0][expected[1] - by, expected[0] - bx]
    assert review["candidate_summary"]["dust_mask_filtered_count"] == 1


def test_normalize_heatmap_for_display_ignores_masked_zeros_and_partial_borders():
    amap = np.full((64, 64), 0.287, dtype=np.float32)
    amap[0, 0] = 0.270
    amap[32, 32] = 0.381
    # 52-like masked corner zeroed to 0.0
    amap[-1, -10:] = 0.0

    norm = normalize_heatmap_for_display(amap)
    assert norm[0, 0] == 0
    assert norm[32, 32] == 255
    assert norm[-1, -1] == 0
    # Flat normal background (~0.287) stays cool blue-cyan (~39), not orange-red (~192).
    assert norm[16, 16] == int(round((0.287 - 0.270) / (0.381 - 0.270) * 255.0))
    assert norm[16, 16] < 50

    # Partially attenuated border pixel created by resizing a larger tile.mask.
    full_mask = np.full((128, 128), 255, dtype=np.uint8)
    full_mask[-1, -20:] = 0
    amap_half = amap.copy()
    amap_half[-1, -10:] = 0.14  # bilinear-attenuated 0.5 * 0.28
    norm_masked = normalize_heatmap_for_display(amap_half, valid_mask=full_mask)
    assert norm_masked[16, 16] == norm[16, 16]

    # Constant positive hotspot on a zeroed background stays visible (255).
    spot = np.zeros((32, 32), dtype=np.float32)
    spot[10:14, 10:14] = 0.8
    norm_spot = normalize_heatmap_for_display(spot)
    assert norm_spot[12, 12] == 255 and norm_spot[0, 0] == 0

    # Completely uniform positive array stays 0 (matches cv2.normalize).
    flat = np.full((16, 16), 0.3, dtype=np.float32)
    assert np.all(normalize_heatmap_for_display(flat) == 0)


def test_heatmap_renderers_do_not_tint_background_red_when_border_masked(tmp_path):
    tile_img = np.full((128, 128), 100, dtype=np.uint8)
    amap = np.full((128, 128), 0.285, dtype=np.float32)
    amap[10, 10] = 0.270
    amap[64, 64] = 0.381
    amap[-1, -20:] = 0.0
    mask = np.full((128, 128), 255, dtype=np.uint8)
    mask[-1, -20:] = 0

    hm_mgr = HeatmapManager(tmp_path)
    overlay = hm_mgr.generate_heatmap_overlay(tile_img, amap, alpha=0.5, valid_mask=mask)
    # Interior background pixel (30, 30) in JET near idx ~34 must have Blue > Red (cool tone).
    b, _g, r = overlay[30, 30]
    assert int(b) > int(r)

    dust_zero = np.zeros((128, 128), dtype=np.uint8)
    iou_dbg = build_dust_iou_debug_image(tile_img, amap, dust_zero, dust_zero, 0.0, 0.4, False, valid_mask=mask)
    b2, _g2, r2 = iou_dbg[80, 80]
    assert int(b2) > int(r2)

    ts_dbg = build_two_stage_debug_image(tile_img, amap, dust_zero, [], False, valid_mask=mask)
    b3, _g3, r3 = ts_dbg[80, 80]
    assert int(b3) > int(r3)
