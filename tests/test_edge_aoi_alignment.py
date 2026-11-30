import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from capi_aoi_alignment import TiltedPanel, tile_image_pixel
from capi_config import CAPIConfig
from capi_inference import AOIReportDefect, CAPIInferencer, ExclusionRegion, ImageResult
from capi_preprocess import PreprocessConfig
from capi_server import _iter_qjpg_defect_records


RESOLUTION = (600, 400)
SIZE = 128


def fixture_geometry(degrees):
    # Independent ground truth: 1 camera sample per product pixel, rotated about the photo centre.
    product = np.float32([[0, 0], [600, 0], [600, 400], [0, 400]])
    affine = cv2.getRotationMatrix2D((300, 200), -degrees, 1)
    affine[:, 2] += [100, 100]
    quad = cv2.transform(product[None], affine)[0]
    return affine, quad


def build(degrees, points, skip=False):
    matrix, q = fixture_geometry(degrees)
    raw = np.random.default_rng(18).integers(0, 180, (600, 800), dtype=np.uint8)
    bounds = cv2.boundingRect(q)
    x, y, w, h = bounds
    bounds = (x, y, x+w, y+h)
    result = ImageResult(Path("WGF50500.tif"), (800, 600), bounds, [], [], 0, 0, 0,
                         raw_bounds=bounds, panel_polygon=q)
    inf = CAPIInferencer.__new__(CAPIInferencer)
    inf.config = CAPIConfig(tile_size=SIZE, aoi_judgment_roi_enabled=True, aoi_judgment_radius_px=12)
    ds = [AOIReportDefect("PCDK2", *pt, "WGF50500") for pt in points]
    inf._create_aoi_centered_tiles_v2(raw, result, ds, RESOLUTION, PreprocessConfig(tile_size=SIZE),
                                      is_skip_file=skip)
    return inf, result, raw, matrix


@pytest.mark.parametrize("angle,aligned", [(0, False), (.19, False), (-.19, False),
                                         (.2, True), (-.2, True), (1.0, True), (-1.0, True)])
def test_gate_only_changes_edge_tiles(angle, aligned):
    _, result, raw, _ = build(angle, [(0, 140), (300, 200), (600, 200)])
    assert [t.zone for t in result.tiles] == ["edge", "inner", "edge"]
    assert [t.alignment is not None for t in result.tiles] == [aligned, False, aligned]
    for t in result.tiles:
        if t.alignment is None:
            np.testing.assert_array_equal(t.image, raw[t.y:t.y+SIZE, t.x:t.x+SIZE])
        else:
            assert t.alignment.panel.angle_deg == pytest.approx(angle, abs=1e-5)


def test_unusable_geometry_and_binary_tiles():
    _, q = fixture_geometry(1)
    for polygon in (None, np.zeros((4, 2)), q[::-1], q * 2, np.full((4, 2), np.nan)):
        assert TiltedPanel.from_polygon(polygon, (600, 800), RESOLUTION, SIZE, .2) is None
    _, result, _, _ = build(1, [(0, 140)], skip=True)
    assert result.tiles[0].alignment is None
    assert result.tiles[0].zone == "bright_spot"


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


def test_mismatched_omit_frame_keeps_edge_evidence():
    inf, result, raw, _ = build(1, [(0, 200)])
    tile = result.tiles[0]
    result.anomaly_tiles = [(tile, 1., np.ones((SIZE, SIZE), np.float32))]
    inf._apply_omit_dust_postprocess([result], raw[::2, ::2], False, "", cpu_workers=1)
    assert tile.omit_crop_image is None and not tile.is_suspected_dust_or_scratch
    assert "OMIT_GEOMETRY_MISMATCH" in tile.dust_detail_text


@pytest.mark.parametrize("point", [(0, 180), (600, 200), (300, 0), (360, 400), (600, 400)])
def test_crop_roi_omit_and_report_share_physical_coordinates(monkeypatch, point):
    inf, result, raw, affine = build(-2, [point])
    tile = result.tiles[0]
    # Independently rotate the whole synthetic photo using its known pose.
    reference = cv2.warpPerspective(raw, np.vstack([affine, [0, 0, 1]]), (601, 401),
                                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    origin = np.clip(np.array(point) - SIZE // 2, 0, np.array(reference.shape[::-1]) - SIZE)
    x, y = origin
    reference_crop = reference[y:y+SIZE, x:x+SIZE]
    assert cv2.absdiff(reference_crop, tile.original_image).mean() < .04
    truth = cv2.transform(np.float32([[point]]), affine)[0, 0]
    np.testing.assert_allclose([tile.aoi_image_x, tile.aoi_image_y], truth, atol=.51)

    local = np.array(point) - origin
    heat = np.zeros((SIZE, SIZE), np.float32)
    heat[local[1], local[0]] = .8
    heat[0 if local[1] > 30 else -1, 0 if local[0] > 30 else -1] = 1
    result.anomaly_tiles = [(tile, 1., heat)]
    inf._apply_aoi_judgment_roi([result], RESOLUTION)
    _, score, limited = result.anomaly_tiles[0]
    assert score == pytest.approx(.8)
    assert np.count_nonzero(limited) == 1
    np.testing.assert_allclose([tile.anomaly_peak_x, tile.anomaly_peak_y], truth, atol=.51)
    assert any(f"{point[0]:05d}{point[1]:05d}" in r for r in _iter_qjpg_defect_records([result], RESOLUTION, inf.config))

    # Use a different exposure with the same geometry; check the production OMIT input.
    omit = raw + 30
    monkeypatch.setattr(inf, "_check_dust_or_scratch_feature_with_context",
                        lambda *args, **kwargs: (False, np.zeros((SIZE, SIZE), np.uint8), 0., ""))
    inf._apply_omit_dust_postprocess([result], omit, False, "", cpu_workers=1, product_resolution=RESOLUTION)
    assert cv2.absdiff(tile.omit_crop_image, reference_crop + 30).mean() < .04

    # A camera-space MARK covers the correct local cell, even at the far end of a rotated tile.
    u, v = SIZE-8, SIZE-5
    mx, my = tile_image_pixel(tile, u+.5, v+.5)
    mark = ExclusionRegion("mark", mx-1, my-1, mx+2, my+2)
    weights, changed = inf._apply_no_detect_region_weighting(tile, np.ones_like(heat), [mark])
    assert changed and weights[v, u] == 0 and weights[v-10, u] == 1


def test_within_spec_measures_at_saved_camera_position(tmp_path, monkeypatch):
    import capi_web
    from test_within_spec_suggestion import _detail, _rules

    inf, result, raw, affine = build(8, [(0, 330)])
    tile = result.tiles[0]
    heat = np.ones((SIZE, SIZE), np.float32)
    result.anomaly_tiles = [(tile, 1., heat)]
    inf._apply_aoi_judgment_roi([result], RESOLUTION)
    # The saved ROI and the in-memory dust mask are rectified. Metrology reads the raw photo.
    photo = np.full_like(raw, 128)
    expected = np.rint(cv2.transform(np.float32([[[8, 330]]]), affine)[0, 0]).astype(int)
    cv2.circle(photo, tuple(expected), 3, 40, -1)
    path = tmp_path / "W0F00000.png"
    assert cv2.imwrite(str(path), photo)
    detail = _detail(path, tile_size=SIZE)
    record = detail["images"][0]["tiles"][0]
    native = np.zeros((SIZE, SIZE), np.uint8)
    lx, ly = np.rint(tile.alignment.product_to_local((8, 330))).astype(int)
    cv2.circle(native, (lx, ly), 3, 255, -1)
    record.update(x=tile.x, y=tile.y, decision_context=json.dumps(tile.decision_context),
                  _runtime_dust_mask=native)
    masks = []
    detect = capi_web._detect_dot_components_auto

    def capture(image, **kwargs):
        masks.append(kwargs["evaluation_mask"])
        return detect(image, **kwargs)

    monkeypatch.setattr(capi_web, "_detect_dot_components_auto", capture)
    review = capi_web._evaluate_within_spec_suggestion_detail(detail, _rules())
    x, y, _, _ = review["dot_evidence"][0]["crop_box"]
    assert masks[0][expected[1] - y, expected[0] - x]
    assert review["candidate_summary"]["dust_mask_filtered_count"] == 1
