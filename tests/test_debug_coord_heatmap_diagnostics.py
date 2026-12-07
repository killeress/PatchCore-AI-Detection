import io
import json
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from capi_config import CAPIConfig
from capi_inference import CAPIInferencer
from capi_station_adapter import create_station_adapter


class _DiagnosticInferencer:
    check_dust_per_region = CAPIInferencer.check_dust_per_region
    _aoi_center_seed_for_tile = CAPIInferencer._aoi_center_seed_for_tile
    _aoi_judgment_geometry = CAPIInferencer._aoi_judgment_geometry
    _map_aoi_coords = CAPIInferencer._map_aoi_coords

    def __init__(self):
        self.config = SimpleNamespace(
            machine_id="TEST_MODEL",
            model_resolution_map={"M": [128, 128]},
            tile_size=64,
            otsu_offset=0,
            enable_panel_polygon=False,
            edge_threshold_px=8,
            image_preprocess_pipeline=[],
            image_preprocess_pipelines={},
            preprocess_after_tiling=False,
            edge_margin_px=0,
            should_skip_file=lambda _name, _adapter=None: False,
            dust_heatmap_top_percent=0.5,
            dust_heatmap_metric="coverage",
            dust_heatmap_iou_threshold=0.15,
            dust_high_cov_threshold=0.5,
            dust_peak_fraction_threshold=0.8,
            dust_mask_before_binarize=False,
            dust_two_stage_enabled=True,
            aoi_heatmap_center_seed_enabled=False,
        )
        self._model_mapping = {}

    def _find_raw_object_bounds(self, image):
        height, width = image.shape[:2]
        return (0, 0, width, height), None

    def calculate_otsu_bounds(self, image):
        height, width = image.shape[:2]
        return (0, 0, width, height), None, None

    def _get_image_prefix(self, _name):
        return "W0F00000"

    def _get_inferencer_for_prefix(self, _prefix):
        return object()

    def predict_tile(
        self,
        tile,
        inferencer=None,
        edge_margin_override=None,
        threshold=None,
        model_id=None,
    ):
        anomaly = np.full((64, 64), 0.01, dtype=np.float32)
        anomaly[50:58, 50:58] = 1.0  # 強氣泡：吃掉 Top 0.5% 配額
        anomaly[30:35, 30:35] = 0.6  # AOI 中心真缺陷候選
        tile.raw_pred_score = 1.0
        tile.pre_decay_map_max = 1.0
        tile.post_decay_map_max = 1.0
        tile.score_decay_ratio = 1.0
        tile.score_mask_valid_ratio = 1.0
        tile.score_edge_margin_sides = ""
        return 1.0, anomaly

    def check_omit_overexposure(self, _omit_image, **kwargs):
        self.omit_exposure_kwargs = kwargs
        return False, 80.0, 0.01, "正常"

    def _check_dust_or_scratch_feature_with_context(
        self,
        omit_image,
        tile_x,
        tile_y,
        tile_width,
        tile_height,
        omit_crop,
        extension_override=None,
        context_shift=96,
        focus_x=None,
        product_resolution=None,
    ):
        dust_mask = np.zeros((tile_height, tile_width), dtype=np.uint8)
        dust_mask[47:61, 47:61] = 255
        return True, dust_mask, 0.01, "Bub:1"

    def _mask_aoi_exclude_zones_for_dust(
        self, tile_info, anomaly_map, model_id=None
    ):
        return anomaly_map, False

    def check_dust_two_stage(
        self,
        tile_image,
        anomaly_map,
        dust_mask,
        score,
        score_threshold=None,
        candidate_dust_mask=None,
        original_image=None,
        panel_mask=None,
        evaluation_mask=None,
    ):
        assert score_threshold == 0.35
        assert original_image is not None and original_image.shape[:2] == tile_image.shape[:2]
        if getattr(self.config, "aoi_judgment_roi_enabled", False):
            expected = np.zeros((64, 64), np.uint8)
            expected[7:58, 7:58] = 1  # radius 25 at (32, 32) in tile coordinates
            np.testing.assert_array_equal(evaluation_mask, expected)
        else:
            assert evaluation_mask is None
        return (
            False,
            None,
            [],
            "TWO_STAGE: 0real+0dust ignored_outside_hot_core=1 raw_footprint_rejected=1 -> DUST",
        )

    def generate_two_stage_debug_image(
        self, tile_image, anomaly_map, dust_mask, features, is_dust
    ):
        return np.zeros((64, 64, 3), dtype=np.uint8)

    def generate_dust_iou_debug_image(self, *args, **kwargs):
        return np.zeros((64, 64, 3), dtype=np.uint8)


@pytest.mark.parametrize(
    ("profile", "image_name", "omit_name"),
    [
        ("capi", "W0F00000_sample.tif", "PINIGBI_sample.tif"),
        ("capi", "W0F00000082933.tif", "OMIT0000082933.tif"),
        (
            "aapi",
            "YQ41WF224B17W0F00000082933.tif",
            "YQ41WF224B17PINIGBI0082933.tif",
        ),
        (
            "aapi",
            "SAMPLEW0F00000082933.tif",
            "SAMPLEPINIGBI0082933.tif",
        ),
        ("aapi", "YQ41WF224B17W0F00000082933.tif", None),
    ],
)
def test_coord_debug_uses_station_omit_for_dust_diagnostics(
    tmp_path, monkeypatch, profile, image_name, omit_name
):
    from capi_web import CAPIWebHandler

    image = np.full((128, 128), 90, dtype=np.uint8)
    image_path = tmp_path / image_name
    assert cv2.imwrite(str(image_path), image)
    if omit_name:
        omit_path = tmp_path / omit_name
        assert cv2.imwrite(str(omit_path), image)
        omit_path.with_suffix(".json").write_text("{}", encoding="utf-8")
        omit_path.with_suffix(".png").mkdir()

    body = json.dumps({
        "image_path": str(image_path),
        "product_x": 64,
        "product_y": 64,
        "product_w": 128,
        "product_h": 128,
        "threshold": 0.35,
        "edge_margin_px": 0,
        "peak_window_px": 16,
    }).encode("utf-8")

    handler = CAPIWebHandler.__new__(CAPIWebHandler)
    handler.inferencer = _DiagnosticInferencer()
    if image_name == "W0F00000_sample.tif":
        handler.inferencer.config.aoi_judgment_roi_enabled = True
        handler.inferencer.config.aoi_judgment_radius_px = 25
    handler.inferencer.station_adapter = create_station_adapter(profile)
    handler.heatmap_manager = None
    handler.rfile = io.BytesIO(body)
    handler.headers = SimpleNamespace(
        get=lambda key, default=0: (
            str(len(body)) if key == "Content-Length" else default
        )
    )
    sent = []
    handler._send_json = lambda payload, status=200: sent.append((payload, status))
    monkeypatch.setattr(CAPIWebHandler, "_debug_heatmap_dir", tmp_path / "debug")

    handler._handle_debug_coord_inference()

    assert sent and sent[0][1] == 200
    response = sent[0][0]
    assert response["success"] is True
    assert response["judgment"] == "NG"
    if omit_name is None:
        assert response["omit_url"] == ""
        assert response["dust_analysis"]["available"] is False
        assert response["dust_analysis"]["dust_filter_result"] == "NO_OMIT"
        assert response["final_judgment"] == "NG"
        return

    assert image_path in handler.inferencer.omit_exposure_kwargs["image_files"]
    assert handler.inferencer.omit_exposure_kwargs["panel_polygon"] is None
    assert handler.inferencer.omit_exposure_kwargs["product_resolution"] == (128, 128)

    assert response["dust_analysis"]["omit_name"] == omit_name
    assert response["dust_analysis"]["available"] is True
    omit_preview = tmp_path / "debug" / response["omit_url"].rsplit("/", 1)[-1]
    assert np.array_equal(
        cv2.imread(str(omit_preview)),
        cv2.cvtColor(image[32:96, 32:96], cv2.COLOR_GRAY2BGR),
    )
    assert response["final_judgment"] == "OK"
    assert response["dust_analysis"]["center_seed"]["enabled"] is False
    assert response["dust_analysis"]["regions"]
    assert response["dust_analysis"]["regions"][0]["is_dust"] is True
    assert (
        response["dust_analysis"]["two_stage"]["counters"]
        ["ignored_outside_hot_core"]["count"]
        == 1
    )
    assert response["dust_analysis"]["two_stage"]["counters"]["raw_footprint_rejected"]["count"] == 1

    analysis = response["heatmap_analysis"]
    assert analysis["available"] is True
    assert analysis["score_competition_detected"] is True
    assert analysis["dominant_peak"]["in_dust"] is True
    assert analysis["aoi_best_peak"]["in_top_percent"] is False
    assert analysis["aoi_best_peak"]["estimated_score"] == 0.6
    assert "搶走高分" in analysis["conclusion_zh"]
    assert response["peak_diagnostic_url"]
    assert "raw_model_score" in response["score_breakdown"]
    assert response["score_breakdown"]["normalization_available"] is False


def test_coord_debug_template_has_operator_facing_heatmap_tables():
    template = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "templates"
        / "debug_inference.html"
    ).read_text(encoding="utf-8")

    assert 'id="coord-diagnostic-section"' in template
    assert "正式 Top % 熱區（全部列出）" in template
    assert "局部峰值掃描（不受 Top % 配額限制，全部列出）" in template
    assert "被 Top % 排除" in template
    assert "僅供排查，不修改正式設定或判定" in template
    assert "MARK 不檢測區" in template
    assert "data.mark_exclusion" in template
    assert "排除 MARK Patch 後正式分數" in template
    assert "mark_patch_score_reason" in template
    assert "模型正規化診斷（為什麼會顯示 0 分）" in template
    assert "模型 raw 距離（未正規化）" in template
    assert "normalization_zero_boundary" in template


def test_score_normalization_diagnostic_explains_zero_clamp():
    from capi_inference import score_normalization_diagnostic

    diagnostic = score_normalization_diagnostic(
        raw_score=10.0,
        image_min=20.0,
        image_max=100.0,
        image_threshold=60.0,
    )

    assert diagnostic["normalization_available"] is True
    assert diagnostic["normalization_zero_boundary"] == 20.0
    assert diagnostic["normalization_zero_clamped"] is True


def test_raw_model_diagnostics_temporarily_disables_normalization():
    import torch

    class FakePostProcessor:
        enable_normalization = True
        image_min = torch.tensor(20.0)
        image_max = torch.tensor(100.0)
        image_threshold = torch.tensor(60.0)

    class FakeModel:
        post_processor = FakePostProcessor()

    class FakeInferencer:
        model = FakeModel()

        def predict(self, _image):
            raw = not self.model.post_processor.enable_normalization
            return SimpleNamespace(
                pred_score=torch.tensor(10.0 if raw else 0.0),
                anomaly_map=torch.tensor([[[10.0 if raw else 0.0]]]),
            )

    worker = CAPIInferencer.__new__(CAPIInferencer)
    inferencer = FakeInferencer()
    normalized = inferencer.predict(np.zeros((4, 4), dtype=np.uint8))
    diagnostics = worker._capture_model_score_diagnostics(
        inferencer,
        np.zeros((4, 4), dtype=np.uint8),
        normalized,
    )

    assert diagnostics["raw_model_score"] == 10.0
    assert diagnostics["model_normalization_enabled"] is True
    assert diagnostics["normalized_anomaly_map_max"] == 0.0
    assert diagnostics["raw_anomaly_map_max"] == 10.0
    assert inferencer.model.post_processor.enable_normalization is True


class _MarkAwareDiagnosticInferencer(CAPIInferencer):
    def __init__(self):
        self.config = CAPIConfig()
        self.config.machine_id = "TEST_MODEL"
        self.config.model_resolution_map = {"M": [128, 128]}
        self.config.tile_size = 64
        self.config.tile_stride = 64
        self.config.otsu_offset = 0
        self.config.enable_panel_polygon = False
        self.config.edge_margin_px = 0
        self.config.patchcore_filter_enabled = False
        self.config.patchcore_concentration_enabled = False
        self.config.patchcore_diffuse_area_enabled = False
        self.config.mark_exclusion_padding_px = 0
        self.config.mark_exclusion_soft_decay_px = 0
        self.config.no_detect_soft_decay_min_weight = 0.10
        self._model_mapping = {}
        self.last_tile = None

    def _find_raw_object_bounds(self, image):
        height, width = image.shape[:2]
        return (0, 0, width, height), None

    def calculate_otsu_bounds(self, image):
        height, width = image.shape[:2]
        return (0, 0, width, height), None, None

    def _get_image_prefix(self, name):
        return str(name)[:8]

    def _prepare_panel_image_files(self, panel_dir):
        return sorted(panel_dir.glob("*.tif")), False

    def _get_inferencer_for_prefix(self, _prefix):
        return object()

    def predict_tile(
        self,
        tile,
        inferencer=None,
        edge_margin_override=None,
        threshold=None,
        model_id=None,
    ):
        self.last_tile = tile
        anomaly = np.zeros((64, 64), dtype=np.float32)
        anomaly[55, 55] = 1.0  # MARK peak inside absolute bbox (80,80)-(96,96)
        anomaly[32, 32] = 0.2  # AOI center remains below the 0.28 threshold
        return CAPIInferencer.predict_tile(
            self,
            tile,
            threshold=threshold,
            model_id=model_id,
            raw_prediction=(1.0, anomaly),
        )


def test_coord_debug_applies_panel_mark_exclusion_before_scoring(tmp_path):
    from capi_web import CAPIWebHandler

    image = np.full((128, 128), 90, dtype=np.uint8)
    image_path = tmp_path / "WGF50500_sample.tif"
    mark_path = tmp_path / "W0F00000_sample.tif"
    assert cv2.imwrite(str(image_path), image)
    assert cv2.imwrite(str(mark_path), image)

    body = json.dumps({
        "image_path": str(image_path),
        "product_x": 64,
        "product_y": 64,
        "product_w": 128,
        "product_h": 128,
        "threshold": 0.28,
        "edge_margin_px": 0,
    }).encode("utf-8")

    handler = CAPIWebHandler.__new__(CAPIWebHandler)
    handler.inferencer = _MarkAwareDiagnosticInferencer()
    handler.heatmap_manager = None
    handler.rfile = io.BytesIO(body)
    handler.headers = SimpleNamespace(
        get=lambda key, default=0: (
            str(len(body)) if key == "Content-Length" else default
        )
    )
    sent = []
    handler._send_json = lambda payload, status=200: sent.append((payload, status))
    CAPIWebHandler._debug_heatmap_dir = tmp_path / "debug"

    detection = {
        "found": True,
        "bbox": {"x": 80, "y": 80, "width": 16, "height": 16},
        "roi": "bottom_left",
        "orientation": "normal",
    }
    with patch("capi_mark_detector.detect_panel_mark", return_value=detection), \
         patch.object(
             handler.inferencer, "_apply_online_paddle_mark_recognition"
         ) as recognize_mark:
        handler._handle_debug_coord_inference()

    recognize_mark.assert_not_called()

    assert sent and sent[0][1] == 200
    response = sent[0][0]
    assert response["judgment"] == "OK"
    assert response["score"] == 0.2
    assert response["mark_exclusion"] == {
        "applied": True,
        "source_image": mark_path.name,
        "bbox": [80, 80, 16, 16],
        "region_count": 1,
        "reason_zh": "已套用正式 MARK 不檢測區",
    }
    assert response["score_breakdown"]["mark_exclusion_masked"] is True
    assert response["score_breakdown"]["mark_exclusion_region_count"] == 1
    assert response["score_breakdown"]["mark_patch_score_applied"] is False
    assert response["score_breakdown"]["mark_patch_score_reason"] == "raw_prediction"
    assert handler.inferencer.last_tile.mark_exclusion_masked is True
