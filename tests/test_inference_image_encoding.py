from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

from capi_edge_cv import EdgeDefect
from capi_heatmap import HeatmapManager


ROOT = Path(__file__).resolve().parent.parent


def _configured_manager(tmp_path, config_name):
    with (ROOT / config_name).open(encoding="utf-8") as config_file:
        heatmap_config = yaml.safe_load(config_file)["heatmap"]
    return HeatmapManager.for_inference_records({**heatmap_config, "base_dir": str(tmp_path)})


@pytest.mark.parametrize("branch, filename", [
    ("overview", "overview_source.jpg"),
    ("resized_overview", "overview_source.jpg"),
    ("tile", "heatmap_source_tile1.jpg"),
    ("bright_spot", "heatmap_source_tile1.jpg"),
    ("cv", "edge_source_left_0.jpg"),
    ("fusion", "edge_cvfusion_source_left_0.jpg"),
    ("patchcore", "edge_pc_source_left_0.jpg"),
])
def test_production_images_are_quality_95_jpeg(tmp_path, branch, filename):
    manager = _configured_manager(tmp_path, "server_config.yaml")
    pixels = np.full((512, 512, 3), 128, dtype=np.uint8)
    anomaly = np.zeros((512, 512), dtype=np.float32)
    if branch == "resized_overview":
        output = manager.save_overview(tmp_path, "source", np.tile(pixels, (1, 4, 1)))
    elif branch == "overview":
        output = manager.save_overview(tmp_path, "source", pixels)
    elif branch in ("tile", "bright_spot"):
        info = SimpleNamespace(is_bright_spot_detection=True) if branch == "bright_spot" else None
        output = manager.save_tile_heatmap(tmp_path, "source", 1, pixels, anomaly, 0.7, info)
    else:
        defect = EdgeDefect(
            side="left", area=100, bbox=(245, 245, 10, 10), center=(250, 250),
            max_diff=10, inspector_mode=branch, source_inspector="cv" if branch == "fusion" else branch,
        )
        if branch == "patchcore":
            defect.pc_roi, defect.pc_anomaly_map = pixels, anomaly
        output = manager.save_edge_defect_image(tmp_path, "source", 0, defect, pixels)

    assert Path(output) == tmp_path / filename
    ok, reference = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    with Image.open(BytesIO(reference.tobytes())) as expected, Image.open(output) as saved:
        assert saved.format == "JPEG"
        assert saved.quantization == expected.quantization
        saved.load()
        if branch == "overview":
            assert saved.size == (512, 512)
        elif branch == "resized_overview":
            assert saved.size == (2000, 500)


def test_local_config_still_writes_lossless_png(tmp_path):
    manager = _configured_manager(tmp_path, "server_config_local.yaml")
    pixels = np.random.default_rng(2).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    output = Path(manager.save_overview(tmp_path, "source", pixels))
    assert output.name == "overview_source.png"
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    np.testing.assert_array_equal(cv2.imread(str(output)), pixels)


@pytest.mark.parametrize("settings, suffix, codec", [
    ("{}", ".jpg", "JPEG"),
    ("save_format: png", ".jpg", "JPEG"),
    ("save_format: jpg\nrecord_image_format: png", ".png", "PNG"),
    ("record_image_format: JPEG", ".jpg", "JPEG"),
], ids=["no-format-key", "legacy-production-yaml", "explicit-png-for-records", "jpeg-alias"])
def test_record_format_on_existing_stations(tmp_path, settings, suffix, codec):
    config = {"base_dir": str(tmp_path), **yaml.safe_load(settings)}
    manager = HeatmapManager.for_inference_records(config)
    pixels = np.zeros((8, 8, 3), dtype=np.uint8)
    output = Path(manager.save_overview(tmp_path, "source", pixels))
    assert output.suffix == suffix
    with Image.open(output) as saved:
        assert saved.format == codec
        saved.load()


@pytest.mark.parametrize("value", [None, "jpgg"])
def test_invalid_record_format_reports_the_setting(tmp_path, value):
    with pytest.raises(ValueError, match=r"heatmap\.record_image_format"):
        HeatmapManager.for_inference_records({"base_dir": str(tmp_path), "record_image_format": value})


def test_failed_write_is_not_returned_as_saved(tmp_path, monkeypatch):
    manager = HeatmapManager.for_inference_records({"base_dir": str(tmp_path)})
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    with pytest.raises(OSError, match="overview_source.jpg"):
        manager.save_overview(tmp_path, "source", np.zeros((8, 8, 3), dtype=np.uint8))
