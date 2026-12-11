from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from capi_edge_cv import EdgeDefect
from capi_heatmap import HeatmapManager
from capi_inference import ImageResult, TileInfo
from capi_server import results_to_db_data


def panel_result():
    pixels = np.full((128, 128), 64, dtype=np.uint8)
    tile = TileInfo(tile_id=8, x=0, y=0, width=128, height=128, image=pixels)
    result = ImageResult(
        image_path=Path("panel.v1.tif"), image_size=(128, 128), otsu_bounds=(0, 0, 128, 128),
        exclusion_regions=[], tiles=[tile], excluded_tile_count=0, processed_tile_count=1,
        processing_time=0.1,
    )
    result.anomaly_tiles = [(tile, 0.9, np.ones((128, 128), dtype=np.float32))]
    result.edge_defects = [EdgeDefect(side="top", area=16, bbox=(64, 0, 4, 4), center=(66, 2))]
    inferencer = SimpleNamespace(
        config=SimpleNamespace(dust_heatmap_iou_threshold=0.3),
        _read_detection_image=lambda _path: pixels,
        visualize_inference_result=lambda _path, _result: pixels,
    )
    return result, inferencer


def db_paths(result, info):
    image = results_to_db_data([result], info)[0]
    return [image["heatmap_path"], image["tiles"][0]["heatmap_path"],
            image["edge_defects"][0]["heatmap_path"]]


@pytest.mark.parametrize("save_format", ["jpg", "png"])
def test_panel_db_uses_paths_from_this_save_only(tmp_path, save_format):
    result, inferencer = panel_result()
    manager = HeatmapManager(base_dir=str(tmp_path), save_format=save_format)
    save_dir = manager.get_save_dir("glass", "20261211")
    stems = ["overview_panel.v1", "heatmap_panel.v1_tile8", "edge_panel.v1_top_0"]
    old_format = "png" if save_format == "jpg" else "jpg"
    for stem in stems:
        (save_dir / f"{stem}.{old_format}").touch()
    info = manager.save_panel_heatmaps("glass", [result], inferencer, date_str="20261211")
    expected = [str(save_dir / f"{stem}.{save_format}") for stem in stems]
    assert db_paths(result, info) == expected == info["files"]
    assert all(Path(path).stat().st_size > 0 for path in expected)

    # A repeat in the same folder skips every image; even the edge object
    # still has its previous _heatmap_path.
    skipped = manager.save_panel_heatmaps(
        "glass", [result], inferencer, save_overview=False, save_tile_detail=False,
        date_str="20261211",
    )
    assert db_paths(result, skipped) == ["", "", ""]


def test_legacy_directory_only_still_resolves_png_paths(tmp_path):
    result, _ = panel_result()
    expected = [tmp_path / name for name in (
        "overview_panel.v1.png", "heatmap_panel.v1_tile8.png", "edge_panel.v1_top_0.png",
    )]
    for path in expected:
        path.touch()
    result.edge_defects[0]._heatmap_path = str(expected[2])
    assert db_paths(result, {"dir": str(tmp_path)}) == list(map(str, expected))


def test_failed_tile_write_does_not_register_its_old_file(tmp_path, monkeypatch):
    result, inferencer = panel_result()
    manager = HeatmapManager(base_dir=str(tmp_path), save_format="jpg")
    save_dir = manager.get_save_dir("glass", "20261211")
    (save_dir / "heatmap_panel.v1_tile8.jpg").touch()

    def fail(*args, **kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr(manager, "save_tile_heatmap", fail)
    info = manager.save_panel_heatmaps("glass", [result], inferencer, date_str="20261211")
    assert db_paths(result, info) == [
        str(save_dir / "overview_panel.v1.jpg"), "", str(save_dir / "edge_panel.v1_top_0.jpg"),
    ]
