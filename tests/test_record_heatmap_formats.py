import io
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from capi_heatmap import HeatmapManager
from capi_web import CAPIWebHandler, get_img_stem


@pytest.mark.parametrize("template", ["record_detail.html", "record_detail_v3.html"])
@pytest.mark.parametrize("extension, mime_type", [("jpg", "image/jpeg"), ("png", "image/png")])
def test_record_uses_and_serves_exact_stored_heatmap_paths(tmp_path, template, extension, mime_type):
    folder = tmp_path / "20261211" / "panel"
    folder.mkdir(parents=True)
    def stored(stem):
        path = folder / f"{stem}.{extension}"
        assert cv2.imwrite(str(path), np.zeros((8, 16, 3), np.uint8))
        return str(path)

    # The same directory can also hold older images and images for other records.
    unrelated = stored("overview_unrelated")
    overview, grid, coord, edge = map(stored, (
        "overview_W0F00000", "heatmap_W0F00000_tile1", "heatmap_W0F00000_tile2", "edge_W0F00000_top_0",
    ))
    tile = dict(id=1, tile_id=1, x=0, y=0, width=16, height=8, score=0.8,
                is_anomaly=True, is_aoi_coord=False, heatmap_path=grid)
    image = dict(image_name="W0F00000.tif", image_path="W0F00000.tif", heatmap_path=overview,
                 is_ng=True, max_score=0.8, inference_time_ms=1.0,
                 tiles=[tile, dict(tile, id=2, tile_id=2, is_aoi_coord=True, heatmap_path=coord)],
                 edge_defects=[dict(side="top", area=10, max_diff=9.5, heatmap_path=edge)])
    detail = dict(id=1, ai_judgment="NG", images=[image], processing_seconds=1.0, image_prefix_labels={})
    CAPIWebHandler.init_jinja()
    html = CAPIWebHandler.jinja_env.get_template(template).render(detail=detail, heatmap_base_dir=tmp_path)
    assert Path(unrelated).name not in html
    handler = CAPIWebHandler.__new__(CAPIWebHandler)
    handler.heatmap_base_dir = tmp_path
    handler.send_response, handler.send_header, handler.end_headers = MagicMock(), MagicMock(), MagicMock()
    for path in map(Path, (overview, grid, coord, edge)):
        url = f"/heatmaps/{path.relative_to(tmp_path).as_posix()}"
        assert f'src="{url}"' in html
        handler.wfile = io.BytesIO()
        handler._handle_static_file(url)
        handler.send_response.assert_called_with(200)
        handler.send_header.assert_any_call("Content-Type", mime_type)
        assert handler.wfile.getvalue() == path.read_bytes()


def test_debug_composites_stay_png_with_a_jpeg_record_writer(tmp_path):
    handler = CAPIWebHandler.__new__(CAPIWebHandler)
    handler.heatmap_manager = HeatmapManager(tmp_path, save_format="jpg")
    writer = handler._debug_tile_heatmap_manager(tmp_path)
    path = Path(writer.save_tile_heatmap(
        tmp_path, "debug_W0F00000", 0, np.zeros((32, 32), np.uint8), np.zeros((32, 32), np.float32), 0.8,
    ))
    assert path.suffix == ".png"
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert handler.heatmap_manager.save_format == "jpg"


def test_overview_name_removes_only_the_final_image_extension():
    assert get_img_stem({"image_name": "overview_W0F00000.png_notes.jpg"}) == "W0F00000.png_notes"


def test_rerun_keeps_legacy_png_while_record_points_to_this_runs_jpeg(tmp_path, monkeypatch):
    from capi_config import CAPIConfig
    from capi_station_adapter import create_station_adapter
    from test_qjpg_report_response import _image_result, _tile

    writer = HeatmapManager(tmp_path, save_format="jpg")
    panel_dir = writer.get_save_dir("PANEL001")
    original = np.full((24, 24), 33, np.uint8)
    old_path = panel_dir / "overview_W0F00000.png"
    assert cv2.imwrite(str(old_path), original)
    old_bytes = old_path.read_bytes()
    result = _image_result("W0F00000.tif")
    result.anomaly_tiles = [(_tile(1, 4, 5), 0.8, None)]
    inferencer = MagicMock()
    inferencer.config = CAPIConfig()
    inferencer.station_adapter = create_station_adapter("capi")
    inferencer.process_panel.return_value = [result], None, False, "", False, None, {}
    inferencer.visualize_inference_result.return_value = original
    server = SimpleNamespace(server_config={}, _get_or_create_inferencer=lambda model_id: inferencer)
    db = MagicMock()
    for attr, value in {"_capi_server_instance": server, "db": db, "inferencer": inferencer,
                        "_rerun_tasks": {1: {"status": "running"}}, "_rerun_lock": threading.Lock(),
                        "_gpu_lock": None, "heatmap_manager": writer}.items():
        monkeypatch.setattr(CAPIWebHandler, attr, value, raising=False)
    CAPIWebHandler._rerun_worker(1, dict(image_dir=str(tmp_path), glass_id="PANEL001", model_id="MODEL-A",
                                          heatmap_dir=str(panel_dir)))
    assert CAPIWebHandler._rerun_tasks[1]["status"] == "done", CAPIWebHandler._rerun_tasks[1]
    (row,) = db.update_record_for_rerun.call_args.kwargs["image_results_data"]
    new_path = old_path.with_suffix(".jpg")
    assert Path(row["heatmap_path"]) == new_path
    assert new_path.read_bytes().startswith(b"\xff\xd8")
    assert old_path.read_bytes() == old_bytes
