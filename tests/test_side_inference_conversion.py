"""Side release must reach Testing and persist the exact pre-response evidence."""
import copy
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from capi_config import CAPIConfig, normalize_side_white_params
from capi_database import CAPIDatabase
from capi_inference import AOIReportDefect, ImageResult
from capi_server import CAPIServer, build_dual_protocol_response
from capi_side_report import compare_side_record, record_conversion, side_inference_decision
from capi_station_adapter import create_station_adapter
from capi_web import CAPIWebHandler, ai_badge, ai_simple
from test_side_conversion_statistics import sample, save, query


def clear_row():
    row = sample(("unknown",))
    row["status"] = row["payload"]["status"] = "NO_CANDIDATES"
    row["payload"]["evidence_context"]["inference_marks"] = []
    row["payload"]["parameters"]["csjbl_match_tolerance_product_px"] = 5
    return row


@pytest.mark.parametrize("other_point", [False, True])
def test_live_side_bomb_suppression_filters_only_verified_csjbl(tmp_path, other_point):
    import cv2
    import numpy as np
    from capi_server import apply_side_white_inference, resolve_front_judgment
    from test_qjpg_report_response import _image_result, _tile

    image = np.zeros((500, 700), np.uint8)
    cv2.rectangle(image, (50, 50), (650, 450), 90, -1)
    cv2.imwrite(str(tmp_path / "W0F00000_090850.tif"), image)
    cv2.circle(image, (165, 165), 8, 120, -1)
    cv2.imwrite(str(tmp_path / "SW0F00000_090851.tif"), image)
    config = CAPIConfig(side_white_detection_enabled=True, bomb_match_tolerance=20)
    parsed = {"image_dir": str(tmp_path), "glass_id": "SIDE-BOMB", "model_id": "MODEL",
              "machine_no": "CAPI10", "machine_judgment": "OK", "_resolved_product_resolution": [600, 400],
              "bomb_info": {"image_prefix": "W0F00000", "defect_type": "point", "coordinates": [[115, 115]]}}
    defects = [AOIReportDefect("CSJBL", 113, 132, "W0F00000")]
    if other_point:
        defects.append(AOIReportDefect("CSJBL", 113, 136, "W0F00000"))
    original, details, _ = resolve_front_judgment(parsed, [], "OK", "[]", defects, None)
    judgment = apply_side_white_inference(parsed, [], original, details, {"W0F00000": defects},
                                          config, tmp_path / "evidence")
    payload = parsed["_side_white_payload"]
    assert payload["bombs"][0]["status"] == "matched"
    assert payload["evidence_context"]["bomb_match_tolerance"] == 20
    decision = payload["inference_decision"]
    assert decision["points"][0]["status"] == "bomb_suppressed"
    assert decision["points"][0]["bomb_ids"] == [1]
    assert decision["conversion"]["bomb_points"] == 1
    assert judgment == ("NG" if other_point else "OK-s")
    response = build_dual_protocol_response(parsed, judgment, [], config)
    assert "CSJBL0011300132W0F00000" not in response
    if other_point:
        assert decision["points"][1]["status"] == "unverified"
        assert "CSJBL0011300136W0F00000" in response
    else:
        assert ";OK;OK" in response and response.endswith(";OK,")

    # Front verification records still go to QJPG even when AOI receives OK.
    front = _image_result("W0F00000_090850.tif", mark_text="R5")
    tile = _tile(0, 165, 165)
    tile.is_bomb = tile.is_aoi_coord_tile = True
    tile.aoi_product_x, tile.aoi_product_y = 114, 117
    front.tiles = [tile]
    front.anomaly_tiles = [(tile, 1.0, None)]
    response = build_dual_protocol_response(parsed, judgment, [front], config)
    assert "NGPCDK30011400117W0F00000" in response
    assert "CSJBL0011300132W0F00000" not in response


def bomb_row():
    row = clear_row()
    row["status"] = row["payload"]["status"] = "CANDIDATES"
    payload = row["payload"]
    payload["parameters"].update(bomb_check_enabled=True, bomb_tolerance_product_px=50,
                                 csjbl_release_guard_radius_product_px=10)
    payload["evidence_context"]["bomb_match_tolerance"] = 20
    payload["bombs"] = [{"id": 1, "image_prefix": "W0F00000", "type": "point", "status": "matched",
                         "product_coordinates": [[430, 80]], "candidate_ids": [1],
                         "side_tolerance_polygon": [[380, 30], [480, 30], [480, 130], [380, 130]]}]
    payload["candidates"] = [{"id": 1, "disposition": "retained", "bomb_ids": [1],
                              "side_contour": [[425, 75], [435, 75], [435, 85], [425, 85]]}]
    return row


@pytest.mark.parametrize("left, remaining_area, status", [
    (200, 35, "bomb_suppressed"), (455, 35, "matched"), (460, 35, "guarded"),
    (200, 34, "unverified"), (200, None, "unverified"),
])
def test_bomb_with_collapsed_side_outline_uses_only_intact_measured_support(left, remaining_area, status):
    row = bomb_row()
    # T3661DD4NE18 #24, with its left tip translated to (left, 100).
    measured = [[left + 11, 98], [left + 10, 99], [left + 1, 99], [left, 100],
                [left + 15, 100], [left + 15, 99], [left + 14, 98]]
    row["payload"]["candidates"].append({
        "id": 24, "disposition": "retained", "side_bbox": [left, 98, 16, 3],
        "side_contour": [[left + 15, 99], [left, 100]], "area_px": 35,
        "remaining_contours": [measured], "remaining_area_px": remaining_area,
    })
    before = copy.deepcopy(row)
    decision = side_inference_decision(row)
    point = decision["points"][0]
    assert point["status"] == status
    assert point.get("bomb_ids", []) == ([1] if status == "bomb_suppressed" else [])
    assert decision["final_judgment"] == ("OK-s" if status == "bomb_suppressed" else "NG")
    assert row == before


@pytest.mark.parametrize("problem", ["missed", "disabled", "unverified_candidate", "screen", "side_limit",
                                     "incomplete", "truncated", "other_ng", "retained", "guard"])
def test_bomb_suppression_needs_matching_evidence_and_no_residual(problem):
    row = bomb_row()
    payload = row["payload"]
    if problem == "missed":
        payload["bombs"][0]["status"] = "missed"
    elif problem == "disabled":
        payload["parameters"]["bomb_check_enabled"] = False
    elif problem == "unverified_candidate":
        payload["candidates"] = []
    elif problem == "screen":
        row["aoi_machine_coords"]["R0F00000"] = row["aoi_machine_coords"].pop("W0F00000")
        row["ng_details"][0]["image"] = "R0F00000"
    elif problem == "side_limit":
        payload["parameters"]["bomb_tolerance_product_px"] = 19
    elif problem == "incomplete":
        payload["candidates"][0]["side_contour"] = []
    elif problem == "truncated":
        payload["truncated"] = True
    elif problem == "other_ng":
        row["ng_details"].append({"image": "B0F00000", "type": "ai_defect"})
    else:
        x = 455 if problem == "retained" else 460
        payload["candidates"].append({"id": 2, "disposition": "retained",
                                      "side_contour": [[x, 90], [x + 3, 90], [x + 3, 110], [x, 110]]})
    decision = side_inference_decision(row)
    assert not decision["converted"] and decision["final_judgment"] == "NG"
    assert decision["conversion"]["bomb_points"] == int(problem == "other_ng")


def test_side_line_bomb_uses_finite_segment_and_inclusive_distance():
    row = bomb_row()
    bomb = row["payload"]["bombs"][0]
    bomb.update(type="line", product_coordinates=[[380, 80], [450, 80]])
    assert side_inference_decision(row)["converted"]
    bomb["product_coordinates"][1][0] = 449
    assert not side_inference_decision(row)["converted"]


def test_side_bomb_historical_projection_uses_saved_side_tolerance_and_counts_mixed_once():
    row = bomb_row()
    payload = row["payload"]
    del payload["evidence_context"]["bomb_match_tolerance"]
    payload["bombs"][0]["product_coordinates"] = [[429, 80]]
    second = {"defect_code": "CSJBL", "product_x": 50, "product_y": 50}
    row["aoi_machine_coords"]["W0F00000"].append(second)
    row["ng_details"].append({**second, "image": "W0F00000", "type": "aoi_passthrough"})
    before = copy.deepcopy(row)
    comparison = compare_side_record(row, tolerance=0)
    assert [point["status"] for point in comparison["points"]] == ["bomb_suppressed", "no_anomaly"]
    assert comparison["points"][0]["bomb_tolerance_product_px"] == 50
    assert record_conversion(row, comparison)["category"] == "mixed"
    assert row == before


def test_bomb_release_is_distinct_from_clear_in_statistics_and_detail(tmp_path):
    db = CAPIDatabase(str(tmp_path / "bomb.db"))
    row = bomb_row()
    record_id, _ = save(db, row)
    report = query(db, conversion="eligible_bomb")
    assert report["total"] == 1
    summary = report["conversion_summary"]
    assert summary["bomb"] == {"points": 1, "records": 1}
    assert summary["scope"]["scenarios"]["bomb"]["converted"] == 1
    assert summary["clear"]["points"] == 0
    CAPIWebHandler.init_jinja()
    html = CAPIWebHandler.jinja_env.get_template("_side_white_result.html").render(detail=db.get_record_detail(record_id))
    assert "炸彈屏蔽 → OK" in html and "B1（容差 20 產品 px）" in html


@pytest.mark.parametrize("distance,blocked", [(0, True), (4, True), (5, True), (5.1, False), (6, False)])
@pytest.mark.parametrize("preview_radius", [0, 50])
def test_distance_to_contour_is_inclusive_and_independent_of_reference_radius(distance, blocked, preview_radius):
    row = clear_row()
    # Product and camera spaces are identical in this fixture.
    x = row["ng_details"][0]["product_x"] + distance
    contour = [[x, 90], [x + 10, 90], [x + 10, 110], [x, 110]]
    row["status"] = row["payload"]["status"] = "CANDIDATES"
    row["payload"]["candidates"] = [{"id": 1, "side_contour": contour, "disposition": "retained"}]
    before = copy.deepcopy(row)
    comparison = compare_side_record(row, preview_radius)
    point = comparison["points"][0]
    assert point["status"] == ("matched" if blocked else "no_anomaly")
    assert record_conversion(row, comparison)["eligible"] == (not blocked)
    assert point["retained_candidate_ids"] == ([1] if blocked else [])
    assert row == before


def test_tolerance_uses_product_distance_with_scaled_camera_geometry():
    row = clear_row()
    row["payload"]["front_size"] = row["payload"]["side_size"] = [1000, 600]
    row["payload"]["mapping"]["front_polygon"] = [[0, 0], [1000, 0], [1000, 600], [0, 600]]
    row["status"] = row["payload"]["status"] = "CANDIDATES"
    # AOI is (900, 200) in camera pixels. Eight camera pixels = four product px.
    row["payload"]["candidates"] = [{"id": 1, "disposition": "retained",
        "side_contour": [[908, 190], [918, 190], [918, 210], [908, 210]]}]
    comparison = compare_side_record(row)
    assert comparison["points"][0]["status"] == "matched"
    assert comparison["points"][0]["nearest_retained_distance_product_px"] == pytest.approx(4)


@pytest.mark.parametrize("problem", ["no_image", "error", "not_run", "truncated", "mapping", "outside",
                                   "malformed_candidate", "other_ng", "missing_ng", "bomb"])
def test_missing_or_uncovered_evidence_cannot_release_whole_panel(problem):
    row = clear_row()
    payload = row["payload"]
    if problem in {"no_image", "error", "not_run"}:
        row["status"] = payload["status"] = {"no_image": "NO_IMAGE", "error": "ERROR", "not_run": "NOT_RUN"}[problem]
    elif problem == "truncated":
        payload["truncated"] = True
    elif problem == "mapping":
        payload["mapping"]["status"] = "unavailable"
    elif problem == "outside":
        payload["mapping"]["matrix"][0][2] = 1000
    elif problem == "malformed_candidate":
        payload["candidates"] = [{"id": 1, "side_contour": []}]
    elif problem == "other_ng":
        row["ng_details"].append({"image": "R0F00000", "type": "ai_defect"})
    elif problem == "missing_ng":
        row["ng_details"] = []
    else:
        payload["bombs"] = [{"id": 1, "side_tolerance_polygon": [[454, 90], [464, 90], [464, 110], [454, 110]]}]
    decision = side_inference_decision(row)
    assert not decision["converted"] and decision["final_judgment"] == "NG"


def test_mixed_mark_and_clear_points_are_one_panel_and_ok_s_is_counted_as_ok(tmp_path):
    db = CAPIDatabase(str(tmp_path / "mixed.db"))
    row = sample(("mark", "unknown"))
    decision = side_inference_decision(row)
    assert decision["converted"] and decision["conversion"]["category"] == "mixed"
    assert [p["status"] for p in decision["points"]] == ["mark_suppressed", "no_anomaly"]
    row["payload"]["inference_decision"] = decision
    record_id, _ = save(db, row, judgment="OK-s")
    report = query(db)
    assert report["conversion_summary"]["converted_records"] == 1
    assert report["conversion_summary"]["eligible_records"] == 0
    assert report["conversion_summary"]["scope"]["ok"] == 1
    assert report["conversion_summary"]["scope"]["other"] == 0
    assert db.get_shift_statistics_for("2026-10-22", "day")["ok_count"] == 1
    assert query(db, conversion="clear")["total"] == 1
    assert db.search_records(ai_judgment="OK")[1] == 1
    detail = db.get_record_detail(record_id)
    assert "最終判定 OK-s" in detail["inference_log"]
    assert "側拍轉 OK" in detail["inference_log"]
    assert ai_simple("OK-s") == "OK-s" and ai_badge("OK-s") == "badge-ok-s"
    CAPIWebHandler.init_jinja()
    html = CAPIWebHandler.jinja_env.get_template("_side_white_result.html").render(detail=detail)
    assert "OK-s · 側拍轉 OK" in html and "AOI 位置無異常 → OK" in html
    assert "判定距離容錯" in html


@pytest.mark.parametrize("rotated", [False, True])
def test_real_side_detection_releases_clear_location_and_keeps_generated_evidence(tmp_path, rotated):
    import cv2
    import numpy as np
    from capi_server import apply_side_white_inference
    from capi_side_white import snapshot_context

    raw = np.zeros((500, 700), np.uint8)
    cv2.rectangle(raw, (50, 50), (650, 450), 90, -1)
    front = tmp_path / "W0F00000_120000.tif"
    side = tmp_path / "SW0F00000_120000.tif"
    cv2.imwrite(str(front), raw)
    cv2.imwrite(str(side), raw)
    config = CAPIConfig(side_white_detection_enabled=True, inference_rotate_180_enabled=rotated)
    parsed = {"image_dir": str(tmp_path), "glass_id": "REAL-SIDE", "model_id": "GN140JCAL010S",
              "machine_no": "CAPI1", "machine_judgment": "NG",
              "aoi_passthrough_records": ["CSJBL0096000600W0F00000"]}
    report = {"W0F00000": [AOIReportDefect("CSJBL", 960, 600, "W0F00000")]}
    details = json.dumps([{"image": "W0F00000", "type": "aoi_passthrough", "defect_code": "CSJBL",
                           "product_x": 960, "product_y": 600}])
    judgment = apply_side_white_inference(parsed, [], "NG", details, report, config,
                                          tmp_path / "evidence", snapshot_context(config, None, parsed))
    assert judgment == "OK-s"
    payload = parsed["_side_white_payload"]
    assert payload["status"] == "NO_CANDIDATES"
    assert payload["inference_decision"]["points"][0]["status"] == "no_anomaly"
    assert payload["inference_decision"]["match_tolerance_product_px"] == 5
    assert payload["rotation_applied"] == rotated
    assert payload["artifacts"] and all(Path(p).is_file() for p in payload["artifacts"].values())
    assert build_dual_protocol_response(parsed, judgment, [], config).endswith(";OK,")


@pytest.mark.parametrize("other_ng", [False, True])
@pytest.mark.parametrize("within_spec", [False, True])
def test_live_process_converts_before_response_and_background_reuses_payload(tmp_path, monkeypatch, other_ng, within_spec):
    import capi_server
    row = clear_row()
    row["payload"]["evidence_context"]["product_resolution"] = [500, 300]
    payload = copy.deepcopy(row["payload"])
    inspect = MagicMock(return_value=payload)
    monkeypatch.setattr("capi_side_white.inspect_side_white_folder", inspect)
    monkeypatch.setattr(capi_server, "results_to_db_data", lambda *_: [])
    monkeypatch.setattr(capi_server, "aggregate_judgment", lambda _: (
        "NG" if other_ng else "OK", json.dumps([{"type": "ai_defect", "image": "R0F00000"}] if other_ng else [])))
    config = CAPIConfig(side_white_detection_enabled=True)
    result = ImageResult(image_path=tmp_path / "W0F00000.tif", image_size=(500, 300),
                         otsu_bounds=(0, 0, 500, 300), exclusion_regions=[], tiles=[],
                         excluded_tile_count=0, processed_tile_count=0, processing_time=0., mark_text="MA")
    report = {"W0F00000": [AOIReportDefect("CSJBL", 450, 100, "W0F00000")]}
    inferencer = SimpleNamespace(config=config, process_panel=MagicMock(
        return_value=([result], None, False, "", False, None, report)))
    server = CAPIServer.__new__(CAPIServer)
    server.path_mapping = {}
    server.cpu_workers = 1
    server._gpu_lock = threading.Lock()
    server.station_adapter = create_station_adapter("capi")
    server._get_or_create_inferencer = lambda _: inferencer
    server._maybe_clear_cuda_cache_after_panel = MagicMock()
    server._evaluate_within_spec_for_inference = MagicMock(return_value={"converted": within_spec})
    server.heatmap_manager = SimpleNamespace(base_dir=tmp_path / "heatmaps", save_panel_heatmaps=lambda **kw: {})
    server.db = CAPIDatabase(str(tmp_path / "live.db"))
    server.save_overview = server.save_tile_detail = False
    parsed = {"glass_id": "SIDE1", "model_id": "MODEL", "machine_no": "CAPI1",
              "machine_judgment": "NG", "resolution": (500, 300), "image_dir": str(tmp_path)}
    judgment, ng_details, results, *_ = server._process_request(parsed)
    assert judgment == ("NG" if other_ng and not within_spec else "OK-s")
    assert json.loads(ng_details)[-1]["defect_code"] == "CSJBL"  # Original NG evidence remains available.
    assert server._evaluate_within_spec_for_inference.call_count == int(other_ng)
    response = build_dual_protocol_response(parsed, judgment, results, config)
    assert "CSJBL" not in response  # Side points are released even when regular NG remains.
    if other_ng and not within_spec:
        assert judgment == "NG"
    else:
        assert response == "AOI@SIDE1;MODEL;CAPI1;NG;OK\r\n@QJPG-SIDE1;OK;MA;OK,"
    server._save_results_async(("test", 1), parsed, results, judgment, ng_details,
                               "2026-10-30 12:00:00", "2026-10-30 12:00:01", .1,
                               aoi_report=report, client_response_text=response, side_white_enabled=True)
    inspect.assert_called_once()
    saved = server.db.get_record_detail(1)
    assert saved["ai_judgment"] == judgment and saved["client_response_text"] == response
    assert saved["side_white_result"]["payload"]["inference_decision"] == payload["inference_decision"]
    assert "最終判定 " + judgment in saved["inference_log"]


@pytest.mark.parametrize("guarded", [False, True])
def test_rerun_applies_same_release_and_preserves_original_sent_response(tmp_path, monkeypatch, guarded):
    import capi_server
    row = clear_row()
    if guarded:
        row["payload"]["parameters"] = normalize_side_white_params()
        row["status"] = row["payload"]["status"] = "CANDIDATES"
        row["payload"]["candidates"] = [{"id": 1, "disposition": "retained",
            "side_contour": [[459.52144, 90], [470, 90], [470, 110], [459.52144, 110]]}]
    payload = copy.deepcopy(row["payload"])
    payload["evidence_context"]["product_resolution"] = [500, 300]
    inspect = MagicMock(return_value=payload)
    monkeypatch.setattr("capi_side_white.inspect_side_white_folder", inspect)
    monkeypatch.setattr(capi_server, "aggregate_judgment", lambda _: ("OK", "[]"))
    monkeypatch.setattr(capi_server, "results_to_db_data", lambda *_: [])
    monkeypatch.setattr(capi_server.InferenceLogCapture, "start_capture", lambda: None)
    monkeypatch.setattr(capi_server.InferenceLogCapture, "stop_capture", lambda: "")
    config = CAPIConfig(side_white_detection_enabled=True)
    result = ImageResult(image_path=tmp_path / "W0F00000.tif", image_size=(500, 300),
                         otsu_bounds=(0, 0, 500, 300), exclusion_regions=[], tiles=[],
                         excluded_tile_count=0, processed_tile_count=0, processing_time=0., mark_text="MA")
    report = {"W0F00000": [AOIReportDefect("CSJBL", 450, 100, "W0F00000")]}
    inferencer = SimpleNamespace(config=config, station_adapter=create_station_adapter("capi"),
        process_panel=MagicMock(return_value=([result], None, False, "", False, None, report)))
    db = CAPIDatabase(str(tmp_path / "rerun.db"))
    record_id, _ = save(db, row)
    with db._get_conn() as conn:
        conn.execute("UPDATE inference_records SET image_dir=?, client_response_text='original NG' WHERE id=?",
                     (str(tmp_path), record_id))
    cls = CAPIWebHandler
    for name, value in {"inferencer": inferencer, "_capi_server_instance": None, "db": db,
                        "_gpu_lock": None, "_rerun_lock": threading.Lock(),
                        "_rerun_tasks": {record_id: {"status": "running"}}, "heatmap_manager": None,
                        "heatmap_base_dir": str(tmp_path / "heatmaps")}.items():
        monkeypatch.setattr(cls, name, value, raising=False)
    cls._rerun_worker(record_id, db.get_record_detail(record_id))
    assert cls._rerun_tasks[record_id]["status"] == "done", cls._rerun_tasks[record_id]
    saved = db.get_record_detail(record_id)
    assert saved["ai_judgment"] == ("NG" if guarded else "OK-s")
    assert saved["client_response_text"] == "original NG"
    assert ("NGCSJBL0045000100W0F00000," if guarded else "@QJPG-REPEATED;OK;MA;OK,") in saved["inference_log"]
    assert ("位置待確認" if guarded else "側拍轉 OK") in saved["inference_log"]
    assert saved["side_white_result"]["payload"]["inference_decision"]["converted"] == (not guarded)
    inspect.assert_called_once()


def test_side_inspection_exception_preserves_ng_and_passthrough_reply(tmp_path, monkeypatch):
    from capi_server import apply_side_white_inference
    monkeypatch.setattr("capi_side_white.inspect_side_white_folder", MagicMock(side_effect=OSError("unreadable")))
    row = clear_row()
    parsed = {"image_dir": str(tmp_path), "glass_id": "FAIL", "aoi_passthrough_records": ["CSJBL0045000100W0F00000"]}
    config = CAPIConfig(side_white_detection_enabled=True)
    judgment = apply_side_white_inference(parsed, [], "NG", json.dumps(row["ng_details"]), {}, config,
                                          tmp_path / "evidence", coords=row["aoi_machine_coords"])
    assert judgment == "NG" and parsed["_side_white_payload"]["status"] == "ERROR"
    assert build_dual_protocol_response(parsed, judgment, [], config).endswith(";NGCSJBL0045000100W0F00000,")


def test_live_guard_preserves_original_csjbl_in_testing_reply(tmp_path, monkeypatch):
    from capi_server import apply_side_white_inference
    from test_side_release_guard import guard_row

    row = guard_row()
    payload = copy.deepcopy(row["payload"])
    inspect = MagicMock(return_value=payload)
    monkeypatch.setattr("capi_side_white.inspect_side_white_folder", inspect)
    parsed = {"image_dir": str(tmp_path), "glass_id": "GUARDED",
              "aoi_passthrough_records": ["CSJBL0045000100W0F00000"]}
    config = CAPIConfig(side_white_detection_enabled=True)
    judgment = apply_side_white_inference(parsed, [], "NG", json.dumps(row["ng_details"]), {}, config,
                                          tmp_path / "evidence", coords=json.dumps(row["aoi_machine_coords"]))
    assert judgment == "NG"
    assert parsed["_side_white_payload"]["inference_decision"]["points"][0]["status"] == "guarded"
    assert build_dual_protocol_response(parsed, judgment, [], config).endswith(";NGCSJBL0045000100W0F00000,")
    inspect.assert_called_once()


@pytest.mark.parametrize("value", [-1, 501, 1.5, True, float("nan")])
def test_invalid_match_tolerances_are_rejected(value):
    with pytest.raises(ValueError, match="距離容錯"):
        normalize_side_white_params({"csjbl_match_tolerance_product_px": value})
