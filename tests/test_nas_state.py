import importlib.util
import io
import json
import sqlite3
import sys
import threading
from types import SimpleNamespace

import pytest


def test_state_module_is_available():
    assert importlib.util.find_spec("capi_nas_state") is not None


def test_initialize_preserves_upgrade_boundary_and_config_schema(tmp_path):
    import capi_nas_state

    assert callable(getattr(capi_nas_state, "initialize", None))
    db = sqlite3.connect(tmp_path / "state.sqlite")
    db.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    db.executemany("INSERT INTO inference_records VALUES (?)", [(1,), (2,)])
    capi_nas_state.initialize(db)
    db.execute("INSERT INTO inference_records VALUES (3)")
    capi_nas_state.initialize(db)
    assert db.execute("SELECT baseline_record_id FROM nas_metadata WHERE singleton=1").fetchone() == (2,)
    assert db.execute("SELECT singleton, active_generation FROM nas_config_head").fetchone() == (1, None)
    assert db.execute("SELECT count(*) FROM nas_category_epochs").fetchone() == (0,)


def test_rerun_generation_is_transactional_and_persistent(tmp_path):
    import capi_nas_state as state

    assert callable(getattr(state, "generation", None))
    assert callable(getattr(state, "bump_rerun", None))
    path = tmp_path / "state.sqlite"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    db.execute("INSERT INTO inference_records VALUES (1)")
    state.initialize(db)
    db.commit()
    assert state.generation(db, 1) == 0
    assert state.bump_rerun(db, 1) == 1
    db.rollback()
    assert state.generation(db, 1) == 0
    assert state.bump_rerun(db, 1) == 1
    db.commit()
    db.close()
    db = sqlite3.connect(path)
    state.initialize(db)
    assert state.generation(db, 1) == 1
    assert state.bump_rerun(db, 1) == 2


def test_event_keeps_captured_generation_and_path_after_source_deleted(tmp_path):
    import capi_nas_state as state

    assert callable(getattr(state, "record_event", None))
    db = sqlite3.connect(tmp_path / "state.sqlite")
    db.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    db.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)")
    db.execute("INSERT INTO inference_records VALUES (1)")
    db.execute("INSERT INTO image_results VALUES (11, 1, 'old.png')")
    state.initialize(db)
    old = state.generation(db, 1)
    state.bump_rerun(db, 1)
    event_id = state.record_event(db, 1, old, "overview", 11)
    db.execute("DELETE FROM image_results WHERE id=11")
    assert db.execute("SELECT generation, source_snapshot FROM nas_events WHERE id=?", (event_id,)).fetchone() == (0, 'old.png')


def test_late_side_event_retains_original_generation_and_payload(tmp_path):
    import capi_nas_state as state

    db = sqlite3.connect(tmp_path / "state.sqlite")
    db.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    db.execute("CREATE TABLE side_white_results(id INTEGER PRIMARY KEY, record_id INTEGER, payload TEXT)")
    db.execute("INSERT INTO inference_records VALUES (1)")
    db.execute('INSERT INTO side_white_results VALUES (11, 1, ?)', ('{"artifacts":{"side":"old.jpg"}}',))
    state.initialize(db)
    old = state.generation(db, 1)
    assert state.bump_rerun(db, 1) == 1
    event_id = state.record_event(db, 1, old, "side", 11)
    db.execute("DELETE FROM side_white_results WHERE id=11")
    assert db.execute("SELECT generation, source_snapshot FROM nas_events WHERE id=?", (event_id,)).fetchone() == (0, '{"artifacts":{"side":"old.jpg"}}')


def test_real_database_initializes_baseline_before_producer_runs(tmp_path):
    from capi_database import CAPIDatabase

    path = tmp_path / "real.sqlite"
    CAPIDatabase(path)
    db = sqlite3.connect(path)
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "nas_metadata" in tables
    assert db.execute("SELECT baseline_record_id FROM nas_metadata WHERE singleton=1").fetchone() == (0,)


def test_real_database_rerun_increments_even_without_images(tmp_path):
    from capi_database import CAPIDatabase

    path = tmp_path / "real.sqlite"
    db = CAPIDatabase(path)
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 0, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0,
    )
    db.update_record_for_rerun(record_id, "OK", 0, 0, "", 1.0)
    with sqlite3.connect(path) as conn:
        row = conn.execute("SELECT generation FROM nas_record_generation WHERE record_id=?", (record_id,)).fetchone()
    assert row == (1,)


def test_tracking_failure_does_not_abort_rerun_and_is_persistently_reported(tmp_path, monkeypatch):
    import capi_nas_state as state
    from capi_database import CAPIDatabase

    path = tmp_path / "real.sqlite"
    db = CAPIDatabase(path)
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 0, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0,
    )

    original = state.bump_rerun

    def fail(*args):
        original(*args)
        raise RuntimeError("synthetic tracking failure")

    monkeypatch.setattr(state, "bump_rerun", fail)
    db.update_record_for_rerun(record_id, "NG", 0, 0, "", 1.0)
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT ai_judgment FROM inference_records WHERE id=?", (record_id,)).fetchone() == ("NG",)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(nas_metadata)")}
        assert "tracking_failed" in columns
        assert conn.execute("SELECT tracking_failed FROM nas_metadata WHERE singleton=1").fetchone() == (1,)
        assert conn.execute("SELECT generation FROM nas_record_generation WHERE record_id=?", (record_id,)).fetchone() is None


@pytest.mark.parametrize("kind,table,column,value", [
    ("tile", "tile_results", "heatmap_path", "tile.png"),
    ("edge", "edge_defect_results", "heatmap_path", "edge.png"),
    ("within", "within_spec_review_log", "detail_json", '{"visuals": []}'),
])
def test_event_snapshots_all_remaining_kinds(tmp_path, kind, table, column, value):
    import capi_nas_state as state

    db = sqlite3.connect(tmp_path / "state.sqlite")
    db.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    db.execute("INSERT INTO inference_records VALUES (3)")
    if kind in ("tile", "edge"):
        db.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER)")
        db.execute("INSERT INTO image_results VALUES (8, 3)")
        db.execute(f"CREATE TABLE {table}(id INTEGER PRIMARY KEY, image_result_id INTEGER, {column} TEXT)")
        db.execute(f"INSERT INTO {table} VALUES (1, 8, ?)", (value,))
    else:
        db.execute(f"CREATE TABLE {table}(id INTEGER PRIMARY KEY, inference_record_id INTEGER, source TEXT, {column} TEXT)")
        db.execute(f"INSERT INTO {table} VALUES (1, 3, 'inference', ?)", (value,))
    state.initialize(db)
    event_id = state.record_event(db, 3, 1, kind, 1)
    db.execute(f"DELETE FROM {table}")
    assert db.execute("SELECT source_snapshot FROM nas_events WHERE id=?", (event_id,)).fetchone() == (value,)


def test_real_record_and_rerun_save_image_events_with_independent_snapshots(tmp_path):
    from capi_database import CAPIDatabase

    path = tmp_path / "real.sqlite"
    db = CAPIDatabase(path)
    def image(path):
        return {"image_name": "x", "image_path": "x", "heatmap_path": path}
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 1, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0,
        image_results_data=[image("old.png")],
    )
    db.update_record_for_rerun(record_id, "OK", 1, 0, "", 1.0,
                               image_results_data=[image("new.png")])
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT generation, kind, source_snapshot FROM nas_events WHERE record_id=? ORDER BY id", (record_id,)).fetchall()
    assert rows == [(0, "overview", "old.png"), (1, "overview", "new.png")]


def test_real_record_saves_tile_and_edge_event_snapshots(tmp_path):
    from capi_database import CAPIDatabase

    path = tmp_path / "real.sqlite"
    db = CAPIDatabase(path)
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 1, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0,
        image_results_data=[{"image_name": "x", "image_path": "x",
            "tiles": [{"heatmap_path": "tile.png"}],
            "edge_defects": [{"heatmap_path": "edge.png"}]}],
    )
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT kind, source_snapshot FROM nas_events WHERE record_id=? ORDER BY kind", (record_id,)).fetchall()
    assert rows == [("edge", "edge.png"), ("tile", "tile.png")]


def test_real_late_side_retains_explicit_original_generation(tmp_path):
    from capi_database import CAPIDatabase

    path = tmp_path / "real.sqlite"
    db = CAPIDatabase(path)
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 0, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0,
    )
    db.update_record_for_rerun(record_id, "OK", 0, 0, "", 1.0)
    payload = {"status": "NO_CANDIDATES", "artifacts": {"side": "old.jpg"}}
    side_id = db.save_side_white_result(record_id, payload, nas_generation=0)
    with sqlite3.connect(path) as conn:
        row = conn.execute("SELECT generation, source_snapshot FROM nas_events WHERE kind='side' AND source_id=?", (side_id,)).fetchone()
        assert row is not None
        assert row[0] == 0
        assert 'old.jpg' in row[1]


def test_real_inference_within_event_uses_captured_generation(tmp_path):
    from capi_database import CAPIDatabase

    path = tmp_path / "real.sqlite"
    db = CAPIDatabase(path)
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 0, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0,
    )
    db.update_record_for_rerun(record_id, "OK", 0, 0, "", 1.0)
    saved = db.save_within_spec_review_log(None, record_id, None,
        {"visuals": [{"urls": {"mask": "/heatmaps/old.png"}}]}, 0.1,
        source="inference", nas_generation=0)
    with sqlite3.connect(path) as conn:
        row = conn.execute("SELECT generation, source_snapshot FROM nas_events WHERE kind='within' AND source_id=?", (saved["id"],)).fetchone()
        assert row is not None
        assert row[0] == 0
        assert '/heatmaps/old.png' in row[1]


@pytest.mark.parametrize("name", ["nas", "NAS_password", "Nas.Password"])
def test_generic_settings_update_rejects_reserved_nas_keys(name):
    from capi_web import CAPIWebHandler

    handler = object.__new__(CAPIWebHandler)
    body = json.dumps({"param_name": name, "new_value": "not-a-real-secret", "reason": "test"}).encode()
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    writes = []
    handler.db = SimpleNamespace(update_config_param=lambda *a, **k: writes.append(a))
    responses = []
    handler._send_json = lambda payload, status=200: responses.append((status, payload))
    handler._current_settings_user = lambda: {"username": "test"}
    handler.inferencer = None
    handler._handle_api_settings_update()
    assert responses[0][0] == 403
    assert writes == []


def test_generic_settings_and_history_hide_reserved_names_only():
    from capi_web import CAPIWebHandler

    handler = object.__new__(CAPIWebHandler)
    rows = [{"param_name": n, "param_value": "not-a-real-secret", "decoded_value": "value"}
            for n in ("nas", "NAS_password", "Nas.Password", "nasty", "other")]
    handler.db = SimpleNamespace(get_all_config_params=lambda: list(rows),
        get_config_change_history=lambda *args: list(rows))
    handler.inferencer = None
    handler._capi_server_instance = None
    handler._current_settings_user = lambda: {}
    responses = []
    handler._send_json = lambda payload, status=200: responses.append(payload)
    handler._handle_api_settings()
    params = responses[-1]["params"]
    names = {p["param_name"] for p in params}
    assert {"nasty", "other"} <= names
    assert not {"nas", "NAS_password", "Nas.Password"} & names
    handler._handle_api_settings_history({})
    assert [row["param_name"] for row in responses[-1]["history"]] == ["nasty", "other"]


@pytest.mark.parametrize("method,path", [("GET", "/api/settings/nas"),
                                         ("POST", "/api/settings/nas/test")])
def test_nas_route_dispatches_lazily(method, path, monkeypatch):
    from capi_web import CAPIWebHandler

    received = []
    monkeypatch.setitem(sys.modules, "capi_nas_web", SimpleNamespace(
        dispatch=lambda handler, verb, route: received.append((verb, route)) or True))
    handler = object.__new__(CAPIWebHandler)
    handler.path = path
    handler._send_404 = lambda *a: None
    handler._send_error = lambda *a: None
    getattr(handler, "do_" + method)()
    assert received == [(method, path)]


def test_live_save_late_side_and_within_keep_generation_zero(tmp_path):
    from capi_database import CAPIDatabase
    from capi_server import CAPIServer

    path = tmp_path / "real.sqlite"
    db = CAPIDatabase(path)
    original_save = db.save_inference_record
    def save_then_rerun(*args, **kwargs):
        record_id = original_save(*args, **kwargs)
        db.update_record_for_rerun(record_id, "OK", 0, 0, "", 1.0)
        return record_id
    db.save_inference_record = save_then_rerun
    server = CAPIServer.__new__(CAPIServer)
    server.db = db
    parsed = {"glass_id": "G", "model_id": "M", "machine_no": "X", "resolution": (10, 10),
              "machine_judgment": "OK", "image_dir": "", "_side_white_payload": {
                  "status": "NO_CANDIDATES", "artifacts": {"side": "old.jpg"}}}
    within = {"detail": {"visuals": [{"urls": {"mask": "/heatmaps/old.png"}}]}}
    server._save_results_async(("test", 1), parsed, [], "OK", "", "2026-01-01 08:00:00",
                               "2026-01-01 08:00:01", 1.0, within_spec_info=within)
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT kind, generation FROM nas_events ORDER BY kind").fetchall()
    assert rows == [("side", 0), ("within", 0)]


def test_memory_first_initialization_enables_tracking_but_keeps_reported_failure():
    import capi_nas_state as state

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    state.initialize(conn)
    assert conn.execute("SELECT tracking_failed FROM nas_metadata WHERE singleton=1").fetchone() == (0,)
    conn.execute("UPDATE nas_metadata SET tracking_failed=1")
    state.initialize(conn)
    assert conn.execute("SELECT tracking_failed FROM nas_metadata WHERE singleton=1").fetchone() == (1,)


def test_event_rejects_missing_or_foreign_source(tmp_path):
    import capi_nas_state as state

    db = sqlite3.connect(tmp_path / "state.sqlite")
    db.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    db.execute("CREATE TABLE side_white_results(id INTEGER PRIMARY KEY, record_id INTEGER, payload TEXT)")
    db.executemany("INSERT INTO inference_records VALUES (?)", [(1,), (2,)])
    db.execute('INSERT INTO side_white_results VALUES (11, 2, ?)', ('{"artifacts":{"side":"x.jpg"}}',))
    state.initialize(db)
    with pytest.raises(ValueError):
        state.record_event(db, 1, 0, "side", 11)
    with pytest.raises(ValueError):
        state.record_event(db, 1, 0, "side", 12)


def test_unknown_side_generation_preserves_business_and_marks_tracking_failed(tmp_path):
    from capi_database import CAPIDatabase

    path = tmp_path / "real.sqlite"
    db = CAPIDatabase(path)
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 0, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0,
    )
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    db.save_side_white_result(record_id, {"status": "NO_CANDIDATES", "artifacts": {"side": "x.jpg"}})
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM side_white_results").fetchone() == (1,)
        assert conn.execute("SELECT tracking_failed FROM nas_metadata").fetchone() == (1,)
        assert conn.execute("SELECT COUNT(*) FROM nas_events WHERE kind='side'").fetchone() == (0,)


def test_unavailable_nas_web_does_not_break_other_routes(monkeypatch):
    from capi_web import CAPIWebHandler

    monkeypatch.setitem(sys.modules, "capi_nas_web", None)
    handler = object.__new__(CAPIWebHandler)
    responses = []
    handler.path = "/"
    handler._handle_index = lambda query, path: responses.append(("index", path))
    handler._send_404 = lambda path: responses.append(("404", path))
    handler._send_error = lambda *args: responses.append(("error", args))
    handler.do_GET()
    handler.path = "/api/settings/nas"
    handler.do_GET()
    assert responses == [("index", "/"), ("404", "/api/settings/nas")]


@pytest.mark.parametrize("mode", ["false", "raise"])
def test_heatmap_partial_write_is_tracked_without_changing_exception(tmp_path, monkeypatch, mode):
    import numpy as np
    import capi_heatmap
    import capi_nas_state as state

    assert callable(getattr(state, "capture_write_intents", None))
    failed = tmp_path / "failed.png"
    untouched = tmp_path / "untouched.png"
    failed.write_bytes(b"old failed")
    untouched.write_bytes(b"old intact")
    manager = capi_heatmap.HeatmapManager(str(tmp_path))
    def broken(path, image, *args):
        from pathlib import Path
        Path(path).write_bytes(b"partial")
        if mode == "raise":
            raise RuntimeError("write failed")
        return False
    monkeypatch.setattr(capi_heatmap.cv2, "imwrite", broken)
    expected = RuntimeError if mode == "raise" else OSError
    with state.capture_write_intents() as writes:
        with pytest.raises(expected):
            manager._write_image(failed, np.zeros((2, 2), dtype=np.uint8))
    assert writes == [{"path": str(failed.resolve()), "succeeded": False}]
    assert untouched.read_bytes() == b"old intact"


def test_side_partial_write_is_tracked_without_changing_exception(tmp_path, monkeypatch):
    import numpy as np
    import capi_side_white
    import capi_nas_state as state

    assert callable(getattr(state, "capture_write_intents", None))
    path = tmp_path / "side.jpg"
    class Encoded:
        def tofile(self, filename):
            from pathlib import Path
            Path(filename).write_bytes(b"partial")
            raise OSError("synthetic side failure")
    monkeypatch.setattr(capi_side_white.cv2, "imencode", lambda *a, **k: (True, Encoded()))
    with state.capture_write_intents() as writes:
        with pytest.raises(OSError, match="synthetic side failure"):
            capi_side_white._save_preview(path, np.zeros((2, 2), dtype=np.uint8))
    assert writes == [{"path": str(path.resolve()), "succeeded": False}]


def test_within_false_imwrite_keeps_original_return_and_tracks_each_path(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import capi_nas_state as state
    from capi_web import _save_within_spec_dot_visuals

    assert callable(getattr(state, "capture_write_intents", None))
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: False)
    with state.capture_write_intents() as writes:
        result = _save_within_spec_dot_visuals(
            tile_crop=image, processed_crop=image, chosen={"dot_type": "black", "label": "Black", "threshold_mm": 1},
            dot_cfg={}, output_dir=tmp_path, url_prefix="/heatmaps/x", image_name="x", tile_id=1,
            crop_box=(0, 0, 2, 2), detected={"overlay": image, "mask_color": image, "diff_color": image, "candidates": []})
    assert len(result["urls"]) == 5
    assert len(writes) == 5
    assert all(not item["succeeded"] for item in writes)


def test_concurrent_heatmap_intents_are_isolated_by_thread(tmp_path, monkeypatch):
    import numpy as np
    import capi_heatmap
    import capi_nas_state as state

    assert callable(getattr(state, "capture_write_intents", None))
    manager = capi_heatmap.HeatmapManager(str(tmp_path))
    barrier = threading.Barrier(2)
    collected = {}
    def write(path, image, *args):
        from pathlib import Path
        barrier.wait(timeout=5)
        Path(path).write_bytes(b"ok")
        return True
    monkeypatch.setattr(capi_heatmap.cv2, "imwrite", write)
    def produce(name):
        path = tmp_path / name
        with state.capture_write_intents() as writes:
            manager._write_image(path, np.zeros((2, 2), dtype=np.uint8))
        collected[name] = writes
    threads = [threading.Thread(target=produce, args=(name,)) for name in ("a.png", "b.png")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert collected == {name: [{"path": str((tmp_path / name).resolve()), "succeeded": True}]
                         for name in ("a.png", "b.png")}


def test_scope_tracks_concurrent_operations_and_abort_dirties_scope(tmp_path):
    import capi_nas_state as state

    assert callable(getattr(state, "begin_scope", None))
    assert callable(getattr(state, "finish_scope", None))
    assert callable(getattr(state, "abort_scope", None))
    db = sqlite3.connect(tmp_path / "state.sqlite")
    db.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    state.initialize(db)
    scope = str(tmp_path.resolve())
    assert state.begin_scope(db, scope, "first") == 1
    assert state.begin_scope(db, scope, "second") == 2
    state.finish_scope(db, scope, "first")
    assert db.execute("SELECT epoch, dirty FROM nas_scopes WHERE scope=?", (scope,)).fetchone() == (2, 0)
    state.abort_scope(db, scope, "second")
    assert db.execute("SELECT epoch, dirty FROM nas_scopes WHERE scope=?", (scope,)).fetchone() == (2, 1)


def test_memory_path_permit_invalidates_during_write_but_unrelated_path_recovers():
    import capi_nas_state as state
    from pathlib import Path

    assert callable(getattr(state, "record_artifact", None))
    assert callable(getattr(state, "snapshot_permit", None))
    assert callable(getattr(state, "snapshot_still_valid", None))
    scope = str(Path.cwd())
    a, b = str(Path(scope) / "synthetic_a.png"), str(Path(scope) / "synthetic_b.png")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)")
    conn.execute("INSERT INTO inference_records VALUES (1)")
    conn.executemany("INSERT INTO image_results VALUES (?,1,?)", [(1, a), (2, b)])
    state.initialize(conn)
    conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    state.begin_scope(conn, scope, "a")
    event_a = state.record_event(conn, 1, 0, "overview", 1)
    state.record_artifact(conn, event_a, scope, "a", a)
    state.finish_scope(conn, scope, "a")
    conn.commit()
    first = state.snapshot_permit(conn, event_a, a)
    assert first is not None and state.snapshot_still_valid(conn, first)
    state.begin_scope(conn, scope, "b")
    conn.commit()
    assert state.snapshot_permit(conn, event_a, a) is None
    assert not state.snapshot_still_valid(conn, first)
    event_b = state.record_event(conn, 1, 0, "overview", 2)
    state.record_artifact(conn, event_b, scope, "b", b)
    state.finish_scope(conn, scope, "b")
    conn.commit()
    second = state.snapshot_permit(conn, event_a, a)
    assert second is not None and state.snapshot_still_valid(conn, second)


def test_memory_same_record_supersedes_but_cross_record_path_is_uncertain():
    import capi_nas_state as state
    from pathlib import Path

    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_shared.png")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)")
    conn.executemany("INSERT INTO inference_records VALUES (?)", [(1,), (2,)])
    conn.executemany("INSERT INTO image_results VALUES (?,?,?)", [(1, 1, path), (2, 1, path), (3, 2, path)])
    state.initialize(conn)
    conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    state.begin_scope(conn, scope, "first")
    first = state.record_event(conn, 1, 0, "overview", 1)
    state.record_artifact(conn, first, scope, "first", path)
    state.finish_scope(conn, scope, "first")
    state.begin_scope(conn, scope, "rerun")
    rerun = state.record_event(conn, 1, 1, "overview", 2)
    state.record_artifact(conn, rerun, scope, "rerun", path)
    state.finish_scope(conn, scope, "rerun")
    conn.commit()
    assert state.snapshot_permit(conn, first, path) is None
    assert state.snapshot_permit(conn, rerun, path) is not None
    state.begin_scope(conn, scope, "other")
    other = state.record_event(conn, 2, 0, "overview", 3)
    state.record_artifact(conn, other, scope, "other", path)
    state.finish_scope(conn, scope, "other")
    conn.commit()
    assert state.snapshot_permit(conn, rerun, path) is None
    assert state.snapshot_permit(conn, other, path) is None


def test_memory_overlapping_writers_same_path_are_uncertain():
    import capi_nas_state as state
    from pathlib import Path

    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_shared.png")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)")
    conn.execute("INSERT INTO inference_records VALUES (1)")
    conn.executemany("INSERT INTO image_results VALUES (?,1,?)", [(1, path), (2, path)])
    state.initialize(conn)
    conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    state.begin_scope(conn, scope, "a")
    state.begin_scope(conn, scope, "b")
    a = state.record_event(conn, 1, 0, "overview", 1)
    state.record_artifact(conn, a, scope, "a", path)
    state.finish_scope(conn, scope, "a")
    b = state.record_event(conn, 1, 0, "overview", 2)
    state.record_artifact(conn, b, scope, "b", path)
    state.finish_scope(conn, scope, "b")
    conn.commit()
    assert state.snapshot_permit(conn, a, path) is None
    assert state.snapshot_permit(conn, b, path) is None


def test_memory_failed_write_only_invalidates_the_touched_path():
    import capi_nas_state as state
    from pathlib import Path

    assert callable(getattr(state, "record_write_intents", None))
    scope = str(Path.cwd())
    a, b = str(Path(scope) / "synthetic_a.png"), str(Path(scope) / "synthetic_b.png")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)")
    conn.execute("INSERT INTO inference_records VALUES (1)")
    conn.executemany("INSERT INTO image_results VALUES (?,1,?)", [(1, a), (2, b)])
    state.initialize(conn)
    conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    state.begin_scope(conn, scope, "first")
    events = [state.record_event(conn, 1, 0, "overview", i) for i in (1, 2)]
    for event, path in zip(events, (a, b)):
        state.record_artifact(conn, event, scope, "first", path)
    state.finish_scope(conn, scope, "first")
    state.begin_scope(conn, scope, "failure")
    state.record_write_intents(conn, scope, "failure", [{"path": a, "succeeded": False}])
    state.finish_scope(conn, scope, "failure")
    conn.commit()
    assert state.snapshot_permit(conn, events[0], a) is None
    assert state.snapshot_permit(conn, events[1], b) is not None


def test_memory_finish_wrong_scope_does_not_mutate_owner():
    import capi_nas_state as state
    from pathlib import Path

    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_a.png")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)")
    conn.execute("INSERT INTO inference_records VALUES (1)")
    conn.execute("INSERT INTO image_results VALUES (1,1,?)", (path,))
    state.initialize(conn)
    state.begin_scope(conn, scope, "first")
    event = state.record_event(conn, 1, 0, "overview", 1)
    state.record_artifact(conn, event, scope, "first", path)
    state.finish_scope(conn, scope, "first")
    state.begin_scope(conn, scope, "second")
    state.record_write_intents(conn, scope, "second", [{"path": path, "succeeded": False}])
    with pytest.raises(ValueError):
        state.finish_scope(conn, str(Path(scope) / "other"), "second")
    assert conn.execute("SELECT uncertain FROM nas_path_owner").fetchone() == (0,)


def test_memory_tracker_failure_preserves_writer_and_reports_capture_failure():
    import capi_nas_state as state
    import capi_heatmap
    import numpy as np

    manager = capi_heatmap.HeatmapManager.__new__(capi_heatmap.HeatmapManager)
    manager.save_format = "png"
    def broken_path(*args):
        raise OSError("synthetic tracking failure")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(state, "Path", broken_path)
        patch.setattr(capi_heatmap.cv2, "imwrite", lambda *a, **k: True)
        with state.capture_write_intents() as writes:
            assert manager._write_image("synthetic.png", np.zeros((2, 2), dtype=np.uint8)) == "synthetic.png"
        assert getattr(writes, "failed", False) is True


def test_memory_side_artifact_links_only_referenced_path():
    import capi_nas_state as state
    from pathlib import Path

    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_side.jpg")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE side_white_results(id INTEGER PRIMARY KEY, record_id INTEGER, payload TEXT)")
    conn.execute("INSERT INTO inference_records VALUES (1)")
    conn.execute("INSERT INTO side_white_results VALUES (1,1,?)", (json.dumps({"artifacts": {"side": path}}),))
    state.initialize(conn)
    conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    state.begin_scope(conn, scope, "side")
    event = state.record_event(conn, 1, 0, "side", 1)
    state.record_artifact(conn, event, scope, "side", path)
    with pytest.raises(ValueError):
        state.record_artifact(conn, event, scope, "side", str(Path(scope) / "foreign.jpg"))
    state.finish_scope(conn, scope, "side")
    conn.commit()
    assert state.snapshot_permit(conn, event, path) is not None


def test_memory_within_artifact_requires_safe_referenced_heatmap_url():
    import capi_nas_state as state
    from pathlib import Path

    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_mask.png")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE within_spec_review_log(id INTEGER PRIMARY KEY, inference_record_id INTEGER, source TEXT, detail_json TEXT)")
    conn.execute("INSERT INTO inference_records VALUES (1)")
    detail = {"visuals": [{"urls": {"mask": "/heatmaps/synthetic_mask.png", "bad": "/heatmaps/../secret.png"}}]}
    conn.execute("INSERT INTO within_spec_review_log VALUES (1,1,'inference',?)", (json.dumps(detail),))
    state.initialize(conn)
    conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    state.begin_scope(conn, scope, "within")
    event = state.record_event(conn, 1, 0, "within", 1)
    state.record_artifact(conn, event, scope, "within", path, heatmap_root=scope)
    with pytest.raises(ValueError):
        state.record_artifact(conn, event, scope, "within", str(Path(scope).parent / "secret.png"), heatmap_root=scope)
    state.finish_scope(conn, scope, "within")
    conn.commit()
    assert state.snapshot_permit(conn, event, path) is not None


def test_memory_old_generation_cannot_use_newer_owner_from_same_operation():
    import capi_nas_state as state
    from pathlib import Path

    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_a.png")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)")
    conn.execute("INSERT INTO inference_records VALUES (1)")
    conn.executemany("INSERT INTO image_results VALUES (?,1,?)", [(1, path), (2, path)])
    state.initialize(conn)
    conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    state.begin_scope(conn, scope, "op")
    first = state.record_event(conn, 1, 0, "overview", 1)
    second = state.record_event(conn, 1, 1, "overview", 2)
    state.record_artifact(conn, first, scope, "op", path)
    state.record_artifact(conn, second, scope, "op", path)
    state.finish_scope(conn, scope, "op")
    conn.commit()
    assert state.snapshot_permit(conn, first, path) is None
    assert state.snapshot_permit(conn, second, path) is not None


def test_memory_parent_scope_writer_blocks_child_snapshot():
    import capi_nas_state as state
    from pathlib import Path

    parent = str(Path.cwd())
    child = str(Path(parent) / "synthetic_child")
    path = str(Path(child) / "synthetic_a.png")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)")
    conn.execute("INSERT INTO inference_records VALUES (1)")
    conn.execute("INSERT INTO image_results VALUES (1,1,?)", (path,))
    state.initialize(conn)
    conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    state.begin_scope(conn, child, "child")
    event = state.record_event(conn, 1, 0, "overview", 1)
    state.record_artifact(conn, event, child, "child", path)
    state.finish_scope(conn, child, "child")
    conn.commit()
    permit = state.snapshot_permit(conn, event, path)
    assert permit is not None
    state.begin_scope(conn, parent, "parent")
    conn.commit()
    assert state.snapshot_permit(conn, event, path) is None
    assert not state.snapshot_still_valid(conn, permit)


def test_memory_duplicate_operation_does_not_increment_scope_epoch():
    import capi_nas_state as state
    from pathlib import Path

    scope = str(Path.cwd())
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    state.initialize(conn)
    state.begin_scope(conn, scope, "op")
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        state.begin_scope(conn, scope, "op")
    assert conn.execute("SELECT epoch FROM nas_scopes WHERE scope=?", (scope,)).fetchone() == (1,)


def test_memory_snapshot_rejects_connection_with_existing_transaction():
    import capi_nas_state as state
    from pathlib import Path

    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_a.png")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)")
    conn.execute("INSERT INTO inference_records VALUES (1)")
    conn.execute("INSERT INTO image_results VALUES (1,1,?)", (path,))
    state.initialize(conn)
    conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    state.begin_scope(conn, scope, "op")
    event = state.record_event(conn, 1, 0, "overview", 1)
    state.record_artifact(conn, event, scope, "op", path)
    state.finish_scope(conn, scope, "op")
    conn.commit()
    permit = state.snapshot_permit(conn, event, path)
    assert permit is not None
    assert not state.snapshot_still_valid(conn, None)
    conn.execute("BEGIN")
    assert state.snapshot_permit(conn, event, path) is None
    assert not state.snapshot_still_valid(conn, permit)


def test_memory_finish_producer_commits_artifacts_and_paths_together():
    import capi_nas_state as state
    from pathlib import Path

    assert callable(getattr(state, "finish_producer", None))
    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_a.png")
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)")
    conn.execute("INSERT INTO inference_records VALUES (1)")
    conn.execute("INSERT INTO image_results VALUES (1,1,?)", (path,))
    state.initialize(conn)
    conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    conn.commit()
    state.begin_scope(conn, scope, "op")
    conn.commit()
    event = state.record_event(conn, 1, 0, "overview", 1)
    state.finish_producer(conn, scope, "op", [{"path": path, "succeeded": True}], [event])
    conn.rollback()
    assert conn.execute("SELECT active FROM nas_scope_operations WHERE op_id='op'").fetchone() == (1,)
    event = state.record_event(conn, 1, 0, "overview", 1)
    state.finish_producer(conn, scope, "op", [{"path": path, "succeeded": True}], [event])
    conn.commit()
    assert state.snapshot_permit(conn, event, path) is not None


def _memory_capi_database():
    from capi_database import CAPIDatabase
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    class NonClosingConnection:
        def __getattr__(self, name):
            return getattr(conn, name)
        def close(self):
            pass
    db = CAPIDatabase.__new__(CAPIDatabase)
    db._lock = threading.Lock()
    db._get_conn = lambda *a, **k: NonClosingConnection()
    db._init_db()
    conn.execute("UPDATE nas_metadata SET tracking_failed=0")
    conn.commit()
    return db, conn


def test_memory_business_record_finishes_scope_in_same_transaction():
    import capi_nas_state as state
    from pathlib import Path

    db, conn = _memory_capi_database()
    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_a.png")
    state.begin_scope(conn, scope, "op")
    conn.commit()
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 1, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0,
        image_results_data=[{"image_name": "x", "image_path": "x", "heatmap_path": path}],
        nas_operations=[{"scope": scope, "op_id": "op", "intents": [{"path": path, "succeeded": True}]}],
    )
    event = conn.execute("SELECT id FROM nas_events WHERE record_id=?", (record_id,)).fetchone()[0]
    assert state.snapshot_permit(conn, event, path) is not None


def test_memory_producer_reads_each_event_manifest_once():
    import capi_nas_state as state
    from pathlib import Path

    _, conn = _memory_capi_database()
    scope = Path.cwd()
    paths = [str(scope / f"archive-test-{i}.png") for i in range(5)]
    conn.execute("""INSERT INTO inference_records
        (id, glass_id, model_id, machine_no, request_time)
        VALUES (123, 'G', 'M', 'CAPI01', '2026-01-01 08:00:00')""")
    events = []
    for path in paths:
        source_id = conn.execute("INSERT INTO image_results(record_id, image_path, image_name, heatmap_path) VALUES (123, ?, ?, ?)",
                                 (path, Path(path).name, path)).lastrowid
        events.append(state.record_event(conn, 123, 0, "overview", source_id))
    state.begin_scope(conn, scope, "live")
    reads = []
    conn.set_trace_callback(reads.append)
    state.finish_producer(conn, scope, "live", [{"path": path, "succeeded": True} for path in paths], events)
    conn.set_trace_callback(None)
    assert sum("SELECT record_id,generation,kind,source_snapshot" in stmt for stmt in reads) <= len(events)
    assert conn.execute("SELECT COUNT(*) FROM nas_event_paths").fetchone()[0] == len(events)


def test_memory_caught_producer_failure_quarantines_only_touched_path():
    import capi_nas_state as state
    from pathlib import Path

    db, conn = _memory_capi_database()
    scope = Path.cwd()
    old, broken = scope / 'unchanged.jpg', scope / 'interrupted.jpg'
    operation = db.begin_nas_scope(scope)
    operation['intents'] = [{'path': str(path), 'succeeded': True} for path in (old, broken)]
    record_id = db.save_inference_record(
        'G', 'M', 'CAPI01', (10, 10), 'OK', 'OK', '', 2, 0, '',
        '2026-01-01 08:00:00', '2026-01-01 08:00:01', 1,
        image_results_data=[{'image_name': path.name, 'image_path': path.name, 'heatmap_path': str(path)}
                            for path in (old, broken)], nas_operations=[operation])
    events = dict(conn.execute('SELECT source_snapshot,id FROM nas_events WHERE record_id=?', (record_id,)).fetchall())
    failed = db.begin_nas_scope(scope)
    failed['intents'] = [{'path': str(broken), 'succeeded': False}]
    db.abort_nas_scope(failed)
    assert state.snapshot_permit(conn, events[str(old)], old) is not None
    assert state.snapshot_permit(conn, events[str(broken)], broken) is None


def test_memory_business_rerun_finishes_scope_with_committed_generation():
    import capi_nas_state as state
    from pathlib import Path

    db, conn = _memory_capi_database()
    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_a.png")
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 0, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0)
    state.begin_scope(conn, scope, "rerun")
    conn.commit()
    token = db.update_record_for_rerun(record_id, "OK", 1, 0, "", 1.0,
        image_results_data=[{"image_name": "x", "image_path": "x", "heatmap_path": path}],
        nas_operations=[{"scope": scope, "op_id": "rerun", "intents": [{"path": path, "succeeded": True}]}])
    event = conn.execute("SELECT id,generation FROM nas_events WHERE record_id=?", (record_id,)).fetchone()
    assert token == 1 and event["generation"] == 1
    assert state.snapshot_permit(conn, event["id"], path) is not None


def test_memory_business_side_and_within_finish_scopes_with_tokens():
    import capi_nas_state as state
    from pathlib import Path

    db, conn = _memory_capi_database()
    scope = str(Path.cwd())
    side, within = str(Path(scope) / "synthetic_side.jpg"), str(Path(scope) / "synthetic_within.png")
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 0, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0)
    state.begin_scope(conn, scope, "side")
    conn.commit()
    side_id = db.save_side_white_result(record_id, {"status": "NO_CANDIDATES", "artifacts": {"side": side}},
        nas_generation=0, nas_operations=[{"scope": scope, "op_id": "side", "intents": [{"path": side, "succeeded": True}]}])
    state.begin_scope(conn, scope, "within")
    conn.commit()
    saved = db.save_within_spec_review_log(None, record_id, None,
        {"visuals": [{"urls": {"mask": "/heatmaps/synthetic_within.png"}}]}, 0.1,
        source="inference", nas_generation=0,
        nas_operations=[{"scope": scope, "op_id": "within", "heatmap_root": scope,
                         "intents": [{"path": within, "succeeded": True}]}])
    events = conn.execute("SELECT id,kind,source_id FROM nas_events ORDER BY id").fetchall()
    assert [(e["kind"], e["source_id"]) for e in events] == [("side", side_id), ("within", saved["id"])]
    assert state.snapshot_permit(conn, events[0]["id"], side) is not None
    assert state.snapshot_permit(conn, events[1]["id"], within) is not None


def test_memory_database_begins_and_aborts_producer_without_touching_business():
    from pathlib import Path

    db, conn = _memory_capi_database()
    assert callable(getattr(db, "begin_nas_scope", None))
    assert callable(getattr(db, "abort_nas_scope", None))
    operation = db.begin_nas_scope(str(Path.cwd()))
    assert operation is not None
    assert conn.execute("SELECT active FROM nas_scope_operations WHERE op_id=?", (operation["op_id"],)).fetchone()[0] == 1
    db.abort_nas_scope(operation)
    assert conn.execute("SELECT dirty FROM nas_scopes WHERE scope=?", (operation["scope"],)).fetchone()[0] == 1


def test_memory_formal_producer_captures_writes_and_binds_to_record():
    import capi_nas_state as state
    import capi_heatmap
    import numpy as np
    from pathlib import Path

    assert callable(getattr(state, "producer_capture", None))
    db, conn = _memory_capi_database()
    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_a.png")
    manager = capi_heatmap.HeatmapManager.__new__(capi_heatmap.HeatmapManager)
    manager.save_format = "png"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(capi_heatmap.cv2, "imwrite", lambda *a, **k: True)
        with state.producer_capture(db, scope) as operation:
            manager._write_image(path, np.zeros((2, 2), dtype=np.uint8))
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 1, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0,
        image_results_data=[{"image_name": "x", "image_path": "x", "heatmap_path": path}],
        nas_operations=[operation])
    event = conn.execute("SELECT id FROM nas_events WHERE record_id=?", (record_id,)).fetchone()[0]
    assert state.snapshot_permit(conn, event, path) is not None


def test_memory_formal_producer_exception_without_writes_propagates_and_releases_scope():
    import capi_nas_state as state
    from pathlib import Path

    db, conn = _memory_capi_database()
    scope = str(Path.cwd())
    with pytest.raises(RuntimeError, match="original business error"):
        with state.producer_capture(db, scope):
            raise RuntimeError("original business error")
    assert conn.execute("SELECT dirty FROM nas_scopes WHERE scope=?", (scope,)).fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM nas_scope_operations WHERE active=1").fetchone()[0] == 0


def test_memory_live_async_heatmap_records_scope_and_owner():
    import capi_nas_state as state
    import capi_heatmap
    import capi_server
    import numpy as np
    from pathlib import Path

    db, conn = _memory_capi_database()
    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_a.png")
    writer = capi_heatmap.HeatmapManager.__new__(capi_heatmap.HeatmapManager)
    writer.save_format = "png"
    def save_panel_heatmaps(**kwargs):
        writer._write_image(path, np.zeros((2, 2), dtype=np.uint8))
        return {"dir": scope, "files": [path]}
    server = capi_server.CAPIServer.__new__(capi_server.CAPIServer)
    server.db = db
    server.heatmap_manager = SimpleNamespace(base_dir=Path(scope), save_panel_heatmaps=save_panel_heatmaps)
    server.save_overview = server.save_tile_detail = True
    server._get_or_create_inferencer = lambda model: SimpleNamespace(config=SimpleNamespace())
    parsed = {"glass_id": "G", "model_id": "M", "machine_no": "X", "resolution": (10, 10),
              "machine_judgment": "OK", "image_dir": ""}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(capi_heatmap.cv2, "imwrite", lambda *a, **k: True)
        patch.setattr(capi_server, "results_to_db_data", lambda *a: [{"image_name": "x", "image_path": "x", "heatmap_path": path}])
        patch.setattr(capi_server, "_stored_machine_judgment_for_record", lambda *a: "OK")
        server._save_results_async(("test", 1), parsed, [SimpleNamespace(preprocess_steps=[])], "OK", "",
                                   "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0)
    event = conn.execute("SELECT id FROM nas_events WHERE kind='overview'").fetchone()
    assert event is not None
    assert state.snapshot_permit(conn, event[0], path) is not None


def test_memory_formal_side_producer_records_scope_and_owner():
    import capi_nas_state as state
    import capi_side_white
    import capi_server
    import numpy as np
    from pathlib import Path

    db, conn = _memory_capi_database()
    scope = str(Path.cwd())
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 0, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0)
    server = capi_server.CAPIServer.__new__(capi_server.CAPIServer)
    server.db = db
    server.heatmap_manager = SimpleNamespace(base_dir=Path(scope))
    server.path_mapping = {}
    def inspect(folder, output_dir, **kwargs):
        path = output_dir / "synthetic_side.jpg"
        capi_side_white._save_preview(path, np.zeros((2, 2), dtype=np.uint8))
        return {"status": "NO_CANDIDATES", "candidates": [], "artifacts": {"side": str(path)}}
    class Encoded:
        def tofile(self, filename):
            pass
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(capi_side_white, "inspect_side_white_folder", inspect)
        patch.setattr(capi_side_white.cv2, "imencode", lambda *a, **k: (True, Encoded()))
        patch.setattr(capi_server, "resolve_unc_path", lambda value, mapping: value)
        server._save_side_white_result(record_id, {"image_dir": scope}, {}, False, nas_generation=0)
    event = conn.execute("SELECT id,source_snapshot FROM nas_events WHERE kind='side'").fetchone()
    assert event is not None
    path = json.loads(event[1])["artifacts"]["side"]
    assert state.snapshot_permit(conn, event[0], path) is not None


def test_memory_untracked_business_image_sets_failure_without_aborting_record():
    db, conn = _memory_capi_database()
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 1, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0,
        image_results_data=[{"image_name": "x", "image_path": "x", "heatmap_path": "synthetic_a.png"}])
    assert conn.execute("SELECT id FROM inference_records WHERE id=?", (record_id,)).fetchone() is not None
    assert conn.execute("SELECT tracking_failed FROM nas_metadata WHERE singleton=1").fetchone()[0] == 1


def test_memory_pre_response_side_operation_reaches_async_save():
    import capi_nas_state as state
    import capi_side_white
    import capi_server
    import numpy as np
    from pathlib import Path

    db, conn = _memory_capi_database()
    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_side.jpg")
    class Encoded:
        def tofile(self, filename):
            pass
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(capi_side_white.cv2, "imencode", lambda *a, **k: (True, Encoded()))
        with state.producer_capture(db, scope) as operation:
            capi_side_white._save_preview(Path(path), np.zeros((2, 2), dtype=np.uint8))
    server = capi_server.CAPIServer.__new__(capi_server.CAPIServer)
    server.db = db
    parsed = {"glass_id": "G", "model_id": "M", "machine_no": "X", "resolution": (10, 10),
              "machine_judgment": "OK", "image_dir": "", "_nas_side_operation": operation,
              "_side_white_payload": {"status": "NO_CANDIDATES", "artifacts": {"side": path}}}
    server._save_results_async(("test", 1), parsed, [], "OK", "", "2026-01-01 08:00:00",
                               "2026-01-01 08:00:01", 1.0)
    event = conn.execute("SELECT id FROM nas_events WHERE kind='side'").fetchone()
    assert event is not None
    assert state.snapshot_permit(conn, event[0], path) is not None


def test_memory_deferred_within_visuals_capture_and_finish_scope():
    import capi_nas_state as state
    import capi_server
    import capi_web
    import cv2
    import numpy as np
    from pathlib import Path

    db, conn = _memory_capi_database()
    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_within.png")
    visual = {}
    def flush(jobs):
        capi_web._within_spec_write_image(path, np.zeros((2, 2), dtype=np.uint8))
        visual["urls"] = {"mask": "/heatmaps/synthetic_within.png"}
    server = capi_server.CAPIServer.__new__(capi_server.CAPIServer)
    server.db = db
    server.heatmap_manager = SimpleNamespace(base_dir=Path(scope))
    parsed = {"glass_id": "G", "model_id": "M", "machine_no": "X", "resolution": (10, 10),
              "machine_judgment": "OK", "image_dir": ""}
    within = {"detail": {"visuals": [visual]}, "_visual_jobs": [{"result": visual}]}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cv2, "imwrite", lambda *a, **k: True)
        patch.setattr(capi_server, "_flush_within_spec_visual_jobs", flush)
        server._save_results_async(("test", 1), parsed, [], "OK", "", "2026-01-01 08:00:00",
                                   "2026-01-01 08:00:01", 1.0, within_spec_info=within)
    event = conn.execute("SELECT id FROM nas_events WHERE kind='within'").fetchone()
    assert event is not None
    assert state.snapshot_permit(conn, event[0], path) is not None


def test_memory_inline_within_visuals_capture_and_handoff():
    import capi_nas_state as state
    import capi_server
    import capi_web
    import cv2
    import numpy as np
    from pathlib import Path

    db, conn = _memory_capi_database()
    scope = str(Path.cwd())
    path = str(Path(scope) / "synthetic_within.png")
    server = capi_server.CAPIServer.__new__(capi_server.CAPIServer)
    server.db = db
    server.heatmap_manager = SimpleNamespace(base_dir=Path(scope))
    server._load_within_spec_rules_for_inference = lambda inferencer: {}
    parsed = {"glass_id": "G", "model_id": "M", "machine_no": "X", "resolution": (10, 10),
              "machine_judgment": "OK", "image_dir": ""}
    def evaluate(*args, **kwargs):
        capi_web._within_spec_write_image(path, np.zeros((2, 2), dtype=np.uint8))
        return {"visuals": [{"urls": {"mask": "/heatmaps/synthetic_within.png"}}], "panel_totals": []}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cv2, "imwrite", lambda *a, **k: True)
        patch.setattr(capi_server, "results_to_db_data", lambda *a: [])
        patch.setattr(capi_server, "_attach_runtime_dust_masks_to_within_spec_detail", lambda *a: None)
        patch.setattr(capi_server, "_attach_no_detect_regions_to_within_spec_detail", lambda *a: None)
        patch.setattr(capi_server, "_within_spec_auto_visual_output", lambda *a: (Path(scope), "/heatmaps"))
        patch.setattr(capi_server, "use_capi_aoi_fast_path", lambda *a: False)
        patch.setattr(capi_server, "_evaluate_within_spec_suggestion_detail", evaluate)
        info = server._evaluate_within_spec_for_inference(parsed, [], SimpleNamespace(config=SimpleNamespace()))
        server._save_results_async(("test", 1), parsed, [], "OK", "", "2026-01-01 08:00:00",
                                   "2026-01-01 08:00:01", 1.0, within_spec_info=info)
    event = conn.execute("SELECT id FROM nas_events WHERE kind='within'").fetchone()
    assert event is not None
    assert state.snapshot_permit(conn, event[0], path) is not None


def test_memory_web_rerun_links_heatmap_and_within_to_committed_generation():
    import capi_nas_state as state
    import capi_server
    import capi_web
    import capi_heatmap
    import capi_image_orientation
    import cv2
    import numpy as np
    from pathlib import Path

    db, conn = _memory_capi_database()
    scope = str(Path.cwd())
    heatmap = str(Path(scope) / "synthetic_heatmap.png")
    within_path = str(Path(scope) / "synthetic_within.png")
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 0, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0)
    writer = capi_heatmap.HeatmapManager.__new__(capi_heatmap.HeatmapManager)
    writer.save_format = "png"
    def save_heatmaps(**kwargs):
        writer._write_image(heatmap, np.zeros((2, 2), dtype=np.uint8))
        return {"dir": scope, "files": [heatmap]}
    visual = {}
    def flush(jobs):
        capi_web._within_spec_write_image(within_path, np.zeros((2, 2), dtype=np.uint8))
        visual["urls"] = {"mask": "/heatmaps/synthetic_within.png"}
    info = {"detail": {"visuals": [visual]}, "_visual_jobs": [{"result": visual}]}
    def resolve(context, *args):
        context["aoi_passthrough_records"] = []
        context["front_decision"] = {}
        return "NG", "[]", info
    adapter = SimpleNamespace(profile="capi", find_white_frame_image=lambda *a: None)
    result = SimpleNamespace(edge_defects=[], preprocess_steps=[], image_path=Path(scope) / "x.png")
    inferencer = SimpleNamespace(config=SimpleNamespace(side_white_detection_enabled=False),
        station_adapter=adapter, process_panel=lambda *a, **k: ([result], None, False, "", False, None, {}))
    cls = capi_web.CAPIWebHandler
    attrs = {"inferencer": inferencer, "_capi_server_instance": SimpleNamespace(station_adapter=adapter),
             "_gpu_lock": None, "_rerun_lock": threading.Lock(),
             "_rerun_tasks": {record_id: {"status": "running"}},
             "heatmap_manager": SimpleNamespace(base_dir=Path(scope), save_panel_heatmaps=save_heatmaps), "db": db}
    with pytest.MonkeyPatch.context() as patch:
        for name, value in attrs.items():
            patch.setattr(cls, name, value, raising=False)
        patch.setattr(cv2, "imwrite", lambda *a, **k: True)
        patch.setattr(capi_image_orientation, "use_capi_aoi_fast_path", lambda *a: False)
        patch.setattr(capi_server, "aggregate_judgment", lambda *a: ("NG", "[]"))
        patch.setattr(capi_server, "resolve_front_judgment", resolve)
        patch.setattr(capi_server, "_stored_machine_judgment_for_record", lambda *a: "OK")
        patch.setattr(capi_server, "results_to_db_data", lambda *a: [{"image_name": "x", "image_path": "x", "heatmap_path": heatmap}])
        patch.setattr(capi_server, "build_qjpg_response", lambda *a: "response")
        patch.setattr(capi_server.InferenceLogCapture, "start_capture", lambda: None)
        patch.setattr(capi_server.InferenceLogCapture, "stop_capture", lambda: "")
        patch.setattr(capi_web, "_flush_within_spec_visual_jobs", flush)
        cls._rerun_worker(record_id, {"image_dir": scope, "glass_id": "G", "model_id": "M"})
        assert cls._rerun_tasks[record_id]["status"] == "done"
    events = conn.execute("SELECT id,kind,generation FROM nas_events ORDER BY kind").fetchall()
    assert [(row["kind"], row["generation"]) for row in events] == [("overview", 1), ("within", 1)]
    assert state.snapshot_permit(conn, events[0]["id"], heatmap) is not None
    assert state.snapshot_permit(conn, events[1]["id"], within_path) is not None


def test_memory_regenerated_inference_visual_keeps_generation_of_loaded_detail():
    import capi_nas_state as state
    import capi_web
    import cv2
    import numpy as np
    from pathlib import Path

    db, conn = _memory_capi_database()
    root = Path.cwd()
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 0, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0)
    original = db.save_within_spec_review_log(None, record_id, None, {}, 0, source="inference")
    handler = object.__new__(capi_web.CAPIWebHandler)
    handler.db = db
    handler.heatmap_base_dir = str(root)
    body = json.dumps({"log_id": original["id"]}).encode()
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    handler._load_within_spec_rules_for_review = lambda: {}
    handler._inference_rotate_180_enabled = lambda: False
    handler._debug_panel_boundary = None
    responses = []
    paths = []
    handler._send_json = lambda payload: responses.append(payload)
    def evaluate(*args, **kwargs):
        db.update_record_for_rerun(record_id, "OK", 0, 0, "", 1.0)
        path = str(kwargs["visual_output_dir"] / "synthetic_regenerated.png")
        paths.append(path)
        capi_web._within_spec_write_image(path, np.zeros((2, 2), dtype=np.uint8))
        return {"visuals": [{"urls": {"mask": kwargs["visual_url_prefix"] + "/synthetic_regenerated.png"}}]}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cv2, "imwrite", lambda *a, **k: True)
        patch.setattr(capi_web, "_evaluate_within_spec_suggestion_detail", evaluate)
        handler._handle_within_spec_log_regenerate()
    assert responses[0]["success"] is True
    event = conn.execute("SELECT id,generation FROM nas_events WHERE kind='within'").fetchone()
    assert event["generation"] == 0
    assert state.snapshot_permit(conn, event["id"], paths[0]) is not None
    assert state.generation(conn, record_id) == 1


def test_memory_review_write_invalidates_formal_owner_if_path_reused():
    import capi_nas_state as state
    import capi_web
    import cv2
    import numpy as np
    from pathlib import Path

    db, conn = _memory_capi_database()
    root = Path.cwd()
    path = str(root / "synthetic_shared_review.png")
    operation = db.begin_nas_scope(root)
    operation["intents"] = [{"path": path, "succeeded": True}]
    record_id = db.save_inference_record(
        "glass", "model", "machine", (100, 100), "OK", "OK", "", 1, 0,
        "", "2026-01-01 08:00:00", "2026-01-01 08:00:01", 1.0,
        image_results_data=[{"image_name": "x", "image_path": "x", "heatmap_path": path}],
        nas_operations=[operation])
    event = conn.execute("SELECT id FROM nas_events").fetchone()[0]
    assert state.snapshot_permit(conn, event, path) is not None
    conn.execute("INSERT INTO client_accuracy_records(time_stamp,pnl_id) VALUES ('test','glass')")
    client_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.commit()
    handler = object.__new__(capi_web.CAPIWebHandler)
    handler.db = db
    handler.heatmap_base_dir = str(root)
    body = json.dumps({"client_record_id": client_id, "inference_record_id": record_id}).encode()
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    handler._within_spec_visual_output = lambda *a: (root, "/heatmaps")
    handler._load_within_spec_rules_for_review = lambda: {}
    handler._inference_rotate_180_enabled = lambda: False
    handler._debug_panel_boundary = None
    responses = []
    handler._send_json = lambda payload: responses.append(payload)
    def evaluate(*args, **kwargs):
        capi_web._within_spec_write_image(path, np.zeros((2, 2), dtype=np.uint8))
        return {"visuals": []}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cv2, "imwrite", lambda *a, **k: True)
        patch.setattr(capi_web, "_evaluate_within_spec_suggestion_detail", evaluate)
        handler._handle_within_spec_suggestion_run()
    assert responses[0]["success"] is True
    assert state.snapshot_permit(conn, event, path) is None


def test_memory_missing_producer_scope_marks_tracking_failed_only_if_file_written():
    import capi_nas_state as state
    import capi_heatmap
    import numpy as np

    db, conn = _memory_capi_database()
    manager = capi_heatmap.HeatmapManager.__new__(capi_heatmap.HeatmapManager)
    manager.save_format = "png"
    with state.producer_capture(db, None):
        pass
    assert conn.execute("SELECT tracking_failed FROM nas_metadata").fetchone()[0] == 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(capi_heatmap.cv2, "imwrite", lambda *a, **k: True)
        with state.producer_capture(db, None):
            manager._write_image("synthetic_unscoped.png", np.zeros((2, 2), dtype=np.uint8))
    assert conn.execute("SELECT tracking_failed FROM nas_metadata").fetchone()[0] == 1


def test_memory_recovery_preserves_live_producer_and_quarantines_interrupted_scope():
    import capi_nas_state as state
    from pathlib import Path

    class LockHandle:
        def __init__(self, locks, token):
            self.locks, self.token = locks, token
            self.identity = ('fake-device', token)
        def remove_owned(self):
            assert self.token in self.locks.held
            self.locks.created.remove(self.token)
        def close(self):
            self.locks.held.discard(self.token)

    class Locks:
        def __init__(self):
            self.held = set()
            self.created = set()
            self.current = 'owner-one'
        def owner(self):
            if self.current not in self.created:
                self.created.add(self.current)
                self.held.add(self.current)
            return LockHandle(self, self.current)
        def acquire_existing(self, token, identity=None):
            if identity != ('fake-device', token) or token not in self.created or token in self.held:
                return None
            self.held.add(token)
            return LockHandle(self, token)

    db, conn = _memory_capi_database()
    db._nas_owner_locks = Locks()
    root = Path.cwd()
    old = str(root / 'recovery_old.png')
    operation = db.begin_nas_scope(root)
    operation['intents'] = [{'path': old, 'succeeded': True}]
    record = db.save_inference_record(
        'G', 'M', 'CAPI01', (10, 10), 'OK', 'OK', '', 1, 0, '',
        '2026-01-01 08:00:00', '2026-01-01 08:00:01', 1,
        image_results_data=[{'image_name': 'old', 'image_path': 'old', 'heatmap_path': old}],
        nas_operations=[operation])
    assert 'owner-one' in db._nas_owner_locks.held
    old_event = conn.execute('SELECT id FROM nas_events WHERE record_id=?', (record,)).fetchone()[0]
    assert state.snapshot_permit(conn, old_event, old) is not None
    interrupted = db.begin_nas_scope(root)
    db._init_db()
    assert conn.execute('SELECT active FROM nas_scope_operations WHERE op_id=?',
                        (interrupted['op_id'],)).fetchone()[0] == 1
    assert state.snapshot_permit(conn, old_event, old) is None
    db._nas_owner_locks.held.discard('owner-one')  # Simulate process death.
    recovery_sql = []
    conn.set_trace_callback(recovery_sql.append)
    db._init_db()
    conn.set_trace_callback(None)
    db._init_db()
    assert conn.execute('SELECT active FROM nas_scope_operations WHERE op_id=?',
                        (interrupted['op_id'],)).fetchone()[0] == 0
    assert 'owner-one' not in db._nas_owner_locks.created
    assert state.snapshot_permit(conn, old_event, old) is None
    assert conn.execute('SELECT uncertain FROM nas_path_owner').fetchone()[0] == 0
    assert not any('UPDATE nas_path_owner' in statement for statement in recovery_sql)
    assert not any('SELECT path_key FROM nas_path_owner' in statement for statement in recovery_sql)
    assert state.recovered_path(conn, old_event, old)
    assert conn.execute('SELECT tracking_failed FROM nas_metadata').fetchone()[0] == 0
    new = str(root / 'recovery_new.png')
    db._nas_owner_locks.current = 'owner-two'
    operation = db.begin_nas_scope(root)
    operation['intents'] = [{'path': new, 'succeeded': True}]
    record = db.save_inference_record(
        'G2', 'M', 'CAPI01', (10, 10), 'OK', 'OK', '', 1, 0, '',
        '2026-01-01 08:00:00', '2026-01-01 08:00:01', 1,
        image_results_data=[{'image_name': 'new', 'image_path': 'new', 'heatmap_path': new}],
        nas_operations=[operation])
    new_event = conn.execute('SELECT id FROM nas_events WHERE record_id=?', (record,)).fetchone()[0]
    assert state.snapshot_permit(conn, new_event, new) is not None
    assert not state.recovered_path(conn, new_event, new)
    assert 'owner-two' in db._nas_owner_locks.held
    aborted = db.begin_nas_scope(root)
    aborted['intents'] = []
    db.abort_nas_scope(aborted)
    assert 'owner-two' in db._nas_owner_locks.held


def test_memory_recovery_never_clears_unowned_active_operation():
    from pathlib import Path
    import capi_nas_state as state

    db, conn = _memory_capi_database()
    def unexpected_probe(_token, _identity):
        raise AssertionError('unowned operations cannot be proven abandoned')
    db._nas_owner_locks = SimpleNamespace(acquire_existing=unexpected_probe)
    state.begin_scope(conn, Path.cwd(), 'unknown-owner')
    conn.commit()
    db._init_db()
    assert conn.execute("SELECT active FROM nas_scope_operations WHERE op_id='unknown-owner'").fetchone()[0] == 1


def test_memory_recovery_closes_acquired_lock_when_anomaly_cleanup_fails():
    import capi_nas_state as state
    from pathlib import Path

    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    state.initialize(conn)
    state.begin_scope(conn, Path.cwd(), 'dead', owner_token='owner', owner_identity=('dev', 'ino'))
    conn.execute("INSERT INTO nas_owner_anomalies VALUES('dead')")
    conn.execute("""CREATE TRIGGER reject_cleanup BEFORE DELETE ON nas_owner_anomalies
                    BEGIN SELECT RAISE(FAIL, 'fixture failure'); END""")
    conn.commit()
    guard = SimpleNamespace(closed=False)
    guard.close = lambda: setattr(guard, 'closed', True)
    locks = SimpleNamespace(acquire_existing=lambda token, identity: guard)
    conn.execute('BEGIN IMMEDIATE')
    with pytest.raises(sqlite3.IntegrityError):
        state.recover_abandoned(conn, locks)
    conn.rollback()
    assert guard.closed
    assert conn.execute("SELECT active FROM nas_scope_operations WHERE op_id='dead'").fetchone() == (1,)


def test_memory_recovery_closes_remaining_locks_if_one_close_fails():
    import capi_nas_state as state
    from pathlib import Path

    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    state.initialize(conn)
    state.begin_scope(conn, Path.cwd(), 'one', owner_token='first', owner_identity=('dev', '1'))
    state.begin_scope(conn, Path.cwd(), 'two', owner_token='second', owner_identity=('dev', '2'))
    conn.executemany('INSERT INTO nas_owner_anomalies VALUES(?)', [('one',), ('two',)])
    conn.execute("""CREATE TRIGGER reject_second BEFORE DELETE ON nas_owner_anomalies
                    WHEN OLD.op_id='two' BEGIN SELECT RAISE(FAIL, 'fixture failure'); END""")
    conn.commit()
    closed = []

    def acquire(token, identity):
        def close():
            closed.append(token)
            if token == 'first':
                raise OSError('fixture close failure')
        return SimpleNamespace(close=close)

    conn.execute('BEGIN IMMEDIATE')
    with pytest.raises(sqlite3.IntegrityError):
        state.recover_abandoned(conn, SimpleNamespace(acquire_existing=acquire))
    conn.rollback()
    assert closed == ['first', 'second']


def test_memory_recovery_quarantines_producer_overlapping_the_interruption():
    import capi_nas_state as state
    from pathlib import Path

    root = Path.cwd()
    path = str(root / 'overlapping_new.png')
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    conn.execute('CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)')
    conn.execute('INSERT INTO inference_records VALUES (1)')
    conn.execute('INSERT INTO image_results VALUES (1,1,?)', (path,))
    state.initialize(conn)
    state.begin_scope(conn, root, 'interrupted', owner_token='interrupted', owner_identity=('dev', 'ino1'))
    state.begin_scope(conn, root, 'still-live', owner_token='still-live', owner_identity=('dev', 'ino2'))
    conn.commit()
    class Guard:
        def close(self):
            pass
    locks = SimpleNamespace(acquire_existing=lambda token, identity: Guard() if token == 'interrupted' else None)
    conn.execute('BEGIN IMMEDIATE')
    guards = state.recover_abandoned(conn, locks)
    conn.commit()
    for guard in guards:
        guard.close()
    event = state.record_event(conn, 1, 0, 'overview', 1)
    state.record_artifact(conn, event, root, 'still-live', path)
    state.finish_scope(conn, root, 'still-live')
    conn.commit()
    assert state.snapshot_permit(conn, event, path) is None
    assert conn.execute('SELECT uncertain FROM nas_path_owner').fetchone()[0] == 1


def test_memory_recovery_does_not_clear_preexisting_tracking_failure():
    import capi_nas_state as state
    from pathlib import Path

    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    state.initialize(conn)
    state.begin_scope(conn, Path.cwd(), 'interrupted', owner_token='owner', owner_identity=('dev', 'ino'))
    conn.execute('UPDATE nas_metadata SET tracking_failed=1')
    conn.commit()
    locks = SimpleNamespace(acquire_existing=lambda token, identity: SimpleNamespace(close=lambda: None))
    conn.execute('BEGIN IMMEDIATE')
    guards = state.recover_abandoned(conn, locks)
    conn.commit()
    for guard in guards:
        guard.close()
    assert conn.execute('SELECT tracking_failed FROM nas_metadata').fetchone() == (1,)


def test_memory_recovery_preserves_generation_before_next_rerun():
    import capi_nas_state as state
    from pathlib import Path

    db, conn = _memory_capi_database()
    record = db.save_inference_record(
        'G', 'M', 'CAPI01', (10, 10), 'OK', 'OK', '', 0, 0, '',
        '2026-01-01 08:00:00', '2026-01-01 08:00:01', 1)
    assert db.update_record_for_rerun(record, 'OK', 0, 0, '', 1) == 1
    assert db.update_record_for_rerun(record, 'OK', 0, 0, '', 1) == 2
    state.begin_scope(conn, Path.cwd(), 'interrupted', owner_token='owner', owner_identity=('dev', 'ino'))
    conn.commit()
    locks = SimpleNamespace(acquire_existing=lambda token, identity: SimpleNamespace(close=lambda: None))
    conn.execute('BEGIN IMMEDIATE')
    guards = state.recover_abandoned(conn, locks)
    conn.commit()
    for guard in guards:
        guard.close()
    assert state.generation(conn, record) == 2
    assert db.update_record_for_rerun(record, 'OK', 0, 0, '', 1) == 3


def test_memory_recovery_reports_unverifiable_owner_without_releasing_it():
    import capi_nas_state as state
    from pathlib import Path

    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    state.initialize(conn)
    state.begin_scope(conn, Path.cwd(), 'unknown-lock', owner_token='owner', owner_identity=('dev', 'ino'))
    conn.commit()
    def missing_lock(token, identity):
        raise OSError('lock missing or replaced')
    conn.execute('BEGIN IMMEDIATE')
    guards = state.recover_abandoned(conn, SimpleNamespace(acquire_existing=missing_lock))
    conn.commit()
    assert guards == []
    assert conn.execute("SELECT active FROM nas_scope_operations WHERE op_id='unknown-lock'").fetchone() == (1,)
    assert conn.execute("SELECT op_id FROM nas_owner_anomalies").fetchall() == [('unknown-lock',)]


def test_memory_recovery_requires_caller_transaction():
    import capi_nas_state as state
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    state.initialize(conn)
    conn.commit()
    with pytest.raises(RuntimeError, match='transaction'):
        state.recover_abandoned(conn, SimpleNamespace(acquire_existing=lambda *args: None))


def test_memory_owner_cache_is_shared_and_reset_in_fork_child(monkeypatch):
    import capi_nas_state as state
    from pathlib import Path

    class Guard:
        def __init__(self, token):
            self.token = token
            self.closed = False
        def close(self):
            self.closed = True

    monkeypatch.setattr(state, '_process_owners', {})
    monkeypatch.setattr(state, '_process_owners_lock', threading.Lock())
    manager = state.OwnerLocks(Path.cwd() / 'synthetic.db')
    created = []
    def create(token):
        guard = Guard(token)
        created.append(guard)
        return guard
    monkeypatch.setattr(manager, 'create', create)
    first = manager.owner()
    assert manager.owner() is first
    state._reset_owners_after_fork()
    assert first.closed
    assert manager.owner() is not first
    assert len(created) == 2


def test_memory_recovery_groups_multiple_operations_of_dead_owner():
    import capi_nas_state as state
    from pathlib import Path

    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    state.initialize(conn)
    for op in ('one', 'two'):
        state.begin_scope(conn, Path.cwd(), op, owner_token='shared', owner_identity=('dev', 'ino'))
    conn.commit()
    seen = []
    guard = SimpleNamespace(close=lambda: None)
    def acquire(token, identity):
        seen.append((token, identity))
        return guard
    conn.execute('BEGIN IMMEDIATE')
    guards = state.recover_abandoned(conn, SimpleNamespace(acquire_existing=acquire))
    conn.commit()
    assert guards == [guard]
    assert seen == [('shared', ('dev', 'ino'))]
    assert conn.execute('SELECT COUNT(*) FROM nas_scope_operations WHERE active=1').fetchone() == (0,)


def test_memory_recovery_watermark_does_not_quarantine_sibling_scope():
    import capi_nas_state as state
    from pathlib import Path

    root = Path.cwd()
    affected, sibling = root / 'recovery_affected', root / 'recovery_sibling'
    old, other = str(affected / 'old.png'), str(sibling / 'other.png')
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    conn.execute('CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)')
    conn.execute('INSERT INTO inference_records VALUES (1)')
    conn.executemany('INSERT INTO image_results VALUES (?,1,?)', [(1, old), (2, other)])
    state.initialize(conn)
    for op, scope, path, source in [('old', affected, old, 1), ('other', sibling, other, 2)]:
        state.begin_scope(conn, scope, op)
        event = state.record_event(conn, 1, 0, 'overview', source)
        state.record_artifact(conn, event, scope, op, path)
        state.finish_scope(conn, scope, op)
    conn.commit()
    assert state.snapshot_permit(conn, 1, old) is not None
    assert state.snapshot_permit(conn, 2, other) is not None
    state.begin_scope(conn, affected, 'crashed', owner_token='dead', owner_identity=('dev', 'ino'))
    conn.commit()
    assert state.snapshot_permit(conn, 1, old) is None
    assert state.snapshot_permit(conn, 2, other) is not None
    conn.execute('BEGIN IMMEDIATE')
    guards = state.recover_abandoned(conn, SimpleNamespace(
        acquire_existing=lambda token, identity: SimpleNamespace(close=lambda: None)))
    conn.commit()
    for guard in guards:
        guard.close()
    assert state.recovered_path(conn, 1, old)
    assert state.snapshot_permit(conn, 1, old) is None
    assert not state.recovered_path(conn, 2, other)
    assert state.snapshot_permit(conn, 2, other) is not None


def test_memory_recovery_cleanup_failure_is_recorded_and_does_not_change_tracking():
    import capi_nas_state as state
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    state.initialize(conn)
    conn.commit()
    closed = []
    def fail_cleanup():
        raise OSError('synthetic cleanup error')
    guard = SimpleNamespace(token='shared', remove_owned=fail_cleanup, close=lambda: closed.append(True))
    state.release_owner_guards(conn, [guard], committed=True)
    assert closed == [True]
    assert conn.execute('SELECT op_id FROM nas_owner_cleanup_errors').fetchall() == [('shared',)]
    assert conn.execute('SELECT tracking_failed FROM nas_metadata').fetchone() == (0,)


def test_memory_recovery_rollback_never_removes_owner_lock():
    import capi_nas_state as state
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    state.initialize(conn)
    conn.commit()
    calls = []
    guard = SimpleNamespace(token='shared', remove_owned=lambda: calls.append('remove'),
                            close=lambda: calls.append('close'))
    state.release_owner_guards(conn, [guard], committed=False)
    assert calls == ['close']


@pytest.mark.parametrize('failure,removed', [
    ('write', True), ('lock', True), ('identity', False),
    ('mismatch', False), ('unlink', False),
])
def test_memory_owner_creation_failure_cleans_only_verified_file(monkeypatch, caplog, failure, removed):
    import os
    import stat
    from contextlib import contextmanager
    from pathlib import Path
    import capi_nas_config
    import capi_nas_state as state

    manager = state.OwnerLocks(Path.cwd() / 'synthetic.db')
    token = 'a' * 32
    calls = []
    @contextmanager
    def private(directory):
        yield (directory, None, None)

    class FakeOS:
        def __getattr__(self, name):
            return getattr(os, name)
        def open(self, path, flags, mode):
            calls.append(('open', path))
            return 987
        def set_inheritable(self, fd, value):
            assert (fd, value) == (987, False)
        def write(self, fd, value):
            if failure in ('write', 'mismatch', 'unlink'):
                raise OSError('original write failure')
            return len(value)
        def fstat(self, fd):
            if failure == 'identity':
                raise OSError('original identity failure')
            return SimpleNamespace(st_dev=1, st_ino=2, st_mode=stat.S_IFREG | 0o600, st_nlink=1)
        def stat(self, path, **kwargs):
            return SimpleNamespace(st_dev=1, st_ino=3 if failure == 'mismatch' else 2,
                                   st_mode=stat.S_IFREG | 0o600, st_nlink=1)
        def unlink(self, path, **kwargs):
            calls.append(('unlink', path))
            if failure == 'unlink':
                raise OSError('synthetic unlink failure')
        def close(self, fd):
            calls.append(('close', fd))

    def lock(fd):
        if failure == 'lock':
            raise OSError('original lock failure')
    monkeypatch.setattr(capi_nas_config, '_private_directory', private)
    monkeypatch.setattr(state, 'os', FakeOS())
    monkeypatch.setattr(manager, '_lock', lock)
    with pytest.raises(OSError, match='original'):
        manager.create(token)
    unlinked = [item for item in calls if item[0] == 'unlink']
    assert bool(unlinked and failure != 'unlink') is removed
    assert calls[-1] == ('close', 987)
    if removed:
        assert calls[-2] == ('unlink', manager.directory / token)
    else:
        assert 'Unable to safely remove failed NAS owner lock' in caplog.text


def test_memory_owner_creation_failure_does_not_abort_business():
    import capi_nas_state as state
    from pathlib import Path

    db, conn = _memory_capi_database()
    def fail():
        raise OSError('synthetic owner creation failure')
    db._nas_owner_locks = SimpleNamespace(owner=fail)
    business = []
    with state.producer_capture(db, Path.cwd()) as operation:
        assert operation is None
        business.append('continued')
    assert business == ['continued']
    assert conn.execute('SELECT tracking_failed FROM nas_metadata').fetchone()[0] == 1


def test_sibling_scope_write_does_not_invalidate_unrelated_snapshot_permit():
    import capi_nas_state as state
    from pathlib import Path

    root = Path.cwd()
    panel_a = root / 'panel_a'
    panel_b = root / 'panel_b'
    img_a, img_b = str(panel_a / 'a.jpg'), str(panel_b / 'b.jpg')
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    conn.execute('CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)')
    conn.executemany('INSERT INTO inference_records VALUES (?)', [(1,), (2,)])
    conn.executemany('INSERT INTO image_results VALUES (?,?,?)', [(1, 1, img_a), (2, 2, img_b)])
    state.initialize(conn)
    state.begin_scope(conn, str(panel_a), 'op-a')
    ev_a = state.record_event(conn, 1, 0, 'overview', 1)
    state.record_artifact(conn, ev_a, str(panel_a), 'op-a', img_a)
    state.finish_scope(conn, str(panel_a), 'op-a')
    conn.commit()

    permit_a = state.snapshot_permit(conn, ev_a, img_a)
    assert permit_a is not None
    # Unrelated sibling panel writing while snapshotting panel_a must NOT invalidate permit_a.
    state.begin_scope(conn, str(panel_b), 'op-b')
    conn.commit()
    assert state.snapshot_still_valid(conn, permit_a)
    ev_b = state.record_event(conn, 2, 0, 'overview', 2)
    state.record_artifact(conn, ev_b, str(panel_b), 'op-b', img_b)
    state.finish_scope(conn, str(panel_b), 'op-b')
    conn.commit()
    assert state.snapshot_still_valid(conn, permit_a)

    # Ancestor scope activity STILL invalidates permit_a.
    state.begin_scope(conn, str(root), 'op-root')
    conn.commit()
    assert not state.snapshot_still_valid(conn, permit_a)
    state.finish_scope(conn, str(root), 'op-root')
    conn.commit()
    assert not state.snapshot_still_valid(conn, permit_a)


def test_reset_tracking_failure_clears_flags_and_advances_boundary():
    import capi_nas_state as state
    from pathlib import Path

    root = Path.cwd()
    dirty_dir = root / 'dirty_run'
    clean_dir = root / 'clean_run'
    dirty_img, clean_img = str(dirty_dir / 'old.jpg'), str(clean_dir / 'new.jpg')
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    conn.execute('CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)')
    conn.executemany('INSERT INTO inference_records VALUES (?)', [(1,), (2,)])
    conn.executemany('INSERT INTO image_results VALUES (?,?,?)', [(1, 1, dirty_img), (2, 2, clean_img)])
    state.initialize(conn)
    conn.execute("INSERT INTO nas_category_epochs VALUES ('overview', 1, 0)")
    state.begin_scope(conn, str(dirty_dir), 'op-bad')
    ev_old = state.record_event(conn, 1, 0, 'overview', 1)
    state.record_artifact(conn, ev_old, str(dirty_dir), 'op-bad', dirty_img)
    state.abort_scope(conn, str(dirty_dir), 'op-bad')
    conn.execute('UPDATE nas_metadata SET tracking_failed=1 WHERE singleton=1')
    conn.commit()

    conn.execute('BEGIN IMMEDIATE')
    info = state.reset_tracking_failure(conn)
    conn.commit()
    assert info == {'boundary_event_id': ev_old, 'cleared_dirty_scopes': 1}
    assert conn.execute('SELECT tracking_failed FROM nas_metadata').fetchone()[0] == 0
    assert conn.execute('SELECT dirty FROM nas_scopes WHERE scope=?', (str(dirty_dir.resolve()),)).fetchone()[0] == 0
    assert conn.execute("SELECT enabled_from_event_id FROM nas_category_epochs WHERE kind='overview'").fetchone()[0] == ev_old
    assert state.snapshot_permit(conn, ev_old, dirty_img) is None

    # New cleanly tracked event after reset is permitted.
    state.begin_scope(conn, str(clean_dir), 'op-good')
    ev_new = state.record_event(conn, 2, 0, 'overview', 2)
    state.record_artifact(conn, ev_new, str(clean_dir), 'op-good', clean_img)
    state.finish_scope(conn, str(clean_dir), 'op-good')
    conn.commit()
    assert state.snapshot_permit(conn, ev_new, clean_img) is not None


def test_duplicate_pid_same_day_isolated_by_run_tag_both_permitted(tmp_path):
    import capi_heatmap
    import capi_nas_state as state
    import capi_nas_discovery as discovery
    import numpy as np

    db, conn = _memory_capi_database()
    mgr = capi_heatmap.HeatmapManager(str(tmp_path), save_format='jpg')
    img = np.zeros((16, 16, 3), dtype=np.uint8)

    paths = []
    rec_ids = []
    for idx, (tag, req_time) in enumerate([('run_1', '2026-12-21 08:00:01'), ('run_2', '2026-12-21 08:05:01')], 1):
        save_dir = mgr.get_save_dir('PID_DUP', date_str='20261221', run_tag=tag)
        with state.producer_capture(db, save_dir) as op:
            written = mgr.save_overview(save_dir, 'W0F00000', img)
        rec_id = db.save_inference_record(
            'PID_DUP', 'M', 'CAPI01', (16, 16), 'NG', 'NG', '', 1, 1, '',
            req_time, req_time, 1.0,
            image_results_data=[{'image_name': 'W0F00000.tif', 'image_path': 'W0F00000.tif', 'heatmap_path': written}],
            nas_operations=[op],
        )
        paths.append(written)
        rec_ids.append(rec_id)

    assert paths[0] != paths[1]
    events = conn.execute("SELECT id, record_id FROM nas_events WHERE kind='overview' ORDER BY id").fetchall()
    assert [row['record_id'] for row in events] == rec_ids
    assert state.snapshot_permit(conn, events[0]['id'], paths[0]) is not None
    assert state.snapshot_permit(conn, events[1]['id'], paths[1]) is not None
    conn.execute("INSERT INTO nas_category_epochs VALUES ('overview', 1, 0)")
    conn.commit()
    found = discovery.discover(conn, heatmap_root=tmp_path, history=False, enabled={'overview'})
    assert len(found) == 2 and found.invalid_references == 0
    ledger = sqlite3.connect(':memory:')
    targets = [discovery.allocate_target(ledger, c) for c in found]
    assert targets == [
        '20261221/CAPI01/PID_DUP/overview_W0F00000.jpg',
        '20261221/CAPI01/PID_DUP_080501/overview_W0F00000.jpg',
    ]
