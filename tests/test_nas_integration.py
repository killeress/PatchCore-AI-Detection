"""Exercise the NAS pipeline with real SQLite and no network or disk images."""

from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
import sqlite3
import threading
from uuid import uuid4

from capi_database import CAPIDatabase
from capi_nas_config import defaults
from capi_nas_discovery import allocate_target, discover
from capi_nas_smb import UploadResult
from capi_nas_state import snapshot_permit, snapshot_still_valid
from capi_nas_worker import run_one_batch


def test_archives_late_side_and_rerun_images_once_under_original_production_day():
    uri = f"file:archive-test-{uuid4().hex}?mode=memory&cache=shared"
    root = Path.cwd() / "nas-test-in-memory"  # never created
    now = datetime(2026, 12, 21, 10, 30)

    def connect():
        return sqlite3.connect(uri, uri=True)

    def business_connection(*args, **kwargs):
        conn = connect()
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    db = CAPIDatabase.__new__(CAPIDatabase)
    db._lock = threading.Lock()
    db._get_conn = business_connection

    @contextmanager
    def snapshot(candidate):
        yield candidate.source_path.name, 12

    class Archive:
        def __init__(self):
            self.paths = []

        def upload(self, path, directory, name, attempt):
            assert attempt == 0
            self.paths.append(f"{directory}/{name}")
            return UploadResult(name, 12)

    def producer(path):
        operation = db.begin_nas_scope(path.parent)
        operation["intents"] = [{"path": str(path), "succeeded": True}]
        return [operation]

    def overview(path):
        return [{"image_name": "source.tif", "image_path": "source.tif", "heatmap_path": str(path)}]

    archive = Archive()
    with closing(connect()) as source, closing(sqlite3.connect(":memory:")) as ledger:
        db._init_db()
        config = defaults("capi01", "MOD1")
        config["password"] = "fixture-not-a-production-password"
        source.executemany("INSERT INTO nas_category_epochs(kind, enabled) VALUES (?, ?)", config["enabled_types"].items())
        source.commit()
        config["_worker"] = {
            "reader": lambda: closing(connect()),
            "ledger": ledger,
            "discover": lambda conn, settings: discover(conn, heatmap_root=root,
                history=settings["history"], enabled={k for k, v in settings["enabled_types"].items() if v}),
            "allocate_target": allocate_target,
            "permit": lambda conn, item: snapshot_permit(conn, item.event_id, str(item.source_path)),
            "revalidate": snapshot_still_valid,
            "snapshot": snapshot,
        }
        original = root / "20261221" / "PANEL1" / "overview_021500.jpg"
        record_id = db.save_inference_record(
            "PANEL1", "M", "CAPI01", (64, 64), "OK", "OK", "", 1, 0, "",
            "2026-12-21 02:15:00", "2026-12-21 02:15:01", 1.0,
            image_results_data=overview(original), nas_operations=producer(original),
        )
        assert run_one_batch(source, config, archive, now)["success"] == 1
        side = original.parent / "side_white_fixture" / "side.jpg"
        db.save_side_white_result(record_id, {"status": "NO_CANDIDATES", "artifacts": {"side": str(side)}},
                                  nas_generation=0, nas_operations=producer(side))
        assert run_one_batch(source, config, archive, now)["success"] == 1
        db.update_record_for_rerun(record_id, "OK", 1, 0, "", 1.0, image_results_data=overview(original),
                                   nas_operations=producer(original))
        assert run_one_batch(source, config, archive, now)["success"] == 1
        assert run_one_batch(source, config, archive, now)["success"] == 0
        assert archive.paths == [
            "20261220/CAPI01/PANEL1/overview_021500.jpg",
            "20261220/CAPI01/PANEL1/side_white/side.jpg",
            "20261220/CAPI01/PANEL1/overview_021500_reinfer1.jpg",
        ]
