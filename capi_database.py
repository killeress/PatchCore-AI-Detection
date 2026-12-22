"""
CAPI AI 推論結果資料庫模組

使用 SQLite 持久化推論結果，支援追溯查詢。
三層資料結構: inference_records → image_results → tile_results

使用方式:
    from capi_database import CAPIDatabase
    db = CAPIDatabase("/data/capi_ai/capi_results.db")
    record_id = db.save_inference_record(...)
"""

import sqlite3
import threading
import json
import re
import os
import logging
import hashlib
import hmac
import math
import uuid
from contextlib import closing
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any, Tuple
from urllib.parse import urlparse
from capi_auto_model_switch import SERIES_PREFIX_LENGTH
from capi_tile_diagnostics import decorate_edge_ng_evidence, scratch_position_match
from capi_version import get_version_info

# Snapshot at process startup so in-place updates cannot relabel running code.
_APP_VERSION = get_version_info()["version"]

_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_FACTORY_DAY_START_TIME = "07:30:00"
_MES_COMPARISON_FULL_SCAN_DAYS = 30
_POOL_SERIES_SQL = f"substr(trim(machine_id), 1, {SERIES_PREFIX_LENGTH}) COLLATE NOCASE"
logger = logging.getLogger(__name__)


def _record_nas_overview_events(conn, record_id, nas_generation):
    """Record optional metadata without losing the enclosing business write."""
    events = []
    try:
        from capi_nas_state import record_event
        conn.execute("SAVEPOINT nas_overview_events")
        for row in conn.execute(
            "SELECT id FROM image_results WHERE record_id=? AND COALESCE(heatmap_path, '')<>''",
            (record_id,),
        ).fetchall():
            events.append(record_event(conn, record_id, nas_generation, "overview", row[0]))
        for kind, table in (("tile", "tile_results"), ("edge", "edge_defect_results")):
            for row in conn.execute(
                f"SELECT child.id FROM {table} child JOIN image_results img "
                "ON img.id=child.image_result_id WHERE img.record_id=? "
                "AND COALESCE(child.heatmap_path, '')<>''", (record_id,),
            ).fetchall():
                events.append(record_event(conn, record_id, nas_generation, kind, row[0]))
        conn.execute("RELEASE SAVEPOINT nas_overview_events")
        return events
    except Exception:
        logger.exception("NAS overview event tracking failed for record %s", record_id)
        try:
            conn.execute("ROLLBACK TO SAVEPOINT nas_overview_events")
            conn.execute("RELEASE SAVEPOINT nas_overview_events")
            conn.execute("UPDATE nas_metadata SET tracking_failed=1 WHERE singleton=1")
        except Exception:
            logger.exception("Unable to persist NAS tracking failure")
        return []


def _finish_nas_operations(conn, operations, event_ids):
    if not operations:
        if event_ids:
            try:
                conn.execute("UPDATE nas_metadata SET tracking_failed=1 WHERE singleton=1")
            except Exception:
                logger.exception("Unable to persist untracked NAS producer failure")
        return
    try:
        from capi_nas_state import finish_producer
        conn.execute("SAVEPOINT nas_finish_operations")
        try:
            for operation in operations:
                finish_producer(conn, operation["scope"], operation["op_id"], operation["intents"],
                                event_ids, heatmap_root=operation.get("heatmap_root"))
        except Exception:
            conn.execute("ROLLBACK TO SAVEPOINT nas_finish_operations")
            raise
        finally:
            conn.execute("RELEASE SAVEPOINT nas_finish_operations")
    except Exception:
        logger.exception("NAS producer operation tracking failed")
        try:
            conn.execute("UPDATE nas_metadata SET tracking_failed=1 WHERE singleton=1")
        except Exception:
            logger.exception("Unable to persist NAS tracking failure")


def _record_nas_child_event(conn, record_id, nas_generation, kind, source_id):
    try:
        from capi_nas_state import record_event
        if nas_generation is None:
            raise ValueError("NAS event generation is unknown")
        conn.execute("SAVEPOINT nas_child_event")
        try:
            event_id = record_event(conn, record_id, nas_generation, kind, source_id)
        except Exception:
            conn.execute("ROLLBACK TO SAVEPOINT nas_child_event")
            raise
        finally:
            conn.execute("RELEASE SAVEPOINT nas_child_event")
        return event_id
    except Exception:
        logger.exception("NAS %s event tracking failed for record %s", kind, record_id)
        try:
            conn.execute("UPDATE nas_metadata SET tracking_failed=1 WHERE singleton=1")
        except Exception:
            logger.exception("Unable to persist NAS tracking failure")
        return None

_DEFAULT_CENTRAL_DASHBOARD_CONFIG = {
    "title": "寧波廠區 CAPI AI 中控看板",
    "refreshIntervalSeconds": 30,
    "requestTimeoutSeconds": 8,
    "lines": [
        {
            "id": "mod2-capi03",
            "factory": "MOD2",
            "line": "CAPI03",
            "pcName": "CAPI03",
            "apiUrl": "http://10.174.37.81/api/status",
            "dashboardUrl": "http://10.174.37.81/",
            "overexposedUrl": "http://10.174.37.81/overexposed",
            "enabled": True,
        },
        {
            "id": "mod2-capi13",
            "factory": "MOD2",
            "line": "CAPI13",
            "pcName": "CAPI13",
            "apiUrl": "http://10.174.37.84/api/status",
            "dashboardUrl": "http://10.174.37.84/",
            "overexposedUrl": "http://10.174.37.84/overexposed",
            "enabled": True,
        },
        {
            "id": "mod2-hm-83",
            "factory": "MOD2",
            "line": "HM",
            "pcName": "10.174.24.83",
            "apiUrl": "http://10.174.24.83/api/status",
            "dashboardUrl": "http://10.174.24.83/",
            "overexposedUrl": "http://10.174.24.83/overexposed",
            "enabled": True,
        },
        {
            "id": "mod2-hm-103",
            "factory": "MOD2",
            "line": "HM",
            "pcName": "10.174.24.103",
            "apiUrl": "http://10.174.24.103/api/status",
            "dashboardUrl": "http://10.174.24.103/",
            "overexposedUrl": "http://10.174.24.103/overexposed",
            "enabled": True,
        },
        {
            "id": "mod2-capi08",
            "factory": "MOD2",
            "line": "CAPI08",
            "pcName": "CAPI08",
            "apiUrl": "http://10.174.37.160/api/status",
            "dashboardUrl": "http://10.174.37.160/",
            "overexposedUrl": "http://10.174.37.160/overexposed",
            "enabled": True,
        },
        {
            "id": "mod2-capi01",
            "factory": "MOD2",
            "line": "CAPI01",
            "pcName": "CAPI01",
            "apiUrl": "http://10.174.37.137/api/status",
            "dashboardUrl": "http://10.174.37.137/",
            "overexposedUrl": "http://10.174.37.137/overexposed",
            "enabled": True,
        },
        {
            "id": "mod2-capi14",
            "factory": "MOD2",
            "line": "CAPI14",
            "pcName": "CAPI14",
            "apiUrl": "http://10.174.37.67/api/status",
            "dashboardUrl": "http://10.174.37.67/",
            "overexposedUrl": "http://10.174.37.67/overexposed",
            "enabled": True,
        },
        {
            "id": "mod2-capi02",
            "factory": "MOD2",
            "line": "CAPI02",
            "pcName": "CAPI02",
            "apiUrl": "http://10.174.37.208/api/status",
            "dashboardUrl": "http://10.174.37.208/",
            "overexposedUrl": "http://10.174.37.208/overexposed",
            "enabled": True,
        },
        {
            "id": "mod1-capi35",
            "factory": "MOD1",
            "line": "CAPI35",
            "pcName": "CAPI35",
            "apiUrl": "http://10.172.25.105/api/status",
            "dashboardUrl": "http://10.172.25.105/",
            "overexposedUrl": "http://10.172.25.105/overexposed",
            "enabled": True,
        },
        {
            "id": "mod1-capi34",
            "factory": "MOD1",
            "line": "CAPI34",
            "pcName": "CAPI34",
            "apiUrl": "http://10.172.25.129/api/status",
            "dashboardUrl": "http://10.172.25.129/",
            "overexposedUrl": "http://10.172.25.129/overexposed",
            "enabled": True,
        },
    ],
}


def _next_date_str(date_str: str) -> str:
    return (datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")


def _factory_day_start_ts(date_str: str) -> str:
    return f"{date_str} {_FACTORY_DAY_START_TIME}"


def _factory_day_end_ts(date_str: str) -> str:
    return f"{_next_date_str(date_str)} {_FACTORY_DAY_START_TIME}"


def _normalize_inference_error_type(ai_judgment: str, error_message: str) -> str:
    judgment = str(ai_judgment or "").strip()
    error_type = judgment[4:].strip() if judgment.startswith("ERR:") else ""
    if not error_type:
        error_type = str(error_message or "").strip()
    if not error_type:
        return "Unknown"

    match = re.match(r"([A-Za-z][A-Za-z0-9_-]*)", error_type)
    return match.group(1) if match else error_type


class CAPIDatabase:
    """CAPI AI 推論結果 SQLite 資料庫"""

    # 共用 SQL 條件片段（search_records 與 get_inference_stats 共用）
    _AOI_NG_COND = "machine_judgment != '' AND machine_judgment != 'OK'"
    _AI_OK_COND = "ai_judgment IN ('OK', 'OK-i', 'OK-s')"
    _AI_NG_COND = "ai_judgment LIKE 'NG%'"
    _ERR_COND = "ai_judgment LIKE 'ERR%'"

    def __init__(self, db_path: str):
        """
        初始化資料庫連線

        Args:
            db_path: SQLite 資料庫檔案路徑
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        try:
            from capi_nas_state import OwnerLocks
            self._nas_owner_locks = OwnerLocks(self.db_path)
        except Exception:
            self._nas_owner_locks = False
            logger.exception('NAS producer owner locks unavailable')
        self._init_db()

    def _get_conn(self, timeout: float = 30) -> sqlite3.Connection:
        """取得資料庫連線 (每個執行緒需要獨立連線)"""
        conn = sqlite3.connect(str(self.db_path), timeout=float(timeout))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _mark_nas_tracking_failed(self, *, timeout: float = 1.0):
        try:
            conn = self._get_conn(timeout=timeout)
            try:
                conn.execute("UPDATE nas_metadata SET tracking_failed=1 WHERE singleton=1")
                conn.commit()
            finally:
                conn.close()
        except Exception:
            logger.exception("Unable to persist NAS tracking failure")

    def begin_nas_scope(self, scope, *, heatmap_root=None, timeout: float = 1.0):
        """Start a short producer marker; never wait for network or abort business."""
        try:
            from capi_nas_state import begin_scope
            scope = str(Path(scope).resolve())
            op_id = uuid.uuid4().hex
            locks = getattr(self, '_nas_owner_locks', None)
            if locks is False:
                raise RuntimeError('NAS producer owner locks unavailable')
            guard = locks.owner() if locks is not None else None
            conn = self._get_conn(timeout=timeout)
            try:
                conn.execute("BEGIN IMMEDIATE")
                begin_scope(conn, scope, op_id, owner_token=guard.token if guard is not None else None,
                            owner_identity=guard.identity if guard is not None else None)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            return {"scope": scope, "op_id": op_id, "heatmap_root": heatmap_root}
        except Exception:
            logger.exception("Unable to begin NAS producer scope")
            self._mark_nas_tracking_failed()
            return None

    def abort_nas_scope(self, operation, *, timeout: float = 2.0):
        if not operation:
            return
        try:
            from capi_nas_state import abort_scope, finish_producer
            conn = self._get_conn(timeout=timeout)
            try:
                conn.execute("BEGIN IMMEDIATE")
                if operation.get("intents") is None:
                    abort_scope(conn, operation["scope"], operation["op_id"])
                else:
                    # The writer returned through its guard, so exact writes are
                    # known. With no committed events, invalidate these paths only.
                    finish_producer(conn, operation["scope"], operation["op_id"],
                                    operation["intents"], ())
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        except Exception:
            logger.exception("Unable to abort NAS producer scope")
            self._mark_nas_tracking_failed()

    def recover_nas_tracking(self) -> Dict[str, int]:
        """Reset NAS tracking_failed/dirty flags from the current event boundary."""
        from capi_nas_state import reset_tracking_failure
        conn = self._get_conn(timeout=5.0)
        try:
            conn.execute("BEGIN IMMEDIATE")
            result = reset_tracking_failure(conn)
            conn.commit()
            return result
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self):
        """建立資料表"""
        conn = self._get_conn()
        try:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS inference_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    glass_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    machine_no TEXT NOT NULL,
                    app_version TEXT DEFAULT '',
                    resolution_x INTEGER DEFAULT 0,
                    resolution_y INTEGER DEFAULT 0,
                    machine_judgment TEXT DEFAULT '',
                    ai_judgment TEXT DEFAULT '',
                    image_dir TEXT DEFAULT '',
                    total_images INTEGER DEFAULT 0,
                    ng_images INTEGER DEFAULT 0,
                    ng_details TEXT DEFAULT '',
                    request_time TEXT NOT NULL,
                    response_time TEXT DEFAULT '',
                    client_request_text TEXT DEFAULT '',
                    client_response_text TEXT DEFAULT '',
                    processing_seconds REAL DEFAULT 0.0,
                    heatmap_dir TEXT DEFAULT '',
                    error_message TEXT DEFAULT '',
                    client_bomb_info TEXT DEFAULT '',
                    aoi_machine_coords TEXT DEFAULT '',
                    image_preprocess_pipeline TEXT DEFAULT '',
                    image_preprocess_pipelines TEXT DEFAULT '',
                    image_preprocess_timing TEXT DEFAULT '',
                    created_at TEXT DEFAULT (datetime('now', 'localtime'))
                );

                CREATE TABLE IF NOT EXISTS side_white_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_id INTEGER NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    candidate_count INTEGER NOT NULL DEFAULT 0,
                    payload TEXT NOT NULL,
                    review_decision TEXT NOT NULL DEFAULT 'unreviewed',
                    review_note TEXT NOT NULL DEFAULT '',
                    reviewed_by TEXT NOT NULL DEFAULT '',
                    reviewed_at TEXT NOT NULL DEFAULT '',
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (record_id) REFERENCES inference_records(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_side_white_review
                    ON side_white_results(review_decision, id DESC);

                CREATE TABLE IF NOT EXISTS image_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_id INTEGER NOT NULL,
                    image_path TEXT NOT NULL,
                    image_name TEXT NOT NULL,
                    image_width INTEGER DEFAULT 0,
                    image_height INTEGER DEFAULT 0,
                    otsu_bounds TEXT DEFAULT '',
                    panel_polygon TEXT,
                    tile_count INTEGER DEFAULT 0,
                    excluded_tiles INTEGER DEFAULT 0,
                    anomaly_count INTEGER DEFAULT 0,
                    max_score REAL DEFAULT 0.0,
                    is_ng INTEGER DEFAULT 0,
                    is_dust_only INTEGER DEFAULT 0,
                    is_bomb INTEGER DEFAULT 0,
                    inference_time_ms REAL DEFAULT 0.0,
                    heatmap_path TEXT DEFAULT '',
                    mark_text TEXT DEFAULT '',
                    mark_confidence REAL DEFAULT 0.0,
                    mark_bbox TEXT DEFAULT '',
                    mark_roi TEXT DEFAULT '',
                    mark_orientation TEXT DEFAULT '',
                    mark_source_image TEXT DEFAULT '',
                    white_frame_result TEXT DEFAULT '',
                    FOREIGN KEY (record_id) REFERENCES inference_records(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS tile_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_result_id INTEGER NOT NULL,
                    tile_id INTEGER DEFAULT 0,
                    x INTEGER DEFAULT 0,
                    y INTEGER DEFAULT 0,
                    width INTEGER DEFAULT 0,
                    height INTEGER DEFAULT 0,
                    score REAL DEFAULT 0.0,
                    is_anomaly INTEGER DEFAULT 0,
                    is_dust INTEGER DEFAULT 0,
                    dust_iou REAL DEFAULT 0.0,
                    is_bomb INTEGER DEFAULT 0,
                    bomb_code TEXT DEFAULT '',
                    peak_x INTEGER DEFAULT -1,
                    peak_y INTEGER DEFAULT -1,
                    heatmap_path TEXT DEFAULT '',
                    is_exclude_zone INTEGER DEFAULT 0,
                    is_aoi_coord INTEGER DEFAULT 0,
                    aoi_defect_code TEXT DEFAULT '',
                    aoi_product_x INTEGER DEFAULT -1,
                    aoi_product_y INTEGER DEFAULT -1,
                    aoi_image_x INTEGER DEFAULT -1,
                    aoi_image_y INTEGER DEFAULT -1,
                    aoi_tile_shift_dx INTEGER DEFAULT 0,
                    aoi_tile_shift_dy INTEGER DEFAULT 0,
                    scratch_score REAL DEFAULT 0.0,
                    scratch_filtered INTEGER DEFAULT 0,
                    zone TEXT DEFAULT '',
                    FOREIGN KEY (image_result_id) REFERENCES image_results(id) ON DELETE CASCADE
                );

                -- CV 邊緣缺陷結果 (獨立於 tile_results)
                CREATE TABLE IF NOT EXISTS edge_defect_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_result_id INTEGER NOT NULL,
                    side TEXT NOT NULL DEFAULT '',
                    area INTEGER DEFAULT 0,
                    bbox_x INTEGER DEFAULT 0,
                    bbox_y INTEGER DEFAULT 0,
                    bbox_w INTEGER DEFAULT 0,
                    bbox_h INTEGER DEFAULT 0,
                    max_diff REAL DEFAULT 0.0,
                    center_x INTEGER DEFAULT 0,
                    center_y INTEGER DEFAULT 0,
                    heatmap_path TEXT DEFAULT '',
                    is_dust INTEGER DEFAULT 0,
                    FOREIGN KEY (image_result_id) REFERENCES image_results(id) ON DELETE CASCADE
                );

                -- RIC 匯入批次追蹤
                CREATE TABLE IF NOT EXISTS ric_import_batches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    total_records INTEGER DEFAULT 0,
                    import_time TEXT NOT NULL,
                    created_at TEXT DEFAULT (datetime('now', 'localtime'))
                );

                -- RIC 人工檢驗原始資料
                CREATE TABLE IF NOT EXISTS ric_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id INTEGER NOT NULL,
                    timestamp TEXT,
                    ric_id TEXT,
                    pnl_id TEXT NOT NULL,
                    prod_id TEXT,
                    mach_id TEXT,
                    station TEXT,
                    ipaddress TEXT,
                    keytime TEXT,
                    datastr TEXT,
                    ric_judgment TEXT,
                    FOREIGN KEY (batch_id) REFERENCES ric_import_batches(id)
                );

                -- 索引
                CREATE INDEX IF NOT EXISTS idx_records_glass_id ON inference_records(glass_id);
                CREATE INDEX IF NOT EXISTS idx_records_created_at ON inference_records(created_at);
                CREATE INDEX IF NOT EXISTS idx_records_request_time ON inference_records(request_time);
                CREATE INDEX IF NOT EXISTS idx_records_request_time_dt
                    ON inference_records(datetime(request_time) DESC, id DESC);
                CREATE INDEX IF NOT EXISTS idx_records_machine_no ON inference_records(machine_no);
                CREATE INDEX IF NOT EXISTS idx_records_model_id ON inference_records(model_id);
                CREATE INDEX IF NOT EXISTS idx_records_ai_judgment ON inference_records(ai_judgment);
                CREATE INDEX IF NOT EXISTS idx_records_glass_request_time ON inference_records(glass_id, request_time DESC);
                CREATE INDEX IF NOT EXISTS idx_image_results_record_id ON image_results(record_id);
                CREATE INDEX IF NOT EXISTS idx_tile_results_image_id ON tile_results(image_result_id);
                CREATE INDEX IF NOT EXISTS idx_edge_defects_image_id ON edge_defect_results(image_result_id);
                CREATE INDEX IF NOT EXISTS idx_ric_pnl_id ON ric_records(pnl_id);
                CREATE INDEX IF NOT EXISTS idx_ric_mach_id ON ric_records(mach_id);
                CREATE INDEX IF NOT EXISTS idx_ric_batch ON ric_records(batch_id);

                -- Keep each explanation snapshot available after inference record cleanup.
                CREATE TABLE IF NOT EXISTS ai_explanation_calls (
                    id INTEGER PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    station TEXT NOT NULL,
                    record_id INTEGER NOT NULL,
                    mode TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    http_status INTEGER,
                    service_status TEXT,
                    response_json TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_ai_explanation_calls_record
                    ON ai_explanation_calls(record_id, id);
                CREATE INDEX IF NOT EXISTS idx_ai_explanation_calls_status
                    ON ai_explanation_calls(service_status, http_status);

                CREATE TABLE IF NOT EXISTS ai_explanation_feedback (
                    call_id INTEGER PRIMARY KEY REFERENCES ai_explanation_calls(id) ON DELETE CASCADE,
                    token_hash TEXT NOT NULL,
                    rating TEXT CHECK (rating IN ('helpful', 'needs_improvement')),
                    reasons_json TEXT NOT NULL DEFAULT '[]',
                    comment TEXT NOT NULL DEFAULT '',
                    feedback_at TEXT,
                    reviewed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_ai_explanation_feedback_rating
                    ON ai_explanation_feedback(rating, call_id);

                -- 設定參數表 (存放可調整的推論參數)
                CREATE TABLE IF NOT EXISTS config_params (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    param_name TEXT NOT NULL UNIQUE,
                    param_value TEXT NOT NULL DEFAULT '',
                    param_type TEXT NOT NULL DEFAULT 'str',
                    description TEXT DEFAULT '',
                    updated_at TEXT DEFAULT (datetime('now', 'localtime'))
                );

                -- 設定修改歷史紀錄
                CREATE TABLE IF NOT EXISTS config_change_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    param_name TEXT NOT NULL,
                    old_value TEXT DEFAULT '',
                    new_value TEXT DEFAULT '',
                    change_reason TEXT DEFAULT '',
                    changed_by TEXT DEFAULT '',
                    changed_at TEXT DEFAULT (datetime('now', 'localtime'))
                );

                -- 參數設定登入帳號
                CREATE TABLE IF NOT EXISTS settings_users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    is_admin INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    updated_at TEXT DEFAULT (datetime('now', 'localtime'))
                );

                CREATE INDEX IF NOT EXISTS idx_config_param_name ON config_params(param_name);
                CREATE INDEX IF NOT EXISTS idx_config_history_param ON config_change_history(param_name);
                CREATE INDEX IF NOT EXISTS idx_config_history_time ON config_change_history(changed_at);
                CREATE INDEX IF NOT EXISTS idx_settings_users_username ON settings_users(username);

                -- Client accuracy records (TIME_STAMP + PNL_ID 為複合唯一鍵)
                CREATE TABLE IF NOT EXISTS client_accuracy_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    time_stamp TEXT NOT NULL,
                    pnl_id TEXT NOT NULL,
                    mach_id TEXT,
                    result_eqp TEXT,
                    result_ai TEXT,
                    result_ric TEXT,
                    datastr TEXT,
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    UNIQUE(time_stamp, pnl_id)
                );
                CREATE INDEX IF NOT EXISTS idx_client_acc_pnl ON client_accuracy_records(pnl_id);
                CREATE INDEX IF NOT EXISTS idx_client_acc_time ON client_accuracy_records(time_stamp);

                -- Miss review records (漏檢原因回填)
                CREATE TABLE IF NOT EXISTS miss_review (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_record_id INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    note TEXT DEFAULT '',
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    updated_at TEXT DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (client_record_id) REFERENCES client_accuracy_records(id),
                    UNIQUE(client_record_id)
                );
                CREATE INDEX IF NOT EXISTS idx_miss_review_client ON miss_review(client_record_id);

                -- Over review records (過檢原因回填)
                CREATE TABLE IF NOT EXISTS over_review (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_record_id INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    note TEXT DEFAULT '',
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    updated_at TEXT DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (client_record_id) REFERENCES client_accuracy_records(id),
                    UNIQUE(client_record_id)
                );
                CREATE INDEX IF NOT EXISTS idx_over_review_client ON over_review(client_record_id);

                -- MES Report comparison manual review.
                -- Deliberately no FK to inference_records: reviewed evidence must survive
                -- inference/tile retention cleanup.
                CREATE TABLE IF NOT EXISTS mes_comparison_review (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    inference_record_id INTEGER NOT NULL UNIQUE,
                    glass_id TEXT NOT NULL,
                    model_id TEXT DEFAULT '',
                    machine_no TEXT DEFAULT '',
                    request_time TEXT DEFAULT '',
                    ai_judgment TEXT DEFAULT '',
                    mes_judgment TEXT DEFAULT '',
                    review_type TEXT NOT NULL,
                    category TEXT NOT NULL,
                    note TEXT DEFAULT '',
                    reviewer TEXT DEFAULT '',
                    confirmed_ng INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    updated_at TEXT DEFAULT (datetime('now', 'localtime'))
                );
                CREATE INDEX IF NOT EXISTS idx_mes_review_type
                    ON mes_comparison_review(review_type, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_mes_review_machine
                    ON mes_comparison_review(machine_no, model_id, updated_at DESC);

                -- Durable NG samples from human-confirmed AOI tiles,
                -- inference-record manual adds, or training bomb crops.
                -- Source IDs are snapshots only (no FK) so the validation DB remains
                -- usable after tile_results/image_results are cleaned.
                CREATE TABLE IF NOT EXISTS ng_validation_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    review_id INTEGER NOT NULL,
                    inference_record_id INTEGER NOT NULL,
                    tile_result_id INTEGER NOT NULL,
                    image_result_id INTEGER NOT NULL,
                    glass_id TEXT NOT NULL,
                    model_id TEXT DEFAULT '',
                    machine_no TEXT DEFAULT '',
                    request_time TEXT DEFAULT '',
                    image_name TEXT NOT NULL,
                    source_image_path TEXT DEFAULT '',
                    lighting TEXT NOT NULL,
                    zone TEXT DEFAULT '',
                    aoi_defect_code TEXT DEFAULT '',
                    aoi_product_x INTEGER DEFAULT -1,
                    aoi_product_y INTEGER DEFAULT -1,
                    aoi_image_x INTEGER DEFAULT -1,
                    aoi_image_y INTEGER DEFAULT -1,
                    tile_x INTEGER DEFAULT 0,
                    tile_y INTEGER DEFAULT 0,
                    tile_w INTEGER DEFAULT 0,
                    tile_h INTEGER DEFAULT 0,
                    ai_score REAL DEFAULT 0.0,
                    crop_path TEXT NOT NULL,
                    sample_source TEXT NOT NULL DEFAULT 'manual_review',
                    status TEXT NOT NULL DEFAULT 'confirmed',
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    updated_at TEXT DEFAULT (datetime('now', 'localtime')),
                    UNIQUE(review_id, tile_result_id)
                );
                CREATE INDEX IF NOT EXISTS idx_ng_validation_status
                    ON ng_validation_samples(status, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_ng_validation_unit
                    ON ng_validation_samples(model_id, lighting, zone, status);
                CREATE INDEX IF NOT EXISTS idx_ng_validation_review
                    ON ng_validation_samples(review_id, status);
                CREATE INDEX IF NOT EXISTS idx_ng_validation_tile
                    ON ng_validation_samples(tile_result_id, status);

                -- Versioned model exams against the durable NG validation samples.
                -- Bundle/sample IDs are snapshots only so historical results remain
                -- readable after a model or validation image is removed.
                CREATE TABLE IF NOT EXISTS model_validation_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candidate_bundle_id INTEGER NOT NULL,
                    baseline_bundle_id INTEGER,
                    machine_id TEXT NOT NULL DEFAULT '',
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    progress INTEGER NOT NULL DEFAULT 0,
                    state TEXT NOT NULL DEFAULT 'pending',
                    candidate_snapshot TEXT NOT NULL DEFAULT '{}',
                    baseline_snapshot TEXT NOT NULL DEFAULT '{}',
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    error_message TEXT DEFAULT '',
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    started_at TEXT,
                    completed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_model_validation_candidate
                    ON model_validation_runs(candidate_bundle_id, id DESC);
                CREATE INDEX IF NOT EXISTS idx_model_validation_state
                    ON model_validation_runs(state, id DESC);

                CREATE TABLE IF NOT EXISTS model_validation_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    sample_id INTEGER NOT NULL,
                    review_id INTEGER,
                    glass_id TEXT DEFAULT '',
                    model_id TEXT DEFAULT '',
                    lighting TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    image_name TEXT DEFAULT '',
                    aoi_defect_code TEXT DEFAULT '',
                    category TEXT DEFAULT '',
                    candidate_score REAL,
                    candidate_threshold REAL,
                    candidate_caught INTEGER,
                    candidate_error TEXT DEFAULT '',
                    baseline_score REAL,
                    baseline_threshold REAL,
                    baseline_caught INTEGER,
                    baseline_error TEXT DEFAULT '',
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    UNIQUE(run_id, sample_id)
                );
                CREATE INDEX IF NOT EXISTS idx_model_validation_result_run
                    ON model_validation_results(run_id, sample_id);

                -- Over-retrain pool (過檢 tile 重訓候選池)
                CREATE TABLE IF NOT EXISTS over_retrain_pool (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_record_id INTEGER,
                    inference_record_id INTEGER NOT NULL,
                    tile_result_id INTEGER UNIQUE,
                    image_result_id INTEGER NOT NULL,
                    machine_id TEXT NOT NULL,
                    machine_no TEXT DEFAULT '',
                    pnl_id TEXT NOT NULL,
                    client_time_stamp TEXT DEFAULT '',
                    datastr TEXT DEFAULT '',
                    screen_prefix TEXT NOT NULL,
                    lighting TEXT NOT NULL,
                    zone TEXT DEFAULT '',
                    source_path TEXT NOT NULL,
                    thumb_path TEXT DEFAULT '',
                    tile_x INTEGER DEFAULT 0,
                    tile_y INTEGER DEFAULT 0,
                    tile_w INTEGER DEFAULT 0,
                    tile_h INTEGER DEFAULT 0,
                    score REAL DEFAULT 0.0,
                    sample_source TEXT NOT NULL DEFAULT 'ric_over_review',
                    added_to_job_id TEXT DEFAULT '',
                    added_to_bundle_id INTEGER,
                    added_to_unit TEXT DEFAULT '',
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    updated_at TEXT DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (client_record_id) REFERENCES client_accuracy_records(id),
                    FOREIGN KEY (inference_record_id) REFERENCES inference_records(id),
                    FOREIGN KEY (tile_result_id) REFERENCES tile_results(id) ON DELETE SET NULL
                );
                CREATE INDEX IF NOT EXISTS idx_over_retrain_pool_created
                    ON over_retrain_pool(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_over_retrain_pool_machine
                    ON over_retrain_pool(machine_id, lighting, zone);
                CREATE INDEX IF NOT EXISTS idx_over_retrain_pool_client
                    ON over_retrain_pool(client_record_id);

                -- Within-spec suggestion calculation logs (過檢 Review 規格內建議)
                CREATE TABLE IF NOT EXISTS within_spec_review_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_record_id INTEGER,
                    inference_record_id INTEGER NOT NULL,
                    suggested INTEGER NOT NULL DEFAULT 0,
                    category TEXT DEFAULT '',
                    reason TEXT DEFAULT '',
                    detail_json TEXT NOT NULL DEFAULT '{}',
                    error_message TEXT DEFAULT '',
                    source TEXT DEFAULT 'review',
                    processing_seconds REAL DEFAULT 0.0,
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (client_record_id) REFERENCES client_accuracy_records(id) ON DELETE CASCADE,
                    FOREIGN KEY (inference_record_id) REFERENCES inference_records(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_within_spec_log_client
                    ON within_spec_review_log(client_record_id, id DESC);
                CREATE INDEX IF NOT EXISTS idx_within_spec_log_inference
                    ON within_spec_review_log(inference_record_id);

                -- 中心刮痕收件成功後的本機歸類憑據；保留來源以供重試與撤回。
                CREATE TABLE IF NOT EXISTS scratch_sample_classifications (
                    tile_result_id INTEGER PRIMARY KEY,
                    sample_id TEXT NOT NULL,
                    center_ip TEXT NOT NULL,
                    updated_at TEXT DEFAULT (datetime('now', 'localtime'))
                );

                -- Scratch 誤救標記 (以 tile 為單位，供 DINOv2 再訓練負樣本收集)
                CREATE TABLE IF NOT EXISTS scratch_rescue_review (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tile_result_id INTEGER NOT NULL,
                    is_misrescue INTEGER NOT NULL DEFAULT 1,
                    note TEXT DEFAULT '',
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    updated_at TEXT DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (tile_result_id) REFERENCES tile_results(id),
                    UNIQUE(tile_result_id)
                );
                CREATE INDEX IF NOT EXISTS idx_scratch_rescue_review_tile ON scratch_rescue_review(tile_result_id);

                -- 訓練 Job 狀態追蹤
                -- panel_modes: JSON array，元素 full / inner_only / edge_only / corners_only，與 panel_paths 同長度。
                --   NULL 視同 ["full"] * len(panel_paths)（向下相容舊 job）。
                CREATE TABLE IF NOT EXISTS training_jobs (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id          TEXT UNIQUE,
                    machine_id      TEXT NOT NULL,
                    state           TEXT NOT NULL,
                    started_at      TEXT,
                    completed_at    TEXT,
                    panel_paths     TEXT,
                    panel_modes     TEXT,
                    output_bundle   TEXT,
                    error_message   TEXT,
                    training_params TEXT,
                    training_scope  TEXT,
                    training_data_source TEXT,
                    image_preprocess_pipeline TEXT,
                    image_preprocess_pipelines TEXT,
                    preprocess_after_tiling   INTEGER DEFAULT 0,
                    tile_stride     INTEGER,
                    grid_canonicalization TEXT
                );

                -- 已訓練模型 bundle 元資料
                CREATE TABLE IF NOT EXISTS model_registry (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    machine_id        TEXT NOT NULL,
                    bundle_path       TEXT UNIQUE NOT NULL,
                    trained_at        TEXT NOT NULL,
                    panel_count       INTEGER,
                    inner_tile_count  INTEGER,
                    edge_tile_count   INTEGER,
                    ng_tile_count     INTEGER,
                    bundle_size_bytes INTEGER,
                    is_active         INTEGER DEFAULT 0,
                    job_id            TEXT,
                    notes             TEXT
                );

                -- Client 機種前 8 碼或完整名稱 → 模型 bundle 自動切換規則
                CREATE TABLE IF NOT EXISTS auto_model_switch_rules (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    series_prefix TEXT NOT NULL,
                    match_mode    TEXT NOT NULL DEFAULT 'prefix',
                    bundle_id     INTEGER NOT NULL,
                    notes         TEXT DEFAULT '',
                    created_at    TEXT DEFAULT (datetime('now', 'localtime')),
                    updated_at    TEXT DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (bundle_id) REFERENCES model_registry(id) ON DELETE CASCADE,
                    UNIQUE(series_prefix, match_mode)
                );
                CREATE INDEX IF NOT EXISTS idx_auto_model_switch_rules_series
                    ON auto_model_switch_rules(series_prefix);

                CREATE TABLE IF NOT EXISTS auto_model_switch_history (
                    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                    checked_at            TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                    requested_model_id    TEXT NOT NULL DEFAULT '',
                    series_prefix         TEXT NOT NULL DEFAULT '',
                    previous_bundle_id    INTEGER,
                    previous_bundle_label TEXT DEFAULT '',
                    target_bundle_id      INTEGER,
                    target_bundle_label   TEXT DEFAULT '',
                    action                TEXT NOT NULL,
                    status                TEXT NOT NULL,
                    message               TEXT DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_auto_model_switch_history_checked
                    ON auto_model_switch_history(checked_at DESC);
                CREATE INDEX IF NOT EXISTS idx_auto_model_switch_history_series
                    ON auto_model_switch_history(series_prefix, checked_at DESC);

                -- Wizard step 3 review 用暫存 tile pool (zone 允許 NULL 以支援 NG tiles)
                CREATE TABLE IF NOT EXISTS training_tile_pool (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id      TEXT NOT NULL,
                    lighting    TEXT NOT NULL,
                    zone        TEXT,
                    source      TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    thumb_path  TEXT,
                    panel_path  TEXT,
                    tile_index  INTEGER,
                    tile_x      INTEGER,
                    tile_y      INTEGER,
                    tile_width  INTEGER,
                    tile_height INTEGER,
                    decision    TEXT DEFAULT 'accept'
                );
                CREATE INDEX IF NOT EXISTS idx_tile_pool_job ON training_tile_pool(job_id, lighting, zone, source);
                CREATE TABLE IF NOT EXISTS tile_score_cache (
                    tile_id           INTEGER NOT NULL,
                    scoring_bundle_id INTEGER NOT NULL,
                    score             REAL    NOT NULL,
                    computed_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (tile_id, scoring_bundle_id)
                );
                CREATE INDEX IF NOT EXISTS idx_score_cache_bundle
                    ON tile_score_cache(scoring_bundle_id);

                -- 管理員確認的 MARK 誤判樣本，永久作為後續版本回歸集。
                CREATE TABLE IF NOT EXISTS mark_calibration_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_sha256 TEXT NOT NULL UNIQUE,
                    image_path TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    expected_text TEXT NOT NULL,
                    original_text TEXT DEFAULT '',
                    original_confidence REAL DEFAULT 0.0,
                    original_roi TEXT DEFAULT '',
                    original_orientation TEXT DEFAULT '',
                    original_bbox TEXT DEFAULT '',
                    prototype_json TEXT NOT NULL,
                    rotation_applied INTEGER NOT NULL DEFAULT 0,
                    profile_id_before INTEGER DEFAULT 0,
                    candidate_profile_id INTEGER DEFAULT 0,
                    created_by TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    updated_by TEXT DEFAULT '',
                    updated_reason TEXT DEFAULT '',
                    updated_at TEXT DEFAULT '',
                    revision_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT DEFAULT (datetime('now', 'localtime'))
                );
                CREATE INDEX IF NOT EXISTS idx_mark_calibration_created
                    ON mark_calibration_samples(created_at DESC, id DESC);

                CREATE TABLE IF NOT EXISTS mark_calibration_sample_revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sample_id INTEGER NOT NULL,
                    previous_expected_text TEXT NOT NULL,
                    new_expected_text TEXT NOT NULL,
                    previous_prototype_json TEXT NOT NULL,
                    new_prototype_json TEXT NOT NULL,
                    changed_by TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    FOREIGN KEY (sample_id)
                        REFERENCES mark_calibration_samples(id)
                );
                CREATE INDEX IF NOT EXISTS idx_mark_calibration_revision_sample
                    ON mark_calibration_sample_revisions(sample_id, id DESC);

                -- MARK 辨識 profile 為不可變版本；status 只表示生命週期。
                CREATE TABLE IF NOT EXISTS mark_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    parent_profile_id INTEGER DEFAULT 0,
                    rollback_of_profile_id INTEGER DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'validating',
                    profile_json TEXT NOT NULL,
                    sample_set_sha256 TEXT NOT NULL DEFAULT '',
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    regression_total INTEGER NOT NULL DEFAULT 0,
                    regression_passed INTEGER NOT NULL DEFAULT 0,
                    regression_failed INTEGER NOT NULL DEFAULT 0,
                    regression_report TEXT DEFAULT '{}',
                    created_by TEXT NOT NULL DEFAULT '',
                    change_reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT DEFAULT (datetime('now', 'localtime')),
                    activated_at TEXT DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_mark_profiles_status
                    ON mark_profiles(status, id DESC);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_mark_profiles_one_active
                    ON mark_profiles(status) WHERE status = 'active';

                -- 中控看板顯示設定。即時設備狀態仍由各 PC API 取得。
                CREATE TABLE IF NOT EXISTS central_dashboard_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    title TEXT NOT NULL,
                    refresh_interval_seconds INTEGER NOT NULL DEFAULT 30,
                    request_timeout_seconds INTEGER NOT NULL DEFAULT 8,
                    updated_by TEXT DEFAULT '',
                    updated_at TEXT DEFAULT (datetime('now', 'localtime'))
                );

                CREATE TABLE IF NOT EXISTS central_dashboard_lines (
                    id TEXT PRIMARY KEY,
                    factory TEXT NOT NULL,
                    line_name TEXT NOT NULL,
                    pc_name TEXT NOT NULL,
                    api_url TEXT NOT NULL,
                    dashboard_url TEXT DEFAULT '',
                    overexposed_url TEXT DEFAULT '',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    is_production INTEGER NOT NULL DEFAULT 0,
                    production_date TEXT NOT NULL DEFAULT '',
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    updated_by TEXT DEFAULT '',
                    updated_at TEXT DEFAULT (datetime('now', 'localtime'))
                );
                CREATE INDEX IF NOT EXISTS idx_central_dashboard_lines_order
                    ON central_dashboard_lines(sort_order, id);

                -- 重點機種關注清單。看板依線體最近回報機種比對顯示提示。
                CREATE TABLE IF NOT EXISTS central_dashboard_watch_models (
                    model TEXT PRIMARY KEY,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    updated_by TEXT DEFAULT '',
                    updated_at TEXT DEFAULT (datetime('now', 'localtime'))
                );

                -- Client 機種切換事件。server 偵測到同一機台機種變更時寫入，
                -- 中控看板依 switched_at 顯示限時提醒（重啟不丟）。
                CREATE TABLE IF NOT EXISTS model_switch_events (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    machine_no     TEXT NOT NULL,
                    previous_model TEXT NOT NULL,
                    new_model      TEXT NOT NULL,
                    switched_at    TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
                );
                CREATE INDEX IF NOT EXISTS idx_model_switch_events_machine
                    ON model_switch_events(machine_no, id DESC);
                CREATE INDEX IF NOT EXISTS idx_model_switch_events_time
                    ON model_switch_events(switched_at DESC);

                -- RAM 容量基準與異動稽核，獨立於推論資料保留政策。
                CREATE TABLE IF NOT EXISTS ram_capacity_state (
                    hostname TEXT PRIMARY KEY,
                    baseline_total_gb REAL NOT NULL CHECK (baseline_total_gb > 0),
                    current_total_gb REAL NOT NULL CHECK (current_total_gb > 0),
                    first_observed_at TEXT NOT NULL,
                    last_observed_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ram_capacity_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hostname TEXT NOT NULL,
                    previous_total_gb REAL NOT NULL,
                    new_total_gb REAL NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    detected_at TEXT NOT NULL,
                    acknowledged_by TEXT NOT NULL DEFAULT '',
                    acknowledged_at TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_ram_capacity_events_host
                    ON ram_capacity_events(hostname, id DESC);
            """)
            
            # Migration for adding missing columns to existing database
            def add_column_if_not_exists(table, column, def_type):
                cursor = conn.execute(f"PRAGMA table_info({table})")
                columns = [row[1] for row in cursor.fetchall()]
                if column not in columns:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {def_type}")

            add_column_if_not_exists("ram_capacity_events", "acknowledged_by", "TEXT NOT NULL DEFAULT ''")
            add_column_if_not_exists("ram_capacity_events", "acknowledged_at", "TEXT NOT NULL DEFAULT ''")

            # 舊規則保留為前綴比對；唯一鍵改為名稱 + 比對方式。
            rule_columns = {row[1] for row in conn.execute("PRAGMA table_info(auto_model_switch_rules)")}
            if "match_mode" not in rule_columns:
                conn.execute("SAVEPOINT migrate_auto_model_switch_rules")
                try:
                    conn.execute("""CREATE TABLE auto_model_switch_rules_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        series_prefix TEXT NOT NULL,
                        match_mode TEXT NOT NULL DEFAULT 'prefix',
                        bundle_id INTEGER NOT NULL,
                        notes TEXT DEFAULT '',
                        created_at TEXT DEFAULT (datetime('now', 'localtime')),
                        updated_at TEXT DEFAULT (datetime('now', 'localtime')),
                        FOREIGN KEY (bundle_id) REFERENCES model_registry(id) ON DELETE CASCADE,
                        UNIQUE(series_prefix, match_mode)
                    )""")
                    conn.execute("""INSERT INTO auto_model_switch_rules_new
                        (id, series_prefix, match_mode, bundle_id, notes, created_at, updated_at)
                        SELECT id, series_prefix, 'prefix', bundle_id, notes, created_at, updated_at
                        FROM auto_model_switch_rules""")
                    conn.execute("DROP TABLE auto_model_switch_rules")
                    conn.execute("ALTER TABLE auto_model_switch_rules_new RENAME TO auto_model_switch_rules")
                    conn.execute("""CREATE INDEX idx_auto_model_switch_rules_series
                        ON auto_model_switch_rules(series_prefix)""")
                    conn.execute("RELEASE SAVEPOINT migrate_auto_model_switch_rules")
                except Exception:
                    conn.execute("ROLLBACK TO SAVEPOINT migrate_auto_model_switch_rules")
                    conn.execute("RELEASE SAVEPOINT migrate_auto_model_switch_rules")
                    raise

            add_column_if_not_exists(
                "central_dashboard_lines",
                "is_production",
                "INTEGER NOT NULL DEFAULT 0",
            )
            add_column_if_not_exists(
                "central_dashboard_lines",
                "production_date",
                "TEXT NOT NULL DEFAULT ''",
            )

            def ensure_within_spec_log_schema():
                cursor = conn.execute("PRAGMA table_info(within_spec_review_log)")
                columns = {row[1]: row for row in cursor.fetchall()}
                client_col = columns.get("client_record_id")
                needs_rebuild = bool(client_col and client_col[3])
                if needs_rebuild:
                    conn.execute("ALTER TABLE within_spec_review_log RENAME TO within_spec_review_log_old")
                    conn.executescript("""
                        CREATE TABLE within_spec_review_log (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            client_record_id INTEGER,
                            inference_record_id INTEGER NOT NULL,
                            suggested INTEGER NOT NULL DEFAULT 0,
                            category TEXT DEFAULT '',
                            reason TEXT DEFAULT '',
                            detail_json TEXT NOT NULL DEFAULT '{}',
                            error_message TEXT DEFAULT '',
                            source TEXT DEFAULT 'review',
                            processing_seconds REAL DEFAULT 0.0,
                            created_at TEXT DEFAULT (datetime('now', 'localtime')),
                            FOREIGN KEY (client_record_id) REFERENCES client_accuracy_records(id) ON DELETE CASCADE,
                            FOREIGN KEY (inference_record_id) REFERENCES inference_records(id) ON DELETE CASCADE
                        );
                    """)
                    conn.execute(
                        """INSERT INTO within_spec_review_log
                           (id, client_record_id, inference_record_id, suggested, category, reason,
                            detail_json, error_message, source, processing_seconds, created_at)
                           SELECT id, client_record_id, inference_record_id, suggested, category, reason,
                                  detail_json, error_message, 'review', processing_seconds, created_at
                             FROM within_spec_review_log_old"""
                    )
                    conn.execute("DROP TABLE within_spec_review_log_old")

                add_column_if_not_exists("within_spec_review_log", "source", "TEXT DEFAULT 'review'")
                conn.executescript("""
                    CREATE INDEX IF NOT EXISTS idx_within_spec_log_client
                        ON within_spec_review_log(client_record_id, id DESC);
                    CREATE INDEX IF NOT EXISTS idx_within_spec_log_inference
                        ON within_spec_review_log(inference_record_id);
                    CREATE INDEX IF NOT EXISTS idx_within_spec_log_source
                        ON within_spec_review_log(source, id DESC);
                """)

            ensure_within_spec_log_schema()

            def ensure_over_retrain_pool_schema():
                cursor = conn.execute("PRAGMA table_info(over_retrain_pool)")
                columns = {row[1]: row for row in cursor.fetchall()}
                client_col = columns.get("client_record_id")
                tile_col = columns.get("tile_result_id")
                tile_fk = next(
                    (
                        row for row in conn.execute(
                            "PRAGMA foreign_key_list(over_retrain_pool)"
                        )
                        if row[3] == "tile_result_id"
                    ),
                    None,
                )
                # Pool crops and training markers must survive when rerun replaces
                # their source tile. The old tile link becomes a detached snapshot.
                needs_rebuild = (
                    bool(client_col and client_col[3])
                    or bool(tile_col and tile_col[3])
                    or not tile_fk
                    or str(tile_fk[6]).upper() != "SET NULL"
                )
                if needs_rebuild:
                    has_sample_source = "sample_source" in columns
                    conn.execute(
                        "ALTER TABLE over_retrain_pool RENAME TO over_retrain_pool_old"
                    )
                    conn.executescript("""
                        CREATE TABLE over_retrain_pool (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            client_record_id INTEGER,
                            inference_record_id INTEGER NOT NULL,
                            tile_result_id INTEGER UNIQUE,
                            image_result_id INTEGER NOT NULL,
                            machine_id TEXT NOT NULL,
                            machine_no TEXT DEFAULT '',
                            pnl_id TEXT NOT NULL,
                            client_time_stamp TEXT DEFAULT '',
                            datastr TEXT DEFAULT '',
                            screen_prefix TEXT NOT NULL,
                            lighting TEXT NOT NULL,
                            zone TEXT DEFAULT '',
                            source_path TEXT NOT NULL,
                            thumb_path TEXT DEFAULT '',
                            tile_x INTEGER DEFAULT 0,
                            tile_y INTEGER DEFAULT 0,
                            tile_w INTEGER DEFAULT 0,
                            tile_h INTEGER DEFAULT 0,
                            score REAL DEFAULT 0.0,
                            sample_source TEXT NOT NULL DEFAULT 'ric_over_review',
                            added_to_job_id TEXT DEFAULT '',
                            added_to_bundle_id INTEGER,
                            added_to_unit TEXT DEFAULT '',
                            created_at TEXT DEFAULT (datetime('now', 'localtime')),
                            updated_at TEXT DEFAULT (datetime('now', 'localtime')),
                            FOREIGN KEY (client_record_id) REFERENCES client_accuracy_records(id),
                            FOREIGN KEY (inference_record_id) REFERENCES inference_records(id),
                            FOREIGN KEY (tile_result_id) REFERENCES tile_results(id) ON DELETE SET NULL
                        );
                    """)
                    source_expr = (
                        "COALESCE(sample_source, 'ric_over_review')"
                        if has_sample_source else
                        "'ric_over_review'"
                    )
                    conn.execute(
                        f"""INSERT INTO over_retrain_pool
                            (id, client_record_id, inference_record_id, tile_result_id,
                             image_result_id, machine_id, machine_no, pnl_id,
                             client_time_stamp, datastr, screen_prefix, lighting, zone,
                             source_path, thumb_path, tile_x, tile_y, tile_w, tile_h,
                             score, sample_source, added_to_job_id, added_to_bundle_id,
                             added_to_unit, created_at, updated_at)
                            SELECT id, client_record_id, inference_record_id, tile_result_id,
                                   image_result_id, machine_id, machine_no, pnl_id,
                                   client_time_stamp, datastr, screen_prefix, lighting, zone,
                                   source_path, thumb_path, tile_x, tile_y, tile_w, tile_h,
                                   score, {source_expr}, added_to_job_id, added_to_bundle_id,
                                   added_to_unit, created_at, updated_at
                              FROM over_retrain_pool_old"""
                    )
                    conn.execute("DROP TABLE over_retrain_pool_old")

                add_column_if_not_exists(
                    "over_retrain_pool",
                    "sample_source",
                    "TEXT NOT NULL DEFAULT 'ric_over_review'",
                )
                conn.executescript(f"""
                    CREATE INDEX IF NOT EXISTS idx_over_retrain_pool_created
                        ON over_retrain_pool(created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_over_retrain_pool_machine
                        ON over_retrain_pool(machine_id, lighting, zone);
                    CREATE INDEX IF NOT EXISTS idx_over_retrain_pool_series
                        ON over_retrain_pool({_POOL_SERIES_SQL}, lighting, zone);
                    CREATE INDEX IF NOT EXISTS idx_over_retrain_pool_client
                        ON over_retrain_pool(client_record_id);
                """)

            ensure_over_retrain_pool_schema()

            add_column_if_not_exists("config_change_history", "changed_by", "TEXT DEFAULT ''")
            add_column_if_not_exists(
                "mark_profiles",
                "sample_set_sha256",
                "TEXT NOT NULL DEFAULT ''",
            )
            add_column_if_not_exists(
                "mark_calibration_samples",
                "updated_by",
                "TEXT DEFAULT ''",
            )
            add_column_if_not_exists(
                "mark_calibration_samples",
                "updated_reason",
                "TEXT DEFAULT ''",
            )
            add_column_if_not_exists(
                "mark_calibration_samples",
                "updated_at",
                "TEXT DEFAULT ''",
            )
            add_column_if_not_exists(
                "mark_calibration_samples",
                "revision_count",
                "INTEGER NOT NULL DEFAULT 0",
            )

            if not conn.execute(
                "SELECT id FROM settings_users WHERE username = ?",
                ("admin",),
            ).fetchone():
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conn.execute(
                    """INSERT INTO settings_users
                       (username, password_hash, is_admin, created_at, updated_at)
                       VALUES (?, ?, 1, ?, ?)""",
                    ("admin", self._hash_settings_password("INXCAPI"), now, now),
                )

            if not conn.execute(
                "SELECT id FROM mark_profiles WHERE status = 'active' LIMIT 1"
            ).fetchone():
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conn.execute(
                    """INSERT OR IGNORE INTO mark_profiles
                       (status, profile_json, sample_count, regression_report,
                        created_by, change_reason, created_at, activated_at)
                       VALUES ('active', ?, 0, '{}', 'system', ?, ?, ?)""",
                    (
                        json.dumps(
                            {"schema_version": 1, "prototypes": []},
                            ensure_ascii=False,
                        ),
                        "內建點陣模板",
                        now,
                        now,
                    ),
                )

            add_column_if_not_exists("inference_records", "app_version", "TEXT DEFAULT ''")
            add_column_if_not_exists("inference_records", "error_message", "TEXT DEFAULT ''")
            add_column_if_not_exists("inference_records", "client_bomb_info", "TEXT DEFAULT ''")
            add_column_if_not_exists("inference_records", "client_request_text", "TEXT DEFAULT ''")
            add_column_if_not_exists("inference_records", "client_response_text", "TEXT DEFAULT ''")
            add_column_if_not_exists("inference_records", "aoi_machine_coords", "TEXT DEFAULT ''")
            add_column_if_not_exists("inference_records", "image_preprocess_pipeline", "TEXT DEFAULT ''")
            add_column_if_not_exists("inference_records", "image_preprocess_pipelines", "TEXT DEFAULT ''")
            add_column_if_not_exists("inference_records", "image_preprocess_timing", "TEXT DEFAULT ''")
            add_column_if_not_exists(
                "ng_validation_samples",
                "sample_source",
                "TEXT NOT NULL DEFAULT 'manual_review'",
            )
            add_column_if_not_exists("image_results", "is_bomb", "INTEGER DEFAULT 0")
            add_column_if_not_exists("image_results", "mark_text", "TEXT DEFAULT ''")
            add_column_if_not_exists("image_results", "mark_confidence", "REAL DEFAULT 0.0")
            add_column_if_not_exists("image_results", "mark_bbox", "TEXT DEFAULT ''")
            add_column_if_not_exists("image_results", "panel_polygon", "TEXT")
            add_column_if_not_exists("image_results", "mark_roi", "TEXT DEFAULT ''")
            add_column_if_not_exists("image_results", "mark_orientation", "TEXT DEFAULT ''")
            add_column_if_not_exists("image_results", "mark_source_image", "TEXT DEFAULT ''")
            add_column_if_not_exists("image_results", "white_frame_result", "TEXT DEFAULT ''")
            add_column_if_not_exists("tile_results", "is_bomb", "INTEGER DEFAULT 0")
            add_column_if_not_exists("tile_results", "bomb_code", "TEXT DEFAULT ''")
            add_column_if_not_exists("tile_results", "peak_x", "INTEGER DEFAULT -1")
            add_column_if_not_exists("tile_results", "peak_y", "INTEGER DEFAULT -1")
            add_column_if_not_exists("edge_defect_results", "is_dust", "INTEGER DEFAULT 0")
            add_column_if_not_exists("edge_defect_results", "is_bomb", "INTEGER DEFAULT 0")
            add_column_if_not_exists("edge_defect_results", "bomb_code", "TEXT DEFAULT ''")
            add_column_if_not_exists("edge_defect_results", "is_cv_ok", "INTEGER DEFAULT 0")
            add_column_if_not_exists("edge_defect_results", "threshold_used", "INTEGER DEFAULT 0")
            add_column_if_not_exists("edge_defect_results", "min_area_used", "INTEGER DEFAULT 0")
            add_column_if_not_exists("edge_defect_results", "min_max_diff_used", "INTEGER DEFAULT 0")
            # PatchCore inspector 路徑 (aoi_edge 可切換)
            add_column_if_not_exists("edge_defect_results", "inspector_mode", "TEXT DEFAULT 'cv'")
            add_column_if_not_exists("edge_defect_results", "patchcore_score", "REAL DEFAULT 0.0")
            add_column_if_not_exists("edge_defect_results", "patchcore_threshold", "REAL DEFAULT 0.0")
            add_column_if_not_exists("edge_defect_results", "patchcore_ok_reason", "TEXT DEFAULT ''")
            # Phase 6 fusion 欄位
            add_column_if_not_exists("edge_defect_results", "source_inspector", "TEXT DEFAULT ''")
            add_column_if_not_exists("edge_defect_results", "d_edge_px", "REAL DEFAULT 0.0")
            add_column_if_not_exists("edge_defect_results", "fusion_fallback_reason", "TEXT DEFAULT ''")
            # Phase 7 PC ROI 內移欄位
            add_column_if_not_exists("edge_defect_results", "pc_roi_origin_x", "INTEGER DEFAULT 0")
            add_column_if_not_exists("edge_defect_results", "pc_roi_origin_y", "INTEGER DEFAULT 0")
            add_column_if_not_exists("edge_defect_results", "pc_roi_shift_dx", "INTEGER DEFAULT 0")
            add_column_if_not_exists("edge_defect_results", "pc_roi_shift_dy", "INTEGER DEFAULT 0")
            add_column_if_not_exists("edge_defect_results", "pc_roi_fallback_reason", "TEXT DEFAULT ''")
            add_column_if_not_exists("tile_results", "is_exclude_zone", "INTEGER DEFAULT 0")
            add_column_if_not_exists("tile_results", "is_aoi_coord", "INTEGER DEFAULT 0")
            add_column_if_not_exists("tile_results", "aoi_defect_code", "TEXT DEFAULT ''")
            add_column_if_not_exists("tile_results", "aoi_product_x", "INTEGER DEFAULT -1")
            add_column_if_not_exists("tile_results", "aoi_product_y", "INTEGER DEFAULT -1")
            add_column_if_not_exists("tile_results", "aoi_image_x", "INTEGER DEFAULT -1")
            add_column_if_not_exists("tile_results", "aoi_image_y", "INTEGER DEFAULT -1")
            add_column_if_not_exists("tile_results", "aoi_tile_shift_dx", "INTEGER DEFAULT 0")
            add_column_if_not_exists("tile_results", "aoi_tile_shift_dy", "INTEGER DEFAULT 0")
            add_column_if_not_exists("inference_records", "inference_log", "TEXT DEFAULT ''")
            add_column_if_not_exists("inference_records", "omit_overexposed", "INTEGER DEFAULT 0")
            add_column_if_not_exists("inference_records", "omit_overexposure_info", "TEXT DEFAULT ''")
            # Scratch classifier post-filter (over-review reduction)
            add_column_if_not_exists("tile_results", "scratch_score", "REAL DEFAULT 0.0")
            add_column_if_not_exists("tile_results", "scratch_filtered", "INTEGER DEFAULT 0")
            add_column_if_not_exists("image_results", "scratch_filter_count", "INTEGER DEFAULT 0")
            add_column_if_not_exists("training_jobs", "training_params", "TEXT")
            add_column_if_not_exists("training_tile_pool", "dataset_role", "TEXT NOT NULL DEFAULT 'train'")
            add_column_if_not_exists("training_tile_pool", "validation_label", "TEXT NOT NULL DEFAULT ''")
            add_column_if_not_exists("training_tile_pool", "validation_group", "TEXT NOT NULL DEFAULT ''")
            add_column_if_not_exists("training_tile_pool", "review_geometry", "TEXT")
            add_column_if_not_exists("training_tile_pool", "auto_exclusion", "TEXT")
            conn.execute("""CREATE TABLE IF NOT EXISTS training_review_rules (
                machine_id TEXT NOT NULL, lighting TEXT NOT NULL, zone TEXT NOT NULL,
                rules TEXT NOT NULL, PRIMARY KEY(machine_id, lighting, zone))""")
            # 8 panel wizard：前 3 = full（收 inner+edge），後 5 = corners_only（只收 4 角給 edge 模型補強）
            add_column_if_not_exists("training_jobs", "panel_modes", "TEXT")
            # 6-step wizard：完整訓練或局部重訓 scope（mode / selected_units / target_bundle_id）
            add_column_if_not_exists("training_jobs", "training_scope", "TEXT")
            add_column_if_not_exists("training_jobs", "training_data_source", "TEXT")
            add_column_if_not_exists("training_jobs", "image_preprocess_pipeline", "TEXT")
            add_column_if_not_exists("training_jobs", "image_preprocess_pipelines", "TEXT")
            add_column_if_not_exists("training_jobs", "preprocess_after_tiling", "INTEGER DEFAULT 0")
            add_column_if_not_exists("training_jobs", "tile_stride", "INTEGER")
            add_column_if_not_exists("training_jobs", "grid_canonicalization", "TEXT")
            add_column_if_not_exists("training_tile_pool", "panel_path", "TEXT")
            add_column_if_not_exists("training_tile_pool", "tile_index", "INTEGER")
            add_column_if_not_exists("training_tile_pool", "tile_x", "INTEGER")
            add_column_if_not_exists("training_tile_pool", "tile_y", "INTEGER")
            add_column_if_not_exists("training_tile_pool", "tile_width", "INTEGER")
            add_column_if_not_exists("training_tile_pool", "tile_height", "INTEGER")
            add_column_if_not_exists("model_registry", "notes", "TEXT")
            # 新架構 (C-10) per-tile model routing 紀錄："inner" / "edge" / "bright_spot"；v1 為 ""
            add_column_if_not_exists("tile_results", "zone", "TEXT DEFAULT ''")
            add_column_if_not_exists("tile_results", "dust_detail_text", "TEXT DEFAULT ''")
            add_column_if_not_exists("tile_results", "edge_light_leak_result", "TEXT DEFAULT ''")
            add_column_if_not_exists("tile_results", "decision_context", "TEXT DEFAULT ''")
            add_column_if_not_exists("edge_defect_results", "decision_context", "TEXT DEFAULT ''")
            add_column_if_not_exists("edge_defect_results", "dust_detail_text", "TEXT DEFAULT ''")

            conn.executescript("""
                CREATE INDEX IF NOT EXISTS idx_image_results_dust_record
                    ON image_results(record_id) WHERE is_dust_only = 1;
                CREATE INDEX IF NOT EXISTS idx_tile_results_dust_image
                    ON tile_results(image_result_id) WHERE is_dust = 1;
                CREATE INDEX IF NOT EXISTS idx_tile_results_scratch_image
                    ON tile_results(image_result_id) WHERE scratch_filtered = 1;
                CREATE INDEX IF NOT EXISTS idx_edge_defects_dust_image
                    ON edge_defect_results(image_result_id) WHERE is_dust = 1;
            """)

            self._init_inference_statistics_history(conn)
            conn.commit()
            # Keep the upgrade watermark and all NAS tables in a single serialized
            # transaction, independent of the legacy executescript migrations.
            guards = []
            committed = False
            try:
                from capi_nas_state import initialize, recover_abandoned, release_owner_guards
                conn.execute("BEGIN IMMEDIATE")
                initialize(conn)
                locks = getattr(self, '_nas_owner_locks', None)
                if locks:
                    guards = recover_abandoned(conn, locks)
                conn.commit()
                committed = True
            except Exception:
                conn.rollback()
                logger.exception("NAS metadata initialization failed; NAS tracking unavailable")
            finally:
                if guards:
                    release_owner_guards(conn, guards, committed=committed)
        finally:
            conn.close()

    @staticmethod
    def _init_inference_statistics_history(conn: sqlite3.Connection) -> None:
        """Preserve reporting facts independently of inference detail retention.

        The source uses AUTOINCREMENT IDs, so a rerun replaces the same fact and
        a new request gets a new fact, even after all details have been deleted.
        Triggers also cover older application writers and direct SQL corrections.
        Install them and backfill in one write transaction so startup cannot race
        with a save or cleanup. Do not use executescript here: it commits first.
        """
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS inference_statistics_history (
                record_id INTEGER PRIMARY KEY,
                request_time TEXT NOT NULL,
                model_id TEXT NOT NULL,
                machine_no TEXT NOT NULL,
                machine_judgment TEXT DEFAULT '',
                ai_judgment TEXT DEFAULT '',
                error_message TEXT DEFAULT ''
            )
        """)
        # Intentionally no foreign key or DELETE trigger: detail cleanup must
        # never delete the historical reporting facts.
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_inference_statistics_request_time
            ON inference_statistics_history(datetime(request_time))
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_inference_statistics_machine_time
            ON inference_statistics_history(machine_no, datetime(request_time))
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS inference_statistics_metadata (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                initialized_at TEXT NOT NULL
            )
        """)

        fields = (
            "request_time", "model_id", "machine_no", "machine_judgment",
            "ai_judgment", "error_message",
        )
        columns = ", ".join(fields)
        new_values = ", ".join(f"NEW.{field}" for field in fields)
        updates = ", ".join(f"{field} = excluded.{field}" for field in fields)
        for name, event in (
            ("inference_statistics_insert", "INSERT"),
            ("inference_statistics_update", f"UPDATE OF {columns}"),
        ):
            conn.execute(f"""
                CREATE TRIGGER IF NOT EXISTS {name}
                AFTER {event} ON inference_records
                BEGIN
                    INSERT INTO inference_statistics_history (record_id, {columns})
                    VALUES (NEW.id, {new_values})
                    ON CONFLICT(record_id) DO UPDATE SET {updates};
                END
            """)

        if conn.execute(
            "SELECT 1 FROM inference_statistics_metadata WHERE singleton = 1"
        ).fetchone() is None:
            # Only surviving records can be backfilled. Keep the activation time
            # so the report can disclose that earlier history may be incomplete.
            conn.execute(f"""
                INSERT INTO inference_statistics_history (record_id, {columns})
                SELECT id, {columns} FROM inference_records WHERE 1
                ON CONFLICT(record_id) DO UPDATE SET {updates}
            """)
            conn.execute("""
                INSERT INTO inference_statistics_metadata (singleton, initialized_at)
                VALUES (1, ?)
            """, (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),))

    def save_inference_record(
        self,
        glass_id: str,
        model_id: str,
        machine_no: str,
        resolution: Tuple[int, int],
        machine_judgment: str,
        ai_judgment: str,
        image_dir: str,
        total_images: int,
        ng_images: int,
        ng_details: str,
        request_time: str,
        response_time: str,
        processing_seconds: float,
        heatmap_dir: str = "",
        error_message: str = "",
        client_bomb_info: str = "",
        client_request_text: str = "",
        client_response_text: str = "",
        aoi_machine_coords: str = "",
        image_results_data: Optional[List[Dict]] = None,
        inference_log: str = "",
        omit_overexposed: int = 0,
        omit_overexposure_info: str = "",
        image_preprocess_pipeline: Optional[list] = None,
        image_preprocess_timing: Optional[dict] = None,
        image_preprocess_pipelines: Optional[Dict[str, list]] = None,
        nas_operations: Optional[List[Dict]] = None,
    ) -> int:
        """
        儲存一筆完整推論記錄

        Args:
            glass_id: 玻璃 ID
            model_id: 機種 ID
            machine_no: 機台編號
            resolution: (寬, 高) 解析度
            machine_judgment: 機檢判定
            ai_judgment: AI 判定
            image_dir: 圖片目錄路徑
            total_images: 總圖片數
            ng_images: NG 圖片數
            ng_details: NG 詳細描述 (JSON string)
            request_time: 接收請求時間
            response_time: 回覆時間
            processing_seconds: 處理耗時 (秒)
            heatmap_dir: 熱力圖儲存目錄
            error_message: 錯誤訊息
            client_bomb_info: 客戶端傳來的炸彈座標資訊 (JSON 字串)
            client_request_text: 收到 Client 的原始請求字串
            client_response_text: 回覆 Client 的原始結果字串
            aoi_machine_coords: AOI 機台檢測座標 (TXT 報告解析, JSON 字串)
            image_results_data: 圖片級結果列表

        Returns:
            record_id
        """
        with self._lock:
            conn = self._get_conn()
            try:
                preprocess_json = (
                    json.dumps(image_preprocess_pipeline, ensure_ascii=False)
                    if image_preprocess_pipeline is not None else ""
                )
                preprocess_timing_json = (
                    json.dumps(image_preprocess_timing, ensure_ascii=False)
                    if image_preprocess_timing is not None else ""
                )
                preprocess_zones_json = (
                    json.dumps(image_preprocess_pipelines, ensure_ascii=False)
                    if image_preprocess_pipelines else ""
                )
                cursor = conn.execute(
                    """INSERT INTO inference_records
                       (glass_id, model_id, machine_no, resolution_x, resolution_y,
                        machine_judgment, ai_judgment, image_dir, total_images, ng_images,
                        ng_details, request_time, response_time, processing_seconds,
                        heatmap_dir, error_message, client_bomb_info,
                        client_request_text, client_response_text, aoi_machine_coords,
                        inference_log, omit_overexposed, omit_overexposure_info,
                        image_preprocess_pipeline, image_preprocess_pipelines,
                        image_preprocess_timing, app_version)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (glass_id, model_id, machine_no, resolution[0], resolution[1],
                     machine_judgment, ai_judgment, image_dir, total_images, ng_images,
                     ng_details, request_time, response_time, processing_seconds,
                     heatmap_dir, error_message, client_bomb_info,
                     client_request_text, client_response_text, aoi_machine_coords,
                     inference_log, omit_overexposed, omit_overexposure_info,
                     preprocess_json, preprocess_zones_json, preprocess_timing_json, _APP_VERSION)
                )
                record_id = cursor.lastrowid

                # 儲存圖片級結果
                if image_results_data:
                    for img_data in image_results_data:
                        img_cursor = conn.execute(
                            """INSERT INTO image_results
                               (record_id, image_path, image_name, image_width, image_height,
                                otsu_bounds, tile_count, excluded_tiles, anomaly_count,
                                max_score, is_ng, is_dust_only, is_bomb, inference_time_ms,
                                heatmap_path, scratch_filter_count,
                                mark_text, mark_confidence, mark_bbox, mark_roi,
                                mark_orientation, mark_source_image, white_frame_result, panel_polygon)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (record_id,
                             img_data.get("image_path", ""),
                             img_data.get("image_name", ""),
                             img_data.get("image_width", 0),
                             img_data.get("image_height", 0),
                             img_data.get("otsu_bounds", ""),
                             img_data.get("tile_count", 0),
                             img_data.get("excluded_tiles", 0),
                             img_data.get("anomaly_count", 0),
                             img_data.get("max_score", 0.0),
                             img_data.get("is_ng", 0),
                             img_data.get("is_dust_only", 0),
                             img_data.get("is_bomb", 0),
                             img_data.get("inference_time_ms", 0.0),
                             img_data.get("heatmap_path", ""),
                             img_data.get("scratch_filter_count", 0),
                             img_data.get("mark_text", ""),
                             img_data.get("mark_confidence", 0.0),
                             img_data.get("mark_bbox", ""),
                             img_data.get("mark_roi", ""),
                             img_data.get("mark_orientation", ""),
                             img_data.get("mark_source_image", ""),
                             img_data.get("white_frame_result", ""),
                             json.dumps(img_data["panel_polygon"]) if "panel_polygon" in img_data else None)
                        )
                        image_result_id = img_cursor.lastrowid

                        # 儲存 tile 級結果
                        for tile_data in img_data.get("tiles", []):
                            conn.execute(
                                """INSERT INTO tile_results
                                   (image_result_id, tile_id, x, y, width, height,
                                    score, is_anomaly, is_dust, dust_iou, is_bomb,
                                    bomb_code, peak_x, peak_y, heatmap_path,
                                    is_exclude_zone, is_aoi_coord, aoi_defect_code,
                                    aoi_product_x, aoi_product_y,
                                    aoi_image_x, aoi_image_y,
                                    aoi_tile_shift_dx, aoi_tile_shift_dy,
                                    scratch_score, scratch_filtered, zone, dust_detail_text, edge_light_leak_result, decision_context)
                                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                                (image_result_id,
                                 tile_data.get("tile_id", 0),
                                 tile_data.get("x", 0),
                                 tile_data.get("y", 0),
                                 tile_data.get("width", 0),
                                 tile_data.get("height", 0),
                                 tile_data.get("score", 0.0),
                                 tile_data.get("is_anomaly", 0),
                                 tile_data.get("is_dust", 0),
                                 tile_data.get("dust_iou", 0.0),
                                 tile_data.get("is_bomb", 0),
                                 tile_data.get("bomb_code", ""),
                                 tile_data.get("peak_x", -1),
                                 tile_data.get("peak_y", -1),
                                 tile_data.get("heatmap_path", ""),
                                 tile_data.get("is_exclude_zone", 0),
                                 tile_data.get("is_aoi_coord", 0),
                                 tile_data.get("aoi_defect_code", ""),
                                 tile_data.get("aoi_product_x", -1),
                                 tile_data.get("aoi_product_y", -1),
                                 tile_data.get("aoi_image_x", -1),
                                 tile_data.get("aoi_image_y", -1),
                                 tile_data.get("aoi_tile_shift_dx", 0),
                                 tile_data.get("aoi_tile_shift_dy", 0),
                                 tile_data.get("scratch_score", 0.0),
                                 int(tile_data.get("scratch_filtered", 0)),
                                 tile_data.get("zone", ""),
                                 tile_data.get("dust_detail_text", ""),
                                 tile_data.get("edge_light_leak_result", ""),
                                 tile_data.get("decision_context", ""))
                            )

                        # 儲存 CV 邊緣缺陷結果
                        for edge_data in img_data.get("edge_defects", []):
                            conn.execute(
                                """INSERT INTO edge_defect_results
                                   (image_result_id, side, area,
                                    bbox_x, bbox_y, bbox_w, bbox_h,
                                    max_diff, center_x, center_y, heatmap_path,
                                    is_dust, is_bomb, bomb_code, is_cv_ok,
                                    threshold_used, min_area_used, min_max_diff_used,
                                    inspector_mode, patchcore_score,
                                    patchcore_threshold, patchcore_ok_reason,
                                    source_inspector, d_edge_px, fusion_fallback_reason,
                                    pc_roi_origin_x, pc_roi_origin_y,
                                    pc_roi_shift_dx, pc_roi_shift_dy, pc_roi_fallback_reason,
                                    decision_context, dust_detail_text)
                                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                                (image_result_id,
                                 edge_data.get("side", ""),
                                 edge_data.get("area", 0),
                                 edge_data.get("bbox_x", 0),
                                 edge_data.get("bbox_y", 0),
                                 edge_data.get("bbox_w", 0),
                                 edge_data.get("bbox_h", 0),
                                 edge_data.get("max_diff", 0.0),
                                 edge_data.get("center_x", 0),
                                 edge_data.get("center_y", 0),
                                 edge_data.get("heatmap_path", ""),
                                 edge_data.get("is_dust", 0),
                                 edge_data.get("is_bomb", 0),
                                 edge_data.get("bomb_code", ""),
                                 edge_data.get("is_cv_ok", 0),
                                 edge_data.get("threshold_used", 0),
                                 edge_data.get("min_area_used", 0),
                                 edge_data.get("min_max_diff_used", 0),
                                 edge_data.get("inspector_mode", "cv"),
                                 edge_data.get("patchcore_score", 0.0),
                                 edge_data.get("patchcore_threshold", 0.0),
                                 edge_data.get("patchcore_ok_reason", ""),
                                 edge_data.get("source_inspector", ""),
                                 edge_data.get("d_edge_px", 0.0),
                                 edge_data.get("fusion_fallback_reason", ""),
                                 edge_data.get("pc_roi_origin_x", 0),
                                 edge_data.get("pc_roi_origin_y", 0),
                                 edge_data.get("pc_roi_shift_dx", 0),
                                 edge_data.get("pc_roi_shift_dy", 0),
                                 edge_data.get("pc_roi_fallback_reason", ""),
                                 edge_data.get("decision_context", ""),
                                 edge_data.get("dust_detail_text", ""))
                            )

                nas_event_ids = _record_nas_overview_events(conn, record_id, 0)
                _finish_nas_operations(conn, nas_operations, nas_event_ids)
                conn.commit()
                return record_id
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()

    def update_record_for_rerun(
        self,
        record_id: int,
        ai_judgment: str,
        total_images: int,
        ng_images: int,
        ng_details: str,
        processing_seconds: float,
        heatmap_dir: str = "",
        error_message: str = "",
        machine_judgment: Optional[str] = None,
        aoi_machine_coords: Optional[str] = None,
        image_results_data: Optional[List[Dict]] = None,
        inference_log: str = "",
        omit_overexposed: int = 0,
        omit_overexposure_info: str = "",
        image_preprocess_pipeline: Optional[list] = None,
        image_preprocess_timing: Optional[dict] = None,
        image_preprocess_pipelines: Optional[Dict[str, list]] = None,
        nas_operations: Optional[List[Dict]] = None,
    ) -> Optional[int]:
        """
        重新推論後覆蓋更新紀錄 (同一 record_id)

        1. 刪除舊的 tile_results, edge_defect_results, image_results, side_white_results
        2. 更新 inference_records 欄位
        3. 插入新的 image_results, tile_results, edge_defect_results
        """
        with self._lock:
            conn = self._get_conn()
            try:
                # --- 刪除舊的子紀錄 (CASCADE 會自動刪除 tile_results, edge_defect_results) ---
                conn.execute(
                    "DELETE FROM image_results WHERE record_id = ?",
                    (record_id,),
                )
                conn.execute("DELETE FROM side_white_results WHERE record_id = ?", (record_id,))

                # --- 更新主紀錄 ---
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                preprocess_json = (
                    json.dumps(image_preprocess_pipeline, ensure_ascii=False)
                    if image_preprocess_pipeline is not None else ""
                )
                preprocess_timing_json = (
                    json.dumps(image_preprocess_timing, ensure_ascii=False)
                    if image_preprocess_timing is not None else ""
                )
                preprocess_zones_json = (
                    json.dumps(image_preprocess_pipelines, ensure_ascii=False)
                    if image_preprocess_pipelines else ""
                )
                cursor = conn.execute(
                    """UPDATE inference_records SET
                           ai_judgment = ?,
                           machine_judgment = COALESCE(?, machine_judgment),
                           total_images = ?,
                           ng_images = ?,
                           ng_details = ?,
                           response_time = ?,
                           processing_seconds = ?,
                           heatmap_dir = ?,
                           error_message = ?,
                           aoi_machine_coords = COALESCE(?, aoi_machine_coords),
                           inference_log = ?,
                           omit_overexposed = ?,
                           omit_overexposure_info = ?,
                           image_preprocess_pipeline = ?,
                           image_preprocess_pipelines = ?,
                           image_preprocess_timing = ?,
                           app_version = ?
                       WHERE id = ?""",
                    (ai_judgment, machine_judgment, total_images, ng_images, ng_details,
                     now_str, processing_seconds, heatmap_dir, error_message,
                     aoi_machine_coords, inference_log, omit_overexposed, omit_overexposure_info,
                     preprocess_json, preprocess_zones_json, preprocess_timing_json, _APP_VERSION,
                     record_id),
                )
                if cursor.rowcount == 0:
                    raise ValueError(f"update_record_for_rerun: record_id {record_id} not found")

                # --- 插入新的子紀錄 ---
                if image_results_data:
                    for img_data in image_results_data:
                        img_cursor = conn.execute(
                            """INSERT INTO image_results
                               (record_id, image_path, image_name, image_width, image_height,
                                otsu_bounds, tile_count, excluded_tiles, anomaly_count,
                                max_score, is_ng, is_dust_only, is_bomb, inference_time_ms,
                                heatmap_path, scratch_filter_count,
                                mark_text, mark_confidence, mark_bbox, mark_roi,
                                mark_orientation, mark_source_image, white_frame_result, panel_polygon)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (record_id,
                             img_data.get("image_path", ""),
                             img_data.get("image_name", ""),
                             img_data.get("image_width", 0),
                             img_data.get("image_height", 0),
                             img_data.get("otsu_bounds", ""),
                             img_data.get("tile_count", 0),
                             img_data.get("excluded_tiles", 0),
                             img_data.get("anomaly_count", 0),
                             img_data.get("max_score", 0.0),
                             img_data.get("is_ng", 0),
                             img_data.get("is_dust_only", 0),
                             img_data.get("is_bomb", 0),
                             img_data.get("inference_time_ms", 0.0),
                             img_data.get("heatmap_path", ""),
                             img_data.get("scratch_filter_count", 0),
                             img_data.get("mark_text", ""),
                             img_data.get("mark_confidence", 0.0),
                             img_data.get("mark_bbox", ""),
                             img_data.get("mark_roi", ""),
                             img_data.get("mark_orientation", ""),
                             img_data.get("mark_source_image", ""),
                             img_data.get("white_frame_result", ""),
                             json.dumps(img_data["panel_polygon"]) if "panel_polygon" in img_data else None)
                        )
                        image_result_id = img_cursor.lastrowid

                        for tile_data in img_data.get("tiles", []):
                            conn.execute(
                                """INSERT INTO tile_results
                                   (image_result_id, tile_id, x, y, width, height,
                                    score, is_anomaly, is_dust, dust_iou, is_bomb,
                                    bomb_code, peak_x, peak_y, heatmap_path,
                                    is_exclude_zone, is_aoi_coord, aoi_defect_code,
                                    aoi_product_x, aoi_product_y,
                                    aoi_image_x, aoi_image_y,
                                    aoi_tile_shift_dx, aoi_tile_shift_dy,
                                    scratch_score, scratch_filtered, zone, dust_detail_text, edge_light_leak_result, decision_context)
                                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                                (image_result_id,
                                 tile_data.get("tile_id", 0),
                                 tile_data.get("x", 0),
                                 tile_data.get("y", 0),
                                 tile_data.get("width", 0),
                                 tile_data.get("height", 0),
                                 tile_data.get("score", 0.0),
                                 tile_data.get("is_anomaly", 0),
                                 tile_data.get("is_dust", 0),
                                 tile_data.get("dust_iou", 0.0),
                                 tile_data.get("is_bomb", 0),
                                 tile_data.get("bomb_code", ""),
                                 tile_data.get("peak_x", -1),
                                 tile_data.get("peak_y", -1),
                                 tile_data.get("heatmap_path", ""),
                                 tile_data.get("is_exclude_zone", 0),
                                 tile_data.get("is_aoi_coord", 0),
                                 tile_data.get("aoi_defect_code", ""),
                                 tile_data.get("aoi_product_x", -1),
                                 tile_data.get("aoi_product_y", -1),
                                 tile_data.get("aoi_image_x", -1),
                                 tile_data.get("aoi_image_y", -1),
                                 tile_data.get("aoi_tile_shift_dx", 0),
                                 tile_data.get("aoi_tile_shift_dy", 0),
                                 tile_data.get("scratch_score", 0.0),
                                 int(tile_data.get("scratch_filtered", 0)),
                                 tile_data.get("zone", ""),
                                 tile_data.get("dust_detail_text", ""),
                                 tile_data.get("edge_light_leak_result", ""),
                                 tile_data.get("decision_context", ""))
                            )

                        for edge_data in img_data.get("edge_defects", []):
                            conn.execute(
                                """INSERT INTO edge_defect_results
                                   (image_result_id, side, area,
                                    bbox_x, bbox_y, bbox_w, bbox_h,
                                    max_diff, center_x, center_y, heatmap_path,
                                    is_dust, is_bomb, bomb_code, is_cv_ok,
                                    threshold_used, min_area_used, min_max_diff_used,
                                    inspector_mode, patchcore_score,
                                    patchcore_threshold, patchcore_ok_reason,
                                    source_inspector, d_edge_px, fusion_fallback_reason,
                                    pc_roi_origin_x, pc_roi_origin_y,
                                    pc_roi_shift_dx, pc_roi_shift_dy, pc_roi_fallback_reason,
                                    decision_context, dust_detail_text)
                                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                                (image_result_id,
                                 edge_data.get("side", ""),
                                 edge_data.get("area", 0),
                                 edge_data.get("bbox_x", 0),
                                 edge_data.get("bbox_y", 0),
                                 edge_data.get("bbox_w", 0),
                                 edge_data.get("bbox_h", 0),
                                 edge_data.get("max_diff", 0.0),
                                 edge_data.get("center_x", 0),
                                 edge_data.get("center_y", 0),
                                 edge_data.get("heatmap_path", ""),
                                 edge_data.get("is_dust", 0),
                                 edge_data.get("is_bomb", 0),
                                 edge_data.get("bomb_code", ""),
                                 edge_data.get("is_cv_ok", 0),
                                 edge_data.get("threshold_used", 0),
                                 edge_data.get("min_area_used", 0),
                                 edge_data.get("min_max_diff_used", 0),
                                 edge_data.get("inspector_mode", "cv"),
                                 edge_data.get("patchcore_score", 0.0),
                                 edge_data.get("patchcore_threshold", 0.0),
                                 edge_data.get("patchcore_ok_reason", ""),
                                 edge_data.get("source_inspector", ""),
                                 edge_data.get("d_edge_px", 0.0),
                                 edge_data.get("fusion_fallback_reason", ""),
                                 edge_data.get("pc_roi_origin_x", 0),
                                 edge_data.get("pc_roi_origin_y", 0),
                                 edge_data.get("pc_roi_shift_dx", 0),
                                 edge_data.get("pc_roi_shift_dy", 0),
                                 edge_data.get("pc_roi_fallback_reason", ""),
                                 edge_data.get("decision_context", ""),
                                 edge_data.get("dust_detail_text", ""))
                            )

                nas_generation = None
                try:
                    from capi_nas_state import bump_rerun
                    conn.execute("SAVEPOINT nas_rerun")
                    try:
                        nas_generation = bump_rerun(conn, record_id)
                    except Exception:
                        conn.execute("ROLLBACK TO SAVEPOINT nas_rerun")
                        raise
                    finally:
                        conn.execute("RELEASE SAVEPOINT nas_rerun")
                except Exception:
                    logger.exception("NAS rerun tracking failed for record %s", record_id)
                    try:
                        conn.execute("UPDATE nas_metadata SET tracking_failed=1 WHERE singleton=1")
                    except Exception:
                        logger.exception("Unable to persist NAS tracking failure")
                if nas_generation is not None:
                    nas_event_ids = _record_nas_overview_events(conn, record_id, nas_generation)
                    _finish_nas_operations(conn, nas_operations, nas_event_ids)
                conn.commit()
                return nas_generation
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()

    def query_by_glass_id(self, glass_id: str) -> List[Dict]:
        """依玻璃 ID 查詢推論記錄"""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT * FROM inference_records
                   WHERE glass_id = ?
                   ORDER BY created_at DESC""",
                (glass_id,)
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def query_by_date_range(
        self, start_date: str, end_date: str, limit: int = 1000
    ) -> List[Dict]:
        """依日期範圍查詢"""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT * FROM inference_records
                   WHERE created_at >= ? AND created_at <= ?
                   ORDER BY created_at DESC
                   LIMIT ?""",
                (start_date, end_date, limit)
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def query_recent(self, limit: int = 50) -> List[Dict]:
        """查詢最近 N 筆推論記錄"""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT * FROM inference_records
                   ORDER BY created_at DESC
                   LIMIT ?""",
                (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def query_overexposed(self, limit: int = 50, offset: int = 0) -> tuple:
        """查詢過曝記錄，回傳 (records, total_count)"""
        conn = self._get_conn()
        try:
            total = conn.execute(
                "SELECT COUNT(*) FROM inference_records WHERE omit_overexposed = 1"
            ).fetchone()[0]
            rows = conn.execute(
                """SELECT * FROM inference_records
                   WHERE omit_overexposed = 1
                   ORDER BY created_at DESC
                   LIMIT ? OFFSET ?""",
                (limit, offset)
            ).fetchall()
            return [dict(r) for r in rows], total
        finally:
            conn.close()

    def query_paged(self, limit: int = 50, offset: int = 0) -> tuple:
        """分頁查詢推論記錄，回傳 (records, total_count)"""
        conn = self._get_conn()
        try:
            total = conn.execute(
                "SELECT COUNT(*) FROM inference_records"
            ).fetchone()[0]
            rows = conn.execute(
                """SELECT * FROM inference_records
                   ORDER BY created_at DESC
                   LIMIT ? OFFSET ?""",
                (limit, offset)
            ).fetchall()
            return [dict(r) for r in rows], total
        finally:
            conn.close()

    @staticmethod
    def _parse_white_frame_row(row: Dict[str, Any]) -> Dict[str, Any]:
        """將白框 JSON 結果整理成總表可直接顯示的欄位。"""
        item = dict(row)
        raw_result = item.pop("white_frame_result", "") or ""
        try:
            payload = json.loads(raw_result) if raw_result else {}
        except (json.JSONDecodeError, TypeError):
            payload = {
                "status": "UNREADABLE",
                "reason": "stored_result_invalid",
                "sides": {},
            }
        if not isinstance(payload, dict):
            payload = {
                "status": "UNREADABLE",
                "reason": "stored_result_invalid",
                "sides": {},
            }

        status = str(payload.get("status") or "UNKNOWN").upper()
        if status not in {"OK", "NG", "UNREADABLE"}:
            status = "UNKNOWN"
        sides = payload.get("sides") if isinstance(payload.get("sides"), dict) else {}
        ng_sides = []
        ng_sides_detail = []
        for side in ("top", "right", "bottom", "left"):
            side_result = sides.get(side)
            if not isinstance(side_result, dict):
                continue
            local_gaps = [gap for tile in payload.get("aoi_tiles", [])
                if tile.get("side") == side and tile.get("status") == "NG"
                for gap in tile.get("gaps", [])]
            if local_gaps:
                gaps = list(side_result.get("gaps", [])) + local_gaps
                side_result = dict(side_result, status="NG", gaps=gaps,
                    gap_count=len(gaps), largest_gap_px=max(gap.get("length_px", 0) for gap in gaps))
            if str(side_result.get("status") or "").upper() != "NG":
                continue
            label = str(side_result.get("label") or side)
            gaps = side_result.get("gaps") if isinstance(side_result.get("gaps"), list) else []
            coordinates = []
            for gap in gaps:
                if not isinstance(gap, dict):
                    continue
                center_x = gap.get("center_x")
                center_y = gap.get("center_y")
                if center_x is None or center_y is None:
                    continue
                try:
                    coordinates.append((int(center_x), int(center_y)))
                except (TypeError, ValueError):
                    continue
            ng_sides.append(side)
            ng_sides_detail.append({
                "key": side,
                "label": label,
                "gap_count": int(side_result.get("gap_count") or len(gaps) or 0),
                "largest_gap_px": int(side_result.get("largest_gap_px") or 0),
                "coordinates": coordinates,
            })

        item.update({
            "white_frame_status": status,
            "white_frame_payload": payload,
            "white_frame_ng_sides": ng_sides,
            "white_frame_ng_sides_detail": ng_sides_detail,
            "white_frame_reason": str(payload.get("reason") or ""),
        })
        return item

    def query_white_frame_paged(
        self,
        *,
        status: str = "",
        edge: str = "",
        machine_no: str = "",
        start_date: str = "",
        end_date: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Dict], int, Dict[str, int]]:
        """查詢 WHITEFRA 白框總表，回傳 (分頁資料, 總筆數, 統計)。"""
        allowed_statuses = {"OK", "NG", "UNREADABLE", "UNKNOWN"}
        status = str(status or "").strip().upper()
        if status not in allowed_statuses:
            status = ""
        edge = str(edge or "").strip().lower()
        if edge not in {"top", "right", "bottom", "left"}:
            edge = ""
        limit = max(1, min(int(limit or 50), 500))
        offset = max(0, int(offset or 0))

        conditions = [
            "COALESCE(TRIM(img.white_frame_result), '') <> ''",
        ]
        params: List[Any] = []
        if machine_no:
            conditions.append("ir.machine_no LIKE ?")
            params.append(f"%{machine_no}%")
        if start_date and _DATE_RE.match(str(start_date)):
            conditions.append("datetime(ir.request_time) >= datetime(?)")
            params.append(_factory_day_start_ts(str(start_date)))
        if end_date and _DATE_RE.match(str(end_date)):
            conditions.append("datetime(ir.request_time) < datetime(?)")
            params.append(_factory_day_end_ts(str(end_date)))

        where_clause = " AND ".join(conditions)
        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"""SELECT img.id AS image_result_id,
                           img.record_id AS record_id,
                           img.image_path AS image_path,
                           img.image_name AS image_name,
                           img.image_width AS image_width,
                           img.image_height AS image_height,
                           img.inference_time_ms AS inference_time_ms,
                           img.white_frame_result AS white_frame_result,
                           ir.glass_id AS glass_id,
                           ir.model_id AS model_id,
                           ir.machine_no AS machine_no,
                           ir.created_at AS created_at
                      FROM image_results img
                      JOIN inference_records ir ON ir.id = img.record_id
                     WHERE {where_clause}
                     ORDER BY ir.created_at DESC, img.id DESC""",
                params,
            ).fetchall()
        finally:
            conn.close()

        parsed_rows = []
        for row in rows:
            item = self._parse_white_frame_row(dict(row))
            if status and item["white_frame_status"] != status:
                continue
            if edge and edge not in item["white_frame_ng_sides"]:
                continue
            parsed_rows.append(item)

        summary = {
            "total": len(parsed_rows),
            "ok": sum(item["white_frame_status"] == "OK" for item in parsed_rows),
            "ng": sum(item["white_frame_status"] == "NG" for item in parsed_rows),
            "unreadable": sum(
                item["white_frame_status"] in {"UNREADABLE", "UNKNOWN"}
                for item in parsed_rows
            ),
        }
        return parsed_rows[offset:offset + limit], len(parsed_rows), summary

    def find_inference_record_ids_for_images(
        self, image_refs: List[Tuple[str, str]]
    ) -> List[Optional[int]]:
        """依圖片路徑、面板目錄或檔名找出對應的推論 record_id。"""
        refs = [
            (str(image_path or ""), str(image_name or ""))
            for image_path, image_name in image_refs
        ]
        if not refs:
            return []

        image_paths = sorted({image_path for image_path, _ in refs if image_path})
        image_names = sorted({image_name for _, image_name in refs if image_name})
        image_dirs = sorted(
            {
                str(Path(image_path).parent)
                for image_path, _ in refs
                if image_path
            }
        )
        conditions = []
        params: List[str] = []
        if image_paths:
            placeholders = ", ".join("?" for _ in image_paths)
            conditions.append(f"img.image_path IN ({placeholders})")
            params.extend(image_paths)
        if image_names:
            placeholders = ", ".join("?" for _ in image_names)
            conditions.append(f"img.image_name IN ({placeholders})")
            params.extend(image_names)
        if image_dirs:
            placeholders = ", ".join("?" for _ in image_dirs)
            conditions.append(f"rec.image_dir IN ({placeholders})")
            params.extend(image_dirs)
        if not conditions:
            return [None] * len(refs)

        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"""
                SELECT img.image_path, img.image_name, img.record_id, rec.image_dir
                FROM image_results img
                JOIN inference_records rec ON rec.id = img.record_id
                WHERE {' OR '.join(conditions)}
                ORDER BY rec.id DESC, img.id DESC
                """,
                tuple(params),
            ).fetchall()
        finally:
            conn.close()

        path_ids: Dict[str, int] = {}
        directory_ids: Dict[str, int] = {}
        name_ids: Dict[str, set] = {}
        for row in rows:
            record_id = int(row["record_id"])
            image_path = str(row["image_path"] or "")
            image_name = str(row["image_name"] or "")
            if image_path and image_path not in path_ids:
                path_ids[image_path] = record_id
                image_dir = str(Path(image_path).parent)
                if image_dir not in directory_ids:
                    directory_ids[image_dir] = record_id
            record_image_dir = str(row["image_dir"] or "")
            if record_image_dir and record_image_dir not in directory_ids:
                directory_ids[record_image_dir] = record_id
            if image_name:
                name_ids.setdefault(image_name, set()).add(record_id)

        matched: List[Optional[int]] = []
        for image_path, image_name in refs:
            if image_path in path_ids:
                matched.append(path_ids[image_path])
                continue
            image_dir = str(Path(image_path).parent) if image_path else ""
            if image_dir in directory_ids:
                matched.append(directory_ids[image_dir])
                continue
            candidates = name_ids.get(image_name, set())
            matched.append(next(iter(candidates)) if len(candidates) == 1 else None)
        return matched

    @staticmethod
    def _decode_side_white_row(row) -> Dict:
        result = dict(row)
        result["payload"] = json.loads(result["payload"])
        return result

    def save_side_white_result(self, record_id: int, payload: Dict, *, heatmap_dir: str = "", nas_generation: Optional[int] = None, nas_operations: Optional[List[Dict]] = None) -> int:
        """Store side evidence and its log summary without changing formal judgments."""
        with self._lock:
            conn = self._get_conn()
            try:
                cursor = conn.execute(
                    """INSERT INTO side_white_results(record_id, status, candidate_count, payload)
                       VALUES (?, ?, ?, ?)""",
                    (record_id, payload["status"], len(payload.get("candidates", [])),
                     json.dumps(payload, ensure_ascii=False)),
                )
                if heatmap_dir:
                    conn.execute("UPDATE inference_records SET heatmap_dir=? WHERE id=? AND heatmap_dir=''",
                                 (heatmap_dir, record_id))
                # Side inspection runs after the formal stdout capture closes.
                # Save its diagnostics with the result, for both live and rerun paths.
                summary = {key: payload[key] for key in (
                    "algorithm", "status", "side_image", "front_image", "rotation_applied",
                    "reason", "diagnostics", "mapping", "processing_ms", "inference_decision") if key in payload}
                localization = payload.get("localization") or {}
                if localization:
                    summary["localization"] = {key: localization[key] for key in ("method", "edges")
                                               if key in localization}
                note = "[SIDE_WHITE_RESULT] " + json.dumps(summary, ensure_ascii=False)
                decision = payload.get("inference_decision")
                if decision:
                    note += (f"\n[SIDE_WHITE_INFERENCE] 原始 AI={decision['original_judgment']}，"
                             f"最終判定 {decision['final_judgment']}；{decision['reason']}")
                conn.execute("""UPDATE inference_records
                                SET inference_log = CASE WHEN COALESCE(inference_log, '') = '' THEN ?
                                    ELSE inference_log || char(10) || ? END WHERE id = ?""",
                             (note, note, record_id))
                nas_event_id = None
                if payload.get("artifacts"):
                    nas_event_id = _record_nas_child_event(conn, record_id, nas_generation, "side", cursor.lastrowid)
                _finish_nas_operations(conn, nas_operations, [nas_event_id] if nas_event_id else [])
                conn.commit()
                return cursor.lastrowid
            finally:
                conn.close()

    def get_side_white_result(self, result_id: int) -> Optional[Dict]:
        conn = self._get_conn()
        try:
            row = conn.execute("SELECT * FROM side_white_results WHERE id = ?", (result_id,)).fetchone()
            return self._decode_side_white_row(row) if row else None
        finally:
            conn.close()

    def get_side_white_diagnostics(self, result_id: int) -> Optional[Dict]:
        """Load the selected snapshot and its parent log only when copying diagnostics."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT s.*, r.glass_id, r.model_id, r.machine_no, r.app_version, "
                "r.machine_judgment, r.ai_judgment, r.image_dir, r.request_time, r.response_time, "
                "r.created_at AS inference_created_at, r.inference_log, r.aoi_machine_coords, r.ng_details "
                "FROM side_white_results s JOIN inference_records r ON r.id = s.record_id WHERE s.id = ?",
                (result_id,)).fetchone()
            return self._decode_side_white_row(row) if row else None
        finally:
            conn.close()

    def list_side_white_results(self, *, status="", glass_id="", machine_no="",
                                limit=50, offset=0) -> Dict:
        conditions, params = [], []
        for column, value in (("s.status", status),
                              ("r.machine_no", machine_no)):
            if value:
                conditions.append(column + " = ?")
                params.append(value)
        if glass_id:
            conditions.append("r.glass_id LIKE ?")
            params.append("%" + glass_id + "%")
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        join = " FROM side_white_results s JOIN inference_records r ON r.id = s.record_id"
        conn = self._get_conn()
        try:
            total = conn.execute("SELECT COUNT(*)" + join + where, params).fetchone()[0]
            rows = conn.execute(
                "SELECT s.*, r.glass_id, r.model_id, r.machine_no, r.ai_judgment, r.request_time, "
                "r.aoi_machine_coords, r.ng_details, r.resolution_x, r.resolution_y"
                + join + where + " ORDER BY s.id DESC LIMIT ? OFFSET ?",
                params + [max(1, min(int(limit), 100)), max(0, int(offset))],
            ).fetchall()
            return {"rows": [self._decode_side_white_row(row) for row in rows], "total": total}
        finally:
            conn.close()

    def get_side_statistics(self, *, start_date, end_date, group="with_csjbl", machine_no="",
                            model_id="", glass_id="", status="", review="", limit=10, offset=0,
                            include_rows=True, conversion="", tolerance=50, shift="current",
                            now: Optional[datetime] = None) -> Dict:
        """Compare AOI CSJBL records, including observations not yet run.

        Summary counts cover only AOI CSJBL within the date/machine/model/glass
        scope. Status and review filter only the detail rows and their total.
        Conversion estimates stream saved evidence in bounded batches across the
        whole scope; pagination and detail filters never change the rate denominator.
        Default to the dashboard's current shift, using created_at and all inputs
        (including ERR). Explicit day/night dates refer to the shift's starting day.
        """
        from capi_side_report import (REVIEW_DECISIONS, CONVERSION_FILTERS, has_csjbl, compare_side_record,
                                      record_conversion, matches_conversion_filter, conversion_rate_projection)
        if group != "with_csjbl":
            raise ValueError("側拍統計僅提供 AOI 有 CSJBL 的資料")
        if conversion and conversion not in CONVERSION_FILTERS:
            raise ValueError("未知的轉 OK 分類")
        compare_side_record({}, tolerance)  # Validate even an empty scope.
        # status / review accept a comma-separated list so merged summary
        # categories (e.g. 判定正確 = confirmed + correct_clear) can be filtered.
        statuses = [value for value in str(status or "").split(",") if value]
        reviews = [value for value in str(review or "").split(",") if value]
        if any(value not in {"CANDIDATES", "FILTERED", "NO_CANDIDATES", "NO_IMAGE", "ERROR", "NOT_RUN"}
               for value in statuses):
            raise ValueError("未知的側拍狀態")
        if any(value not in REVIEW_DECISIONS for value in reviews):
            raise ValueError("未知的驗證結果")
        if shift == "current":
            shift_name, shift_start, shift_end = self._get_shift_window(now or datetime.now())
            last_shift_start = shift_start
        else:
            start, end = datetime.strptime(start_date, "%Y-%m-%d"), datetime.strptime(end_date, "%Y-%m-%d")
            if start > end:
                raise ValueError("開始日期不可晚於結束日期")
            shift_name, shift_start, _ = self._get_shift_window_for_date(start_date, shift)
            _, last_shift_start, shift_end = self._get_shift_window_for_date(end_date, shift)
        time_scope = {
            "mode": shift, "shift": "day" if shift_name == "白班" else "night", "shift_name": shift_name,
            "start_date": shift_start.strftime("%Y-%m-%d"),
            "end_date": last_shift_start.strftime("%Y-%m-%d"),
            "start": shift_start.strftime("%Y-%m-%d %H:%M:%S"),
            "end": shift_end.strftime("%Y-%m-%d %H:%M:%S"),
            "time_range": f"{shift_start:%Y-%m-%d %H:%M} ~ {shift_end:%Y-%m-%d %H:%M}",
        }
        conditions = ["datetime(r.created_at) >= datetime(?)", "datetime(r.created_at) < datetime(?)"]
        params = [time_scope["start"], time_scope["end"]]
        if shift_start.date() != last_shift_start.date():
            # A date range selects this shift on each day, excluding intervening
            # opposite shifts (night shifts belong to their starting date).
            operator = "AND" if shift == "day" else "OR"
            conditions.append(f"(time(r.created_at) >= ? {operator} time(r.created_at) < ?)")
            params.extend([shift_start.strftime("%H:%M:%S"), shift_end.strftime("%H:%M:%S")])
            time_scope["time_range"] += f"（僅{shift_name}）"
        for column, value in (("r.machine_no", machine_no), ("r.model_id", model_id)):
            if value:
                conditions.append(column + " = ?")
                params.append(value)
        if glass_id:
            conditions.append("r.glass_id LIKE ? ESCAPE '\\'")
            params.append("%" + glass_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
        scope_where = " WHERE " + " AND ".join(conditions)
        conditions.append("side_has_csjbl(r.aoi_machine_coords, r.ng_details) = 1")
        summary_where = " WHERE " + " AND ".join(conditions)
        summary_params = list(params)
        join = " FROM inference_records r LEFT JOIN side_white_results s ON s.record_id = r.id"
        conn = self._get_conn()
        conn.create_function("side_has_csjbl", 2, has_csjbl, deterministic=True)
        try:
            conn.execute("BEGIN")
            summary = {key: {"total": 0, "candidates": 0, "clear": 0, "unavailable": 0,
                             **{decision: 0 for decision in REVIEW_DECISIONS}}
                       for key in ("with_csjbl",)}
            counts = conn.execute(
                "SELECT side_has_csjbl(r.aoi_machine_coords, r.ng_details) AS has_csjbl, "
                "COALESCE(s.status, 'NOT_RUN') AS status, "
                "COALESCE(s.review_decision, 'unreviewed') AS decision, COUNT(*) AS count"
                + join + summary_where + " GROUP BY has_csjbl, COALESCE(s.status, 'NOT_RUN'), "
                "COALESCE(s.review_decision, 'unreviewed')", summary_params).fetchall()
            for row in counts:
                row_group = "with_csjbl" if row["has_csjbl"] else "without_csjbl"
                stats = summary[row_group]
                count = row["count"]
                stats["total"] += count
                stats["candidates" if row["status"] == "CANDIDATES" else
                      "clear" if row["status"] in {"NO_CANDIDATES", "FILTERED"} else "unavailable"] += count
                stats[row["decision"] if row["decision"] in REVIEW_DECISIONS else "unreviewed"] += count
            for stats in summary.values():
                verified = sum(stats[k] for k in ("confirmed", "correct_clear", "false_positive", "missed"))
                stats["verified"] = verified
                stats["accuracy"] = round(100 * (stats["confirmed"] + stats["correct_clear"]) / verified, 1) if verified else None
            scope_counts = dict(conn.execute(
                "SELECT COUNT(*) AS total, "
                "COALESCE(SUM(CASE WHEN r.ai_judgment IN ('OK', 'OK-i', 'OK-s') THEN 1 ELSE 0 END),0) AS ok, "
                "COALESCE(SUM(CASE WHEN r.ai_judgment = 'OK-s' THEN 1 ELSE 0 END),0) AS ok_s, "
                "COALESCE(SUM(CASE WHEN r.ai_judgment LIKE 'NG%' THEN 1 ELSE 0 END),0) AS ng, "
                "COALESCE(SUM(CASE WHEN r.ai_judgment LIKE 'ERR%' THEN 1 ELSE 0 END),0) AS err "
                "FROM inference_records r" + scope_where, summary_params).fetchone())
            scope_counts["other"] = scope_counts["total"] - scope_counts["ok"] - scope_counts["ng"]
            csjbl_counts = {key: 0 for key in ("total", "ok", "ok_s", "ng", "err", "other")}
            conversions = {"mark": {"points": 0, "records": 0}, "omit": {"points": 0, "records": 0},
                           "tape": {"points": 0, "records": 0},
                           "clear": {"points": 0, "records": 0}, "converted_records": 0,
                           "both_records": 0, "mixed_records": 0, "any_records": 0, "eligible_records": 0,
                           "blocked_records": 0, "already_ok_records": 0,
                           "eligible": {"mark": 0, "omit": 0, "tape": 0, "clear": 0, "mixed": 0}}
            cursor = conn.execute(
                "SELECT s.*, r.id AS inference_record_id, r.glass_id, r.model_id, r.machine_no, r.request_time, "
                "r.created_at AS inference_created_at, r.ai_judgment, r.aoi_machine_coords, r.ng_details, r.resolution_x, r.resolution_y"
                + join + summary_where + " ORDER BY r.id DESC", summary_params)
            decoded, total = [], 0
            limit, offset = max(1, min(int(limit), 20)), max(0, int(offset))
            while batch := cursor.fetchmany(64):
                items = []
                for row in batch:
                    item = dict(row)
                    item["record_id"] = item.pop("inference_record_id")
                    try:
                        payload = json.loads(item["payload"]) if item["payload"] else {}
                    except (ValueError, TypeError):
                        payload = {}
                    item["payload"] = payload if isinstance(payload, dict) else {}
                    item["status"] = item["status"] or "NOT_RUN"
                    item["review_decision"] = item["review_decision"] or "unreviewed"
                    items.append(item)
                self._attach_side_inference_marks(conn, items)
                for item in items:
                    comparison = compare_side_record(item, tolerance)
                    converted = record_conversion(item, comparison)
                    item.update(comparison=comparison, conversion=converted)
                    csjbl_counts["total"] += 1
                    judgment = str(item.get("ai_judgment") or "")
                    csjbl_counts["ok" if judgment in {"OK", "OK-i", "OK-s"} else
                                 "ng" if judgment.startswith("NG") else "other"] += 1
                    csjbl_counts["err"] += judgment.startswith("ERR")
                    csjbl_counts["ok_s"] += judgment == "OK-s"
                    conversions["converted_records"] += judgment == "OK-s"
                    for kind in ("mark", "omit", "tape", "clear"):
                        count = converted[kind + "_points"]
                        conversions[kind]["points"] += count
                        conversions[kind]["records"] += bool(count)
                    conversions["both_records"] += bool(converted["mark_points"] and converted["omit_points"])
                    conversions["mixed_records"] += converted["category"] == "mixed"
                    conversions["any_records"] += converted["category"] != "none"
                    conversions["blocked_records"] += converted["state"] == "blocked"
                    conversions["already_ok_records"] += converted["state"] == "already_ok"
                    if converted["eligible"]:
                        conversions["eligible_records"] += 1
                        conversions["eligible"][converted["category"]] += 1
                    if ((not statuses or item["status"] in statuses)
                            and (not reviews or item["review_decision"] in reviews)
                            and matches_conversion_filter(converted, conversion)):
                        if include_rows and offset <= total < offset + limit:
                            decoded.append(item)
                        total += 1
            conversions["scope"] = conversion_rate_projection(scope_counts, conversions["eligible"])
            conversions["csjbl"] = conversion_rate_projection(csjbl_counts, conversions["eligible"])
            return {"rows": decoded, "summary": summary, "conversion_summary": conversions, "total": total,
                    "time_scope": time_scope}
        finally:
            conn.close()

    @staticmethod
    def _attach_side_inference_marks(conn, rows):
        """Batch-load locator bboxes for old observations without a MARK snapshot."""
        from capi_side_report import inference_mark_evidence
        pending = [row for row in rows if row.get("id") and
                   "inference_marks" not in row["payload"].get("evidence_context", {})]
        if not pending:
            return
        images = conn.execute(
            "SELECT record_id, mark_bbox, mark_source_image FROM image_results WHERE record_id IN ("
            + ",".join("?" * len(pending)) + ") AND mark_bbox != ''",
            [row["record_id"] for row in pending],
        ).fetchall()
        grouped = {}
        for image in images:
            grouped.setdefault(image["record_id"], []).append(dict(image))
        for row in pending:
            row["inference_marks"] = inference_mark_evidence(grouped.get(row["record_id"], []))

    def get_side_statistics_record(self, result_id: int) -> Optional[Dict]:
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT s.*, r.aoi_machine_coords, r.ng_details, r.resolution_x, r.resolution_y, r.image_dir "
                "FROM side_white_results s JOIN inference_records r ON r.id = s.record_id WHERE s.id = ?",
                (result_id,)).fetchone()
            if not row:
                return None
            result = self._decode_side_white_row(row)
            self._attach_side_inference_marks(conn, [result])
            return result
        finally:
            conn.close()

    def save_side_statistics_review(self, result_id, decision, note, reviewer, expected_reviewed_at):
        """An observation annotation only. A rerun creates a new result ID."""
        from capi_side_report import REVIEW_DECISIONS
        if not isinstance(decision, str) or decision not in REVIEW_DECISIONS:
            raise ValueError("請選擇有效的驗證結果")
        if not isinstance(note, str) or len(note) > 2000:
            raise ValueError("備註上限為 2000 字")
        if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 80:
            raise ValueError("請填寫驗證人（最多 80 字）")
        if not isinstance(expected_reviewed_at, str):
            raise ValueError("缺少原始驗證版本，請重新查詢")
        with self._lock:
            conn = self._get_conn()
            try:
                timestamp = datetime.now().isoformat(sep=" ", timespec="microseconds")
                cursor = conn.execute(
                    "UPDATE side_white_results SET review_decision=?, review_note=?, reviewed_by=?, reviewed_at=? "
                    "WHERE id=? AND reviewed_at=?",
                    (decision, note.strip(), reviewer.strip(), timestamp, result_id, expected_reviewed_at))
                if not cursor.rowcount:
                    if conn.execute("SELECT 1 FROM side_white_results WHERE id=?", (result_id,)).fetchone():
                        raise RuntimeError("此筆已由其他人更新，請重新查詢後再儲存")
                    raise LookupError("側拍結果不存在或已重新推論，請重新查詢")
                conn.commit()
                return {"review_decision": decision, "review_note": note.strip(),
                        "reviewed_by": reviewer.strip(), "reviewed_at": timestamp}
            finally:
                conn.close()

    def get_record_detail(self, record_id: int, *, nas_tracking: bool = False) -> Optional[Dict]:
        """取得完整推論記錄 (含圖片和 tile 結果)"""
        conn = self._get_conn()
        try:
            if nas_tracking:
                conn.execute("BEGIN")
            record = conn.execute(
                "SELECT * FROM inference_records WHERE id = ?",
                (record_id,)
            ).fetchone()
            if not record:
                return None

            result = dict(record)
            if nas_tracking:
                try:
                    from capi_nas_state import generation
                    result["_nas_generation"] = generation(conn, record_id)
                except Exception:
                    logger.exception("Unable to read NAS generation for record %s", record_id)
                    result["_nas_generation"] = None
            side_white = conn.execute(
                "SELECT * FROM side_white_results WHERE record_id = ?", (record_id,)
            ).fetchone()
            result["side_white_result"] = self._decode_side_white_row(side_white) if side_white else None
            latest_within_spec_log = conn.execute(
                """SELECT id FROM within_spec_review_log
                   WHERE inference_record_id = ?
                   ORDER BY id DESC LIMIT 1""",
                (record_id,)
            ).fetchone()
            result["within_spec_log_id"] = latest_within_spec_log["id"] if latest_within_spec_log else None

            # 取得圖片結果
            images = conn.execute(
                """SELECT * FROM image_results
                   WHERE record_id = ?
                   ORDER BY id""",
                (record_id,)
            ).fetchall()
            result["images"] = []
            for img in images:
                img_dict = dict(img)
                # SQL NULL predates geometry capture. JSON null means inference had no polygon.
                stored_polygon = img_dict.pop("panel_polygon", None)
                if stored_polygon is not None:
                    try:
                        img_dict["panel_polygon"] = json.loads(stored_polygon)
                    except (TypeError, ValueError):
                        img_dict["panel_polygon"] = None
                raw_white_frame = img_dict.get("white_frame_result") or ""
                if raw_white_frame:
                    try:
                        img_dict["white_frame_result"] = json.loads(raw_white_frame)
                    except (json.JSONDecodeError, TypeError):
                        img_dict["white_frame_result"] = {
                            "status": "UNREADABLE",
                            "reason": "stored_result_invalid",
                            "sides": {},
                        }
                else:
                    img_dict["white_frame_result"] = None
                # 取得 tile 結果 (NG優先、然後依分數降冪)
                tiles = conn.execute(
                    """SELECT t.*,
                              (SELECT s.id
                                 FROM ng_validation_samples s
                                WHERE s.tile_result_id = t.id
                                  AND s.status = 'confirmed'
                                ORDER BY s.id DESC
                                LIMIT 1) AS ng_validation_sample_id
                              ,(SELECT s.sample_source
                                  FROM ng_validation_samples s
                                 WHERE s.tile_result_id = t.id
                                   AND s.status = 'confirmed'
                                 ORDER BY s.id DESC
                                 LIMIT 1) AS ng_validation_sample_source
                              ,(SELECT p.id
                                  FROM over_retrain_pool p
                                 WHERE p.tile_result_id = t.id
                                 LIMIT 1) AS retrain_pool_id
                              ,(SELECT p.added_to_job_id
                                  FROM over_retrain_pool p
                                 WHERE p.tile_result_id = t.id
                                 LIMIT 1) AS retrain_pool_job_id,
                                (SELECT s.sample_id FROM scratch_sample_classifications s
                                   WHERE s.tile_result_id = t.id) AS scratch_sample_id
                         FROM tile_results t
                       WHERE t.image_result_id = ?
                       ORDER BY 
                           CASE 
                               WHEN is_dust = 0 AND is_bomb = 0 THEN 1
                               WHEN is_bomb = 1 THEN 2
                               WHEN is_dust = 1 THEN 3
                               ELSE 4
                           END ASC,
                           score DESC,
                           tile_id ASC""",
                    (img_dict["id"],)
                ).fetchall()
                img_dict["tiles"] = [dict(t) for t in tiles]

                # 取得 CV 邊緣缺陷結果
                edge_defects = conn.execute(
                    """SELECT * FROM edge_defect_results
                       WHERE image_result_id = ?
                       ORDER BY is_dust ASC, max_diff DESC, patchcore_score DESC""",
                    (img_dict["id"],)
                ).fetchall()
                img_dict["edge_defects"] = [dict(e) for e in edge_defects]

                result["images"].append(img_dict)

            decorate_edge_ng_evidence(result)
            return result
        finally:
            if nas_tracking and conn.in_transaction:
                conn.rollback()
            conn.close()

    def get_statistics(self, days: int = 7) -> Dict:
        """取得統計摘要"""
        conn = self._get_conn()
        try:
            stats = {}

            # 總記錄數
            row = conn.execute("SELECT COUNT(*) as cnt FROM inference_records").fetchone()
            stats["total_records"] = row["cnt"]

            # 最近 N 天統計
            row = conn.execute(
                """SELECT
                     COUNT(*) as total,
                     SUM(CASE WHEN ai_judgment IN ('OK', 'OK-i', 'OK-s') THEN 1 ELSE 0 END) as ok_count,
                     SUM(CASE WHEN ai_judgment = 'NG' OR ai_judgment LIKE 'NG%' THEN 1 ELSE 0 END) as ng_count,
                     SUM(CASE WHEN ai_judgment LIKE 'ERR%' THEN 1 ELSE 0 END) as err_count,
                     AVG(processing_seconds) as avg_time,
                     MAX(processing_seconds) as max_time,
                     MIN(processing_seconds) as min_time
                   FROM inference_records
                   WHERE created_at >= datetime('now', 'localtime', ?)""",
                (f"-{days} days",)
            ).fetchone()
            stats["recent"] = dict(row) if row else {}

            # 按機台統計
            rows = conn.execute(
                """SELECT machine_no,
                     COUNT(*) as total,
                     SUM(CASE WHEN ai_judgment IN ('OK', 'OK-i', 'OK-s') THEN 1 ELSE 0 END) as ok_count,
                     SUM(CASE WHEN ai_judgment = 'NG' OR ai_judgment LIKE 'NG%' THEN 1 ELSE 0 END) as ng_count
                   FROM inference_records
                   WHERE created_at >= datetime('now', 'localtime', ?)
                   GROUP BY machine_no
                   ORDER BY total DESC""",
                (f"-{days} days",)
            ).fetchall()
            stats["by_machine"] = [dict(r) for r in rows]

            return stats
        finally:
            conn.close()

    @staticmethod
    def _get_shift_window(now: datetime) -> Tuple[str, datetime, datetime]:
        minutes = now.hour * 60 + now.minute
        day_start = 7 * 60 + 30
        night_start = 19 * 60 + 30
        if day_start <= minutes < night_start:
            # 白班：當日 07:30 ~ 19:30
            shift_name = "白班"
            shift_start = now.replace(hour=7, minute=30, second=0, microsecond=0)
            shift_end = now.replace(hour=19, minute=30, second=0, microsecond=0)
        elif minutes >= night_start:
            # 夜班：當日 19:30 ~ 隔日 07:30
            shift_name = "夜班"
            shift_start = now.replace(hour=19, minute=30, second=0, microsecond=0)
            shift_end = (now + timedelta(days=1)).replace(hour=7, minute=30, second=0, microsecond=0)
        else:
            # 夜班：前日 19:30 ~ 當日 07:30
            shift_name = "夜班"
            shift_start = (now - timedelta(days=1)).replace(hour=19, minute=30, second=0, microsecond=0)
            shift_end = now.replace(hour=7, minute=30, second=0, microsecond=0)
        return shift_name, shift_start, shift_end

    @staticmethod
    def _get_shift_window_for_date(report_date: str, shift: str) -> Tuple[str, datetime, datetime]:
        """指定日期＋班別的統計區間（歷史班報用；夜班跨日、歸屬起班日）。"""
        try:
            day = datetime.strptime(str(report_date), "%Y-%m-%d")
        except (TypeError, ValueError):
            raise ValueError(
                f"無效的日期格式：{report_date!r}（預期 YYYY-MM-DD）"
            )
        if shift == "day":
            shift_name = "白班"
            shift_start = day.replace(hour=7, minute=30)
            shift_end = day.replace(hour=19, minute=30)
        elif shift == "night":
            shift_name = "夜班"
            shift_start = day.replace(hour=19, minute=30)
            shift_end = (day + timedelta(days=1)).replace(hour=7, minute=30)
        else:
            raise ValueError(f"無效的班別：{shift!r}（預期 day 或 night）")
        return shift_name, shift_start, shift_end

    def get_shift_statistics_for(self, report_date: str, shift: str) -> Dict:
        """取得指定日期＋班別的統計（歷史班報 API 用）。"""
        shift_name, shift_start, shift_end = self._get_shift_window_for_date(
            report_date, shift
        )
        result = self._query_shift_statistics(shift_name, shift_start, shift_end)
        result["date"] = shift_start.strftime("%Y-%m-%d")
        result["shift"] = shift
        result["start"] = shift_start.strftime("%Y-%m-%d %H:%M:%S")
        result["end"] = shift_end.strftime("%Y-%m-%d %H:%M:%S")
        return result

    _SHIFT_SERIES_MAX_SPAN_DAYS = 62

    def get_shift_series_start(self) -> Optional[Dict[str, str]]:
        """最早可供趨勢比較的班別。排除上線前及 OK / NG 保留期不一致的區間。"""
        from capi_retention import RETENTION_PARAM, resolve_retention_policy

        conn = self._get_conn()
        try:
            first = conn.execute(
                "SELECT datetime(MIN(created_at), '-450 minutes') FROM inference_records"
            ).fetchone()[0]
        finally:
            conn.close()
        if not first:
            return None

        start = datetime.strptime(first, "%Y-%m-%d %H:%M:%S")
        saved = self.get_config_param(RETENTION_PARAM)
        policy = resolve_retention_policy({}, saved["decoded_value"] if saved else None)
        if policy["enabled"]:
            days = min(policy["ok_retain_days"], policy["ng_retain_days"])
            # 清理以午夜為界，跨過清理邊界的晚班不可當成完整的一班。
            cutoff = datetime.now().date() - timedelta(days=days)
            if start.date() < cutoff:
                return {"date": cutoff.isoformat(), "shift": "day"}
        return {"date": start.date().isoformat(), "shift": "day" if start.hour < 12 else "night"}

    def get_shift_series(self, from_date: str, to_date: str) -> List[Dict]:
        """區間內每日白班/晚班的統計序列（歷史趨勢用）。

        只回傳已完結的班別（統計區間 end <= now）；無紀錄的班別補零。
        分桶規則：created_at 往前平移 7.5 小時後，日期即起班日、
        12:00 前為白班、之後為晚班。
        """
        try:
            start_day = datetime.strptime(str(from_date), "%Y-%m-%d")
            end_day = datetime.strptime(str(to_date), "%Y-%m-%d")
        except (TypeError, ValueError):
            raise ValueError(
                f"無效的日期格式：{from_date!r} ~ {to_date!r}（預期 YYYY-MM-DD）"
            )
        if end_day < start_day:
            raise ValueError("起始日期不可晚於結束日期")
        if (end_day - start_day).days + 1 > self._SHIFT_SERIES_MAX_SPAN_DAYS:
            raise ValueError(
                f"區間跨度不可超過 {self._SHIFT_SERIES_MAX_SPAN_DAYS} 天"
            )

        range_start = start_day.replace(hour=7, minute=30)
        range_end = (end_day + timedelta(days=1)).replace(hour=7, minute=30)

        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT
                     date(created_at, '-450 minutes') AS shift_date,
                     CASE WHEN time(created_at, '-450 minutes') < '12:00:00'
                          THEN 'day' ELSE 'night' END AS shift,
                     COUNT(*) as total,
                     SUM(CASE WHEN ai_judgment IN ('OK', 'OK-i', 'OK-s') THEN 1 ELSE 0 END) as ok_count,
                     SUM(CASE WHEN ai_judgment = 'OK-s' THEN 1 ELSE 0 END) as ok_s_count,
                     SUM(CASE WHEN ai_judgment = 'NG' OR ai_judgment LIKE 'NG%' THEN 1 ELSE 0 END) as ng_count,
                     SUM(CASE WHEN machine_judgment != '' AND machine_judgment != 'OK' THEN 1 ELSE 0 END) as aoi_ng_count,
                     SUM(CASE WHEN ai_judgment LIKE 'ERR%' THEN 1 ELSE 0 END) as err_count
                   FROM inference_records
                   WHERE created_at >= ? AND created_at < ?
                     AND datetime(created_at) >= datetime(?) AND datetime(created_at) < datetime(?)
                   GROUP BY shift_date, shift""",
                (
                    # 先用 idx_records_created_at 限定日期，再精確過濾 07:30 的班界。
                    range_start.date().isoformat(),
                    (range_end.date() + timedelta(days=1)).isoformat(),
                    range_start.strftime("%Y-%m-%d %H:%M:%S"),
                    range_end.strftime("%Y-%m-%d %H:%M:%S"),
                ),
            ).fetchall()
        finally:
            conn.close()

        counts = {(row["shift_date"], row["shift"]): row for row in rows}
        now = datetime.now()
        series: List[Dict] = []
        day = start_day
        while day <= end_day:
            date_str = day.strftime("%Y-%m-%d")
            for shift in ("day", "night"):
                shift_name, shift_start, shift_end = self._get_shift_window_for_date(
                    date_str, shift
                )
                if shift_end > now:
                    continue  # 未完結的班別不回傳
                row = counts.get((date_str, shift))
                series.append(
                    {
                        "date": date_str,
                        "shift": shift,
                        "shift_name": shift_name,
                        "start": shift_start.strftime("%Y-%m-%d %H:%M:%S"),
                        "end": shift_end.strftime("%Y-%m-%d %H:%M:%S"),
                        "total": int(row["total"]) if row else 0,
                        "ok_count": int(row["ok_count"] or 0) if row else 0,
                        "ok_s_count": int(row["ok_s_count"] or 0) if row else 0,
                        "ng_count": int(row["ng_count"] or 0) if row else 0,
                        "aoi_ng_count": int(row["aoi_ng_count"] or 0) if row else 0,
                        "err_count": int(row["err_count"] or 0) if row else 0,
                    }
                )
            day += timedelta(days=1)
        return series

    def get_shift_statistics(self, now: Optional[datetime] = None) -> Dict:
        """取得當班統計（白班 07:30~19:30 / 夜班 19:30~07:30）"""
        shift_name, shift_start, shift_end = self._get_shift_window(now or datetime.now())
        return self._query_shift_statistics(shift_name, shift_start, shift_end)

    def _query_shift_statistics(
        self, shift_name: str, shift_start: datetime, shift_end: datetime
    ) -> Dict:
        start_str = shift_start.strftime("%Y-%m-%d %H:%M:%S")
        end_str = shift_end.strftime("%Y-%m-%d %H:%M:%S")
        time_range_label = f"{shift_start.strftime('%m/%d %H:%M')} ~ {shift_end.strftime('%m/%d %H:%M')}"

        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT
                     COUNT(*) as total,
                     SUM(CASE WHEN ai_judgment IN ('OK', 'OK-i', 'OK-s') THEN 1 ELSE 0 END) as ok_count,
                     COALESCE(SUM(CASE WHEN ai_judgment = 'OK-s' THEN 1 ELSE 0 END), 0) as ok_s_count,
                     SUM(CASE WHEN ai_judgment = 'NG' OR ai_judgment LIKE 'NG%' THEN 1 ELSE 0 END) as ng_count,
                     SUM(CASE WHEN machine_judgment != '' AND machine_judgment != 'OK' THEN 1 ELSE 0 END) as aoi_ng_count,
                     SUM(CASE WHEN ai_judgment LIKE 'ERR%' THEN 1 ELSE 0 END) as err_count,
                     AVG(processing_seconds) as avg_time,
                     SUM(omit_overexposed) as overexposed_count
                   FROM inference_records
                   WHERE datetime(created_at) >= datetime(?) AND datetime(created_at) < datetime(?)""",
                (start_str, end_str)
            ).fetchone()

            result = dict(row) if row else {}
            result["shift_name"] = shift_name
            result["time_range"] = time_range_label
            return result
        finally:
            conn.close()

    def start_ai_explanation_call(self, station: str, record_id: int, mode: str, request_json: str,
                                  feedback_token_hash: Optional[str] = None) -> int:
        started_at = datetime.now().astimezone().isoformat(sep=" ", timespec="seconds")
        with closing(self._get_conn(timeout=2)) as conn, conn:
            row = conn.execute(
                """INSERT INTO ai_explanation_calls (started_at, station, record_id, mode, request_json)
                   VALUES (?, ?, ?, ?, ?)""", (started_at, station, record_id, mode, request_json),
            )
            call_id = row.lastrowid
            if feedback_token_hash is not None:
                conn.execute(
                    "INSERT INTO ai_explanation_feedback (call_id, token_hash) VALUES (?, ?)",
                    (call_id, feedback_token_hash),
                )
            return call_id

    def finish_ai_explanation_call(self, call_id: int, http_status: int, response: dict):
        with closing(self._get_conn(timeout=2)) as conn, conn:
            conn.execute(
                """UPDATE ai_explanation_calls SET http_status = ?, service_status = ?, response_json = ?
                   WHERE id = ? AND http_status IS NULL""",
                (http_status, response.get("metrics", {}).get("status"),
                 json.dumps(response, ensure_ascii=False, separators=(",", ":")), call_id),
            )

    def save_ai_explanation_feedback(self, call_id: int, token_hash: str, rating: str,
                                     reasons: list, comment: str) -> bool:
        reasons_json = json.dumps(sorted(set(reasons)), ensure_ascii=False)
        with closing(self._get_conn(timeout=2)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            previous = conn.execute(
                """SELECT f.rating, f.reasons_json, f.comment
                   FROM ai_explanation_feedback f JOIN ai_explanation_calls c ON c.id = f.call_id
                   WHERE f.call_id = ? AND f.token_hash = ? AND c.http_status = 200
                         AND c.response_json IS NOT NULL""",
                (call_id, token_hash),
            ).fetchone()
            if previous is None:
                return False
            if tuple(previous) != (rating, reasons_json, comment):
                updated_at = datetime.now().astimezone().isoformat(sep=" ", timespec="microseconds")
                conn.execute(
                    """UPDATE ai_explanation_feedback SET rating = ?, reasons_json = ?, comment = ?,
                           feedback_at = ?, reviewed_at = NULL WHERE call_id = ?""",
                    (rating, reasons_json, comment, updated_at, call_id),
                )
            return True

    def mark_ai_explanation_feedback_reviewed(self, call_id: int, expected_feedback_at: Optional[str] = None) -> bool:
        sql = """UPDATE ai_explanation_feedback SET reviewed_at = COALESCE(reviewed_at, ?)
                 WHERE call_id = ? AND rating IS NOT NULL"""
        params = [datetime.now().astimezone().isoformat(sep=" ", timespec="seconds"), call_id]
        if expected_feedback_at is not None:
            sql += " AND feedback_at = ?"
            params.append(expected_feedback_at)
        with closing(self._get_conn(timeout=2)) as conn, conn:
            return conn.execute(sql, params).rowcount == 1

    def get_ai_explanation_usage(self, record_id: Optional[int] = None, include_feedback: bool = False) -> dict:
        sql = """SELECT COUNT(*) AS total,
                        COUNT(CASE WHEN service_status = 'cached' THEN 1 END) AS cached,
                        COUNT(CASE WHEN http_status >= 400 THEN 1 END) AS failed"""
        if include_feedback:
            sql += """, COUNT(f.rating) AS feedback_total,
                        COUNT(CASE WHEN f.rating = 'needs_improvement' THEN 1 END) AS feedback_needs_improvement"""
        sql += " FROM ai_explanation_calls c"
        if include_feedback:
            sql += " LEFT JOIN ai_explanation_feedback f ON f.call_id = c.id"
        with closing(self._get_conn()) as conn:
            if record_id is None:
                return dict(conn.execute(sql).fetchone())
            return dict(conn.execute(sql + " WHERE record_id = ?", (record_id,)).fetchone())

    def list_ai_explanation_calls(self, record_id: Optional[int], before: Optional[int], limit: int,
                                  rating: Optional[str] = None) -> list:
        filters, params = [], []
        if record_id is not None:
            filters.append("record_id = ?")
            params.append(record_id)
        if before is not None:
            filters.append("id < ?")
            params.append(before)
        if rating == "unrated":
            filters.append("f.rating IS NULL")
        elif rating is not None:
            filters.append("f.rating = ?")
            params.append(rating)
        where = " WHERE " + " AND ".join(filters) if filters else ""
        sql = """SELECT c.id, c.started_at, c.station, c.record_id, c.mode, c.http_status, c.service_status,
                        f.rating AS feedback_rating, f.reviewed_at AS feedback_reviewed_at
                 FROM ai_explanation_calls c LEFT JOIN ai_explanation_feedback f ON f.call_id = c.id"""
        with closing(self._get_conn()) as conn:
            rows = conn.execute(sql + where + " ORDER BY id DESC LIMIT ?", (*params, limit))
            return [dict(row) for row in rows]

    def get_ai_explanation_call(self, call_id: int) -> Optional[dict]:
        with closing(self._get_conn()) as conn:
            row = conn.execute(
                """SELECT c.*, f.rating AS feedback_rating, f.reasons_json AS feedback_reasons,
                          f.comment AS feedback_comment, f.feedback_at, f.reviewed_at AS feedback_reviewed_at
                   FROM ai_explanation_calls c LEFT JOIN ai_explanation_feedback f ON f.call_id = c.id
                   WHERE c.id = ?""",
                (call_id,),
            ).fetchone()
            if row is None:
                return None
            call = dict(row)
            call["feedback_reasons"] = json.loads(call["feedback_reasons"] or "[]")
            return call

    @staticmethod
    def _ram_capacity_status(conn: sqlite3.Connection, hostname: str) -> Dict[str, Any]:
        state = conn.execute(
            "SELECT * FROM ram_capacity_state WHERE hostname = ?", (hostname,)
        ).fetchone()
        event = conn.execute(
            """SELECT * FROM ram_capacity_events
               WHERE hostname = ? ORDER BY id DESC LIMIT 1""", (hostname,)
        ).fetchone()
        return {
            **(dict(state) if state else {"hostname": hostname}),
            "latest_change": dict(event) if event else None,
        }

    def get_ram_capacity_status(self, hostname: str) -> Dict[str, Any]:
        """讀取持久化基準與最新異動，包含人工確認資訊。"""
        conn = self._get_conn()
        try:
            return self._ram_capacity_status(conn, hostname)
        finally:
            conn.close()

    def record_ram_capacity_observation(
        self, hostname: str, total_gb: float, observed_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        """首次建立基準，之後僅於總容量異動時寫入事件，並保存偵測區間。"""
        if isinstance(total_gb, bool):
            raise ValueError("RAM 總容量必須為正數")
        try:
            total = round(float(total_gb), 2)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("RAM 總容量必須為正數") from exc
        if not math.isfinite(total) or total <= 0:
            raise ValueError("RAM 總容量必須為正數")
        checked_at = observed_at or datetime.now().astimezone().isoformat(timespec="seconds")
        with self._lock:
            conn = self._get_conn()
            try:
                # 同一 DB 的不同實例／程序也必須先鎖定再讀取，避免重複事件。
                conn.execute("BEGIN IMMEDIATE")
                state = conn.execute(
                    "SELECT * FROM ram_capacity_state WHERE hostname = ?", (hostname,)
                ).fetchone()
                if state is None:
                    conn.execute(
                        """INSERT INTO ram_capacity_state
                           (hostname, baseline_total_gb, current_total_gb,
                            first_observed_at, last_observed_at) VALUES (?, ?, ?, ?, ?)""",
                        (hostname, total, total, checked_at, checked_at),
                    )
                else:
                    if total != state["current_total_gb"]:
                        conn.execute(
                            """INSERT INTO ram_capacity_events
                               (hostname, previous_total_gb, new_total_gb,
                                last_seen_at, detected_at) VALUES (?, ?, ?, ?, ?)""",
                            (hostname, state["current_total_gb"], total,
                             state["last_observed_at"], checked_at),
                        )
                    conn.execute(
                        """UPDATE ram_capacity_state
                           SET current_total_gb = ?, last_observed_at = ? WHERE hostname = ?""",
                        (total, checked_at, hostname),
                    )
                result = self._ram_capacity_status(conn, hostname)
                conn.commit()
                return result
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def acknowledge_ram_capacity_event(
        self, hostname: str, event_id: int, acknowledged_by: str,
    ) -> Dict[str, Any]:
        """僅確認指定事件，保留歷史；重送不覆寫首次確認人員與時間。"""
        if isinstance(event_id, bool) or not isinstance(event_id, int) or event_id <= 0:
            raise ValueError("RAM 異動紀錄編號無效")
        actor = str(acknowledged_by or "").strip()[:64]
        if not actor:
            raise ValueError("缺少確認人員")
        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("BEGIN IMMEDIATE")
                event = conn.execute(
                    "SELECT id FROM ram_capacity_events WHERE hostname = ? AND id = ?",
                    (hostname, event_id),
                ).fetchone()
                if event is None:
                    raise KeyError("找不到 RAM 異動紀錄")
                conn.execute(
                    """UPDATE ram_capacity_events SET acknowledged_by = ?, acknowledged_at = ?
                       WHERE hostname = ? AND id = ? AND acknowledged_at = ''""",
                    (actor, datetime.now().astimezone().isoformat(timespec="seconds"), hostname, event_id),
                )
                result = self._ram_capacity_status(conn, hostname)
                conn.commit()
                return result
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def get_ram_capacity_history(
        self, hostname: str, limit: int = 100, *, before_id: Optional[int] = None,
    ) -> List[Dict]:
        """依新增順序回傳容量異動歷史（最新在前）。"""
        conn = self._get_conn()
        try:
            condition = " AND id < ?" if before_id is not None else ""
            params = [hostname]
            if before_id is not None:
                params.append(int(before_id))
            params.append(max(1, min(int(limit), 1000)))
            rows = conn.execute(
                "SELECT * FROM ram_capacity_events WHERE hostname = ?" + condition + " ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def record_model_switch_event(
        self, machine_no: str, previous_model: str, new_model: str,
        switched_at: Optional[str] = None,
    ) -> int:
        """寫入一筆 client 機種切換事件，回傳 event id。"""
        with self._lock:
            conn = self._get_conn()
            try:
                cursor = conn.execute(
                    """INSERT INTO model_switch_events
                       (machine_no, previous_model, new_model, switched_at)
                       VALUES (?, ?, ?, COALESCE(?, datetime('now', 'localtime')))""",
                    (machine_no, previous_model, new_model, switched_at),
                )
                conn.commit()
                return int(cursor.lastrowid)
            finally:
                conn.close()

    def get_active_model_switches(self, window_minutes: int) -> List[Dict]:
        """各機台最新一筆切換事件，且仍落在最近 window_minutes 分鐘提醒期內。

        每機台只取最新一筆 → 期內再次切換時自然以最新切換時間為準（重置語意）。
        """
        window = int(window_minutes)
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT m.machine_no, m.previous_model, m.new_model, m.switched_at,
                          datetime(m.switched_at, ?) AS expires_at
                   FROM model_switch_events m
                   JOIN (
                       SELECT machine_no, MAX(id) AS max_id
                       FROM model_switch_events
                       GROUP BY machine_no
                   ) latest ON latest.max_id = m.id
                   WHERE datetime(m.switched_at) >= datetime('now', 'localtime', ?)
                   ORDER BY m.switched_at DESC""",
                (f"+{window} minutes", f"-{window} minutes"),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_recent_request_count(self, window_minutes: int) -> int:
        """最近 window_minutes 分鐘內的 request 筆數（含 OK/NG/ERR、不去重）。

        滾動窗口與班別無關，跨班仍取完整窗口（停線判斷用）。
        """
        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT COUNT(*) AS cnt
                   FROM inference_records
                   WHERE datetime(created_at) >= datetime('now', 'localtime', ?)""",
                (f"-{int(window_minutes)} minutes",),
            ).fetchone()
            return int(row["cnt"]) if row else 0
        finally:
            conn.close()

    def get_latest_models_by_machine(self) -> Dict[str, str]:
        """各機台最新一筆 inference_records 的 model_id（server 啟動回填機種基線用）。"""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT r.machine_no, r.model_id
                   FROM inference_records r
                   JOIN (
                       SELECT machine_no, MAX(id) AS max_id
                       FROM inference_records
                       WHERE machine_no != '' AND model_id != ''
                       GROUP BY machine_no
                   ) latest ON latest.max_id = r.id"""
            ).fetchall()
            return {row["machine_no"]: row["model_id"] for row in rows}
        finally:
            conn.close()

    def search_records(
        self,
        glass_id: str = "",
        machine_no: str = "",
        ai_judgment: str = "",
        start_date: str = "",
        end_date: str = "",
        cross_filter: str = "",
        record_id: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> Tuple[List[Dict], int]:
        """多條件搜尋，回傳 (records, total_count)"""
        conditions = []
        params = []

        if record_id:
            conditions.append("CAST(id AS TEXT) LIKE ?")
            params.append(f"%{record_id}%")
        if glass_id:
            conditions.append("glass_id LIKE ?")
            params.append(f"%{glass_id}%")
        if machine_no:
            conditions.append("machine_no LIKE ?")
            params.append(f"%{machine_no}%")

        if cross_filter == "ng_ok":
            conditions.append(
                f"({self._AOI_NG_COND}) AND NOT ({self._AI_NG_COND}) AND NOT ({self._ERR_COND})"
            )
        elif cross_filter == "ok_ng":
            conditions.append(
                f"NOT ({self._AOI_NG_COND}) AND ({self._AI_NG_COND}) AND NOT ({self._ERR_COND})"
            )
        elif ai_judgment:
            conditions.append("ai_judgment LIKE ?")
            params.append(f"%{ai_judgment}%")

        # 使用 request_time 與 RIC Report 一致，日期代表 07:30 起算的工廠生產日
        if start_date:
            conditions.append("datetime(request_time) >= datetime(?)")
            params.append(_factory_day_start_ts(start_date))
        if end_date:
            conditions.append("datetime(request_time) < datetime(?)")
            params.append(_factory_day_end_ts(end_date))

        where_clause = " AND ".join(conditions) if conditions else "1=1"

        conn = self._get_conn()
        try:
            total_count = conn.execute(
                f"SELECT COUNT(*) FROM inference_records WHERE {where_clause}",
                params
            ).fetchone()[0]

            rows = conn.execute(
                f"""SELECT * FROM inference_records
                    WHERE {where_clause}
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?""",
                params + [limit, offset]
            ).fetchall()
            return [dict(r) for r in rows], total_count
        finally:
            conn.close()

    # ── RIC 人工檢驗相關方法 ─────────────────────────────────

    @staticmethod
    def parse_ric_judgment(datastr: str) -> str:
        """
        解析 DATASTR 欄位判定 RIC 結果
        例: "WGF50500,OK;STANDARD,NG;R0F00000,NG;W0F00000,OK;4;"
        任一項含 NG → 回傳 "NG"，否則 "OK"
        """
        if not datastr:
            return "OK"
        parts = datastr.strip().rstrip(";").split(";")
        for part in parts:
            part = part.strip()
            if not part:
                continue
            # 最後一項可能純數字 (計數)，跳過
            if part.isdigit():
                continue
            if "," in part:
                _, result = part.rsplit(",", 1)
                if result.strip().upper() == "NG":
                    return "NG"
        return "OK"

    def save_ric_batch(self, filename: str, records_data: List[Dict]) -> int:
        """
        儲存一批 RIC 匯入資料

        Args:
            filename: 匯入的檔案名稱
            records_data: RIC 記錄列表，每筆含 TIMESTAMP, ID, PNL_ID, ... 欄位

        Returns:
            batch_id
        """
        import_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._lock:
            conn = self._get_conn()
            try:
                cursor = conn.execute(
                    """INSERT INTO ric_import_batches (filename, total_records, import_time)
                       VALUES (?, ?, ?)""",
                    (filename, len(records_data), import_time)
                )
                batch_id = cursor.lastrowid

                for rec in records_data:
                    datastr = rec.get("DATASTR", "")
                    ric_judgment = self.parse_ric_judgment(datastr)
                    conn.execute(
                        """INSERT INTO ric_records
                           (batch_id, timestamp, ric_id, pnl_id, prod_id,
                            mach_id, station, ipaddress, keytime, datastr, ric_judgment)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (batch_id,
                         rec.get("TIMESTAMP", ""),
                         rec.get("ID", ""),
                         rec.get("PNL_ID", ""),
                         rec.get("PROD_ID", ""),
                         rec.get("MACH_ID", ""),
                         rec.get("STATION", ""),
                         rec.get("IPADDRESS", ""),
                         rec.get("KEYTIME", ""),
                         datastr,
                         ric_judgment)
                    )

                conn.commit()
                return batch_id
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()

    def save_client_accuracy_records(self, records: list) -> dict:
        """
        儲存 client accuracy records (TIME_STAMP + PNL_ID 為唯一鍵)
        重複資料自動跳過 (INSERT OR IGNORE)

        Args:
            records: list of dict with keys: time_stamp, pnl_id, mach_id, result_eqp, result_ai, result_ric, datastr

        Returns:
            dict with inserted, skipped counts
        """
        with self._lock:
            conn = self._get_conn()
            try:
                count_before = conn.execute(
                    "SELECT COUNT(*) FROM client_accuracy_records"
                ).fetchone()[0]

                params = [
                    (rec.get("time_stamp", ""),
                     rec.get("pnl_id", ""),
                     rec.get("mach_id", ""),
                     rec.get("result_eqp", ""),
                     rec.get("result_ai", ""),
                     rec.get("result_ric", ""),
                     rec.get("datastr", ""))
                    for rec in records
                ]
                conn.executemany(
                    """INSERT OR IGNORE INTO client_accuracy_records
                       (time_stamp, pnl_id, mach_id, result_eqp, result_ai, result_ric, datastr)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    params
                )
                conn.commit()

                count_after = conn.execute(
                    "SELECT COUNT(*) FROM client_accuracy_records"
                ).fetchone()[0]

                inserted = count_after - count_before
                return {"inserted": inserted, "skipped": len(records) - inserted}
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()

    def get_client_accuracy_records(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> list:
        """取得 client accuracy records，支援日期篩選，並 LEFT JOIN miss_review"""
        if start_date and not _DATE_RE.match(start_date):
            raise ValueError(f"Invalid start_date format: {start_date}")
        if end_date and not _DATE_RE.match(end_date):
            raise ValueError(f"Invalid end_date format: {end_date}")

        conn = self._get_conn()
        try:
            where_clauses = []
            params = []
            if start_date:
                where_clauses.append("datetime(c.time_stamp) >= datetime(?)")
                params.append(_factory_day_start_ts(start_date))
            if end_date:
                where_clauses.append("datetime(c.time_stamp) < datetime(?)")
                params.append(_factory_day_end_ts(end_date))
            where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

            rows = conn.execute(
                f"""SELECT c.id, c.time_stamp, c.pnl_id, c.mach_id,
                           c.result_eqp, c.result_ai, c.result_ric, c.datastr,
                           mr.id as review_id, mr.category as review_category,
                           mr.note as review_note, mr.updated_at as review_updated_at,
                           ovr.id as over_review_id, ovr.category as over_review_category,
                           ovr.note as over_review_note, ovr.updated_at as over_review_updated_at,
                           wsl.id as within_spec_log_id,
                           wsl.suggested as within_spec_suggested,
                           wsl.category as within_spec_category,
                           wsl.reason as within_spec_reason,
                           wsl.error_message as within_spec_error,
                           wsl.processing_seconds as within_spec_processing_seconds,
                           wsl.created_at as within_spec_created_at,
                           (SELECT COUNT(*) FROM over_retrain_pool orp
                            WHERE orp.client_record_id = c.id
                           ) as over_retrain_pool_count,
                           (SELECT MAX(created_at) FROM over_retrain_pool orp
                            WHERE orp.client_record_id = c.id
                           ) as over_retrain_pool_latest_at,
                           (SELECT ir.id FROM inference_records ir
                            WHERE ir.glass_id = c.pnl_id
                              AND datetime(ir.request_time) >= datetime(date(datetime(c.time_stamp), '-7 hours', '-30 minutes') || ' 07:30:00')
                              AND datetime(ir.request_time) < datetime(date(datetime(c.time_stamp), '-7 hours', '-30 minutes') || ' 07:30:00', '+1 day')
                            ORDER BY ir.request_time DESC LIMIT 1
                           ) as inference_record_id,
                           (SELECT ir.ai_judgment FROM inference_records ir
                            WHERE ir.glass_id = c.pnl_id
                              AND datetime(ir.request_time) >= datetime(date(datetime(c.time_stamp), '-7 hours', '-30 minutes') || ' 07:30:00')
                              AND datetime(ir.request_time) < datetime(date(datetime(c.time_stamp), '-7 hours', '-30 minutes') || ' 07:30:00', '+1 day')
                            ORDER BY ir.request_time DESC LIMIT 1
                           ) as inference_ai_judgment
                    FROM client_accuracy_records c
                    LEFT JOIN miss_review mr ON mr.client_record_id = c.id
                    LEFT JOIN over_review ovr ON ovr.client_record_id = c.id
                    LEFT JOIN within_spec_review_log wsl
                      ON wsl.id = (
                          SELECT id FROM within_spec_review_log
                          WHERE client_record_id = c.id
                          ORDER BY id DESC LIMIT 1
                      )
                    {where_sql}
                    ORDER BY c.time_stamp DESC""",
                params
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_client_accuracy_record(self, client_record_id: int) -> Optional[Dict]:
        """取得單筆 client accuracy record，附最近 inference 與 retrain pool 摘要。"""
        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT c.id, c.time_stamp, c.pnl_id, c.mach_id,
                          c.result_eqp, c.result_ai, c.result_ric, c.datastr,
                          (SELECT COUNT(*) FROM over_retrain_pool orp
                           WHERE orp.client_record_id = c.id
                          ) as over_retrain_pool_count,
                          (SELECT MAX(created_at) FROM over_retrain_pool orp
                           WHERE orp.client_record_id = c.id
                          ) as over_retrain_pool_latest_at,
                          (SELECT ir.id FROM inference_records ir
                           WHERE ir.glass_id = c.pnl_id
                             AND datetime(ir.request_time) >= datetime(date(datetime(c.time_stamp), '-7 hours', '-30 minutes') || ' 07:30:00')
                             AND datetime(ir.request_time) < datetime(date(datetime(c.time_stamp), '-7 hours', '-30 minutes') || ' 07:30:00', '+1 day')
                           ORDER BY ir.request_time DESC LIMIT 1
                          ) as inference_record_id,
                          (SELECT ir.ai_judgment FROM inference_records ir
                           WHERE ir.glass_id = c.pnl_id
                             AND datetime(ir.request_time) >= datetime(date(datetime(c.time_stamp), '-7 hours', '-30 minutes') || ' 07:30:00')
                             AND datetime(ir.request_time) < datetime(date(datetime(c.time_stamp), '-7 hours', '-30 minutes') || ' 07:30:00', '+1 day')
                           ORDER BY ir.request_time DESC LIMIT 1
                          ) as inference_ai_judgment
                   FROM client_accuracy_records c
                   WHERE c.id = ?""",
                (int(client_record_id),),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # over_retrain_pool CRUD
    # ------------------------------------------------------------------

    def insert_over_retrain_pool_rows(self, rows: list) -> dict:
        """批次加入過檢重訓 pool；tile_result_id 已存在時視為 existing。"""
        if not rows:
            return {"inserted_ids": [], "existing_ids": []}
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            inserted_ids = []
            existing_ids = []
            for row in rows:
                cur.execute(
                    """INSERT OR IGNORE INTO over_retrain_pool
                       (client_record_id, inference_record_id, tile_result_id, image_result_id,
                         machine_id, machine_no, pnl_id, client_time_stamp, datastr,
                         screen_prefix, lighting, zone, source_path, thumb_path,
                         tile_x, tile_y, tile_w, tile_h, score, sample_source)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        (
                            int(row["client_record_id"])
                            if row.get("client_record_id") is not None else None
                        ),
                        int(row["inference_record_id"]),
                        int(row["tile_result_id"]),
                        int(row["image_result_id"]),
                        row["machine_id"],
                        row.get("machine_no", ""),
                        row["pnl_id"],
                        row.get("client_time_stamp", ""),
                        row.get("datastr", ""),
                        row["screen_prefix"],
                        row["lighting"],
                        row.get("zone", ""),
                        row["source_path"],
                        row.get("thumb_path", ""),
                        int(row.get("tile_x", 0) or 0),
                        int(row.get("tile_y", 0) or 0),
                        int(row.get("tile_w", 0) or 0),
                        int(row.get("tile_h", 0) or 0),
                        float(row.get("score", 0.0) or 0.0),
                        str(row.get("sample_source") or "ric_over_review"),
                    ),
                )
                if cur.rowcount:
                    inserted_ids.append(cur.lastrowid)
                    continue
                existing = cur.execute(
                    "SELECT id FROM over_retrain_pool WHERE tile_result_id = ?",
                    (int(row["tile_result_id"]),),
                ).fetchone()
                if existing:
                    existing_ids.append(existing["id"])
            conn.commit()
            return {"inserted_ids": inserted_ids, "existing_ids": existing_ids}
        finally:
            conn.close()

    @staticmethod
    def _retrain_pool_machine_match(machine_id: str, include_same_series: bool) -> Tuple[str, str]:
        """Use the same literal machine/series comparison for listing and importing."""
        prefix = machine_id.strip(" ")[:SERIES_PREFIX_LENGTH]  # SQLite trim() removes spaces.
        if include_same_series and len(prefix) == SERIES_PREFIX_LENGTH:
            return f"{_POOL_SERIES_SQL} = ?", prefix
        return "machine_id = ?", machine_id

    def list_over_retrain_pool(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        machine_id: Optional[str] = None,
        lighting: Optional[str] = None,
        zone: Optional[str] = None,
        client_record_id: Optional[int] = None,
        limit: int = 500,
        offset: int = 0,
        *,
        include_same_series: bool = False,
    ) -> Tuple[list, int]:
        """查詢過檢重訓 pool，支援日期/機種/lighting/zone/來源 record 過濾。"""
        if start_date and not _DATE_RE.match(start_date):
            raise ValueError(f"Invalid start_date format: {start_date}")
        if end_date and not _DATE_RE.match(end_date):
            raise ValueError(f"Invalid end_date format: {end_date}")
        if include_same_series and not (machine_id or "").strip():
            raise ValueError("查詢同系列樣本必須指定機種")

        def _next_date_str(date_str: str) -> str:
            from datetime import timedelta
            return (datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")

        where = []
        params: list = []
        if start_date:
            where.append("created_at >= ?")
            params.append(start_date)
        if end_date:
            where.append("created_at < ?")
            params.append(_next_date_str(end_date))
        if machine_id:
            clause, value = self._retrain_pool_machine_match(machine_id, include_same_series)
            where.append(clause)
            params.append(value)
        if lighting:
            where.append("lighting = ?")
            params.append(lighting)
        if zone is not None and zone != "":
            where.append("zone = ?")
            params.append(zone)
        if client_record_id:
            where.append("client_record_id = ?")
            params.append(int(client_record_id))

        where_sql = (" WHERE " + " AND ".join(where)) if where else ""
        limit = max(1, min(int(limit), 1000))
        offset = max(0, int(offset))
        conn = self._get_conn()
        try:
            total = conn.execute(
                f"SELECT COUNT(*) as cnt FROM over_retrain_pool{where_sql}",
                params,
            ).fetchone()["cnt"]
            rows = conn.execute(
                f"""SELECT * FROM over_retrain_pool
                    {where_sql}
                    ORDER BY created_at DESC, id DESC
                    LIMIT ? OFFSET ?""",
                params + [limit, offset],
            ).fetchall()
            return [dict(r) for r in rows], int(total or 0)
        finally:
            conn.close()

    def get_over_retrain_pool_items(
        self, pool_ids: list, *, target_machine_id: Optional[str] = None,
        include_same_series: bool = False,
    ) -> list:
        """依 id 取樣本，指定目標機種時也回傳來源機種是否符合範圍。"""
        ids = [int(x) for x in pool_ids if str(x).strip()]
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        fields = "*"
        params = []
        if target_machine_id is not None:
            clause, value = self._retrain_pool_machine_match(target_machine_id, include_same_series)
            fields += f", ({clause}) AS matches_target_machine"
            params.append(value)
        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"SELECT {fields} FROM over_retrain_pool WHERE id IN ({placeholders})",
                [*params, *ids],
            ).fetchall()
            by_id = {int(r["id"]): dict(r) for r in rows}
            return [by_id[i] for i in ids if i in by_id]
        finally:
            conn.close()

    def get_over_retrain_pool_item_for_tile(
        self,
        tile_result_id: int,
    ) -> Optional[Dict]:
        """Return the retrain Pool item already linked to an inference tile."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM over_retrain_pool WHERE tile_result_id = ?",
                (int(tile_result_id),),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def delete_over_retrain_pool_item(self, pool_id: int) -> Optional[Dict]:
        """刪除單筆 pool item，回傳刪除前資料；找不到回 None。"""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM over_retrain_pool WHERE id = ?",
                (int(pool_id),),
            ).fetchone()
            if not row:
                return None
            data = dict(row)
            conn.execute("DELETE FROM over_retrain_pool WHERE id = ?", (int(pool_id),))
            conn.commit()
            return data
        finally:
            conn.close()

    def mark_over_retrain_pool_added(
        self,
        pool_ids: list,
        bundle_id: int,
        job_id: str,
        unit_label: str,
    ) -> None:
        """標記 pool item 已匯入特定 bundle/job/unit。"""
        ids = [int(x) for x in pool_ids if str(x).strip()]
        if not ids:
            return
        placeholders = ",".join("?" * len(ids))
        conn = self._get_conn()
        try:
            conn.execute(
                f"""UPDATE over_retrain_pool
                    SET added_to_bundle_id = ?,
                        added_to_job_id = ?,
                        added_to_unit = ?,
                        updated_at = datetime('now', 'localtime')
                    WHERE id IN ({placeholders})""",
                (int(bundle_id), job_id, unit_label, *ids),
            )
            conn.commit()
        finally:
            conn.close()

    def clear_over_retrain_pool_added(self, pool_ids: list) -> int:
        """清除 pool item 的已匯入訓練清單標記，回傳更新筆數。"""
        ids = [int(x) for x in pool_ids if str(x).strip()]
        if not ids:
            return 0
        placeholders = ",".join("?" * len(ids))
        conn = self._get_conn()
        try:
            cur = conn.execute(
                f"""UPDATE over_retrain_pool
                    SET added_to_bundle_id = NULL,
                        added_to_job_id = '',
                        added_to_unit = '',
                        updated_at = datetime('now', 'localtime')
                    WHERE id IN ({placeholders})""",
                ids,
            )
            conn.commit()
            return int(cur.rowcount or 0)
        finally:
            conn.close()

    def get_dust_affected_record_ids(self, record_ids: list) -> set:
        """返回有灰塵過濾影響的 inference record IDs (image/tile/edge dust flags)."""
        if not record_ids:
            return set()
        conn = self._get_conn()
        try:
            result_ids = set()
            chunk_size = 450  # Each ID appears twice in UNION, stay under SQLite 999 limit
            for i in range(0, len(record_ids), chunk_size):
                chunk = record_ids[i:i + chunk_size]
                ph = ','.join('?' * len(chunk))
                rows = conn.execute(
                    f"SELECT DISTINCT record_id FROM image_results "
                    f"WHERE record_id IN ({ph}) AND is_dust_only = 1 "
                    f"UNION "
                    f"SELECT DISTINCT img.record_id "
                    f"FROM tile_results t "
                    f"JOIN image_results img ON img.id = t.image_result_id "
                    f"WHERE img.record_id IN ({ph}) AND t.is_dust = 1 "
                    f"UNION "
                    f"SELECT DISTINCT img.record_id "
                    f"FROM edge_defect_results edr "
                    f"JOIN image_results img ON img.id = edr.image_result_id "
                    f"WHERE img.record_id IN ({ph}) AND img.is_ng = 0 AND edr.is_dust = 1",
                    chunk + chunk + chunk
                ).fetchall()
                result_ids.update(r["record_id"] for r in rows)
            return result_ids
        finally:
            conn.close()

    def get_scratch_rescue_stats(self, record_ids: list) -> dict:
        """回傳 {record_id: {"tiles": N, "images": N}} — DINOv2 scratch filter 救回統計。

        tiles: 該 record 下 scratch_filtered=1 的 tile 總數
        images: 該 record 下至少有 1 個 tile 被救回的 image 數
        （未被列入結果的 record_id = 無救回）
        """
        if not record_ids:
            return {}
        conn = self._get_conn()
        try:
            stats: dict = {}
            chunk_size = 900
            for i in range(0, len(record_ids), chunk_size):
                chunk = record_ids[i:i + chunk_size]
                ph = ','.join('?' * len(chunk))
                rows = conn.execute(
                    f"SELECT img.record_id AS rid, "
                    f"       COUNT(DISTINCT img.id) AS img_cnt, "
                    f"       SUM(CASE WHEN t.scratch_filtered=1 THEN 1 ELSE 0 END) AS tile_cnt "
                    f"FROM tile_results t "
                    f"JOIN image_results img ON img.id = t.image_result_id "
                    f"WHERE img.record_id IN ({ph}) AND t.scratch_filtered = 1 "
                    f"GROUP BY img.record_id",
                    chunk
                ).fetchall()
                for r in rows:
                    stats[r["rid"]] = {
                        "tiles": int(r["tile_cnt"] or 0),
                        "images": int(r["img_cnt"] or 0),
                    }
            return stats
        finally:
            conn.close()

    _SCRATCH_INHERITED_SQL = (
        "(COALESCE(t.decision_context, '') LIKE '%\"scratch_same_position\"%' "
        "AND COALESCE(t.decision_context, '') LIKE '%\"source_image\"%')"
    )

    _SCRATCH_REVIEW_ORDER = {
        "latest": "ir.created_at DESC, t.id DESC",
        "score_asc": (
            f"CASE WHEN {_SCRATCH_INHERITED_SQL} THEN 1 ELSE 0 END ASC, "
            "CASE WHEN t.scratch_score > 0 THEN 0 ELSE 1 END ASC, "
            "t.scratch_score ASC, ir.created_at DESC"
        ),
    }

    _SCRATCH_REVIEW_FILTER = {
        "pending": "srr.id IS NULL",
        "marked": "srr.is_misrescue = 1",
        "all": None,
    }

    _SCRATCH_REVIEW_SOURCE = {
        "all": None,
        "direct": f"NOT {_SCRATCH_INHERITED_SQL}",
        "inherited": _SCRATCH_INHERITED_SQL,
    }

    def list_scratch_rescued_tiles(
        self,
        start_date: str = None,
        end_date: str = None,
        order_by: str = "latest",
        limit: int = 24,
        offset: int = 0,
        filter_state: str = "pending",
        source_mode: str = "all",
    ) -> list:
        """列出被 scratch filter 救回的 tile（scratch_filtered=1），含誤救標記狀態。

        filter_state: pending（未審查）/ marked（已標記誤救）/ all。
        source_mode: all（全部）/ direct（直接救回）/ inherited（跨畫面沿用）。

        回傳 list of dict：
          tile_id, record_id, glass_id, machine_no, created_at, ai_judgment,
          image_name, heatmap_path (tile 層，fallback 至 image 層), tile x/y,
          scratch_score, score, is_misrescue (0/1), review_note
        """
        order_clause = self._SCRATCH_REVIEW_ORDER.get(order_by, self._SCRATCH_REVIEW_ORDER["latest"])
        limit = max(1, min(int(limit or 24), 100))
        offset = max(0, int(offset or 0))

        where = ["t.scratch_filtered = 1"]
        params = []
        if start_date:
            where.append("DATE(ir.created_at) >= DATE(?)")
            params.append(start_date)
        if end_date:
            where.append("DATE(ir.created_at) <= DATE(?)")
            params.append(end_date)
        filter_clause = self._SCRATCH_REVIEW_FILTER.get(filter_state, self._SCRATCH_REVIEW_FILTER["pending"])
        if filter_clause:
            where.append(filter_clause)
        source_clause = self._SCRATCH_REVIEW_SOURCE.get(source_mode)
        if source_clause:
            where.append(source_clause)
        where_sql = " AND ".join(where)

        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"""
                SELECT
                    t.id                 AS tile_id,
                    t.tile_id            AS tile_seq,
                    t.x                  AS x,
                    t.y                  AS y,
                    t.score              AS score,
                    t.scratch_score      AS scratch_score,
                    t.decision_context   AS decision_context,
                    t.heatmap_path       AS tile_heatmap,
                    img.id               AS image_id,
                    img.image_name       AS image_name,
                    img.heatmap_path     AS image_heatmap,
                    ir.id                AS record_id,
                    ir.glass_id          AS glass_id,
                    ir.machine_no        AS machine_no,
                    ir.created_at        AS created_at,
                    ir.ai_judgment       AS ai_judgment,
                    srr.id               AS review_id,
                    srr.is_misrescue     AS is_misrescue,
                    srr.note             AS review_note
                FROM tile_results t
                JOIN image_results img ON img.id = t.image_result_id
                JOIN inference_records ir ON ir.id = img.record_id
                LEFT JOIN scratch_rescue_review srr ON srr.tile_result_id = t.id
                WHERE {where_sql}
                ORDER BY {order_clause}
                LIMIT ? OFFSET ?
                """,
                (*params, limit, offset)
            ).fetchall()
            out = []
            for r in rows:
                heatmap = r["tile_heatmap"] or r["image_heatmap"] or ""
                out.append({
                    "tile_id": r["tile_id"],
                    "tile_seq": r["tile_seq"],
                    "x": r["x"],
                    "y": r["y"],
                    "score": float(r["score"] or 0.0),
                    "scratch_score": float(r["scratch_score"] or 0.0),
                    "scratch_same_position": scratch_position_match(r["decision_context"]),
                    "heatmap_path": heatmap,
                    "image_id": r["image_id"],
                    "image_name": r["image_name"],
                    "record_id": r["record_id"],
                    "glass_id": r["glass_id"],
                    "machine_no": r["machine_no"],
                    "created_at": r["created_at"],
                    "ai_judgment": r["ai_judgment"],
                    "is_misrescue": int(r["is_misrescue"] or 0) if r["review_id"] else 0,
                    "review_note": r["review_note"] or "",
                    "reviewed": r["review_id"] is not None,
                })
            return out
        finally:
            conn.close()

    def list_scratch_misrescue_for_export(
        self,
        start_date: str = None,
        end_date: str = None,
    ) -> list:
        """列出所有已標記誤救的 tile，附帶原圖路徑與 tile 幾何資訊供匯出流程 re-crop。

        回傳欄位：tile_result_id, record_id, image_result_id, tile_seq,
        glass_id, image_name, image_path, x, y, width, height,
        scratch_score, score, created_at (inference), reviewed_at,
        review_note, ai_judgment
        """
        where = ["t.scratch_filtered = 1", "srr.is_misrescue = 1"]
        params = []
        if start_date:
            where.append("DATE(ir.created_at) >= DATE(?)")
            params.append(start_date)
        if end_date:
            where.append("DATE(ir.created_at) <= DATE(?)")
            params.append(end_date)
        where_sql = " AND ".join(where)
        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"""
                SELECT
                    t.id             AS tile_result_id,
                    t.tile_id        AS tile_seq,
                    t.x              AS x,
                    t.y              AS y,
                    t.width          AS width,
                    t.height         AS height,
                    t.score            AS score,
                    t.scratch_score    AS scratch_score,
                    t.decision_context AS decision_context,
                    img.id             AS image_result_id,
                    img.image_path     AS image_path,
                    img.image_name     AS image_name,
                    ir.id              AS record_id,
                    ir.glass_id        AS glass_id,
                    ir.created_at      AS created_at,
                    ir.ai_judgment     AS ai_judgment,
                    srr.updated_at     AS reviewed_at,
                    srr.note           AS review_note
                FROM tile_results t
                JOIN image_results img ON img.id = t.image_result_id
                JOIN inference_records ir ON ir.id = img.record_id
                JOIN scratch_rescue_review srr ON srr.tile_result_id = t.id
                WHERE {where_sql}
                ORDER BY ir.created_at DESC, t.id DESC
                """,
                params
            ).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["scratch_same_position"] = scratch_position_match(item.get("decision_context"))
                out.append(item)
            return out
        finally:
            conn.close()

    def count_scratch_rescued_tiles(
        self,
        start_date: str = None,
        end_date: str = None,
        source_mode: str = "all",
    ) -> dict:
        """回傳 {total, marked}：被救回 tile 總數、已標記誤救 tile 數。"""
        where = ["t.scratch_filtered = 1"]
        params = []
        if start_date:
            where.append("DATE(ir.created_at) >= DATE(?)")
            params.append(start_date)
        if end_date:
            where.append("DATE(ir.created_at) <= DATE(?)")
            params.append(end_date)
        source_clause = self._SCRATCH_REVIEW_SOURCE.get(source_mode)
        if source_clause:
            where.append(source_clause)
        where_sql = " AND ".join(where)
        conn = self._get_conn()
        try:
            total_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM tile_results t
                JOIN image_results img ON img.id = t.image_result_id
                JOIN inference_records ir ON ir.id = img.record_id
                WHERE {where_sql}
                """,
                params
            ).fetchone()
            marked_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM tile_results t
                JOIN image_results img ON img.id = t.image_result_id
                JOIN inference_records ir ON ir.id = img.record_id
                JOIN scratch_rescue_review srr ON srr.tile_result_id = t.id
                WHERE {where_sql} AND srr.is_misrescue = 1
                """,
                params
            ).fetchone()
            return {
                "total": int(total_row["cnt"] or 0),
                "marked": int(marked_row["cnt"] or 0),
            }
        finally:
            conn.close()

    def mark_scratch_misrescue(self, tile_result_id: int, note: str = '') -> int:
        """標記一個 tile 為誤救。UPSERT，回傳 review id。"""
        with self._lock:
            conn = self._get_conn()
            try:
                row = conn.execute(
                    "SELECT id FROM tile_results WHERE id = ?",
                    (tile_result_id,)
                ).fetchone()
                if not row:
                    raise ValueError(f"Tile not found: {tile_result_id}")

                conn.execute(
                    """INSERT INTO scratch_rescue_review (tile_result_id, is_misrescue, note)
                       VALUES (?, 1, ?)
                       ON CONFLICT(tile_result_id)
                       DO UPDATE SET is_misrescue = 1,
                                     note = excluded.note,
                                     updated_at = datetime('now', 'localtime')""",
                    (tile_result_id, note)
                )
                conn.commit()
                review_id = conn.execute(
                    "SELECT id FROM scratch_rescue_review WHERE tile_result_id = ?",
                    (tile_result_id,)
                ).fetchone()["id"]
                return review_id
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()

    def unmark_scratch_misrescue(self, tile_result_id: int) -> bool:
        """取消誤救標記。"""
        with self._lock:
            conn = self._get_conn()
            try:
                cursor = conn.execute(
                    "DELETE FROM scratch_rescue_review WHERE tile_result_id = ?",
                    (tile_result_id,)
                )
                conn.commit()
                return cursor.rowcount > 0
            finally:
                conn.close()

    VALID_MISS_CATEGORIES = {'dust_misfilter', 'threshold_high', 'ai_miss_within_spec', 'within_spec_misjudge', 'ric_misjudge', 'outside_aoi_area', 'data_error_actually_ok', 'other'}
    VALID_OVER_CATEGORIES = {'edge_false_positive', 'within_spec', 'overexposure', 'surface_scratch', 'surface_dirt', 'bubble', 'aoi_ai_false_positive', 'dust_mask_incomplete', 'other'}
    VALID_MES_REVIEW_CATEGORIES = {
        "over_detection": {
            "edge_false_positive", "within_spec", "overexposure",
            "surface_scratch", "surface_dirt", "bubble",
            "dust_mask_incomplete", "mes_not_registered", "actual_ng", "other",
        },
        "miss_detection": {
            "score_below_threshold", "low_contrast", "dust_misfilter",
            "not_visible_in_image", "outside_aoi_area",
            "image_issue", "mes_misjudge", "within_spec_release", "other",
        },
        "true_ng": {
            "confirmed_ng", "aoi_point_mismatch", "image_issue", "uncertain",
        },
    }

    def _save_review(self, table: str, valid_categories: set, client_record_id: int, category: str, note: str = '') -> int:
        """儲存或更新 Review (UPSERT by client_record_id)"""
        if category not in valid_categories:
            raise ValueError(f"Invalid category: {category}")

        with self._lock:
            conn = self._get_conn()
            try:
                row = conn.execute(
                    "SELECT id FROM client_accuracy_records WHERE id = ?",
                    (client_record_id,)
                ).fetchone()
                if not row:
                    raise ValueError(f"Record not found: {client_record_id}")

                conn.execute(
                    f"""INSERT INTO {table} (client_record_id, category, note)
                       VALUES (?, ?, ?)
                       ON CONFLICT(client_record_id)
                       DO UPDATE SET category = excluded.category,
                                     note = excluded.note,
                                     updated_at = datetime('now', 'localtime')""",
                    (client_record_id, category, note)
                )
                conn.commit()
                review_id = conn.execute(
                    f"SELECT id FROM {table} WHERE client_record_id = ?",
                    (client_record_id,)
                ).fetchone()["id"]
                return review_id
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()

    def _delete_review(self, table: str, client_record_id: int) -> bool:
        """刪除 Review"""
        with self._lock:
            conn = self._get_conn()
            try:
                cursor = conn.execute(
                    f"DELETE FROM {table} WHERE client_record_id = ?",
                    (client_record_id,)
                )
                conn.commit()
                return cursor.rowcount > 0
            finally:
                conn.close()

    def save_miss_review(self, client_record_id: int, category: str, note: str = '') -> int:
        return self._save_review('miss_review', self.VALID_MISS_CATEGORIES, client_record_id, category, note)

    def delete_miss_review(self, client_record_id: int) -> bool:
        return self._delete_review('miss_review', client_record_id)

    def save_over_review(self, client_record_id: int, category: str, note: str = '') -> int:
        return self._save_review('over_review', self.VALID_OVER_CATEGORIES, client_record_id, category, note)

    def delete_over_review(self, client_record_id: int) -> bool:
        return self._delete_review('over_review', client_record_id)

    def save_within_spec_review_log(
        self,
        client_record_id: Optional[int],
        inference_record_id: int,
        suggestion: Optional[Dict[str, Any]],
        detail: Dict[str, Any],
        processing_seconds: float,
        error_message: str = "",
        source: str = "review",
        nas_generation: Optional[int] = None,
        nas_operations: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """保存一筆規格內建議計算紀錄，保留歷史供反查。"""
        suggested = bool(suggestion and suggestion.get("suggested"))
        category = str((suggestion or {}).get("category") or "")
        reason = str((suggestion or {}).get("reason") or "")
        detail_json = json.dumps(detail or {}, ensure_ascii=False)
        log_source = "inference" if source == "inference" else "review"

        with self._lock:
            conn = self._get_conn()
            try:
                if client_record_id is not None:
                    row = conn.execute(
                        "SELECT id FROM client_accuracy_records WHERE id = ?",
                        (client_record_id,)
                    ).fetchone()
                    if not row:
                        raise ValueError(f"Record not found: {client_record_id}")

                row = conn.execute(
                    "SELECT id FROM inference_records WHERE id = ?",
                    (inference_record_id,)
                ).fetchone()
                if not row:
                    raise ValueError(f"Inference record not found: {inference_record_id}")

                cursor = conn.execute(
                    """INSERT INTO within_spec_review_log
                       (client_record_id, inference_record_id, suggested, category, reason,
                        detail_json, error_message, source, processing_seconds)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        client_record_id,
                        inference_record_id,
                        1 if suggested else 0,
                        category,
                        reason,
                        detail_json,
                        error_message or "",
                        log_source,
                        float(processing_seconds or 0.0),
                    )
                )
                nas_event_id = None
                if log_source == "inference" and (detail or {}).get("visuals"):
                    nas_event_id = _record_nas_child_event(conn, inference_record_id, nas_generation, "within", cursor.lastrowid)
                _finish_nas_operations(conn, nas_operations, [nas_event_id] if nas_event_id else [])
                conn.commit()
                return self.get_within_spec_review_log(int(cursor.lastrowid)) or {}
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()

    def _format_within_spec_review_log(self, row) -> Dict[str, Any]:
        data = dict(row)
        try:
            detail = json.loads(data.get("detail_json") or "{}")
        except Exception:
            detail = {}
        suggestion = None
        if data.get("suggested"):
            suggestion = {
                "suggested": True,
                "category": data.get("category") or "within_spec",
                "reason": data.get("reason") or "",
                "matches": detail.get("matches") or [],
            }
        return {
            "id": data["id"],
            "client_record_id": data["client_record_id"],
            "inference_record_id": data["inference_record_id"],
            "suggested": bool(data.get("suggested")),
            "category": data.get("category") or "",
            "reason": data.get("reason") or "",
            "suggestion": suggestion,
            "detail": detail,
            "error_message": data.get("error_message") or "",
            "source": data.get("source") or "review",
            "processing_seconds": data.get("processing_seconds") or 0.0,
            "created_at": data.get("created_at"),
        }

    def get_within_spec_review_log(self, log_id: int) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM within_spec_review_log WHERE id = ?",
                (log_id,)
            ).fetchone()
            return self._format_within_spec_review_log(row) if row else None
        finally:
            conn.close()

    def get_latest_within_spec_review_log(self, client_record_id: int) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT * FROM within_spec_review_log
                   WHERE client_record_id = ?
                   ORDER BY id DESC LIMIT 1""",
                (client_record_id,)
            ).fetchone()
            return self._format_within_spec_review_log(row) if row else None
        finally:
            conn.close()

    def get_within_spec_review_logs(self, client_record_id: int, limit: int = 10) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit or 10), 50))
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT * FROM within_spec_review_log
                   WHERE client_record_id = ?
                   ORDER BY id DESC LIMIT ?""",
                (client_record_id, limit)
            ).fetchall()
            return [self._format_within_spec_review_log(r) for r in rows]
        finally:
            conn.close()

    def list_within_spec_review_log_report(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        keyword: str = "",
        suggested: Optional[bool] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """列出規格內建議計算紀錄，供報表頁快速查閱。"""
        if start_date and not _DATE_RE.match(start_date):
            raise ValueError(f"Invalid start_date format: {start_date}")
        if end_date and not _DATE_RE.match(end_date):
            raise ValueError(f"Invalid end_date format: {end_date}")

        def _next_date_str(date_str: str) -> str:
            from datetime import timedelta
            return (datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")

        limit = max(1, min(int(limit or 200), 500))
        where = []
        params: List[Any] = []
        if start_date:
            where.append("wsl.created_at >= ?")
            params.append(start_date)
        if end_date:
            where.append("wsl.created_at < ?")
            params.append(_next_date_str(end_date))
        if suggested is not None:
            where.append("wsl.suggested = ?")
            params.append(1 if suggested else 0)

        keyword = str(keyword or "").strip()
        if keyword:
            like = f"%{keyword}%"
            where.append(
                "(COALESCE(c.pnl_id, ir.glass_id, '') LIKE ? OR c.mach_id LIKE ? OR ir.model_id LIKE ? "
                "OR ir.machine_no LIKE ? OR wsl.reason LIKE ?)"
            )
            params.extend([like, like, like, like, like])

        where_sql = (" WHERE " + " AND ".join(where)) if where else ""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"""SELECT wsl.*,
                           c.time_stamp AS client_time_stamp,
                           COALESCE(c.pnl_id, ir.glass_id, '') AS pnl_id,
                           c.mach_id AS mach_id,
                           c.result_eqp AS result_eqp,
                           c.result_ai AS result_ai,
                           c.result_ric AS result_ric,
                           ir.model_id AS model_id,
                           ir.machine_no AS machine_no,
                           ir.ai_judgment AS inference_ai_judgment,
                           ir.machine_judgment AS inference_machine_judgment
                    FROM within_spec_review_log wsl
                    LEFT JOIN client_accuracy_records c ON c.id = wsl.client_record_id
                    LEFT JOIN inference_records ir ON ir.id = wsl.inference_record_id
                    {where_sql}
                    ORDER BY wsl.id DESC
                    LIMIT ?""",
                (*params, limit),
            ).fetchall()

            report_rows = []
            for row in rows:
                data = dict(row)
                try:
                    detail = json.loads(data.get("detail_json") or "{}")
                except Exception:
                    detail = {}
                summary = detail.get("panel_summary") or {}
                rule_selection = detail.get("rule_selection") or {}
                first_match = (detail.get("matches") or [{}])[0] or {}
                report_rows.append({
                    "id": data["id"],
                    "client_record_id": data["client_record_id"],
                    "inference_record_id": data["inference_record_id"],
                    "created_at": data.get("created_at"),
                    "client_time_stamp": data.get("client_time_stamp") or "",
                    "pnl_id": data.get("pnl_id") or "",
                    "mach_id": data.get("mach_id") or "",
                    "model_id": data.get("model_id") or "",
                    "machine_no": data.get("machine_no") or "",
                    "result_eqp": data.get("result_eqp") or "",
                    "result_ai": data.get("result_ai") or "",
                    "result_ric": data.get("result_ric") or "",
                    "suggested": bool(data.get("suggested")),
                    "category": data.get("category") or "",
                    "reason": data.get("reason") or "",
                    "error_message": data.get("error_message") or "",
                    "processing_seconds": data.get("processing_seconds") or 0.0,
                    "matched_machine_key": rule_selection.get("matched_machine_key") or "",
                    "fallback_used": bool(rule_selection.get("fallback_used")),
                    "total_dot_count": int(summary.get("total_dot_count") or 0),
                    "target_tile_count": int(summary.get("target_tile_count") or 0),
                    "evaluated_tile_count": int(summary.get("evaluated_tile_count") or 0),
                    "screen": first_match.get("screen") or "",
                    "dot_label": first_match.get("dot_label") or "",
                })
            return report_rows
        finally:
            conn.close()

    def get_client_accuracy_count(self) -> int:
        """取得 client accuracy records 總數"""
        conn = self._get_conn()
        try:
            row = conn.execute("SELECT COUNT(*) as cnt FROM client_accuracy_records").fetchone()
            return row["cnt"] if row else 0
        finally:
            conn.close()

    def clear_client_accuracy_records(self) -> int:
        """清除所有 client accuracy records"""
        with self._lock:
            conn = self._get_conn()
            try:
                cursor = conn.execute("DELETE FROM client_accuracy_records")
                conn.commit()
                return cursor.rowcount
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()

    def get_ric_batches(self) -> List[Dict]:
        """列出所有 RIC 匯入批次"""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT * FROM ric_import_batches
                   ORDER BY created_at DESC"""
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def delete_ric_batch(self, batch_id: int) -> int:
        """
        刪除指定的 RIC 匯入批次及其所有記錄

        Args:
            batch_id: 要刪除的批次 ID

        Returns:
            被刪除的 ric_records 筆數
        """
        with self._lock:
            conn = self._get_conn()
            try:
                # 先計算要刪除的記錄數
                row = conn.execute(
                    "SELECT COUNT(*) as cnt FROM ric_records WHERE batch_id = ?",
                    (batch_id,)
                ).fetchone()
                deleted_count = row["cnt"] if row else 0

                # 刪除該批次的所有記錄
                conn.execute(
                    "DELETE FROM ric_records WHERE batch_id = ?",
                    (batch_id,)
                )
                # 刪除批次本身
                conn.execute(
                    "DELETE FROM ric_import_batches WHERE id = ?",
                    (batch_id,)
                )
                conn.commit()
                return deleted_count
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()

    def cleanup_old_records(
        self,
        ok_retain_days: int = 180,
        ng_retain_days: int = 180,
        tile_retain_days: int = 7,
        vacuum: bool = True,
        heatmap_retain_days: int = 0,
        heatmap_base_dir: Optional[str] = None,
        mark_shadow_base_dir: Optional[str] = None,
        mark_shadow_db_path: Optional[str] = None,
    ) -> dict:
        from datetime import datetime, timedelta
        import shutil
        now = datetime.now()
        ok_cutoff   = (now - timedelta(days=ok_retain_days)).strftime('%Y-%m-%d')
        ng_cutoff   = (now - timedelta(days=ng_retain_days)).strftime('%Y-%m-%d')
        tile_cutoff = (now - timedelta(days=tile_retain_days)).strftime('%Y-%m-%d')

        stats = {
            "tile_results_deleted": 0,
            "inference_records_deleted": 0,
            "heatmap_dirs_deleted": 0,
            "heatmap_dirs_failed": 0,
            "heatmap_date_dirs_deleted": 0,
            "heatmap_date_dirs_failed": 0,
            "scratch_rescue_review_deleted": 0,
            "within_spec_dirs_deleted": 0,
            "within_spec_dirs_failed": 0,
            "mark_shadow_dirs_deleted": 0,
            "mark_shadow_dirs_failed": 0,
            "mark_shadow_paths_cleared": 0,
            "mark_shadow_paths_clear_failed": 0,
        }

        # Step 0: 先找出並刪除過期 heatmap；只有成功後才清 DB 路徑。
        heatmap_records_by_dir = {}
        heatmap_date_dirs_to_delete = []
        within_spec_dirs_to_delete = []
        if heatmap_retain_days > 0:
            hm_cutoff = (now - timedelta(days=heatmap_retain_days)).strftime('%Y-%m-%d')
            with self._lock:
                conn = self._get_conn()
                try:
                    rows = conn.execute("""
                        SELECT id, heatmap_dir FROM inference_records
                        WHERE heatmap_dir != '' AND created_at < ?
                    """, (hm_cutoff,)).fetchall()
                    for row in rows:
                        if row[1]:
                            heatmap_records_by_dir.setdefault(row[1], []).append(row[0])
                finally:
                    conn.close()

        if heatmap_retain_days > 0 and heatmap_base_dir:
            heatmap_root = Path(heatmap_base_dir)
            heatmap_cutoff_date = (now - timedelta(days=heatmap_retain_days)).date()
            try:
                if heatmap_root.is_dir():
                    for child in heatmap_root.iterdir():
                        if child.is_symlink() or not child.is_dir():
                            continue
                        if not re.fullmatch(r"\d{8}", child.name):
                            continue
                        try:
                            child_date = datetime.strptime(child.name, "%Y%m%d").date()
                        except ValueError:
                            continue
                        if child_date < heatmap_cutoff_date:
                            heatmap_date_dirs_to_delete.append(child)
            except OSError as exc:
                stats["heatmap_date_dirs_failed"] += 1
                logger.warning(
                    "[Cleanup] Failed to scan heatmap date directories under %s: %s",
                    heatmap_root,
                    exc,
                )

            within_spec_root = heatmap_root / "within_spec_inference"
            within_spec_cutoff_ts = (
                now - timedelta(days=heatmap_retain_days)
            ).timestamp()
            try:
                if within_spec_root.is_dir():
                    for child in within_spec_root.iterdir():
                        if child.is_symlink() or not child.is_dir():
                            continue
                        try:
                            child_mtime = child.stat().st_mtime
                            if child_mtime < within_spec_cutoff_ts:
                                within_spec_dirs_to_delete.append((child, child_mtime))
                        except OSError as exc:
                            stats["within_spec_dirs_failed"] += 1
                            logger.warning(
                                "[Cleanup] Failed to inspect within-spec directory %s: %s",
                                child,
                                exc,
                            )
            except OSError as exc:
                stats["within_spec_dirs_failed"] += 1
                logger.warning(
                    "[Cleanup] Failed to scan within-spec directories under %s: %s",
                    within_spec_root,
                    exc,
                )

        mark_shadow_dirs_to_delete = []
        if heatmap_retain_days > 0 and mark_shadow_base_dir:
            mark_shadow_root = Path(mark_shadow_base_dir).expanduser()
            mark_shadow_cutoff_date = (
                now - timedelta(days=heatmap_retain_days)
            ).date()
            for relative_root in ("crops", "disagreements"):
                root = mark_shadow_root / relative_root
                try:
                    if not root.is_dir():
                        continue
                    for child in root.iterdir():
                        if child.is_symlink() or not child.is_dir():
                            continue
                        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", child.name):
                            continue
                        try:
                            child_date = datetime.strptime(
                                child.name, "%Y-%m-%d"
                            ).date()
                        except ValueError:
                            continue
                        if child_date < mark_shadow_cutoff_date:
                            mark_shadow_dirs_to_delete.append(child)
                except OSError as exc:
                    stats["mark_shadow_dirs_failed"] += 1
                    logger.warning(
                        "[Cleanup] Failed to scan MARK Shadow directories under %s: %s",
                        root,
                        exc,
                    )

        heatmap_records_to_clear = []
        heatmap_retry_record_ids = set()
        for directory, record_ids in heatmap_records_by_dir.items():
            path = Path(directory)
            try:
                if path.is_dir():
                    shutil.rmtree(path)
                    stats["heatmap_dirs_deleted"] += 1
                elif path.exists():
                    raise OSError("heatmap path is not a directory")
                heatmap_records_to_clear.extend(
                    (record_id, directory) for record_id in record_ids
                )
            except Exception as exc:
                heatmap_retry_record_ids.update(record_ids)
                stats["heatmap_dirs_failed"] += 1
                logger.warning(
                    "[Cleanup] Failed to delete heatmap directory %s: %s",
                    path,
                    exc,
                )

        # 舊版可能已刪除 DB record，因此直接掃描嚴格 YYYYMMDD 日期根目錄。
        for path in heatmap_date_dirs_to_delete:
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                    stats["heatmap_date_dirs_deleted"] += 1
            except Exception as exc:
                stats["heatmap_date_dirs_failed"] += 1
                logger.warning(
                    "[Cleanup] Failed to delete heatmap date directory %s: %s",
                    path,
                    exc,
                )

        for path, original_mtime in within_spec_dirs_to_delete:
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                    stats["within_spec_dirs_deleted"] += 1
            except Exception as exc:
                stats["within_spec_dirs_failed"] += 1
                logger.warning(
                    "[Cleanup] Failed to delete within-spec directory %s: %s",
                    path,
                    exc,
                )
                if path.exists() and not path.is_symlink():
                    try:
                        os.utime(path, (original_mtime, original_mtime))
                    except OSError as restore_exc:
                        logger.warning(
                            "[Cleanup] Failed to restore within-spec directory mtime "
                            "for %s: %s",
                            path,
                            restore_exc,
                        )

        mark_shadow_deleted_dirs = []
        for path in mark_shadow_dirs_to_delete:
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                    mark_shadow_deleted_dirs.append(path.resolve())
                    stats["mark_shadow_dirs_deleted"] += 1
            except Exception as exc:
                stats["mark_shadow_dirs_failed"] += 1
                logger.warning(
                    "[Cleanup] Failed to delete MARK Shadow directory %s: %s",
                    path,
                    exc,
                )

        if mark_shadow_deleted_dirs and mark_shadow_db_path:
            try:
                shadow_db_path = Path(mark_shadow_db_path).expanduser()
                if shadow_db_path.is_file():
                    shadow_root = (
                        Path(mark_shadow_base_dir).expanduser().resolve()
                        if mark_shadow_base_dir
                        else shadow_db_path.parent.resolve()
                    )
                    with sqlite3.connect(str(shadow_db_path), timeout=3) as shadow_conn:
                        shadow_rows = shadow_conn.execute(
                            "SELECT id, crop_path FROM mark_shadow_results "
                            "WHERE crop_path <> ''"
                        ).fetchall()
                        clear_ids = []
                        for row in shadow_rows:
                            crop_path = Path(str(row[1] or "")).expanduser()
                            if not crop_path.is_absolute():
                                crop_path = shadow_root / crop_path
                            try:
                                resolved_crop_path = crop_path.resolve()
                            except OSError:
                                continue
                            if any(
                                resolved_crop_path == deleted_dir
                                or deleted_dir in resolved_crop_path.parents
                                for deleted_dir in mark_shadow_deleted_dirs
                            ):
                                clear_ids.append((int(row[0]),))
                        if clear_ids:
                            shadow_conn.executemany(
                                "UPDATE mark_shadow_results SET crop_path = '' "
                                "WHERE id = ?",
                                clear_ids,
                            )
                            shadow_conn.commit()
                            stats["mark_shadow_paths_cleared"] = len(clear_ids)
            except Exception as exc:
                stats["mark_shadow_paths_clear_failed"] += 1
                logger.warning(
                    "[Cleanup] Failed to clear MARK Shadow crop paths: %s",
                    exc,
                )

        with self._lock:
            conn = self._get_conn()
            try:
                if heatmap_records_to_clear:
                    conn.executemany(
                        """
                        UPDATE inference_records
                        SET heatmap_dir = ''
                        WHERE id = ? AND heatmap_dir = ?
                        """,
                        heatmap_records_to_clear,
                    )

                if heatmap_retry_record_ids:
                    conn.execute(
                        "CREATE TEMP TABLE cleanup_heatmap_retry_ids "
                        "(id INTEGER PRIMARY KEY)"
                    )
                    conn.executemany(
                        "INSERT INTO cleanup_heatmap_retry_ids (id) VALUES (?)",
                        ((record_id,) for record_id in heatmap_retry_record_ids),
                    )

                # scratch_rescue_review belongs to tile_results and must be
                # removed first because its foreign key is not cascading.
                cur = conn.execute("""
                    DELETE FROM scratch_rescue_review
                    WHERE tile_result_id IN (
                        SELECT t.id FROM tile_results t
                        JOIN image_results im ON t.image_result_id = im.id
                        JOIN inference_records ir ON im.record_id = ir.id
                        WHERE ir.created_at < ? OR (
                            (
                                (ir.ai_judgment IN ('OK', 'OK-i', 'OK-s') AND ir.created_at < ?)
                                OR (ir.ai_judgment NOT IN ('OK', 'OK-i', 'OK-s') AND ir.created_at < ?)
                            )
                """ + (
                    " AND ir.id NOT IN (SELECT id FROM cleanup_heatmap_retry_ids)"
                    if heatmap_retry_record_ids else ""
                ) + """
                        )
                    )
                """, (tile_cutoff, ok_cutoff, ng_cutoff))
                stats["scratch_rescue_review_deleted"] = cur.rowcount

                # Step 1: 清除超過 tile_retain_days 的 tile_results
                cur = conn.execute("""
                    DELETE FROM tile_results
                    WHERE image_result_id IN (
                        SELECT im.id FROM image_results im
                        JOIN inference_records ir ON im.record_id = ir.id
                        WHERE ir.created_at < ?
                    )
                """, (tile_cutoff,))
                stats["tile_results_deleted"] = cur.rowcount

                # Step 2: 清除過期 inference_records (cascade 自動刪子表)
                cur = conn.execute("""
                    DELETE FROM inference_records
                    WHERE (
                        ((ai_judgment IN ('OK', 'OK-i', 'OK-s')) AND created_at < ?)
                        OR (ai_judgment NOT IN ('OK', 'OK-i', 'OK-s') AND created_at < ?)
                    )
                """ + (
                    " AND id NOT IN (SELECT id FROM cleanup_heatmap_retry_ids)"
                    if heatmap_retry_record_ids else ""
                ), (ok_cutoff, ng_cutoff))
                stats["inference_records_deleted"] = cur.rowcount

                conn.commit()
            except Exception as e:
                conn.rollback()
                raise
            finally:
                conn.close()

        # Step 3: VACUUM (在鎖外，不阻塞其他操作)
        if vacuum and (stats["tile_results_deleted"] > 0 or stats["inference_records_deleted"] > 0):
            conn = self._get_conn()
            try:
                conn.execute("VACUUM")
            finally:
                conn.close()

        return stats

    def get_ric_comparison(self, batch_id: int = None) -> List[Dict]:
        """
        取得 RIC 比對結果

        邏輯:
        1. 取所有 inference_records
        2. 用 glass_id = pnl_id JOIN ric_records
        3. 找不到 RIC 對應 → RIC 當 OK
        4. MACH_ID 前6碼比對 machine_no
        """
        conn = self._get_conn()
        try:
            # 取所有的記錄，不再限制 machine_judgment != 'OK'
            all_rows = conn.execute(
                """SELECT id, glass_id, machine_no, machine_judgment, ai_judgment, created_at
                   FROM inference_records
                   ORDER BY created_at DESC"""
            ).fetchall()

            # 取 RIC 資料 (指定批次或全部)
            if batch_id:
                ric_rows = conn.execute(
                    "SELECT pnl_id, mach_id, ric_judgment, datastr, timestamp FROM ric_records WHERE batch_id = ?",
                    (batch_id,)
                ).fetchall()
            else:
                ric_rows = conn.execute(
                    "SELECT pnl_id, mach_id, ric_judgment, datastr, timestamp FROM ric_records"
                ).fetchall()

            # 建立 RIC lookup: pnl_id → ric record
            ric_lookup = {}
            for r in ric_rows:
                ric_lookup[r["pnl_id"]] = dict(r)

            results = []
            for row in all_rows:
                rec = dict(row)
                pnl_id = rec["glass_id"]
                machine_no = rec["machine_no"]

                # 查找 RIC 對應
                ric_rec = ric_lookup.get(pnl_id)

                if ric_rec:
                    # MACH_ID 前6碼比對
                    ric_mach = ric_rec.get("mach_id", "")[:6]
                    sys_mach = machine_no[:6] if machine_no else ""
                    if ric_mach and sys_mach and ric_mach != sys_mach:
                        # 機台不匹配，跳過此筆 (或可依需求保留)
                        pass
                    rec["ric_judgment"] = ric_rec["ric_judgment"]
                    rec["ric_datastr"] = ric_rec.get("datastr", "")
                    rec["ric_timestamp"] = ric_rec.get("timestamp", "")
                    rec["ric_found"] = True
                else:
                    # 找不到 RIC → 當 OK
                    rec["ric_judgment"] = "OK"
                    rec["ric_datastr"] = ""
                    rec["ric_timestamp"] = ""
                    rec["ric_found"] = False

                results.append(rec)

            return results
        finally:
            conn.close()

    def get_ric_accuracy_stats(self, batch_id: int = None) -> Dict:
        """
        計算 AOI 及 AI 的準確率、過檢率、漏檢率統計

        Returns:
            {
                "total": 總比對數,
                "aoi_accuracy": AOI 準確率 (AOI 與 RIC 一致比率),
                "ai_accuracy": AI 準確率 (AI 與 RIC 一致比率),
                "aoi_over_rate": AOI 過檢率 (AOI NG, RIC OK),
                "aoi_miss_rate": AOI 漏檢率 (AOI OK, RIC NG),
                "ai_over_rate": AI 過檢率 (AI NG, RIC OK),
                "ai_miss_rate": AI 漏檢率 (AI OK, RIC NG),
                "ric_ng_total": RIC NG 總數,
                ...
            }
        """
        comparisons = self.get_ric_comparison(batch_id)

        empty_result = {
            "total": 0,
            "aoi_accuracy": 0, "ai_accuracy": 0,
            "aoi_ng_correct": 0, "ai_correct": 0,
            "aoi_over": 0, "aoi_over_rate": 0,
            "aoi_miss": 0, "aoi_miss_rate": 0,
            "ai_over": 0, "ai_over_rate": 0, "ai_ng_count": 0,
            "ai_miss": 0, "ai_miss_rate": 0,
            "by_day": [], "by_machine": [], "details": [],
        }

        if not comparisons:
            return empty_result

        total = len(comparisons)
        aoi_correct_count = 0
        ai_correct_count = 0
        ai_ng_count = 0     
        ai_over = 0         
        ai_miss = 0         

        day_stats = {}   
        mach_stats = {}  

        for rec in comparisons:
            ric_j = rec["ric_judgment"]
            ai_j = "OK" if rec["ai_judgment"] in ("OK", "OK-i", "OK-s") else "NG"
            aoi_j = "OK" if rec["machine_judgment"] == "OK" else "NG"

            # AOI 準確率: AOI 判定與 RIC 一致
            if aoi_j == ric_j:
                aoi_correct_count += 1
            
            # AI 準確率: AI 判定與 RIC 一致
            if ai_j == ric_j:
                ai_correct_count += 1

            # AI 過檢/漏檢
            if ai_j == "NG":
                ai_ng_count += 1
                if ric_j == "OK":
                    ai_over += 1
            else:  # AI OK
                if ric_j == "NG":
                    ai_miss += 1

            # 按日統計
            date_str = rec["created_at"][:10] if rec.get("created_at") else "unknown"
            if date_str not in day_stats:
                day_stats[date_str] = {"total": 0, "aoi_correct": 0, "ai_correct": 0}
            day_stats[date_str]["total"] += 1
            if aoi_j == ric_j:
                day_stats[date_str]["aoi_correct"] += 1
            if ai_j == ric_j:
                day_stats[date_str]["ai_correct"] += 1

            # 按機台統計
            machine = rec.get("machine_no", "unknown")
            if machine not in mach_stats:
                mach_stats[machine] = {"total": 0, "aoi_correct": 0, "ai_correct": 0}
            mach_stats[machine]["total"] += 1
            if aoi_j == ric_j:
                mach_stats[machine]["aoi_correct"] += 1
            if ai_j == ric_j:
                mach_stats[machine]["ai_correct"] += 1

        aoi_accuracy = (aoi_correct_count / total * 100) if total > 0 else 0
        ai_accuracy = (ai_correct_count / total * 100) if total > 0 else 0

        # AOI 過檢與漏檢
        aoi_ng_count = 0
        aoi_over = 0
        aoi_miss = 0
        ric_ng_total = 0

        for rec in comparisons:
            ric_j = rec["ric_judgment"]
            aoi_j = "OK" if rec["machine_judgment"] == "OK" else "NG"
            
            if aoi_j == "NG":
                aoi_ng_count += 1
                if ric_j == "OK":
                    aoi_over += 1
            else:
                if ric_j == "NG":
                    aoi_miss += 1
                    
            if ric_j == "NG":
                ric_ng_total += 1
                
        aoi_over_rate = round((aoi_over / total * 100), 2) if total > 0 else 0
        aoi_miss_rate = round((aoi_miss / total * 100), 2) if total > 0 else 0

        # AI 過檢率 / 漏檢率
        ai_over_rate = round(ai_over / total * 100, 2) if total > 0 else 0
        ai_miss_rate = round(ai_miss / total * 100, 2) if total > 0 else 0

        by_day = []
        for date_str in sorted(day_stats.keys()):
            s = day_stats[date_str]
            by_day.append({
                "date": date_str,
                "total": s["total"],
                "aoi_acc": round(s["aoi_correct"] / s["total"] * 100, 2) if s["total"] > 0 else 0,
                "ai_acc": round(s["ai_correct"] / s["total"] * 100, 2) if s["total"] > 0 else 0,
            })

        by_machine = []
        for machine in sorted(mach_stats.keys()):
            s = mach_stats[machine]
            by_machine.append({
                "machine": machine,
                "total": s["total"],
                "aoi_acc": round(s["aoi_correct"] / s["total"] * 100, 2) if s["total"] > 0 else 0,
                "ai_acc": round(s["ai_correct"] / s["total"] * 100, 2) if s["total"] > 0 else 0,
            })

        return {
            "total": total,
            "aoi_accuracy": round(aoi_accuracy, 2),
            "ai_accuracy": round(ai_accuracy, 2),
            "aoi_ng_correct": aoi_correct_count,
            "ai_correct": ai_correct_count,
            # 過檢/漏檢
            "aoi_over": aoi_over,
            "aoi_over_rate": aoi_over_rate,
            "aoi_miss": aoi_miss,
            "aoi_miss_rate": aoi_miss_rate,
            "aoi_ng_count": aoi_ng_count,
            "ai_ng_count": ai_ng_count,
            "ai_over": ai_over,
            "ai_over_rate": ai_over_rate,
            "ai_miss": ai_miss,
            "ai_miss_rate": ai_miss_rate,
            "ric_ng_total": ric_ng_total,
            "by_day": by_day,
            "by_machine": by_machine,
            "details": comparisons,
        }

    def get_first_inference_request_time(self) -> Optional[str]:
        """取得這台 PC 推論歷史中最早的請求時間，包含毫秒。"""
        conn = self._get_conn()
        try:
            # 有效時間的範圍查詢沿用 datetime(request_time) 索引，只需比較最早一秒內的毫秒。
            row = conn.execute("""
                SELECT strftime('%Y-%m-%d %H:%M:%f', request_time)
                FROM inference_statistics_history
                WHERE datetime(request_time) > ''
                  AND request_time GLOB '????-??-??*'
                ORDER BY datetime(request_time), julianday(request_time)
                LIMIT 1
            """).fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def get_first_inference_by_machine(self) -> List[Dict[str, Any]]:
        """依機台編號取得各自最早與最後一次推論請求時間，供看板區分整機複製遺留紀錄。"""
        conn = self._get_conn()
        try:
            rows = conn.execute("""
                SELECT
                    TRIM(COALESCE(machine_no, '')) AS machine_no,
                    MIN(strftime('%Y-%m-%d %H:%M:%f', request_time)) AS first_request_time,
                    MAX(strftime('%Y-%m-%d %H:%M:%f', request_time)) AS last_request_time,
                    COUNT(*) AS count
                FROM inference_statistics_history
                WHERE datetime(request_time) > ''
                  AND request_time GLOB '????-??-??*'
                GROUP BY TRIM(COALESCE(machine_no, ''))
                ORDER BY last_request_time DESC, first_request_time ASC, machine_no ASC
            """).fetchall()
            return [
                {
                    "machine_no": row["machine_no"],
                    "first_request_time": row["first_request_time"],
                    "last_request_time": row["last_request_time"],
                    "count": int(row["count"]),
                }
                for row in rows
            ]
        finally:
            conn.close()

    def get_inference_stats(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Dict:
        """
        取得獨立保存的歷史推論統計（不受推論明細保留期限影響）。

        Args:
            start_date: 起始日期 YYYY-MM-DD（含）
            end_date: 結束日期 YYYY-MM-DD（含）
        """
        if start_date and not _DATE_RE.match(start_date):
            return {"success": False, "error": f"Invalid start_date format: {start_date}"}
        if end_date and not _DATE_RE.match(end_date):
            return {"success": False, "error": f"Invalid end_date format: {end_date}"}

        conn = self._get_conn()
        try:
            # All cards and charts must describe the same committed snapshot,
            # even while inference saves or reruns are updating the history.
            conn.execute("BEGIN")
            history = dict(conn.execute("""
                SELECT initialized_at FROM inference_statistics_metadata
                WHERE singleton = 1
            """).fetchone())
            # 建立日期篩選條件
            where_clauses = []
            params = []
            if start_date:
                where_clauses.append("datetime(request_time) >= datetime(?)")
                params.append(_factory_day_start_ts(start_date))
            if end_date:
                where_clauses.append("datetime(request_time) < datetime(?)")
                params.append(_factory_day_end_ts(end_date))
            where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

            _aoi_ng = self._AOI_NG_COND
            _ai_ng = self._AI_NG_COND
            _err_all = self._ERR_COND
            _hy = "ai_judgment LIKE 'ERR:HY%'"
            _err = f"({_err_all}) AND NOT ({_hy})"

            # ── 1. Summary + Cross Matrix (single SQL aggregate) ──
            summary_row = conn.execute(
                f"""SELECT COUNT(*) as total,
                           SUM(CASE WHEN {_aoi_ng} THEN 1 ELSE 0 END) as aoi_ng,
                           SUM(CASE WHEN {_ai_ng} THEN 1 ELSE 0 END) as ai_ng,
                           SUM(CASE WHEN ({_aoi_ng}) AND (ai_judgment IN ('OK', 'OK-i', 'OK-s')) THEN 1 ELSE 0 END) as ai_revival,
                           SUM(CASE WHEN {_err} THEN 1 ELSE 0 END) as err_count,
                           SUM(CASE WHEN {_hy} THEN 1 ELSE 0 END) as hy_count,
                           SUM(CASE WHEN NOT ({_aoi_ng}) AND NOT ({_ai_ng}) AND NOT ({_err_all}) THEN 1 ELSE 0 END) as ok_ok,
                           SUM(CASE WHEN ({_aoi_ng}) AND NOT ({_ai_ng}) AND NOT ({_err_all}) THEN 1 ELSE 0 END) as ng_ok,
                           SUM(CASE WHEN NOT ({_aoi_ng}) AND ({_ai_ng}) AND NOT ({_err_all}) THEN 1 ELSE 0 END) as ok_ng,
                           SUM(CASE WHEN ({_aoi_ng}) AND ({_ai_ng}) AND NOT ({_err_all}) THEN 1 ELSE 0 END) as ng_ng
                    FROM inference_statistics_history{where_sql}""",
                params
            ).fetchone()
            s = dict(summary_row)
            total = s["total"] or 0

            # ── 2. 每日趨勢 ──
            daily_rows = conn.execute(
                f"""SELECT DATE(datetime(request_time), '-7 hours', '-30 minutes') as date,
                           COUNT(*) as total,
                           SUM(CASE WHEN {_aoi_ng} THEN 1 ELSE 0 END) as aoi_ng,
                           SUM(CASE WHEN {_ai_ng} THEN 1 ELSE 0 END) as ai_ng,
                           SUM(CASE WHEN {_err} THEN 1 ELSE 0 END) as err,
                           SUM(CASE WHEN {_hy} THEN 1 ELSE 0 END) as hy
                    FROM inference_statistics_history{where_sql}
                    GROUP BY DATE(datetime(request_time), '-7 hours', '-30 minutes')
                    ORDER BY date""",
                params
            ).fetchall()
            daily_trend = [dict(r) for r in daily_rows]

            client_where_clauses = ["COALESCE(NULLIF(TRIM(c.result_eqp), ''), 'OK') != 'OK'"]
            client_params = []
            if start_date:
                client_where_clauses.append("datetime(c.time_stamp) >= datetime(?)")
                client_params.append(_factory_day_start_ts(start_date))
            if end_date:
                client_where_clauses.append("datetime(c.time_stamp) < datetime(?)")
                client_params.append(_factory_day_end_ts(end_date))
            client_where_sql = " WHERE " + " AND ".join(client_where_clauses)
            counted_ai_miss_categories = {"threshold_high", "dust_misfilter"}
            client_rows = conn.execute(
                f"""SELECT DATE(datetime(c.time_stamp), '-7 hours', '-30 minutes') as date,
                           c.result_ai,
                           c.datastr,
                           mr.category as review_category
                    FROM client_accuracy_records c
                    LEFT JOIN miss_review mr ON mr.client_record_id = c.id
                    {client_where_sql}""",
                client_params
            ).fetchall()
            ai_miss_by_day = {}
            for row in client_rows:
                day = row["date"]
                if not day:
                    continue
                stats = ai_miss_by_day.setdefault(day, {"total": 0, "ai_miss": 0})
                stats["total"] += 1
                ai = (row["result_ai"] or "OK").strip()
                if ai in {"OK-i", "OK-s"}:
                    ai = "OK"
                if (
                    ai == "OK"
                    and self.parse_ric_judgment(row["datastr"] or "") == "NG"
                    and row["review_category"] in counted_ai_miss_categories
                ):
                    stats["ai_miss"] += 1
            for row in daily_trend:
                miss_stats = ai_miss_by_day.get(row["date"], {"total": 0, "ai_miss": 0})
                row["ai_miss"] = miss_stats["ai_miss"]
                row["ai_miss_total"] = miss_stats["total"]
                row["ai_miss_rate"] = (
                    round(miss_stats["ai_miss"] * 100.0 / miss_stats["total"], 2)
                    if miss_stats["total"] > 0 else None
                )

            # ── 3. 機台統計 ──
            machine_rows = conn.execute(
                f"""SELECT machine_no as machine,
                           COUNT(*) as total,
                           ROUND(SUM(CASE WHEN {_aoi_ng} THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as aoi_ng_rate,
                           ROUND(SUM(CASE WHEN {_ai_ng} THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as ai_ng_rate
                    FROM inference_statistics_history{where_sql}
                    GROUP BY machine_no
                    ORDER BY total DESC""",
                params
            ).fetchall()
            by_machine = [dict(r) for r in machine_rows]

            # ── 4. 產品型號統計 ──
            model_rows = conn.execute(
                f"""SELECT model_id as model, COUNT(*) as total
                    FROM inference_statistics_history{where_sql}
                    GROUP BY model_id
                    ORDER BY total DESC""",
                params
            ).fetchall()
            by_model = [dict(r) for r in model_rows]

            # ── 5. ERR 類型 (SQL GROUP BY) ──
            err_where = f" WHERE {_err}" if not where_clauses else where_sql + f" AND {_err}"
            err_rows = conn.execute(
                f"""SELECT ai_judgment, error_message
                    FROM inference_statistics_history{err_where}""",
                params
            ).fetchall()
            err_type_counts = {}
            for row in err_rows:
                error_type = _normalize_inference_error_type(row["ai_judgment"], row["error_message"])
                err_type_counts[error_type] = err_type_counts.get(error_type, 0) + 1
            err_types = [
                {"type": error_type, "count": count}
                for error_type, count in sorted(
                    err_type_counts.items(), key=lambda item: (-item[1], item[0])
                )
            ]

            return {
                "success": True,
                "history": history,
                "summary": {
                    "total": total,
                    "aoi_ng": s["aoi_ng"] or 0,
                    "ai_ng": s["ai_ng"] or 0,
                    "ai_revival": s["ai_revival"] or 0,
                    "err_count": s["err_count"] or 0,
                    "hy_count": s["hy_count"] or 0,
                },
                "daily_trend": daily_trend,
                "by_machine": by_machine,
                "by_model": by_model,
                "err_types": err_types,
                "cross_matrix": {
                    "ok_ok": s["ok_ok"] or 0,
                    "ng_ok": s["ng_ok"] or 0,
                    "ok_ng": s["ok_ng"] or 0,
                    "ng_ng": s["ng_ng"] or 0,
                },
            }
        finally:
            conn.close()

    def get_mes_comparison_records(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        ignore_aoi_ok: bool = False,
        panel_id: Optional[str] = None,
    ) -> list:
        """取得 Report 數據比對使用的 AI 推論紀錄。"""
        if start_date and not _DATE_RE.match(start_date):
            raise ValueError(f"Invalid start_date format: {start_date}")
        if end_date and not _DATE_RE.match(end_date):
            raise ValueError(f"Invalid end_date format: {end_date}")

        where_clauses = []
        params = []
        if start_date:
            where_clauses.append("datetime(request_time) >= datetime(?)")
            params.append(_factory_day_start_ts(start_date))
        if end_date:
            where_clauses.append("datetime(request_time) < datetime(?)")
            params.append(_factory_day_end_ts(end_date))
        if ignore_aoi_ok:
            where_clauses.append("UPPER(TRIM(COALESCE(machine_judgment, ''))) != 'OK'")
        if panel_id and panel_id.strip():
            where_clauses.append("UPPER(TRIM(COALESCE(glass_id, ''))) LIKE UPPER(?)")
            params.append(f"%{panel_id.strip()}%")
        where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        table_source = "inference_records"
        if start_date and end_date:
            range_days = (
                datetime.strptime(end_date, "%Y-%m-%d")
                - datetime.strptime(start_date, "%Y-%m-%d")
            ).days + 1
            if range_days >= _MES_COMPARISON_FULL_SCAN_DAYS:
                table_source += " NOT INDEXED"

        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"""SELECT id, glass_id, model_id, machine_no, ai_judgment,
                           image_dir, request_time, aoi_machine_coords
                    FROM {table_source}{where_sql}
                    ORDER BY datetime(request_time) DESC, id DESC""",
                params,
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_mes_comparison_record(self, record_id: int) -> Optional[dict]:
        """依本地推論紀錄 ID 取得 MES 完整資料查詢條件。"""
        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT id, glass_id, model_id, machine_no, ai_judgment,
                          image_dir, request_time
                   FROM inference_records
                   WHERE id = ?""",
                (record_id,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_mes_review_aoi_candidates(
        self,
        inference_record_id: int,
        tile_result_id: Optional[int] = None,
    ) -> List[Dict]:
        """取得一筆 Report 比對紀錄下，由 AOI 座標產生的候選 tile。"""
        conditions = ["ir.id = ?", "t.is_aoi_coord = 1"]
        params: List[Any] = [int(inference_record_id)]
        if tile_result_id is not None:
            conditions.append("t.id = ?")
            params.append(int(tile_result_id))

        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"""SELECT
                        ir.id AS inference_record_id,
                        ir.glass_id, ir.model_id, ir.machine_no,
                        ir.machine_judgment, ir.ai_judgment,
                        ir.request_time, ir.aoi_machine_coords,
                        im.id AS image_result_id,
                        im.image_path, im.image_name,
                        im.image_width, im.image_height,
                        im.is_ng AS image_is_ng,
                        im.is_bomb AS image_is_bomb,
                        t.id AS tile_result_id, t.tile_id,
                        t.x AS tile_x, t.y AS tile_y,
                        t.width AS tile_w, t.height AS tile_h,
                        t.score AS ai_score, t.is_anomaly,
                        t.is_dust, t.is_bomb, t.is_exclude_zone,
                        t.peak_x, t.peak_y, t.zone,
                        t.aoi_defect_code,
                        t.aoi_product_x, t.aoi_product_y,
                        t.aoi_image_x, t.aoi_image_y,
                        EXISTS (
                            SELECT 1
                              FROM ng_validation_samples s
                             WHERE s.tile_result_id = t.id
                               AND s.status = 'confirmed'
                        ) AS is_selected
                    FROM tile_results t
                    JOIN image_results im ON im.id = t.image_result_id
                    JOIN inference_records ir ON ir.id = im.record_id
                    WHERE {" AND ".join(conditions)}
                    ORDER BY
                        t.aoi_product_y, t.aoi_product_x,
                        im.id, t.score DESC, t.id""",
                params,
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_mes_review_aoi_candidate(self, tile_result_id: int) -> Optional[Dict]:
        conn = self._get_conn()
        try:
            owner = conn.execute(
                """SELECT im.record_id
                     FROM tile_results t
                     JOIN image_results im ON im.id = t.image_result_id
                    WHERE t.id = ? AND t.is_aoi_coord = 1""",
                (int(tile_result_id),),
            ).fetchone()
        finally:
            conn.close()
        if not owner:
            return None
        rows = self.get_mes_review_aoi_candidates(
            int(owner["record_id"]),
            tile_result_id=int(tile_result_id),
        )
        return rows[0] if rows else None

    def get_scratch_sample_classification(self, tile_result_id: int) -> Optional[Dict]:
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM scratch_sample_classifications WHERE tile_result_id = ?",
                (int(tile_result_id),),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def set_scratch_sample_classification(self, tile_result_id: int, sample_id: str = "", center_ip: str = ""):
        with self._lock:
            conn = self._get_conn()
            try:
                if sample_id:
                    conn.execute(
                        "INSERT OR REPLACE INTO scratch_sample_classifications "
                        "(tile_result_id, sample_id, center_ip) VALUES (?, ?, ?)",
                        (int(tile_result_id), sample_id, center_ip),
                    )
                else:
                    conn.execute("DELETE FROM scratch_sample_classifications WHERE tile_result_id = ?",
                                 (int(tile_result_id),))
                conn.commit()
            finally:
                conn.close()

    def get_mes_comparison_reviews(
        self,
        inference_record_ids: Optional[List[int]] = None,
    ) -> List[Dict]:
        """取得 Report 比對人工 Review，附目前有效 NG 樣本數。"""
        normalized_ids = sorted({
            int(value) for value in (inference_record_ids or [])
            if value is not None
        })
        conn = self._get_conn()
        try:
            def _fetch(where_sql: str = "", params: Optional[List[Any]] = None):
                return conn.execute(
                    f"""SELECT r.*,
                               (SELECT COUNT(*)
                                  FROM ng_validation_samples s
                                 WHERE s.review_id = r.id
                                   AND s.status = 'confirmed') AS ng_sample_count
                          FROM mes_comparison_review r
                          {where_sql}
                          ORDER BY r.updated_at DESC, r.id DESC""",
                    params or [],
                ).fetchall()

            if not normalized_ids:
                rows = _fetch()
            else:
                rows = []
                for offset in range(0, len(normalized_ids), 800):
                    chunk = normalized_ids[offset:offset + 800]
                    placeholders = ",".join("?" for _ in chunk)
                    rows.extend(_fetch(
                        f"WHERE r.inference_record_id IN ({placeholders})",
                        chunk,
                    ))
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_mes_comparison_review(self, inference_record_id: int) -> Optional[Dict]:
        rows = self.get_mes_comparison_reviews([int(inference_record_id)])
        return rows[0] if rows else None

    def save_mes_comparison_review(
        self,
        *,
        inference_record_id: int,
        glass_id: str,
        model_id: str,
        machine_no: str,
        request_time: str,
        ai_judgment: str,
        mes_judgment: str,
        review_type: str,
        category: str,
        note: str = "",
        reviewer: str = "",
        confirmed_ng: bool = False,
        samples: Optional[List[Dict]] = None,
    ) -> Dict:
        """UPSERT 人工 Review，並同步該 Review 選取的 NG 驗證樣本。"""
        review_type = str(review_type or "").strip()
        category = str(category or "").strip()
        valid_categories = self.VALID_MES_REVIEW_CATEGORIES.get(review_type)
        if valid_categories is None:
            raise ValueError(f"Invalid review type: {review_type}")
        if category not in valid_categories:
            raise ValueError(f"Invalid category for {review_type}: {category}")

        sample_rows = list(samples or [])
        if confirmed_ng and not sample_rows:
            raise ValueError("confirmed_ng requires at least one AOI sample")
        if not confirmed_ng:
            sample_rows = []

        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute(
                    """INSERT INTO mes_comparison_review
                       (inference_record_id, glass_id, model_id, machine_no,
                        request_time, ai_judgment, mes_judgment,
                        review_type, category, note, reviewer, confirmed_ng)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(inference_record_id)
                       DO UPDATE SET
                           glass_id = excluded.glass_id,
                           model_id = excluded.model_id,
                           machine_no = excluded.machine_no,
                           request_time = excluded.request_time,
                           ai_judgment = excluded.ai_judgment,
                           mes_judgment = excluded.mes_judgment,
                           review_type = excluded.review_type,
                           category = excluded.category,
                           note = excluded.note,
                           reviewer = excluded.reviewer,
                           confirmed_ng = excluded.confirmed_ng,
                           updated_at = datetime('now', 'localtime')""",
                    (
                        int(inference_record_id),
                        str(glass_id or ""),
                        str(model_id or ""),
                        str(machine_no or ""),
                        str(request_time or ""),
                        str(ai_judgment or ""),
                        str(mes_judgment or ""),
                        review_type,
                        category,
                        str(note or ""),
                        str(reviewer or ""),
                        int(bool(confirmed_ng)),
                    ),
                )
                review_id = conn.execute(
                    """SELECT id FROM mes_comparison_review
                       WHERE inference_record_id = ?""",
                    (int(inference_record_id),),
                ).fetchone()["id"]

                conn.execute(
                    """UPDATE ng_validation_samples
                       SET status = 'removed',
                           updated_at = datetime('now', 'localtime')
                       WHERE review_id = ?""",
                    (review_id,),
                )

                for sample in sample_rows:
                    # A tile may first be collected directly from /record/<id>.
                    # Once a formal Review confirms it, keep only the Review row active.
                    conn.execute(
                        """UPDATE ng_validation_samples
                           SET status = 'removed',
                               updated_at = datetime('now', 'localtime')
                           WHERE sample_source = 'inference_record'
                             AND tile_result_id = ?
                             AND status = 'confirmed'""",
                        (int(sample["tile_result_id"]),),
                    )
                    conn.execute(
                        """INSERT INTO ng_validation_samples
                           (review_id, inference_record_id, tile_result_id,
                            image_result_id, glass_id, model_id, machine_no,
                            request_time, image_name, source_image_path,
                            lighting, zone, aoi_defect_code,
                            aoi_product_x, aoi_product_y,
                            aoi_image_x, aoi_image_y,
                            tile_x, tile_y, tile_w, tile_h,
                            ai_score, crop_path, status)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                                   ?, ?, ?, ?, ?, ?, ?, ?, ?, 'confirmed')
                           ON CONFLICT(review_id, tile_result_id)
                           DO UPDATE SET
                               image_result_id = excluded.image_result_id,
                               glass_id = excluded.glass_id,
                               model_id = excluded.model_id,
                               machine_no = excluded.machine_no,
                               request_time = excluded.request_time,
                               image_name = excluded.image_name,
                               source_image_path = excluded.source_image_path,
                               lighting = excluded.lighting,
                               zone = excluded.zone,
                               aoi_defect_code = excluded.aoi_defect_code,
                               aoi_product_x = excluded.aoi_product_x,
                               aoi_product_y = excluded.aoi_product_y,
                               aoi_image_x = excluded.aoi_image_x,
                               aoi_image_y = excluded.aoi_image_y,
                               tile_x = excluded.tile_x,
                               tile_y = excluded.tile_y,
                               tile_w = excluded.tile_w,
                               tile_h = excluded.tile_h,
                               ai_score = excluded.ai_score,
                               crop_path = excluded.crop_path,
                               status = 'confirmed',
                               updated_at = datetime('now', 'localtime')""",
                        (
                            review_id,
                            int(inference_record_id),
                            int(sample["tile_result_id"]),
                            int(sample["image_result_id"]),
                            str(glass_id or ""),
                            str(model_id or ""),
                            str(machine_no or ""),
                            str(request_time or ""),
                            str(sample.get("image_name") or ""),
                            str(sample.get("source_image_path") or ""),
                            str(sample.get("lighting") or ""),
                            str(sample.get("zone") or ""),
                            str(sample.get("aoi_defect_code") or ""),
                            int(sample.get("aoi_product_x", -1)),
                            int(sample.get("aoi_product_y", -1)),
                            int(sample.get("aoi_image_x", -1)),
                            int(sample.get("aoi_image_y", -1)),
                            int(sample.get("tile_x", 0)),
                            int(sample.get("tile_y", 0)),
                            int(sample.get("tile_w", 0)),
                            int(sample.get("tile_h", 0)),
                            float(sample.get("ai_score", 0.0)),
                            str(sample.get("crop_path") or ""),
                        ),
                    )

                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

        return self.get_mes_comparison_review(int(inference_record_id))

    def delete_mes_comparison_review(self, inference_record_id: int) -> bool:
        """移除 Review 並停用其 NG 樣本；crop 保留供稽核與復原。"""
        with self._lock:
            conn = self._get_conn()
            try:
                row = conn.execute(
                    """SELECT id FROM mes_comparison_review
                       WHERE inference_record_id = ?""",
                    (int(inference_record_id),),
                ).fetchone()
                if not row:
                    return False
                conn.execute(
                    """UPDATE ng_validation_samples
                       SET status = 'removed',
                           updated_at = datetime('now', 'localtime')
                       WHERE review_id = ?""",
                    (row["id"],),
                )
                conn.execute(
                    """DELETE FROM mes_comparison_review
                       WHERE inference_record_id = ?""",
                    (int(inference_record_id),),
                )
                conn.commit()
                return True
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def list_ng_validation_samples(
        self,
        *,
        machine_no: str = "",
        model_id: str = "",
        lighting: str = "",
        zone: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> Tuple[List[Dict], int]:
        where = ["s.status = 'confirmed'"]
        params: List[Any] = []
        for column, value in (
            ("s.machine_no", machine_no),
            ("s.model_id", model_id),
            ("s.lighting", lighting),
            ("s.zone", zone),
        ):
            if str(value or "").strip():
                normalized = str(value).strip()
                if column == "s.model_id" and normalized == "__unassigned__":
                    where.append("TRIM(COALESCE(s.model_id, '')) = ''")
                else:
                    where.append(f"{column} = ?")
                    params.append(normalized)
        where_sql = " AND ".join(where)
        limit = max(1, min(int(limit), 1000))
        offset = max(0, int(offset))

        conn = self._get_conn()
        try:
            total = conn.execute(
                f"""SELECT COUNT(*) FROM ng_validation_samples s
                    WHERE {where_sql}""",
                params,
            ).fetchone()[0]
            rows = conn.execute(
                f"""SELECT s.*, r.review_type, r.category,
                           r.note, r.reviewer, r.updated_at AS reviewed_at
                      FROM ng_validation_samples s
                      LEFT JOIN mes_comparison_review r ON r.id = s.review_id
                     WHERE {where_sql}
                     ORDER BY s.created_at DESC, s.id DESC
                     LIMIT ? OFFSET ?""",
                params + [limit, offset],
            ).fetchall()
            return [dict(row) for row in rows], int(total)
        finally:
            conn.close()

    def list_training_bomb_validation_samples(
        self,
        *,
        machine_id: str,
        lightings: Optional[Tuple[str, ...]] = None,
    ) -> List[Dict]:
        """Return reusable AOI bomb crops saved by an earlier training job."""
        machine_id = str(machine_id or "").strip()
        if not machine_id:
            return []
        clean_lightings = tuple(dict.fromkeys(
            str(lighting or "").strip().upper()
            for lighting in (lightings or ())
            if str(lighting or "").strip()
            and str(lighting or "").strip().upper() != "B0F00000"
        ))
        if lightings is not None and not clean_lightings:
            return []

        where = [
            "status = 'confirmed'",
            "sample_source = 'training_bomb'",
            "model_id = ?",
        ]
        params: List[Any] = [machine_id]
        if clean_lightings:
            where.append(
                "lighting IN (" + ",".join("?" for _ in clean_lightings) + ")"
            )
            params.extend(clean_lightings)

        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"""SELECT *
                      FROM ng_validation_samples
                     WHERE {' AND '.join(where)}
                     ORDER BY lighting, created_at DESC, id DESC""",
                params,
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_confirmed_ng_validation_sample_for_tile(
        self,
        tile_result_id: int,
    ) -> Optional[Dict]:
        """Return an active NG sample already linked to an inference tile."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT * FROM ng_validation_samples
                   WHERE tile_result_id = ? AND status = 'confirmed'
                   ORDER BY CASE sample_source
                                WHEN 'manual_review' THEN 0
                                WHEN 'inference_record' THEN 1
                                ELSE 2
                            END,
                            id DESC
                   LIMIT 1""",
                (int(tile_result_id),),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def save_inference_record_ng_validation_sample(
        self,
        record: Dict,
        sample: Dict,
    ) -> Dict:
        """Persist one tile manually added from the inference-record page."""
        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute(
                    """INSERT INTO ng_validation_samples
                       (review_id, inference_record_id, tile_result_id,
                        image_result_id, glass_id, model_id, machine_no,
                        request_time, image_name, source_image_path,
                        lighting, zone, aoi_defect_code,
                        aoi_product_x, aoi_product_y,
                        aoi_image_x, aoi_image_y,
                        tile_x, tile_y, tile_w, tile_h,
                        ai_score, crop_path, sample_source, status)
                       VALUES (-1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                               ?, ?, ?, ?, ?, ?, ?, ?, 'inference_record', 'confirmed')
                       ON CONFLICT(review_id, tile_result_id)
                       DO UPDATE SET
                           inference_record_id = excluded.inference_record_id,
                           image_result_id = excluded.image_result_id,
                           glass_id = excluded.glass_id,
                           model_id = excluded.model_id,
                           machine_no = excluded.machine_no,
                           request_time = excluded.request_time,
                           image_name = excluded.image_name,
                           source_image_path = excluded.source_image_path,
                           lighting = excluded.lighting,
                           zone = excluded.zone,
                           aoi_defect_code = excluded.aoi_defect_code,
                           aoi_product_x = excluded.aoi_product_x,
                           aoi_product_y = excluded.aoi_product_y,
                           aoi_image_x = excluded.aoi_image_x,
                           aoi_image_y = excluded.aoi_image_y,
                           tile_x = excluded.tile_x,
                           tile_y = excluded.tile_y,
                           tile_w = excluded.tile_w,
                           tile_h = excluded.tile_h,
                           ai_score = excluded.ai_score,
                           crop_path = excluded.crop_path,
                           sample_source = 'inference_record',
                           status = 'confirmed',
                           updated_at = datetime('now', 'localtime')""",
                    (
                        int(record["id"]),
                        int(sample["tile_result_id"]),
                        int(sample["image_result_id"]),
                        str(record.get("glass_id") or ""),
                        str(record.get("model_id") or ""),
                        str(record.get("machine_no") or ""),
                        str(record.get("request_time") or ""),
                        str(sample.get("image_name") or ""),
                        str(sample.get("source_image_path") or ""),
                        str(sample.get("lighting") or ""),
                        str(sample.get("zone") or ""),
                        str(sample.get("aoi_defect_code") or ""),
                        int(sample.get("aoi_product_x", -1)),
                        int(sample.get("aoi_product_y", -1)),
                        int(sample.get("aoi_image_x", -1)),
                        int(sample.get("aoi_image_y", -1)),
                        int(sample.get("tile_x", 0)),
                        int(sample.get("tile_y", 0)),
                        int(sample.get("tile_w", 0)),
                        int(sample.get("tile_h", 0)),
                        float(sample.get("ai_score", 0.0)),
                        str(sample.get("crop_path") or ""),
                    ),
                )
                row = conn.execute(
                    """SELECT * FROM ng_validation_samples
                       WHERE review_id = -1 AND tile_result_id = ?""",
                    (int(sample["tile_result_id"]),),
                ).fetchone()
                conn.commit()
                return dict(row)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def save_training_bomb_validation_samples(self, samples: List[Dict]) -> int:
        """Persist training AOI bomb crops in the existing NG validation DB.

        ``review_id=0`` and a deterministic negative ``tile_result_id`` reserve
        a namespace for system-generated samples without creating a fake human
        MES review. Source IDs remain snapshots, matching the table contract.
        """
        sample_rows = list(samples or [])
        if not sample_rows:
            return 0

        with self._lock:
            conn = self._get_conn()
            try:
                for sample in sample_rows:
                    image_result_id = int(sample["image_result_id"])
                    coord_index = max(0, int(sample.get("coord_index") or 0))
                    synthetic_tile_result_id = -(
                        image_result_id * 1_000_000 + coord_index + 1
                    )
                    conn.execute(
                        """INSERT INTO ng_validation_samples
                           (review_id, inference_record_id, tile_result_id,
                            image_result_id, glass_id, model_id, machine_no,
                            request_time, image_name, source_image_path,
                            lighting, zone, aoi_defect_code,
                            aoi_product_x, aoi_product_y,
                            aoi_image_x, aoi_image_y,
                            tile_x, tile_y, tile_w, tile_h,
                            ai_score, crop_path, sample_source, status)
                           VALUES (0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                                   ?, ?, ?, ?, ?, ?, 0.0, ?, 'training_bomb', 'confirmed')
                           ON CONFLICT(review_id, tile_result_id)
                           DO UPDATE SET
                               inference_record_id = excluded.inference_record_id,
                               image_result_id = excluded.image_result_id,
                               glass_id = excluded.glass_id,
                               model_id = excluded.model_id,
                               machine_no = excluded.machine_no,
                               request_time = excluded.request_time,
                               image_name = excluded.image_name,
                               source_image_path = excluded.source_image_path,
                               lighting = excluded.lighting,
                               zone = excluded.zone,
                               aoi_defect_code = excluded.aoi_defect_code,
                               aoi_product_x = excluded.aoi_product_x,
                               aoi_product_y = excluded.aoi_product_y,
                               aoi_image_x = excluded.aoi_image_x,
                               aoi_image_y = excluded.aoi_image_y,
                               tile_x = excluded.tile_x,
                               tile_y = excluded.tile_y,
                               tile_w = excluded.tile_w,
                               tile_h = excluded.tile_h,
                               crop_path = excluded.crop_path,
                               sample_source = 'training_bomb',
                               status = 'confirmed',
                               updated_at = datetime('now', 'localtime')""",
                        (
                            int(sample["inference_record_id"]),
                            synthetic_tile_result_id,
                            image_result_id,
                            str(sample.get("glass_id") or ""),
                            str(sample.get("model_id") or ""),
                            str(sample.get("machine_no") or ""),
                            str(sample.get("request_time") or ""),
                            str(sample.get("image_name") or ""),
                            str(sample.get("source_image_path") or ""),
                            str(sample.get("lighting") or ""),
                            str(sample.get("zone") or ""),
                            "CLIENT_BOMB:" + str(sample.get("source_type") or "point"),
                            int(sample.get("aoi_product_x", -1)),
                            int(sample.get("aoi_product_y", -1)),
                            int(sample.get("aoi_image_x", -1)),
                            int(sample.get("aoi_image_y", -1)),
                            int(sample.get("tile_x", 0)),
                            int(sample.get("tile_y", 0)),
                            int(sample.get("tile_w", 512)),
                            int(sample.get("tile_h", 512)),
                            str(sample.get("crop_path") or ""),
                        ),
                    )
                conn.commit()
                return len(sample_rows)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def get_ng_validation_sample(self, sample_id: int) -> Optional[Dict]:
        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT * FROM ng_validation_samples
                   WHERE id = ? AND status = 'confirmed'""",
                (int(sample_id),),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def remove_ng_validation_sample(self, sample_id: int) -> bool:
        """停用單筆 NG 驗證樣本；實體 crop 由呼叫端在路徑驗證後刪除。"""
        with self._lock:
            conn = self._get_conn()
            try:
                cursor = conn.execute(
                    """UPDATE ng_validation_samples
                       SET status = 'removed',
                           updated_at = datetime('now', 'localtime')
                       WHERE id = ? AND status = 'confirmed'""",
                    (int(sample_id),),
                )
                conn.commit()
                return cursor.rowcount > 0
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def get_ng_validation_summary(self) -> Dict:
        conn = self._get_conn()
        try:
            total_row = conn.execute(
                """SELECT COUNT(*) AS samples,
                          COUNT(DISTINCT CASE
                              WHEN sample_source = 'manual_review' AND review_id > 0
                              THEN review_id END) AS reviews
                     FROM ng_validation_samples
                    WHERE status = 'confirmed'"""
            ).fetchone()
            lighting_rows = conn.execute(
                """SELECT lighting, COUNT(*) AS count
                     FROM ng_validation_samples
                    WHERE status = 'confirmed'
                    GROUP BY lighting
                    ORDER BY lighting"""
            ).fetchall()
            zone_rows = conn.execute(
                """SELECT zone, COUNT(*) AS count
                     FROM ng_validation_samples
                    WHERE status = 'confirmed'
                    GROUP BY zone
                    ORDER BY zone"""
            ).fetchall()
            model_rows = conn.execute(
                """SELECT model_id, COUNT(*) AS count
                     FROM ng_validation_samples
                    WHERE status = 'confirmed'
                    GROUP BY model_id
                    ORDER BY model_id"""
            ).fetchall()
            return {
                "samples": int(total_row["samples"] or 0),
                "reviews": int(total_row["reviews"] or 0),
                "by_lighting": {
                    str(row["lighting"] or "unknown"): int(row["count"])
                    for row in lighting_rows
                },
                "by_zone": {
                    str(row["zone"] or "unknown"): int(row["count"])
                    for row in zone_rows
                },
                "by_model": {
                    str(row["model_id"] or ""): int(row["count"])
                    for row in model_rows
                },
            }
        finally:
            conn.close()

    # ── NG 模型考試 ─────────────────────────────────────

    @staticmethod
    def _decode_model_validation_run(row: sqlite3.Row) -> Dict:
        data = dict(row)
        for raw_key, decoded_key in (
            ("candidate_snapshot", "candidate"),
            ("baseline_snapshot", "baseline"),
            ("summary_json", "summary"),
        ):
            try:
                data[decoded_key] = json.loads(data.get(raw_key) or "{}")
            except (TypeError, json.JSONDecodeError):
                data[decoded_key] = {}
            data.pop(raw_key, None)
        return data

    def create_model_validation_run(
        self,
        *,
        candidate_bundle_id: int,
        baseline_bundle_id: Optional[int],
        machine_id: str,
        sample_count: int,
        candidate_snapshot: Dict,
        baseline_snapshot: Optional[Dict] = None,
    ) -> int:
        conn = self._get_conn()
        try:
            cursor = conn.execute(
                """INSERT INTO model_validation_runs
                   (candidate_bundle_id, baseline_bundle_id, machine_id,
                    sample_count, candidate_snapshot, baseline_snapshot)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    int(candidate_bundle_id),
                    int(baseline_bundle_id) if baseline_bundle_id is not None else None,
                    str(machine_id or ""),
                    max(0, int(sample_count)),
                    json.dumps(candidate_snapshot or {}, ensure_ascii=False),
                    json.dumps(baseline_snapshot or {}, ensure_ascii=False),
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)
        finally:
            conn.close()

    def start_model_validation_run(self, run_id: int) -> None:
        conn = self._get_conn()
        try:
            conn.execute(
                """UPDATE model_validation_runs
                      SET state = 'running',
                          started_at = datetime('now', 'localtime'),
                          error_message = ''
                    WHERE id = ?""",
                (int(run_id),),
            )
            conn.commit()
        finally:
            conn.close()

    def save_model_validation_result(
        self,
        run_id: int,
        result: Dict,
        *,
        progress: int,
    ) -> None:
        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute(
                    """INSERT INTO model_validation_results
                       (run_id, sample_id, review_id, glass_id, model_id,
                        lighting, zone, image_name, aoi_defect_code, category,
                        candidate_score, candidate_threshold, candidate_caught,
                        candidate_error, baseline_score, baseline_threshold,
                        baseline_caught, baseline_error)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(run_id, sample_id)
                       DO UPDATE SET
                           review_id = excluded.review_id,
                           glass_id = excluded.glass_id,
                           model_id = excluded.model_id,
                           lighting = excluded.lighting,
                           zone = excluded.zone,
                           image_name = excluded.image_name,
                           aoi_defect_code = excluded.aoi_defect_code,
                           category = excluded.category,
                           candidate_score = excluded.candidate_score,
                           candidate_threshold = excluded.candidate_threshold,
                           candidate_caught = excluded.candidate_caught,
                           candidate_error = excluded.candidate_error,
                           baseline_score = excluded.baseline_score,
                           baseline_threshold = excluded.baseline_threshold,
                           baseline_caught = excluded.baseline_caught,
                           baseline_error = excluded.baseline_error""",
                    (
                        int(run_id),
                        int(result["sample_id"]),
                        result.get("review_id"),
                        str(result.get("glass_id") or ""),
                        str(result.get("model_id") or ""),
                        str(result.get("lighting") or ""),
                        str(result.get("zone") or ""),
                        str(result.get("image_name") or ""),
                        str(result.get("aoi_defect_code") or ""),
                        str(result.get("category") or ""),
                        result.get("candidate_score"),
                        result.get("candidate_threshold"),
                        (
                            int(bool(result["candidate_caught"]))
                            if result.get("candidate_caught") is not None else None
                        ),
                        str(result.get("candidate_error") or ""),
                        result.get("baseline_score"),
                        result.get("baseline_threshold"),
                        (
                            int(bool(result["baseline_caught"]))
                            if result.get("baseline_caught") is not None else None
                        ),
                        str(result.get("baseline_error") or ""),
                    ),
                )
                conn.execute(
                    """UPDATE model_validation_runs
                          SET progress = ?
                        WHERE id = ?""",
                    (max(0, int(progress)), int(run_id)),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def finish_model_validation_run(
        self,
        run_id: int,
        *,
        state: str,
        summary: Optional[Dict] = None,
        error_message: str = "",
    ) -> None:
        if state not in {"completed", "failed", "cancelled"}:
            raise ValueError(f"Invalid model validation state: {state}")
        conn = self._get_conn()
        try:
            conn.execute(
                """UPDATE model_validation_runs
                      SET state = ?,
                          summary_json = ?,
                          error_message = ?,
                          completed_at = datetime('now', 'localtime')
                    WHERE id = ?""",
                (
                    state,
                    json.dumps(summary or {}, ensure_ascii=False),
                    str(error_message or ""),
                    int(run_id),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def list_model_validation_results(self, run_id: int) -> List[Dict]:
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT *
                     FROM model_validation_results
                    WHERE run_id = ?
                    ORDER BY sample_id""",
                (int(run_id),),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_model_validation_run(
        self,
        run_id: int,
        *,
        include_results: bool = True,
    ) -> Optional[Dict]:
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM model_validation_runs WHERE id = ?",
                (int(run_id),),
            ).fetchone()
        finally:
            conn.close()
        if not row:
            return None
        data = self._decode_model_validation_run(row)
        if include_results:
            data["results"] = self.list_model_validation_results(run_id)
        return data

    def list_model_validation_runs(
        self,
        candidate_bundle_id: int,
        *,
        limit: int = 20,
    ) -> List[Dict]:
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT *
                     FROM model_validation_runs
                    WHERE candidate_bundle_id = ?
                    ORDER BY id DESC
                    LIMIT ?""",
                (int(candidate_bundle_id), max(1, min(int(limit), 100))),
            ).fetchall()
            return [self._decode_model_validation_run(row) for row in rows]
        finally:
            conn.close()

    # ── 設定參數管理方法 ─────────────────────────────────

    @staticmethod
    def _hash_settings_password(password: str, salt: Optional[bytes] = None) -> str:
        salt = salt or os.urandom(16)
        iterations = 120000
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            str(password).encode("utf-8"),
            salt,
            iterations,
        )
        return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"

    @staticmethod
    def _verify_settings_password(password: str, password_hash: str) -> bool:
        try:
            algo, iter_text, salt_hex, digest_hex = str(password_hash).split("$", 3)
            if algo != "pbkdf2_sha256":
                return False
            expected = hashlib.pbkdf2_hmac(
                "sha256",
                str(password).encode("utf-8"),
                bytes.fromhex(salt_hex),
                int(iter_text),
            ).hex()
            return hmac.compare_digest(expected, digest_hex)
        except Exception:
            return False

    @staticmethod
    def _validate_settings_username(username: str) -> str:
        username = str(username or "").strip()
        if not username:
            raise ValueError("帳號不可空白")
        if len(username) > 32:
            raise ValueError("帳號長度不可超過 32 字")
        if any(ch.isspace() for ch in username):
            raise ValueError("帳號不可包含空白")
        return username

    @staticmethod
    def _validate_settings_password(password: str) -> str:
        password = str(password or "")
        if not password:
            raise ValueError("密碼不可空白")
        if len(password) > 128:
            raise ValueError("密碼長度不可超過 128 字")
        return password

    @staticmethod
    def _format_settings_user(row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "username": row["username"],
            "is_admin": bool(row["is_admin"]),
            "can_manage_accounts": bool(row["is_admin"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_settings_user_by_username(self, username: str) -> Optional[Dict[str, Any]]:
        username = str(username or "").strip()
        if not username:
            return None
        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT id, username, is_admin, created_at, updated_at
                   FROM settings_users
                   WHERE username = ?""",
                (username,),
            ).fetchone()
            return self._format_settings_user(row) if row else None
        finally:
            conn.close()

    def verify_settings_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        username = str(username or "").strip()
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM settings_users WHERE username = ?",
                (username,),
            ).fetchone()
            if not row or not self._verify_settings_password(password, row["password_hash"]):
                return None
            return self._format_settings_user(row)
        finally:
            conn.close()

    def list_settings_users(self) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT id, username, is_admin, created_at, updated_at
                   FROM settings_users
                   ORDER BY is_admin DESC, username"""
            ).fetchall()
            return [self._format_settings_user(row) for row in rows]
        finally:
            conn.close()

    def create_settings_user(
        self, username: str, password: str, is_admin: bool = False
    ) -> Dict[str, Any]:
        username = self._validate_settings_username(username)
        password = self._validate_settings_password(password)
        with self._lock:
            conn = self._get_conn()
            try:
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cur = conn.execute(
                    """INSERT INTO settings_users
                       (username, password_hash, is_admin, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (
                        username,
                        self._hash_settings_password(password),
                        1 if is_admin else 0,
                        now,
                        now,
                    ),
                )
                conn.commit()
                row = conn.execute(
                    """SELECT id, username, is_admin, created_at, updated_at
                       FROM settings_users WHERE id = ?""",
                    (cur.lastrowid,),
                ).fetchone()
                return self._format_settings_user(row)
            except sqlite3.IntegrityError:
                conn.rollback()
                raise ValueError("帳號已存在")
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def update_settings_user(
        self,
        user_id: int,
        username: Optional[str] = None,
        password: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._get_conn()
            try:
                row = conn.execute(
                    "SELECT * FROM settings_users WHERE id = ?",
                    (int(user_id),),
                ).fetchone()
                if not row:
                    return None

                updates = []
                params: List[Any] = []
                if username is not None:
                    new_username = self._validate_settings_username(username)
                    if row["username"] == "admin" and new_username != "admin":
                        raise ValueError("admin 帳號名稱不可修改")
                    updates.append("username = ?")
                    params.append(new_username)
                if password is not None and password != "":
                    updates.append("password_hash = ?")
                    params.append(self._hash_settings_password(self._validate_settings_password(password)))
                if updates:
                    updates.append("updated_at = ?")
                    params.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                    params.append(int(user_id))
                    conn.execute(
                        f"UPDATE settings_users SET {', '.join(updates)} WHERE id = ?",
                        params,
                    )
                    conn.commit()

                new_row = conn.execute(
                    """SELECT id, username, is_admin, created_at, updated_at
                       FROM settings_users WHERE id = ?""",
                    (int(user_id),),
                ).fetchone()
                return self._format_settings_user(new_row)
            except sqlite3.IntegrityError:
                conn.rollback()
                raise ValueError("帳號已存在")
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def delete_settings_user(self, user_id: int) -> bool:
        with self._lock:
            conn = self._get_conn()
            try:
                row = conn.execute(
                    "SELECT username, is_admin FROM settings_users WHERE id = ?",
                    (int(user_id),),
                ).fetchone()
                if not row:
                    return False
                if row["username"] == "admin" or int(row["is_admin"]):
                    raise ValueError("admin 帳號不可刪除")
                conn.execute("DELETE FROM settings_users WHERE id = ?", (int(user_id),))
                conn.commit()
                return True
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    @staticmethod
    def _format_mark_profile(row) -> Dict[str, Any]:
        result = dict(row)
        try:
            result["profile"] = json.loads(result.pop("profile_json") or "{}")
        except (TypeError, ValueError):
            result["profile"] = {}
        try:
            result["regression_report"] = json.loads(
                result.get("regression_report") or "{}"
            )
        except (TypeError, ValueError):
            result["regression_report"] = {}
        return result

    def _format_mark_calibration_sample(self, row) -> Dict[str, Any]:
        result = dict(row)
        for source, target, fallback in (
            ("prototype_json", "prototypes", []),
            ("original_bbox", "bbox", {}),
        ):
            try:
                result[target] = json.loads(result.pop(source) or "")
            except (TypeError, ValueError):
                result[target] = fallback
        result["rotation_applied"] = bool(result.get("rotation_applied"))
        image_path = Path(str(result.get("image_path") or ""))
        if image_path and not image_path.is_absolute():
            image_path = self.db_path.parent / image_path
        result["image_path"] = str(image_path)
        return result

    def get_mark_calibration_storage_dir(self) -> Path:
        storage_dir = self.db_path.parent / "mark_calibration" / "samples"
        storage_dir.mkdir(parents=True, exist_ok=True)
        return storage_dir

    def get_active_mark_profile(
        self,
        *,
        timeout: float = 30,
    ) -> Dict[str, Any]:
        conn = self._get_conn(timeout=timeout)
        try:
            row = conn.execute(
                """SELECT * FROM mark_profiles
                   WHERE status = 'active'
                   ORDER BY id DESC LIMIT 1"""
            ).fetchone()
            if not row:
                raise RuntimeError("MARK 啟用 profile 不存在")
            return self._format_mark_profile(row)
        finally:
            conn.close()

    def list_mark_profiles(self, limit: int = 50) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT * FROM mark_profiles
                   ORDER BY id DESC LIMIT ?""",
                (max(1, min(int(limit), 500)),),
            ).fetchall()
            return [self._format_mark_profile(row) for row in rows]
        finally:
            conn.close()

    def get_mark_profile(self, profile_id: int) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM mark_profiles WHERE id = ?",
                (int(profile_id),),
            ).fetchone()
            return self._format_mark_profile(row) if row else None
        finally:
            conn.close()

    def get_mark_calibration_sample(
        self,
        sample_id: int,
    ) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM mark_calibration_samples WHERE id = ?",
                (int(sample_id),),
            ).fetchone()
            return self._format_mark_calibration_sample(row) if row else None
        finally:
            conn.close()

    def get_mark_calibration_sample_by_hash(
        self,
        file_sha256: str,
    ) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        try:
            row = conn.execute(
                """SELECT * FROM mark_calibration_samples
                   WHERE file_sha256 = ?""",
                (str(file_sha256 or "").lower(),),
            ).fetchone()
            return self._format_mark_calibration_sample(row) if row else None
        finally:
            conn.close()

    def list_mark_calibration_samples(
        self,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        try:
            if limit is None:
                rows = conn.execute(
                    """SELECT * FROM mark_calibration_samples
                       ORDER BY id ASC"""
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT * FROM mark_calibration_samples
                       ORDER BY id DESC LIMIT ?""",
                    (max(1, min(int(limit), 1000)),),
                ).fetchall()
            return [
                self._format_mark_calibration_sample(row)
                for row in rows
            ]
        finally:
            conn.close()

    def add_mark_calibration_sample(
        self,
        sample: Dict[str, Any],
    ) -> Dict[str, Any]:
        expected_text = str(sample.get("expected_text") or "").strip().upper()
        created_by = str(sample.get("created_by") or "").strip()[:64]
        reason = str(sample.get("reason") or "").strip()[:500]
        file_sha256 = str(sample.get("file_sha256") or "").strip().lower()
        if not re.fullmatch(r"[A-Z0-9]{2}", expected_text):
            raise ValueError("正確 MARK 必須是兩碼英數字")
        if not created_by:
            raise ValueError("缺少校正管理員")
        if not reason:
            raise ValueError("請填寫校正原因")
        if not re.fullmatch(r"[0-9a-f]{64}", file_sha256):
            raise ValueError("圖片 SHA-256 格式錯誤")
        raw_image_path = str(sample.get("image_path") or "").strip()
        if not raw_image_path:
            raise ValueError("缺少 MARK 校正圖片路徑")
        image_path = Path(raw_image_path)
        try:
            stored_image_path = image_path.resolve().relative_to(
                self.db_path.parent.resolve()
            )
        except ValueError:
            stored_image_path = image_path.resolve()

        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("BEGIN IMMEDIATE")
                from capi_mark_calibration import build_mark_profile

                existing_rows = conn.execute(
                    "SELECT * FROM mark_calibration_samples ORDER BY id ASC"
                ).fetchall()
                existing_samples = [
                    self._format_mark_calibration_sample(row)
                    for row in existing_rows
                ]
                provisional_id = max(
                    (
                        int(item.get("id") or 0)
                        for item in existing_samples
                    ),
                    default=0,
                ) + 1
                build_mark_profile(
                    [
                        *existing_samples,
                        {
                            "id": provisional_id,
                            "prototypes": sample.get("prototypes") or [],
                        },
                    ]
                )
                cur = conn.execute(
                    """INSERT INTO mark_calibration_samples
                       (file_sha256, image_path, original_filename, expected_text,
                        original_text, original_confidence, original_roi,
                        original_orientation, original_bbox, prototype_json,
                        rotation_applied, profile_id_before, created_by, reason)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        file_sha256,
                        str(stored_image_path),
                        Path(str(sample.get("original_filename") or "")).name,
                        expected_text,
                        str(sample.get("original_text") or "")[:16],
                        float(sample.get("original_confidence") or 0.0),
                        str(sample.get("original_roi") or "")[:32],
                        str(sample.get("original_orientation") or "")[:32],
                        json.dumps(sample.get("original_bbox") or {}, ensure_ascii=False),
                        json.dumps(sample.get("prototypes") or [], ensure_ascii=False),
                        1 if sample.get("rotation_applied") else 0,
                        int(sample.get("profile_id_before") or 0),
                        created_by,
                        reason,
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM mark_calibration_samples WHERE id = ?",
                    (cur.lastrowid,),
                ).fetchone()
                return self._format_mark_calibration_sample(row)
            except sqlite3.IntegrityError:
                conn.rollback()
                raise ValueError("這張圖片已經保存過校正")
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def revise_mark_calibration_sample(
        self,
        sample_id: int,
        *,
        expected_text: str,
        prototypes: List[Dict[str, Any]],
        changed_by: str,
        reason: str,
    ) -> Dict[str, Any]:
        expected_text = str(expected_text or "").strip().upper()
        changed_by = str(changed_by or "").strip()[:64]
        reason = str(reason or "").strip()[:500]
        if not re.fullmatch(r"[A-Z0-9]{2}", expected_text):
            raise ValueError("正確 MARK 必須是兩碼英數字")
        if not changed_by:
            raise ValueError("缺少校正管理員")
        if not reason:
            raise ValueError("請填寫修訂原因")

        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT * FROM mark_calibration_samples WHERE id = ?",
                    (int(sample_id),),
                ).fetchone()
                if not row:
                    raise ValueError("找不到要修訂的 MARK 樣本")

                previous_text = str(row["expected_text"] or "")
                if not re.fullmatch(r"[A-Z0-9]{2}", previous_text):
                    raise RuntimeError("既有 MARK 樣本答案格式錯誤")
                if previous_text == expected_text:
                    raise ValueError("MARK 樣本答案沒有變更")

                changed_positions = {
                    position
                    for position in (0, 1)
                    if previous_text[position] != expected_text[position]
                }
                from capi_mark_detector import normalize_mark_profile

                normalized = normalize_mark_profile(
                    {"schema_version": 1, "prototypes": prototypes}
                )
                normalized_prototypes = [
                    {
                        "char": item["char"],
                        "position": item["position"],
                        "densities": [
                            list(density_row)
                            for density_row in item["densities"]
                        ],
                    }
                    for item in normalized["prototypes"]
                ]
                labels = {
                    (int(item["position"]), str(item["char"]))
                    for item in normalized_prototypes
                }
                label_positions = {position for position, _ in labels}
                if not changed_positions.issubset(label_positions):
                    raise ValueError("MARK 修訂缺少變更字元特徵")
                if any(
                    char != expected_text[position]
                    for position, char in labels
                ):
                    raise ValueError("MARK 修訂特徵與變更字元不一致")

                from capi_mark_calibration import build_mark_profile

                existing_rows = conn.execute(
                    """SELECT * FROM mark_calibration_samples
                       WHERE id != ? ORDER BY id ASC""",
                    (int(sample_id),),
                ).fetchall()
                existing_samples = [
                    self._format_mark_calibration_sample(existing)
                    for existing in existing_rows
                ]
                build_mark_profile(
                    [
                        *existing_samples,
                        {
                            "id": int(sample_id),
                            "prototypes": normalized_prototypes,
                        },
                    ]
                )

                previous_prototype_json = str(row["prototype_json"] or "[]")
                new_prototype_json = json.dumps(
                    normalized_prototypes,
                    ensure_ascii=False,
                )
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conn.execute(
                    """INSERT INTO mark_calibration_sample_revisions
                       (sample_id, previous_expected_text, new_expected_text,
                        previous_prototype_json, new_prototype_json,
                        changed_by, reason, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        int(sample_id),
                        previous_text,
                        expected_text,
                        previous_prototype_json,
                        new_prototype_json,
                        changed_by,
                        reason,
                        now,
                    ),
                )
                conn.execute(
                    """UPDATE mark_calibration_samples
                       SET expected_text = ?, prototype_json = ?,
                           candidate_profile_id = 0, updated_by = ?,
                           updated_reason = ?, updated_at = ?,
                           revision_count = revision_count + 1
                       WHERE id = ?""",
                    (
                        expected_text,
                        new_prototype_json,
                        changed_by,
                        reason,
                        now,
                        int(sample_id),
                    ),
                )
                conn.commit()
                updated = conn.execute(
                    "SELECT * FROM mark_calibration_samples WHERE id = ?",
                    (int(sample_id),),
                ).fetchone()
                return self._format_mark_calibration_sample(updated)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def create_mark_profile(
        self,
        profile: Dict[str, Any],
        *,
        parent_profile_id: int,
        sample_count: int,
        sample_set_sha256: str,
        created_by: str,
        reason: str,
        triggering_sample_id: int,
    ) -> Dict[str, Any]:
        sample_set_sha256 = str(sample_set_sha256 or "").lower()
        if not re.fullmatch(r"[0-9a-f]{64}", sample_set_sha256):
            raise ValueError("MARK 樣本集摘要格式錯誤")

        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("BEGIN IMMEDIATE")
                from capi_mark_calibration import mark_sample_set_sha256

                current_rows = conn.execute(
                    "SELECT * FROM mark_calibration_samples ORDER BY id ASC"
                ).fetchall()
                current_samples = [
                    self._format_mark_calibration_sample(row)
                    for row in current_rows
                ]
                if len(current_samples) != int(sample_count):
                    raise RuntimeError("MARK 校正樣本集已變更，請重新執行")
                if mark_sample_set_sha256(current_samples) != sample_set_sha256:
                    raise RuntimeError("MARK 校正樣本集已變更，請重新執行")

                conn.execute(
                    """UPDATE mark_profiles
                       SET status = 'rejected',
                           regression_report = ?
                       WHERE status = 'validating'""",
                    (
                        json.dumps(
                            {
                                "success": False,
                                "reason": "被新的候選版本取代",
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                cur = conn.execute(
                    """INSERT INTO mark_profiles
                       (parent_profile_id, status, profile_json,
                        sample_set_sha256, sample_count, created_by,
                        change_reason)
                       VALUES (?, 'validating', ?, ?, ?, ?, ?)""",
                    (
                        int(parent_profile_id),
                        json.dumps(profile, ensure_ascii=False),
                        sample_set_sha256,
                        int(sample_count),
                        str(created_by or "").strip()[:64],
                        str(reason or "").strip()[:500],
                    ),
                )
                profile_id = int(cur.lastrowid)
                conn.execute(
                    """UPDATE mark_calibration_samples
                       SET candidate_profile_id = ?
                       WHERE id = ?""",
                    (profile_id, int(triggering_sample_id)),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM mark_profiles WHERE id = ?",
                    (profile_id,),
                ).fetchone()
                return self._format_mark_profile(row)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def finalize_mark_profile(
        self,
        profile_id: int,
        regression_report: Dict[str, Any],
        *,
        activate: bool,
    ) -> Dict[str, Any]:
        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("BEGIN IMMEDIATE")
                candidate = conn.execute(
                    "SELECT * FROM mark_profiles WHERE id = ?",
                    (int(profile_id),),
                ).fetchone()
                if not candidate or candidate["status"] != "validating":
                    raise RuntimeError(
                        "MARK 候選 profile 狀態已變更，請重新整理後重試"
                    )

                total = int(regression_report.get("total") or 0)
                passed = int(regression_report.get("passed") or 0)
                failed = int(regression_report.get("failed") or 0)
                report_sample_set_sha256 = str(
                    regression_report.get("sample_set_sha256") or ""
                ).lower()
                candidate_sample_count = int(candidate["sample_count"] or 0)
                candidate_sample_set_sha256 = str(
                    candidate["sample_set_sha256"] or ""
                ).lower()
                gate_passed = (
                    bool(regression_report.get("success"))
                    and int(regression_report.get("profile_id") or 0)
                    == int(profile_id)
                    and total > 0
                    and total == candidate_sample_count
                    and passed == total
                    and failed == 0
                    and passed + failed == total
                    and report_sample_set_sha256
                    == candidate_sample_set_sha256
                )
                if activate and not gate_passed:
                    raise ValueError("MARK 全量回歸未全數通過，不可啟用")
                status = "rejected"
                activated_at = ""
                if activate:
                    from capi_mark_calibration import mark_sample_set_sha256

                    current_rows = conn.execute(
                        "SELECT * FROM mark_calibration_samples ORDER BY id ASC"
                    ).fetchall()
                    current_samples = [
                        self._format_mark_calibration_sample(row)
                        for row in current_rows
                    ]
                    if len(current_samples) != candidate_sample_count:
                        raise RuntimeError("MARK 校正樣本集已變更，請重新執行回歸")
                    if (
                        mark_sample_set_sha256(current_samples)
                        != candidate_sample_set_sha256
                    ):
                        raise RuntimeError(
                            "MARK 校正樣本集內容已變更，請重新執行回歸"
                        )
                    current = conn.execute(
                        """SELECT id FROM mark_profiles
                           WHERE status = 'active' LIMIT 1"""
                    ).fetchone()
                    current_id = int(current["id"]) if current else 0
                    if current_id != int(candidate["parent_profile_id"] or 0):
                        raise RuntimeError("MARK 啟用版本已被其他管理員更新，請重試")
                    conn.execute(
                        "UPDATE mark_profiles SET status = 'retired' WHERE status = 'active'"
                    )
                    status = "active"
                    activated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                conn.execute(
                    """UPDATE mark_profiles
                       SET status = ?, regression_total = ?,
                           regression_passed = ?, regression_failed = ?,
                           regression_report = ?, activated_at = ?
                       WHERE id = ?""",
                    (
                        status,
                        total,
                        passed,
                        failed,
                        json.dumps(regression_report, ensure_ascii=False),
                        activated_at,
                        int(profile_id),
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM mark_profiles WHERE id = ?",
                    (int(profile_id),),
                ).fetchone()
                return self._format_mark_profile(row)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def rollback_mark_profile(
        self,
        target_profile_id: int,
        *,
        expected_active_profile_id: int,
        regression_report: Dict[str, Any],
        sample_count: int,
        sample_set_sha256: str,
        allow_known_regressions: bool,
        changed_by: str,
        reason: str,
    ) -> Dict[str, Any]:
        reason = str(reason or "").strip()
        if not reason:
            raise ValueError("請填寫回滾原因")
        sample_set_sha256 = str(sample_set_sha256 or "").lower()
        if not re.fullmatch(r"[0-9a-f]{64}", sample_set_sha256):
            raise ValueError("MARK 樣本集摘要格式錯誤")

        total = int(regression_report.get("total") or 0)
        passed = int(regression_report.get("passed") or 0)
        failed = int(regression_report.get("failed") or 0)
        report_matches = (
            int(regression_report.get("profile_id") or 0)
            == int(target_profile_id)
            and total == int(sample_count)
            and passed + failed == total
            and str(regression_report.get("sample_set_sha256") or "").lower()
            == sample_set_sha256
        )
        gate_passed = (
            report_matches
            and failed == 0
            and (total == 0 or (
                bool(regression_report.get("success"))
                and passed == total
            ))
        )
        if not report_matches:
            raise ValueError("MARK 回滾報告與目前樣本集不一致")
        if not gate_passed and not allow_known_regressions:
            raise ValueError(
                f"目標版本有 {failed} 筆已知回歸失敗，不可直接啟用"
            )

        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("BEGIN IMMEDIATE")
                current = conn.execute(
                    "SELECT * FROM mark_profiles WHERE status = 'active' LIMIT 1"
                ).fetchone()
                if (
                    current
                    and int(current["rollback_of_profile_id"] or 0)
                    == int(target_profile_id)
                ):
                    conn.commit()
                    return self._format_mark_profile(current)
                target = conn.execute(
                    """SELECT * FROM mark_profiles
                       WHERE id = ? AND status = 'retired'""",
                    (int(target_profile_id),),
                ).fetchone()
                if not current:
                    raise RuntimeError("MARK 啟用 profile 不存在")
                if not target:
                    raise ValueError("只能回滾到曾啟用過的 MARK profile")
                if int(current["id"]) != int(expected_active_profile_id):
                    raise RuntimeError("MARK 啟用版本已被其他管理員更新，請重試")

                from capi_mark_calibration import mark_sample_set_sha256

                current_rows = conn.execute(
                    "SELECT * FROM mark_calibration_samples ORDER BY id ASC"
                ).fetchall()
                current_samples = [
                    self._format_mark_calibration_sample(row)
                    for row in current_rows
                ]
                if len(current_samples) != int(sample_count):
                    raise RuntimeError("MARK 校正樣本集已變更，請重新執行回歸")
                if mark_sample_set_sha256(current_samples) != sample_set_sha256:
                    raise RuntimeError(
                        "MARK 校正樣本集內容已變更，請重新執行回歸"
                    )

                conn.execute(
                    "UPDATE mark_profiles SET status = 'retired' WHERE id = ?",
                    (int(current["id"]),),
                )
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                cur = conn.execute(
                    """INSERT INTO mark_profiles
                       (parent_profile_id, rollback_of_profile_id, status,
                        profile_json, sample_set_sha256, sample_count,
                        regression_total, regression_passed, regression_failed,
                        regression_report, created_by, change_reason,
                        created_at, activated_at)
                       VALUES (?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        int(current["id"]),
                        int(target["id"]),
                        target["profile_json"],
                        sample_set_sha256,
                        int(sample_count),
                        total,
                        passed,
                        failed,
                        json.dumps(regression_report, ensure_ascii=False),
                        str(changed_by or "").strip()[:64],
                        (
                            f"[強制回滾，已知失敗 {failed} 筆] {reason}"
                            if not gate_passed
                            else reason
                        )[:500],
                        now,
                        now,
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM mark_profiles WHERE id = ?",
                    (cur.lastrowid,),
                ).fetchone()
                return self._format_mark_profile(row)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def initialize_retention_policy(self, server_config: Dict) -> None:
        """Migrate once; never overwrite a policy already saved by the user."""
        from capi_retention import RETENTION_PARAM, RETENTION_DESCRIPTION, initial_retention_policy

        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("BEGIN IMMEDIATE")
                if conn.execute(
                    "SELECT 1 FROM config_params WHERE param_name = ?", (RETENTION_PARAM,)
                ).fetchone():
                    conn.commit()
                    return
                policy = initial_retention_policy(server_config)
                encoded = json.dumps(policy, ensure_ascii=False)
                conn.execute(
                    "INSERT INTO config_params (param_name, param_value, param_type, description) "
                    "VALUES (?, ?, 'dict', ?)",
                    (RETENTION_PARAM, encoded, RETENTION_DESCRIPTION),
                )
                conn.execute(
                    "INSERT INTO config_change_history "
                    "(param_name, old_value, new_value, change_reason, changed_by) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        RETENTION_PARAM,
                        json.dumps(server_config.get("cleanup", {}), ensure_ascii=False),
                        encoded,
                        "首次啟用資料保留設定：判定紀錄 180 天，其餘沿用原清理設定",
                        "system",
                    ),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def get_config_param(self, param_name: str) -> Optional[Dict]:
        """取得單一設定參數"""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM config_params WHERE param_name = ?",
                (param_name,)
            ).fetchone()
            if row:
                result = dict(row)
                result["decoded_value"] = self._decode_config_value(
                    result["param_value"], result["param_type"]
                )
                return result
            return None
        finally:
            conn.close()

    @staticmethod
    def _normalize_central_dashboard_config(config: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(config, dict):
            raise ValueError("中控看板設定格式錯誤")

        title = str(config.get("title") or "").strip()
        if not title:
            raise ValueError("看板標題不可空白")
        if len(title) > 100:
            raise ValueError("看板標題不可超過 100 字")

        try:
            refresh_seconds = int(config.get("refreshIntervalSeconds"))
            timeout_seconds = int(config.get("requestTimeoutSeconds"))
        except (TypeError, ValueError):
            raise ValueError("更新週期與逾時秒數必須是整數")
        if not 30 <= refresh_seconds <= 3600:
            raise ValueError("更新週期必須介於 30 到 3600 秒")
        if not 3 <= timeout_seconds < refresh_seconds:
            raise ValueError("API 逾時必須至少 3 秒，且小於更新週期")

        raw_lines = config.get("lines")
        if not isinstance(raw_lines, list):
            raise ValueError("線體設定必須是陣列")
        if len(raw_lines) > 200:
            raise ValueError("線體設定不可超過 200 筆")

        normalized_lines = []
        seen_ids = set()
        field_specs = (
            ("factory", "廠別", 64, True),
            ("line", "線體名稱", 64, True),
            ("pcName", "PC 名稱", 64, True),
            ("apiUrl", "狀態 API URL", 500, True),
            ("dashboardUrl", "設備看板 URL", 500, False),
            ("overexposedUrl", "Omit 過曝 URL", 500, False),
        )
        for index, raw_line in enumerate(raw_lines, start=1):
            if not isinstance(raw_line, dict):
                raise ValueError(f"第 {index} 筆線體設定格式錯誤")
            line_id = str(raw_line.get("id") or "").strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", line_id):
                raise ValueError(
                    f"第 {index} 筆線體 ID 僅能使用英數字、連字號與底線"
                )
            if line_id in seen_ids:
                raise ValueError(f"線體 ID 重複：{line_id}")
            seen_ids.add(line_id)

            line = {"id": line_id}
            for key, label, max_length, required in field_specs:
                value = str(raw_line.get(key) or "").strip()
                if required and not value:
                    raise ValueError(f"第 {index} 筆的{label}不可空白")
                if len(value) > max_length:
                    raise ValueError(
                        f"第 {index} 筆的{label}不可超過 {max_length} 字"
                    )
                line[key] = value

            for key in ("apiUrl", "dashboardUrl", "overexposedUrl"):
                value = line[key]
                if not value:
                    continue
                parsed = urlparse(value)
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    raise ValueError(
                        f"第 {index} 筆的 URL 必須使用 http:// 或 https://"
                    )
            line["enabled"] = raw_line.get("enabled") is not False
            line["isProduction"] = raw_line.get("isProduction") is True
            production_date = str(raw_line.get("productionDate") or "").strip()
            if production_date:
                try:
                    if not _DATE_RE.fullmatch(production_date):
                        raise ValueError
                    datetime.strptime(production_date, "%Y-%m-%d")
                except ValueError:
                    raise ValueError(f"第 {index} 筆的上線日期格式錯誤")
            line["productionDate"] = production_date
            normalized_lines.append(line)

        return {
            "title": title,
            "refreshIntervalSeconds": refresh_seconds,
            "requestTimeoutSeconds": timeout_seconds,
            "lines": normalized_lines,
        }

    @staticmethod
    def _central_dashboard_config_from_rows(settings_row, line_rows) -> Dict[str, Any]:
        return {
            "title": settings_row["title"],
            "refreshIntervalSeconds": int(
                settings_row["refresh_interval_seconds"]
            ),
            "requestTimeoutSeconds": int(
                settings_row["request_timeout_seconds"]
            ),
            "lines": [
                {
                    "id": row["id"],
                    "factory": row["factory"],
                    "line": row["line_name"],
                    "pcName": row["pc_name"],
                    "apiUrl": row["api_url"],
                    "dashboardUrl": row["dashboard_url"],
                    "overexposedUrl": row["overexposed_url"],
                    "enabled": bool(row["enabled"]),
                    "isProduction": bool(row["is_production"]),
                    "productionDate": row["production_date"] or "",
                }
                for row in line_rows
            ],
        }

    def get_central_dashboard_config(
        self,
        initial_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """取得中控看板設定；第一次讀取時匯入原 config.js 的預設值。"""
        with self._lock:
            conn = self._get_conn()
            try:
                settings_row = conn.execute(
                    "SELECT * FROM central_dashboard_settings WHERE id = 1"
                ).fetchone()
                if settings_row is None:
                    self._write_central_dashboard_config(
                        conn,
                        self._normalize_central_dashboard_config(
                            initial_config
                            if isinstance(initial_config, dict)
                            else _DEFAULT_CENTRAL_DASHBOARD_CONFIG
                        ),
                        changed_by="system",
                    )
                    conn.commit()
                    settings_row = conn.execute(
                        "SELECT * FROM central_dashboard_settings WHERE id = 1"
                    ).fetchone()

                line_rows = conn.execute(
                    """SELECT * FROM central_dashboard_lines
                       ORDER BY sort_order, id"""
                ).fetchall()
                config = self._central_dashboard_config_from_rows(
                    settings_row, line_rows
                )
                config["watchModels"] = self._fetch_watch_models(conn)
                return config
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    @staticmethod
    def _write_central_dashboard_config(
        conn: sqlite3.Connection,
        config: Dict[str, Any],
        *,
        changed_by: str,
    ) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            """INSERT INTO central_dashboard_settings
               (id, title, refresh_interval_seconds, request_timeout_seconds,
                updated_by, updated_at)
               VALUES (1, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                   title = excluded.title,
                   refresh_interval_seconds = excluded.refresh_interval_seconds,
                   request_timeout_seconds = excluded.request_timeout_seconds,
                   updated_by = excluded.updated_by,
                   updated_at = excluded.updated_at""",
            (
                config["title"],
                config["refreshIntervalSeconds"],
                config["requestTimeoutSeconds"],
                changed_by,
                now,
            ),
        )
        conn.execute("DELETE FROM central_dashboard_lines")
        conn.executemany(
            """INSERT INTO central_dashboard_lines
               (id, factory, line_name, pc_name, api_url, dashboard_url,
                overexposed_url, enabled, is_production, production_date, sort_order,
                updated_by, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    line["id"],
                    line["factory"],
                    line["line"],
                    line["pcName"],
                    line["apiUrl"],
                    line["dashboardUrl"],
                    line["overexposedUrl"],
                    1 if line["enabled"] else 0,
                    1 if line["isProduction"] else 0,
                    line["productionDate"],
                    index,
                    changed_by,
                    now,
                )
                for index, line in enumerate(config["lines"])
            ],
        )

    def save_central_dashboard_config(
        self,
        config: Dict[str, Any],
        *,
        changed_by: str = "",
    ) -> Dict[str, Any]:
        """以單一交易取代中控看板設定與線體清單。"""
        normalized = self._normalize_central_dashboard_config(config)
        changed_by = str(changed_by or "").strip()[:64]
        with self._lock:
            conn = self._get_conn()
            try:
                self._write_central_dashboard_config(
                    conn, normalized, changed_by=changed_by
                )
                conn.commit()
                settings_row = conn.execute(
                    "SELECT * FROM central_dashboard_settings WHERE id = 1"
                ).fetchone()
                line_rows = conn.execute(
                    """SELECT * FROM central_dashboard_lines
                       ORDER BY sort_order, id"""
                ).fetchall()
                config = self._central_dashboard_config_from_rows(
                    settings_row, line_rows
                )
                config["watchModels"] = self._fetch_watch_models(conn)
                return config
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    # ── 重點機種關注清單 ─────────────────────────────────
    _WATCH_MODEL_MAX_LENGTH = 50

    @staticmethod
    def _normalize_watch_model_code(value: Any) -> str:
        """trim + 全形轉半形 + 轉大寫；回傳規範化代號（可能為空字串）。"""
        text = str(value or "").strip()
        halfwidth = []
        for char in text:
            code = ord(char)
            if code == 0x3000:
                halfwidth.append(" ")
            elif 0xFF01 <= code <= 0xFF5E:
                halfwidth.append(chr(code - 0xFEE0))
            else:
                halfwidth.append(char)
        return "".join(halfwidth).strip().upper()

    @classmethod
    def _normalize_watch_models(cls, models: Any) -> List[str]:
        if not isinstance(models, list):
            raise ValueError("關注機種清單必須是陣列")
        normalized: List[str] = []
        seen = set()
        for index, raw in enumerate(models, start=1):
            code = cls._normalize_watch_model_code(raw)
            if not code:
                raise ValueError(f"第 {index} 筆關注機種代號不可空白")
            if len(code) > cls._WATCH_MODEL_MAX_LENGTH:
                raise ValueError(
                    f"第 {index} 筆關注機種代號不可超過 "
                    f"{cls._WATCH_MODEL_MAX_LENGTH} 字"
                )
            if not code.isprintable() or any(ch.isspace() for ch in code):
                raise ValueError(
                    f"第 {index} 筆關注機種代號不可包含空白或控制字元"
                )
            if code in seen:
                raise ValueError(f"關注機種代號重複：{code}")
            seen.add(code)
            normalized.append(code)
        return normalized

    @staticmethod
    def _fetch_watch_models(conn: sqlite3.Connection) -> List[str]:
        rows = conn.execute(
            "SELECT model FROM central_dashboard_watch_models"
            " ORDER BY sort_order, model"
        ).fetchall()
        return [row[0] for row in rows]

    def get_central_dashboard_watch_models(self) -> List[str]:
        """取得重點機種關注清單（規範化大寫代號）。"""
        with self._lock:
            conn = self._get_conn()
            try:
                return self._fetch_watch_models(conn)
            finally:
                conn.close()

    def save_central_dashboard_watch_models(
        self, models: Any, *, changed_by: str = ""
    ) -> List[str]:
        """以單一交易整表取代重點機種關注清單；與線體設定互不影響。"""
        normalized = self._normalize_watch_models(models)
        changed_by = str(changed_by or "").strip()[:64]
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute("DELETE FROM central_dashboard_watch_models")
                conn.executemany(
                    """INSERT INTO central_dashboard_watch_models
                       (model, sort_order, updated_by, updated_at)
                       VALUES (?, ?, ?, ?)""",
                    [
                        (code, index, changed_by, now)
                        for index, code in enumerate(normalized)
                    ],
                )
                conn.commit()
                return self._fetch_watch_models(conn)
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def get_all_config_params(self) -> List[Dict]:
        """取得所有設定參數"""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT * FROM config_params ORDER BY id"
            ).fetchall()
            results = []
            for row in rows:
                r = dict(row)
                r["decoded_value"] = self._decode_config_value(
                    r["param_value"], r["param_type"]
                )
                results.append(r)
            return results
        finally:
            conn.close()

    def update_config_param(
        self, param_name: str, new_value: Any, reason: str = "", changed_by: str = ""
    ) -> bool:
        """
        更新設定參數並記錄修改歷史

        Args:
            param_name: 參數名稱
            new_value: 新值 (Python 原生型別)
            reason: 修改原因
            changed_by: 修改帳號

        Returns:
            是否更新成功
        """
        changed_by = str(changed_by or "").strip()[:64]
        with self._lock:
            conn = self._get_conn()
            try:
                # 取得舊值
                old_row = conn.execute(
                    "SELECT param_value, param_type FROM config_params WHERE param_name = ?",
                    (param_name,)
                ).fetchone()

                new_value_json = json.dumps(new_value, ensure_ascii=False)
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if isinstance(new_value, bool):
                    new_param_type = "bool"
                elif isinstance(new_value, int):
                    new_param_type = "int"
                elif isinstance(new_value, float):
                    new_param_type = "float"
                elif isinstance(new_value, dict):
                    new_param_type = "dict"
                elif isinstance(new_value, list):
                    new_param_type = "list"
                else:
                    new_param_type = "str"

                if not old_row:
                    # 參數不存在於 DB → 自動新增 (從 config dataclass 補上的參數)
                    param_type = new_param_type
                    old_value = ""
                    conn.execute(
                        """INSERT INTO config_params
                           (param_name, param_value, param_type, updated_at)
                           VALUES (?, ?, ?, ?)""",
                        (param_name, new_value_json, param_type, now)
                    )
                else:
                    old_value = old_row["param_value"]
                    param_type = old_row["param_type"]
                    updated_param_type = param_type
                    if param_type == "str" and isinstance(new_value, bool):
                        updated_param_type = "bool"
                    elif (
                        param_type in ("int", "float")
                        and isinstance(new_value, (int, float))
                        and not isinstance(new_value, bool)
                    ):
                        updated_param_type = (
                            "float" if (param_type == "float" or isinstance(new_value, float))
                            else "int"
                        )

                    # 更新設定值
                    conn.execute(
                        "UPDATE config_params SET param_value = ?, param_type = ?, updated_at = ? WHERE param_name = ?",
                        (new_value_json, updated_param_type, now, param_name)
                    )

                # 記錄修改歷史
                conn.execute(
                    """INSERT INTO config_change_history
                       (param_name, old_value, new_value, change_reason, changed_by, changed_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (param_name, old_value, new_value_json, reason, changed_by, now)
                )

                conn.commit()
                return True
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()

    def activate_scratch_bundle(self, bundle_path: str, reason: str, changed_by: str = "",
                                scratch_safety_multiplier: Optional[float] = None):
        """Commit the model settings and audit history as one transaction."""
        settings = [
            ("scratch_bundle_path", bundle_path, "str"),
            ("scratch_classifier_enabled", True, "bool"),
        ]
        if scratch_safety_multiplier is not None:
            settings.append(("scratch_safety_multiplier", scratch_safety_multiplier, "float"))
        with self._lock:
            conn = self._get_conn()
            try:
                for name, value, kind in settings:
                    old = conn.execute("SELECT param_value FROM config_params WHERE param_name = ?",
                                       (name,)).fetchone()
                    encoded = json.dumps(value, ensure_ascii=False)
                    conn.execute(
                        "INSERT INTO config_params (param_name, param_value, param_type) VALUES (?, ?, ?) "
                        "ON CONFLICT(param_name) DO UPDATE SET param_value=excluded.param_value, "
                        "param_type=excluded.param_type, updated_at=datetime('now', 'localtime')",
                        (name, encoded, kind),
                    )
                    conn.execute(
                        "INSERT INTO config_change_history "
                        "(param_name, old_value, new_value, change_reason, changed_by) VALUES (?, ?, ?, ?, ?)",
                        (name, old["param_value"] if old else "", encoded, reason, changed_by[:64]),
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def get_config_change_history(
        self, param_name: str = "", limit: int = 50
    ) -> List[Dict]:
        """查詢設定修改歷史紀錄"""
        conn = self._get_conn()
        try:
            if param_name:
                rows = conn.execute(
                    """SELECT * FROM config_change_history
                       WHERE param_name = ?
                       ORDER BY changed_at DESC
                       LIMIT ?""",
                    (param_name, limit)
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT * FROM config_change_history
                       ORDER BY changed_at DESC
                       LIMIT ?""",
                    (limit,)
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def init_config_from_yaml(self, config) -> int:
        """
        從 CAPIConfig 物件初始化 DB 設定 (僅在 DB 無設定時執行)

        Args:
            config: CAPIConfig 物件

        Returns:
            新增的參數數量
        """
        # 定義要遷移的參數
        params_def = [
            ("anomaly_threshold", config.anomaly_threshold, "float", "異常分數閾值 (fallback)"),
            ("side_white_detection_enabled", config.side_white_detection_enabled, "bool", "側拍白畫面檢測：全部 CSJBL 及 NG 原因符合放行條件時轉 OK-s，AOI／QJPG 回覆 OK"),
            ("side_white_detection_params", config.side_white_detection_params, "dict", "側拍白畫面檢測參數：CV 候選、不檢測區域、OMIT 灰塵、炸彈比對與組合圖"),
            ("inference_rotate_180_enabled", config.inference_rotate_180_enabled, "bool", "推論來源影像統一旋轉 180°（正式推論、規格內判定與 Debug 共用；MARK PPOCR Crop 依定位方向處理：normal 不旋轉，rot180 才旋轉 180°；不修改原始檔）"),
            ("model_mapping", config.model_mapping, "dict", "前綴 → 模型路徑映射"),
            ("threshold_mapping", config.threshold_mapping, "dict", "前綴 → 獨立閾值映射"),
            ("patchcore_filter_enabled", config.patchcore_filter_enabled, "bool", "啟用 PatchCore 後處理進階過濾"),
            ("patchcore_blur_sigma", config.patchcore_blur_sigma, "float", "異常圖高斯平滑強度 (抑制噪點)"),
            ("patchcore_min_area", config.patchcore_min_area, "int", "異常判定最小連通面積(px)"),
            ("patchcore_score_metric", config.patchcore_score_metric, "string", "計分方式 (max, top_k_avg, percentile_99)"),
            ("tile_corner_exclusion_enabled", config.tile_corner_exclusion_enabled, "bool", "啟用 Tile 四角不檢測區（每個角落套用正方形硬遮罩）"),
            ("tile_corner_exclusion_size_px", config.tile_corner_exclusion_size_px, "int", "Tile 四角不檢測區正方形邊長 (px)"),
            ("mark_exclusion_padding_px", config.mark_exclusion_padding_px, "int", "MARK 不檢測區硬遮罩外擴 (px)"),
            ("mark_exclusion_soft_decay_px", config.mark_exclusion_soft_decay_px, "int", "MARK 硬遮罩外圈 heatmap 降權寬度 (px)"),
            ("cv_edge_exclude_soft_decay_px", config.cv_edge_exclude_soft_decay_px, "int", "手動不檢測區外圈 heatmap 降權寬度 (px)"),
            ("no_detect_soft_decay_min_weight", config.no_detect_soft_decay_min_weight, "float", "不檢測區 soft decay 邊界最低權重 (0~1)"),
            ("dust_brightness_threshold", config.dust_brightness_threshold, "int", "灰塵亮度閾值 (備用)"),
            ("dust_area_min", config.dust_area_min, "int", "灰塵顆粒最小面積 (px)"),
            ("dust_area_max", config.dust_area_max, "int", "灰塵顆粒最大面積 (px)"),
            ("dust_extension", config.dust_extension, "int", "灰塵區域膨脹像素"),
            ("dust_pixel_grid_filter_enabled", config.dust_pixel_grid_filter_enabled, "bool", "啟用 OMIT 像素紋理平滑（所有產品解析度）"),
            ("dust_pixel_grid_blur_kernel", config.dust_pixel_grid_blur_kernel, "int", "OMIT Gaussian 核大小（奇數，建議 7）"),
            ("dust_heatmap_iou_threshold", config.dust_heatmap_iou_threshold, "float", "Heatmap-Dust IOU/Coverage 閾值"),
            ("dust_heatmap_top_percent", config.dust_heatmap_top_percent, "float", "Heatmap 最紅前 X% 優先核心；two-stage 另有灰塵重排與特徵局部分數補救"),
            ("dust_heatmap_metric", config.dust_heatmap_metric, "string", 'Heatmap 判定指標: "coverage" (覆蓋率) 或是 "iou"'),
            ("dust_two_stage_association_radius_px", config.dust_two_stage_association_radius_px, "int", "Two-stage 灰塵核心外暈圈關聯半徑 (px)"),
            ("dust_two_stage_association_ratio", config.dust_two_stage_association_ratio, "float", "非原始 Top 核心特徵落在灰塵關聯區的最低比例 (0~1)"),
            ("dust_detect_dark_particles", config.dust_detect_dark_particles, "bool", "偵測暗色顆粒/圖案 (如偏黑 MARK) 並過濾"),
            # Otsu 邊緣裁切
            ("otsu_offset", config.otsu_offset, "int", "Otsu 產品邊緣裁切內縮 (px)"),
            # CV 邊緣檢測
            ("cv_edge_light_leak_enabled", False, "bool", "啟用邊緣漏光檢測（AOI 灰塵判定後，以四邊連續亮帶救回 NG；獨立於 CV 主開關）"),
            ("cv_edge_light_leak_edge_distance", 80, "int", "邊緣漏光檢測：AOI 距產品邊最大距離（產品座標 px）"),
            ("cv_edge_light_leak_aoi_radius", 50, "int", "邊緣漏光檢測：沿產品邊以 AOI 為中心的搜尋半徑（產品座標 px）"),
            ("cv_edge_light_leak_threshold", 4.0, "float", "邊緣漏光檢測：亮帶相對內側參考帶的最小灰階差"),
            ("cv_edge_light_leak_min_length", 30, "int", "邊緣漏光檢測：亮帶最小連續長度（產品座標 px）"),
            ("cv_edge_light_leak_boundary_offset", 10, "int", "邊緣漏光檢測：避開產品最外框的距離（產品座標 px）"),
            ("cv_edge_light_leak_band_width", 35, "int", "邊緣漏光檢測：邊緣帶與參考帶寬度（產品座標 px）"),
            ("cv_edge_light_leak_reference_gap", 35, "int", "邊緣漏光檢測：邊緣帶與內側參考帶間距（產品座標 px）"),
            ("cv_edge_light_leak_max_dust_overlap", 0.2, "float", "邊緣漏光檢測：候選亮帶允許的最大 OMIT 灰塵覆蓋率（0~1）"),
            ("cv_edge_enabled", False, "bool", "是否啟用傳統 CV 邊緣檢測"),
            ("cv_edge_dust_filter_enabled", False, "bool", "是否啟用 CV 邊緣檢測的灰塵過濾"),
            ("cv_edge_left_width", 450, "int", "左邊界檢測寬度 (px)"),
            ("cv_edge_left_threshold", 5, "int", "左邊界明暗差閾值"),
            ("cv_edge_left_min_area", 70, "int", "左邊界最小缺陷面積 (px)"),
            ("cv_edge_left_exclude_top", 80, "int", "左邊界避開上 (px)"),
            ("cv_edge_left_exclude_bottom", 80, "int", "左邊界避開下 (px)"),
            ("cv_edge_left_exclude_left", 10, "int", "左邊界避開左 (px)"),
            ("cv_edge_left_exclude_right", 10, "int", "左邊界避開右 (px)"),
            ("cv_edge_right_width", 650, "int", "右邊界檢測寬度 (px)"),
            ("cv_edge_right_threshold", 5, "int", "右邊界明暗差閾值"),
            ("cv_edge_right_min_area", 60, "int", "右邊界最小缺陷面積 (px)"),
            ("cv_edge_right_exclude_top", 110, "int", "右邊界避開上 (px)"),
            ("cv_edge_right_exclude_bottom", 110, "int", "右邊界避開下 (px)"),
            ("cv_edge_right_exclude_left", 100, "int", "右邊界避開左 (px)"),
            ("cv_edge_right_exclude_right", 10, "int", "右邊界避開右 (px)"),
            ("cv_edge_top_width", 550, "int", "上邊界檢測寬度 (px)"),
            ("cv_edge_top_threshold", 5, "int", "上邊界明暗差閾值"),
            ("cv_edge_top_min_area", 60, "int", "上邊界最小缺陷面積 (px)"),
            ("cv_edge_top_exclude_top", 10, "int", "上邊界避開上 (px)"),
            ("cv_edge_top_exclude_bottom", 10, "int", "上邊界避開下 (px)"),
            ("cv_edge_top_exclude_left", 80, "int", "上邊界避開左 (px)"),
            ("cv_edge_top_exclude_right", 80, "int", "上邊界避開右 (px)"),
            ("cv_edge_bottom_width", 360, "int", "下邊界檢測寬度 (px)"),
            ("cv_edge_bottom_threshold", 4, "int", "下邊界明暗差閾值"),
            ("cv_edge_bottom_min_area", 65, "int", "下邊界最小缺陷面積 (px)"),
            ("cv_edge_bottom_exclude_top", 10, "int", "下邊界避開上 (px)"),
            ("cv_edge_bottom_exclude_bottom", 10, "int", "下邊界避開下 (px)"),
            ("cv_edge_bottom_exclude_left", 80, "int", "下邊界避開左 (px)"),
            ("cv_edge_bottom_exclude_right", 80, "int", "下邊界避開右 (px)"),
            # 邊緣檢測排除區域
            ("cv_edge_exclude_enabled", False, "bool", "是否啟用邊緣檢測排除區域"),
            ("cv_edge_exclude_x", 0, "int", "排除區域起始 X (px)"),
            ("cv_edge_exclude_y", 0, "int", "排除區域起始 Y (px)"),
            ("cv_edge_exclude_w", 100, "int", "排除區域寬度 (px)"),
            ("cv_edge_exclude_h", 100, "int", "排除區域高度 (px)"),
            ("cv_edge_exclude_zones", [], "dict", "不檢測排除區域列表 (適用於 PatchCore 推論及邊緣檢測)"),
            ("cv_edge_aoi_threshold", 4, "int", "AOI 座標邊緣明暗差閾值 (獨立於四邊)"),
            ("cv_edge_aoi_min_area", 40, "int", "AOI 座標邊緣最小缺陷面積 (px, 獨立於四邊)"),
            ("cv_edge_aoi_solidity_min", 0.2, "float", "AOI 邊緣 Solidity 下限 (低於此值視為 L 形偽影排除, 0=停用)"),
            ("cv_edge_aoi_polygon_erode_px", 3, "int", "AOI 邊緣 polygon fg_mask 內縮 px 數 (避開面板邊緣亮帶轉換區, 0=停用; 僅 polygon 模式有效)"),
            ("cv_edge_aoi_morph_open_kernel", 3, "int", "AOI 邊緣二值化後 morphological opening kernel 大小 (去除 1-px 條紋與細雜訊橋, 0=停用)"),
            ("cv_edge_aoi_min_max_diff", 20, "int", "AOI 邊緣 component 最大 diff 下限 (低於此值視為低對比紋理雜訊, 建議 threshold×5~7, 0=停用)"),
            ("cv_edge_aoi_line_min_length", 30, "int", "AOI 邊緣薄線偵測最小長度 px (投影法, 旁路 min_max_diff/solidity 過濾以抓faint 線狀缺陷; 0=停用)"),
            ("cv_edge_aoi_line_max_width", 3, "int", "AOI 邊緣薄線最大寬度 px (超過視為一般 component, 由 CC path 處理)"),
            ("aoi_edge_inspector", "cv", "string", "AOI 座標邊緣 inspector: 'cv' (傳統 CV) | 'patchcore' (PatchCore 模型) | 'fusion' (Phase 6 空間分權，CV 管 band+PC 管 interior)"),
            ("aoi_edge_boundary_band_px", 40, "int", "AOI 邊緣 fusion 模式 CV 管轄帶寬度 (polygon 邊往 panel 內延伸 px), 僅 inspector='fusion' 時生效, 0=等同 patchcore"),
            ("aoi_edge_pc_roi_inward_shift_enabled", True, "bool", "Phase 7: fusion 模式下 PC ROI 自動內移到距 polygon ≥ band_px 處，讓 PC feature map 完全脫離 panel 邊 discontinuity，進一步抑制近邊過檢；凹角 polygon 會 fallback"),
            # B0F 亮點偵測設定
            ("bright_spot_threshold", 200, "int", "絕對亮度上限 (超過直接判定亮點)"),
            ("bright_spot_min_area", 5, "int", "亮點最小連通面積 (px)"),
            ("bright_spot_median_kernel", 21, "int", "背景估計 median filter 核大小"),
            ("bright_spot_diff_threshold", 10, "int", "局部對比差異閾值"),
            ("black_mura_enabled", False, "bool", "B0F AOI 切塊啟用 DoG 8/64 輕微壓傷偵測（預設關閉）"),
            ("black_mura_threshold", 0.5, "float", "壓傷 DoG 原始灰階差門檻（未乘顯示增益，越低越敏感）"),
            ("black_mura_min_area", 100, "int", "壓傷 DoG 最小連通面積 (px)，獨立於亮點面積"),
            # 半黑半白畫面黑底白點偵測設定 (BWFHALF0/WBFHALF0)
            ("half_spot_diff_threshold", 10, "int", "半屏白點局部對比差異閾值 (BWFHALF0/WBFHALF0)"),
            ("half_spot_median_kernel", 21, "int", "半屏白點背景估計 median filter 核大小"),
            ("half_spot_min_area", 5, "int", "半屏白點最小連通面積 (px)"),
            ("half_spot_max_area", 2000, "int", "半屏白點最大連通面積 (px, 超過視為區塊異常判 OK; 實測真白點含光暈可達 ~1300px)"),
            ("half_spot_max_aspect_ratio", 3.0, "float", "半屏白點長寬比上限 (超過視為長條漏光判 OK)"),
            ("half_spot_black_region_threshold", 60, "int", "半屏黑區判定門檻 (AOI 鄰域中位灰階低於此值才檢測, 否則視為白區直接 OK)"),
            ("half_spot_abs_threshold", 200, "int", "半屏白點絕對亮度上限 (超過直接判定亮點)"),
            ("within_spec_judgment_rules", config.within_spec_judgment_rules, "dict", "規格內點狀不良判定條件（依機種/畫面/黑白點分開設定；dot_detection.segmentation_method 可選 background_diff、hysteresis(V2 雙參數組)、morph_hat、adaptive_mean、halo、auto 或 off 關閉）"),
            # 畫異設定
            ("image_abnormal_detection_enabled", config.image_abnormal_detection_enabled, "bool", "啟用推論前畫異預檢（只檢查 AOI Report 涉及畫面的產品 polygon 內平均亮度，低於下限或高於上限時回報 PCO05）"),
            ("image_abnormal_standard_mean_lower", config.image_abnormal_standard_mean_lower, "int", "STANDARD 產品區平均亮度下限"),
            ("image_abnormal_standard_mean_upper", config.image_abnormal_standard_mean_upper, "int", "STANDARD 產品區平均亮度上限"),
            ("image_abnormal_u0f00000_mean_lower", config.image_abnormal_u0f00000_mean_lower, "int", "U0F00000 產品區平均亮度下限"),
            ("image_abnormal_u0f00000_mean_upper", config.image_abnormal_u0f00000_mean_upper, "int", "U0F00000 產品區平均亮度上限"),
            ("image_abnormal_wgf50500_mean_lower", config.image_abnormal_wgf50500_mean_lower, "int", "WGF50500 產品區平均亮度下限"),
            ("image_abnormal_wgf50500_mean_upper", config.image_abnormal_wgf50500_mean_upper, "int", "WGF50500 產品區平均亮度上限"),
            ("image_abnormal_w0f00010_mean_lower", config.image_abnormal_w0f00010_mean_lower, "int", "W0F00010 產品區平均亮度下限"),
            ("image_abnormal_w0f00010_mean_upper", config.image_abnormal_w0f00010_mean_upper, "int", "W0F00010 產品區平均亮度上限"),
            ("image_abnormal_pwm00000_mean_lower", config.image_abnormal_pwm00000_mean_lower, "int", "PWM00000 產品區平均亮度下限"),
            ("image_abnormal_pwm00000_mean_upper", config.image_abnormal_pwm00000_mean_upper, "int", "PWM00000 產品區平均亮度上限"),
            ("image_abnormal_g0f00000_mean_lower", config.image_abnormal_g0f00000_mean_lower, "int", "G0F00000 產品區平均亮度下限"),
            ("image_abnormal_g0f00000_mean_upper", config.image_abnormal_g0f00000_mean_upper, "int", "G0F00000 產品區平均亮度上限"),
            ("image_abnormal_r0f00000_mean_lower", config.image_abnormal_r0f00000_mean_lower, "int", "R0F00000 產品區平均亮度下限"),
            ("image_abnormal_r0f00000_mean_upper", config.image_abnormal_r0f00000_mean_upper, "int", "R0F00000 產品區平均亮度上限"),
            ("image_abnormal_w0f00000_mean_lower", config.image_abnormal_w0f00000_mean_lower, "int", "W0F00000 產品區平均亮度下限"),
            ("image_abnormal_w0f00000_mean_upper", config.image_abnormal_w0f00000_mean_upper, "int", "W0F00000 產品區平均亮度上限"),
            ("image_abnormal_b0f00000_mean_lower", config.image_abnormal_b0f00000_mean_lower, "int", "B0F00000 產品區平均亮度下限"),
            ("image_abnormal_b0f00000_mean_upper", config.image_abnormal_b0f00000_mean_upper, "int", "B0F00000 產品區平均亮度上限"),
            # 回報結果設定
            ("report_black_dot_defect_code", config.report_black_dot_defect_code, "string", "QJPG 回報格式：黑點 defect code"),
            ("report_white_dot_defect_code", config.report_white_dot_defect_code, "string", "QJPG 回報格式：白點 defect code"),
            ("report_unknown_dot_defect_code", config.report_unknown_dot_defect_code, "string", "QJPG 回報格式：無法判斷黑/白點時使用的 defect code"),
            ("report_bomb_defect_code", config.report_bomb_defect_code, "string", "QJPG 回報格式：炸彈 defect code"),
            ("report_image_abnormal_defect_code", config.report_image_abnormal_defect_code, "string", "QJPG 回報格式：畫異 defect code"),
            # AOI 機檢座標設定
            ("grid_tiling_enabled", True, "bool", "啟用全面板 Grid Tiling 推論"),
            # 新架構 attribution 模式（找包含 AOI 座標的既存 grid tile 標屬性）成本近零，
            # 預設開啟，否則記錄頁的 🎯 AOI 機檢座標推論 區塊永遠不會出現。
            ("aoi_coord_inspection_enabled", True, "bool", "啟用 AOI 機檢座標推論"),
            ("aoi_heatmap_center_seed_enabled", config.aoi_heatmap_center_seed_enabled, "bool", "啟用 AOI 中心 seed 保護，Top% heatmap 額外保留 AOI 座標附近弱熱區"),
            ("bomb_area_force_detection_enabled", config.bomb_area_force_detection_enabled, "bool", "炸彈區域強制偵測：AOI Report 未給 Client 炸彈座標時補切 tile 偵測"),
            ("aoi_judgment_roi_enabled", config.aoi_judgment_roi_enabled, "bool", "AOI 限定範圍判定：只使用 AOI 產品座標判定範圍內的熱區；範圍外不參與判定。預設關閉。"),
            ("aoi_judgment_radius_px", config.aoi_judgment_radius_px, "int", "AOI 判定半徑：產品座標 X、Y 各 ±此數值（px），預設 25；與炸彈匹配容忍度分開設定。"),
            ("edge_aoi_min_tilt_deg", config.edge_aoi_min_tilt_deg, "float", "CAPI v2 邊緣 AOI 歪斜診斷門檻（度）。僅記錄玻璃傾斜日誌，切圖維持原圖整數移框不改像素。"),
            ("aoi_report_path_replace_from", "yuantu", "string", "報告路徑替換來源字串"),
            ("aoi_report_path_replace_to", "Report", "string", "報告路徑替換目標字串"),
            ("scratch_match_radius_product_px", config.scratch_match_radius_product_px, "int",
             "同片跨畫面刮痕配對半徑（0–10 產品像素，預設 10；0 停用）。需啟用 AOI 限定範圍與 OMIT 單一熱區確認，且同缺陷碼、無異碼鄰近干擾、AOI 距離 ≤ 半徑且實際熱區峰值距離 ≤ ceil(1.5×半徑) 才沿用。"),
            ("scratch_match_donor_min_score", config.scratch_match_donor_min_score, "float",
             "跨畫面刮痕沿用的來源畫面最低分數（0–0.9999，預設 0 沿用有效門檻；實際門檻取 max(有效門檻, 此值)）。調高可限制僅高信心刮痕帶動其他畫面沿用 OK。"),
        ]

        # 新架構：threshold_mapping / model_mapping 不灌進 DB，避免「首次啟動灌
        # 舊值 → 後續 yaml 改動被 DB 蓋掉」這條漏水路徑。這兩個 key 對 v2 而言
        # 屬於 bundle 內 yaml 自包含的設定，唯一來源就是 machine_config.yaml。
        if getattr(config, "is_new_architecture", False):
            params_def = [p for p in params_def if p[0] not in ("threshold_mapping", "model_mapping")]

        image_abnormal_default_migrations = {
            "image_abnormal_standard_mean_lower": (47, config.image_abnormal_standard_mean_lower),
            "image_abnormal_standard_mean_upper": (67, config.image_abnormal_standard_mean_upper),
            "image_abnormal_wgf50500_mean_lower": (50, config.image_abnormal_wgf50500_mean_lower),
            "image_abnormal_wgf50500_mean_upper": (70, config.image_abnormal_wgf50500_mean_upper),
            "image_abnormal_g0f00000_mean_lower": (46, config.image_abnormal_g0f00000_mean_lower),
            "image_abnormal_g0f00000_mean_upper": (66, config.image_abnormal_g0f00000_mean_upper),
            "image_abnormal_r0f00000_mean_lower": (50, config.image_abnormal_r0f00000_mean_lower),
            "image_abnormal_r0f00000_mean_upper": (70, config.image_abnormal_r0f00000_mean_upper),
            "image_abnormal_w0f00000_mean_lower": (49, config.image_abnormal_w0f00000_mean_lower),
            "image_abnormal_w0f00000_mean_upper": (69, config.image_abnormal_w0f00000_mean_upper),
            "image_abnormal_b0f00000_mean_lower": (0, config.image_abnormal_b0f00000_mean_lower),
            "image_abnormal_b0f00000_mean_upper": (12, config.image_abnormal_b0f00000_mean_upper),
        }
        image_abnormal_param_names = {
            name for name, _value, _ptype, _desc in params_def
            if name.startswith("image_abnormal_")
        }
        description_refresh_param_names = image_abnormal_param_names | {
            "side_white_detection_enabled",
            "aoi_judgment_roi_enabled",
            "inference_rotate_180_enabled",
            "dust_pixel_grid_filter_enabled",
            "dust_pixel_grid_blur_kernel",
            "cv_edge_light_leak_enabled",
            "cv_edge_light_leak_min_length",
            "cv_edge_light_leak_max_dust_overlap",
            "scratch_match_radius_product_px",
            "scratch_match_donor_min_score",
        }

        count = 0
        with self._lock:
            conn = self._get_conn()
            try:
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                for name, value, ptype, desc in params_def:
                    if name == "aoi_judgment_roi_enabled":
                        # Preserve the machine's old switch once; an explicit new value wins.
                        conn.execute(
                            "UPDATE config_params SET param_name = ? WHERE param_name = ? "
                            "AND NOT EXISTS (SELECT 1 FROM config_params WHERE param_name = ?)",
                            (name, "aoi_bomb_priority_enabled", name),
                        )
                        conn.execute("DELETE FROM config_params WHERE param_name = ?",
                                     ("aoi_bomb_priority_enabled",))
                    # 只在 DB 中尚無此參數時才新增
                    existing = conn.execute(
                        "SELECT id, param_value, param_type FROM config_params WHERE param_name = ?",
                        (name,)
                    ).fetchone()
                    if not existing:
                        value_json = json.dumps(value, ensure_ascii=False)
                        conn.execute(
                            """INSERT INTO config_params
                               (param_name, param_value, param_type, description, updated_at)
                               VALUES (?, ?, ?, ?, ?)""",
                            (name, value_json, ptype, desc, now)
                        )
                        count += 1
                    else:
                        if name in description_refresh_param_names:
                            conn.execute(
                                "UPDATE config_params SET description = ? WHERE param_name = ?",
                                (desc, name)
                            )
                        if name in image_abnormal_default_migrations:
                            old_default, new_default = image_abnormal_default_migrations[name]
                            current_value = self._decode_config_value(
                                existing["param_value"],
                                existing["param_type"],
                            )
                            if current_value == old_default:
                                new_value_json = json.dumps(new_default, ensure_ascii=False)
                                conn.execute(
                                    """UPDATE config_params
                                       SET param_value = ?, description = ?, updated_at = ?
                                       WHERE param_name = ?""",
                                    (new_value_json, desc, now, name)
                                )
                                conn.execute(
                                    """INSERT INTO config_change_history
                                       (param_name, old_value, new_value, change_reason, changed_by, changed_at)
                                       VALUES (?, ?, ?, ?, ?, ?)""",
                                    (
                                        name,
                                        existing["param_value"],
                                        new_value_json,
                                        "自動更新畫異 polygon mean 預設門檻",
                                        "system",
                                        now,
                                    )
                                )
                conn.commit()
                return count
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()

    @staticmethod
    def _decode_config_value(value_json: str, param_type: str) -> Any:
        """將 JSON 字串解碼為 Python 原生型別"""
        try:
            value = json.loads(value_json)
            if param_type == "float":
                return float(value)
            elif param_type == "int":
                return int(value)
            elif param_type == "dict":
                return dict(value) if value else {}
            return value
        except (json.JSONDecodeError, TypeError, ValueError):
            return value_json

    # ------------------------------------------------------------------
    # Training Job CRUD
    # ------------------------------------------------------------------

    def create_training_job(
        self,
        job_id: str,
        machine_id: str,
        panel_paths: list,
        training_params: Optional[Dict[str, Any]] = None,
        panel_modes: Optional[list] = None,
        training_scope: Optional[Dict[str, Any]] = None,
        training_data_source: Optional[Dict[str, Any]] = None,
        image_preprocess_pipeline: Optional[list] = None,
        preprocess_after_tiling: bool = False,
        tile_stride: Optional[int] = 256,
        image_preprocess_pipelines: Optional[Dict[str, list]] = None,
        grid_canonicalization: Optional[Dict[str, Any]] = None,
    ) -> int:
        """建立一筆新的訓練 job，初始 state 為 'preprocess'。回傳 rowid。

        training_params 為 step1 使用者覆寫的 PatchCore 超參數（JSON 序列化後寫入），
        None 表示完全使用 TrainingConfig 的 dataclass 預設值。

        panel_modes 為與 panel_paths 等長的 list，元素 full / inner_only / edge_only / corners_only。
        None 寫入 NULL，由 caller / get_*_training_job 視同全 full 處理。
        """
        # 用 `is not None` 而非 falsy；空 dict 與 None 語意不同（前者代表
        # 來源已驗證但無覆寫項，留給呼叫端決定是否要寫入）。
        params_json = json.dumps(training_params) if training_params is not None else None
        modes_json = json.dumps(panel_modes) if panel_modes is not None else None
        scope_json = json.dumps(training_scope) if training_scope is not None else None
        source_json = (
            json.dumps(training_data_source, ensure_ascii=False)
            if training_data_source is not None else None
        )
        preprocess_json = (
            json.dumps(image_preprocess_pipeline, ensure_ascii=False)
            if image_preprocess_pipeline is not None else None
        )
        preprocess_zones_json = (
            json.dumps(image_preprocess_pipelines, ensure_ascii=False)
            if image_preprocess_pipelines is not None else None
        )
        grid_canonicalization_json = (
            json.dumps(grid_canonicalization, ensure_ascii=False)
            if grid_canonicalization is not None else None
        )
        tile_stride_value = int(tile_stride) if tile_stride is not None else None
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            cur.execute(
                """INSERT INTO training_jobs
                   (job_id, machine_id, state, started_at, panel_paths, panel_modes,
                    training_params, training_scope, training_data_source,
                    image_preprocess_pipeline, image_preprocess_pipelines,
                    preprocess_after_tiling, tile_stride, grid_canonicalization)
                   VALUES (?, ?, 'preprocess', datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    job_id, machine_id, json.dumps(panel_paths), modes_json,
                    params_json, scope_json, source_json, preprocess_json, preprocess_zones_json,
                    1 if preprocess_after_tiling else 0, tile_stride_value,
                    grid_canonicalization_json,
                ),
            )
            conn.commit()
            return cur.lastrowid
        finally:
            conn.close()

    @staticmethod
    def _decode_training_job_row(cols: list, row: tuple) -> Dict:
        """共用解碼：JSON 欄位反序列化、舊 job 的 panel_modes 補成全 full。"""
        job = dict(zip(cols, row))
        if job.get("panel_paths"):
            job["panel_paths"] = json.loads(job["panel_paths"])
        else:
            job["panel_paths"] = []
        raw_modes = job.get("panel_modes")
        if raw_modes:
            job["panel_modes"] = json.loads(raw_modes)
        else:
            # 舊 job 沒有 panel_modes 欄位 → 視同全 full（與 8-panel wizard 前的行為一致）
            job["panel_modes"] = ["full"] * len(job["panel_paths"])
        raw_params = job.get("training_params")
        job["training_params"] = json.loads(raw_params) if raw_params else None
        raw_scope = job.get("training_scope")
        job["training_scope"] = json.loads(raw_scope) if raw_scope else None
        raw_source = job.get("training_data_source")
        job["training_data_source"] = (
            json.loads(raw_source) if raw_source else {"type": "inference_records"}
        )
        raw_preprocess = job.get("image_preprocess_pipeline")
        job["image_preprocess_pipeline"] = json.loads(raw_preprocess) if raw_preprocess else []
        raw_zone_preprocess = job.get("image_preprocess_pipelines")
        job["image_preprocess_pipelines"] = (
            json.loads(raw_zone_preprocess) if raw_zone_preprocess else {}
        )
        job["preprocess_after_tiling"] = bool(job.get("preprocess_after_tiling", 0))
        raw_tile_stride = job.get("tile_stride")
        job["tile_stride"] = int(raw_tile_stride) if raw_tile_stride else 512
        raw_grid_canonicalization = job.get("grid_canonicalization")
        job["grid_canonicalization"] = (
            json.loads(raw_grid_canonicalization)
            if raw_grid_canonicalization else {
                "enabled": False,
                "version": 1,
                "samples_per_cell": 3,
                "product_resolution": None,
                "coordinate_preserving": True,
            }
        )
        return job

    def get_training_job(self, job_id: str) -> Optional[Dict]:
        """依 job_id 查詢訓練 job，panel_paths / panel_modes / training_params 自動 JSON 反序列化。找不到回傳 None。"""
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            cur.execute("SELECT * FROM training_jobs WHERE job_id = ?", (job_id,))
            row = cur.fetchone()
            if not row:
                return None
            cols = [d[0] for d in cur.description]
            return self._decode_training_job_row(cols, row)
        finally:
            conn.close()

    def update_training_job_state(
        self,
        job_id: str,
        state: str,
        error_message: Optional[str] = None,
        output_bundle: Optional[str] = None,
    ) -> None:
        """更新訓練 job 的 state，並選擇性設定 error_message / output_bundle。
        state 為 'completed' 或 'failed' 時自動填入 completed_at。
        """
        fields = ["state = ?"]
        args: list = [state]
        if state in ("completed", "failed"):
            fields.append("completed_at = datetime('now')")
        if error_message is not None:
            fields.append("error_message = ?")
            args.append(error_message)
        if output_bundle is not None:
            fields.append("output_bundle = ?")
            args.append(output_bundle)
        args.append(job_id)
        conn = self._get_conn()
        try:
            conn.execute(
                f"UPDATE training_jobs SET {', '.join(fields)} WHERE job_id = ?",
                tuple(args),
            )
            conn.commit()
        finally:
            conn.close()

    def reset_failed_training_job_for_review(self, job_id: str) -> bool:
        """將仍保有 tile pool 的失敗 job 重設回 review，供原資料重試。"""
        conn = self._get_conn()
        try:
            cur = conn.execute(
                """UPDATE training_jobs
                      SET state = 'review',
                          completed_at = NULL,
                          output_bundle = NULL
                    WHERE job_id = ?
                      AND state = 'failed'
                      AND EXISTS (
                          SELECT 1
                            FROM training_tile_pool
                           WHERE training_tile_pool.job_id = training_jobs.job_id
                             AND training_tile_pool.source = 'ok'
                      )""",
                (job_id,),
            )
            conn.commit()
            return cur.rowcount == 1
        finally:
            conn.close()

    def get_active_training_job(self) -> Optional[Dict]:
        """回傳目前進行中的 job（preprocess / review / train），依 started_at DESC 取最新一筆。"""
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            cur.execute(
                """SELECT * FROM training_jobs
                   WHERE state IN ('preprocess', 'review', 'train')
                   ORDER BY started_at DESC LIMIT 1"""
            )
            row = cur.fetchone()
            if not row:
                return None
            cols = [d[0] for d in cur.description]
            return self._decode_training_job_row(cols, row)
        finally:
            conn.close()

    def list_active_training_jobs(self) -> List[Dict]:
        """回傳所有 state 在 (preprocess, review, train) 的 job，依 started_at DESC 排序。"""
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            cur.execute(
                """SELECT * FROM training_jobs
                   WHERE state IN ('preprocess', 'review', 'train')
                   ORDER BY started_at DESC"""
            )
            rows = cur.fetchall()
            if not rows:
                return []
            cols = [d[0] for d in cur.description]
            return [self._decode_training_job_row(cols, row) for row in rows]
        finally:
            conn.close()

    def list_retryable_training_jobs(self) -> List[Dict]:
        """回傳訓練失敗但仍保有 review tile 的 job。"""
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            cur.execute(
                """SELECT training_jobs.*
                     FROM training_jobs
                    WHERE training_jobs.state = 'failed'
                      AND EXISTS (
                          SELECT 1
                            FROM training_tile_pool
                           WHERE training_tile_pool.job_id = training_jobs.job_id
                             AND training_tile_pool.source = 'ok'
                      )
                    ORDER BY training_jobs.completed_at DESC,
                             training_jobs.started_at DESC"""
            )
            rows = cur.fetchall()
            if not rows:
                return []
            cols = [d[0] for d in cur.description]
            return [self._decode_training_job_row(cols, row) for row in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # training_tile_pool CRUD
    # ------------------------------------------------------------------

    def list_training_bomb_candidates(
        self,
        machine_id: str,
        lightings: Optional[Tuple[str, ...]] = None,
    ) -> List[Dict]:
        """列出同機種近 3 天推論紀錄內含 Client AOI 炸彈資料的來源影像。

        不依賴舊模型的 ``is_bomb`` 結果；呼叫端會直接依
        ``client_bomb_info`` 座標切 crop。B0F 黑畫面固定排除。
        """
        machine_id = str(machine_id or "").strip()
        if not machine_id:
            return []

        clean_lightings = tuple(
            str(lighting or "").strip().upper()
            for lighting in (lightings or ())
            if str(lighting or "").strip()
            and str(lighting or "").strip().upper() != "B0F00000"
        )
        if lightings is not None and not clean_lightings:
            return []

        conditions = [
            "ir.model_id = ?",
            "ir.created_at >= datetime('now', 'localtime', '-3 days')",
            "TRIM(COALESCE(ir.client_bomb_info, '')) != ''",
            "UPPER(im.image_name) NOT LIKE 'B0F00000%'",
        ]
        params: List[Any] = [machine_id]
        if clean_lightings:
            raw_prefixes = clean_lightings
            conditions.append(
                "(" + " OR ".join("UPPER(im.image_name) LIKE ?" for _ in raw_prefixes) + ")"
            )
            params.extend(f"{prefix}%" for prefix in raw_prefixes)
        where_sql = " AND ".join(conditions)

        conn = self._get_conn()
        try:
            rows = conn.execute(
                f"""SELECT
                        ir.id AS inference_record_id,
                        ir.glass_id, ir.model_id, ir.machine_no, ir.image_dir,
                        ir.resolution_x, ir.resolution_y,
                        ir.request_time, ir.client_bomb_info,
                        im.id AS image_result_id,
                        im.id AS source_result_id,
                        im.image_path, im.image_name,
                        im.image_width, im.image_height, im.otsu_bounds
                    FROM image_results im
                    JOIN inference_records ir ON ir.id = im.record_id
                    WHERE {where_sql}
                    ORDER BY ir.id DESC, im.id DESC""",
                tuple(params),
            ).fetchall()
        finally:
            conn.close()
        return [dict(row) for row in rows]

    def insert_tile_pool(self, job_id: str, tiles: list) -> list:
        """批次插入 tile pool 紀錄，回傳各列的 lastrowid 清單。"""
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            ids = []
            for t in tiles:
                cur.execute(
                    """INSERT INTO training_tile_pool
                       (job_id, lighting, zone, source, source_path, thumb_path,
                        panel_path, tile_index, tile_x, tile_y, tile_width, tile_height,
                        dataset_role, validation_label, validation_group, review_geometry)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (job_id, t["lighting"], t.get("zone"), t["source"],
                     t["source_path"], t.get("thumb_path"), t.get("panel_path"),
                     t.get("tile_index"), t.get("tile_x"), t.get("tile_y"),
                     t.get("tile_width"), t.get("tile_height"),
                     t.get("dataset_role", "train"), t.get("validation_label", ""),
                     t.get("validation_group", ""), json.dumps(t.get("review_geometry"))),
                )
                ids.append(cur.lastrowid)
            conn.commit()
            return ids
        finally:
            conn.close()

    def get_review_rules(self, machine_id, lighting, zone):
        conn = self._get_conn()
        try:
            row = conn.execute("SELECT rules FROM training_review_rules WHERE machine_id=? AND lighting=? AND zone=?",
                               (machine_id, lighting, zone)).fetchone()
            return json.loads(row[0]) if row else None
        finally:
            conn.close()

    def apply_review_exclusions(self, job_id, lighting, zone, rules, changes, *, save, expected_state):
        conn = self._get_conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            job = conn.execute("SELECT machine_id, state FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
            if not job or job["state"] != expected_state:
                raise ValueError("資料已凍結，請重新整理")
            updated = 0
            for tile_id, evidence in changes:
                cur = conn.execute("""UPDATE training_tile_pool SET decision='reject', auto_exclusion=?
                    WHERE id=? AND job_id=? AND lighting=? AND zone=? AND source='ok'
                      AND decision='accept' AND auto_exclusion IS NULL""",
                    (evidence, tile_id, job_id, lighting, zone))
                updated += cur.rowcount
            if save:
                conn.execute("INSERT OR REPLACE INTO training_review_rules VALUES (?,?,?,?)",
                             (job["machine_id"], lighting, zone, json.dumps(rules)))
            conn.commit()
            return updated
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def migrate_legacy_aapi_w0f00010_training_job(
        self,
        job_id: str,
        ordered_units: List[str],
    ) -> Dict[str, Any]:
        """將舊 AAPI job 內誤併入 WGF50500 的 W0F00010 tile 拆回獨立光源。

        舊版仍把 W0F00010 映射到 WGF50500，但 OK tile 的檔名與 NG tile
        的原圖路徑仍保留 W0F00010，可在不重切圖的情況下安全還原。只處理
        尚可審核的 job，並保留 tile id 與人工 decision。
        """
        unchanged = {
            "changed": False,
            "migrated_tiles": 0,
            "scope_updated": False,
        }
        conn = self._get_conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            job_row = conn.execute(
                "SELECT state, training_scope FROM training_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if not job_row or job_row["state"] not in ("review", "failed"):
                conn.commit()
                return unchanged

            marker = "%W0F00010%"
            updated = conn.execute(
                """UPDATE training_tile_pool
                      SET lighting = 'W0F00010'
                    WHERE job_id = ?
                      AND lighting = 'WGF50500'
                      AND (
                          UPPER(COALESCE(source_path, '')) LIKE ?
                          OR UPPER(COALESCE(thumb_path, '')) LIKE ?
                          OR UPPER(COALESCE(panel_path, '')) LIKE ?
                      )""",
                (job_id, marker, marker, marker),
            )
            migrated_tiles = int(updated.rowcount or 0)
            if migrated_tiles <= 0:
                conn.commit()
                return unchanged

            available_units = {
                f"{row['lighting']}-{row['zone']}"
                for row in conn.execute(
                    """SELECT DISTINCT lighting, zone
                         FROM training_tile_pool
                        WHERE job_id = ?
                          AND source = 'ok'
                          AND zone IN ('inner', 'edge')""",
                    (job_id,),
                ).fetchall()
            }

            raw_scope = job_row["training_scope"]
            try:
                scope = json.loads(raw_scope) if raw_scope else {}
            except (TypeError, json.JSONDecodeError):
                scope = {}
            if not isinstance(scope, dict):
                scope = {}

            selected_units = scope.get("selected_units")
            if isinstance(selected_units, list):
                selected = list(dict.fromkeys(str(unit) for unit in selected_units))
            else:
                selected = list(available_units)
                scope = {
                    "mode": "full",
                    "selected_units": selected,
                    "target_bundle_id": None,
                }

            selected_set = set(selected)
            for zone in ("inner", "edge"):
                w0_unit = f"W0F00010-{zone}"
                wgf_unit = f"WGF50500-{zone}"
                if w0_unit in available_units:
                    selected_set.add(w0_unit)
                if wgf_unit not in available_units:
                    selected_set.discard(wgf_unit)

            clean_order = list(dict.fromkeys(str(unit) for unit in ordered_units))
            ordered_selected = [unit for unit in clean_order if unit in selected_set]
            ordered_selected.extend(
                unit for unit in selected
                if unit in selected_set and unit not in ordered_selected
            )
            scope_updated = ordered_selected != selected
            if scope_updated:
                scope["selected_units"] = ordered_selected
                conn.execute(
                    "UPDATE training_jobs SET training_scope = ? WHERE job_id = ?",
                    (json.dumps(scope, ensure_ascii=False), job_id),
                )

            conn.commit()
            return {
                "changed": True,
                "migrated_tiles": migrated_tiles,
                "scope_updated": scope_updated,
            }
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def list_tile_pool(self, job_id: str, lighting: str = None, zone: str = None,
                       source: str = None, decision: str = None) -> list:
        """查詢 tile pool，支援 lighting / zone / source / decision 任意組合過濾。"""
        sql = "SELECT * FROM training_tile_pool WHERE job_id = ?"
        args = [job_id]
        for fld, val in [("lighting", lighting), ("zone", zone),
                         ("source", source), ("decision", decision)]:
            if val is not None:
                sql += f" AND {fld} = ?"
                args.append(val)
        sql += " ORDER BY id"
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            cur.execute(sql, tuple(args))
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
        finally:
            conn.close()

    def update_tile_decisions(self, job_id: str, tile_ids: list, decision: str) -> None:
        """批次更新指定 tile id 清單的 decision 欄位（空清單時為 no-op）。"""
        if not tile_ids:
            return
        placeholders = ",".join("?" * len(tile_ids))
        conn = self._get_conn()
        try:
            conn.execute(
                f"UPDATE training_tile_pool SET decision = ? WHERE job_id = ? AND id IN ({placeholders})",
                (decision, job_id, *tile_ids),
            )
            conn.commit()
        finally:
            conn.close()

    def retire_training_validation(self, job_id):
        """Return an editable wizard to train-only review, preserving include/exclude decisions."""
        conn = self._get_conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT state, training_params FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
            if not row or row["state"] != "review":
                return False
            params = json.loads(row["training_params"] or "{}")
            params.pop("validation_config", None)
            conn.execute("UPDATE training_jobs SET training_params=? WHERE job_id=?",
                         (json.dumps(params, ensure_ascii=False), job_id))
            conn.execute("""UPDATE training_tile_pool SET dataset_role='train',
                validation_label='', validation_group='' WHERE job_id=?""", (job_id,))
            conn.commit()
            return True
        finally:
            conn.close()

    def migrate_panel_validation_review(self, job_id):
        """Upgrade unfinished automatic reviews, preserving every include/exclude decision."""
        from capi_training_validation import normalize_validation_config
        conn = self._get_conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT state, training_params, panel_paths, panel_modes FROM training_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row or row[0] != "review":
                return
            params = json.loads(row[1] or "{}")
            config = params.get("validation_config") or {}
            if config.get("split_mode") not in ("auto_batch", "auto_panel"):
                return
            if config["split_mode"] == "auto_panel" and all("zones" in p for p in config["panels"].values()):
                return
            paths = json.loads(row[2])
            modes = json.loads(row[3]) if row[3] else ["full"] * len(paths)
            config = normalize_validation_config({**config, "split_mode": "auto_panel", "panels": {
                path: {"group": Path(path).name} if config["split_mode"] == "auto_batch" else panel
                for path, panel in config["panels"].items()}}, paths, modes)
            for path, panel in config["panels"].items():
                conn.execute(
                    "UPDATE training_tile_pool SET dataset_role = ?, validation_group = ? "
                    "WHERE job_id = ? AND panel_path = ? COLLATE NOCASE AND source = 'ok'",
                    (panel["role"], panel["group"], job_id, path),
                )
            params["validation_config"] = config
            conn.execute("UPDATE training_jobs SET training_params = ? WHERE job_id = ?",
                         (json.dumps(params, ensure_ascii=False), job_id))
            conn.commit()
        finally:
            conn.close()

    def update_validation_review(self, job_id, tile_ids, *, label=None, decision=None, allow_training_labels=False):
        """Freeze labels/decisions once the wizard leaves review (atomic SQL guard)."""
        if not tile_ids:
            return 0
        if label not in (None, "", "ok", "ng") or decision not in (None, "accept", "reject"):
            raise ValueError("invalid validation review")
        field, value = ("validation_label", label) if label is not None else ("decision", decision)
        if value is None:
            raise ValueError("label or decision required")
        role_guard = " AND dataset_role IN ('calibration', 'acceptance')" if label is not None else ""
        if label is not None and allow_training_labels:
            role_guard = " AND dataset_role IN ('train', 'calibration', 'acceptance') AND validation_group != ''"
        placeholders = ",".join("?" * len(tile_ids))
        conn = self._get_conn()
        try:
            cur = conn.execute(
                f"UPDATE training_tile_pool SET {field} = ? WHERE job_id = ? "
                f"AND id IN ({placeholders}){role_guard} "
                "AND EXISTS (SELECT 1 FROM training_jobs j WHERE j.job_id = training_tile_pool.job_id AND j.state = 'review')",
                (value, job_id, *tile_ids),
            )
            if cur.rowcount != len(set(tile_ids)):
                conn.rollback()
                return 0
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()

    def cleanup_tile_pool(self, job_id: str) -> None:
        """刪除 job 的所有 tile pool 紀錄（thumb 檔不刪，由 caller 處理）。"""
        conn = self._get_conn()
        try:
            conn.execute("DELETE FROM training_tile_pool WHERE job_id = ?", (job_id,))
            conn.commit()
        finally:
            conn.close()

    def delete_tile_pool_by_source_paths(self, job_id: str, source_paths: list) -> int:
        """依 source_path 刪除指定 job 的 tile pool 紀錄，回傳刪除筆數。"""
        paths = [str(p) for p in source_paths if str(p).strip()]
        if not job_id or not paths:
            return 0
        placeholders = ",".join("?" * len(paths))
        conn = self._get_conn()
        try:
            cur = conn.execute(
                f"DELETE FROM training_tile_pool WHERE job_id = ? AND source_path IN ({placeholders})",
                (job_id, *paths),
            )
            conn.commit()
            return int(cur.rowcount or 0)
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # tile_score_cache CRUD
    # ------------------------------------------------------------------

    def insert_score_cache(self, rows: list) -> None:
        """批次 UPSERT (tile_id, scoring_bundle_id) → score。空清單 no-op。"""
        if not rows:
            return
        conn = self._get_conn()
        try:
            conn.executemany(
                """INSERT INTO tile_score_cache
                       (tile_id, scoring_bundle_id, score, computed_at)
                   VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                   ON CONFLICT(tile_id, scoring_bundle_id)
                   DO UPDATE SET score = excluded.score,
                                 computed_at = CURRENT_TIMESTAMP""",
                [(r["tile_id"], r["scoring_bundle_id"], r["score"]) for r in rows],
            )
            conn.commit()
        finally:
            conn.close()

    def get_score_cache(self, scoring_bundle_id: int, tile_ids: list) -> dict:
        """回傳 {tile_id: score}，只包含 cache 中存在的 row。空 tile_ids → 空 dict。"""
        if not tile_ids:
            return {}
        placeholders = ",".join("?" * len(tile_ids))
        conn = self._get_conn()
        try:
            cur = conn.execute(
                f"""SELECT tile_id, score FROM tile_score_cache
                    WHERE scoring_bundle_id = ? AND tile_id IN ({placeholders})""",
                (scoring_bundle_id, *tile_ids),
            )
            return {row[0]: row[1] for row in cur.fetchall()}
        finally:
            conn.close()

    def delete_score_cache(self, scoring_bundle_id: int = None,
                           tile_ids: list = None,
                           lighting: str = None, zone: str = None) -> int:
        """彈性刪除 cache。回傳刪除筆數。

        - scoring_bundle_id only: 清該 bundle 全部
        - tile_ids only: 清這些 tile 在所有 bundle 的分
        - scoring_bundle_id + lighting + zone: 清該 bundle 對該 lighting+zone tile 的分
          （join training_tile_pool 過濾）
        """
        conn = self._get_conn()
        try:
            if scoring_bundle_id is not None and lighting is not None and zone is not None:
                cur = conn.execute(
                    """DELETE FROM tile_score_cache
                       WHERE scoring_bundle_id = ?
                         AND tile_id IN (
                           SELECT id FROM training_tile_pool
                           WHERE lighting = ? AND zone = ?
                         )""",
                    (scoring_bundle_id, lighting, zone),
                )
            elif tile_ids:
                placeholders = ",".join("?" * len(tile_ids))
                cur = conn.execute(
                    f"DELETE FROM tile_score_cache WHERE tile_id IN ({placeholders})",
                    tuple(tile_ids),
                )
            elif scoring_bundle_id is not None:
                cur = conn.execute(
                    "DELETE FROM tile_score_cache WHERE scoring_bundle_id = ?",
                    (scoring_bundle_id,),
                )
            else:
                return 0
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # model_registry CRUD
    # ------------------------------------------------------------------

    def register_model_bundle(self, info: dict) -> int:
        """新增一筆 model_registry 紀錄，is_active 預設為 0，回傳 rowid。"""
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            cur.execute(
                """INSERT INTO model_registry
                   (machine_id, bundle_path, trained_at, panel_count, inner_tile_count,
                    edge_tile_count, ng_tile_count, bundle_size_bytes, is_active, job_id, notes)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (info["machine_id"], info["bundle_path"], info["trained_at"],
                 info.get("panel_count"), info.get("inner_tile_count"),
                 info.get("edge_tile_count"), info.get("ng_tile_count"),
                 info.get("bundle_size_bytes"), 0, info.get("job_id"), info.get("notes")),
            )
            conn.commit()
            return cur.lastrowid
        finally:
            conn.close()

    def list_model_bundles(self, machine_id: str = None) -> list:
        """列出 model_registry 紀錄，可選擇依 machine_id 過濾，依 trained_at DESC 排序。"""
        sql = "SELECT * FROM model_registry"
        args: tuple = ()
        if machine_id:
            sql += " WHERE machine_id = ?"
            args = (machine_id,)
        sql += " ORDER BY trained_at DESC"
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            cur.execute(sql, args)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
        finally:
            conn.close()

    def get_active_model_bundle(self) -> Optional[Dict]:
        """取得目前 active bundle；若資料異常有多筆，取最後啟用的一筆。"""
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT * FROM model_registry WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
            )
            row = cur.fetchone()
            if not row:
                return None
            cols = [d[0] for d in cur.description]
            return dict(zip(cols, row))
        finally:
            conn.close()

    def get_model_bundle(self, bundle_id: int) -> Optional[Dict]:
        """依 id 查詢單筆 model_registry，找不到回傳 None。"""
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            cur.execute("SELECT * FROM model_registry WHERE id = ?", (bundle_id,))
            row = cur.fetchone()
            if not row:
                return None
            cols = [d[0] for d in cur.description]
            return dict(zip(cols, row))
        finally:
            conn.close()

    def set_bundle_active(self, bundle_id: int, active: bool) -> None:
        """設定指定 bundle 的 is_active 狀態。"""
        conn = self._get_conn()
        try:
            conn.execute(
                "UPDATE model_registry SET is_active = ? WHERE id = ?",
                (1 if active else 0, bundle_id),
            )
            conn.commit()
        finally:
            conn.close()

    def update_model_bundle_notes(self, bundle_id: int, notes: str) -> bool:
        """更新指定 bundle 的使用者備註，回傳是否有更新到資料列。"""
        conn = self._get_conn()
        try:
            cur = conn.execute(
                "UPDATE model_registry SET notes = ? WHERE id = ?",
                (notes, bundle_id),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def list_auto_model_switch_rules(self) -> List[Dict]:
        """列出自動切換規則，附帶目前 bundle 顯示欄位。"""
        conn = self._get_conn()
        try:
            rows = conn.execute(
                """SELECT r.*, b.machine_id, b.bundle_path, b.trained_at, b.is_active
                     FROM auto_model_switch_rules r
                     LEFT JOIN model_registry b ON b.id = r.bundle_id
                    ORDER BY CASE WHEN r.series_prefix = '__DEFAULT__' THEN 0 ELSE 1 END,
                             r.series_prefix, r.match_mode"""
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_auto_model_switch_rule_by_series(
        self, series_prefix: str, match_mode: str = "prefix",
    ) -> Optional[Dict]:
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT * FROM auto_model_switch_rules WHERE series_prefix = ? AND match_mode = ?",
                (series_prefix, match_mode),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_default_auto_model_switch_rule(self) -> Optional[Dict]:
        return self.get_auto_model_switch_rule_by_series("__DEFAULT__")

    def upsert_auto_model_switch_rule(
        self,
        series_prefix: str,
        bundle_id: int,
        notes: str = "",
        rule_id: int = None,
        match_mode: str = "prefix",
    ) -> Dict:
        """新增或更新一筆自動切換規則。"""
        from capi_auto_model_switch import DEFAULT_SERIES_PREFIX, normalize_series_prefix

        series_prefix = normalize_series_prefix(series_prefix, match_mode)
        if series_prefix == DEFAULT_SERIES_PREFIX:
            match_mode = "prefix"
        with self._lock:
            conn = self._get_conn()
            try:
                bundle = conn.execute(
                    "SELECT id FROM model_registry WHERE id = ?",
                    (bundle_id,),
                ).fetchone()
                if not bundle:
                    raise ValueError(f"bundle_id={bundle_id} 不存在")

                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if rule_id:
                    cur = conn.execute(
                        """UPDATE auto_model_switch_rules
                              SET series_prefix = ?, match_mode = ?, bundle_id = ?, notes = ?, updated_at = ?
                            WHERE id = ?""",
                        (series_prefix, match_mode, bundle_id, notes or "", now, rule_id),
                    )
                    if cur.rowcount == 0:
                        raise ValueError(f"auto_model_switch_rules id={rule_id} 不存在")
                    saved_id = rule_id
                else:
                    existing = conn.execute(
                        "SELECT id FROM auto_model_switch_rules WHERE series_prefix = ? AND match_mode = ?",
                        (series_prefix, match_mode),
                    ).fetchone()
                    if existing:
                        saved_id = int(existing["id"])
                        conn.execute(
                            """UPDATE auto_model_switch_rules
                                  SET bundle_id = ?, notes = ?, updated_at = ?
                                WHERE id = ?""",
                            (bundle_id, notes or "", now, saved_id),
                        )
                    else:
                        cur = conn.execute(
                            """INSERT INTO auto_model_switch_rules
                               (series_prefix, match_mode, bundle_id, notes, created_at, updated_at)
                               VALUES (?, ?, ?, ?, ?, ?)""",
                            (series_prefix, match_mode, bundle_id, notes or "", now, now),
                        )
                        saved_id = cur.lastrowid

                conn.commit()
                row = conn.execute(
                    """SELECT r.*, b.machine_id, b.bundle_path, b.trained_at, b.is_active
                         FROM auto_model_switch_rules r
                         LEFT JOIN model_registry b ON b.id = r.bundle_id
                        WHERE r.id = ?""",
                    (saved_id,),
                ).fetchone()
                return dict(row)
            except sqlite3.IntegrityError as e:
                conn.rollback()
                raise ValueError(f"自動切換規則不可重複: {series_prefix}") from e
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def delete_auto_model_switch_rule(self, rule_id: int) -> bool:
        with self._lock:
            conn = self._get_conn()
            try:
                cur = conn.execute(
                    "DELETE FROM auto_model_switch_rules WHERE id = ?",
                    (rule_id,),
                )
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def add_auto_model_switch_history(self, entry: Dict) -> int:
        conn = self._get_conn()
        try:
            cur = conn.execute(
                """INSERT INTO auto_model_switch_history
                   (requested_model_id, series_prefix, previous_bundle_id,
                    previous_bundle_label, target_bundle_id, target_bundle_label,
                    action, status, message)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    entry.get("requested_model_id", ""),
                    entry.get("series_prefix", ""),
                    entry.get("previous_bundle_id"),
                    entry.get("previous_bundle_label", ""),
                    entry.get("target_bundle_id"),
                    entry.get("target_bundle_label", ""),
                    entry.get("action", ""),
                    entry.get("status", ""),
                    entry.get("message", ""),
                ),
            )
            conn.commit()
            return cur.lastrowid
        finally:
            conn.close()

    def list_auto_model_switch_history(
        self,
        limit: int = 100,
        series_prefix: str = "",
        status: str = "",
    ) -> List[Dict]:
        sql = "SELECT * FROM auto_model_switch_history"
        where = []
        args: List[Any] = []
        if series_prefix:
            where.append("series_prefix = ?")
            args.append(series_prefix)
        if status:
            where.append("status = ?")
            args.append(status)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY checked_at DESC, id DESC LIMIT ?"
        args.append(limit)

        conn = self._get_conn()
        try:
            rows = conn.execute(sql, tuple(args)).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def deactivate_other_bundles_for_machine(self, machine_id: str, except_id: int) -> None:
        """將指定機種下除 except_id 外的所有 bundle 設為 is_active = 0。"""
        conn = self._get_conn()
        try:
            conn.execute(
                "UPDATE model_registry SET is_active = 0 WHERE machine_id = ? AND id != ?",
                (machine_id, except_id),
            )
            conn.commit()
        finally:
            conn.close()

    def deactivate_all_bundles(self, except_id: int) -> None:
        """將除 except_id 外的所有 bundle 設為 is_active = 0（跨 machine_id）。"""
        conn = self._get_conn()
        try:
            conn.execute(
                "UPDATE model_registry SET is_active = 0 WHERE id != ?",
                (except_id,),
            )
            conn.commit()
        finally:
            conn.close()

    def list_training_panels_for_machine(
        self,
        machine_id: str = "",
        days: int = 3,
        limit: int = 100,
        machine_id_prefix: str = "",
        *,
        machine_judgments: Tuple[str, ...] = ("OK",),
    ) -> list:
        """回傳近 N 天符合指定 AOI 判定的 inference_records。

        供訓練 wizard 第一步選擇訓練樣本使用。
        machine_id 為空時回傳所有機種，供 UI 從最近推論紀錄直接挑選。
        machine_id_prefix 用於局部重訓：依料號前綴找同 family panel。
        """
        days = max(1, min(int(days or 3), 3))
        machine_id = str(machine_id or "").strip()
        machine_id_prefix = str(machine_id_prefix or "").strip()
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            judgment_placeholders = ", ".join("?" for _ in machine_judgments)
            params = [*machine_judgments, f"-{days}"]
            where = [
                f"machine_judgment IN ({judgment_placeholders})",
                "created_at >= datetime('now', ? || ' days')",
            ]
            if machine_id_prefix:
                where.append("substr(model_id, 1, ?) = ?")
                params.extend([len(machine_id_prefix), machine_id_prefix])
            elif machine_id:
                where.append("model_id = ?")
                params.append(machine_id)
            params.append(limit)
            cur.execute(
                f"""SELECT id, glass_id, model_id, machine_no,
                           resolution_x, resolution_y,
                           machine_judgment, ai_judgment, image_dir,
                           request_time, created_at
                    FROM inference_records
                    WHERE {' AND '.join(where)}
                    ORDER BY created_at DESC LIMIT ?""",
                params,
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
        finally:
            conn.close()

    def get_inference_panel_resolutions(self, panel_paths: list) -> Dict[str, Tuple[int, int]]:
        """Return the latest valid Client resolution for each selected image_dir."""
        clean_paths = list(dict.fromkeys(str(path) for path in panel_paths if str(path)))
        if not clean_paths:
            return {}
        placeholders = ",".join("?" for _ in clean_paths)
        conn = self._get_conn()
        try:
            cur = conn.cursor()
            cur.execute(
                f"""SELECT image_dir, resolution_x, resolution_y, id
                    FROM inference_records
                    WHERE image_dir IN ({placeholders})
                    ORDER BY id DESC""",
                clean_paths,
            )
            result: Dict[str, Tuple[int, int]] = {}
            for image_dir, width, height, _record_id in cur.fetchall():
                key = str(image_dir or "")
                if key in result:
                    continue
                try:
                    resolution = (int(width), int(height))
                except (TypeError, ValueError):
                    continue
                if resolution[0] > 0 and resolution[1] > 0:
                    result[key] = resolution
            return result
        finally:
            conn.close()

    def delete_model_bundle(self, bundle_id: int) -> None:
        """刪除指定 id 的 model_registry 紀錄。"""
        conn = self._get_conn()
        try:
            conn.execute("DELETE FROM model_registry WHERE id = ?", (bundle_id,))
            conn.commit()
        finally:
            conn.close()


def track_client_model_switch(
    db, baseline: dict, lock, parsed: dict, switched_at: Optional[str] = None,
) -> None:
    """依機台追蹤 client 回報機種；偵測到切換時寫入 model_switch_events。

    - 首次回報（無基線）只建基線，不產生提醒事件。
    - 空機種或空機台略過（不建基線、不清基線）。
    - baseline 由呼叫方持有（server_status.last_model_by_machine），
      lock 用 server_status.lock；DB 寫入在鎖外進行，由 server 背景佇列呼叫。
    - switched_at 保留排入佇列時的時間，避免 DB 等待延長提醒期限。
    """
    if not parsed:
        return  # 解析失敗的錯誤路徑沒有機種可追蹤
    machine_no = str(parsed.get("machine_no") or "").strip()
    model_id = str(parsed.get("model_id") or "").strip()
    if not machine_no or not model_id:
        return
    with lock:
        previous = baseline.get(machine_no)
        if previous == model_id:
            return
        baseline[machine_no] = model_id
    if previous is None:
        return  # 首次回報：只建基線
    try:
        db.record_model_switch_event(machine_no, previous, model_id, switched_at=switched_at)
        logger.info("[ClientModelSwitch] %s 機種切換：%s → %s", machine_no, previous, model_id)
    except Exception as e:
        logger.warning("[ClientModelSwitch] 寫入機種切換事件失敗: %s", e)


if __name__ == "__main__":
    import tempfile
    import os

    print("=" * 60)
    print("CAPI Database Module Test")
    print("=" * 60)

    # 使用暫存檔測試
    test_db_path = os.path.join(tempfile.gettempdir(), "capi_test.db")
    db = CAPIDatabase(test_db_path)
    print(f"✅ Database created: {test_db_path}")

    # 測試寫入
    record_id = db.save_inference_record(
        glass_id="YPB21Y015A13",
        model_id="GN156HCAB6G0S",
        machine_no="CAPI1403",
        resolution=(1920, 1080),
        machine_judgment="OK",
        ai_judgment="NG@G0F00000(1024,512)",
        image_dir="/capi01/TIANMU/yuantu/GN116BCAA240S/20260225/T55BR592AE22",
        total_images=5,
        ng_images=1,
        ng_details='[{"image": "G0F00000.png", "tiles": [{"x": 1024, "y": 512, "score": 0.85}]}]',
        request_time="2026-02-25 17:00:00",
        response_time="2026-02-25 17:00:05",
        processing_seconds=5.23,
        heatmap_dir="/data/capi_ai/heatmaps/20260225/YPB21Y015A13",
        image_results_data=[
            {
                "image_path": "/capi01/test/G0F00000.png",
                "image_name": "G0F00000.png",
                "image_width": 6576,
                "image_height": 4384,
                "otsu_bounds": "20,20,6556,3384",
                "tile_count": 78,
                "excluded_tiles": 2,
                "anomaly_count": 1,
                "max_score": 0.85,
                "is_ng": 1,
                "is_dust_only": 0,
                "is_bomb": 0,
                "inference_time_ms": 4200.0,
                "heatmap_path": "/data/capi_ai/heatmaps/20260225/YPB21Y015A13/overview_G0F00000.png",
                "tiles": [
                    {
                        "tile_id": 15,
                        "x": 1024, "y": 512, "width": 512, "height": 512,
                        "score": 0.85, "is_anomaly": 1,
                        "is_dust": 0, "dust_iou": 0.0,
                        "is_bomb": 0, "bomb_code": "",
                        "peak_x": 1280, "peak_y": 768,
                        "heatmap_path": "/data/capi_ai/heatmaps/20260225/YPB21Y015A13/heatmap_G0F00000_tile15.png"
                    }
                ]
            }
        ]
    )
    print(f"✅ Record saved, ID: {record_id}")

    # 測試查詢
    records = db.query_by_glass_id("YPB21Y015A13")
    print(f"✅ Query by glass_id: {len(records)} records found")

    # 測試詳細查詢
    detail = db.get_record_detail(record_id)
    print(f"✅ Record detail: {detail['glass_id']} / AI={detail['ai_judgment']}")
    print(f"   Images: {len(detail['images'])}")
    if detail['images']:
        img = detail['images'][0]
        print(f"   - {img['image_name']}: tiles={img['tile_count']}, NG={img['is_ng']}")
        print(f"     Anomaly tiles: {len(img['tiles'])}")

    # 測試統計
    stats = db.get_statistics(days=30)
    print(f"✅ Statistics: total={stats['total_records']}")

    # 測試最近記錄
    recent = db.query_recent(10)
    print(f"✅ Recent records: {len(recent)}")

    # 測試搜尋
    results, total = db.search_records(machine_no="CAPI1403")
    print(f"✅ Search by machine: {len(results)} results (total: {total})")

    # 清理
    os.remove(test_db_path)
    print(f"\n✅ All tests passed! Test DB removed.")
