"""歷史班報：指定日期＋班別的線體端統計（DB 層與 API 層）。"""
import io
import json
import sqlite3
from datetime import datetime, timedelta

import pytest

from capi_database import CAPIDatabase
from capi_web import CAPIWebHandler


def _insert_record(
    db_path,
    glass_id,
    ai_judgment,
    created_at,
    machine_judgment="OK",
):
    """以明確 created_at / machine_judgment 直接寫入一筆 inference_records。"""
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """INSERT INTO inference_records
           (glass_id, model_id, machine_no, resolution_x, resolution_y,
            machine_judgment, ai_judgment, image_dir, total_images, ng_images,
            ng_details, request_time, response_time, processing_seconds, created_at)
           VALUES (?, 'MODEL_A', 'M1', 0, 0, ?, ?, '', 0, 0, '[]', ?, ?, 0.0, ?)""",
        (glass_id, machine_judgment, ai_judgment, created_at, created_at, created_at),
    )
    conn.commit()
    conn.close()


# ── get_shift_statistics_for：白班窗口 07:30 ~ 19:30 ─────────

def test_shift_report_day_shift_window_boundaries(tmp_path):
    """白班：含 07:30 與 19:29，排除 07:29 與 19:30。"""
    db_path = tmp_path / "line.db"
    db = CAPIDatabase(db_path)
    day = "2026-01-20"
    _insert_record(db_path, "BEFORE", "OK", f"{day} 07:29:59")
    _insert_record(db_path, "START", "OK", f"{day} 07:30:00")
    _insert_record(db_path, "END", "NG", f"{day} 19:29:59")
    _insert_record(db_path, "AFTER", "OK", f"{day} 19:30:00")

    stats = db.get_shift_statistics_for(day, "day")

    assert stats["total"] == 2
    assert stats["ok_count"] == 1
    assert stats["ng_count"] == 1


def test_shift_report_night_shift_crosses_midnight(tmp_path):
    """晚班（夜班）：當日 19:30 ~ 隔日 07:30，跨日歸屬起班日。"""
    db_path = tmp_path / "line.db"
    db = CAPIDatabase(db_path)
    day = "2026-01-20"
    _insert_record(db_path, "BEFORE", "OK", f"{day} 19:29:59")
    _insert_record(db_path, "START", "OK", f"{day} 19:30:00")
    _insert_record(db_path, "MID", "NG", "2026-01-21 00:10:00")
    _insert_record(db_path, "END", "OK", "2026-01-21 07:29:59")
    _insert_record(db_path, "AFTER", "OK", "2026-01-21 07:30:00")

    stats = db.get_shift_statistics_for(day, "night")

    assert stats["total"] == 3
    assert stats["ok_count"] == 2
    assert stats["ng_count"] == 1
    assert stats["shift_name"] == "夜班"
    assert stats["time_range"] == "01/20 19:30 ~ 01/21 07:30"


def test_shift_report_counts_aoi_ng_and_err(tmp_path):
    """AOI 排片率分子 = machine_judgment 非空且非 OK；ERR 計入投入。"""
    db_path = tmp_path / "line.db"
    db = CAPIDatabase(db_path)
    day = "2026-01-20"
    _insert_record(db_path, "G1", "OK", f"{day} 10:00:00", machine_judgment="OK")
    _insert_record(db_path, "G2", "OK", f"{day} 10:01:00", machine_judgment="NG")
    _insert_record(db_path, "G3", "NG", f"{day} 10:02:00", machine_judgment="NG")
    _insert_record(db_path, "G4", "ERR:timeout", f"{day} 10:03:00", machine_judgment="")

    stats = db.get_shift_statistics_for(day, "day")

    assert stats["total"] == 4
    assert stats["aoi_ng_count"] == 2
    assert stats["ng_count"] == 1
    assert stats["err_count"] == 1


def test_shift_report_empty_shift_returns_zeros(tmp_path):
    db = CAPIDatabase(tmp_path / "line.db")
    stats = db.get_shift_statistics_for("2026-01-20", "day")
    assert stats["total"] == 0
    assert (stats["ok_count"] or 0) == 0
    assert (stats["ng_count"] or 0) == 0
    assert stats["shift_name"] == "白班"
    assert stats["ok_s_count"] == 0


def test_shift_report_counts_only_formal_ok_s_per_inference(tmp_path):
    """側拍改善按檢測次數計數，OK/OK-i 不重複計改善，ERR 仍在分母。"""
    db_path = tmp_path / "line.db"
    db = CAPIDatabase(db_path)
    for index, judgment in enumerate(["OK", "OK-i", "OK-s", "OK-s", "NG:CSJBL", "ERR:timeout"]):
        _insert_record(db_path, "SAME_GLASS", judgment, f"2026-01-20 10:00:0{index}")
    _insert_record(db_path, "OUTSIDE", "OK-s", "2026-01-20 19:30:00")

    stats = db.get_shift_statistics_for("2026-01-20", "day")
    assert stats["total"] == 6
    assert stats["ok_count"] == 4
    assert stats["ok_s_count"] == 2
    assert stats["ng_count"] == 1
    assert stats["err_count"] == 1
    assert db.get_shift_statistics(datetime(2026, 1, 20, 11))["ok_s_count"] == 2

    responses = []
    _make_handler(db, responses)._handle_api_shift_report({"date": ["2026-01-20"], "shift": ["day"]})
    status, payload, headers = responses[-1]
    assert status == 200
    assert payload["ok_s_count"] == 2
    assert headers["Access-Control-Allow-Origin"] == "*"


def test_ok_s_series_and_single_shift_agree_across_midnight(tmp_path):
    db_path = tmp_path / "line.db"
    db = CAPIDatabase(db_path)
    for index, timestamp in enumerate(["2026-01-20 19:29:59", "2026-01-20 19:30:00",
                                       "2026-01-21 02:00:00", "2026-01-21 07:29:59",
                                       "2026-01-21 07:30:00"]):
        _insert_record(db_path, f"S{index}", "OK-s", timestamp)
    series = db.get_shift_series("2026-01-20", "2026-01-21")
    assert [item["ok_s_count"] for item in series] == [1, 3, 1, 0]
    for item in series:
        single = db.get_shift_statistics_for(item["date"], item["shift"])
        assert item["ok_s_count"] == single["ok_s_count"]


def test_shift_report_rejects_invalid_shift(tmp_path):
    db = CAPIDatabase(tmp_path / "line.db")
    with pytest.raises(ValueError):
        db.get_shift_statistics_for("2026-01-20", "evening")


def test_shift_report_rejects_invalid_date(tmp_path):
    db = CAPIDatabase(tmp_path / "line.db")
    with pytest.raises(ValueError):
        db.get_shift_statistics_for("2026/01/20", "day")


# ── /api/shift_report ────────────────────────────────────────

def _make_handler(db, responses):
    handler = object.__new__(CAPIWebHandler)
    handler.db = db
    handler.headers = {}
    handler._send_json = lambda data, status=200, headers=None: responses.append(
        (status, data, headers or {})
    )
    return handler


def test_shift_report_api_returns_counts_with_cors(tmp_path):
    db_path = tmp_path / "line.db"
    db = CAPIDatabase(db_path)
    _insert_record(db_path, "G1", "OK", "2026-01-20 10:00:00")
    _insert_record(db_path, "G2", "NG", "2026-01-20 11:00:00", machine_judgment="NG")

    responses = []
    handler = _make_handler(db, responses)
    handler._handle_api_shift_report({"date": ["2026-01-20"], "shift": ["day"]})

    status, payload, headers = responses[-1]
    assert status == 200
    assert headers.get("Access-Control-Allow-Origin") == "*"
    assert payload["date"] == "2026-01-20"
    assert payload["shift"] == "day"
    assert payload["shift_name"] == "白班"
    assert payload["total"] == 2
    assert payload["ok_count"] == 1
    assert payload["ng_count"] == 1
    assert payload["aoi_ng_count"] == 1
    assert payload["err_count"] == 0
    assert payload["time_range"] == "01/20 07:30 ~ 01/20 19:30"
    assert payload["start"] == "2026-01-20 07:30:00"
    assert payload["end"] == "2026-01-20 19:30:00"


def test_shift_report_api_rejects_missing_or_invalid_params(tmp_path):
    db = CAPIDatabase(tmp_path / "line.db")
    responses = []
    handler = _make_handler(db, responses)

    handler._handle_api_shift_report({})
    assert responses[-1][0] == 400

    handler._handle_api_shift_report({"date": ["2026-01-20"]})
    assert responses[-1][0] == 400

    handler._handle_api_shift_report({"date": ["bad"], "shift": ["day"]})
    assert responses[-1][0] == 400

    handler._handle_api_shift_report({"date": ["2026-01-20"], "shift": ["bad"]})
    assert responses[-1][0] == 400
    # 錯誤回覆同樣帶 CORS，前端才讀得到錯誤內容
    assert responses[-1][2].get("Access-Control-Allow-Origin") == "*"


def test_shift_report_route_is_registered():
    """do_GET 路由必須包含 /api/shift_report（內容級檢查）。"""
    from pathlib import Path

    source = (Path(__file__).resolve().parent.parent / "capi_web.py").read_text(
        encoding="utf-8"
    )
    assert '"/api/shift_report"' in source


# ── get_shift_series：區間班別序列（歷史趨勢用） ─────────────

def test_shift_series_buckets_records_into_shifts(tmp_path):
    """依起班日＋班別分桶：跨午夜晚班歸前一天，白班/晚班各自成列。"""
    db_path = tmp_path / "line.db"
    db = CAPIDatabase(db_path)
    _insert_record(db_path, "D1", "OK", "2026-01-20 10:00:00")
    _insert_record(db_path, "D2", "NG", "2026-01-20 15:00:00", machine_judgment="NG")
    _insert_record(db_path, "N1", "OK", "2026-01-20 20:00:00")
    _insert_record(db_path, "N2", "OK", "2026-01-21 02:00:00")  # 歸 01-20 晚班
    _insert_record(db_path, "N3", "ERR:x", "2026-01-21 07:00:00")
    _insert_record(db_path, "OUT", "OK", "2026-01-22 08:00:00")  # 超出區間

    series = db.get_shift_series("2026-01-20", "2026-01-21")

    by_key = {(s["date"], s["shift"]): s for s in series}
    assert by_key[("2026-01-20", "day")]["total"] == 2
    assert by_key[("2026-01-20", "day")]["ng_count"] == 1
    assert by_key[("2026-01-20", "day")]["aoi_ng_count"] == 1
    assert by_key[("2026-01-20", "night")]["total"] == 3
    assert by_key[("2026-01-20", "night")]["err_count"] == 1
    assert by_key[("2026-01-21", "day")]["total"] == 0  # 無資料班別補零
    assert ("2026-01-22", "day") not in by_key


def test_shift_series_sorted_day_before_night(tmp_path):
    db = CAPIDatabase(tmp_path / "line.db")
    series = db.get_shift_series("2026-01-20", "2026-01-21")
    keys = [(s["date"], s["shift"]) for s in series]
    assert keys == [
        ("2026-01-20", "day"),
        ("2026-01-20", "night"),
        ("2026-01-21", "day"),
        ("2026-01-21", "night"),
    ]


def test_shift_series_excludes_in_progress_shift(tmp_path):
    """未完結的班別（end > now）不出現在序列中，即使已有紀錄。"""
    db_path = tmp_path / "line.db"
    db = CAPIDatabase(db_path)
    now = datetime.now()
    # 在「目前正在進行的班別」放一筆
    _insert_record(db_path, "NOW", "OK", now.strftime("%Y-%m-%d %H:%M:%S"))

    series = db.get_shift_series(
        (now - timedelta(days=1)).strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d")
    )

    assert all(
        datetime.strptime(s["end"], "%Y-%m-%d %H:%M:%S") <= now for s in series
    )


def test_shift_series_start_end_labels(tmp_path):
    db = CAPIDatabase(tmp_path / "line.db")
    series = db.get_shift_series("2026-01-20", "2026-01-20")
    day = next(s for s in series if s["shift"] == "day")
    night = next(s for s in series if s["shift"] == "night")
    assert day["start"] == "2026-01-20 07:30:00"
    assert day["end"] == "2026-01-20 19:30:00"
    assert night["start"] == "2026-01-20 19:30:00"
    assert night["end"] == "2026-01-21 07:30:00"


def test_shift_series_rejects_invalid_params(tmp_path):
    db = CAPIDatabase(tmp_path / "line.db")
    with pytest.raises(ValueError):
        db.get_shift_series("bad", "2026-01-20")
    with pytest.raises(ValueError):
        db.get_shift_series("2026-01-21", "2026-01-20")  # from > to
    with pytest.raises(ValueError):
        db.get_shift_series("2026-01-01", "2026-04-01")  # 超過跨度上限


@pytest.mark.parametrize("at, expected_date, shift", [
    ("2026-01-20T07:29:59", "2026-01-19", "night"),
    ("2026-01-20 07:30:00", "2026-01-20", "day"),
    ("2026-01-20T19:30:00", "2026-01-20", "night"),
])
def test_shift_series_first_available_slot(tmp_path, at, expected_date, shift):
    path = tmp_path / "line.db"
    db = CAPIDatabase(path)
    assert db.get_shift_series_start() is None
    _insert_record(path, "FIRST", "OK", at)
    assert db.get_shift_series_start() == {"date": expected_date, "shift": shift}
    series = db.get_shift_series(expected_date, expected_date)
    assert [(s["shift"], s["total"]) for s in series if s["total"]] == [(shift, 1)]


def test_shift_series_excludes_partially_retained_night(tmp_path):
    from capi_retention import RETENTION_PARAM, initial_retention_policy

    path = tmp_path / "line.db"
    db = CAPIDatabase(path)
    cutoff = (datetime.now().date() - timedelta(days=30)).isoformat()
    _insert_record(path, "PARTIAL", "NG", f"{cutoff} 02:00:00")
    policy = dict(initial_retention_policy(), enabled=True, ok_retain_days=30, ng_retain_days=180)
    db.update_config_param(RETENTION_PARAM, policy)
    assert db.get_shift_series_start() == {"date": cutoff, "shift": "day"}
    db.update_config_param(RETENTION_PARAM, dict(policy, enabled=False))
    assert db.get_shift_series_start()["shift"] == "night"


# ── /api/shift_report/series ─────────────────────────────────

def test_shift_series_api_returns_list_with_cors(tmp_path):
    db_path = tmp_path / "line.db"
    db = CAPIDatabase(db_path)
    _insert_record(db_path, "G1", "OK", "2026-01-20 10:00:00")

    responses = []
    handler = _make_handler(db, responses)
    handler._handle_api_shift_report_series(
        {"from": ["2026-01-20"], "to": ["2026-01-20"]}
    )

    status, payload, headers = responses[-1]
    assert status == 200
    assert headers.get("Access-Control-Allow-Origin") == "*"
    assert payload["from"] == "2026-01-20"
    assert payload["to"] == "2026-01-20"
    assert payload["coverage_start"] == {"date": "2026-01-20", "shift": "day"}
    assert isinstance(payload["shifts"], list)
    day = next(s for s in payload["shifts"] if s["shift"] == "day")
    assert day["total"] == 1


def test_shift_series_empty_coverage_and_optional_metadata_failure(tmp_path, monkeypatch):
    db = CAPIDatabase(tmp_path / "empty.db")
    responses = []
    handler = _make_handler(db, responses)
    query = {"from": ["2026-01-20"], "to": ["2026-01-20"]}
    handler._handle_api_shift_report_series(query)
    assert responses[-1][1]["coverage_start"] is None

    def unavailable():
        raise ValueError("invalid policy")

    monkeypatch.setattr(db, "get_shift_series_start", unavailable)
    handler._handle_api_shift_report_series(query)
    status, payload, _ = responses[-1]
    assert status == 200
    assert "coverage_start" not in payload
    assert payload["shifts"] == responses[0][1]["shifts"]


def test_shift_series_api_rejects_invalid_params(tmp_path):
    db = CAPIDatabase(tmp_path / "line.db")
    responses = []
    handler = _make_handler(db, responses)

    handler._handle_api_shift_report_series({})
    assert responses[-1][0] == 400
    handler._handle_api_shift_report_series({"from": ["2026-01-20"], "to": ["bad"]})
    assert responses[-1][0] == 400
    assert responses[-1][2].get("Access-Control-Allow-Origin") == "*"


def test_shift_series_route_is_registered():
    from pathlib import Path

    source = (Path(__file__).resolve().parent.parent / "capi_web.py").read_text(
        encoding="utf-8"
    )
    assert '"/api/shift_report/series"' in source
