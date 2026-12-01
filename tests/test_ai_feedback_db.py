import hashlib
import sqlite3
from contextlib import closing

from capi_database import CAPIDatabase


def test_feedback_edits_are_bound_to_one_completed_call(tmp_path):
    db = CAPIDatabase(str(tmp_path / "station.db"))
    quick_hash = hashlib.sha256(b"quick").hexdigest()
    thinking_hash = hashlib.sha256(b"thinking").hexdigest()
    quick = db.start_ai_explanation_call("QA", 1, "quick", "{}", quick_hash)
    thinking = db.start_ai_explanation_call("QA", 1, "thinking", "{}", thinking_hash)
    assert not db.save_ai_explanation_feedback(quick, quick_hash, "helpful", [], "")
    db.finish_ai_explanation_call(quick, 200, {"conclusion": "OK", "metrics": {"status": "cached"}})
    db.finish_ai_explanation_call(thinking, 503, {"error": "timeout"})
    assert not db.save_ai_explanation_feedback(thinking, thinking_hash, "helpful", [], "")
    assert not db.save_ai_explanation_feedback(quick, thinking_hash, "helpful", [], "")
    assert not db.mark_ai_explanation_feedback_reviewed(quick)

    reasons = ["other", "unclear"]
    assert db.save_ai_explanation_feedback(quick, quick_hash, "needs_improvement", reasons, "請補充位置")
    feedback = db.get_ai_explanation_call(quick)
    assert feedback["feedback_reasons"] == reasons
    assert feedback["feedback_comment"] == "請補充位置"
    assert quick_hash not in str(feedback)
    assert db.mark_ai_explanation_feedback_reviewed(quick, feedback["feedback_at"])
    assert db.save_ai_explanation_feedback(quick, quick_hash, "needs_improvement", reasons[::-1], "請補充位置")
    reviewed = db.get_ai_explanation_call(quick)
    assert reviewed["feedback_reviewed_at"] and reviewed["feedback_at"] == feedback["feedback_at"]
    assert db.get_ai_explanation_usage(include_feedback=True) == {
        "total": 2, "cached": 1, "failed": 1, "feedback_total": 1, "feedback_needs_improvement": 1,
    }
    assert db.save_ai_explanation_feedback(quick, quick_hash, "helpful", [], "")
    assert not db.mark_ai_explanation_feedback_reviewed(quick, feedback["feedback_at"])
    updated = db.get_ai_explanation_call(quick)
    assert updated["feedback_reviewed_at"] is None
    assert updated["feedback_reasons"] == [] and updated["feedback_comment"] == ""
    assert db.get_ai_explanation_usage(1, include_feedback=True)["feedback_needs_improvement"] == 0
    assert db.get_ai_explanation_usage(2, include_feedback=True)["feedback_total"] == 0
    assert [row["id"] for row in db.list_ai_explanation_calls(1, thinking, 10, "helpful")] == [quick]
    assert [row["id"] for row in db.list_ai_explanation_calls(1, None, 10, "unrated")] == [thinking]


def test_existing_station_history_remains_unrated_after_upgrade(tmp_path):
    path = tmp_path / "station.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("""CREATE TABLE ai_explanation_calls (
            id INTEGER PRIMARY KEY, started_at TEXT, station TEXT, record_id INTEGER, mode TEXT,
            request_json TEXT, http_status INTEGER, service_status TEXT, response_json TEXT)""")
        conn.execute("""INSERT INTO ai_explanation_calls VALUES
            (10, '2026-11-30', 'QA', 1, 'quick', '{}', 200, 'cached', '{}')""")

    db = CAPIDatabase(str(path))
    assert db.get_ai_explanation_call(10)["feedback_rating"] is None
    assert db.get_ai_explanation_usage(1, include_feedback=True) == {
        "total": 1, "cached": 1, "failed": 0, "feedback_total": 0, "feedback_needs_improvement": 0,
    }
    assert not db.save_ai_explanation_feedback(10, "unknown", "helpful", [], "")
