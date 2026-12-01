"""Read one consistent, bounded snapshot of saved CAPI evidence for the sidecar."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from time import monotonic


class RecordNotFound(LookupError):
    """The source exists but has no inference record with this ID."""


IMAGE_LIMIT = 3
TILES_PER_IMAGE = 2
_LOG_CHARS = 16384
_QUERY_BUDGET_SECONDS = 3
_LEGACY_DETAIL_BYTES = 65536
_PANEL_JSON_CHARS = 16384
_IMAGE_FIELDS = ("is_ng", "is_dust_only", "anomaly_count", "max_score")
_TILE_FIELDS = (
    "tile_id", "score", "is_anomaly", "is_dust", "dust_iou",
    "is_bomb", "scratch_filtered", "is_exclude_zone",
)
_FLAGS = {"is_ng", "is_dust_only", "is_anomaly", "is_dust", "is_bomb",
          "scratch_filtered", "is_exclude_zone", "omit_overexposed", "suggested"}
_STATUSES = {"within_spec", "not_within_spec", "not_evaluable", "check_failed"}
_ERROR_CODES = {
    "AOI_REPORT_FAILED", "DIR_NOT_FOUND", "HY", "INFERENCE_FAILED", "INTERNAL_ERROR",
    "MODEL_NOT_LOADED", "NO_IMAGES_FOUND", "NOT_A_DIR", "PROTOCOL_ERROR", "UNKNOWN",
}
_REASONS = {
    "未符合規格內條件", "未取得可比對的規格內點數結果",
    "部分項目符合規格內，但整片 PANEL 尚有項目未符合",
}
_PANEL_FIELDS = ("max_size_mm", "threshold_mm", "total_count", "screen_count_limit",
                 "max_tile_count", "tile_count_threshold")
_RECORD_FIELDS = ("final_result", "machine_judgment", "total_images", "ng_images",
                  "processing_seconds", "omit_overexposed", "has_error")
_SPEC_FIELDS = ("source", "suggested", "status", "reason", "non_dot_residue_count",
                "missed_dot_tile_count", *_PANEL_FIELDS)
_LOG_FIELDS = ("original_result", "within_spec_status", "within_spec_scope", "target_tiles",
               "evaluated_tiles", "white_frame_bypassed_within_spec", "recognized_event_in_excerpt")
_WIRE_FIELDS = {
    **{f"record.{key}": key for key in _RECORD_FIELDS},
    **{f"within_spec.{key}": key for key in _SPEC_FIELDS},
    **{f"log.{key}": key for key in _LOG_FIELDS},
    **{f"image.{i}.{key}": key for i in range(1, IMAGE_LIMIT + 1)
       for key in ("result_id", *_IMAGE_FIELDS)},
    **{f"tile.{i}.{key}": key for i in range(1, IMAGE_LIMIT * TILES_PER_IMAGE + 1)
       for key in ("image_index", "detector", "score_threshold", *_TILE_FIELDS)},
}
_JUDGMENTS = {"NG", "OK", "OK-i", "OK-s", "HY", "ERR"} | {"ERR:" + code for code in _ERROR_CODES}
_ENUMS = {
    "final_result": _JUDGMENTS, "machine_judgment": _JUDGMENTS, "original_result": {"NG"},
    "detector": {"patchcore", "bright_spot", "half_spot"}, "source": {"inference", "review"},
    "within_spec_scope": {"front"}, "status": _STATUSES, "within_spec_status": _STATUSES,
    "reason": _REASONS,
}
_WIRE_FLAGS = _FLAGS | {"has_error", "white_frame_bypassed_within_spec", "recognized_event_in_excerpt"}
_COUNT_FIELDS = {
    "total_images", "ng_images", "anomaly_count", "non_dot_residue_count", "missed_dot_tile_count",
    "total_count", "screen_count_limit", "max_tile_count", "tile_count_threshold",
    "target_tiles", "evaluated_tiles",
}
_MEASUREMENTS = {"processing_seconds", "score", "max_score", "dust_iou", "score_threshold",
                 "max_size_mm", "threshold_mm"}


def _number(value):
    if type(value) is int and -(2**63) <= value < 2**63:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    return None


def _saved_value(name, value):
    if name in _FLAGS:
        return bool(value) if value in (0, 1) else None
    if name in _COUNT_FIELDS or name == "tile_id":
        if type(value) is float and value.is_integer():
            value = int(value)
        if type(value) is not int or (name in _COUNT_FIELDS and value < 0):
            return None
    return _number(value)


def _valid_wire_value(field, value):
    if value is None:
        return True
    if field in _ENUMS:
        return type(value) is str and value in _ENUMS[field]
    if field in _WIRE_FLAGS:
        return type(value) is bool
    if field in _MEASUREMENTS:
        return _number(value) is not None
    if type(value) is not int or _number(value) is None:
        return False
    if field == "result_id":
        return value > 0
    if field == "image_index":
        return 1 <= value <= IMAGE_LIMIT
    return field == "tile_id" or (field in _COUNT_FIELDS and value >= 0)


def validate_evidence(facts):
    """Validate a station's v1 wire payload without coercion or retaining raw fields."""
    if type(facts) is not dict or not 1 <= len(facts) <= len(_WIRE_FIELDS):
        raise ValueError("Invalid evidence object")
    for key, value in facts.items():
        if type(key) is not str or key not in _WIRE_FIELDS:
            raise ValueError("Unknown evidence field")
        if not _valid_wire_value(_WIRE_FIELDS[key], value):
            raise ValueError("Invalid evidence field value")
    return facts


def _fact(key, raw, value):
    """None means unsaved. A present value that we cannot safely read is omitted."""
    return {key: value} if value is not None or raw in (None, "") else {}


def _judgment(value):
    # Error suffixes may contain paths, network shares and exception messages.
    if not isinstance(value, str):
        return None
    match = re.match(r"^(OK-i|OK-s|OK|NG|HY|ERR(?::[A-Z_]{1,40})?)(?=$|[\s:(;,])", value.strip())
    if not match:
        return None
    judgment = match[1]
    if judgment.startswith("ERR:") and judgment[4:] not in _ERROR_CODES:
        return "ERR"
    return judgment


def _columns(conn, table):
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _rows(conn, table, key, value, columns, fields, order, limit, expressions=None):
    """Only fixed table/field/ordering names from this module enter the SQL."""
    if key not in columns or "id" not in columns:
        return []
    select = []
    for field in fields:
        expression = (expressions or {}).get(field, field) if field in columns else "NULL"
        select.append(f"{expression} AS {field}")
    sorting = [sql for column, sql in order if column in columns] + ["id ASC"]
    return conn.execute(
        f"SELECT {', '.join(select)} FROM {table} WHERE {key} = ? "
        f"ORDER BY {', '.join(sorting)} LIMIT ?", (value, limit),
    ).fetchall()


def _decoded(value, expected_type):
    def invalid_constant(token):
        raise ValueError(token)  # JSON excludes NaN and infinities, like SQLite json_valid().

    if isinstance(value, str):
        try:
            decoded = json.loads(value, parse_constant=invalid_constant)
            if isinstance(decoded, expected_type):
                return decoded
        except (ValueError, RecursionError):
            pass
    return None


def _log_evidence(log):
    facts = dict(original_result=None, within_spec_status=None, within_spec_scope=None,
                 target_tiles=None, evaluated_tiles=None, white_frame_bypassed_within_spec=None)
    lines = log.splitlines() if isinstance(log, str) else []
    for i, line in enumerate(lines):
        if re.search(r"\[WHITE_FRAME\] Glass=\S+ formal NG bypasses within-spec OK-i conversion\s*$", line):
            facts["white_frame_bypassed_within_spec"] = True
        marker = "[WITHIN_SPEC_INFERENCE] 原始 AI=NG，"
        if marker not in line:
            continue
        note = line.partition(marker)[2]
        facts["original_result"] = "NG"
        facts["within_spec_scope"] = "front" if note.startswith("一般缺陷") else None
        status = re.search(r"結果=([a-z_]+)(?=；|$)", note)
        facts["within_spec_status"] = status[1] if status and status[1] in _STATUSES else None
        if note.startswith(("符合規格內，最終判定 OK-i", "一般缺陷符合規格內；")):
            facts["within_spec_status"] = "within_spec"
        facts["target_tiles"] = facts["evaluated_tiles"] = None
        if i + 1 < len(lines):
            counts = re.fullmatch(
                r"\s*matched_machine=[^；]*；target_tiles=(\d{1,9})；evaluated_tiles=(\d{1,9})\s*",
                lines[i + 1],
            )
            if counts:
                facts.update(target_tiles=int(counts[1]), evaluated_tiles=int(counts[2]))
    # A nonempty log is deliberately scanned only in a bounded window. An
    # unmatched event is not proof that a particular diagnostic was never saved.
    saved = {"log." + key: value for key, value in facts.items() if value is not None or not log}
    if log and not saved:
        saved["log.recognized_event_in_excerpt"] = False
    return saved


def _legacy_review_detail(raw):
    """Project the same small summary for station SQLite builds without JSON1."""
    detail = _decoded(raw, dict)
    if detail is None:
        return None
    decision = detail.get("inference_auto_decision")
    if not isinstance(decision, dict):
        decision = {}
    panel_summary = detail.get("panel_summary")
    if not isinstance(panel_summary, dict):
        panel_summary = {}
    panels = detail.get("panel_totals")
    return {
        "status": decision.get("status"), "reason": decision.get("reason"),
        "non_dot_residue_count": panel_summary.get("non_dot_residue_count"),
        "missed_dot_tile_count": panel_summary.get("missed_dot_tile_count"),
        "panels": json.dumps(panels, ensure_ascii=False, separators=(",", ":"))[:_PANEL_JSON_CHARS]
                  if panels is not None else None,
    }


def _within_spec(conn, record_id):
    table = "within_spec_review_log"
    columns = _columns(conn, table)
    # source='inference' can include later recalculations. This related log is
    # reported separately from the run's own inference_log.
    fields = ("source", "suggested", "reason", "detail_json")
    # Extract just the small summaries from potentially huge diagnostic JSON in SQLite.
    # Never include images, paths, raw JSON, product identifiers or free-form text.
    summary = f"""CASE WHEN json_valid(detail_json) THEN CASE WHEN json_type(detail_json) = 'object' THEN json_object(
        'status', substr(json_extract(detail_json, '$.inference_auto_decision.status'), 1, 40),
        'reason', substr(json_extract(detail_json, '$.inference_auto_decision.reason'), 1, 120),
        'non_dot_residue_count', json_extract(detail_json, '$.panel_summary.non_dot_residue_count'),
        'missed_dot_tile_count', json_extract(detail_json, '$.panel_summary.missed_dot_tile_count'),
        'panels', substr(json_extract(detail_json, '$.panel_totals'), 1, {_PANEL_JSON_CHARS})
    ) ELSE 'invalid' END WHEN length(detail_json) > 0 THEN 'invalid' END"""

    def read_row(projection):
        rows = _rows(conn, table, "inference_record_id", record_id, columns, fields,
                     (("source", "(source = 'inference') DESC"), ("id", "id DESC")), 1,
                     {"detail_json": projection, "source": "substr(source, 1, 16)", "reason": "substr(reason, 1, 120)"})
        return dict(rows[0]) if rows else {}

    try:
        row = read_row(summary)
        decoded = _decoded(row.get("detail_json"), dict)
    except sqlite3.OperationalError as exc:
        if not str(exc).startswith("no such function: json_"):
            raise
        # SQLite checks size before the column crosses into Python. A partial
        # or oversized object cannot serve as evidence of missing metrics.
        row = read_row(f"CASE WHEN length(CAST(detail_json AS BLOB)) > {_LEGACY_DETAIL_BYTES} "
                       "THEN 'invalid' ELSE detail_json END")
        decoded = _legacy_review_detail(row.get("detail_json"))
    raw_detail = row.get("detail_json")
    detail_readable = decoded is not None or not raw_detail
    detail = decoded or {}
    reason = detail.get("reason") or row.get("reason")
    source = row.get("source")
    facts = _fact("source", source, source if source in ("inference", "review") else None)
    suggested = row.get("suggested")
    facts.update(_fact("suggested", suggested, _saved_value("suggested", suggested)))
    if reason or detail_readable:
        facts.update(_fact("reason", reason, reason if _valid_wire_value("reason", reason) else None))
    if detail_readable:
        status = detail.get("status")
        facts.update(_fact("status", status, status if _valid_wire_value("status", status) else None))
        for key in ("non_dot_residue_count", "missed_dot_tile_count"):
            facts.update(_fact(key, detail.get(key), _saved_value(key, detail.get(key))))
        raw_panels = detail.get("panels")
        panels = _decoded(raw_panels, list)
        if not raw_panels or (panels is not None and all(isinstance(p, dict) for p in panels)):
            panels = panels or []
            panel = next((p for p in panels if p.get("within") is False), panels[0] if panels else {})
            for key in _PANEL_FIELDS:
                facts.update(_fact(key, panel.get(key), _saved_value(key, panel.get(key))))
    return {"within_spec." + key: value for key, value in facts.items()}


def build_evidence(db_path: str | Path, record_id: int) -> dict[str, str | int | float | bool | None]:
    """Prioritize NG images and anomalous tiles. Sample indices are local to this response."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=1)) as conn:
        conn.row_factory = sqlite3.Row
        # LIMIT bounds the result; an older DB may still need to scan/sort many
        # rows. Interrupt its VM locally even if the HTTP request was cancelled.
        deadline = monotonic() + _QUERY_BUDGET_SECONDS
        conn.set_progress_handler(lambda: monotonic() >= deadline, 1000)
        conn.execute("BEGIN")  # All four tables must reflect the same rerun.
        columns = _columns(conn, "inference_records")
        if "id" not in columns:
            raise sqlite3.OperationalError("Missing inference_records schema")
        counts = ("total_images", "ng_images", "processing_seconds", "omit_overexposed")
        rows = _rows(conn, "inference_records", "id", record_id, columns,
                     ("ai_judgment", "machine_judgment", *counts, "error_message", "inference_log"), (), 1, {
                         "ai_judgment": "substr(ai_judgment, 1, 100)",
                         "machine_judgment": "substr(machine_judgment, 1, 100)",
                         "error_message": "length(error_message) > 0",
                         "inference_log": f"substr(inference_log, -{_LOG_CHARS})",
                     })
        if not rows:
            raise RecordNotFound(record_id)
        row = rows[0]
        evidence = _fact("record.final_result", row["ai_judgment"], _judgment(row["ai_judgment"]))
        evidence.update(_fact("record.machine_judgment", row["machine_judgment"], _judgment(row["machine_judgment"])))
        for key in counts:
            evidence.update(_fact("record." + key, row[key], _saved_value(key, row[key])))
        evidence["record.has_error"] = bool(row["error_message"]) if row["error_message"] is not None else None
        evidence.update(_within_spec(conn, record_id))
        evidence.update(_log_evidence(row["inference_log"]))
        image_columns = _columns(conn, "image_results")
        tile_columns = _columns(conn, "tile_results")
        images = _rows(conn, "image_results", "record_id", record_id, image_columns,
                       ("id", *_IMAGE_FIELDS), (("is_ng", "is_ng DESC"), ("max_score", "max_score DESC")),
                       IMAGE_LIMIT)
        tile_index = 0
        for image_index, img in enumerate(images, 1):
            if type(img["id"]) is int and img["id"] > 0:
                evidence[f"image.{image_index}.result_id"] = img["id"]
            for key in _IMAGE_FIELDS:
                evidence.update(_fact(f"image.{image_index}.{key}", img[key], _saved_value(key, img[key])))
            tiles = _rows(conn, "tile_results", "image_result_id", img["id"], tile_columns,
                          (*_TILE_FIELDS, "decision_context"),
                          (("is_anomaly", "is_anomaly DESC"), ("is_dust", "is_dust ASC"),
                           ("is_bomb", "is_bomb ASC"), ("scratch_filtered", "scratch_filtered ASC"),
                           ("is_exclude_zone", "is_exclude_zone ASC"),
                           ("score", "score DESC")), TILES_PER_IMAGE,
                          {"decision_context": "substr(decision_context, 1, 16384)"})
            for tile in tiles:
                tile_index += 1
                prefix = f"tile.{tile_index}."
                for key in _TILE_FIELDS:
                    evidence.update(_fact(prefix + key, tile[key], _saved_value(key, tile[key])))
                evidence[prefix + "image_index"] = image_index
                context = _decoded(tile["decision_context"], dict)
                if context is not None or not tile["decision_context"]:
                    context = context or {}
                    detector = context.get("detector")
                    evidence.update(_fact(prefix + "detector", detector,
                                          detector if _valid_wire_value("detector", detector) else None))
                    threshold = context.get("score_threshold")
                    evidence.update(_fact(prefix + "score_threshold", threshold, _number(threshold)))
        if not images:
            evidence.update({"image.1." + k: None for k in ("result_id", *_IMAGE_FIELDS)})
        if not tile_index:
            evidence.update({"tile.1." + k: None for k in (*_TILE_FIELDS, "image_index", "detector", "score_threshold")})
        return validate_evidence(evidence)
