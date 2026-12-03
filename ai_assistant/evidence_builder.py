"""Read one consistent, bounded snapshot of saved CAPI evidence (and optional tile visuals)."""

from __future__ import annotations

import base64
import binascii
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
MAX_VISUAL_IMAGES = 2
MAX_VISUAL_BYTES = 512 * 1024
MAX_VISUAL_EDGE_PX = 1280
VISUAL_JPEG_QUALITY = 85
_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_LOG_CHARS = 16384
_QUERY_BUDGET_SECONDS = 3
_LEGACY_DETAIL_BYTES = 65536
_PANEL_JSON_CHARS = 16384
_IMAGE_FIELDS = ("is_ng", "is_dust_only", "anomaly_count", "max_score")
_CORE_TILE_FIELDS = (
    "tile_id", "score", "is_anomaly", "is_dust", "dust_iou",
    "is_bomb", "scratch_filtered", "is_exclude_zone",
)
_OPTIONAL_TILE_FIELDS = (
    "is_aoi_coord", "aoi_point_number", "aoi_peak_distance_px", "score_ratio",
    "scratch_score", "zone", "edge_light_leak_rescued", "has_heatmap",
)
_TILE_FIELDS = _CORE_TILE_FIELDS
_FLAGS = {
    "is_ng", "is_dust_only", "is_anomaly", "is_dust", "is_bomb",
    "scratch_filtered", "is_exclude_zone", "omit_overexposed", "suggested",
    "is_aoi_coord", "edge_light_leak_rescued", "has_heatmap",
}
_STATUSES = {"within_spec", "not_within_spec", "not_evaluable", "check_failed"}
_SIDE_WHITE_STATUSES = {"NO_IMAGE", "ERROR", "CANDIDATES", "FILTERED", "NO_CANDIDATES"}
_ZONES = {"inner", "edge"}
_LIGHTING_PREFIXES = (
    "STANDARD", "U0F00000", "WGF50500", "WGF00000", "G0F00000",
    "R0F00000", "W0F00000", "B0F00000", "WHITEFRA", "BWFHALF0",
    "WBFHALF0", "OMIT0000", "PINIGBI",
)
_LIGHTING_PREFIX_SET = set(_LIGHTING_PREFIXES)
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
_RECORD_FIELDS = (
    "final_result", "machine_judgment", "total_images", "ng_images",
    "processing_seconds", "omit_overexposed", "has_error",
    "edge_defect_count", "side_white_status", "side_white_candidate_count",
)
_SPEC_FIELDS = ("source", "suggested", "status", "reason", "non_dot_residue_count",
                "missed_dot_tile_count", *_PANEL_FIELDS)
_LOG_FIELDS = ("original_result", "within_spec_status", "within_spec_scope", "target_tiles",
               "evaluated_tiles", "white_frame_bypassed_within_spec", "recognized_event_in_excerpt")
_WIRE_FIELDS = {
    **{f"record.{key}": key for key in _RECORD_FIELDS},
    **{f"within_spec.{key}": key for key in _SPEC_FIELDS},
    **{f"log.{key}": key for key in _LOG_FIELDS},
    **{f"image.{i}.{key}": key for i in range(1, IMAGE_LIMIT + 1)
       for key in ("result_id", "lighting", "is_bomb", *_IMAGE_FIELDS)},
    **{f"tile.{i}.{key}": key for i in range(1, IMAGE_LIMIT * TILES_PER_IMAGE + 1)
       for key in ("image_index", "detector", "score_threshold", *_CORE_TILE_FIELDS, *_OPTIONAL_TILE_FIELDS)},
}
_VALID_TILE_KEYS = {f"tile.{i}" for i in range(1, IMAGE_LIMIT * TILES_PER_IMAGE + 1)}
_JUDGMENTS = {"NG", "OK", "OK-i", "OK-s", "HY", "ERR"} | {"ERR:" + code for code in _ERROR_CODES}
_ENUMS = {
    "final_result": _JUDGMENTS, "machine_judgment": _JUDGMENTS, "original_result": {"NG"},
    "detector": {"patchcore", "bright_spot", "half_spot"}, "source": {"inference", "review"},
    "within_spec_scope": {"front"}, "status": _STATUSES, "within_spec_status": _STATUSES,
    "reason": _REASONS, "side_white_status": _SIDE_WHITE_STATUSES, "zone": _ZONES,
    "lighting": _LIGHTING_PREFIX_SET,
}
_WIRE_FLAGS = _FLAGS | {"has_error", "white_frame_bypassed_within_spec", "recognized_event_in_excerpt"}
_COUNT_FIELDS = {
    "total_images", "ng_images", "anomaly_count", "non_dot_residue_count", "missed_dot_tile_count",
    "total_count", "screen_count_limit", "max_tile_count", "tile_count_threshold",
    "target_tiles", "evaluated_tiles", "edge_defect_count", "side_white_candidate_count",
}
_MEASUREMENTS = {
    "processing_seconds", "score", "max_score", "dust_iou", "score_threshold",
    "max_size_mm", "threshold_mm", "aoi_peak_distance_px", "score_ratio", "scratch_score",
}
_NON_NEGATIVE_MEASUREMENTS = {"aoi_peak_distance_px", "score_ratio"}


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
        num = _number(value)
        if num is None:
            return False
        return num >= 0 if field in _NON_NEGATIVE_MEASUREMENTS else True
    if type(value) is not int or _number(value) is None:
        return False
    if field == "result_id":
        return value > 0
    if field == "aoi_point_number":
        return value >= 1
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


def is_bomb_visual(facts, tile_key):
    image_index = facts.get(f"{tile_key}.image_index")
    return (facts.get(f"{tile_key}.is_bomb") is True
            or facts.get(f"image.{image_index}.is_bomb") is True)


def exclude_bomb_evidence(facts):
    """Keep known simulation measurements out of the model's diagnostic evidence."""
    bomb_fields = [key for key, value in facts.items() if key.endswith(".is_bomb") and value is True]
    if not bomb_fields:
        return facts, []

    bomb_images = set()
    for key in bomb_fields:
        group, index, _ = key.split(".")
        if group == "tile":
            index = facts.get(f"tile.{index}.image_index")
        if index is not None:
            bomb_images.add(f"image.{index}")

    analysis = {}
    for key, value in facts.items():
        prefix, _, field = key.rpartition(".")
        if prefix in bomb_images and field in ("is_bomb", "anomaly_count", "max_score"):
            continue
        # A separate AOI finding can still have useful measurements in a BOMB image.
        if (prefix.startswith("tile.") and facts.get(f"{prefix}.is_bomb") is not False
                and is_bomb_visual(facts, prefix)):
            continue
        analysis[key] = value
    return analysis, bomb_fields


def validate_images(images, facts):
    """Validate optional tile visual attachments against strict format, size, and tile key rules."""
    if images is None:
        return []
    if type(images) is not list or len(images) > MAX_VISUAL_IMAGES:
        raise ValueError("Invalid visual attachments list")
    seen_tiles = set()
    validated = []
    for item in images:
        if type(item) is not dict or set(item) != {"tile_key", "mime_type", "data_b64"}:
            raise ValueError("Invalid visual attachment object")
        tile_key = item["tile_key"]
        mime_type = item["mime_type"]
        data_b64 = item["data_b64"]
        if (type(tile_key) is not str or tile_key not in _VALID_TILE_KEYS
                or tile_key in seen_tiles):
            raise ValueError("Invalid or duplicate visual tile key")
        prefix = tile_key + "."
        if not any(k.startswith(prefix) and v is not None for k, v in facts.items()):
            raise ValueError("Visual tile key does not reference saved tile evidence")
        if mime_type not in ("image/jpeg", "image/png"):
            raise ValueError("Unsupported visual attachment media type")
        if type(data_b64) is not str or not data_b64 or not data_b64.isascii():
            raise ValueError("Invalid visual base64 payload")
        if len(data_b64) > (MAX_VISUAL_BYTES * 4 // 3) + 16:
            raise ValueError("Visual attachment exceeds size limit")
        try:
            raw = base64.b64decode(data_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Malformed visual base64 payload") from exc
        if not 1 <= len(raw) <= MAX_VISUAL_BYTES:
            raise ValueError("Decoded visual attachment exceeds size limit")
        expected_magic = _JPEG_MAGIC if mime_type == "image/jpeg" else _PNG_MAGIC
        if not raw.startswith(expected_magic):
            raise ValueError("Visual payload header does not match media type")
        seen_tiles.add(tile_key)
        validated.append({"tile_key": tile_key, "mime_type": mime_type, "data_b64": data_b64})
    return validated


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


def _edge_defect_count(conn, record_id, image_columns):
    edge_columns = _columns(conn, "edge_defect_results")
    if "image_result_id" not in edge_columns or "id" not in image_columns or "record_id" not in image_columns:
        return None
    exclude_bombs = " AND COALESCE(e.is_bomb, 0) = 0" if "is_bomb" in edge_columns else ""
    row = conn.execute(
        "SELECT COUNT(e.id) FROM edge_defect_results e "
        "JOIN image_results i ON i.id = e.image_result_id WHERE i.record_id = ?" + exclude_bombs,
        (record_id,),
    ).fetchone()
    return _saved_value("edge_defect_count", row[0] if row else 0)


def _side_white_summary(conn, record_id):
    columns = _columns(conn, "side_white_results")
    if not {"id", "record_id", "status"}.issubset(columns):
        return {}
    rows = _rows(conn, "side_white_results", "record_id", record_id, columns,
                 ("status", "candidate_count"), (), 1,
                 {"status": "substr(status, 1, 32)"})
    if not rows:
        return {}
    row = rows[0]
    facts = {}
    status = row["status"]
    if isinstance(status, str) and status.strip() in _SIDE_WHITE_STATUSES:
        facts["record.side_white_status"] = status.strip()
    count = _saved_value("side_white_candidate_count", row["candidate_count"])
    if count is not None:
        facts["record.side_white_candidate_count"] = count
    return facts


def _aoi_peak_distance(tile):
    coords = [_number(tile[name]) for name in ("peak_x", "peak_y", "aoi_image_x", "aoi_image_y")]
    if any(val is None or val < 0 for val in coords):
        return None
    px, py, ax, ay = coords
    return round(math.hypot(px - ax, py - ay), 1)


def _extract_lighting_prefix(*raw_names):
    for raw in raw_names:
        if not isinstance(raw, str) or not raw.strip():
            continue
        stem = Path(raw.strip().replace("\\", "/")).stem.upper()
        if stem.startswith("OVERVIEW_"):
            stem = stem[len("OVERVIEW_"):]
        for prefix in _LIGHTING_PREFIXES:
            if stem == prefix or stem.startswith(prefix + "_"):
                return prefix
            suffix = stem[len(prefix):]
            if stem.startswith(prefix) and len(suffix) == 6 and suffix.isdigit():
                return prefix
    return None


def _match_aoi_point_numbers(conn, image_result_id, tile_columns, coords_by_prefix, lighting_prefix):
    """Map tile_results.id -> 1-based AOI point number matching the record detail page."""
    if "is_aoi_coord" not in tile_columns or "id" not in tile_columns:
        return {}
    fields = ("id", "tile_id", "is_aoi_coord", "aoi_product_x", "aoi_product_y",
              "aoi_image_x", "aoi_image_y", "aoi_defect_code")
    rows = _rows(conn, "tile_results", "image_result_id", image_result_id, tile_columns,
                 fields, (("tile_id", "tile_id ASC"),), 256)
    aoi_rows = [row for row in rows if _saved_value("is_aoi_coord", row["is_aoi_coord"]) is True]
    if not aoi_rows:
        return {}
    coords = (coords_by_prefix.get(lighting_prefix) if isinstance(coords_by_prefix, dict) and lighting_prefix else None) or []
    result = {}
    used = set()
    for row in aoi_rows:
        matches = []
        for number, coord in enumerate(coords, 1):
            if not isinstance(coord, dict) or number in used:
                continue
            use_image = coord.get("coordinate_space", "product") == "image" and coord.get("product_x", -1) < 0
            space = "image" if use_image else "product"
            cx = coord.get(f"{space}_x", coord.get("source_x", -1) if use_image else -1)
            cy = coord.get(f"{space}_y", coord.get("source_y", -1) if use_image else -1)
            if cx is None or cy is None or cx < 0 or cy < 0:
                continue
            tx, ty = row[f"aoi_{space}_x"], row[f"aoi_{space}_y"]
            if (cx, cy) == (tx, ty):
                matches.append((number, coord))
        if matches:
            number, _ = next(
                ((n, c) for n, c in matches if c.get("defect_code") == row["aoi_defect_code"]),
                matches[0],
            )
            result[row["id"]] = number
            used.add(number)
    # Fall back to 1-based creation order for any unmatched AOI tiles so operators never see "0".
    next_ordinal = 1
    for row in aoi_rows:
        if row["id"] in result:
            continue
        while next_ordinal in used:
            next_ordinal += 1
        result[row["id"]] = next_ordinal
        used.add(next_ordinal)
    return result


def _edge_light_leak_rescued(raw_value):
    parsed = _decoded(raw_value, dict)
    if parsed is None:
        return None
    if parsed.get("detected") and parsed.get("rescue_applied"):
        return True
    return False


def _encode_visual(file_path: str, *, max_edge_px: int = MAX_VISUAL_EDGE_PX,
                   jpeg_quality: int = VISUAL_JPEG_QUALITY):
    if not file_path:
        return None
    try:
        path = Path(file_path)
        if not path.is_file():
            return None
        raw_bytes = path.read_bytes()
    except OSError:
        return None
    if not raw_bytes:
        return None

    encoded = None
    width = height = None
    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is not None and image.size > 0:
            height, width = image.shape[:2]
            longest = max(width, height)
            if longest > max_edge_px:
                scale = max_edge_px / float(longest)
                width = max(1, int(round(width * scale)))
                height = max(1, int(round(height * scale)))
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            for quality in (jpeg_quality, 70):
                ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
                if ok:
                    candidate = buf.tobytes()
                    if len(candidate) <= MAX_VISUAL_BYTES:
                        encoded = ("image/jpeg", candidate)
                        if len(candidate) <= 384 * 1024:
                            break
    except Exception:
        encoded = None

    if encoded is None:
        try:
            from io import BytesIO
            from PIL import Image

            with Image.open(BytesIO(raw_bytes)) as img:
                rgb = img.convert("RGB")
                width, height = rgb.size
                longest = max(width, height)
                if longest > max_edge_px:
                    scale = max_edge_px / float(longest)
                    width = max(1, int(round(width * scale)))
                    height = max(1, int(round(height * scale)))
                    rgb = rgb.resize((width, height))
                for quality in (jpeg_quality, 70):
                    out = BytesIO()
                    rgb.save(out, format="JPEG", quality=quality)
                    candidate = out.getvalue()
                    if len(candidate) <= MAX_VISUAL_BYTES:
                        encoded = ("image/jpeg", candidate)
                        if len(candidate) <= 384 * 1024:
                            break
        except Exception:
            encoded = None

    if encoded is None and len(raw_bytes) <= MAX_VISUAL_BYTES:
        if raw_bytes.startswith(_JPEG_MAGIC):
            encoded = ("image/jpeg", raw_bytes)
        elif raw_bytes.startswith(_PNG_MAGIC):
            encoded = ("image/png", raw_bytes)

    if encoded is None:
        return None
    mime_type, data = encoded
    return {
        "mime_type": mime_type,
        "data_b64": base64.b64encode(data).decode("ascii"),
        "width": width,
        "height": height,
        "bytes": len(data),
    }


def _visual_priority(candidate):
    is_anomaly = candidate["is_anomaly"] is True
    is_filtered = any(candidate[k] is True for k in ("is_dust", "scratch_filtered", "is_exclude_zone"))
    is_aoi = candidate["is_aoi_coord"] is True
    if is_anomaly and not is_filtered:
        rank = 0
    elif is_aoi:
        rank = 1
    elif is_filtered:
        rank = 2
    else:
        rank = 3
    score = candidate["score"] if isinstance(candidate["score"], (int, float)) else -1.0
    return (rank, -float(score), candidate["tile_index"])


def _build_snapshot(db_path: str | Path, record_id: int, *, load_visuals: bool = False,
                    max_images: int = MAX_VISUAL_IMAGES):
    """Prioritize NG images, anomalous tiles, AOI-coord tiles and filtered high-score tiles."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    visual_candidates = []
    with closing(sqlite3.connect(uri, uri=True, timeout=1)) as conn:
        conn.row_factory = sqlite3.Row
        # LIMIT bounds the result; an older DB may still need to scan/sort many
        # rows. Interrupt its VM locally even if the HTTP request was cancelled.
        deadline = monotonic() + _QUERY_BUDGET_SECONDS
        conn.set_progress_handler(lambda: monotonic() >= deadline, 1000)
        conn.execute("BEGIN")  # All tables must reflect the same rerun.
        columns = _columns(conn, "inference_records")
        if "id" not in columns:
            raise sqlite3.OperationalError("Missing inference_records schema")
        counts = ("total_images", "ng_images", "processing_seconds", "omit_overexposed")
        rows = _rows(conn, "inference_records", "id", record_id, columns,
                     ("ai_judgment", "machine_judgment", *counts, "error_message", "inference_log", "aoi_machine_coords"),
                     (), 1, {
                         "ai_judgment": "substr(ai_judgment, 1, 100)",
                         "machine_judgment": "substr(machine_judgment, 1, 100)",
                         "error_message": "length(error_message) > 0",
                         "inference_log": f"substr(inference_log, -{_LOG_CHARS})",
                         "aoi_machine_coords": "substr(aoi_machine_coords, 1, 65536)",
                     })
        if not rows:
            raise RecordNotFound(record_id)
        row = rows[0]
        coords_by_prefix = _decoded(row["aoi_machine_coords"], dict) or {}
        evidence = _fact("record.final_result", row["ai_judgment"], _judgment(row["ai_judgment"]))
        evidence.update(_fact("record.machine_judgment", row["machine_judgment"], _judgment(row["machine_judgment"])))
        for key in counts:
            evidence.update(_fact("record." + key, row[key], _saved_value(key, row[key])))
        evidence["record.has_error"] = bool(row["error_message"]) if row["error_message"] is not None else None
        image_columns = _columns(conn, "image_results")
        tile_columns = _columns(conn, "tile_results")
        edge_count = _edge_defect_count(conn, record_id, image_columns)
        if edge_count is not None:
            evidence["record.edge_defect_count"] = edge_count
        evidence.update(_side_white_summary(conn, record_id))
        evidence.update(_within_spec(conn, record_id))
        evidence.update(_log_evidence(row["inference_log"]))
        images = _rows(conn, "image_results", "record_id", record_id, image_columns,
                       ("id", "image_name", "image_path", "is_bomb", *_IMAGE_FIELDS),
                       (("is_ng", "is_ng DESC"), ("max_score", "max_score DESC")),
                       IMAGE_LIMIT,
                       {"image_name": "substr(image_name, 1, 256)", "image_path": "substr(image_path, 1, 512)"})
        tile_index = 0
        extra_tile_cols = (
            "id", "decision_context", "is_aoi_coord", "peak_x", "peak_y",
            "aoi_image_x", "aoi_image_y", "scratch_score", "zone",
            "edge_light_leak_result", "heatmap_path",
        )
        for image_index, img in enumerate(images, 1):
            if type(img["id"]) is int and img["id"] > 0:
                evidence[f"image.{image_index}.result_id"] = img["id"]
            lighting = _extract_lighting_prefix(img["image_name"], img["image_path"])
            if lighting is not None:
                evidence[f"image.{image_index}.lighting"] = lighting
            if _saved_value("is_bomb", img["is_bomb"]) is True:
                evidence[f"image.{image_index}.is_bomb"] = True
            for key in _IMAGE_FIELDS:
                evidence.update(_fact(f"image.{image_index}.{key}", img[key], _saved_value(key, img[key])))
            aoi_point_map = _match_aoi_point_numbers(conn, img["id"], tile_columns, coords_by_prefix, lighting)
            tiles = _rows(
                conn, "tile_results", "image_result_id", img["id"], tile_columns,
                (*_CORE_TILE_FIELDS, *extra_tile_cols),
                (("is_bomb", "COALESCE(is_bomb, 0) ASC"), ("is_anomaly", "is_anomaly DESC"),
                 ("is_dust", "is_dust ASC"), ("scratch_filtered", "scratch_filtered ASC"),
                 ("is_exclude_zone", "is_exclude_zone ASC"), ("is_aoi_coord", "is_aoi_coord DESC"),
                 ("score", "score DESC")),
                TILES_PER_IMAGE,
                {
                    "decision_context": "substr(decision_context, 1, 16384)",
                    "edge_light_leak_result": "substr(edge_light_leak_result, 1, 4096)",
                    "zone": "substr(zone, 1, 16)",
                    "heatmap_path": "substr(heatmap_path, 1, 1024)",
                },
            )
            for tile in tiles:
                tile_index += 1
                tile_key = f"tile.{tile_index}"
                prefix = tile_key + "."
                for key in _CORE_TILE_FIELDS:
                    evidence.update(_fact(prefix + key, tile[key], _saved_value(key, tile[key])))
                evidence[prefix + "image_index"] = image_index
                if "is_aoi_coord" in tile_columns:
                    aoi_flag = _saved_value("is_aoi_coord", tile["is_aoi_coord"])
                    if aoi_flag is not None:
                        evidence[prefix + "is_aoi_coord"] = aoi_flag
                point_number = aoi_point_map.get(tile["id"])
                if isinstance(point_number, int) and point_number >= 1:
                    evidence[prefix + "aoi_point_number"] = point_number
                if "scratch_score" in tile_columns:
                    scratch_val = _number(tile["scratch_score"])
                    if scratch_val is not None:
                        evidence[prefix + "scratch_score"] = scratch_val
                if "zone" in tile_columns and isinstance(tile["zone"], str):
                    norm_zone = tile["zone"].strip().lower()
                    if norm_zone in _ZONES:
                        evidence[prefix + "zone"] = norm_zone
                dist = _aoi_peak_distance(tile)
                if dist is not None:
                    evidence[prefix + "aoi_peak_distance_px"] = dist
                if "edge_light_leak_result" in tile_columns and tile["edge_light_leak_result"]:
                    rescued = _edge_light_leak_rescued(tile["edge_light_leak_result"])
                    if rescued is not None:
                        evidence[prefix + "edge_light_leak_rescued"] = rescued
                heatmap_path = tile["heatmap_path"] if "heatmap_path" in tile_columns else None
                if isinstance(heatmap_path, str) and heatmap_path.strip():
                    evidence[prefix + "has_heatmap"] = True
                context = _decoded(tile["decision_context"], dict)
                threshold = None
                if context is not None or not tile["decision_context"]:
                    context = context or {}
                    detector = context.get("detector")
                    evidence.update(_fact(prefix + "detector", detector,
                                          detector if _valid_wire_value("detector", detector) else None))
                    threshold = _number(context.get("score_threshold"))
                    evidence.update(_fact(prefix + "score_threshold", context.get("score_threshold"), threshold))
                score = evidence.get(prefix + "score")
                if (isinstance(score, (int, float)) and not isinstance(score, bool)
                        and score >= 0 and isinstance(threshold, (int, float)) and threshold > 0):
                    evidence[prefix + "score_ratio"] = round(float(score) / float(threshold), 4)
                if (load_visuals and isinstance(heatmap_path, str) and heatmap_path.strip()
                        and not is_bomb_visual(evidence, tile_key)):
                    visual_candidates.append({
                        "tile_index": tile_index,
                        "tile_key": tile_key,
                        "tile_id": evidence.get(prefix + "tile_id"),
                        "aoi_point_number": evidence.get(prefix + "aoi_point_number"),
                        "lighting": lighting,
                        "image_index": image_index,
                        "heatmap_path": heatmap_path.strip(),
                        "is_anomaly": evidence.get(prefix + "is_anomaly"),
                        "is_dust": evidence.get(prefix + "is_dust"),
                        "scratch_filtered": evidence.get(prefix + "scratch_filtered"),
                        "is_exclude_zone": evidence.get(prefix + "is_exclude_zone"),
                        "is_aoi_coord": evidence.get(prefix + "is_aoi_coord"),
                        "score": score,
                    })
        if not images:
            evidence.update({"image.1." + k: None for k in ("result_id", *_IMAGE_FIELDS)})
        if not tile_index:
            evidence.update({"tile.1." + k: None for k in (*_CORE_TILE_FIELDS, "image_index", "detector", "score_threshold")})

    validated_evidence = validate_evidence(evidence)
    if not load_visuals:
        return validated_evidence, [], []

    wire_images = []
    visual_meta = []
    cap = max(0, min(int(max_images), MAX_VISUAL_IMAGES))
    for candidate in sorted(visual_candidates, key=_visual_priority):
        if len(wire_images) >= cap:
            break
        encoded = _encode_visual(candidate["heatmap_path"])
        if encoded is None:
            continue
        wire_images.append({
            "tile_key": candidate["tile_key"],
            "mime_type": encoded["mime_type"],
            "data_b64": encoded["data_b64"],
        })
        meta_entry = {
            "tile_key": candidate["tile_key"],
            "tile_id": candidate["tile_id"],
            "image_index": candidate["image_index"],
            "mime_type": encoded["mime_type"],
            "width": encoded["width"],
            "height": encoded["height"],
            "bytes": encoded["bytes"],
            "heatmap_path": candidate["heatmap_path"],
        }
        if candidate["lighting"] is not None:
            meta_entry["lighting"] = candidate["lighting"]
        if candidate["aoi_point_number"] is not None:
            meta_entry["aoi_point_number"] = candidate["aoi_point_number"]
        if candidate["is_aoi_coord"] is True:
            meta_entry["is_aoi_coord"] = True
        visual_meta.append(meta_entry)
    validated_images = validate_images(wire_images, validated_evidence)
    return validated_evidence, validated_images, visual_meta


def build_evidence(db_path: str | Path, record_id: int) -> dict[str, str | int | float | bool | None]:
    """Return bounded, wire-validated structured facts for one inference record."""
    evidence, _, _ = _build_snapshot(db_path, record_id, load_visuals=False)
    return evidence


def build_evidence_with_visuals(
    db_path: str | Path,
    record_id: int,
    *,
    max_images: int = MAX_VISUAL_IMAGES,
) -> tuple[dict[str, str | int | float | bool | None], list[dict[str, str]], list[dict]]:
    """Return validated structured facts plus up to max_images resized tile composite visuals."""
    return _build_snapshot(db_path, record_id, load_visuals=True, max_images=max_images)


_DEFAULT_BUILD_EVIDENCE = build_evidence
