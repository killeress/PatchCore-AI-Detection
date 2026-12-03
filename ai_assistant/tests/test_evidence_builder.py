"""Isolation, field selection and missing-data behavior on current and legacy records."""

import json
import sqlite3
from contextlib import closing

import pytest

from ai_assistant.evidence_builder import (
    RecordNotFound, build_evidence, build_evidence_with_visuals, validate_evidence, validate_images,
)


@pytest.mark.parametrize("facts", [
    {}, [], {"record.raw_log": "text"}, {"record.total_images": True}, {"tile.1.is_dust": 1},
    {"record.final_result": "ERR:SECRET"}, {"record.final_result": "NG\nextra text"},
    {"tile.0.score": .2}, {"tile.7.score": .2}, {"image.4.is_ng": True},
    {"tile.01.score": .2}, {"tile.1.score": float("nan")}, {"tile.1.score": float("inf")},
    {"tile.1.image_index": 4}, {"record.ng_images": .5}, {"image.1.result_id": 0},
    {"tile.1.tile_id": 2**80}, {"within_spec.reason": {"secret": 123}},
    {"within_spec.status": ["within_spec"]}, {"within_spec.source": "x" * 256},
])
def test_wire_contract_rejects_unknown_fields_and_types(facts):
    with pytest.raises(ValueError):
        validate_evidence(facts)


def test_partial_wire_evidence_round_trip():
    facts = {
        "record.final_result": "OK-i", "record.total_images": 3, "record.has_error": False,
        "within_spec.reason": "未符合規格內條件", "within_spec.threshold_mm": None,
        "image.3.result_id": 12, "tile.6.image_index": 3, "tile.6.tile_id": -1,
        "tile.6.score_threshold": .23, "tile.6.detector": "patchcore",
    }
    assert validate_evidence(json.loads(json.dumps(facts))) == facts


def test_bounded_snapshot_from_current_tables(tmp_path):
    db_path = tmp_path / "case #.db"
    log = (
        "SECRET-PATH " * 2000
        + "\n[WITHIN_SPEC_INFERENCE] 原始 AI=NG，一般缺陷已執行規格內檢查，結果=not_within_spec；整片判定合併側拍結果"
        + "\n  matched_machine=SECRET-MACHINE；target_tiles=3；evaluated_tiles=2"
        + "\n  明細：SECRET-URL"
    )
    detail = {
        "inference_auto_decision": {"status": "not_within_spec", "reason": "未符合規格內條件"},
        "panel_totals": [
            {"within": True, "max_size_mm": 0.1},
            {"within": False, "max_size_mm": 0.4, "threshold_mm": 0.3},
        ],
        "panel_summary": {"non_dot_residue_count": 0, "missed_dot_tile_count": 1},
        "raw_data": "SECRET-DETAIL" * 5000,
    }
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript("""
            CREATE TABLE inference_records (id INTEGER PRIMARY KEY, ai_judgment, machine_judgment,
                total_images, ng_images, omit_overexposed, error_message, inference_log, glass_id);
            CREATE TABLE image_results (id INTEGER PRIMARY KEY, record_id, is_ng, max_score, image_path);
            CREATE TABLE tile_results (id INTEGER PRIMARY KEY, image_result_id, tile_id,
                is_anomaly, is_dust, score, dust_iou, decision_context);
            CREATE TABLE within_spec_review_log (id INTEGER PRIMARY KEY, inference_record_id,
                suggested, source, reason, detail_json);
        """)
        db.execute("INSERT INTO inference_records VALUES (1, 'NG', 'NG', 4, 1, 0, '', ?, 'SECRET-ID')", (log,))
        db.executemany("INSERT INTO image_results VALUES (?, 1, ?, ?, 'SECRET-IMG')",
                       [(1, 0, .02), (2, 0, .5), (3, 1, .84), (4, 0, .7)])
        db.execute("INSERT INTO image_results VALUES (5, 2, 1, 99, 'OTHER CASE')")
        db.executemany("INSERT INTO tile_results VALUES (?, 3, ?, ?, ?, ?, ?, ?)", [
            (1, 9, 0, 0, .1, .2, ""),
            (2, 10, 1, 1, .99, .95, "invalid"),
            (3, 11, 1, 0, .84, .02, '{"score_threshold":0.6,"detector":"patchcore","extra":"SECRET-CONTEXT"}'),
        ])
        db.execute("INSERT INTO within_spec_review_log VALUES (1, 1, 0, 'inference', '', ?)", (json.dumps(detail),))
        db.execute("INSERT INTO within_spec_review_log VALUES (2, 1, 1, 'review', 'SECRET-TEXT', '{}')")
    before = db_path.read_bytes()
    evidence = build_evidence(db_path, 1)
    assert validate_evidence(json.loads(json.dumps(evidence))) == evidence
    assert evidence["record.final_result"] == "NG"
    assert evidence["record.has_error"] is False
    assert evidence["image.1.max_score"] == .84
    assert evidence["image.1.is_ng"] is True
    assert evidence["image.1.result_id"] == 3
    assert "image.4.is_ng" not in evidence
    assert evidence["tile.1.image_index"] == 1
    assert evidence["tile.1.tile_id"] == 11
    assert evidence["tile.1.score_threshold"] == .6
    assert evidence["tile.1.detector"] == "patchcore"
    assert evidence["tile.2.is_dust"] is True
    assert "tile.2.score_threshold" not in evidence
    assert "tile.3.is_dust" not in evidence
    assert evidence["within_spec.source"] == "inference"
    assert evidence["within_spec.suggested"] is False
    assert evidence["within_spec.reason"] == "未符合規格內條件"
    assert evidence["within_spec.max_size_mm"] == .4
    assert evidence["within_spec.threshold_mm"] == .3
    assert evidence["within_spec.non_dot_residue_count"] == 0
    assert evidence["within_spec.missed_dot_tile_count"] == 1
    assert evidence["log.within_spec_status"] == "not_within_spec"
    assert evidence["log.within_spec_scope"] == "front"
    assert evidence["log.target_tiles"] == 3
    assert evidence["log.evaluated_tiles"] == 2
    assert "SECRET" not in json.dumps(evidence) and "OTHER CASE" not in json.dumps(evidence)
    assert db_path.read_bytes() == before


def test_missing_tables_and_unstructured_error_are_safe(tmp_path):
    db_path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY, ai_judgment TEXT)")
        db.execute("INSERT INTO inference_records VALUES (7, 'ERR:INFERENCE_FAILED (SECRET host/path)')")
    facts = build_evidence(db_path, 7)
    assert facts["record.final_result"] == "ERR:INFERENCE_FAILED"
    assert all(value is None for key, value in facts.items() if key != "record.final_result")
    with pytest.raises(RecordNotFound):
        build_evidence(db_path, 8)
    missing_db = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        build_evidence(missing_db, 8)
    assert not missing_db.exists()
    empty = tmp_path / "empty.db"
    empty.touch()
    with pytest.raises(sqlite3.OperationalError):
        build_evidence(empty, 8)


def test_corrupt_review_and_unrelated_log_lines(tmp_path):
    db_path = tmp_path / "bad-fields.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript("""
            CREATE TABLE inference_records (id INTEGER PRIMARY KEY, ai_judgment TEXT, inference_log TEXT);
            CREATE TABLE within_spec_review_log (id INTEGER PRIMARY KEY, inference_record_id,
                suggested INTEGER, source TEXT, reason TEXT, detail_json TEXT);
            INSERT INTO inference_records VALUES (1, 'OK-s', 'unknown text target_tiles=42；evaluated_tiles=42');
            INSERT INTO within_spec_review_log VALUES (1, 1, 1, 'review', 'SECRET free text', '{bad');
        """)
    facts = build_evidence(db_path, 1)
    assert facts["record.final_result"] == "OK-s"
    assert facts["within_spec.source"] == "review"
    assert facts["within_spec.suggested"] is True
    assert "within_spec.reason" not in facts
    assert "within_spec.status" not in facts
    assert "log.target_tiles" not in facts
    assert facts["log.recognized_event_in_excerpt"] is False


def test_regenerated_calculation_keeps_its_own_provenance(tmp_path):
    db_path = tmp_path / "regenerated.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY, ai_judgment, inference_log)")
        db.execute("CREATE TABLE within_spec_review_log(id INTEGER PRIMARY KEY, inference_record_id, "
                   "source, suggested, detail_json)")
        db.execute("INSERT INTO inference_records VALUES (1, 'NG', ?)", (
            "[WITHIN_SPEC_INFERENCE] 原始 AI=NG，已執行規格內檢查，結果=not_within_spec",
        ))
        # The UI saves a recalculation with the same source; a later record cannot
        # override the authoritative inference note attached to the main row.
        for suggested, status in [(0, "not_within_spec"), (1, "within_spec")]:
            detail = {"inference_auto_decision": {"status": status}}
            db.execute("INSERT INTO within_spec_review_log(inference_record_id, source, suggested, detail_json) "
                       "VALUES (1, 'inference', ?, ?)", (suggested, json.dumps(detail)))
    facts = build_evidence(db_path, 1)
    assert facts["record.final_result"] == "NG"
    assert facts["log.within_spec_status"] == "not_within_spec"
    assert facts["within_spec.status"] == "within_spec"
    assert facts["within_spec.source"] == "inference"


def test_station_sqlite_without_json_functions(tmp_path, monkeypatch):
    from ai_assistant.evidence_builder import _LEGACY_DETAIL_BYTES

    db_path = tmp_path / "legacy-json.db"
    summary = {"inference_auto_decision": {"status": "not_within_spec", "reason": "未符合規格內條件"},
               "panel_summary": {"missed_dot_tile_count": 2},
               "panel_totals": [{"within": False, "max_size_mm": .4, "threshold_mm": .3}]}
    raw = [
        json.dumps(summary), "{broken", json.dumps(dict(summary, diagnostics="X" * _LEGACY_DETAIL_BYTES)),
        json.dumps({"inference_auto_decision": {"reason": ["sensitive"], "status": {"bad": 1}}}),
        '{"panel_summary":{"missed_dot_tile_count":NaN}}',
    ]
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript("""
            CREATE TABLE inference_records (id INTEGER PRIMARY KEY, ai_judgment);
            CREATE TABLE within_spec_review_log (id INTEGER PRIMARY KEY, inference_record_id, source, suggested, detail_json);
        """)
        for i, saved in enumerate(raw, 1):
            db.execute("INSERT INTO inference_records VALUES (?, 'NG')", (i,))
            db.execute("INSERT INTO within_spec_review_log VALUES (?, ?, 'inference', 0, ?)", (i, i, saved))
    modern = [build_evidence(db_path, i) for i in range(1, len(raw) + 1)]

    class NoJSON(sqlite3.Connection):
        def execute(self, sql, *args):
            if "json_valid(" in sql:
                raise sqlite3.OperationalError("no such function: json_valid")
            return super().execute(sql, *args)

    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, **kw, factory=NoJSON))
    legacy = [build_evidence(db_path, i) for i in range(1, len(raw) + 1)]
    for i in (0, 1, 3, 4):
        assert legacy[i] == modern[i]
    assert legacy[0]["within_spec.max_size_mm"] == .4 and legacy[0]["within_spec.missed_dot_tile_count"] == 2
    assert modern[2]["within_spec.status"] == "not_within_spec"
    assert {k: v for k, v in legacy[2].items() if k.startswith("within_spec.")} == {
        "within_spec.source": "inference", "within_spec.suggested": False}


def test_budget_stops_legacy_full_scan(tmp_path, monkeypatch):
    db_path = tmp_path / "unindexed.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE inference_records(id INTEGER PRIMARY KEY, ai_judgment)")
        db.execute("INSERT INTO inference_records VALUES (1, 'NG')")
        db.execute("CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id, max_score)")
        db.executemany("INSERT INTO image_results VALUES (?, 1, ?)", ((i, i / 1000) for i in range(1, 1001)))
    monkeypatch.setattr("ai_assistant.evidence_builder._QUERY_BUDGET_SECONDS", 0)
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        build_evidence(db_path, 1)


def test_over_miss_clues_and_tile_visuals(tmp_path):
    import base64
    import struct
    import zlib

    def make_png(path):
        w = h = 64
        raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
        chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        path.write_bytes(png)

    hm_aoi = tmp_path / "heatmap_aoi_low.png"
    hm_dust = tmp_path / "heatmap_dust.png"
    make_png(hm_aoi)
    make_png(hm_dust)

    db_path = tmp_path / "miss.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript("""
            CREATE TABLE inference_records (id INTEGER PRIMARY KEY, ai_judgment, machine_judgment,
                total_images, ng_images, omit_overexposed, error_message, inference_log, aoi_machine_coords);
            CREATE TABLE image_results (id INTEGER PRIMARY KEY, record_id, image_name, is_ng, max_score);
            CREATE TABLE tile_results (id INTEGER PRIMARY KEY, image_result_id, tile_id,
                is_anomaly, is_dust, score, dust_iou, is_bomb, scratch_filtered, is_exclude_zone,
                is_aoi_coord, aoi_product_x, aoi_product_y, aoi_defect_code,
                peak_x, peak_y, aoi_image_x, aoi_image_y, scratch_score, zone,
                edge_light_leak_result, heatmap_path, decision_context);
            CREATE TABLE edge_defect_results (id INTEGER PRIMARY KEY, image_result_id);
            CREATE TABLE side_white_results (id INTEGER PRIMARY KEY, record_id, status, candidate_count);
        """)
        aoi_coords = json.dumps({"R0F00000": [
            {"product_x": 10, "product_y": 20, "defect_code": "A1"},
            {"product_x": 300, "product_y": 400, "defect_code": "B2"},
        ]})
        db.execute("INSERT INTO inference_records VALUES (1, 'OK', 'NG', 2, 0, 0, '', '', ?)", (aoi_coords,))
        db.execute("INSERT INTO image_results VALUES (10, 1, 'R0F00000_074754.tif', 0, 0.44)")
        db.executemany("INSERT INTO tile_results VALUES (?, 10, ?, ?, ?, ?, ?, 0, 0, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
            (1, 0, 0, 0, 0.44, 0.0, 1, 300, 400, "B2", 103, 204, 100, 200, 0.02, "INNER", "", str(hm_aoi),
             '{"detector":"patchcore","score_threshold":0.5}'),
            (2, 8, 1, 1, 0.78, 0.45, 0, -1, -1, "", 50, 50, -1, -1, 0.1, "edge", "", str(hm_dust),
             '{"detector":"patchcore","score_threshold":0.5}'),
        ])
        db.execute("INSERT INTO edge_defect_results VALUES (1, 10)")
        db.execute("INSERT INTO side_white_results VALUES (1, 1, 'NO_CANDIDATES', 0)")

    evidence, images, meta = build_evidence_with_visuals(db_path, 1)
    assert evidence["image.1.lighting"] == "R0F00000"
    assert evidence["record.edge_defect_count"] == 1
    assert evidence["record.side_white_status"] == "NO_CANDIDATES"
    assert evidence["record.side_white_candidate_count"] == 0
    # Tile 8 (dust-filtered anomaly) and Tile 0 (AOI-coord below threshold, matched to AOI point #2) are both captured.
    by_id = {evidence[f"tile.{i}.tile_id"]: f"tile.{i}" for i in (1, 2)}
    assert set(by_id) == {0, 8}
    aoi_prefix = by_id[0]
    assert evidence[aoi_prefix + ".is_aoi_coord"] is True
    assert evidence[aoi_prefix + ".aoi_point_number"] == 2
    assert evidence[aoi_prefix + ".is_anomaly"] is False
    assert evidence[aoi_prefix + ".aoi_peak_distance_px"] == 5.0
    assert evidence[aoi_prefix + ".score_ratio"] == 0.88
    assert evidence[aoi_prefix + ".zone"] == "inner"
    assert evidence[aoi_prefix + ".has_heatmap"] is True
    assert len(images) == 2 and len(meta) == 2
    assert images[0]["tile_key"] == aoi_prefix  # AOI tile prioritized ahead of dust-filtered tile
    assert meta[0]["lighting"] == "R0F00000" and meta[0]["aoi_point_number"] == 2
    assert validate_images(images, evidence) == images
    # Reject invalid magic bytes or unknown tile key
    bad_b64 = base64.b64encode(b"not an image").decode("ascii")
    with pytest.raises(ValueError):
        validate_images([{"tile_key": aoi_prefix, "mime_type": "image/jpeg", "data_b64": bad_b64}], evidence)
    with pytest.raises(ValueError):
        validate_images([{"tile_key": "tile.6", "mime_type": images[0]["mime_type"], "data_b64": images[0]["data_b64"]}], evidence)


def test_bomb_heatmaps_are_never_loaded_and_non_bomb_aoi_keeps_a_slot(tmp_path, monkeypatch):
    db_path = tmp_path / "bomb.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript("""
            CREATE TABLE inference_records (id INTEGER PRIMARY KEY, ai_judgment, machine_judgment);
            INSERT INTO inference_records VALUES (1, 'OK', 'NG');
            CREATE TABLE image_results (id INTEGER PRIMARY KEY, record_id, image_name, is_bomb, max_score);
            INSERT INTO image_results VALUES (10, 1, 'WGF50500_095027.tif', 1, 1.093);
            INSERT INTO image_results VALUES (20, 1, 'R0F00000_095027.tif', 0, 1.01);
            CREATE TABLE tile_results (id INTEGER PRIMARY KEY, image_result_id, tile_id, is_bomb,
                is_anomaly, is_aoi_coord, score, heatmap_path);
            INSERT INTO tile_results VALUES (1, 10, 0, NULL, 1, 1, 1.093, 'bomb-image.png');
            INSERT INTO tile_results VALUES (2, 20, 0, 1, 1, 1, 1.01, 'bomb-tile.png');
            INSERT INTO tile_results VALUES (3, 20, 1, 1, 1, 1, 0.98, 'other-bomb-tile.png');
            INSERT INTO tile_results VALUES (4, 20, 2, 0, 0, 1, 0.3, 'reported-point.png');
            CREATE TABLE edge_defect_results (id INTEGER PRIMARY KEY, image_result_id, is_bomb);
            INSERT INTO edge_defect_results VALUES (1, 10, 1);
        """)
    loaded = []

    def encode(path):
        loaded.append(path)
        return {"mime_type": "image/jpeg", "data_b64": "/9j/", "width": 64, "height": 64, "bytes": 3}

    monkeypatch.setattr("ai_assistant.evidence_builder._encode_visual", encode)
    evidence, images, meta = build_evidence_with_visuals(db_path, 1)
    assert evidence["image.1.is_bomb"] is True
    assert evidence["tile.3.is_bomb"] is True
    assert evidence["record.edge_defect_count"] == 0
    assert loaded == ["reported-point.png"]
    assert [item["tile_key"] for item in images] == ["tile.2"]
    assert [item["aoi_point_number"] for item in meta] == [3]
