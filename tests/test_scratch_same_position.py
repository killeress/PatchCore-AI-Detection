import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from capi_inference import ImageResult, TileInfo
from capi_preprocess import map_product_coord_to_image
from capi_scratch_export import export_misrescue_samples
from capi_server import aggregate_judgment, results_to_db_data
from capi_station_adapter import AAPIStationAdapter, StationAdapter
from capi_tile_diagnostics import decorate_edge_ng_evidence
from scratch_filter import ScratchFilter


WHITE = "W0F00000_083811.tif"
GREEN = "G0F00000_083816.tif"
RED = "R0F00000_083815.tif"
GRAY = "WGF50500_083813.tif"
BOUNDS = (1178, 1605, 5269, 3918)
RESOLUTION = (1366, 768)


class Classifier:
    conformal_threshold = .7

    def __init__(self, fail_values=()):
        self.calls = []
        self.fail_values = set(fail_values)

    def predict(self, image):
        raw = int(image.flat[0])
        if raw in self.fail_values:
            raise RuntimeError(f"simulated failure for {raw}")
        score = raw / 100
        self.calls.append(score)
        return score


def _peak_image_xy(x, y):
    if isinstance(x, int) and not isinstance(x, bool) and isinstance(y, int) and not isinstance(y, bool):
        if 0 <= x <= RESOLUTION[0] and 0 <= y <= RESOLUTION[1]:
            return map_product_coord_to_image(x, y, BOUNDS, RESOLUTION)
    return (-1, -1)


def screen(name, *points, panel="YQA0WA017E41"):
    tiles = []
    for i, point in enumerate(points):
        if len(point) == 4:
            x, y, value, peak_product = point
            peak_x, peak_y = _peak_image_xy(*peak_product)
        else:
            x, y, value = point
            peak_x, peak_y = _peak_image_xy(x, y)
        tiles.append(TileInfo(
            tile_id=i, x=4758, y=2445, width=512, height=512,
            image=np.full((512, 512), value, np.uint8), is_aoi_coord_tile=True,
            aoi_defect_code="PCDK2", aoi_product_x=x, aoi_product_y=y, zone="edge",
            anomaly_peak_x=peak_x, anomaly_peak_y=peak_y, anomaly_peak_source="aoi_roi",
            dust_region_details=[{"is_dust": False}],
            decision_context={"aoi_judgment_roi": {"enabled": True, "radius_product_px": 25}},
        ))
    return ImageResult(
        image_path=Path(panel, name), image_size=(6576, 4384), otsu_bounds=BOUNDS,
        raw_bounds=BOUNDS,
        exclusion_regions=[], tiles=tiles, excluded_tile_count=0, processed_tile_count=len(tiles),
        processing_time=0., anomaly_tiles=[(tile, .8, None) for tile in tiles],
    )


def review(results, *, radius=10, donor_min_score=0.0, classifier=None, station=None):
    classifier = classifier or Classifier()
    ScratchFilter(classifier, 1.0).apply_to_panel_results(
        results, station=station or StationAdapter(), product_resolution=RESOLUTION,
        radius_product_px=radius, donor_min_score=donor_min_score,
    )
    return classifier.calls


@pytest.mark.parametrize("white_first", [True, False])
def test_reported_points_always_scored_and_identical_in_either_order(white_first):
    white = screen(WHITE, (1334, 362, 95))
    green = screen(GREEN, (1326, 361, 12))
    gray = screen(GRAY, (1335, 358, 13))
    white.tiles[0].tile_id = 9
    green.tiles[0].tile_id = 3
    green.tiles[0].y = 2442
    green.tiles[0].decision_context["previous_stage"] = True
    results = [white, green, gray] if white_first else [green, white, gray]
    calls = review(results)
    assert sorted(calls) == [.12, .13, .95]
    assert [r.scratch_filter_count for r in results] == [1, 1, 1]
    assert gray.tiles[0].decision_context["scratch_same_position"]["source_image"] == WHITE
    assert not (white.tiles[0].decision_context or {}).get("scratch_same_position")
    assert aggregate_judgment(results)[0] == "OK"

    images = results_to_db_data([green], heatmap_info={})
    decorate_edge_ng_evidence({"images": images})
    saved = images[0]["tiles"][0]
    assert images[0]["is_ng"] == 0 and saved["scratch_filtered"]
    assert saved["scratch_score"] == pytest.approx(.12)
    assert saved["scratch_same_position"] == {
        "source_image": WHITE, "source_tile_id": 9, "source_product_xy": [1334, 362],
        "source_peak_product_xy": [1334, 362], "peer_peak_product_xy": [1326, 361],
        "source_score": .95, "threshold": .7, "donor_threshold": .7, "radius_product_px": 10,
        "peak_radius_product_px": 15,
        "distance_product_px": 8.062, "peak_distance_product_px": 8.062, "local_score": .12,
    }
    assert green.tiles[0].decision_context["previous_stage"]
    assert "跨畫面沿用刮痕" in saved["decision_evidence"]["title"]
    assert any(WHITE in note for note in saved["decision_evidence"]["notes"])
    metric_labels = [m["label"] for m in saved["decision_evidence"]["metrics"]]
    assert "熱區峰值距離" in metric_labels and "本畫面原始刮痕分數" in metric_labels


def test_selects_highest_scoring_donor_independent_of_image_order():
    for order in ((WHITE, RED, GREEN), (GREEN, RED, WHITE)):
        by_name = {
            WHITE: screen(WHITE, (100, 100, 92)),
            RED: screen(RED, (102, 100, 98)),
            GREEN: screen(GREEN, (101, 100, 15)),
        }
        review([by_name[n] for n in order])
        assert by_name[GREEN].tiles[0].scratch_filtered
        assert by_name[GREEN].tiles[0].decision_context["scratch_same_position"]["source_image"] == RED
        assert "scratch_same_position" not in by_name[WHITE].tiles[0].decision_context
        assert "scratch_same_position" not in by_name[RED].tiles[0].decision_context


def test_borderline_direct_hit_below_donor_threshold_does_not_propagate():
    white = screen(WHITE, (1334, 362, 78))
    green = screen(GREEN, (1326, 361, 12))
    review([white, green], donor_min_score=0.9)
    assert white.tiles[0].scratch_filtered is True
    assert green.tiles[0].scratch_filtered is False
    assert "scratch_same_position" not in green.tiles[0].decision_context


def test_peak_distance_mismatch_blocks_inheritance():
    white = screen(WHITE, (813, 359, 95, (795, 359)))
    green = screen(GREEN, (806, 359, 12, (828, 359)))
    review([white, green], radius=10)
    assert white.tiles[0].scratch_filtered is True
    assert green.tiles[0].scratch_filtered is False
    assert "scratch_same_position" not in green.tiles[0].decision_context


def test_classifier_failure_on_peer_fails_closed():
    white = screen(WHITE, (1334, 362, 95))
    green = screen(GREEN, (1326, 361, 12))
    review([white, green], classifier=Classifier(fail_values={12}))
    assert white.tiles[0].scratch_filtered is True
    assert green.tiles[0].scratch_filtered is False
    assert green.tiles[0].scratch_score == 0.0


@pytest.mark.parametrize("white_peak", [(1334, 362), (1342, 360), (1348, 358)])
def test_default_panel_call_enables_yqa0wa017e41_example_and_low_conformal_bundle(white_peak):
    class LowConformalClassifier(Classifier):
        conformal_threshold = 0.000783

        def predict(self, image):
            raw = int(image.flat[0])
            return 0.62 if raw == 62 else 0.0002

    white = screen(WHITE, (1334, 362, 62, white_peak))
    green = screen(GREEN, (1326, 361, 0, (1336, 363)))
    gray = screen(GRAY, (1335, 358, 0, (1348, 358)))
    ScratchFilter(LowConformalClassifier(), 1.5).apply_to_panel_results(
        [white, green, gray], station=StationAdapter(), product_resolution=RESOLUTION,
    )
    assert white.tiles[0].scratch_filtered is True
    assert green.tiles[0].scratch_filtered is True
    assert gray.tiles[0].scratch_filtered is True
    assert green.tiles[0].decision_context["scratch_same_position"]["source_image"] == WHITE
    assert gray.tiles[0].decision_context["scratch_same_position"]["source_image"] == WHITE


@pytest.mark.parametrize("detail_text,blobs,expected", [
    ("Thr:25 P:0 Area:0 NO_DUST -> REAL_NG", 1, True),
    ("Thr:25 P:0 Area:0 NO_DUST -> REAL_NG", 2, False),
    ("OMIT_OVEREXPOSED -> REAL_NG", 1, False),
    ("", 1, False),
])
def test_clean_omit_uses_heatmap_component_count_and_fails_closed_otherwise(detail_text, blobs, expected):
    white = screen(WHITE, (1334, 362, 95))
    green = screen(GREEN, (1326, 361, 12))
    amap = np.zeros((64, 64), dtype=np.float32)
    amap[10:14, 10:14] = 0.8
    if blobs == 2:
        amap[40:44, 40:44] = 0.75
    green.tiles[0].dust_region_details = None
    green.tiles[0].dust_detail_text = detail_text
    green.anomaly_tiles = [(green.tiles[0], .8, amap)]
    review([white, green])
    assert green.tiles[0].scratch_filtered is expected


def test_record_review_sorting_filtering_and_misrescue_export(tmp_path):
    from capi_database import CAPIDatabase
    from capi_web import CAPIWebHandler

    img_dir = tmp_path / "panel"
    img_dir.mkdir()
    green_img = img_dir / GREEN
    white_img = img_dir / WHITE
    for path in (green_img, white_img):
        cv2.imwrite(str(path), np.full((512, 512, 3), 120, dtype=np.uint8))

    white = screen(WHITE, (1334, 362, 95), panel=str(img_dir))
    green = screen(GREEN, (1326, 361, 12), panel=str(img_dir))
    red = screen(RED, (500, 300, 74), panel=str(img_dir))
    green.tiles[0].x = green.tiles[0].y = 0
    white.tiles[0].x = white.tiles[0].y = 0
    review([white, green, red])

    db = CAPIDatabase(str(tmp_path / "results.db"))
    record_id = db.save_inference_record(
        glass_id="YQA0WA017E41", model_id="MODEL", machine_no="CAPI", resolution=RESOLUTION,
        machine_judgment="NG", ai_judgment="OK", image_dir=str(img_dir), total_images=3, ng_images=0,
        ng_details="[]", request_time="2026-12-04 08:28:00", response_time="2026-12-04 08:28:37",
        processing_seconds=37., image_results_data=results_to_db_data([white, green, red], heatmap_info={}),
    )

    # score_asc ranks direct borderline hits ahead of inherited tiles.
    ordered = db.list_scratch_rescued_tiles(order_by="score_asc")
    assert [c["image_name"] for c in ordered] == [RED, WHITE, GREEN]
    assert [c["image_name"] for c in db.list_scratch_rescued_tiles(source_mode="direct", order_by="score_asc")] == [RED, WHITE]
    assert [c["image_name"] for c in db.list_scratch_rescued_tiles(source_mode="inherited")] == [GREEN]
    assert db.count_scratch_rescued_tiles(source_mode="direct")["total"] == 2
    assert db.count_scratch_rescued_tiles(source_mode="inherited")["total"] == 1

    inherited = ordered[2]
    assert inherited["scratch_score"] == pytest.approx(.12)
    assert inherited["scratch_same_position"]["local_score"] == pytest.approx(.12)
    assert inherited["scratch_same_position"]["source_image"] == WHITE

    # Misrescue export writes rescue_mode and source traceability columns.
    db.mark_scratch_misrescue(inherited["tile_id"], note="real dot")
    db.mark_scratch_misrescue(ordered[1]["tile_id"], note="source false positive")
    summary = export_misrescue_samples(db, tmp_path / "export")
    assert summary["exported"] == 2
    assert summary["inherited_exported"] == 1
    manifest = Path(summary["job_dir"]) / "manifest.csv"
    with manifest.open("r", encoding="utf-8-sig", newline="") as f:
        rows = {row["image_name"]: row for row in csv.DictReader(f)}
    assert rows[GREEN]["rescue_mode"] == "same_position"
    assert rows[GREEN]["source_image"] == WHITE
    assert rows[GREEN]["source_tile_id"] == "0"
    assert rows[GREEN]["source_scratch_score"] == "0.950000"
    assert rows[WHITE]["rescue_mode"] == "direct"
    assert rows[WHITE]["source_image"] == ""

    detail = db.get_record_detail(record_id)
    CAPIWebHandler.init_jinja()
    for template in ("record_detail.html", "record_detail_v3.html"):
        html = CAPIWebHandler.jinja_env.get_template(template).render(detail=detail, heatmap_base_dir="/heatmaps")
        assert "跨畫面刮痕 OK" in html and WHITE in html and "8.06" in html
        assert "熱區峰值距離" in html and "來源畫面刮痕分數" in html and "本畫面原始刮痕分數" in html


@pytest.mark.parametrize("delta,matched", [((6, 8), True), ((8, 8), False), ((11, 0), False)])
def test_uses_product_distance_even_when_crop_origins_coincide(delta, matched):
    white = screen(WHITE, (100, 100, 95))
    green = screen(GREEN, (100 + delta[0], 100 + delta[1], 12))
    calls = review([white, green])
    assert green.tiles[0].scratch_filtered is matched
    assert len(calls) == 2
    assert aggregate_judgment([white, green])[0] == ("OK" if matched else "NG")


@pytest.mark.parametrize("xy", [(0, 0), (-1, 1), (1367, 300), (10, 769), (None, 50), (True, 50)])
def test_coincident_invalid_product_coordinates_cannot_match(xy):
    white = screen(WHITE, (*xy, 95))
    green = screen(GREEN, (*xy, 12))
    assert review([white, green]) == [.95, .12]
    assert not green.tiles[0].scratch_filtered


@pytest.mark.parametrize("extra", [
    "duplicate", "unscored_duplicate", "repeat_lighting", "chain",
    "nearby_diff_code_same_screen", "nearby_diff_code_other_screen",
])
def test_ambiguous_or_chained_positions_are_scored_individually(extra):
    white = screen(WHITE, (100, 100, 95))
    green = screen(GREEN, (107, 100, 12))
    results = [white, green]
    if extra in ("duplicate", "unscored_duplicate"):
        green = screen(GREEN, (107, 100, 12), (103, 101, 15))
        results[1] = green
        if extra == "unscored_duplicate":
            green.anomaly_tiles.pop()
    elif extra == "repeat_lighting":
        results.append(screen("G0F00000_083817.tif", (104, 100, 14)))
    elif extra == "nearby_diff_code_same_screen":
        green = screen(GREEN, (107, 100, 12), (105, 100, 15))
        green.tiles[1].aoi_defect_code = "PTMD6"
        results[1] = green
    elif extra == "nearby_diff_code_other_screen":
        other = screen(RED, (103, 100, 14))
        other.tiles[0].aoi_defect_code = "PTMD6"
        results.append(other)
    else:
        results.append(screen(GRAY, (115, 100, 13)))
    entries = [tile for result in results for tile, _, _ in result.anomaly_tiles]
    assert len(review(results)) == len(entries)
    assert [t for t in entries if t.scratch_filtered] == [white.tiles[0]]


@pytest.mark.parametrize("changes", [
    {"aoi_defect_code": "PTMD6"}, {"aoi_defect_code": ""},
    {"aoi_coordinate_space": "image"}, {"is_aoi_coord_tile": False},
    {"aoi_source_prefix": "R0F00000"}, {"is_bomb": True}, {"is_aoi_coord_below_threshold": True},
    {"insufficient_coverage": True}, {"decision_context": {"aoi_crop_coverage": {"insufficient_coverage": True}}},
    {"decision_context": {"aoi_crop_coverage": {"status": "insufficient_coverage"}}},
    {"decision_context": {"aoi_dust_residual": {"status": "remaining"}}},
    {"decision_context": {"aoi_dust_residual": {"status": "unconfirmed"}}},
    {"decision_context": {}},
    {"decision_context": {"aoi_judgment_roi": {"enabled": False}}},
    {"dust_region_details": None},
    {"dust_region_details": []},
    {"anomaly_peak_x": -1, "anomaly_peak_y": -1},
    {"anomaly_peak_source": "aoi_roi_empty"},
    {"is_in_exclude_zone": True}, {"is_suspected_dust_or_scratch": True},
    {"is_bright_spot_detection": True}, {"is_half_spot_detection": True},
    {"edge_light_leak_result": {"rescue_applied": True}}, {"bomb_remaining_points": [(123, 456)]},
    {"dust_region_details": [{"is_dust": False}, {"is_dust": False}]},
])
def test_protected_or_invalid_point_neither_donates_nor_inherits(changes):
    for restricted_value, other_value in [(95, 12), (12, 95)]:
        white = screen(WHITE, (1334, 362, restricted_value))
        green = screen(GREEN, (1326, 361, other_value))
        for name, value in changes.items():
            if name == "decision_context" and "aoi_judgment_roi" not in value and value:
                merged = dict(white.tiles[0].decision_context, **value)
                setattr(white.tiles[0], name, merged)
            else:
                setattr(white.tiles[0], name, value)
        review([white, green])
        low_score_image = white if restricted_value == 12 else green
        assert not low_score_image.tiles[0].scratch_filtered
        for result in (white, green):
            assert "scratch_same_position" not in (result.tiles[0].decision_context or {})


def test_panel_boundaries_retries_and_disabling_propagation():
    white = screen(WHITE, (1334, 362, 95))
    green = screen(GREEN, (1326, 361, 12))
    other_panel = screen(GREEN, (1326, 361, 13), panel="another_glass")
    assert review([white, green, other_panel]) == [.95, .12, .13]
    assert green.tiles[0].scratch_filtered
    assert not other_panel.tiles[0].scratch_filtered
    assert review([white, green], radius=0) == [.95, .12]
    assert green.scratch_filter_count == 0
    assert "scratch_same_position" not in green.tiles[0].decision_context
    classifier = Classifier()
    cached = ScratchFilter(classifier, 1.0)
    for result in ([white, green], [other_panel], [green]):
        cached.apply_to_panel_results(
            result, station=StationAdapter(), product_resolution=RESOLUTION, radius_product_px=10,
        )
    assert classifier.calls == [.95, .12, .13, .12]
    assert not green.tiles[0].scratch_filtered


def test_no_direct_hit_and_black_alias_never_seeds_or_follows():
    station = AAPIStationAdapter()
    white = screen("YQA0WA017E41W0F00000083811.tif", (10, 10, 70))
    green = screen("YQA0WA017E41G0F00000083816.tif", (10, 10, 12))
    black = screen("YQA0WA017E41B8F00000083821.tif", (10, 10, 99))
    assert review([black, white, green], station=station) == [.7, .12]
    assert not any(r.scratch_filter_count for r in (black, white, green))
    white.tiles[0].image[:] = 95
    assert review([white, black, green], station=station) == [.95, .12]
    assert not black.tiles[0].scratch_filtered
    assert green.tiles[0].scratch_filtered
