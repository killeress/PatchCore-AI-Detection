from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from capi_database import CAPIDatabase
from capi_web import CAPIWebHandler


AT10 = "GN116BGEAT10S"
AT20 = "GN116BGEAT20S"
OTHER = "GN116BGFAT20S"
LIGHT = "W0F00000"
JOB = "train-at10"


@pytest.fixture
def pool(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db = CAPIDatabase(tmp_path / "pool.db")
    db.create_training_job(JOB, AT10, [])
    bundle_id = db.register_model_bundle({
        "machine_id": AT10, "bundle_path": str(tmp_path / "at10"),
        "trained_at": "2026-10-22", "job_id": JOB,
    })
    handler = object.__new__(CAPIWebHandler)
    handler.db = db
    handler._capi_server_instance = SimpleNamespace(database=db)
    handler.path = f"/api/models/{bundle_id}/retrain_pool/add"
    handler._send_json = lambda data, status=200: setattr(handler, "response", (status, data))
    return handler


def collect(pool, machine, lighting=LIGHT, zone="edge"):
    db = pool.db
    with closing(db._get_conn()) as conn, conn:
        rid = conn.execute(
            "INSERT INTO inference_records (glass_id, model_id, machine_no, request_time) "
            "VALUES ('PANEL', ?, 'TEST', '2026-10-22')", (machine,),
        ).lastrowid
        source = db.db_path.parent / f"tile-{rid}.png"
        source.write_bytes(f"tile {rid}".encode())
        iid = conn.execute(
            "INSERT INTO image_results (record_id, image_name, image_path) VALUES (?, ?, ?)",
            (rid, source.name, str(source)),
        ).lastrowid
        tid = conn.execute("INSERT INTO tile_results (image_result_id) VALUES (?)", (iid,)).lastrowid
    return db.insert_over_retrain_pool_rows([{
        "inference_record_id": rid, "image_result_id": iid, "tile_result_id": tid,
        "machine_id": machine, "pnl_id": "PANEL", "screen_prefix": lighting,
        "lighting": lighting, "zone": zone, "source_path": str(source),
    }])["inserted_ids"][0]


def list_pool(pool, **filters):
    pool._handle_retrain_pool_list({key: [value] for key, value in filters.items()})
    return pool.response


def add(pool, ids, **options):
    pool._read_json_body = lambda: {"pool_ids": ids, "lighting": LIGHT, "zone": "edge", **options}
    pool._handle_models_retrain_pool_add()
    return pool.response


def test_list_defaults_to_this_machine_and_filters_series_before_paging(pool):
    own = collect(pool, AT10)
    sibling = collect(pool, AT20)
    collect(pool, OTHER)
    collect(pool, AT20, zone="inner")
    collect(pool, AT20, lighting="G0F00000")
    filters = dict(machine_id=AT10, lighting=LIGHT, zone="edge")
    status, exact = list_pool(pool, **filters)
    assert status == 200 and [r["id"] for r in exact["items"]] == [own]
    status, family = list_pool(pool, **filters, include_same_series="1", limit="1")
    assert status == 200 and family["total"] == 2
    assert [(r["id"], r["machine_id"]) for r in family["items"]] == [(sibling, AT20)]
    assert list_pool(pool, **filters, include_same_series="1", offset="1")[1]["items"][0]["id"] == own
    assert list_pool(pool)[1]["total"] == 5  # Standalone Pool keeps its unfiltered view.
    assert list_pool(pool, include_same_series="1")[0] == 400
    assert pool.db.list_tile_pool(JOB) == []  # Browsing never imports anything.


def test_add_same_series_requires_opt_in_and_keeps_source_and_target(pool):
    own, sibling = collect(pool, AT10), collect(pool, AT20)
    assert add(pool, [sibling])[0] == 400
    assert add(pool, [sibling], include_same_series=False)[0] == 400
    assert add(pool, [sibling], include_same_series="false")[0] == 400
    assert add(pool, [own])[0] == 200
    status, added = add(pool, [sibling], include_same_series=True)
    assert status == 200 and added["inserted_pool_ids"] == [sibling]
    item, = pool.db.get_over_retrain_pool_items([sibling])
    assert item["machine_id"] == AT20
    assert item["added_to_bundle_id"] == int(pool.path.split("/")[3])
    assert (item["added_to_job_id"], item["added_to_unit"]) == (JOB, f"{LIGHT}-edge")
    tiles = pool.db.list_tile_pool(JOB, source="ok", lighting=LIGHT, zone="edge")
    assert len(tiles) == 2
    assert Path(item["source_path"]).read_bytes() in [Path(t["source_path"]).read_bytes() for t in tiles]
    assert add(pool, [sibling], include_same_series=True)[0] == 409
    assert len(pool.db.list_tile_pool(JOB)) == 2


@pytest.mark.parametrize("machine,lighting,zone", [
    (OTHER, LIGHT, "edge"), (AT20, "G0F00000", "edge"),
    (AT20, LIGHT, "inner"), (AT20, LIGHT, ""),
])
def test_rejects_entire_mixed_selection_if_one_item_does_not_match(pool, machine, lighting, zone):
    ids = [collect(pool, AT20), collect(pool, machine, lighting, zone)]
    assert add(pool, ids, include_same_series=True)[0] == 400
    assert pool.db.list_tile_pool(JOB) == []
    assert all(not r["added_to_job_id"] for r in pool.db.get_over_retrain_pool_items(ids))


@pytest.mark.parametrize("target,sources,expected", [
    ("GN116", ["GN116", AT10], ["GN116"]),
    ("GN1%_BGEat10", ["gn1%_bgeAT20", "GN1XABGEAT20"], ["gn1%_bgeAT20"]),
])
def test_series_uses_eight_literal_characters_or_exact_match(pool, target, sources, expected):
    ids = [collect(pool, machine) for machine in sources]
    status, data = list_pool(pool, machine_id=target, include_same_series="1")
    assert status == 200 and [r["machine_id"] for r in data["items"]] == expected
    checked = pool.db.get_over_retrain_pool_items(ids, target_machine_id=target, include_same_series=True)
    assert [r["machine_id"] for r in checked if r["matches_target_machine"]] == expected
