import asyncio
import json
import logging

import httpx
import pytest

from ai_assistant import gateway
from ai_assistant.app import MAX_EVIDENCE_BYTES, MAX_REQUEST_BYTES, app
from ai_assistant.schemas import Selection


URL = "/v1/records/42/explain"
FORGED_HEADERS = {"X-Forwarded-For": "127.0.0.1", "X-Station-ID": "untrusted identity"}


@pytest.fixture(autouse=True)
def forbid_database_access(monkeypatch):
    def unavailable(*args):
        pytest.fail("The central evidence endpoint must never open SQLite")
    monkeypatch.setattr(gateway, "build_evidence", unavailable)


def test_station_scope_and_evidence_digest(monkeypatch, caplog):
    monkeypatch.delenv("CAPI_ASSISTANT_DB_PATH", raising=False)
    monkeypatch.setattr(gateway.trace_logger, "propagate", True)
    model_calls = []

    async def select(self, evidence, trace):
        model_calls.append((trace["station"], dict(evidence)))
        return Selection(evidence_keys=["record.ng_images"], next_checks=["review_images"])
    monkeypatch.setattr(gateway.Gateway, "_select", select)

    async def run():
        async with app.router.lifespan_context(app):
            for station, count, expected_calls in (
                ("192.168.0.11", 1, 1), ("192.168.0.12", 1, 2),
                ("192.168.0.11", 1, 2), ("192.168.0.12", 2, 3),
            ):
                transport = httpx.ASGITransport(app, client=(station, 5678))
                async with httpx.AsyncClient(transport=transport, base_url="http://central") as client:
                    facts = {"record.final_result": "NG", "record.ng_images": count}
                    response = await client.post(URL, json={"evidence": facts}, headers=FORGED_HEADERS)
                assert response.status_code == 200 and len(model_calls) == expected_calls
                assert f"有 {count} 張影像判為 NG" in response.json()["conclusion"]
    with caplog.at_level(logging.INFO, logger=gateway.trace_logger.name):
        asyncio.run(run())
    traces = [json.loads(record.message) for record in caplog.records if record.name == gateway.trace_logger.name]
    assert [t["station"] for t in traces] == ["192.168.0.11", "192.168.0.12"] * 2
    assert [t["status"] for t in traces] == ["ok", "ok", "cached", "ok"]
    assert len({t["trace_id"] for t in traces}) == 4
    assert "record.ng_images" not in str(traces)


@pytest.mark.parametrize("body", [
    b"", b"{}", b'{"evidence":null}', b'{"evidence":{}}',
    b'{"evidence":{"record.full_log":"CONFIDENTIAL"}}',
    b'{"evidence":{"record.final_result":"CONFIDENTIAL"}}',
    b'{"evidence":{"record.total_images":"2"}}',
    b'{"evidence":{"record.total_images":true}}',
    b'{"evidence":{"tile.1.score":NaN}}',
    b'{"evidence":{"record.total_images":{"nested":"CONFIDENTIAL"}}}',
    b'{"evidence":{"record.final_result":"NG"},"db_path":"CONFIDENTIAL"}',
])
def test_malformed_evidence_never_falls_back_to_central_database(body, monkeypatch, station_client):
    # Even with a configured central database and matching local ID, use only the submitted block.
    monkeypatch.setenv("CAPI_ASSISTANT_DB_PATH", "must-never-open")
    with station_client("10.2.3.4") as client:
        invalid = client.post(URL, content=body, headers={"Content-Type": "application/json"})
    assert invalid.status_code == 422 and invalid.json()["trace_id"]
    assert "CONFIDENTIAL" not in invalid.text and set(invalid.json()) == {"detail", "trace_id", "metrics"}
    assert invalid.json()["metrics"]["status"] == "invalid_evidence"


def test_station_submission_requires_json_media_type(station_client):
    body = b'{"evidence":{"record.final_result":null}}'
    with station_client("10.2.3.4") as client:
        for media_type in ("", "text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
            headers = {"Content-Type": media_type} if media_type else {}
            response = client.post(URL, content=body, headers=headers)
            assert response.status_code == 415 and response.json()["trace_id"]
        response = client.post(URL, content=body, headers={"Content-Type": "Application/JSON; charset=UTF-8"})
        assert response.status_code == 200
        documented = client.get("/openapi.json").json()["paths"]["/v1/records/{record_id}/explain"]["post"]
        assert "415" in documented["responses"]


def test_central_body_size_hard_limit_with_and_without_content_length():
    async def run():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app, client=("10.2.3.4", 5678))
            async with httpx.AsyncClient(transport=transport, base_url="http://central",
                                         headers={"Content-Type": "application/json"}) as client:
                packet = b'{"evidence":{"record.final_result":null}}'.ljust(MAX_EVIDENCE_BYTES)
                assert (await client.post(URL, content=packet)).status_code == 200

                async def chunks():
                    yield packet
                    yield b" "

                too_large = await client.post(URL, content=chunks())
                assert too_large.status_code == 413 and too_large.json()["trace_id"]
                assert (await client.post(URL, content=chunks(), headers={"Content-Length": "5"})).status_code == 413
                assert (await client.post(URL, content=b"{}", headers={
                    "Content-Length": str(MAX_REQUEST_BYTES + 1),
                })).status_code == 413
                assert (await client.post(URL, content=b"{}", headers={"Content-Length": "-1"})).status_code == 400
    asyncio.run(run())


@pytest.mark.parametrize("peer,central_status", [
    ("172.16.1.1", 200), ("fd01::2", 200), ("8.8.8.8", 403), ("testclient", 403),
])
def test_legacy_database_is_loopback_only_and_central_is_intranet_only(peer, central_status, station_client):
    with station_client(peer) as client:
        legacy = client.post("/records/42/explain", headers=FORGED_HEADERS)
        assert legacy.status_code == 403 and legacy.json()["trace_id"]
        response = client.post(URL, json={"evidence": {"record.final_result": None}}, headers=FORGED_HEADERS)
        assert response.status_code == central_status
