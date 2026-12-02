import asyncio
import json
import logging
import sqlite3

import httpx
import pytest
from pydantic import ValidationError

from ai_assistant import gateway
from ai_assistant.schemas import Selection, render_explanation


def selected(*keys):
    return Selection(evidence_keys=list(keys), next_checks=["review_log"])


def test_report_links_original_event_and_qualifies_related_measurement():
    facts = {
        "record.final_result": "NG", "log.original_result": "NG",
        "log.within_spec_status": "within_spec", "log.within_spec_scope": "front",
        "within_spec.source": "inference", "within_spec.max_size_mm": 0.38,
        "within_spec.threshold_mm": 0.2, "tile.1.is_dust": False,
        "tile.1.dust_iou": None, "tile.1.score": None,
    }
    report = render_explanation(facts, selected("tile.1.is_dust"), "trace")
    assert "這片判為 NG" in report.conclusion
    assert "正面一般缺陷的規格檢查通過" in report.conclusion
    assert "可能是事後重算" in report.conclusion and "0.38 毫米，超過上限 0.2 毫米" in report.conclusion
    assert "事後重算" in report.key_points[0]
    assert any("（within_spec.source）= inference" in line for line in report.evidence_chain)
    assert any("（tile.1.is_dust）= false" in line for line in report.evidence_chain)
    assert report.missing_data == ["這筆紀錄未保存區塊的異常分數。"]


def test_post_review_does_not_replace_original_verdict():
    facts = {"record.final_result": "NG", "within_spec.suggested": True, "within_spec.source": "review"}
    report = render_explanation(facts, selected("within_spec.suggested"), "trace")
    assert report.conclusion == "這片判為 NG。現有紀錄看不出當時判為 NG 的原因。"
    assert report.key_points == ["事後複檢顯示，建議按規格放行。"]
    assert any("（within_spec.source）= review" in line for line in report.evidence_chain)


def test_sample_citations_include_saved_image_and_tile_identifiers():
    facts = {
        "record.final_result": "NG", "tile.1.score": 0.48, "tile.1.tile_id": 17,
        "tile.1.image_index": 2, "image.2.result_id": 93, "image.2.max_score": 0.53,
    }
    report = render_explanation(facts, selected("tile.1.score", "image.2.max_score"), "trace")
    for key in ("tile.1.tile_id", "tile.1.image_index", "image.2.result_id"):
        assert sum(f"（{key}）" in line for line in report.evidence_chain) == 1


def test_summary_only_records_disclose_limits_and_include_a_saved_value():
    facts = {"record.final_result": "NG", "record.total_images": 7, "tile.1.score": None}
    report = render_explanation(facts, selected("record.final_result"), "trace")
    assert "現有紀錄看不出具體原因" in report.conclusion
    assert any("（record.total_images）= 7" in line for line in report.evidence_chain)


def test_near_limit_and_equal_limit_remain_distinguishable_on_screen():
    facts = {"record.final_result": "NG", "log.within_spec_status": "not_within_spec",
             "within_spec.max_size_mm": 0.30000001, "within_spec.threshold_mm": 0.3,
             "within_spec.max_tile_count": 0, "within_spec.tile_count_threshold": 0}
    report = render_explanation(facts, selected("within_spec.max_size_mm"), "trace")
    assert "0.30000001 毫米，超過上限 0.3 毫米" in report.conclusion
    assert report.key_points[-1].endswith("（上限 0 點，合格）")


def test_white_frame_bypass_precedes_later_review_and_incomplete_limits_are_not_compared():
    facts = {"record.final_result": "NG", "log.white_frame_bypassed_within_spec": True,
             "within_spec.source": "review", "within_spec.max_size_mm": 0.5,
             "within_spec.threshold_mm": None, "within_spec.max_tile_count": 2, "within_spec.tile_count_threshold": 1}
    report = render_explanation(facts, selected("within_spec.max_size_mm"), "trace")
    assert "白框判為 NG" in report.conclusion and "2 點" not in report.conclusion
    assert report.key_points == ["事後複檢顯示，同一區塊最多有 2 點（上限 1 點，超標）"]
    assert "0.5" not in report.conclusion


def test_multimodal_diagnosis_fields_and_no_hallucinated_visual_without_images():
    facts = {
        "record.final_result": "OK", "record.machine_judgment": "NG",
        "image.1.result_id": 11, "image.1.lighting": "G0F00000",
        "tile.1.tile_id": 0, "tile.1.aoi_point_number": 1, "tile.1.image_index": 1,
        "tile.1.is_aoi_coord": True, "tile.1.is_anomaly": False,
        "tile.1.score": 0.44, "tile.1.score_threshold": 0.5, "tile.1.score_ratio": 0.88,
        "tile.1.aoi_peak_distance_px": 5.0,
    }
    plan = Selection(
        evidence_keys=["tile.1.score", "tile.1.score_threshold", "tile.1.aoi_peak_distance_px"],
        next_checks=["review_tiles"],
        suspected_cause="detected_low_score",
        visual_summary="Heatmap 熱區集中且對準 AOI 座標，原圖可見微弱暗點。",
        diagnostic_summary="熱區位置吻合但分數低於門檻，初步偏向門檻偏高導致漏檢。",
        focus_target="G0F00000 · AOI 點位 #1（核對門檻與原圖暗點）",
    )
    text_only = render_explanation(facts, plan, "trace-1")
    assert text_only.suspected_cause_code == "detected_low_score"
    assert "分數偏低" in text_only.suspected_cause
    assert text_only.visual_summary == ""  # Never keep visual text when no image was sent
    assert text_only.visual_tiles == []
    assert "優先核對：G0F00000 · AOI 點位 #1" in text_only.next_checks[0]
    assert "G0F00000 · AOI 點位 #1" in text_only.conclusion
    assert "熱區峰值距 AOI 座標 5.0 px" in text_only.conclusion

    with_visual = render_explanation(
        facts, plan, "trace-2",
        images=[{"tile_key": "tile.1", "mime_type": "image/jpeg", "data_b64": "/9j/"}],
    )
    assert with_visual.visual_summary == "Heatmap 熱區集中且對準 AOI 座標，原圖可見微弱暗點。"
    assert with_visual.visual_tiles == ["G0F00000 · AOI 點位 #1"]


def test_saved_error_is_explained_without_internal_codes():
    report = render_explanation({"record.final_result": "ERR:NO_IMAGES_FOUND"}, selected("record.final_result"), "t")
    assert report.conclusion == "這片的檢測出錯（ERR）。找不到可檢查的影像。"
    assert report.key_points == [] and "ERR:NO_IMAGES_FOUND" in report.evidence_chain[0]


@pytest.mark.parametrize(("limit", "observation"), [
    (0.42, "高於判定標準 0.42"),
    (0.55, "低於判定標準 0.55"),
    (0.48, "等於判定標準 0.48"),
    (None, "未保存判定標準"),
])
def test_patchcore_sample_explains_only_stored_comparison(limit, observation):
    facts = {"record.final_result": "NG", "record.ng_images": 1, "image.1.result_id": 28,
             "tile.1.image_index": 1, "tile.1.tile_id": 7, "tile.1.detector": "patchcore",
             "tile.1.is_anomaly": True, "tile.1.score": 0.48, "tile.1.score_threshold": limit}
    report = render_explanation(facts, selected("record.ng_images"), "trace")
    assert "編號 7 的區塊" in report.conclusion and "異常分數 0.48" in report.conclusion
    assert observation in report.conclusion
    for key in ("tile.1.detector", "tile.1.is_anomaly", "tile.1.score", "tile.1.tile_id", "image.1.result_id"):
        assert any(f"（{key}）" in line for line in report.evidence_chain)
    assert any("（tile.1.score_threshold）" in line for line in report.evidence_chain) == (limit is not None)
    facts["tile.1.detector"] = "bright_spot"
    assert "異常分數" not in render_explanation(facts, selected("tile.1.score"), "trace").conclusion


def test_selected_dust_sample_is_reported_without_generalizing_to_other_tiles():
    facts = {"record.final_result": "NG", "tile.1.is_anomaly": True, "tile.1.detector": "patchcore",
             "tile.2.is_dust": True, "tile.2.tile_id": 13, "tile.2.image_index": 1, "image.1.result_id": 91}
    report = render_explanation(facts, selected("tile.2.is_dust"), "trace")
    assert "編號 13 的區塊被標為疑似灰塵或刮痕" in report.conclusion
    assert "被標為異常" not in report.conclusion
    assert any("（tile.2.is_dust）= true" in line for line in report.evidence_chain)
    assert any("（image.1.result_id）= 91" in line for line in report.evidence_chain)


@pytest.mark.parametrize("invalid", [
    {"evidence_keys": ["tile.1.score"], "next_checks": ["anomaly_at_9.9"]},
    {"evidence_keys": ["tile.1.score"], "next_checks": ["review_log"], "score": 9.9},
    {"evidence_keys": [9.9], "next_checks": ["review_log"]},
    {"evidence_keys": [], "next_checks": ["review_log"]},
])
def test_output_is_a_strict_selection(invalid):
    with pytest.raises(ValidationError):
        Selection.model_validate(invalid)


def test_endpoint_rejects_stale_missing_and_invented_citations(monkeypatch, station_client):
    monkeypatch.setenv("CAPI_ASSISTANT_DB_PATH", "test")
    facts = {"record.final_result": "NG", "tile.1.score": None}
    monkeypatch.setattr(gateway, "build_evidence", lambda *_: facts)
    plans = iter([selected("tile.1.score"), selected("score=9.9"), selected("record.final_result")])

    async def select(*args):
        return next(plans)

    monkeypatch.setattr(gateway.Gateway, "_select", select)
    with station_client() as client:
        for _ in range(2):
            failure = client.post("/records/1/explain")
            assert failure.status_code == 502
            assert set(failure.json()) == {"trace_id", "detail", "metrics"}
            assert failure.json()["metrics"]["status"] == "invalid_output"
            assert "9.9" not in failure.text
        assert client.post("/records/1/explain").status_code == 200


def test_cache_bound_freshness_expiration_and_metadata_only_traces(monkeypatch, caplog, station_client):
    facts = {"record.final_result": "NG", "record.ng_images": 1}
    monkeypatch.setattr(gateway, "build_evidence", lambda *_: dict(facts))
    monkeypatch.setattr(gateway, "CACHE_ENTRIES", 1)
    monkeypatch.setenv("CAPI_ASSISTANT_DB_PATH", "test")
    monkeypatch.setenv("CAPI_ASSISTANT_LLM_API_KEY", "SECRET_TEST_KEY")
    calls = []

    async def select(self, evidence, trace):
        calls.append(dict(evidence))
        trace["token_usage"] = {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
        return selected("record.ng_images")

    monkeypatch.setattr(gateway.Gateway, "_select", select)
    monkeypatch.setattr(gateway.trace_logger, "propagate", True)
    with caplog.at_level(logging.INFO, logger=gateway.trace_logger.name), station_client() as client:
        original = client.post("/records/1/explain").json()
        cached = client.post("/records/1/explain").json()
        assert len(calls) == 1 and original["trace_id"] != cached["trace_id"]
        assert original["evidence_chain"] == cached["evidence_chain"]
        assert original["metrics"]["token_usage"]["total_tokens"] == 28
        assert cached["metrics"]["status"] == "cached" and cached["metrics"]["token_usage"] is None
        facts["record.ng_images"] = 2
        updated = client.post("/records/1/explain").json()
        assert "有 2 張影像判為 NG" in updated["conclusion"] and len(calls) == 2
        client.post("/records/2/explain")
        client.post("/records/1/explain")
        assert len(calls) == 4
        monkeypatch.setattr(gateway, "CACHE_SECONDS", 0)
        client.post("/records/2/explain")
        client.post("/records/2/explain")
        assert len(calls) == 6
    traces = [json.loads(r.message) for r in caplog.records if r.name == gateway.trace_logger.name]
    assert [trace["status"] for trace in traces][:3] == ["ok", "cached", "ok"]
    assert traces[0]["token_usage"]["total_tokens"] == 28 and traces[1]["token_usage"] is None
    assert set(traces[0]) == {
        "trace_id", "record_id", "station", "mode", "visual_count", "status", "token_usage", "latency_ms",
    }
    assert traces[0]["mode"] == "quick" and traces[0]["visual_count"] == 0
    assert traces[0]["station"] == "127.0.0.1"
    assert all(trace["latency_ms"] >= 0 for trace in traces)
    assert "SECRET_TEST_KEY" not in str(traces) and "record.final_result" not in str(traces)


def test_two_in_flight_then_busy_and_deadline_releases_slots(monkeypatch):
    async def scenario():
        service = gateway.Gateway("test", "unused", "test-model", "test-key")
        both_in_flight = asyncio.Event()
        started = 0

        async def wait_forever(*args):
            nonlocal started
            started += 1
            if started == 2:
                both_in_flight.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(service, "_explain", wait_forever)
        monkeypatch.setattr(gateway, "DEADLINE_SECONDS", 0.1)
        first = asyncio.create_task(service.explain(1, "127.0.0.1", wait_forever))
        second = asyncio.create_task(service.explain(2, "127.0.0.1", wait_forever))
        await both_in_flight.wait()
        with pytest.raises(gateway.GatewayError) as busy:
            await service.explain(3, "127.0.0.1", wait_forever)
        assert busy.value.http_status == 429
        for result in await asyncio.gather(first, second, return_exceptions=True):
            assert result.http_status == 504 and result.trace_id
        assert service.active == 0

    asyncio.run(scenario())


def test_no_facts_and_storage_errors(monkeypatch, station_client):
    monkeypatch.setenv("CAPI_ASSISTANT_DB_PATH", "test")
    monkeypatch.setattr(gateway, "build_evidence", lambda *_: {"record.final_result": None})
    with station_client() as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.post("/records/0/explain").status_code == 422
        assert client.post(f"/records/{2**63}/explain").status_code == 422
        response = client.post("/records/1/explain")
        assert response.status_code == 200 and "未保存" in response.json()["conclusion"]
        assert response.json()["evidence_chain"] == []
        for exc, status in ((gateway.RecordNotFound(), 404), (sqlite3.OperationalError("secret"), 503)):
            def fail(*_):
                raise exc
            monkeypatch.setattr(gateway, "build_evidence", fail)
            response = client.post("/records/1/explain")
            assert response.status_code == status and "secret" not in response.text


def test_only_internal_destinations_and_no_public_endpoint_default(monkeypatch):
    async def scenario():
        loop = asyncio.get_running_loop()
        async def dns(host, port, **kwargs):
            return [(None, None, None, "", (ip, port)) for ip in dns_addresses]

        monkeypatch.setattr(loop, "getaddrinfo", dns)
        request = httpx.Request("POST", "https://model.factory.test/v1/chat/completions")
        dns_addresses = ["10.0.0.20", "8.8.8.8"]
        with pytest.raises(gateway.GatewayError):
            await gateway._connect_to_intranet(request)
        dns_addresses = ["10.0.0.20"]
        await gateway._connect_to_intranet(request)
        assert request.url.host == "10.0.0.20"
        assert request.extensions["sni_hostname"] == request.headers["Host"] == "model.factory.test"

    asyncio.run(scenario())
    for invalid in ("", "file:///db", "https://key@localhost/v1"):
        with pytest.raises(gateway.GatewayError):
            gateway._model_base_url(invalid)
