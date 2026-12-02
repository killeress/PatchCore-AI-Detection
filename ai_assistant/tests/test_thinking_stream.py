"""Multimodal tile diagnosis, non-thinking enforcement, and retired thinking stream route."""

import base64
import json
import logging
import struct
import zlib

import httpx
import pytest

from ai_assistant import gateway
from ai_assistant.app import app


URL = "/v1/records/17/explain"
USAGE = {"prompt_tokens": 1350, "completion_tokens": 140, "total_tokens": 1490,
         "completion_tokens_details": {"reasoning_tokens": 0}}


def _sample_png_b64():
    w = h = 64
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9))
           + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


def test_multimodal_request_disables_thinking_parses_fenced_json_and_caches_by_visuals(
    monkeypatch, station_client, caplog
):
    requests = []
    diagnosis = {
        "suspected_cause": "detected_low_score",
        "visual_summary": "Heatmap 熱區高度集中於中央偏右，位置對準 AOI 標記。",
        "diagnostic_summary": "切片熱區對位正確但分數低於門檻，疑似門檻偏高造成漏檢。",
        "focus_target": "影像樣本 1 切片 5（核對門檻與原圖暗點）",
        "evidence_keys": ["tile.1.score", "tile.1.score_threshold", "tile.1.aoi_peak_distance_px"],
        "next_checks": ["review_tiles"],
    }

    def model(request):
        body = json.loads(request.content)
        requests.append(body)
        # Verify fenced JSON responses from Qwen are also handled gracefully.
        content = "```json\n" + json.dumps(diagnosis, ensure_ascii=False) + "\n```"
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": USAGE,
        })

    monkeypatch.setenv("CAPI_ASSISTANT_LLM_MODEL", "Qwen-27B")
    monkeypatch.setattr(gateway.trace_logger, "propagate", True)
    evidence = {
        "record.final_result": "OK",
        "record.machine_judgment": "NG",
        "image.1.result_id": 10,
        "image.1.lighting": "R0F00000",
        "tile.1.image_index": 1,
        "tile.1.tile_id": 0,
        "tile.1.aoi_point_number": 1,
        "tile.1.is_aoi_coord": True,
        "tile.1.is_anomaly": False,
        "tile.1.score": 0.44,
        "tile.1.score_threshold": 0.5,
        "tile.1.score_ratio": 0.88,
        "tile.1.aoi_peak_distance_px": 4.2,
    }
    png_b64 = _sample_png_b64()
    payload = {
        "evidence": evidence,
        "images": [{"tile_key": "tile.1", "mime_type": "image/png", "data_b64": png_b64}],
    }
    with caplog.at_level(logging.INFO, logger=gateway.trace_logger.name), station_client() as client:
        app.state.gateway.client = gateway.AsyncOpenAI(
            base_url="http://127.0.0.1/v1", api_key="test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(model)),
        )
        first = client.post(URL, json=payload).json()
        cached = client.post(URL, json=payload).json()
        text_only = client.post(URL, json={"evidence": evidence}).json()

    assert len(requests) == 2
    assert requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert requests[1]["chat_template_kwargs"] == {"enable_thinking": False}
    user_parts = requests[0]["messages"][1]["content"]
    assert isinstance(user_parts, list)
    assert any(p.get("type") == "image_url" and p["image_url"]["url"].startswith("data:image/png;base64,") for p in user_parts)
    assert isinstance(requests[1]["messages"][1]["content"], str)

    assert first["suspected_cause_code"] == "detected_low_score"
    assert "分數偏低" in first["suspected_cause"]
    assert first["visual_summary"] == diagnosis["visual_summary"]
    assert first["visual_tiles"] == ["R0F00000 · AOI 點位 #1"]
    assert any("R0F00000 · AOI 點位 #1" in p.get("text", "") for p in user_parts if p.get("type") == "text")
    assert "優先核對：影像樣本 1 切片 5" in first["next_checks"][0]
    assert cached["metrics"]["status"] == "cached" and cached["visual_summary"] == first["visual_summary"]
    # Text-only request uses separate cache key and never keeps visual_summary.
    assert text_only["metrics"]["status"] == "ok" and text_only["visual_summary"] == "" and text_only["visual_tiles"] == []

    traces = [json.loads(r.message) for r in caplog.records if r.name == gateway.trace_logger.name]
    assert [(t["mode"], t["visual_count"], t["status"]) for t in traces] == [
        ("multimodal", 1, "ok"),
        ("multimodal", 1, "cached"),
        ("quick", 0, "ok"),
    ]
    assert png_b64[:20] not in str(traces)


def test_thinking_stream_endpoint_is_retired_with_410(station_client):
    with station_client() as client:
        response = client.post(URL + "/stream", json={"evidence": {"record.final_result": "NG"}})
        assert response.status_code == 410
        assert "思考模式已停用" in response.json()["detail"]


def test_invalid_visual_attachments_are_rejected_with_422(station_client):
    evidence = {"record.final_result": "NG", "tile.1.tile_id": 5}
    bad_payloads = [
        {"evidence": evidence, "images": [{"tile_key": "tile.1", "mime_type": "image/jpeg", "data_b64": base64.b64encode(b"fake").decode()}]},
        {"evidence": evidence, "images": [{"tile_key": "tile.2", "mime_type": "image/png", "data_b64": _sample_png_b64()}]},
        {"evidence": evidence, "images": [{"tile_key": "tile.1", "mime_type": "image/png", "data_b64": _sample_png_b64()}] * 2},
    ]
    with station_client() as client:
        for payload in bad_payloads:
            response = client.post(URL, json=payload)
            assert response.status_code == 422
            assert response.json()["metrics"]["status"] == "invalid_evidence"
