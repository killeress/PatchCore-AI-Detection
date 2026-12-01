import asyncio
import json
import logging

import httpx
import pytest

from ai_assistant import gateway
from ai_assistant.app import app


URL = "/v1/records/17/explain"
SUBMISSION = {"evidence": {"record.final_result": "NG", "record.total_images": 3}}
SELECTION = {"evidence_keys": ["record.total_images"], "next_checks": ["review_log"]}
USAGE = {"prompt_tokens": 1301, "completion_tokens": 3243, "total_tokens": 4544,
         "completion_tokens_details": {"reasoning_tokens": 3147}}


def model_stream(field, answer, finish, usage):
    events = [
        {"choices": [{"index": 0, "delta": {field: "思考 <第一段>\n"}}]},
        {"choices": [{"index": 0, "delta": {field: "第二段"}}]},
        {"choices": [{"index": 0, "delta": {"content": answer[:5]}}]},
        {"choices": [{"index": 0, "delta": {"content": answer[5:]}, "finish_reason": finish}]},
        {"choices": [], "usage": usage},
    ]
    wire = "".join("data: " + json.dumps(event) + "\n\n" for event in events) + "data: [DONE]\n\n"
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=wire.encode())


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_fast_cache_and_fresh_streams_with_trailing_usage(field, monkeypatch, station_client, caplog):
    requests = []

    def model(request):
        body = json.loads(request.content)
        requests.append(body)
        if body.get("stream"):
            return model_stream(field, json.dumps(SELECTION), "stop", USAGE)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(SELECTION)}, "finish_reason": "stop"}], "usage": USAGE,
        })

    monkeypatch.setenv("CAPI_ASSISTANT_LLM_MODEL", "Qwen-27B")
    monkeypatch.setattr(gateway.trace_logger, "propagate", True)
    panel = {"evidence": {**SUBMISSION["evidence"], "log.within_spec_status": "not_within_spec",
        "within_spec.status": "not_within_spec", "within_spec.source": "inference",
        "within_spec.max_tile_count": 2, "within_spec.tile_count_threshold": 1,
        "within_spec.max_size_mm": 0.2783, "within_spec.threshold_mm": 0.3,
        "tile.2.tile_id": 12, "tile.2.detector": "patchcore", "tile.2.is_anomaly": True,
        "tile.2.score": 0.8842411041259766, "tile.2.score_threshold": 0.35, "tile.2.is_bomb": True}}
    with caplog.at_level(logging.INFO, logger=gateway.trace_logger.name), station_client() as client:
        app.state.gateway.client = gateway.AsyncOpenAI(base_url="http://127.0.0.1/v1", api_key="test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(model)))
        quick = client.post(URL, json=panel).json()
        assert quick["metrics"]["status"] == "ok"
        assert "同一區塊最多有 2 點，超過上限 1 點" in quick["conclusion"]
        assert "0.2783" not in quick["conclusion"] and "異常分數" not in quick["conclusion"]
        for _ in range(2):
            response = client.post(URL + "/stream", json=panel)
            assert response.headers["Content-Type"].startswith("application/x-ndjson")
            events = [json.loads(line) for line in response.iter_lines()]
            assert [event["type"] for event in events] == ["start", "reasoning", "reasoning", "result"]
            assert "".join(e["text"] for e in events[1:3]) == "思考 <第一段>\n第二段"
            result = events[-1]["data"]
            assert result["trace_id"] != quick["trace_id"]
            assert result["conclusion"].startswith("這片判為 NG。")
            assert "編號 12 的區塊" in result["conclusion"] and "模擬缺陷" in result["conclusion"]
            assert "異常分數約 0.8842，高於判定標準 0.35" in result["conclusion"]
            assert "0.2783 毫米，在 0.3 毫米的上限內" in result["conclusion"]
            assert "同一區塊最多有 2 點，超過上限 1 點" in result["conclusion"]
            assert result["key_points"] == quick["key_points"] == [
                "同一區塊最多有 2 點（上限 1 點，超標）", "最大缺陷尺寸 0.2783 毫米（上限 0.3 毫米，合格）"]
            assert result["metrics"]["token_usage"] == {
                "prompt_tokens": 1301, "completion_tokens": 3243, "total_tokens": 4544, "reasoning_tokens": 3147,
            }
        cached = client.post(URL, json=panel).json()
        assert cached["metrics"]["status"] == "cached" and cached["conclusion"] == quick["conclusion"]
    assert len(requests) == 3
    assert requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert requests[0]["messages"][0]["content"] != requests[1]["messages"][0]["content"]
    assert all(r["max_tokens"] == 4096 and r["stream_options"]["include_usage"]
               and r["chat_template_kwargs"] == {"enable_thinking": True} for r in requests[1:])
    traces = [json.loads(r.message) for r in caplog.records if r.name == gateway.trace_logger.name]
    assert [t["mode"] for t in traces] == ["quick", "thinking", "thinking", "quick"]
    assert "第一段" not in str(traces) and "第二段" not in str(traces)


@pytest.mark.parametrize(("plan", "finish", "usage", "terminal"), [
    (SELECTION, "stop", None, "result"),
    (SELECTION, "length", USAGE, "error"),
    ({"evidence_keys": ["tile.1.score"], "next_checks": ["review_log"]}, "stop", USAGE, "error"),
])
def test_thinking_stream_requires_complete_supported_evidence(plan, finish, usage, terminal,
                                                             monkeypatch, station_client):
    monkeypatch.setenv("CAPI_ASSISTANT_LLM_MODEL", "Qwen-27B")
    with station_client() as client:
        transport = httpx.MockTransport(lambda _: model_stream("reasoning", json.dumps(plan), finish, usage))
        app.state.gateway.client = gateway.AsyncOpenAI(base_url="http://127.0.0.1/v1", api_key="test",
                                                      http_client=httpx.AsyncClient(transport=transport))
        response = client.post(URL + "/stream", json=SUBMISSION)
        event = json.loads(response.text.splitlines()[-1])
        assert event["type"] == terminal and event["data"]["trace_id"]
        if terminal == "error":
            assert event["status"] == 502 and "conclusion" not in event["data"]
            assert event["data"]["metrics"]["token_usage"]["reasoning_tokens"] == 3147
        else:
            assert event["data"]["metrics"]["token_usage"] is None


def test_stream_admission_timeout_and_release(monkeypatch, station_client):
    async def stall(self, evidence, trace, send):
        await send("已開始")
        await asyncio.Event().wait()

    monkeypatch.setenv("CAPI_ASSISTANT_LLM_MODEL", "Qwen-27B")
    monkeypatch.setattr(gateway.Gateway, "_select_thinking", stall)
    monkeypatch.setattr(gateway, "THINKING_DEADLINE_SECONDS", .15)
    with station_client() as client:
        service = app.state.gateway
        service.active = gateway.MAX_CONCURRENT
        assert client.post(URL + "/stream", json=SUBMISSION).status_code == 429
        service.active = 0
        response = client.post(URL + "/stream", json=SUBMISSION)
        events = [json.loads(line) for line in response.iter_lines()]
        assert [event["type"] for event in events] == ["start", "reasoning", "error"]
        assert events[-1]["status"] == 504 and events[-1]["data"]["metrics"]["status"] == "timeout"
        assert service.active == 0


@pytest.mark.parametrize("model_status", [200, 400, 422])
def test_site_model_alias_can_stream_or_report_an_unsupported_request(model_status, monkeypatch, station_client):
    def model(request):
        payload = json.loads(request.content)
        assert payload["model"] == "site-alias" and payload["chat_template_kwargs"]["enable_thinking"]
        if model_status == 200:
            return model_stream("reasoning", json.dumps(SELECTION), "stop", None)
        return httpx.Response(model_status, json={"error": {"message": "Private provider message"}})

    monkeypatch.setenv("CAPI_ASSISTANT_LLM_MODEL", "site-alias")
    with station_client() as client:
        app.state.gateway.client = gateway.AsyncOpenAI(base_url="http://127.0.0.1/v1", api_key="test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(model)))
        response = client.post(URL + "/stream", json=SUBMISSION)
        last = json.loads(response.text.splitlines()[-1])
        if model_status == 200:
            assert last["type"] == "result"
        else:
            assert last["type"] == "error" and last["status"] == 422
            assert last["data"]["metrics"]["status"] == "thinking_rejected"
            assert "Private" not in response.text


def test_disconnect_while_thinking_releases_model_slot(monkeypatch):
    async def exercise():
        disconnected = asyncio.Event()
        stopped = asyncio.Event()

        async def select(self, evidence, trace, emit):
            try:
                await emit("已開始")
                await asyncio.Event().wait()
            finally:
                stopped.set()

        body = json.dumps(SUBMISSION).encode()
        submitted = False

        async def receive():
            nonlocal submitted
            if not submitted:
                submitted = True
                return {"type": "http.request", "body": body}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if b'"type":"reasoning"' in message.get("body", b""):
                disconnected.set()

        monkeypatch.setattr(gateway.Gateway, "_select_thinking", select)
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                 "method": "POST", "scheme": "http", "path": URL + "/stream", "query_string": b"",
                 "client": ("127.0.0.1", 50000), "headers": [(b"content-type", b"application/json")]}
        async with app.router.lifespan_context(app):
            await asyncio.wait_for(app(scope, receive, send), timeout=3)
            await asyncio.wait_for(stopped.wait(), timeout=3)
            assert app.state.gateway.active == 0

    asyncio.run(exercise())
