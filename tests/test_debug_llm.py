import json
import sqlite3
import threading
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import capi_local_llm
from capi_web import CAPIWebHandler


@contextmanager
def running_server(handler, address=("127.0.0.1", 0)):
    with ThreadingHTTPServer(address, handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def station(monkeypatch):
    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.server.calls.append((self.path, self.headers["Content-Type"], json.loads(body)))
            status, content = self.server.answer
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(content)

    class Web(CAPIWebHandler):
        jinja_env = None

    Web.init_jinja()
    with running_server(Model) as model, running_server(Web) as web:
        model.calls = []
        monkeypatch.setattr(capi_local_llm, "CHAT_COMPLETIONS_URL",
                            f"http://127.0.0.1:{model.server_port}/v1/chat/completions")
        with closing(HTTPConnection("127.0.0.1", web.server_port, timeout=5)) as client:
            yield model, client


def test_debug_page_has_no_llm_entry_or_page(station):
    model, client = station
    client.request("GET", "/debug")
    response = client.getresponse()
    page = response.read().decode()
    assert response.status == 200
    assert "/debug/llm" not in page
    assert "本地 LLM 連線測試" not in page

    client.request("GET", "/debug/llm")
    response = client.getresponse()
    response.read()
    assert response.status == 404
    assert model.calls == []


def test_probe_posts_exact_greeting(station):
    model, client = station
    model.answer = (200, json.dumps({"choices": [{"message": {"content": "你好！"}}]}).encode())
    client.request("POST", "/api/debug/llm/probe")
    response = client.getresponse()
    result = json.load(response)
    assert response.status == result["http_status"] == 200
    assert result["reply"] == "你好！" and result["elapsed_ms"] >= 0
    assert model.calls == [("/v1/chat/completions", "application/json", {
        "model": "Qwen-27B", "messages": [{"role": "user", "content": "你好"}], "max_tokens": 1024,
    })]


@pytest.mark.parametrize(("status", "body", "message"), [
    (404, b'{"error":{"message":"unknown model"}}', "unknown model"),
    (503, b"Service Unavailable", "Service Unavailable"),
    (200, b"<html>login</html>", "JSON"),
    (200, b'{"choices":[{"message":{"content":""}}]}', "message.content"),
])
def test_http_response_without_a_completion_is_reported(station, status, body, message):
    model, client = station
    model.answer = (status, body)
    client.request("POST", "/api/debug/llm/probe")
    response = client.getresponse()
    result = json.load(response)
    assert response.status == 502
    assert result["http_status"] == status
    assert message in result["error"] and "reply" not in result


@pytest.mark.parametrize(("failure", "status"), [(TimeoutError, 504), (ConnectionRefusedError, 502)])
def test_connection_failure_has_no_upstream_status(monkeypatch, failure, status):
    def fail_connect(self):
        raise failure("simulated")

    monkeypatch.setattr(HTTPConnection, "connect", fail_connect)
    result, web_status = capi_local_llm.probe_local_llm()
    assert web_status == status and result["http_status"] is None
    assert "建立連線" in result["error"] and "reply" not in result


class ExplanationCenter(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, self.headers["Content-Type"], body))
        status, content = self.server.answer
        self.send_response(status)
        self.end_headers()
        self.wfile.write(content)


def station_with_record(db_file, judgment):
    from capi_database import CAPIDatabase

    class Station(CAPIWebHandler):
        db = CAPIDatabase(str(db_file))
        heatmap_base_dir = str(db_file.parent)
        jinja_env = None

    Station.init_jinja()
    record_id = Station.db.save_inference_record(
        glass_id="PRIVATE-ID", model_id="PRIVATE-MODEL", machine_no="test", resolution=(10, 10),
        machine_judgment="NG", ai_judgment=judgment, image_dir="PRIVATE-PATH", total_images=0,
        ng_images=0, ng_details="", request_time="", response_time="", processing_seconds=0,
    )
    assert record_id == 1
    return Station


def test_both_record_pages_explain_on_demand_and_recover_from_sidecar_errors(monkeypatch, tmp_path):
    from ai_assistant.evidence_builder import build_evidence

    Station = station_with_record(tmp_path / "records.db", "OK")
    record_id = 1
    answer = dict(trace_id="trace-id", conclusion="判定 OK", evidence_chain=["ai_judgment = OK"],
                  key_points=["共檢查 2 張影像。"], next_checks=[], missing_data=["規格內判定未保存"])
    with running_server(ExplanationCenter) as sidecar, running_server(Station) as station:
        monkeypatch.setenv("CAPI_AI_ASSISTANT_URL", f"http://127.0.0.1:{sidecar.server_port}")
        sidecar.calls = []
        with closing(HTTPConnection("127.0.0.1", station.server_port, timeout=5)) as client:
            url = f"/api/record/{record_id}/explain"
            for prefix in ("/record", "/v3/record"):
                client.request("GET", f"{prefix}/{record_id}")
                response = client.getresponse()
                page = response.read().decode()
                assert response.status == 200 and f'data-url="{url}"' in page
                assert "開始解讀" in page and 'id="explain-thinking"' in page and 'id="inference-log"' not in page
            assert not sidecar.calls
            client.request("POST", "/api/record/x/explain")
            response = client.getresponse()
            assert response.status == 400 and "error" in json.load(response)
            assert not sidecar.calls
            client.request("POST", "/api/record/2/explain")
            response = client.getresponse()
            assert response.status == 404 and "本站" in json.load(response)["error"]
            assert not sidecar.calls

            failures = [
                (403, b"{}", 403),
                (429, b'{"trace_id":"busy","detail":"internal detail"}', 429),
                (404, b"{}", 404),
                (200, b"<html>unexpected</html>", 502),
                (200, b'{"trace_id":"trace-id","conclusion":"OK","missing_data":{}}', 502),
                (200, json.dumps({**answer, "key_points": [True]}).encode(), 502),
                (200, b" " * (capi_local_llm.MAX_RESPONSE_BYTES + 1), 502),
            ]
            for upstream_status, raw, expected in failures:
                sidecar.answer = upstream_status, raw
                client.request("POST", url)
                response = client.getresponse()
                data = json.load(response)
                assert response.status == expected and "error" in data and "conclusion" not in data
                if expected == 429:
                    assert data["trace_id"] == "busy" and "internal detail" not in data["error"]
            sidecar.answer = 200, json.dumps({**answer, "internal": True}).encode()
            client.request("POST", url, body=b'{"evidence":{"record.final_result":"SPOOF"},"url":"https://invalid.example"}')
            response = client.getresponse()
            assert response.status == 200 and json.load(response) == answer
            payload = {"evidence": build_evidence(Station.db.db_path, record_id)}
            assert "PRIVATE" not in json.dumps(payload)
            expected_call = (f"/v1/records/{record_id}/explain", "application/json", payload)
            assert sidecar.calls == [expected_call] * (len(failures) + 1)
            assert Station.db.get_ai_explanation_usage() == {"total": len(sidecar.calls), "cached": 0, "failed": len(failures)}
            rows = Station.db.list_ai_explanation_calls(record_id, None, 10)
            saved = Station.db.get_ai_explanation_call(rows[0]["id"])
            assert json.loads(saved["request_json"]) == expected_call[2]
            assert json.loads(saved["response_json"]) == answer
            busy = Station.db.get_ai_explanation_call(rows[-2]["id"])
            assert busy["http_status"] == 429 and json.loads(busy["response_json"])["trace_id"] == "busy"


def test_center_follows_saved_ip_and_receives_each_stations_own_record(monkeypatch, tmp_path):
    station_a = station_with_record(tmp_path / "a.db", "OK")
    station_b = station_with_record(tmp_path / "b.db", "NG")
    response_body = dict(trace_id="trace-id", conclusion="解讀", evidence_chain=[], next_checks=[], missing_data=[])

    def save_center(station, ip):
        assert station.db.update_config_param("central_account_location", {"facility": "MOD1", "ip": ip})

    def click(server):
        with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as client:
            client.request("POST", "/api/record/1/explain")
            response = client.getresponse()
            assert response.status == 200 and json.load(response) == response_body

    monkeypatch.delenv("CAPI_AI_ASSISTANT_URL", raising=False)
    monkeypatch.setattr("capi_web.CENTRAL_ACCOUNT_DEFAULT_IPS", dict.fromkeys(("MOD1", "MOD2", "CARUX"), "127.0.0.9"))
    assert capi_local_llm.EXPLAIN_PORT == 8765
    with running_server(ExplanationCenter) as first, running_server(ExplanationCenter, ("127.0.0.2", first.server_port)) as second:
        first.calls, second.calls = [], []
        first.answer = second.answer = (200, json.dumps(response_body).encode())
        monkeypatch.setattr(capi_local_llm, "EXPLAIN_PORT", first.server_port)
        save_center(station_a, "127.0.0.1")
        save_center(station_b, "127.0.0.2")
        with running_server(station_a) as a, running_server(station_b) as b:
            click(a)
            save_center(station_a, "127.0.0.2")
            click(a)
            click(b)
    assert [call[2]["evidence"]["record.final_result"] for call in first.calls] == ["OK"]
    assert [call[2]["evidence"]["record.final_result"] for call in second.calls] == ["OK", "NG"]
    assert station_a.db.get_ai_explanation_usage()["total"] == 2
    assert station_b.db.get_ai_explanation_usage()["total"] == 1


@pytest.mark.parametrize("terminal", ["result", "error", "disconnect"])
def test_station_forwards_thought_before_sidecar_finishes(monkeypatch, tmp_path, terminal):
    station = station_with_record(tmp_path / "stream.db", "OK")
    release = threading.Event()
    metrics = {"latency_ms": 1500, "status": "ok", "token_usage": {
        "prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42, "reasoning_tokens": 5}}
    answer = {"trace_id": "live-17", "conclusion": "已驗證", "evidence_chain": [], "next_checks": [],
              "key_points": ["共檢查 2 張影像。"], "missing_data": [], "metrics": metrics}

    class StreamingCenter(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.submission = (self.path, body["evidence"]["record.final_result"])
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()

            def send(event):
                self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()

            send({"type": "start"})
            send({"type": "reasoning", "text": "即時文字\n<b>原文</b>"})
            if not release.wait(5) or terminal == "disconnect":
                return
            if terminal == "error":
                send({"type": "error", "status": 504, "data": {"detail": "internal", "trace_id": "live-17"}})
            else:
                send({"type": "result", "data": {**answer, "private": True}})

    with running_server(StreamingCenter) as sidecar, running_server(station) as site:
        monkeypatch.setenv("CAPI_AI_ASSISTANT_URL", f"http://127.0.0.1:{sidecar.server_port}")
        with closing(HTTPConnection("127.0.0.1", site.server_port, timeout=4)) as browser:
            browser.request("POST", "/api/record/1/explain/stream", headers={"X-CAPI-Feedback": "1"})
            response = browser.getresponse()
            assert response.status == 200 and response.headers.get_content_type() == "application/x-ndjson"
            try:
                assert json.loads(response.readline()) == {"type": "start"}
                assert json.loads(response.readline()) == {"type": "reasoning", "text": "即時文字\n<b>原文</b>"}
                pending = station.db.get_ai_explanation_call(1)
                assert pending["mode"] == "thinking" and pending["http_status"] is None
            finally:
                release.set()
            last = json.loads(response.read())
            assert sidecar.submission == ("/v1/records/1/explain/stream", "OK")
            call = station.db.get_ai_explanation_call(1)
            if terminal == "result":
                feedback = last["data"].pop("feedback")
                assert feedback["call_id"] == 1
                browser.request("POST", "/api/ai-usage/feedback", json.dumps({**feedback, "rating": "helpful"}),
                                headers={"Content-Type": "application/json"})
                assert json.load(browser.getresponse()) == {"ok": True}
            else:
                assert "feedback" not in last["data"]
            assert json.loads(call["response_json"]) == last["data"]
            assert "即時文字" not in call["response_json"]
            assert station.db.get_ai_explanation_usage()["total"] == 1
            if terminal == "result":
                assert last == {"type": "result", "data": answer}
            else:
                assert last["type"] == "error" and "internal" not in str(last)
                if terminal == "error":
                    assert last["data"]["trace_id"] == "live-17"


def test_usage_summary_and_authenticated_snapshots_survive_restart(monkeypatch, tmp_path):
    from capi_database import CAPIDatabase
    from urllib.parse import unquote

    Station = station_with_record(tmp_path / "history.db", "OK")
    monkeypatch.setattr("capi_web._get_host_identity", lambda: "CAPI-03")
    answer = {"trace_id": "cached-1", "conclusion": "<script>測試</script>", "next_checks": [],
              "evidence_chain": [], "missing_data": [], "metrics": {"status": "cached", "latency_ms": 3}}
    with running_server(ExplanationCenter) as sidecar, running_server(Station) as site:
        monkeypatch.setenv("CAPI_AI_ASSISTANT_URL", f"http://127.0.0.1:{sidecar.server_port}")
        sidecar.calls = []
        sidecar.answer = (200, json.dumps(answer).encode())
        with closing(HTTPConnection("127.0.0.1", site.server_port, timeout=5)) as client:
            client.request("POST", "/api/record/1/explain")
            result = json.load(client.getresponse())
            assert result["conclusion"] == answer["conclusion"]

            # History must remain usable even if the original inference has been cleaned up.
            with closing(sqlite3.connect(Station.db.db_path)) as conn, conn:
                conn.execute("DELETE FROM inference_records WHERE id = 1")
            Station.db = CAPIDatabase(Station.db.db_path)
            client.request("GET", "/api/ai-usage/summary")
            response = client.getresponse()
            assert response.status == 401 and "total" not in json.load(response)
            assert response.getheader("Access-Control-Allow-Origin") is None

            detail_url = "/ai-usage?record_id=1&call_id=1"
            client.request("GET", detail_url)
            response = client.getresponse()
            assert response.status in (302, 303)
            assert unquote(response.getheader("Location")) == "/settings/login?next=" + detail_url
            response.read()
            monkeypatch.setattr(Station, "_current_settings_user", lambda self: {"username": "operator"})
            for path in ("/ai-usage", detail_url, "/api/ai-usage/summary"):
                client.request("GET", path)
                response = client.getresponse()
                content = response.read()
                assert response.status == 403 and b"cached-1" not in content
            monkeypatch.setattr(Station, "_current_settings_user", lambda self: {"username": "lead", "can_manage_accounts": True})
            client.request("GET", "/api/ai-usage/summary")
            response = client.getresponse()
            assert response.getheader("Access-Control-Allow-Origin") is None
            assert json.load(response) == {"hostname": "CAPI-03", "total": 1, "cached": 1, "failed": 0,
                                           "feedback_total": 0, "feedback_needs_improvement": 0}
            client.request("GET", detail_url)
            response = client.getresponse()
            page = response.read().decode()
            assert response.status == 200 and response.getheader("Cache-Control") == "no-store"
            assert response.getheader("Access-Control-Allow-Origin") is None
            assert "record.final_result" in page and "cached-1" in page and "CAPI-03" in page
            assert "&lt;script&gt;測試&lt;/script&gt;" in page and answer["conclusion"] not in page
            assert "PRIVATE-ID" not in page and len(sidecar.calls) == 1

            for _ in range(26):
                Station.db.start_ai_explanation_call("CAPI-03", 2, "quick", '{"evidence":{}}')
            client.request("GET", "/ai-usage?record_id=2")
            page = client.getresponse().read().decode()
            assert "record_id=2&amp;before=3" in page and "查看呼叫 #2</a>" not in page
            client.request("GET", "/ai-usage?record_id=2&before=3")
            page = client.getresponse().read().decode()
            assert "查看呼叫 #2</a>" in page and "查看呼叫 #1</a>" not in page
            for path, expected in (("/ai-usage?call_id=1&record_id=2", 404),
                                   ("/ai-usage?before=9223372036854775808", 400)):
                client.request("GET", path)
                response = client.getresponse()
                response.read()
                assert response.status == expected


def test_operator_feedback_stays_with_its_call_and_admin_reviews_the_displayed_version(monkeypatch, tmp_path):
    from urllib.parse import urlencode

    station = station_with_record(tmp_path / "feedback.db", "OK")
    with running_server(ExplanationCenter) as sidecar, running_server(station) as site:
        monkeypatch.setenv("CAPI_AI_ASSISTANT_URL", f"http://127.0.0.1:{sidecar.server_port}")
        sidecar.calls = []
        sidecar.answer = 200, json.dumps(dict(trace_id="cached", conclusion="判定 OK", evidence_chain=[],
                                              next_checks=[], missing_data=[])).encode()
        with closing(HTTPConnection("127.0.0.1", site.server_port, timeout=5)) as client:
            def call():
                client.request("POST", "/api/record/1/explain", headers={"X-CAPI-Feedback": "1"})
                result = json.load(client.getresponse())
                return result["feedback"]

            def rate(ticket, rating, **extra):
                client.request("POST", "/api/ai-usage/feedback", json.dumps({**ticket, "rating": rating, **extra}),
                               headers={"Content-Type": "application/json"})
                response = client.getresponse()
                response.read()
                return response.status

            def review(version, site_context="same-origin"):
                client.request("POST", "/ai-usage/review?record_id=1&rating=needs_improvement",
                               urlencode({"call_id": first["call_id"], "feedback_at": version}),
                               headers={"Content-Type": "application/x-www-form-urlencoded", "Sec-Fetch-Site": site_context})
                response = client.getresponse()
                response.read()
                return response

            first, second = call(), call()
            assert first["token"] != second["token"] and first["call_id"] != second["call_id"]
            assert rate({**first, "call_id": second["call_id"]}, "helpful") == 403
            assert rate(first, "needs_improvement", comment="測" * 501) == 400
            assert rate(first, "needs_improvement", reasons=["unknown"]) == 400
            assert rate(first, "helpful") == 200
            previous = station.db.get_ai_explanation_call(first["call_id"])["feedback_at"]
            assert rate(first, "needs_improvement", reasons=["numeric_spec"], comment="規格 < 3") == 200
            assert rate(second, "helpful") == 200

            monkeypatch.setattr(station, "_current_settings_user", lambda self: {"username": "operator"})
            assert review(previous).status == 403
            monkeypatch.setattr(station, "_current_settings_user", lambda self: {"username": "lead", "can_manage_accounts": True})
            assert review(previous).status == 409
            client.request("GET", "/ai-usage?record_id=1&rating=needs_improvement")
            page = client.getresponse().read().decode()
            assert "查看呼叫 #1</a>" in page and "查看呼叫 #2</a>" not in page
            client.request("GET", "/ai-usage?call_id=1")
            page = client.getresponse().read().decode()
            assert "數值或規格寫錯" in page and "規格 &lt; 3" in page and first["token"] not in page
            current = station.db.get_ai_explanation_call(first["call_id"])
            assert review(current["feedback_at"], "cross-site").status == 403
            redirect = review(current["feedback_at"])
            assert redirect.status == 302 and "rating=needs_improvement" in redirect.getheader("Location")
            assert station.db.get_ai_explanation_call(first["call_id"])["feedback_reviewed_at"]
            client.request("GET", "/ai-usage?rating=needs_improvement")
            assert "需要改善 · 已檢視" in client.getresponse().read().decode()
            client.request("GET", "/api/ai-usage/summary")
            summary = json.load(client.getresponse())
            assert (summary["total"], summary["feedback_total"], summary["feedback_needs_improvement"]) == (2, 2, 1)


def test_dashboard_ai_usage_delegates_only_an_admin_read(monkeypatch, tmp_path):
    import capi_web

    center = station_with_record(tmp_path / "center.db", "OK")
    station = station_with_record(tmp_path / "station.db", "NG")
    for handler in (station, center):
        handler._settings_sessions = {}
        handler._ai_usage_tickets = {}
    for name, admin in (("qa_operator", False), ("qa_lead", True)):
        center.db.create_settings_user(name, "qa-password", is_admin=admin)
    station.db.start_ai_explanation_call("QA-PC", 1, "quick", '{"evidence":{}}')
    monkeypatch.setattr(station, "_load_central_account_location", lambda self: {"ip": "127.0.0.1"})
    delegated = []

    def inspect_request(self):
        delegated.append((self.headers.get(capi_web.AI_USAGE_TICKET_HEADER), self.headers.get("Cookie"),
                          self.headers.get("Authorization")))
        CAPIWebHandler._handle_delegated_ai_usage(self)

    monkeypatch.setattr(station, "_handle_delegated_ai_usage", inspect_request)
    with running_server(center) as hub, running_server(station) as site:
        monkeypatch.setattr(capi_web, "CENTRAL_ACCOUNT_HTTP_PORT", hub.server_port)
        url = f"http://127.0.0.1:{site.server_port}"
        line = {"id": "line03", "factory": "QA", "line": "CAPI03", "pcName": "QA-PC",
                "apiUrl": url + "/api/status", "dashboardUrl": url, "enabled": True}
        center.db.save_central_dashboard_config({
            "title": "QA", "refreshIntervalSeconds": 30, "requestTimeoutSeconds": 6,
            "lines": [line, {**line, "id": "off", "enabled": False}],
        })
        with closing(HTTPConnection("127.0.0.1", hub.server_port, timeout=6)) as browser:
            lookup = "/api/central-dashboard/ai-usage?lineId=line03"
            browser.request("GET", lookup)
            response = browser.getresponse()
            assert response.status == 401 and "total" not in json.load(response)
            for name, expected in (("qa_operator", 403), ("qa_lead", 200)):
                browser.request("POST", "/api/settings/login", json.dumps({"username": name, "password": "qa-password"}))
                login = browser.getresponse()
                assert login.status == 200
                cookie = login.getheader("Set-Cookie").split(";", 1)[0]
                login.read()
                browser.request("GET", lookup, headers={"Cookie": cookie})
                response = browser.getresponse()
                data = json.load(response)
                assert response.status == expected
                if expected == 403:
                    assert not delegated and "total" not in data
                else:
                    assert data == {"hostname": capi_web._get_host_identity(), "total": 1,
                                    "feedback_total": 0, "feedback_needs_improvement": 0}
                    assert response.getheader("Cache-Control") == "no-store"
                    assert len(delegated) == 1 and delegated[0][1:] == (None, None)
                for path in ("/", "/record/1", "/v3/record/1"):
                    browser.request("GET", path, headers={"Cookie": cookie})
                    page = browser.getresponse()
                    assert page.status == 200
                    assert (b'href="/ai-usage' in page.read()) == (expected == 200)
            browser.request("GET", "/api/central-dashboard/ai-usage?lineId=off", headers={"Cookie": cookie})
            response = browser.getresponse()
            assert response.status == 404 and len(delegated) == 1
            response.read()
            with monkeypatch.context() as patch:
                # A station must confirm the request even if its endpoint returns a valid count.
                patch.setattr(station, "_handle_delegated_ai_usage", CAPIWebHandler._handle_ai_usage_summary)
                browser.request("GET", lookup, headers={"Cookie": cookie})
                response = browser.getresponse()
                assert response.status == 502 and "total" not in json.load(response)
            browser.request("POST", "/api/settings/logout", headers={"Cookie": cookie})
            browser.getresponse().read()
            browser.request("GET", lookup, headers={"Cookie": cookie})
            response = browser.getresponse()
            assert response.status == 401 and "total" not in json.load(response)

        assert not center._ai_usage_tickets
        with closing(HTTPConnection("127.0.0.1", site.server_port, timeout=6)) as client:
            for headers in ({}, {capi_web.AI_USAGE_TICKET_HEADER: delegated[0][0]}):
                client.request("POST", capi_web.AI_USAGE_STATION_PATH, headers=headers)
                denied = client.getresponse()
                assert denied.status == 403 and "total" not in json.load(denied)


def test_explanation_service_unavailable_or_misconfigured(monkeypatch, tmp_path):
    station = station_with_record(tmp_path / "a.db", "OK")

    def load_center():
        return {"ip": "127.0.0.1"}

    def unexpected_connect(connection):
        pytest.fail("invalid or missing station data must not contact the center")

    monkeypatch.setattr(HTTPConnection, "connect", unexpected_connect)
    for url, host in (("http://[::1]:9000", "::1"), ("https://[fd00::5]:9000", "fd00::5"),
                      ("http://192.168.1.9:9000", "192.168.1.9")):
        monkeypatch.setenv("CAPI_AI_ASSISTANT_URL", url)
        with closing(capi_local_llm._sidecar_connection(load_center)) as connection:
            assert (connection.host, connection.port) == (host, 9000)
    for url in ("https://external.example", "http://8.8.8.8", "http://[2606:4700:4700::1111]"):
        monkeypatch.setenv("CAPI_AI_ASSISTANT_URL", url)
        error, status = capi_local_llm.explain_record("1", station.db.db_path, load_center)
        assert status == 503 and "位址" in error["error"]
    monkeypatch.delenv("CAPI_AI_ASSISTANT_URL")
    for db_path in (None, tmp_path / "absent.db"):
        error, status = capi_local_llm.explain_record("1", db_path, load_center)
        assert status == 503 and "資料庫" in error["error"]
    assert not (tmp_path / "absent.db").exists()
    with monkeypatch.context() as patch:
        def invalid_evidence(*args):
            raise ValueError("invalid evidence field")

        patch.setattr("ai_assistant.evidence_builder.build_evidence", invalid_evidence)
        error, status = capi_local_llm.explain_record("1", station.db.db_path, load_center)
        assert status == 503 and "判定證據" in error["error"]
    for failure, expected in [(TimeoutError, 504), (ConnectionRefusedError, 503)]:
        def fail(connection):
            assert connection.host == "127.0.0.1" and connection.timeout <= 30
            raise failure("simulated")

        monkeypatch.setattr(HTTPConnection, "connect", fail)
        error, status = capi_local_llm.explain_record("1", station.db.db_path, load_center)
        assert status == expected and "error" in error
