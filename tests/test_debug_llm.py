import json
import threading
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import capi_local_llm
from capi_web import CAPIWebHandler


@contextmanager
def running_server(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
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


def test_opening_page_is_idle_and_click_posts_exact_greeting(station):
    model, client = station
    client.request("GET", "/debug/llm")
    response = client.getresponse()
    page = response.read().decode()
    assert response.status == 200
    assert 'id="llm-probe"' in page and capi_local_llm.CHAT_COMPLETIONS_URL in page
    assert model.calls == []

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
