"""Replay ten deidentified NG records through the API, optionally using the station LLM."""

from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sqlite3
import threading

import pytest

from ai_assistant.evidence_builder import build_evidence


HISTORY = json.loads(
    (Path(__file__).parent / "fixtures" / "historical_ng.json").read_text(encoding="utf-8")
)


@contextmanager
def local_model():
    requests = []

    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            facts = json.loads(next(m["content"] for m in request["messages"] if m["role"] == "user"))
            keys = [key for key in ("record.total_images", "record.processing_seconds")
                    if facts.get(key) is not None]
            plan = {"evidence_keys": keys, "next_checks": ["review_log"]}
            response = {"choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": json.dumps(plan)}}],
                        "model": request["model"], "object": "chat.completion",
                        "id": "local-replay", "created": 1}
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture(scope="module")
def golden_client(tmp_path_factory, station_client):
    assert len({row["id"] for row in HISTORY}) == len(HISTORY) == 10
    database = tmp_path_factory.mktemp("history") / "records.sqlite"
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE inference_records "
                   "(id INTEGER PRIMARY KEY, ai_judgment TEXT, total_images INTEGER, processing_seconds REAL)")
        db.executemany("INSERT INTO inference_records VALUES "
                       "(:id, :ai_judgment, :total_images, :processing_seconds)", HISTORY)
    with pytest.MonkeyPatch.context() as env:
        env.delenv("CAPI_ASSISTANT_DB_PATH", raising=False)
        if os.environ.get("CAPI_ASSISTANT_EVAL_LIVE") == "1":
            assert os.environ.get("CAPI_ASSISTANT_LLM_BASE_URL"), "請設定廠內模型的 base URL"
            with station_client("192.168.0.10") as client:
                yield client, database
        else:
            with local_model() as (url, _):
                env.setenv("CAPI_ASSISTANT_LLM_BASE_URL", url)
                env.setenv("CAPI_ASSISTANT_LLM_API_KEY", "test")
                with station_client("192.168.0.10") as client:
                    yield client, database


def test_only_station_qwen_requests_non_thinking_mode(monkeypatch, station_client):
    with local_model() as (url, requests):
        monkeypatch.setenv("CAPI_ASSISTANT_LLM_BASE_URL", url)
        monkeypatch.setenv("CAPI_ASSISTANT_LLM_API_KEY", "test")
        for model in ("Qwen-27B", "other-model"):
            monkeypatch.setenv("CAPI_ASSISTANT_LLM_MODEL", model)
            with station_client() as client:
                response = client.post("/v1/records/1/explain", json={"evidence": {"record.total_images": 3}})
                assert response.status_code == 200, response.text

    qwen, other = requests
    assert qwen["model"] == "Qwen-27B"
    assert qwen["chat_template_kwargs"] == {"enable_thinking": False}
    assert other["model"] == "other-model"
    assert "chat_template_kwargs" not in other


@pytest.mark.parametrize("row", HISTORY, ids=[f"history-{row['id']}" for row in HISTORY])
def test_historical_ng_explanation(row, golden_client):
    client, station_db = golden_client
    response = client.post(f"/v1/records/{row['id']}/explain",
                           json={"evidence": build_evidence(station_db, row["id"])})
    assert response.status_code == 200, response.text
    explanation = response.json()
    expected = {"record.final_result": "NG", "record.total_images": str(row["total_images"]),
                "record.processing_seconds": str(row["processing_seconds"])}
    cited = {}
    for line in explanation["evidence_chain"]:
        match = re.fullmatch(r".+（([^（）]+)）\s*=\s*(.+)", line)
        assert match, line
        key, value = match.groups()
        assert expected[key] == value
        cited[key] = value
    assert cited.get("record.final_result") == "NG" and "NG" in explanation["conclusion"]
    assert {"record.total_images", "record.processing_seconds"} & cited.keys()
    assert explanation["missing_data"] and all("未保存" in item for item in explanation["missing_data"])
    # Historical export has no defect score, threshold, tile or review details.
    narrative = " ".join([explanation["conclusion"], *explanation["next_checks"]])
    for number in re.findall(r"\d+(?:\.\d+)?", narrative):
        assert number in expected.values(), narrative
    if os.environ.get("CAPI_ASSISTANT_EVAL_LIVE") != "1":
        assert cited == expected
