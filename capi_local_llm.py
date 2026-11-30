"""Probe the station's local chat-completions service from the Web host."""

import http.client
import json
import time
from urllib.parse import urlsplit


CHAT_COMPLETIONS_URL = "http://10.93.129.193:8000/v1/chat/completions"
PROBE_REQUEST = {
    "model": "Qwen-27B",
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 1024,
}
CONNECT_TIMEOUT = 5
REPLY_TIMEOUT = 60
MAX_RESPONSE_BYTES = 64 * 1024


def _read_reply(response: http.client.HTTPResponse) -> str:
    raw = response.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("LLM 回應超過 64 KiB。")

    try:
        data = json.loads(raw)
    except ValueError as exc:
        if 200 <= response.status < 300:
            raise ValueError("LLM 已回應，但內容不是有效的 JSON。") from exc
        data = {}

    if not 200 <= response.status < 300:
        detail = None
        if isinstance(data, dict):
            detail = data.get("error") or data.get("detail")
        if isinstance(detail, dict):
            detail = detail.get("message")
        if isinstance(detail, str) and detail.strip():
            raise ValueError(detail.strip()[:500])
        raise ValueError(response.reason or "LLM 服務回報錯誤。")

    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        text = None
    if not isinstance(text, str) or not text.strip():
        raise ValueError("LLM 已回應，但 choices[0].message.content 沒有文字。")
    return text.strip()


def probe_local_llm() -> tuple[dict, int]:
    """Return the diagnostic result and the HTTP status for the Web client."""
    target = urlsplit(CHAT_COMPLETIONS_URL)
    connection = http.client.HTTPConnection(target.hostname, target.port, timeout=CONNECT_TIMEOUT)
    body = json.dumps(PROBE_REQUEST, ensure_ascii=False).encode("utf-8")
    result = {"http_status": None}
    phase = "建立連線"
    started = time.monotonic()
    try:
        connection.connect()
        phase = "等候 LLM 回覆"
        connection.sock.settimeout(REPLY_TIMEOUT)
        connection.request("POST", target.path, body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        result["http_status"] = response.status
        result["reply"] = _read_reply(response)
        status = 200
    except TimeoutError:
        result["error"] = f"{phase}逾時。"
        status = 504
    except (OSError, http.client.HTTPException) as exc:
        result["error"] = f"{phase}失敗（{exc}）。"
        status = 502
    except ValueError as exc:
        result["error"] = str(exc)
        status = 502
    finally:
        connection.close()
    result["elapsed_ms"] = round((time.monotonic() - started) * 1000)
    return result, status
