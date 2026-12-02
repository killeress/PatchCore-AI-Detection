"""Lightweight HTTP clients for the station's model probe and explanation sidecar."""

import http.client
import ipaddress
import json
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import quote, urlsplit


CHAT_COMPLETIONS_URL = "http://10.93.129.193:8000/v1/chat/completions"
PROBE_REQUEST = {
    "model": "Qwen-27B",
    "messages": [{"role": "user", "content": "你好"}],
    "max_tokens": 1024,
}
CONNECT_TIMEOUT = 5
REPLY_TIMEOUT = 60
MAX_RESPONSE_BYTES = 64 * 1024

EXPLAIN_TIMEOUT = 40
EXPLAIN_PORT = 8765
PRIVATE_NETWORKS = tuple(ipaddress.ip_network(prefix) for prefix in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7",
))
EXPLAIN_ERRORS = {
    403: "中控服務拒絕本站的解讀請求，請確認站點網路設定。",
    404: "中控服務找不到解讀端點，請確認服務版本與位址。",
    410: "思考模式已停用，請直接點擊「開始解讀」。",
    413: "站點送出的判定證據或圖片超過大小上限。",
    422: "解讀服務無法接受這筆判定證據。",
    429: "服務忙碌中，請稍後重試。",
    502: "服務沒有傳回有效的判定說明。",
    503: "AI 解讀服務 {target} 回報 503，請檢查該服務的狀態與日誌。",
    504: "AI 解讀服務 {target} 回報 504，請檢查該服務的逾時紀錄。",
}


def _sidecar_connection(load_center, timeout=EXPLAIN_TIMEOUT):
    override = os.environ.get("CAPI_AI_ASSISTANT_URL")
    if override is None:
        host, port, scheme = load_center()["ip"], EXPLAIN_PORT, "http"
    else:
        target = urlsplit(override)
        if (not target.hostname or target.scheme not in ("http", "https")
                or target.username is not None or target.password is not None
                or target.path not in ("", "/") or target.query or target.fragment):
            raise ValueError("Invalid assistant URL")
        host, port, scheme = target.hostname, target.port, target.scheme
    address = ipaddress.ip_address("127.0.0.1" if host == "localhost" else host)
    if not address.is_loopback and not any(address in network for network in PRIVATE_NETWORKS):
        raise ValueError("Assistant must use an intranet address")
    client = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    return client(str(address), port, timeout=timeout)


def _build_visual_previews(evidence, visual_meta, heatmap_base_dir):
    if not visual_meta or not heatmap_base_dir:
        return []
    from ai_assistant.schemas import format_tile_label

    try:
        base = Path(heatmap_base_dir).resolve()
    except OSError:
        return []
    previews = []
    for entry in visual_meta:
        raw_path = entry.get("heatmap_path")
        tile_key = entry.get("tile_key")
        if not raw_path or not tile_key:
            continue
        try:
            rel = Path(raw_path).resolve().relative_to(base).as_posix()
        except (OSError, ValueError):
            continue
        if not rel or rel.startswith("/"):
            continue
        previews.append({
            "label": format_tile_label(evidence, tile_key),
            "url": "/heatmaps/" + quote(rel, safe="/"),
        })
    return previews


def explain_record(
    record_id: str,
    db_path,
    load_center,
    *,
    on_request=None,
    heatmap_base_dir=None,
) -> tuple[dict, int]:
    """Assemble local read-only evidence (+ optional tile visuals) and send to configured center."""
    from ai_assistant import evidence_builder

    if not re.fullmatch(r"[1-9][0-9]{0,18}", record_id) or int(record_id) > 2**63 - 1:
        return {"error": "推論紀錄編號無效。"}, 400
    if not db_path:
        return {"error": "暫時無法讀取本站推論資料庫。"}, 503
    try:
        if evidence_builder.build_evidence is not evidence_builder._DEFAULT_BUILD_EVIDENCE:
            evidence = evidence_builder.build_evidence(db_path, int(record_id))
            images, visual_meta = [], []
        else:
            evidence, images, visual_meta = evidence_builder.build_evidence_with_visuals(db_path, int(record_id))
        wire_payload = {"evidence": evidence, "images": images} if images else {"evidence": evidence}
        body = json.dumps(wire_payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        # Persist metadata only (never raw base64 image blobs or filesystem paths) in the station call log.
        sanitized_meta = [{k: v for k, v in item.items() if k != "heatmap_path"} for item in visual_meta]
        snapshot_payload = {"evidence": evidence, "visual_tiles": sanitized_meta} if sanitized_meta else {"evidence": evidence}
        snapshot_body = json.dumps(snapshot_payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        visual_previews = _build_visual_previews(evidence, visual_meta, heatmap_base_dir)
    except evidence_builder.RecordNotFound:
        return {"error": "本站找不到此筆推論紀錄。"}, 404
    except (sqlite3.Error, OSError, ValueError):
        return {"error": "暫時無法從本站推論資料庫取得有效的判定證據。"}, 503
    try:
        connection = _sidecar_connection(load_center, EXPLAIN_TIMEOUT)
    except (sqlite3.Error, OSError):
        return {"error": "暫時無法讀取本站保存的中心設定。"}, 503
    except ValueError:
        return {"error": "解讀服務位址無效，請確認中心 IP 或 CAPI_AI_ASSISTANT_URL。"}, 503
    # Use the validated numeric host and effective port, never the raw URL.
    host = connection.host.partition("%")[0]
    target = f"[{host}]:{connection.port}" if ":" in host else f"{host}:{connection.port}"
    phase = "建立連線"
    try:
        with closing(connection):
            path = f"/v1/records/{record_id}/explain"
            if on_request is not None:
                on_request(snapshot_body)
            connection.connect()
            phase = "傳送請求"
            connection.request(
                "POST", path, body=body,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
            phase = "讀取回覆"
            with connection.getresponse() as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
                status = response.status
    except TimeoutError:
        return {"error": f"AI 解讀服務 {target} {phase}逾時。"}, 504
    except (OSError, http.client.HTTPException):
        if phase == "建立連線":
            return {"error": f"無法連線至 AI 解讀服務 {target}，請確認服務監聽位址、連接埠及線體網路。"}, 503
        return {"error": f"與 AI 解讀服務 {target} 的連線在{phase}時中斷。"}, 503

    if len(raw) > MAX_RESPONSE_BYTES:
        return {"error": EXPLAIN_ERRORS[502]}, 502
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        data = None
    result, result_status = _explanation_result(data, status, target)
    if result_status == 200 and visual_previews:
        result["visual_previews"] = visual_previews
    return result, result_status


def _response_metrics(value):
    if not isinstance(value, dict) or type(value.get("latency_ms")) is not int or value["latency_ms"] < 0:
        return {}
    status = value.get("status")
    if not isinstance(status, str) or not re.fullmatch(r"[a-z_]{1,32}", status):
        return {}
    metrics = {"latency_ms": value["latency_ms"], "status": status, "token_usage": None}
    usage = value.get("token_usage")
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    if isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in keys):
        counts = {k: usage[k] for k in keys}
        reasoning = usage.get("reasoning_tokens")
        if type(reasoning) is int and 0 <= reasoning <= counts["completion_tokens"]:
            counts["reasoning_tokens"] = reasoning
        metrics["token_usage"] = counts
    return {"metrics": metrics}


def _explanation_result(data, status, target):
    metrics = _response_metrics(data.get("metrics")) if isinstance(data, dict) else {}
    trace_id = data.get("trace_id") if isinstance(data, dict) else None
    valid_trace = isinstance(trace_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", trace_id)
    if status != 200:
        status = status if status in EXPLAIN_ERRORS else 502
        error = {"error": EXPLAIN_ERRORS[status].format(target=target), **metrics}
        service_status = metrics.get("metrics", {}).get("status")
        if status == 503 and service_status == "model_config":
            error["error"] = f"AI 解讀服務 {target} 回報 503，請確認該服務設定的內網模型位址與名稱。"
        if valid_trace:
            error["trace_id"] = trace_id
        return error, status
    list_keys = ["evidence_chain", "next_checks", "missing_data"]
    if isinstance(data, dict):
        for optional_list in ("key_points", "visual_tiles"):
            if optional_list in data:
                list_keys.append(optional_list)
    optional_strings = []
    if isinstance(data, dict):
        for optional_str in ("suspected_cause", "suspected_cause_code", "visual_summary"):
            if optional_str in data:
                if not isinstance(data.get(optional_str), str):
                    return {"error": EXPLAIN_ERRORS[502]}, 502
                optional_strings.append(optional_str)
    if (not valid_trace or not isinstance(data.get("conclusion"), str) or not data["conclusion"].strip()
            or not all(isinstance(data.get(key), list) and all(isinstance(s, str) for s in data[key])
                       for key in list_keys)):
        return {"error": EXPLAIN_ERRORS[502]}, 502
    output_keys = ("trace_id", "conclusion", *optional_strings, *list_keys)
    return {**{key: data[key] for key in output_keys}, **metrics}, 200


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
