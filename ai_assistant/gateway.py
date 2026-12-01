"""Intranet OpenAI client, shared request budget, station-scoped cache and traces."""

import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import socket
import sqlite3
import time
import uuid
from collections import OrderedDict

import httpx
from openai import (APIConnectionError, APIError, APITimeoutError, AsyncOpenAI,
                    BadRequestError, RateLimitError, UnprocessableEntityError)

from .evidence_builder import RecordNotFound, build_evidence
from .prompts import messages_for
from .schemas import Explanation, RunMetrics, Selection, render_explanation


DEADLINE_SECONDS = 20
THINKING_DEADLINE_SECONDS = 120
MAX_CONCURRENT = 2
CACHE_SECONDS = 300
CACHE_ENTRIES = 128
STATION_QWEN_MODEL = "Qwen-27B"

trace_logger = logging.getLogger("capi.ai_assistant.trace")
if not trace_logger.handlers:
    trace_logger.addHandler(logging.StreamHandler())
trace_logger.setLevel(logging.INFO)
trace_logger.propagate = False


class GatewayError(Exception):
    def __init__(self, http_status, status, detail):
        super().__init__(detail)
        self.http_status = http_status
        self.status = status
        self.detail = detail
        self.trace_id = ""
        self.metrics = None


INTRANET_NETWORKS = tuple(ipaddress.ip_network(cidr) for cidr in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7",
))


def _local_address(ip):
    return ip.is_loopback or any(ip in network for network in INTRANET_NETWORKS)


def _station_address(host):
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        raise GatewayError(403, "forbidden", "此服務限廠內站點存取。") from None
    address = getattr(address, "ipv4_mapped", None) or address
    if not _local_address(address):
        raise GatewayError(403, "forbidden", "此服務限廠內站點存取。")
    return address


def _model_base_url(base_url):
    try:
        url = httpx.URL(base_url)
        if (url.scheme not in ("http", "https") or not url.host
                or url.userinfo or url.query or url.fragment):
            raise ValueError
        return url
    except (httpx.InvalidURL, ValueError) as exc:
        raise GatewayError(503, "model_config", "請確認 Sidecar 的內網模型網址。") from exc


async def _connect_to_intranet(request: httpx.Request):
    # Resolve and pin the actual connection address. Retain the original HTTP Host
    # header and TLS server name when the station config uses internal DNS.
    url = request.url
    try:
        addresses = await asyncio.get_running_loop().getaddrinfo(
            url.host, url.port or (443 if url.scheme == "https" else 80), type=socket.SOCK_STREAM,
        )
        internal = []
        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if not _local_address(ip):
                raise ValueError
            internal.append(ip)
        if not internal:
            raise ValueError
        request.extensions["sni_hostname"] = url.host
        request.url = url.copy_with(host=str(min(internal, key=lambda ip: ip.version)))
    except (ValueError, OSError, UnicodeError) as exc:
        raise GatewayError(503, "model_config", "請確認 Sidecar 的內網模型網址與連線設定。") from exc


def _record_usage(trace, usage):
    if usage is None:
        return
    counts = {key: getattr(usage, key, None) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    if all(type(value) is int and value >= 0 for value in counts.values()):
        reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None)
        if type(reasoning) is int and 0 <= reasoning <= counts["completion_tokens"]:
            counts["reasoning_tokens"] = reasoning
        trace["token_usage"] = counts


class Gateway:
    def __init__(self, db_path, base_url, model, api_key):
        self.db_path = db_path
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.client = None
        self.active = 0
        self.cache = OrderedDict()

    @classmethod
    def from_env(cls):
        return cls(
            os.environ.get("CAPI_ASSISTANT_DB_PATH", "").strip(),
            os.environ.get("CAPI_ASSISTANT_LLM_BASE_URL", "").strip(),
            os.environ.get("CAPI_ASSISTANT_LLM_MODEL", STATION_QWEN_MODEL).strip(),
            os.environ.get("CAPI_ASSISTANT_LLM_API_KEY") or "local",
        )

    async def close(self):
        if self.client is not None:
            await self.client.close()

    def _model_client(self):
        if not self.model:
            raise GatewayError(503, "model_config", "請設定 Sidecar 的內網模型名稱。")
        if self.client is None:
            self.client = AsyncOpenAI(
                base_url=_model_base_url(self.base_url), api_key=self.api_key, timeout=15.0, max_retries=1,
                http_client=httpx.AsyncClient(trust_env=False, follow_redirects=False,
                                              event_hooks={"request": [_connect_to_intranet]}),
            )
        return self.client

    async def _select(self, evidence, trace):
        extra_body = None
        if self.model == STATION_QWEN_MODEL:
            # Reserve the completion budget for the evidence selection JSON.
            extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        response = await self._model_client().chat.completions.create(
            model=self.model, messages=messages_for(evidence), temperature=0.1, max_tokens=1024,
            extra_body=extra_body,
        )
        _record_usage(trace, response.usage)
        if not response.choices:
            raise ValueError("缺少模型回覆")
        choice = response.choices[0]
        content = choice.message.content
        if choice.finish_reason == "length" or not isinstance(content, str) or len(content) > 8192:
            raise ValueError("模型回覆無法解讀")
        return Selection.model_validate_json(content.strip())

    async def _select_thinking(self, evidence, trace, on_reasoning):
        client = self._model_client().with_options(timeout=THINKING_DEADLINE_SECONDS, max_retries=0)
        try:
            stream = await client.chat.completions.create(
                model=self.model, messages=messages_for(evidence, detailed=True), temperature=0.1, max_tokens=4096,
                extra_body={"chat_template_kwargs": {"enable_thinking": True}},
                stream=True, stream_options={"include_usage": True},
            )
        except (BadRequestError, UnprocessableEntityError) as exc:
            raise GatewayError(422, "thinking_rejected", "模型無法接受這次思考模式的請求，可改用快速解讀。") from exc
        content = []
        content_size = 0
        finish = None
        async with stream:
            async for chunk in stream:
                # A separate usage-only chunk can arrive after the finish reason.
                _record_usage(trace, chunk.usage)
                for choice in chunk.choices:
                    finish = choice.finish_reason or finish
                    delta = choice.delta
                    if delta is None:
                        continue
                    thought = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
                    if isinstance(thought, str) and thought:
                        await on_reasoning(thought)
                    if delta.content:
                        content_size += len(delta.content)
                        if content_size > 8192:
                            raise ValueError("模型回覆過長")
                        content.append(delta.content)
        if finish != "stop":
            raise ValueError("模型沒有完整回覆")
        return Selection.model_validate_json("".join(content).strip())

    async def local_evidence(self, record_id, station):
        if not _station_address(station).is_loopback:
            raise GatewayError(403, "forbidden", "資料庫查詢只開放給同機 Web。")
        if not self.db_path:
            raise GatewayError(503, "db_config", "請設定 Sidecar 的推論紀錄資料庫位置。")
        try:
            return await asyncio.to_thread(build_evidence, self.db_path, record_id)
        except RecordNotFound as exc:
            raise GatewayError(404, "not_found", "找不到這筆推論紀錄。") from exc
        except (sqlite3.Error, OSError) as exc:
            raise GatewayError(503, "db_unavailable", "暫時無法讀取推論紀錄資料庫。") from exc

    async def _explain(self, record_id, trace, read_evidence, on_reasoning=None):
        evidence = await read_evidence()
        if on_reasoning is None:
            encoded = json.dumps(evidence, sort_keys=True, allow_nan=False).encode()
            key = (trace["station"], record_id, hashlib.sha256(encoded).digest())
            cached = self.cache.get(key)
            if cached and cached[0] > time.monotonic():
                self.cache.move_to_end(key)
                trace["status"] = "cached"
                return cached[1].model_copy(update={"trace_id": trace["trace_id"]})

        try:
            selection = None
            if any(v is not None for v in evidence.values()):
                if on_reasoning is None:
                    selection = await self._select(evidence, trace)
                else:
                    selection = await self._select_thinking(evidence, trace, on_reasoning)
            result = render_explanation(evidence, selection, trace["trace_id"], detailed=on_reasoning is not None)
        except RateLimitError as exc:
            raise GatewayError(429, "model_busy", "內網模型忙碌中，請稍後重試。") from exc
        except (APITimeoutError, httpx.TimeoutException) as exc:
            raise GatewayError(504, "timeout", "等待內網模型回覆逾時。") from exc
        except APIConnectionError as exc:
            if isinstance(exc.__cause__, GatewayError):
                raise exc.__cause__
            raise GatewayError(502, "model_error", "無法連線至內網模型。") from exc
        except (APIError, httpx.HTTPError) as exc:
            raise GatewayError(502, "model_error", "內網模型暫時無法完成解讀。") from exc
        except (ValueError, AttributeError, TypeError, IndexError) as exc:
            raise GatewayError(502, "invalid_output", "模型回覆未通過格式或證據檢查。") from exc

        if on_reasoning is None:
            self.cache[key] = (time.monotonic() + CACHE_SECONDS, result)
            self.cache.move_to_end(key)
            if len(self.cache) > CACHE_ENTRIES:
                self.cache.popitem(last=False)
        trace["status"] = "ok" if selection is not None else "no_evidence"
        return result

    async def explain(self, record_id: int, station, read_evidence, *, on_reasoning=None) -> Explanation:
        started = time.monotonic()
        deadline = THINKING_DEADLINE_SECONDS if on_reasoning is not None else DEADLINE_SECONDS
        failure = None
        trace = {
            "trace_id": uuid.uuid4().hex, "record_id": record_id, "station": None,
            "token_usage": None, "status": "internal_error", "mode": "thinking" if on_reasoning is not None else "quick",
        }
        try:
            trace["station"] = str(_station_address(station))
            # One event loop per worker. Reserving the slot has no await point.
            if self.active >= MAX_CONCURRENT:
                raise GatewayError(429, "busy", "解讀服務忙碌中，請稍後重試。")
            self.active += 1
            try:
                result = await asyncio.wait_for(self._explain(record_id, trace, read_evidence, on_reasoning),
                                                timeout=deadline)
            except asyncio.TimeoutError as exc:
                raise GatewayError(504, "timeout", "等待解讀服務逾時。") from exc
            finally:
                self.active -= 1
        except GatewayError as exc:
            failure = exc
            exc.trace_id = trace["trace_id"]
            trace["status"] = exc.status
            raise
        except asyncio.CancelledError:
            trace["status"] = "cancelled"
            raise
        finally:
            trace["latency_ms"] = round((time.monotonic() - started) * 1000)
            trace_logger.info(json.dumps(trace, separators=(",", ":")))
            metrics = RunMetrics.model_validate(trace)
            if failure is not None:
                failure.metrics = metrics
        return result.model_copy(update={"metrics": metrics})
