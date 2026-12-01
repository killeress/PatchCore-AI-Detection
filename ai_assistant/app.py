import asyncio
import json
import logging
from contextlib import asynccontextmanager, suppress
from typing import Annotated

from fastapi import FastAPI, Path, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .evidence_builder import validate_evidence
from .gateway import Gateway, GatewayError
from .schemas import ErrorResponse, Explanation, StationEvidence


MAX_EVIDENCE_BYTES = 32 * 1024
RecordId = Annotated[int, Path(gt=0, le=2**63 - 1)]
ERRORS = {code: {"model": ErrorResponse} for code in (403, 429, 502, 503, 504)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.gateway = Gateway.from_env()
    try:
        yield
    finally:
        await app.state.gateway.close()


app = FastAPI(title="CAPI 單筆推論解讀", lifespan=lifespan)


def _error_data(exc):
    return ErrorResponse(detail=exc.detail, trace_id=exc.trace_id, metrics=exc.metrics).model_dump(exclude_none=True)


@app.exception_handler(GatewayError)
async def gateway_error(request: Request, exc: GatewayError):
    return JSONResponse(status_code=exc.http_status, content=_error_data(exc))


@app.get("/healthz")
async def healthz():
    """Sidecar liveness probe. No database or model traffic."""
    return {"status": "ok"}


@app.post("/records/{record_id}/explain", response_model=Explanation,
          responses={**ERRORS, 404: {"model": ErrorResponse}})
async def explain_record(record_id: RecordId, request: Request):
    """Read a same-host station database. Only loopback clients may use this route."""
    service = request.app.state.gateway
    station = request.client.host if request.client else None
    return await service.explain(record_id, station, lambda: service.local_evidence(record_id, station))


async def _read_submission(request):
    media_types = request.headers.getlist("content-type")
    if len(media_types) != 1 or media_types[0].partition(";")[0].strip().lower() != "application/json":
        raise GatewayError(415, "unsupported_media_type", "站點證據包須使用 application/json。")
    length = request.headers.get("content-length")
    if length is not None:
        try:
            if not length.isascii() or not length.isdigit():
                raise ValueError
            declared_length = int(length)
        except ValueError:
            raise GatewayError(400, "invalid_length", "無效的請求長度。") from None
        if declared_length > MAX_EVIDENCE_BYTES:
            raise GatewayError(413, "body_too_large", "站點證據包超過大小上限。")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_EVIDENCE_BYTES:
            raise GatewayError(413, "body_too_large", "站點證據包超過大小上限。")
        body.extend(chunk)
    try:
        submission = StationEvidence.model_validate_json(body)
        return validate_evidence(submission.evidence)
    except ValueError:
        # Parser/validator exceptions can contain the submitted evidence.
        raise GatewayError(422, "invalid_evidence", "站點證據包格式或欄位無效。") from None


@app.post("/v1/records/{record_id}/explain", response_model=Explanation,
          responses={**ERRORS, **{code: {"model": ErrorResponse} for code in (400, 413, 415, 422)}},
          openapi_extra={"requestBody": {"required": True, "content": {
              "application/json": {"schema": StationEvidence.model_json_schema()},
          }}})
async def explain_station_record(record_id: RecordId, request: Request):
    """Explain the bounded evidence submitted by the calling station."""
    station = request.client.host if request.client else None
    return await request.app.state.gateway.explain(record_id, station, lambda: _read_submission(request))


@app.post("/v1/records/{record_id}/explain/stream", response_class=StreamingResponse)
async def stream_station_record(record_id: RecordId, request: Request):
    """Stream reasoning deltas, followed by one validated report or a terminal error."""
    events = asyncio.Queue(maxsize=16)

    async def read_evidence():
        evidence = await _read_submission(request)
        await events.put({"type": "start"})
        return evidence

    async def on_reasoning(text):
        await events.put({"type": "reasoning", "text": text})

    async def run():
        try:
            report = await request.app.state.gateway.explain(
                record_id, request.client.host if request.client else None, read_evidence, on_reasoning=on_reasoning,
            )
            terminal = {"type": "result", "data": report.model_dump()}
        except GatewayError as exc:
            terminal = {"type": "error", "status": exc.http_status, "data": _error_data(exc)}
        except Exception:
            logging.getLogger(__name__).error("Unexpected explanation stream failure for record %s", record_id)
            terminal = {"type": "error", "status": 500, "data": {"detail": "暫時無法完成解讀。"}}
        await events.put(terminal)

    worker = asyncio.create_task(run())

    async def stop():
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker

    # Consume the request body before StreamingResponse starts watching for disconnects.
    try:
        first = await events.get()
    except BaseException:
        await stop()
        raise
    if first["type"] == "error":
        await worker
        return JSONResponse(status_code=first["status"], content=first["data"])

    async def frames():
        event = first
        try:
            while True:
                yield json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
                if event["type"] in ("result", "error"):
                    break
                try:
                    event = await asyncio.wait_for(events.get(), timeout=8)
                except asyncio.TimeoutError:
                    event = {"type": "waiting"}
        finally:
            await stop()

    return StreamingResponse(frames(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
