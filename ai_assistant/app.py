import json
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Path, Request
from fastapi.responses import JSONResponse

from .evidence_builder import validate_evidence, validate_images
from .gateway import Gateway, GatewayError
from .schemas import ErrorResponse, Explanation, StationEvidence


MAX_EVIDENCE_BYTES = 32 * 1024
MAX_REQUEST_BYTES = 2 * 1024 * 1024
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
        if declared_length > MAX_REQUEST_BYTES:
            raise GatewayError(413, "body_too_large", "站點證據包超過大小上限。")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_REQUEST_BYTES:
            raise GatewayError(413, "body_too_large", "站點證據包超過大小上限。")
        body.extend(chunk)
    try:
        submission = StationEvidence.model_validate_json(body)
        evidence = validate_evidence(submission.evidence)
        images = validate_images([img.model_dump() for img in submission.images], evidence)
    except ValueError:
        # Parser/validator exceptions can contain the submitted evidence.
        raise GatewayError(422, "invalid_evidence", "站點證據包格式或欄位無效。") from None
    evidence_size = len(json.dumps(evidence, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if evidence_size > MAX_EVIDENCE_BYTES or (not images and len(body) > MAX_EVIDENCE_BYTES):
        raise GatewayError(413, "body_too_large", "站點證據包超過大小上限。")
    return evidence, images


@app.post("/v1/records/{record_id}/explain", response_model=Explanation,
          responses={**ERRORS, **{code: {"model": ErrorResponse} for code in (400, 413, 415, 422)}},
          openapi_extra={"requestBody": {"required": True, "content": {
              "application/json": {"schema": StationEvidence.model_json_schema()},
          }}})
async def explain_station_record(record_id: RecordId, request: Request):
    """Explain the bounded evidence (and optional tile visuals) submitted by the calling station."""
    station = request.client.host if request.client else None
    return await request.app.state.gateway.explain(record_id, station, lambda: _read_submission(request))


@app.post("/v1/records/{record_id}/explain/stream", responses={410: {"model": ErrorResponse}})
async def stream_station_record(record_id: RecordId, request: Request):
    """Thinking mode has been retired to avoid wasting GPU compute and latency."""
    raise GatewayError(410, "thinking_disabled", "思考模式已停用，請改用單次快速多模態解讀。")
