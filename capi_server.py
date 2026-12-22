"""
CAPI AI 推論伺服器

TCP/IP Socket Server，接收 Testing 客戶端的推論請求，
呼叫 CAPIInferencer 進行 AI 推論，並回覆判定結果。

通訊協議:
    [Request]  無炸彈: AOI@玻璃ID;機種ID;機台編號;解析度X,解析度Y;機檢判定;圖片目錄路徑
               有炸彈: AOI@玻璃ID;機種ID;機台編號;解析度X,解析度Y;機檢判定;圖片前綴;(座標);圖片目錄路徑
               AAPI NG: 上述格式;圖片前綴,缺陷代碼(X,Y)...
               機檢判定: OK / NG / HY (畫異，HY 時跳過推論)
    [Response] AOI@玻璃ID;機種ID;機台編號;機檢判定;AI判定
               @QJPG-玻璃ID;MARK判定;MARK字;Defect判定+Defect清單,

AI 判定:
    OK                           — 正常
    NG{defectcode}{5碼產品X}{5碼產品Y}{畫面名}... — 異常，附帶最終 AI NG 點
    ERR:錯誤描述                 — 錯誤

啟動方式:
    python3 capi_server.py --config server_config.yaml
"""

import os
# 設置環境變數 (必須在 import anomalib 之前)
os.environ["TRUST_REMOTE_CODE"] = "1"

# 抑制 dinov2 載入時 xFormers 不可用的 UserWarning (每次推論都跳 3 條)
import warnings as _warnings
_warnings.filterwarnings("ignore", message=r".*xFormers is not available.*")

import sys
import socket
import select
import threading
import contextvars
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from capi_tile_diagnostics import tile_decision_context
import time
import math
import re
import logging
import logging.handlers
import argparse
import signal
import uuid
import yaml
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Callable, Dict, Optional, Tuple, List, Any

# 確保模組路徑
sys.path.insert(0, str(Path(__file__).parent))

from capi_config import BombDefect, CAPIConfig
from capi_aoi_alignment import AlignedCrop, tile_image_pixel
from capi_carux_report import resolve_carux_report_dir, uses_carux_report
from capi_image_orientation import (
    read_detection_image, panel_image_cache, use_capi_aoi_fast_path,
)
from capi_image_naming import (
    CANONICAL_IMAGE_PREFIXES,
    canonical_image_prefix,
    source_image_prefix,
)
from capi_inference import AOI_PASSTHROUGH_CODES, CAPIInferencer, ImageResult, TileInfo, resolve_product_resolution, resolve_request_product_resolution
from capi_preprocess import (
    BOUNDARY_REFERENCE_PRIORITY, PreprocessConfig, detect_panel_geometry,
    panel_boundary_config_for_station,
    map_image_coord_to_product,
)
from capi_station_adapter import (
    create_station_adapter,
    resolve_station_profile_from_hostname,
)
from capi_white_frame import WhiteFrameInspection, inspect_white_frame_image
from capi_database import CAPIDatabase, track_client_model_switch
from capi_retention import RETENTION_PARAM, resolve_retention_policy, next_cleanup_time
from capi_auto_model_switch import bundle_label, select_target_bundle
from capi_heatmap import HeatmapManager
try:
    from capi_nas_state import producer_capture
except Exception:
    from contextlib import nullcontext
    def producer_capture(db, scope, **kwargs):
        return nullcontext(None)
from capi_web import (
    _attach_no_detect_regions_to_within_spec_detail,
    _attach_runtime_dust_masks_to_within_spec_detail,
    _evaluate_within_spec_suggestion_detail,
    _flush_within_spec_visual_jobs,
    _within_spec_auto_visual_output,
    _format_within_spec_panel_summary,
    _format_within_spec_inference_note,
    start_web_server_thread,
)


# ── 伺服器狀態追蹤 ──────────────────────────────────────────

class ServerStatusTracker:
    """追蹤伺服器即時運作狀態，供 Web 即時儀表板使用"""
    def __init__(self):
        self.lock = threading.Lock()
        
        # 基本狀態
        self.is_running = False
        self.start_time = None
        self.model_version = "Unknown"
        self.threshold = 0.6
        self.threshold_mapping = {}  # {prefix: threshold}
        self.is_new_architecture = False  # active config 是否為 v2 新架構（決定 dashboard/settings UX）
        self.device = "CPU"
        self.gpu_error = None
        
        # 連線與推論狀態
        self.active_connections = 0
        self.connected_machines = set()  # "client_ip:port (machine_no)"
        self.active_inferences = 0
        
        # 統計數據 (當前 Session)
        self.total_requests = 0
        self.total_ng = 0
        self.total_ok = 0
        self.total_err = 0
        self.last_inference_time = None
        self.last_judgment_result = None  # 最近一筆判定結果 {glass_id, model_id, machine_no, ai_judgment, time, duration}
        self.last_model_by_machine = {}  # machine_no → 最近回報機種（機種切換偵測基線）
        
    def get_status(self):
        """取得即時狀態 JSON Object"""
        with self.lock:
            # 計算 Uptime
            uptime_str = "0s"
            if self.is_running and self.start_time:
                diff = int(time.time() - self.start_time)
                h, r = divmod(diff, 3600)
                m, s = divmod(r, 60)
                uptime_str = f"{h}h {m}m {s}s"
                
            return {
                "server": {
                    "running": self.is_running,
                    "uptime": uptime_str,
                    "model_version": self.model_version,
                    "device": self.device,
                    "gpu_error": dict(self.gpu_error) if self.gpu_error else None,
                    "threshold": self.threshold,
                    "threshold_mapping": dict(self.threshold_mapping),
                    "is_new_architecture": self.is_new_architecture,
                },
                "traffic": {
                    "active_connections": self.active_connections,
                    "connected_machines": list(self.connected_machines),
                    "active_inferences": self.active_inferences,
                },
                "stats": {
                    "total_requests": self.total_requests,
                    "total_ok": self.total_ok,
                    "total_ng": self.total_ng,
                    "total_err": self.total_err,
                },
                "latest_event": self.last_judgment_result,
            }

    def record_gpu_error(self, exc: Exception) -> None:
        """Keep the first fatal CUDA fault for this process, even if NVML still responds."""
        message = " ".join(str(exc).split())
        fatal_markers = (
            "unspecified launch failure", "illegal memory access", "device-side assert",
            "cuda error: unknown error", "cuda initialization: cuda unknown error",
            "cuda_error_launch_failed", "cuda_error_illegal_address", "cuda_error_assert",
            "cuda_error_context_is_destroyed", "gpu has fallen off the bus",
            "no cuda gpus are available",
        )
        if not any(marker in message.lower() for marker in fatal_markers):
            return
        with self.lock:
            if self.gpu_error is None:
                self.gpu_error = {
                    "message": f"{type(exc).__name__}: {message}"[:400],
                    "detected_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                }

# 全域狀態單例
server_status = ServerStatusTracker()

WITHIN_SPEC_LOGS_URL = "http://10.174.37.81/ric/within-spec-logs"


# ── 推論日誌擷取器 ──────────────────────────────────────────

_capture_lock = threading.Lock()


class _TeeStdout:
    """
    攔截 sys.stdout.write()，將 print() 輸出同時寫入當前 context 的緩衝區。
    使用 contextvars 而非 threading.local，讓 ThreadPoolExecutor worker thread
    透過 contextvars.copy_context().run(...) 提交時可繼承主 thread 的 buffer。
    其他不相關 thread (沒進入此 context 的) 不會被擷取。

    NOTE: ContextVar 綁在 instance attribute (`_capture_var`) 上，而非 module-level，
    以避開 capi_server 同時是 __main__ 與 capi_server module 兩個身分時，
    module-level 變數被建立兩份的雙重 import 問題。
    sys.stdout 是 process global，所有 module 操作的都是同一個 _TeeStdout 實例。
    """
    def __init__(self, original):
        self._original = original
        self._capture_var = contextvars.ContextVar(
            "_inference_capture_buffer", default=None
        )

    def write(self, s):
        self._original.write(s)
        if not s.strip():
            return len(s)
        buf = self._capture_var.get()
        if buf is not None:
            with _capture_lock:
                buf.append(s.rstrip("\n"))
        return len(s)

    def flush(self):
        self._original.flush()

    def __getattr__(self, name):
        return getattr(self._original, name)


class InferenceLogCapture:
    """
    Context-aware stdout 擷取器：
    攔截 sys.stdout.write()，收集當前推論的所有輸出（含主 thread 與 ThreadPoolExecutor
    worker — 前提是提交時用 contextvars.copy_context().run(...) 包裝）。
    保持原始輸出順序。

    NOTE: 直接戳 sys.stdout 上的 _capture_var 而非 cls._tee，避開 capi_server 雙重
    import (__main__ vs capi_server) 時 cls._tee = None 的陷阱。
    """

    @classmethod
    def install_tee(cls):
        """安裝 stdout 攔截器 (只需呼叫一次)"""
        if not hasattr(sys.stdout, '_capture_var'):
            sys.stdout = _TeeStdout(sys.stdout)

    @classmethod
    def start_capture(cls):
        if hasattr(sys.stdout, '_capture_var'):
            sys.stdout._capture_var.set([])

    @classmethod
    def stop_capture(cls) -> str:
        if hasattr(sys.stdout, '_capture_var'):
            buf = sys.stdout._capture_var.get() or []
            sys.stdout._capture_var.set(None)
            return "\n".join(buf)
        return ""


# ── 日誌設定 ──────────────────────────────────────────

logger = logging.getLogger("capi.server")


def _send_response(client_socket, response, request_context, kind="result"):
    """Log the send boundary; success means local socket acceptance, not client receipt."""
    payload = (response + "\r\n").encode("utf-8")
    logger.info(
        "[TCP_SEND_BEGIN] %s kind=%s bytes=%s timeout=%s",
        request_context, kind, len(payload), client_socket.gettimeout(),
    )
    started = time.monotonic()
    try:
        client_socket.sendall(payload)
    except Exception as exc:
        logger.error(
            "[TCP_SEND_FAILED] %s kind=%s bytes=%s elapsed_ms=%.1f error=%s errno=%s detail=%s",
            request_context, kind, len(payload), (time.monotonic() - started) * 1000,
            type(exc).__name__, getattr(exc, "errno", None), exc, exc_info=True,
        )
        raise
    logger.info(
        "[TCP_SEND_OK] %s kind=%s bytes=%s elapsed_ms=%.1f",
        request_context, kind, len(payload), (time.monotonic() - started) * 1000,
    )


def setup_logging(config: dict):
    """設定日誌系統"""
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    log_file = log_cfg.get("file", "")
    max_bytes = log_cfg.get("max_bytes", 10 * 1024 * 1024)
    backup_count = log_cfg.get("backup_count", 5)

    # 安裝 stdout 攔截器 (必須在 StreamHandler 建立前，才能擷取 logger 輸出)
    InferenceLogCapture.install_tee()

    # 根 logger
    root = logging.getLogger("capi")
    root.setLevel(level)
    # 關閉向 root logger 傳遞，避免第三方函式庫 (anomalib/lightning 等) 在 root
    # 掛的預設 handler 造成每條 log 印兩次
    root.propagate = False
    # 清掉舊 handler，避免重啟/重新 setup 時堆疊
    for h in list(root.handlers):
        root.removeHandler(h)

    # 格式
    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-7s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler (寫入已攔截的 sys.stdout，自動進入擷取緩衝區)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)

    # File handler
    if log_file:
        log_dir = Path(log_file).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)


# ── 協議解析 ──────────────────────────────────────────

class ProtocolError(Exception):
    """協議解析錯誤"""
    pass


def _parse_bomb_coordinates(image_prefix: str, coords_raw: str) -> Optional[Dict[str, Any]]:
    """
    解析炸彈座標字串

    格式:
        點型: (x1/y1;x2/y2;x3/y3;...)   — 多組 x/y 用分號分隔
        線型: (x1/y1/x2/y2;...)         — 每組含 4 個值，各組為獨立線段

    區分邏輯:
        每組均含 4 個值 → 線型 (line)，coordinates 每兩點為一條獨立線段
        其他 → 點型 (point)

    Returns:
        {
            "image_prefix": str,
            "defect_type": "point" | "line",
            "coordinates": [(x, y), ...]
        }
        若解析失敗返回 None
    """
    # 去除首尾括號和空白
    coords_str = coords_raw.strip()
    if coords_str.startswith("(") and coords_str.endswith(")"):
        coords_str = coords_str[1:-1]

    if not coords_str:
        return None

    # 用分號分隔各組座標
    groups = [g.strip() for g in coords_str.split(";") if g.strip()]

    if len(groups) > 1 and all(len(group.split("/")) == 4 for group in groups):
        try:
            coordinates = []
            for group in groups:
                x1, y1, x2, y2 = map(int, group.split("/"))
                coordinates.extend([(x1, y1), (x2, y2)])
            return {"image_prefix": image_prefix, "defect_type": "line", "coordinates": coordinates}
        except ValueError:
            logger.warning("炸彈座標解析失敗 (line groups): %s", coords_raw)
            return None

    if len(groups) == 1:
        # 只有一組 — 檢查是否為線型 (4 個值: x1/y1/x2/y2)
        values = groups[0].split("/")
        if len(values) == 4:
            try:
                x1, y1, x2, y2 = int(values[0]), int(values[1]), int(values[2]), int(values[3])
                return {
                    "image_prefix": image_prefix,
                    "defect_type": "line",
                    "coordinates": [(x1, y1), (x2, y2)],
                }
            except ValueError:
                logger.warning(f"炸彈座標解析失敗 (line): {coords_raw}")
                return None
        elif len(values) == 2:
            # 單一點
            try:
                x, y = int(values[0]), int(values[1])
                return {
                    "image_prefix": image_prefix,
                    "defect_type": "point",
                    "coordinates": [(x, y)],
                }
            except ValueError:
                logger.warning(f"炸彈座標解析失敗 (single point): {coords_raw}")
                return None
        else:
            logger.warning(f"炸彈座標格式不明: {coords_raw}")
            return None
    else:
        # 多組 — 點型 (每組 x/y)
        coordinates = []
        for g in groups:
            values = g.split("/")
            if len(values) == 2:
                try:
                    coordinates.append((int(values[0]), int(values[1])))
                except ValueError:
                    logger.warning(f"炸彈座標解析失敗 (point group): {g}")
                    continue
            else:
                logger.warning(f"炸彈座標格式不明 (group): {g}")
                continue

        if not coordinates:
            return None

        return {
            "image_prefix": image_prefix,
            "defect_type": "point",
            "coordinates": coordinates,
        }


_AOI_REPORT_PAYLOAD_START = re.compile(
    r"^[A-Za-z][A-Za-z0-9_]*,[A-Za-z0-9]+\("
)

_LEGACY_REQUEST_IDLE_SECONDS = 0.2
_MAX_REQUEST_BUFFER_BYTES = 1024 * 1024


def _legacy_request_ready(data: bytes) -> bool:
    """Conservative syntax check for delimiter-free clients, not a message boundary."""
    try:
        text = data.decode("utf-8").strip()
    except UnicodeDecodeError:
        return False
    if not text.startswith("AOI@"):
        return False
    fields = text[4:].split(";", 5)
    if len(fields) < 6:
        return False
    tail = fields[5]
    # Coordinates contain semicolons. Do not mistake an unfinished prefix/coordinate for a path.
    bomb = re.match(r"^[^;]*;\([^)]*\);", tail)
    if bomb:
        tail = tail[bomb.end():]
    image_dir, payload = _split_image_dir_and_aoi_report(tail.split(";"))
    first_path_field = image_dir.lstrip(";").split(";", 1)[0]
    if not first_path_field or first_path_field.startswith("(") or not re.search(r"[/\\]", first_path_field):
        return False
    if first_path_field.endswith(("/", "\\")):
        return False
    if payload:
        return re.fullmatch(
            r"(?:[A-Za-z][A-Za-z0-9_]*,[A-Za-z0-9]+\(\s*\d+\s*,\s*\d+\s*\)[ ,;\t]*)+",
            payload,
        ) is not None
    # AAPI NG requires its appended AOI records; the path alone is not the full request.
    return not (fields[2].upper().startswith("AAPI") and fields[4].upper() == "NG")


def _extract_request_frame(data: bytes) -> Tuple[Optional[bytes], bytes, str]:
    """Take one frame, keeping every byte after its delimiter or the next AOI@."""
    data = data.lstrip(b"\r\n\x00 \t")
    terminator = re.search(b"[\r\n\x00]", data)
    next_start = data.find(b"AOI@", 4 if data.startswith(b"AOI@") else 0)
    if next_start >= 0 and (terminator is None or next_start < terminator.start()):
        return data[:next_start], data[next_start:], "next_aoi"
    if terminator is not None:
        return data[:terminator.start()], data[terminator.end():], "terminator"
    return None, data, ""


def _split_image_dir_and_aoi_report(fields: List[str]) -> Tuple[str, str]:
    """Split the optional AAPI AOI payload appended after the image directory."""
    image_fields = list(fields)
    while len(image_fields) > 1 and not image_fields[0].strip():
        image_fields = image_fields[1:]

    aoi_report_payload = ""
    for index in range(1, len(image_fields)):
        if _AOI_REPORT_PAYLOAD_START.match(image_fields[index].strip()):
            aoi_report_payload = ";".join(image_fields[index:]).strip()
            image_fields = image_fields[:index]
            break

    # Empty trailing protocol fields are not part of the directory name.
    # Keep embedded path semicolons and the AOI payload unchanged.
    while len(image_fields) > 1 and not image_fields[-1].strip():
        image_fields.pop()

    return ";".join(image_fields).strip(), aoi_report_payload


def parse_request(data: str) -> Dict[str, Any]:
    """
    解析客戶端請求

    格式:
        無炸彈 (6 欄位): AOI@玻璃ID;機種ID;機台編號;解析度X,解析度Y;機檢判定;圖片目錄路徑
        有炸彈 (8 欄位): AOI@玻璃ID;機種ID;機台編號;解析度X,解析度Y;機檢判定;圖片前綴;(座標);圖片目錄路徑
        AAPI NG 可在圖片目錄後加上: ;圖片前綴,缺陷代碼(X,Y)...
        機檢判定: OK / NG / HY (畫異)

    Returns:
        {
            "glass_id": str,
            "model_id": str,
            "machine_no": str,
            "resolution": (int, int),
            "machine_judgment": str,
            "image_dir": str,
            "bomb_info": Optional[Dict],  # None 或 {image_prefix, defect_type, coordinates}
            "aoi_report_payload": str,
        }
    """
    data = data.strip()
    if not data.startswith("AOI@"):
        raise ProtocolError(f"Invalid prefix, expected 'AOI@', got: {data[:20]}")

    body = data[4:]  # 去掉 "AOI@"
    parts = body.split(";")

    if len(parts) < 6:
        raise ProtocolError(
            f"Invalid format, expected >=6 fields separated by ';', got {len(parts)}: {data[:100]}"
        )

    # 解析解析度
    try:
        res_parts = parts[3].split(",")
        resolution = (int(res_parts[0]), int(res_parts[1]))
    except (ValueError, IndexError):
        raise ProtocolError(f"Invalid resolution format: {parts[3]}")

    bomb_info = None
    image_fields = parts[5:]

    # 判斷是否包含炸彈資訊 (8 欄位)
    # 由於炸彈座標內部也包含 ';' (例如 `(350/174;1465/363)`), split(";") 會把座標切碎。
    # 找出第一個結束括號，後面依序是圖片路徑與可選的 AAPI AOI 座標串。
    bomb_coords_end = None
    if len(parts) >= 8 and parts[6].strip().startswith("("):
        bomb_coords_end = next(
            (
                index
                for index in range(6, len(parts))
                if parts[index].strip().endswith(")")
            ),
            None,
        )

    if bomb_coords_end is not None and bomb_coords_end + 1 < len(parts):
        bomb_image_prefix = parts[5].strip()
        bomb_coords_raw = ";".join(parts[6:bomb_coords_end + 1]).strip()
        image_fields = parts[bomb_coords_end + 1:]

        bomb_info = _parse_bomb_coordinates(bomb_image_prefix, bomb_coords_raw)
        if bomb_info:
            logger.info(
                f"💣 協議炸彈資料: prefix={bomb_info['image_prefix']} "
                f"type={bomb_info['defect_type']} "
                f"coords={bomb_info['coordinates']}"
            )
    image_dir, aoi_report_payload = _split_image_dir_and_aoi_report(image_fields)

    return {
        "glass_id": parts[0],
        "model_id": parts[1],
        "machine_no": parts[2],
        "resolution": resolution,
        "machine_judgment": parts[4],
        "image_dir": image_dir,
        "bomb_info": bomb_info,
        "aoi_report_payload": aoi_report_payload,
    }


def build_response(
    glass_id: str,
    model_id: str,
    machine_no: str,
    machine_judgment: str,
    ai_judgment: str,
) -> str:
    """
    組裝回覆字串

    格式: AOI@玻璃ID;機種ID;機台編號;機檢判定;AI判定
    """
    return f"AOI@{glass_id};{model_id};{machine_no};{machine_judgment};{ai_judgment}"


def resolve_front_judgment(parsed, results, ai_judgment, ng_details, passthrough_defects,
                           evaluate_within_spec):
    """Resolve front defects before merging the independently inspected CSJBL points."""
    original_judgment = ai_judgment
    front_details = json.loads(ng_details)
    within_spec_info = None
    if ai_judgment.startswith("NG"):
        if _has_white_frame_ng(results):
            logger.info(
                "[WHITE_FRAME] Glass=%s formal NG bypasses within-spec OK-i conversion",
                parsed.get("glass_id", ""),
            )
        else:
            within_spec_info = evaluate_within_spec()
            if within_spec_info and within_spec_info.get("converted"):
                ai_judgment = "OK-i"
            if within_spec_info:
                logger.info(
                    "[WITHIN_SPEC_INFERENCE] Glass=%s 一般缺陷規格內檢查，結果=%s: %s",
                    parsed.get("glass_id", ""), within_spec_info.get("status", "unknown"),
                    within_spec_info.get("reason", ""),
                )

    within_spec_passed = bool(within_spec_info and within_spec_info.get("converted"))
    front_decision = {
        "original_judgment": original_judgment,
        "judgment": ai_judgment,
        "within_spec_passed": within_spec_passed,
        "resolved_ng_details": front_details if within_spec_passed else [],
    }
    parsed["front_decision"] = front_decision
    parsed["aoi_passthrough_records"] = [
        f"{d.defect_code}{d.product_x:05d}{d.product_y:05d}{d.image_prefix}"
        for d in passthrough_defects
    ]
    if within_spec_info:
        detail = within_spec_info.setdefault("detail", {})
        detail["front_decision"] = front_decision
        if passthrough_defects:
            within_spec_info["scope"] = "front"
            detail.setdefault("inference_auto_decision", {}).update(
                scope="front", front_within_spec_passed=within_spec_passed,
                converted_to_ok_i=False,
            )

    # Keep the original evidence; resolved front defects are tracked separately.
    details = front_details + [{
        "image": d.image_prefix, "type": "aoi_passthrough", "defect_code": d.defect_code,
        "product_x": d.product_x, "product_y": d.product_y,
    } for d in passthrough_defects]
    if passthrough_defects:
        if not ai_judgment.startswith("ERR"):
            ai_judgment = "NG"
        logger.info(
            "[AOI_PASSTHROUGH] Glass=%s records=%s; front=%s; pending independent side decision",
            parsed.get("glass_id", ""), ",".join(parsed["aoi_passthrough_records"]),
            front_decision["judgment"],
        )
    return ai_judgment, json.dumps(details, ensure_ascii=False), within_spec_info


def apply_side_white_inference(parsed, results, ai_judgment, ng_details, aoi_report, config,
                               output_dir, context=None, *, coords=None):
    """Inspect once before replying; background persistence reuses this exact evidence."""
    from capi_side_white import inspect_side_white_folder, prepare_aoi_context, snapshot_context
    from capi_side_report import csjbl_points, side_inference_decision, remaining_csjbl_records

    if not getattr(config, "side_white_detection_enabled", False):
        return ai_judgment
    coords = _serialize_aoi_machine_coords(aoi_report) if coords is None else coords
    if not csjbl_points(coords, ng_details)[0]:
        return ai_judgment
    rotate = bool(getattr(config, "inference_rotate_180_enabled", False))
    try:
        context = prepare_aoi_context(
            context if context is not None else snapshot_context(config, None, parsed),
            coords, ng_details, results_to_db_data(results, {}), rotate_180=rotate, formal_results=results,
        )
        payload = inspect_side_white_folder(
            Path(parsed["image_dir"]), output_dir, rotate_180=rotate,
            params=getattr(config, "side_white_detection_params", None), context=context,
        )
        if "front_decision" in parsed:
            payload["front_decision"] = parsed["front_decision"]
        decision = side_inference_decision({"payload": payload, "status": payload["status"],
                                            "ai_judgment": ai_judgment, "ng_details": ng_details,
                                            "aoi_machine_coords": coords})
    except Exception as exc:
        logger.warning("[SIDE_WHITE_INFERENCE] 側拍檢查失敗，保留原判定 %s: %s", ai_judgment, exc, exc_info=True)
        payload = {"status": "ERROR", "candidates": [], "artifacts": {}, "reason": str(exc)}
        decision = {"converted": False, "original_judgment": ai_judgment,
                    "final_judgment": ai_judgment, "reason": f"側拍檢查失敗，保留原判定：{exc}", "points": []}
        if "front_decision" in parsed:
            payload["front_decision"] = parsed["front_decision"]
    payload["shadow_only"] = False
    payload["inference_decision"] = decision
    parsed["_side_white_payload"] = payload
    parsed["_side_white_output_dir"] = str(Path(output_dir).resolve()) if payload.get("artifacts") else ""
    parsed["aoi_passthrough_records"] = remaining_csjbl_records(
        parsed.get("aoi_passthrough_records", []), decision["points"],
    )
    logger.info("[SIDE_WHITE_INFERENCE] Glass=%s 原始 AI=%s，最終判定 %s；%s",
                parsed.get("glass_id", ""), ai_judgment, decision["final_judgment"], decision["reason"])
    return decision["final_judgment"]


def build_legacy_response(
    parsed: Optional[Dict[str, Any]],
    ai_judgment: str,
) -> str:
    response_ai_judgment = "OK" if ai_judgment in ("OK-i", "OK-s") else (ai_judgment or "ERR:UNKNOWN")
    if not parsed:
        return f"AOI@;;;;{response_ai_judgment}"
    return build_response(
        str(parsed.get("glass_id", "") or ""),
        str(parsed.get("model_id", "") or ""),
        str(parsed.get("machine_no", "") or ""),
        str(parsed.get("machine_judgment", "") or ""),
        response_ai_judgment,
    )


def _image_prefix_for_report(image_name: str) -> str:
    return source_image_prefix(image_name)


_REPORT_SCREEN_PREFIXES = ("W0F00010", "PWM00000", "B8F00000") + CANONICAL_IMAGE_PREFIXES

_IMAGE_ABNORMAL_SCREEN_FIELDS = (
    ("STANDARD", "image_abnormal_standard_mean_lower", "image_abnormal_standard_mean_upper"),
    ("U0F00000", "image_abnormal_u0f00000_mean_lower", "image_abnormal_u0f00000_mean_upper"),
    ("WGF50500", "image_abnormal_wgf50500_mean_lower", "image_abnormal_wgf50500_mean_upper"),
    ("W0F00010", "image_abnormal_w0f00010_mean_lower", "image_abnormal_w0f00010_mean_upper"),
    ("PWM00000", "image_abnormal_pwm00000_mean_lower", "image_abnormal_pwm00000_mean_upper"),
    ("G0F00000", "image_abnormal_g0f00000_mean_lower", "image_abnormal_g0f00000_mean_upper"),
    ("R0F00000", "image_abnormal_r0f00000_mean_lower", "image_abnormal_r0f00000_mean_upper"),
    ("W0F00000", "image_abnormal_w0f00000_mean_lower", "image_abnormal_w0f00000_mean_upper"),
    ("B0F00000", "image_abnormal_b0f00000_mean_lower", "image_abnormal_b0f00000_mean_upper"),
)


def _screen_prefix_from_text(value: str) -> str:
    upper_value = str(value or "").upper()
    for prefix in _REPORT_SCREEN_PREFIXES:
        if prefix in upper_value:
            return "B0F00000" if prefix == "B8F00000" else prefix
    return ""


def _image_abnormal_screen_from_filename(filename: str) -> str:
    image_prefix = canonical_image_prefix(filename)
    for screen, _lower_field, _upper_field in _IMAGE_ABNORMAL_SCREEN_FIELDS:
        if image_prefix == screen:
            return screen
    return ""


def _image_abnormal_screen_name(
    parsed: Optional[Dict[str, Any]],
    ai_judgment: str = "",
) -> str:
    judgment_screen = _screen_prefix_from_text(str(ai_judgment or ""))
    if judgment_screen:
        return judgment_screen

    parsed = parsed or {}

    bomb_info = parsed.get("bomb_info") or {}
    screen = _screen_prefix_from_text(bomb_info.get("image_prefix", ""))
    if screen:
        return screen

    image_dir = str(parsed.get("image_dir", "") or "")
    screen = _screen_prefix_from_text(image_dir)
    if screen:
        return screen

    try:
        path = Path(image_dir)
        if path.is_file():
            candidates = [path]
        elif path.is_dir():
            candidates = list(path.iterdir())
        else:
            candidates = []
    except Exception:
        candidates = []

    screens = {
        screen
        for candidate in candidates
        for screen in [_screen_prefix_from_text(candidate.name)]
        if screen
    }
    if len(screens) == 1:
        return next(iter(screens))
    return "W0F00000"


def _image_gray(image: Any) -> np.ndarray:
    if image is None or image.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if len(image.shape) == 2:
        return image
    return image.reshape(image.shape[0], image.shape[1])


def _rect_polygon_from_bbox(bbox: Optional[Tuple[int, int, int, int]]) -> Optional[np.ndarray]:
    if not bbox:
        return None
    x1, y1, x2, y2 = [int(v) for v in bbox]
    if x2 <= x1 or y2 <= y1:
        return None
    return np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.float32,
    )


def _image_abnormal_preprocess_config(
    config: CAPIConfig,
    product_resolution: Optional[Tuple[int, int]] = None,
    rotate_180: bool = False,
    station_profile: str = "capi",
) -> PreprocessConfig:
    if product_resolution is None:
        product_resolution = resolve_product_resolution(
            getattr(config, "machine_id", ""),
            getattr(config, "model_resolution_map", None),
        )
    return PreprocessConfig(
        **panel_boundary_config_for_station(station_profile),
        tile_size=int(getattr(config, "tile_size", 512)),
        tile_stride=int(getattr(config, "tile_stride", 512)),
        otsu_offset=int(getattr(config, "otsu_offset", 5)),
        enable_panel_polygon=bool(getattr(config, "enable_panel_polygon", True)),
        image_preprocess_pipeline=getattr(config, "image_preprocess_pipeline", []) or [],
        image_preprocess_pipelines=getattr(config, "image_preprocess_pipelines", {}) or {},
        preprocess_after_tiling=getattr(config, "preprocess_after_tiling", False),
        generate_grid_tiles=False,
        product_resolution=product_resolution,
        rotate_180=rotate_180,
    )


def _detect_image_abnormal_product_polygon(
    image: Any,
    pre_cfg: PreprocessConfig,
) -> Tuple[Optional[np.ndarray], str]:
    bbox, polygon = detect_panel_geometry(image, pre_cfg)
    if polygon is not None:
        return np.asarray(polygon, dtype=np.float32), "polygon"
    rect_polygon = _rect_polygon_from_bbox(bbox)
    if rect_polygon is not None:
        return rect_polygon, "bbox"
    return None, "full_image"


def _image_mean_brightness(
    image: Any,
    product_polygon: Optional[np.ndarray] = None,
    source: str = "full_image",
) -> Tuple[float, str, int]:
    gray = _image_gray(image)
    if gray.size == 0:
        return 0.0, "empty", 0

    if product_polygon is not None:
        polygon = np.asarray(product_polygon, dtype=np.float32).reshape(-1, 2)
        if polygon.shape[0] >= 3:
            mask = np.zeros(gray.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 255)
            values = gray[mask > 0]
            if values.size > 0:
                return float(values.mean()), source, int(values.size)

    return float(gray.mean()), "full_image", int(gray.size)


def _image_abnormal_latest_key(image_path: Path) -> Tuple[float, str]:
    try:
        modified_at = image_path.stat().st_mtime
    except OSError:
        modified_at = 0.0
    return modified_at, image_path.name


def _image_abnormal_screen_path_map(
    candidates: List[Path],
    image_prefix_resolver: Optional[Callable[[str], str]] = None,
) -> Dict[str, Path]:
    by_screen: Dict[str, Path] = {}
    for image_path in candidates:
        screen = (
            image_prefix_resolver(image_path.name)
            if image_prefix_resolver is not None
            else _image_abnormal_screen_from_filename(image_path.name)
        )
        if not screen:
            continue
        current = by_screen.get(screen)
        if current is None or _image_abnormal_latest_key(image_path) > _image_abnormal_latest_key(current):
            by_screen[screen] = image_path
    return by_screen


def _image_abnormal_reference_polygon(
    screen_paths: Dict[str, Path],
    pre_cfg: PreprocessConfig,
    image_cache: Dict[str, Any],
    boundary_reference_priority: Optional[Tuple[str, ...]] = None,
) -> Tuple[Optional[np.ndarray], str, Optional[Tuple[int, int]]]:
    for screen in boundary_reference_priority or BOUNDARY_REFERENCE_PRIORITY:
        image_path = screen_paths.get(screen)
        if not image_path:
            continue
        cache_key = str(image_path)
        image = image_cache.get(cache_key)
        if image is None:
            image = read_detection_image(image_path, cv2.IMREAD_UNCHANGED, pre_cfg.rotate_180)
            image_cache[cache_key] = image
        if image is None:
            continue
        polygon, source = _detect_image_abnormal_product_polygon(image, pre_cfg)
        if polygon is not None:
            return polygon, f"reference_{screen}_{source}", image.shape[:2]
    return None, "full_image", None


def _image_abnormal_limits(config: CAPIConfig) -> Dict[str, Tuple[int, int]]:
    return {
        screen: (
            int(getattr(config, lower_field)),
            int(getattr(config, upper_field)),
        )
        for screen, lower_field, upper_field in _IMAGE_ABNORMAL_SCREEN_FIELDS
    }


def check_image_abnormal_precheck(
    panel_dir: Path,
    config: CAPIConfig,
    image_files: Optional[List[Path]] = None,
    report_prefixes: Optional[List[str]] = None,
    product_resolution: Optional[Tuple[int, int]] = None,
    rotate_180: bool = False,
    image_prefix_resolver: Optional[Callable[[str], str]] = None,
    screen_alias_resolver: Optional[Callable[[str], str]] = None,
    boundary_reference_priority: Optional[Tuple[str, ...]] = None,
    station_profile: str = "capi",
) -> Optional[Dict[str, Any]]:
    if not getattr(config, "image_abnormal_detection_enabled", False):
        return None

    limits = _image_abnormal_limits(config)
    if station_profile == "aapi":
        # This split preserves CAPI's existing U0F brightness check; it must
        # not enable a new screen check on existing AAPI deployments.
        limits.pop("U0F00000", None)
    requested_screens = {}
    for source_prefix in report_prefixes or []:
        screen = (
            screen_alias_resolver(source_prefix)
            if screen_alias_resolver is not None
            else source_prefix
        )
        if screen in limits:
            requested_screens[source_prefix] = screen
    if not requested_screens:
        logger.info("畫異預檢: AOI Report 無需檢查的畫面前綴，跳過")
        return None

    try:
        candidates = list(image_files) if image_files is not None else list(Path(panel_dir).iterdir())
    except Exception as exc:
        logger.warning("畫異預檢無法列出圖片 (%s): %s", panel_dir, exc)
        return None

    image_cache: Dict[str, Any] = {}
    pre_cfg = _image_abnormal_preprocess_config(
        config, product_resolution, rotate_180, station_profile,
    )
    screen_paths = _image_abnormal_screen_path_map(
        candidates,
        image_prefix_resolver=image_prefix_resolver,
    )
    reference_polygon, reference_source, reference_shape = _image_abnormal_reference_polygon(
        screen_paths,
        pre_cfg,
        image_cache,
        boundary_reference_priority=boundary_reference_priority,
    )
    checked_prefixes = set()
    logger.info(
        "畫異預檢: AOI Report 涉及 %d 種可檢查畫面前綴 [%s]",
        len(requested_screens),
        ", ".join(
            sorted(
                source if source == screen else f"{source}->{screen}"
                for source, screen in requested_screens.items()
            )
        ),
    )
    for source_prefix in sorted(requested_screens):
        screen = requested_screens[source_prefix]
        image_path = screen_paths.get(source_prefix)
        if not image_path:
            continue
        checked_prefixes.add(source_prefix)

        cache_key = str(image_path)
        image = image_cache.get(cache_key)
        if image is None:
            image = read_detection_image(image_path, cv2.IMREAD_UNCHANGED, pre_cfg.rotate_180)
            image_cache[cache_key] = image
        if image is None:
            logger.warning("畫異預檢無法讀取圖片: %s", image_path)
            continue

        product_polygon = reference_polygon
        mean_source = reference_source
        if product_polygon is None or reference_shape != image.shape[:2]:
            product_polygon, mean_source = _detect_image_abnormal_product_polygon(image, pre_cfg)

        mean_brightness, mean_source, mean_pixels = _image_mean_brightness(
            image,
            product_polygon,
            mean_source,
        )
        lower, upper = limits[screen]
        detail = (
            f"Mean:{mean_brightness:.3f}"
            f"(range={lower}-{upper}, source={mean_source}, pixels={mean_pixels})"
        )
        if mean_brightness < lower or mean_brightness > upper:
            logger.warning("[IMAGE_ABNORMAL] %s: %s", image_path.name, detail)
            return {
                "screen": screen,
                "image_name": image_path.name,
                "mean_brightness": mean_brightness,
                "mean_source": mean_source,
                "mean_pixels": mean_pixels,
                "lower": lower,
                "upper": upper,
                "detail": detail,
            }

        logger.info("[IMAGE_ABNORMAL OK] %s: %s", image_path.name, detail)

    missing_prefixes = set(requested_screens) - checked_prefixes
    if missing_prefixes:
        logger.warning(
            "畫異預檢: AOI Report 涉及但資料夾找不到對應圖片 [%s]",
            ", ".join(sorted(missing_prefixes)),
        )

    return None


# Client accepts at most 80 coordinates; keep a safety margin.
QJPG_MAX_DEFECT_RECORDS = 60


def _format_report_coord(value: int) -> str:
    return f"{max(0, min(99999, int(round(value)))):05d}"


def _image_to_product_coords(
    image_x: int,
    image_y: int,
    raw_bounds: Optional[Tuple[int, int, int, int]],
    product_resolution: Optional[Tuple[int, int]],
    panel_polygon: Optional[np.ndarray] = None,
) -> Tuple[int, int]:
    if not raw_bounds:
        return int(image_x), int(image_y)

    product_w, product_h = product_resolution or (0, 0)
    if product_w <= 0 or product_h <= 0:
        return int(image_x), int(image_y)

    return map_image_coord_to_product(
        image_x, image_y, raw_bounds, (product_w, product_h), panel_polygon,
    )


def _report_defect_code(config: Optional[CAPIConfig], defect_kind: str) -> str:
    if defect_kind == "image_abnormal":
        fallback = "PCO05"
        value = getattr(config, "report_image_abnormal_defect_code", fallback)
    elif defect_kind == "bomb":
        fallback = "PCDK3"
        value = getattr(config, "report_bomb_defect_code", fallback)
    elif defect_kind == "white":
        fallback = "PTMD6"
        value = getattr(config, "report_white_dot_defect_code", fallback)
    elif defect_kind == "black":
        fallback = "PCDK2"
        value = getattr(config, "report_black_dot_defect_code", fallback)
    else:
        fallback = getattr(config, "report_black_dot_defect_code", "PCDK2")
        value = getattr(config, "report_unknown_dot_defect_code", fallback)
    return str(value or fallback).strip() or fallback


def _tile_report_defect_kind(tile: Any, image_prefix: str) -> str:
    if getattr(tile, "is_bomb", False):
        return "bomb"
    if getattr(tile, "is_bright_spot_detection", False):
        return "white"
    if image_prefix.upper().startswith("B0F"):
        return "white"
    return "black"


def _is_reportable_tile(tile: Any) -> bool:
    if getattr(tile, "is_bomb", False):
        return not getattr(tile, "is_aoi_coord_below_threshold", False)
    return not (
        getattr(tile, "is_suspected_dust_or_scratch", False)
        or getattr(tile, "is_in_exclude_zone", False)
        or getattr(tile, "scratch_filtered", False)
        or getattr(tile, "is_aoi_coord_below_threshold", False)
    )


def _is_reportable_edge_defect(edge: Any) -> bool:
    if getattr(edge, "is_bomb", False):
        return not getattr(edge, "is_cv_ok", False)
    return not (
        getattr(edge, "is_suspected_dust_or_scratch", False)
        or getattr(edge, "is_cv_ok", False)
    )


def _white_frame_payload(result: ImageResult) -> Dict[str, Any]:
    payload = getattr(result, "white_frame_result", None)
    return payload if isinstance(payload, dict) else {}


def _is_white_frame_ng(result: ImageResult) -> bool:
    return str(_white_frame_payload(result).get("status", "")).upper() == "NG"


def _has_white_frame_ng(results: List[ImageResult]) -> bool:
    """Keep formal frame CV NG out of OK-i conversion."""
    return any(_is_white_frame_ng(result) for result in (results or []))


def _iter_white_frame_gaps(result: ImageResult, *, bombs: bool = False):
    payload = _white_frame_payload(result)
    gap_key = "bomb_gaps" if bombs else "gaps"
    sides = payload.get("sides", {})
    if not isinstance(sides, dict):
        return
    for side in ("top", "right", "bottom", "left"):
        side_result = sides.get(side, {})
        if not isinstance(side_result, dict):
            continue
        for gap in side_result.get(gap_key, []) or []:
            if not isinstance(gap, dict):
                continue
            try:
                image_x = int(gap["center_x"])
                image_y = int(gap["center_y"])
            except (KeyError, TypeError, ValueError):
                continue
            yield side, gap, image_x, image_y
    for tile in payload.get("aoi_tiles", []):
        if bombs or tile.get("status") == "NG":
            for gap in tile.get(gap_key, []):
                yield tile["side"], gap, int(gap["center_x"]), int(gap["center_y"])


def _format_qjpg_defect_record(
    defect_code: str,
    image_x: int,
    image_y: int,
    image_prefix: str,
    raw_bounds: Optional[Tuple[int, int, int, int]],
    product_resolution: Optional[Tuple[int, int]],
    panel_polygon: Optional[np.ndarray] = None,
    alignment: Optional[AlignedCrop] = None,
) -> str:
    if alignment is not None:
        product_x, product_y = alignment.panel.image_to_product((image_x, image_y))
        product_x, product_y = (int(round(v)) for v in (product_x, product_y))
    else:
        product_x, product_y = _image_to_product_coords(image_x, image_y, raw_bounds, product_resolution, panel_polygon)
    return _format_qjpg_product_defect_record(
        defect_code,
        product_x,
        product_y,
        image_prefix,
    )


def _format_qjpg_product_defect_record(
    defect_code: str,
    product_x: int,
    product_y: int,
    image_prefix: str,
) -> str:
    return (
        f"{defect_code}"
        f"{_format_report_coord(product_x)}"
        f"{_format_report_coord(product_y)}"
        f"{image_prefix}"
    )


def _tile_real_defect_points(tile: TileInfo) -> List[Tuple[int, int]]:
    """Return two-stage features or multiple REAL region peaks in image coordinates."""
    bomb_remaining_points = getattr(tile, "bomb_remaining_points", None)
    if bomb_remaining_points is not None:
        return list(bomb_remaining_points)
    features = getattr(tile, "dust_two_stage_features", None)
    two_stage = isinstance(features, (list, tuple)) and bool(features)
    if not two_stage:
        features = getattr(tile, "dust_region_details", None)
    if not isinstance(features, (list, tuple)):
        return []

    source_image = getattr(tile, "image" if two_stage else "dust_heatmap_binary", None)
    source_h = int(source_image.shape[0]) if getattr(source_image, "ndim", 0) >= 2 else int(tile.height)
    source_w = int(source_image.shape[1]) if getattr(source_image, "ndim", 0) >= 2 else int(tile.width)
    source_h = max(1, source_h)
    source_w = max(1, source_w)
    tile_h = max(1, int(tile.height))
    tile_w = max(1, int(tile.width))

    ranked_points = []
    for index, feature in enumerate(features):
        if not isinstance(feature, dict):
            continue
        if "is_dust" not in feature or bool(feature.get("is_dust")):
            continue
        position = feature.get("abs_pos" if two_stage else "peak_yx")
        if not isinstance(position, (list, tuple)) or len(position) < 2:
            continue
        source_x, source_y = (position[0], position[1]) if two_stage else (position[1], position[0])
        try:
            local_x = int(round(float(source_x) * tile_w / source_w))
            local_y = int(round(float(source_y) * tile_h / source_h))
            rank = -int(feature.get("area", 0)) if two_stage else -float(feature.get("max_score", 0.0))
        except (TypeError, ValueError, OverflowError):
            continue
        local_x = max(0, min(tile_w - 1, local_x))
        local_y = max(0, min(tile_h - 1, local_y))
        ranked_points.append(
            (rank, index, *tile_image_pixel(tile, local_x, local_y))
        )

    points = []
    seen = set()
    for _rank, _index, image_x, image_y in sorted(ranked_points):
        point = (image_x, image_y)
        if point in seen:
            continue
        seen.add(point)
        points.append(point)
    if not two_stage and len(points) < 2:
        # Keep the existing AOI representative-point selection for a single region.
        return []
    return points


def _iter_qjpg_defect_records(
    results: List[ImageResult],
    product_resolution: Optional[Tuple[int, int]],
    config: Optional[CAPIConfig],
    bomb_only: bool = False,
) -> List[str]:
    records: List[str] = []
    for result in results or []:
        image_prefix = (
            str(getattr(result, "report_image_prefix", "") or "").strip()
            or _image_prefix_for_report(result.image_path.name)
        )
        raw_bounds = getattr(result, "raw_bounds", None) or getattr(result, "otsu_bounds", None)
        panel_polygon = getattr(result, "panel_polygon", None)

        for _side, gap, _image_x, _image_y in _iter_white_frame_gaps(result, bombs=True):
            records.append(_format_qjpg_product_defect_record(
                _report_defect_code(config, "bomb"), gap["product_x"], gap["product_y"], "WHITEFRA",
            ))

        if _is_white_frame_ng(result) and not bomb_only:
            for _side, _gap, image_x, image_y in _iter_white_frame_gaps(result):
                records.append(
                    _format_qjpg_defect_record(
                        _report_defect_code(config, "white"),
                        image_x,
                        image_y,
                        "WHITEFRA",
                        raw_bounds,
                        product_resolution,
                        panel_polygon,
                    )
                )

        for tile, _score, _anomaly_map in getattr(result, "anomaly_tiles", []) or []:
            # 半黑半白畫面（BWFHALF0/WBFHALF0）：照搬 AOI 原代碼；
            # NG 報白點重心，OK 透傳 AOI 原座標回 Testing。
            if getattr(tile, "is_half_spot_detection", False):
                aoi_code = (
                    str(getattr(tile, "aoi_defect_code", "") or "").strip()
                    or _report_defect_code(config, "white")
                )
                if not bomb_only and _is_reportable_tile(tile):
                    if getattr(tile, "anomaly_peak_x", -1) >= 0 and getattr(tile, "anomaly_peak_y", -1) >= 0:
                        image_x, image_y = int(tile.anomaly_peak_x), int(tile.anomaly_peak_y)
                    else:
                        image_x, image_y = tile.center
                    records.append(
                        _format_qjpg_defect_record(
                            aoi_code, image_x, image_y, image_prefix,
                            raw_bounds, product_resolution, panel_polygon,
                        )
                    )
                elif getattr(tile, "aoi_product_x", -1) >= 0 and getattr(tile, "aoi_product_y", -1) >= 0:
                    records.append(
                        _format_qjpg_product_defect_record(
                            aoi_code,
                            int(tile.aoi_product_x),
                            int(tile.aoi_product_y),
                            image_prefix,
                        )
                    )
                continue
            if not _is_reportable_tile(tile):
                continue
            if bomb_only and not getattr(tile, "is_bomb", False):
                continue
            defect_kind = _tile_report_defect_kind(tile, image_prefix)
            defect_code = _report_defect_code(config, defect_kind)
            real_feature_points = (
                []
                if getattr(tile, "is_bomb", False)
                else _tile_real_defect_points(tile)
            )
            if real_feature_points:
                records.extend(
                    _format_qjpg_defect_record(
                        defect_code,
                        image_x,
                        image_y,
                        image_prefix,
                        raw_bounds,
                        product_resolution,
                        panel_polygon,
                        getattr(tile, "alignment", None),
                    )
                    for image_x, image_y in real_feature_points
                )
                continue
            if (
                (
                    getattr(tile, "anomaly_peak_source", "") == "aoi_report_fallback"
                    or (
                        getattr(tile, "is_bomb", False)
                        and getattr(tile, "is_aoi_coord_tile", False)
                        # AOI-matched bombs must use the product coordinate that
                        # passed matching, not a displaced heatmap peak. A core-only
                        # match may belong to a neighboring bomb, so keep its peak.
                        and getattr(tile, "anomaly_peak_source", "") != "bomb_region"
                    )
                )
                and getattr(tile, "aoi_product_x", -1) >= 0
                and getattr(tile, "aoi_product_y", -1) >= 0
            ):
                records.append(
                    _format_qjpg_product_defect_record(
                        defect_code,
                        int(tile.aoi_product_x),
                        int(tile.aoi_product_y),
                        image_prefix,
                    )
                )
            else:
                if getattr(tile, "anomaly_peak_x", -1) >= 0 and getattr(tile, "anomaly_peak_y", -1) >= 0:
                    image_x, image_y = int(tile.anomaly_peak_x), int(tile.anomaly_peak_y)
                else:
                    image_x, image_y = tile.center
                records.append(
                    _format_qjpg_defect_record(
                        defect_code,
                        image_x,
                        image_y,
                        image_prefix,
                        raw_bounds,
                        product_resolution,
                        panel_polygon,
                        getattr(tile, "alignment", None),
                    )
                )

        for edge in getattr(result, "edge_defects", []) or []:
            if not _is_reportable_edge_defect(edge):
                continue
            if bomb_only and not getattr(edge, "is_bomb", False):
                continue
            center = getattr(edge, "center", (0, 0))
            defect_kind = "bomb" if getattr(edge, "is_bomb", False) else "unknown"
            records.append(
                _format_qjpg_defect_record(
                    _report_defect_code(config, defect_kind),
                    int(center[0]),
                    int(center[1]),
                    image_prefix,
                    raw_bounds,
                    product_resolution,
                    panel_polygon,
                )
            )

    return records


def _first_mark_text(results: List[ImageResult]) -> str:
    for result in results or []:
        mark_text = str(getattr(result, "mark_text", "") or "").strip()
        if mark_text:
            return mark_text
    return ""


def build_qjpg_response(
    parsed: Optional[Dict[str, Any]],
    ai_judgment: str,
    results: Optional[List[ImageResult]] = None,
    config: Optional[CAPIConfig] = None,
) -> str:
    glass_id = str((parsed or {}).get("glass_id", "") or "")
    # CarUX 廠別推理時已採用 Client 解析度，回覆座標沿用同一把尺。
    product_resolution = (
        (parsed or {}).get("_resolved_product_resolution")
        or resolve_product_resolution(
            (parsed or {}).get("model_id") or getattr(config, "machine_id", ""),
            getattr(config, "model_resolution_map", None),
        )
    )
    detected_mark_text = _first_mark_text(results or [])
    mark_status = "OK" if detected_mark_text else "NG"
    mark_text = detected_mark_text or "00"
    records = _iter_qjpg_defect_records(
        results or [],
        product_resolution,
        config,
        bomb_only=(ai_judgment in ("OK", "OK-i", "OK-s")
                   or (parsed or {}).get("front_decision", {}).get("judgment") in ("OK", "OK-i")),
    )
    if not ai_judgment.startswith("ERR:"):
        records.extend((parsed or {}).get("aoi_passthrough_records", []))
    if len(records) > QJPG_MAX_DEFECT_RECORDS:
        logger.warning(
            "[QJPG_RECORD_LIMIT] Glass=%s records=%d limit=%d -> truncated",
            glass_id, len(records), QJPG_MAX_DEFECT_RECORDS,
        )
        records = records[:QJPG_MAX_DEFECT_RECORDS]

    if ai_judgment.startswith("ERR:HY"):
        defect_field = "NG" + _format_qjpg_defect_record(
            _report_defect_code(config, "image_abnormal"),
            0,
            0,
            _image_abnormal_screen_name(parsed, ai_judgment),
            None,
            product_resolution,
        )
    elif records:
        defect_field = "NG" + "".join(records)
    elif ai_judgment in ("OK-i", "OK-s"):
        defect_field = "OK"
    elif ai_judgment == "OK":
        defect_field = "OK"
    elif ai_judgment.startswith("NG"):
        defect_field = "NG"
    else:
        defect_field = ai_judgment or "ERR:UNKNOWN"

    return f"@QJPG-{glass_id};{mark_status};{mark_text};{defect_field},"


def build_dual_protocol_response(
    parsed: Optional[Dict[str, Any]],
    ai_judgment: str,
    results: Optional[List[ImageResult]] = None,
    config: Optional[CAPIConfig] = None,
) -> str:
    return "\r\n".join([
        build_legacy_response(parsed, ai_judgment),
        build_qjpg_response(parsed, ai_judgment, results, config),
    ])


def _response_log_text(response: str) -> str:
    return response.replace("\r\n", " | ")


def resolve_unc_path(unc_path: str, path_mapping: Dict[str, str]) -> str:
    """
    將 Windows UNC 路徑轉換為 Linux 路徑

    Args:
        unc_path: Windows UNC 路徑 (e.g. \\\\192.168.2.101\\d\\folder\\...)
        path_mapping: UNC 前綴 → Linux 路徑的映射表

    Returns:
        Linux 路徑
    """
    # 正規化: 統一使用 \\ 作為分隔符
    normalized = unc_path.replace("/", "\\")

    for unc_prefix, linux_prefix in path_mapping.items():
        # 正規化 prefix
        norm_prefix = unc_prefix.replace("/", "\\")
        if normalized.lower().startswith(norm_prefix.lower()):
            remainder = normalized[len(norm_prefix):]
            # 轉換分隔符
            remainder = remainder.replace("\\", "/")
            result = linux_prefix.rstrip("/") + remainder
            return result

    # 如果沒有匹配的映射，嘗試直接使用 (可能已經是 Linux 路徑)
    return unc_path.replace("\\", "/")


def resolve_panel_image_directory(
    requested_dir: str, path_mapping: Dict[str, str],
) -> Tuple[str, Path]:
    """Prefer the requested folder, then day + 1 and day - 1 if it is missing.

    Return the selected client path as well as its mapped filesystem path so
    inference, saved records and background image reads use the same directory.
    """
    panel_dir = Path(resolve_unc_path(requested_dir, path_mapping))
    if panel_dir.exists():
        return requested_dir, panel_dir

    match = re.search(r"(?:^|[\\/])([0-9]{8})[\\/][^\\/]+[\\/]*$", requested_dir)
    if match is None:
        return requested_dir, panel_dir
    try:
        requested_date = datetime.strptime(match.group(1), "%Y%m%d")
    except ValueError:
        return requested_dir, panel_dir

    for day_offset in (1, -1):
        try:
            candidate_date = requested_date + timedelta(days=day_offset)
        except OverflowError:
            continue
        candidate_dir = (
            requested_dir[:match.start(1)]
            + candidate_date.strftime("%Y%m%d")
            + requested_dir[match.end(1):]
        )
        candidate_panel_dir = Path(resolve_unc_path(candidate_dir, path_mapping))
        # A mapping must not turn the fallback into a different machine/model/panel.
        if (
            candidate_panel_dir.parent.parent == panel_dir.parent.parent
            and candidate_panel_dir.name == panel_dir.name
            and candidate_panel_dir != panel_dir
            and candidate_panel_dir.is_dir()
        ):
            logger.warning(
                "[IMAGE_DATE_FALLBACK] Requested=%s Resolved=%s (date %+d day)",
                panel_dir, candidate_panel_dir, day_offset,
            )
            return candidate_dir, candidate_panel_dir
    return requested_dir, panel_dir


# ── AI 判定彙總 ──────────────────────────────────────

def aggregate_judgment(results: List[ImageResult]) -> Tuple[str, str]:
    """
    彙總推論結果為最終 AI 判定

    Returns:
        (ai_judgment, ng_details_json)
        - ai_judgment: "OK" / "NG" / "ERR:描述"
        - ng_details_json: JSON 格式的 NG 詳情
    """
    ng_details = []

    for result in results:
        if _is_white_frame_ng(result):
            white_gaps = list(_iter_white_frame_gaps(result))
            if white_gaps:
                for side, gap, image_x, image_y in white_gaps:
                    ng_details.append({
                        "image": result.image_path.stem,
                        "type": "white_frame_aoi_gap" if gap.get("source") == "aoi_tile" else "white_frame_gap",
                        "side": side,
                        "peak_x": image_x,
                        "peak_y": image_y,
                        "gap_length_px": int(gap.get("length_px", 0) or 0),
                        "is_white_frame": True,
                        "is_dust": False,
                    })
            else:
                ng_details.append({
                    "image": result.image_path.stem,
                    "type": "white_frame_ng",
                    "is_white_frame": True,
                    "is_dust": False,
                })

        if not result.anomaly_tiles:
            continue

        image_name = result.image_path.stem

        for tile, score, anomaly_map in result.anomaly_tiles:
            # 跳過炸彈系統模擬缺陷
            if tile.is_bomb:
                continue
            # 跳過疑似灰塵
            if tile.is_suspected_dust_or_scratch:
                continue
            # 跳過不檢測排除區域
            if tile.is_in_exclude_zone:
                continue
            # 跳過被 scratch classifier 翻 OK 的 tile (over-review 過濾)
            if tile.scratch_filtered:
                continue
            # 跳過 AOI 座標但分數未達閾值的 tile (僅記錄用，不影響判定)
            if getattr(tile, 'is_aoi_coord_below_threshold', False):
                continue

            # 使用熱力圖峰值座標 (更精確)
            if tile.anomaly_peak_x >= 0 and tile.anomaly_peak_y >= 0:
                px, py = tile.anomaly_peak_x, tile.anomaly_peak_y
            else:
                px, py = tile_image_pixel(tile, tile.width // 2, tile.height // 2)

            ng_details.append({
                "image": image_name,
                "tile_id": tile.tile_id,
                "x": tile.x, "y": tile.y,
                "peak_x": px, "peak_y": py,
                "score": round(score, 4),
                "is_dust": tile.is_suspected_dust_or_scratch,
                "dust_iou": round(getattr(tile, 'dust_region_max_cov', tile.dust_heatmap_iou), 4),
            })

    if not ng_details:
        return "OK", "[]"

    ai_judgment = "NG"
    ng_details_json = json.dumps(ng_details, ensure_ascii=False)
    return ai_judgment, ng_details_json

def append_cv_edge_to_judgment(
    ai_judgment: str, ng_details_json: str, edge_defects: List['EdgeDefect'], image_name: str
) -> Tuple[str, str]:
    """將 CV 邊緣瑕疵加入到判定中"""
    if not edge_defects:
        return ai_judgment, ng_details_json
        
    real_edge_defects = [d for d in edge_defects if not getattr(d, 'is_suspected_dust_or_scratch', False) and not getattr(d, 'is_bomb', False) and not getattr(d, 'is_cv_ok', False)]
        
    if real_edge_defects:
        # 如果原本是 OK，現在因為真實邊緣瑕疵變成 NG
        if ai_judgment == "OK":
            ai_judgment = "NG"
        elif ai_judgment.startswith("NG"):
            # 保留原本的 NG，也可以標記為 NG_Mixed
            pass
        
    try:
        details = json.loads(ng_details_json) if ng_details_json != "[]" else []
    except Exception:
        details = []
        
    for d in real_edge_defects:
        details.append({
            "image": image_name,
            "type": f"cv_edge_{d.side}",
            "x": int(d.bbox[0]),
            "y": int(d.bbox[1]),
            "peak_x": int(d.center[0]),
            "peak_y": int(d.center[1]),
            "score": float(d.max_diff), # 用 max_diff 暫代 score
            "area": int(d.area),
            "is_cv_edge": True,
            "is_dust": False,
        })
        
    return ai_judgment, json.dumps(details, ensure_ascii=False)

# ── 推論結果 → DB 資料轉換 ──────────────────────────

def results_to_db_data(
    results: List[ImageResult],
    heatmap_info: Dict,
) -> List[Dict]:
    """將推論結果轉換為資料庫儲存格式"""
    db_images = []
    heatmap_dir = heatmap_info.get("dir", "")
    # Multiple runs can reuse this directory. Even an empty files list is
    # authoritative: skipped or failed writes must not pick up older images.
    saved_by_stem = (
        {Path(path).stem: str(path) for path in heatmap_info["files"]}
        if "files" in heatmap_info else None
    )

    def saved_path(stem: str) -> str:
        if saved_by_stem is not None:
            return saved_by_stem.get(stem, "")
        if heatmap_dir:  # Older callers supplied only a directory of PNGs.
            legacy = Path(heatmap_dir) / f"{stem}.png"
            if legacy.is_file():
                return str(legacy)
        return ""

    for result in results:
        image_name = result.image_path.stem

        # 判斷圖片級別的狀態
        is_ng = 0
        is_dust_only = 0
        is_bomb = 0
        tile_anomaly_count = len(result.anomaly_tiles)
        white_frame_ng_count = 0
        if _is_white_frame_ng(result):
            white_frame_ng_count = max(1, sum(1 for _item in _iter_white_frame_gaps(result)))
        anomaly_count = tile_anomaly_count + white_frame_ng_count
        
        # 加上 CV Edge 的 NG 數量 (排除灰塵和炸彈)
        cv_edge_count = len([d for d in result.edge_defects if not getattr(d, 'is_suspected_dust_or_scratch', False) and not getattr(d, 'is_bomb', False) and not getattr(d, 'is_cv_ok', False)])

        if tile_anomaly_count > 0 or cv_edge_count > 0:
            real_ng = [t for t, s, m in result.anomaly_tiles
                       if not t.is_suspected_dust_or_scratch and not t.is_bomb and not t.is_in_exclude_zone
                       and not getattr(t, 'is_aoi_coord_below_threshold', False)
                       and not t.scratch_filtered]
            
            # 如果有真實 NG 或是 CV 邊緣 NG，就判定為 NG
            if real_ng or cv_edge_count > 0:
                is_ng = 1
                
            all_dust = (tile_anomaly_count > 0 and
                       all(t.is_suspected_dust_or_scratch for t, s, m in result.anomaly_tiles) and 
                       cv_edge_count == 0)
            
            has_bomb = any(t.is_bomb for t, s, m in result.anomaly_tiles)

            if all_dust:
                is_dust_only = 1
            if has_bomb and not real_ng and cv_edge_count == 0:
                is_bomb = 1

        if white_frame_ng_count:
            is_ng = 1
            is_dust_only = 0
            is_bomb = 0
        elif _white_frame_payload(result).get("bomb_excluded_count") and not is_ng:
            is_bomb = 1

        max_score = max((s for _, s, _ in result.anomaly_tiles), default=0.0)

        img_data = {
            "image_path": str(result.image_path),
            "image_name": result.image_path.name,
            "image_width": result.image_size[0],
            "image_height": result.image_size[1],
            "panel_polygon": (np.asarray(result.panel_polygon).reshape(-1, 2).tolist()
                              if getattr(result, "panel_polygon", None) is not None else None),
            "otsu_bounds": f"{result.otsu_bounds[0]},{result.otsu_bounds[1]},{result.otsu_bounds[2]},{result.otsu_bounds[3]}",
            "tile_count": result.processed_tile_count,
            "excluded_tiles": result.excluded_tile_count,
            "anomaly_count": anomaly_count,
            "edge_defect_count": cv_edge_count,
            "max_score": max_score,
            "is_ng": is_ng,
            "is_dust_only": is_dust_only,
            "is_bomb": is_bomb,
            "inference_time_ms": result.inference_time * 1000,
            "heatmap_path": saved_path(f"overview_{image_name}"),
            "scratch_filter_count": result.scratch_filter_count,
            "mark_text": getattr(result, "mark_text", ""),
            "mark_raw_text": getattr(result, "mark_raw_text", ""),
            "mark_final_text": getattr(result, "mark_final_text", "")
            or getattr(result, "mark_text", ""),
            "mark_adoption_reason": getattr(result, "mark_adoption_reason", ""),
            "mark_temporal_history_count": int(
                getattr(result, "mark_temporal_history_count", 0) or 0
            ),
            "mark_temporal_support_count": int(
                getattr(result, "mark_temporal_support_count", 0) or 0
            ),
            "mark_confidence": float(getattr(result, "mark_confidence", 0.0) or 0.0),
            "mark_bbox": (
                ",".join(str(int(v)) for v in result.mark_bbox)
                if getattr(result, "mark_bbox", None) else ""
            ),
            "mark_exclusion_regions": [
                {
                    "name": getattr(region, "name", "mark"),
                    "x1": int(getattr(region, "x1", 0)),
                    "y1": int(getattr(region, "y1", 0)),
                    "x2": int(getattr(region, "x2", 0)),
                    "y2": int(getattr(region, "y2", 0)),
                }
                for region in (getattr(result, "mark_exclusion_regions", None) or [])
            ],
            "mark_roi": getattr(result, "mark_roi", ""),
            "mark_orientation": getattr(result, "mark_orientation", ""),
            "mark_source_image": getattr(result, "mark_source_image", ""),
            "white_frame_result": json.dumps(
                getattr(result, "white_frame_result", None),
                ensure_ascii=False,
            ) if getattr(result, "white_frame_result", None) else "",
            "tiles": [],
        }

        # Tile 資料
        for tile, score, anomaly_map in result.anomaly_tiles:
            is_below_thr = getattr(tile, 'is_aoi_coord_below_threshold', False)
            img_data["tiles"].append({
                "tile_id": tile.tile_id,
                "x": tile.x, "y": tile.y,
                "width": tile.width, "height": tile.height,
                "score": score,
                "is_anomaly": 0 if is_below_thr else 1,
                "is_dust": 1 if tile.is_suspected_dust_or_scratch else 0,
                "dust_iou": getattr(tile, 'dust_region_max_cov', tile.dust_heatmap_iou),
                "is_bomb": 1 if tile.is_bomb else 0,
                "bomb_code": tile.bomb_defect_code,
                "peak_x": tile.anomaly_peak_x,
                "peak_y": tile.anomaly_peak_y,
                "heatmap_path": saved_path(f"heatmap_{image_name}_tile{tile.tile_id}"),
                "is_exclude_zone": 1 if tile.is_in_exclude_zone else 0,
                "is_aoi_coord": 1 if tile.is_aoi_coord_tile else 0,
                "aoi_defect_code": tile.aoi_defect_code,
                "aoi_product_x": tile.aoi_product_x,
                "aoi_product_y": tile.aoi_product_y,
                "aoi_image_x": getattr(tile, "aoi_image_x", -1),
                "aoi_image_y": getattr(tile, "aoi_image_y", -1),
                "aoi_tile_shift_dx": getattr(tile, "aoi_tile_shift_dx", 0),
                "aoi_tile_shift_dy": getattr(tile, "aoi_tile_shift_dy", 0),
                "scratch_score": tile.scratch_score,
                "scratch_filtered": tile.scratch_filtered,
                "zone": getattr(tile, "zone", "") or "",
                "dust_detail_text": str(getattr(tile, "dust_detail_text", "") or ""),
                "decision_context": json.dumps(tile_decision_context(tile), ensure_ascii=False),
                "edge_light_leak_result": json.dumps(
                    getattr(tile, "edge_light_leak_result", None), ensure_ascii=False,
                ) if getattr(tile, "edge_light_leak_result", None) is not None else "",
            })

        # CV 邊緣缺陷 — 獨立儲存 (不放入 tiles)
        img_data["edge_defects"] = []
        if hasattr(result, 'edge_defects') and result.edge_defects:
            for i, edge in enumerate(result.edge_defects):
                edge_path = str(getattr(edge, "_heatmap_path", "") or "")
                if saved_by_stem is not None:
                    if edge_path != saved_by_stem.get(Path(edge_path).stem):
                        edge_path = ""
                elif not heatmap_dir or not Path(edge_path).is_file():
                    edge_path = ""
                img_data["edge_defects"].append({
                    "side": edge.side,
                    "area": int(edge.area),
                    "bbox_x": int(edge.bbox[0]),
                    "bbox_y": int(edge.bbox[1]),
                    "bbox_w": int(edge.bbox[2]),
                    "bbox_h": int(edge.bbox[3]),
                    "max_diff": float(edge.max_diff),
                    "center_x": int(edge.center[0]),
                    "center_y": int(edge.center[1]),
                    "heatmap_path": edge_path,
                    "is_dust": 1 if getattr(edge, 'is_suspected_dust_or_scratch', False) else 0,
                    "is_bomb": 1 if getattr(edge, 'is_bomb', False) else 0,
                    "bomb_code": getattr(edge, 'bomb_defect_code', ''),
                    "is_cv_ok": 1 if getattr(edge, 'is_cv_ok', False) else 0,
                    "threshold_used": int(getattr(edge, 'threshold_used', 0)),
                    "min_area_used": int(getattr(edge, 'min_area_used', 0)),
                    "min_max_diff_used": int(getattr(edge, 'min_max_diff_used', 0)),
                    "inspector_mode": str(getattr(edge, 'inspector_mode', 'cv')),
                    "patchcore_score": float(getattr(edge, 'patchcore_score', 0.0)),
                    "patchcore_threshold": float(getattr(edge, 'patchcore_threshold', 0.0)),
                    "patchcore_ok_reason": str(getattr(edge, 'patchcore_ok_reason', '')),
                    # Phase 6 fusion 欄位
                    "source_inspector": str(getattr(edge, 'source_inspector', '')),
                    "d_edge_px": float(getattr(edge, 'd_edge_px', 0.0)),
                    "fusion_fallback_reason": str(getattr(edge, 'fusion_fallback_reason', '')),
                    # Phase 7 PC ROI 內移欄位
                    "pc_roi_origin_x": int(getattr(edge, 'pc_roi_origin_x', 0)),
                    "pc_roi_origin_y": int(getattr(edge, 'pc_roi_origin_y', 0)),
                    "pc_roi_shift_dx": int(getattr(edge, 'pc_roi_shift_dx', 0)),
                    "pc_roi_shift_dy": int(getattr(edge, 'pc_roi_shift_dy', 0)),
                    "pc_roi_fallback_reason": str(getattr(edge, 'pc_roi_fallback_reason', '')),
                    # 保存判定分支與灰塵複核依據
                    "decision_context": json.dumps({"version": 1, **(getattr(edge, "decision_context", None) or {})}, ensure_ascii=False),
                    "dust_detail_text": str(getattr(edge, 'dust_detail_text', '')),
                })

        db_images.append(img_data)

    return db_images


def _white_frame_aoi_kwargs(station_adapter, aoi_report, config, model_id, *,
                            bomb_info=None, product_resolution=None):
    points = (aoi_report or {}).get("WHITEFRA", [])
    kwargs = {}
    if station_adapter.profile == "aapi" and points:
        kwargs["aoi_points"] = [
            {"defect_code": d.defect_code, "product_x": d.product_x, "product_y": d.product_y}
            for d in points
        ]
        kwargs["tile_size"] = getattr(config, "tile_size", 512)
    bombs = (BombDefect.from_client_info(bomb_info) if bomb_info is not None else
             getattr(config, "bomb_defects", []))
    frame_bombs = [bomb for bomb in bombs
                   if station_adapter.image_prefix(bomb.image_prefix).upper() == "WHITEFRA"]
    if frame_bombs:
        kwargs["bomb_defects"] = frame_bombs
        kwargs["bomb_match_tolerance"] = getattr(config, "bomb_match_tolerance", 20)
    if kwargs:
        kwargs["product_resolution"] = product_resolution or resolve_product_resolution(
            model_id, getattr(config, "model_resolution_map", None),
        )
    return kwargs


def _white_frame_image_result(inspection: WhiteFrameInspection) -> ImageResult:
    """Convert formal WHITEFRA inspection output into an ImageResult."""
    processing_seconds = float(inspection.payload.get("processing_ms", 0.0) or 0.0) / 1000.0
    return ImageResult(
        image_path=inspection.image_path,
        image_size=inspection.image_size,
        otsu_bounds=inspection.bounds,
        exclusion_regions=[],
        tiles=[],
        excluded_tile_count=0,
        processed_tile_count=0,
        processing_time=processing_seconds,
        anomaly_tiles=[],
        raw_bounds=inspection.bounds,
        inference_time=processing_seconds,
        white_frame_result=inspection.payload,
        report_image_prefix="WHITEFRA",
    )


def _normalize_machine_judgment_for_bomb_only_panel(
    machine_judgment: str,
    results: List[ImageResult],
) -> str:
    """Convert machine NG only when every reported point is a confirmed bomb."""
    if str(machine_judgment or "").upper() != "NG" or not results:
        return machine_judgment

    has_bomb = False
    for result in results:
        if _is_white_frame_ng(result):
            return machine_judgment
        frame = _white_frame_payload(result)
        if any(not tile.get("is_bomb") for tile in frame.get("aoi_tiles", [])):
            return machine_judgment
        if frame.get("bomb_excluded_count"):
            has_bomb = True
        # AOI points remain machine NG even if AI filters them as dust, scratch,
        # or below threshold. Include tracking tiles absent from anomaly_tiles.
        if any(
            getattr(tile, "is_aoi_coord_tile", False)
            and (
                not getattr(tile, "is_bomb", False)
                or getattr(tile, "is_in_exclude_zone", False)
            )
            for tile in getattr(result, "tiles", []) or []
        ):
            return machine_judgment
        for tile, _score, _anomaly_map in getattr(result, "anomaly_tiles", []) or []:
            if getattr(tile, "is_in_exclude_zone", False):
                return machine_judgment
            if getattr(tile, "is_bomb", False):
                has_bomb = True
                continue
            return machine_judgment

        for edge in getattr(result, "edge_defects", []) or []:
            if getattr(edge, "is_bomb", False):
                has_bomb = True
                continue
            return machine_judgment

    return "OK" if has_bomb else machine_judgment


def _aoi_report_has_defects(aoi_report: Optional[Dict]) -> bool:
    return any(bool(defects) for defects in (aoi_report or {}).values())


def _serialize_aoi_machine_coords(aoi_report: Optional[Dict]) -> str:
    if not aoi_report:
        return ""

    aoi_coords_data = {}
    for prefix, defects in aoi_report.items():
        serialized = []
        for defect in defects:
            coordinate_space_value = getattr(defect, "coordinate_space", "product")
            coordinate_space = (
                coordinate_space_value.lower()
                if isinstance(coordinate_space_value, str) and coordinate_space_value
                else "product"
            )
            resolved_product_x = int(getattr(defect, "resolved_product_x", -1))
            resolved_product_y = int(getattr(defect, "resolved_product_y", -1))
            resolved_image_x = int(getattr(defect, "resolved_image_x", -1))
            resolved_image_y = int(getattr(defect, "resolved_image_y", -1))
            serialized.append({
                "defect_code": defect.defect_code,
                "coordinate_space": coordinate_space,
                "source_x": int(defect.product_x),
                "source_y": int(defect.product_y),
                "product_x": (
                    resolved_product_x
                    if resolved_product_x >= 0
                    else int(defect.product_x) if coordinate_space == "product" else -1
                ),
                "product_y": (
                    resolved_product_y
                    if resolved_product_y >= 0
                    else int(defect.product_y) if coordinate_space == "product" else -1
                ),
                "image_x": (
                    resolved_image_x
                    if resolved_image_x >= 0
                    else int(defect.product_x) if coordinate_space == "image" else -1
                ),
                "image_y": (
                    resolved_image_y
                    if resolved_image_y >= 0
                    else int(defect.product_y) if coordinate_space == "image" else -1
                ),
            })
        aoi_coords_data[prefix] = serialized
    return json.dumps(aoi_coords_data, ensure_ascii=False)


def _stored_machine_judgment_for_record(
    machine_judgment: str,
    results: List[ImageResult],
    aoi_report: Optional[Dict] = None,
) -> str:
    # Client 傳入 OK 時，資料庫的機檢判定必須與 AOI response 一致。
    if str(machine_judgment or "").upper() == "OK":
        return machine_judgment
    if str(machine_judgment or "").upper() != "HY" and _aoi_report_has_defects(aoi_report):
        # AOI 報點先採 NG；非炸彈報點即使被 AI 放行，仍須保留機檢 NG。
        machine_judgment = "NG"
        # CSJBL 不進入一般切片判定，不能因其他切片全是炸彈而一併排除。
        if any(
            getattr(defect, "defect_code", "") in AOI_PASSTHROUGH_CODES
            for defects in aoi_report.values()
            for defect in defects
        ):
            return machine_judgment
    return _normalize_machine_judgment_for_bomb_only_panel(machine_judgment, results)


def _original_machine_judgment_for_record(record: Dict[str, Any]) -> str:
    """Recover the Client judgment before any bomb-only DB conversion."""
    request_text = str(record.get("client_request_text") or "").strip()
    if request_text.startswith("AOI@"):
        # Read only the fixed header: full protocol parsing logs bomb details
        # and is unnecessary when rendering a table of historical records.
        fields = request_text[4:].split(";", 5)
        if len(fields) == 6 and fields[4] in {"OK", "NG", "HY"}:
            return fields[4]

    # Older records may retain only the legacy AOI response, whose machine
    # judgment field also preserves the original Client value.
    response_text = str(record.get("client_response_text") or "").strip()
    if response_text.startswith("AOI@"):
        fields = response_text.splitlines()[0][4:].split(";")
        if len(fields) == 5 and fields[3] in {"OK", "NG", "HY"}:
            return fields[3]
    return str(record.get("machine_judgment") or "")


# ── 主伺服器 ──────────────────────────────────────────

class CAPIServer:
    """CAPI AI TCP Socket 推論伺服器"""

    station_adapter = create_station_adapter("capi")

    def __init__(self, config_path: str, training_only: bool = False):
        """
        Args:
            config_path: server_config.yaml 路徑
            training_only: 訓練專用模式 — 不載入推論模型、不開 TCP 監聽，
                只起 web 讓 /train/new 可用。給訓練時把 GPU 全部留給訓練
                subprocess 用。
        """
        # 載入伺服器設定
        with open(config_path, "r", encoding="utf-8") as f:
            self.server_config = yaml.safe_load(f)
        self.base_dir = Path(__file__).parent.resolve()
        self.training_only = training_only

        # 設定日誌
        setup_logging(self.server_config)

        self.station_hostname = socket.gethostname().strip()
        windows_development_fallback = "capi" if os.name == "nt" else None
        self.station_profile = resolve_station_profile_from_hostname(
            self.station_hostname,
            default_if_unknown=windows_development_fallback,
        )
        self.station_adapter = create_station_adapter(self.station_profile)
        selection_source = "hostname"
        if self.station_profile not in self.station_hostname.casefold():
            selection_source = "windows-development-fallback"
            logger.warning(
                "Station hostname has no CAPI/AAPI marker; using the Windows "
                "development fallback: hostname=%s profile=%s",
                self.station_hostname,
                self.station_profile,
            )
        logger.info(
            "Station adapter selected: hostname=%s source=%s profile=%s adapter=%s",
            self.station_hostname,
            selection_source,
            self.station_profile,
            type(self.station_adapter).__name__,
        )

        from capi_mark_shadow import configure_mark_shadow

        shadow_enabled = configure_mark_shadow(
            {} if training_only else self.server_config.get("mark_shadow", {})
        )
        logger.info(
            "MARK PaddleOCR online recognition configured: enabled=%s",
            shadow_enabled,
        )

        server_cfg = self.server_config.get("server", {})
        self.host = server_cfg.get("host", "0.0.0.0")
        self.port = server_cfg.get("port", 7890)
        self.max_connections = server_cfg.get("max_connections", 10)
        self.recv_timeout = server_cfg.get("recv_timeout", 60)
        self.recv_buffer_size = server_cfg.get("recv_buffer_size", 4096)

        # 路徑映射
        self.path_mapping = self.server_config.get("path_mapping", {})

        # GPU 推論鎖 (確保 GPU 不被同時存取)
        self._gpu_lock = threading.Lock()
        self._model_switch_lock = threading.Lock()

        # 停止旗標
        self._running = False
        self._stop_requested = False
        self._server_socket = None
        self._web_server = None
        self._web_thread = None
        self._cleanup_stop_event = threading.Event()
        self._cleanup_thread: Optional[threading.Thread] = None
        self._cuda_memory_stop_event = threading.Event()
        self._cuda_memory_thread: Optional[threading.Thread] = None

        # 推論器 (延遲載入)
        self.inferencer: Optional[CAPIInferencer] = None
        # Per-machine inferencer 快取 (machine_id → CAPIInferencer)
        self.inferencers: Dict[str, CAPIInferencer] = {}

        # 資料庫
        db_cfg = self.server_config.get("database", {})
        db_path = db_cfg.get("path", "/data/capi_ai/capi_results.db")
        self.db = CAPIDatabase(db_path)
        self.db.initialize_retention_policy(self.server_config)
        logger.info(f"Database: {db_path}")
        # 啟動回填各機台機種基線：重啟後第一片才能正確判斷是否切換
        try:
            with server_status.lock:
                server_status.last_model_by_machine.update(
                    self.db.get_latest_models_by_machine()
                )
        except Exception as e:
            logger.warning(f"[ClientModelSwitch] 啟動回填機種基線失敗: {e}")
        self._load_mark_forced_char_conversions()
        try:
            from capi_mark_detector import (
                set_active_mark_profile,
                set_active_mark_profile_loader,
            )

            set_active_mark_profile_loader(
                lambda: self.db.get_active_mark_profile(timeout=1)
            )
            active_mark_profile = self.db.get_active_mark_profile()
            set_active_mark_profile(
                active_mark_profile["profile"],
                active_mark_profile["id"],
            )
            logger.info("MARK profile active: v%s", active_mark_profile["id"])
        except Exception as exc:
            logger.error("Failed to load active MARK profile: %s", exc)
            from capi_mark_detector import (
                set_active_mark_profile,
                set_active_mark_profile_loader,
            )

            set_active_mark_profile_loader(
                lambda: self.db.get_active_mark_profile(timeout=1)
            )
            set_active_mark_profile(None, 0)

        # 熱力圖管理
        heatmap_cfg = self.server_config.get("heatmap", {})
        self.heatmap_manager = HeatmapManager.for_inference_records(heatmap_cfg)
        logger.info("Inference record image format: %s", self.heatmap_manager.save_format)
        self.save_overview = heatmap_cfg.get("save_overview", True)
        self.save_tile_detail = heatmap_cfg.get("save_tile_detail", True)

        # 寫入初始狀態
        server_status.start_time = time.time()
        server_status.is_running = False

        # 推論設定
        self.inference_config = self.server_config.get("inference", {})
        self.cpu_workers = self.inference_config.get("cpu_workers", 4)

        # GPU VRAM per-process 上限：留空間給訓練 subprocess 同時跑
        gpu_frac = self.inference_config.get("gpu_memory_fraction", 0)
        if gpu_frac and 0 < gpu_frac < 1:
            try:
                import torch as _torch
                if _torch.cuda.is_available():
                    _torch.cuda.set_per_process_memory_fraction(float(gpu_frac), 0)
                    total_gb = _torch.cuda.get_device_properties(0).total_memory / 1e9
                    logger.info(
                        f"GPU memory fraction = {gpu_frac} "
                        f"(~{total_gb * gpu_frac:.1f} / {total_gb:.1f} GB)"
                    )
            except Exception as e:
                logger.warning(f"無法套用 gpu_memory_fraction: {e}")

        # 非同步儲存執行緒池 (Heatmap + DB 在背景完成，不阻塞回覆)
        self._async_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="async-save")
        self._async_executor_lock = threading.Lock()
        self._async_executor_shutdown = False

        # 機種切換獨立依序處理，避免 DB 鎖或 Heatmap 儲存阻塞 Client 回覆。
        self._model_switch_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="model-switch-save",
        )

        # 多機種 config 字典 (machine_id → CAPIConfig)；由 _load_model_configs 填入
        self.configs_by_machine: Dict[str, "CAPIConfig"] = {}
        self.fallback_config: Optional["CAPIConfig"] = None
        self._load_model_configs(config_path)

        # 向後相容：self.config 為 fallback_config 別名
        self.config = self.fallback_config

        # 記憶 config 路徑，供 web routes 執行時讀寫 (e.g. activate_bundle)
        self.server_config_path = config_path

        # 向後相容別名：web routes 用 .database 存取 DB
        self.database = self.db

        # 啟動時驗證新架構模型檔案是否存在
        self._health_check_models()

    def _load_mark_forced_char_conversions(self) -> List[Dict[str, str]]:
        """Restore persisted MARK character-conflict rules at server startup."""
        from capi_mark_shadow import (
            MARK_FORCED_CHAR_CONVERSIONS_PARAM,
            get_forced_char_conversions,
            set_forced_char_conversions,
        )

        try:
            stored = self.db.get_config_param(MARK_FORCED_CHAR_CONVERSIONS_PARAM)
            if stored is not None:
                set_forced_char_conversions(stored.get("decoded_value"))
        except Exception as exc:
            logger.warning("MARK forced character rules load failed: %s", exc)
        rules = get_forced_char_conversions()
        logger.info("MARK forced character rules active: %s", rules)
        return rules

    def _load_model_configs(self, server_config_path: str) -> None:
        """載入 server_config 中 model_configs 清單，建立 configs_by_machine dispatcher。

        向後相容：若 model_configs 不存在，預設使用 inference.config_path 所指向的單一 yaml。
        """
        inf_cfg = self.server_config.get("inference", {})
        default_cfg_path = inf_cfg.get("config_path", "configs/capi_3f.yaml")

        cfg_paths: list = self.server_config.get("model_configs", [default_cfg_path])

        def resolve_config_path(raw_path: str) -> Path:
            path = Path(raw_path)
            return path if path.is_absolute() else self.base_dir / path

        loaded = 0
        for path in cfg_paths:
            try:
                cfg_path = resolve_config_path(path)
                cfg = CAPIConfig.from_yaml(str(cfg_path))
                key = cfg.machine_id if cfg.machine_id else "CAPI_3F"
                self.configs_by_machine[key] = cfg
                loaded += 1
                logger.info(f"[MultiConfig] Loaded config for machine '{key}' from {cfg_path}")
            except Exception as e:
                logger.warning(f"[MultiConfig] Failed to load config {path}: {e}")

        # Fallback 選擇：優先使用 DB 標記 active 且已載入的 bundle。
        # 舊版啟用流程可能因相對/絕對路徑不同，讓 model_configs 殘留多個
        # new-arch yaml；不能再直接取清單第一個。
        new_arch_cfgs = [c for c in self.configs_by_machine.values() if c.is_new_architecture]
        if new_arch_cfgs:
            active_bundle = self.db.get_active_model_bundle()
            active_path = self._bundle_config_path(active_bundle).resolve() if active_bundle else None
            active_cfg = next(
                (
                    cfg for cfg in new_arch_cfgs
                    if active_path is not None
                    and Path(cfg.config_path).resolve() == active_path
                ),
                None,
            )
            self.fallback_config = active_cfg or new_arch_cfgs[0]
            logger.info(
                "[MultiConfig] Fallback = %s bundle '%s'",
                "DB active" if active_cfg else "first loaded",
                self.fallback_config.machine_id,
            )
        elif "CAPI_3F" in self.configs_by_machine:
            self.fallback_config = self.configs_by_machine["CAPI_3F"]
            logger.info("[MultiConfig] Fallback = legacy CAPI_3F (no active bundle)")
        else:
            self.fallback_config = next(iter(self.configs_by_machine.values()), None)

        if self.fallback_config is None:
            raise RuntimeError(
                f"無法載入任何有效的模型 config。已嘗試 model_configs={cfg_paths}。"
                f"Server 無法啟動。"
            )

        print(f"[SERVER] Loaded {loaded} model config(s): {list(self.configs_by_machine.keys())}", flush=True)

    def get_config_for(self, model_id: str) -> "CAPIConfig":
        """依 model_id 回傳對應的 CAPIConfig；找不到時回傳 fallback_config。

        Phase 9 inference per-request dispatcher 入口。
        """
        return self.configs_by_machine.get(model_id, self.fallback_config)

    def _get_or_create_inferencer(self, model_id: str) -> Optional[CAPIInferencer]:
        """依 model_id 回傳（或建立）對應的 CAPIInferencer。

        - 新架構機種（is_new_architecture=True）：使用 configs_by_machine 中的 config 建立獨立推論器。
        - 舊架構機種：直接回傳 self.inferencer（legacy 單一推論器）。

        首次存取時 lazy-create 並快取至 self.inferencers。
        """
        # 已在快取中
        if model_id in self.inferencers:
            return self.inferencers[model_id]

        cfg = self.configs_by_machine.get(model_id)

        # 新架構機種：建立獨立的 CAPIInferencer
        if cfg is not None and cfg.is_new_architecture:
            inf_cfg = self.inference_config
            device = inf_cfg.get("device", "auto")
            logger.info(f"[Dispatch] Creating new-arch inferencer for machine='{model_id}' (device={device})")
            inferencer = CAPIInferencer(
                config=cfg,
                model_path=None,
                device=device,
                threshold=cfg.anomaly_threshold,
                station_adapter=self.station_adapter,
            )
            loaded, total = inferencer.preload_v2_models()
            logger.info(f"[Dispatch] Preloaded new-arch models for machine='{model_id}' ({loaded}/{total})")
            self.inferencers[model_id] = inferencer
            return inferencer

        # 舊架構機種或找不到 config：回傳 legacy inferencer
        return self.inferencer

    def _bundle_config_path(self, bundle: Dict[str, Any]) -> Path:
        path = Path(str(bundle["bundle_path"])) / "machine_config.yaml"
        return path if path.is_absolute() else self.base_dir / path

    def _is_bundle_loaded(self, bundle: Dict[str, Any]) -> bool:
        cfg = getattr(self, "fallback_config", None)
        if cfg is None or not getattr(cfg, "config_path", None):
            return False
        try:
            return Path(cfg.config_path).resolve() == self._bundle_config_path(bundle).resolve()
        except OSError:
            return False

    def _build_inferencer_for_bundle(self, bundle: Dict[str, Any]) -> Tuple["CAPIConfig", CAPIInferencer]:
        cfg_path = self._bundle_config_path(bundle)
        cfg = CAPIConfig.from_yaml(str(cfg_path))

        try:
            count = self.db.init_config_from_yaml(cfg)
            if count > 0:
                logger.info("[AutoModelSwitch] Seeded %s config params from %s", count, cfg_path)
            db_params = self.db.get_all_config_params()
            if db_params:
                cfg.apply_db_overrides(db_params)
        except Exception as e:
            logger.warning("[AutoModelSwitch] DB config sync failed for %s: %s", cfg_path, e)

        device = self.inference_config.get("device", "auto")
        model_path = None if cfg.is_new_architecture else (cfg.model_path or "./model.pt")
        inferencer = CAPIInferencer(
            config=cfg,
            model_path=model_path,
            device=device,
            threshold=cfg.anomaly_threshold,
            station_adapter=self.station_adapter,
        )
        if cfg.is_new_architecture:
            loaded, total = inferencer.preload_v2_models()
            logger.info(
                "[AutoModelSwitch] Preloaded %s/%s model units for bundle=%s",
                loaded,
                total,
                bundle_label(bundle),
            )
        return cfg, inferencer

    def _adopt_active_bundle_runtime(self, cfg: "CAPIConfig", inferencer: CAPIInferencer) -> None:
        old_inferencers = getattr(self, "inferencers", {})
        self.configs_by_machine = {cfg.machine_id: cfg}
        self.fallback_config = cfg
        self.config = cfg
        self.inferencer = inferencer
        self.inferencers = {cfg.machine_id: inferencer}
        old_inferencers.clear()
        self._publish_active_bundle_status()

    def _record_auto_model_switch_history(
        self,
        decision: Dict[str, Any],
        previous_bundle: Optional[Dict[str, Any]],
        action: str,
        status: str,
        message: str,
    ) -> None:
        target_bundle = decision.get("bundle")
        try:
            self.db.add_auto_model_switch_history({
                "requested_model_id": decision.get("requested_model_id", ""),
                "series_prefix": decision.get("series_prefix", ""),
                "previous_bundle_id": previous_bundle.get("id") if previous_bundle else None,
                "previous_bundle_label": bundle_label(previous_bundle),
                "target_bundle_id": target_bundle.get("id") if target_bundle else None,
                "target_bundle_label": bundle_label(target_bundle),
                "action": action,
                "status": status,
                "message": message,
            })
        except Exception as e:
            logger.warning("[AutoModelSwitch] Failed to write history: %s", e)

    def _ensure_auto_model_switch_for_request(self, parsed: Dict[str, Any]) -> "CAPIConfig":
        """依 Client 完整機種或前 8 碼規則，必要時切換成唯一 active bundle。"""
        with self._model_switch_lock:
            decision = select_target_bundle(self.db, parsed.get("model_id", ""))
            target_bundle = decision.get("bundle")
            current_bundle = self.db.get_active_model_bundle()

            if not target_bundle:
                if decision.get("reason") == "bundle_missing":
                    self._record_auto_model_switch_history(
                        decision,
                        current_bundle,
                        "failed",
                        "failed",
                        decision.get("message", "自動切換目標不存在"),
                    )
                    raise RuntimeError(decision.get("message", "自動切換目標不存在"))
                return self.get_config_for(parsed.get("model_id", ""))

            current_id = int(current_bundle["id"]) if current_bundle else None
            target_id = int(target_bundle["id"])
            loaded = self._is_bundle_loaded(target_bundle)
            if current_id == target_id and loaded:
                return self.fallback_config

            action = "fallback_default" if decision.get("used_default") else "switched"
            message_prefix = f"{decision.get('requested_model_id', '')} {decision.get('message', '')}"

            logger.info(
                "[AutoModelSwitch] Switching active bundle: requested=%s series=%s current=%s target=%s",
                decision.get("requested_model_id", ""),
                decision.get("series_prefix", ""),
                bundle_label(current_bundle),
                bundle_label(target_bundle),
            )

            try:
                with self._gpu_lock:
                    self._log_gpu_memory_status(f"before-model-switch target_id={target_id}")
                    cfg, inferencer = self._build_inferencer_for_bundle(target_bundle)
                    from capi_model_registry import activate_bundle
                    activate_bundle(
                        self.db,
                        target_id,
                        server_config_path=Path(self.server_config_path),
                    )
                    self._adopt_active_bundle_runtime(cfg, inferencer)
                    self._log_gpu_memory_status(f"after-model-switch target_id={target_id}")
            except Exception as e:
                self._log_gpu_memory_status(f"failed-model-switch target_id={target_id}")
                message = f"{message_prefix}，切換失敗: {e}"
                self._record_auto_model_switch_history(
                    decision,
                    current_bundle,
                    action,
                    "failed",
                    message,
                )
                logger.error("[AutoModelSwitch] %s", message, exc_info=True)
                raise RuntimeError(message)

            message = f"{message_prefix}，已切換為 {bundle_label(target_bundle)}"
            self._record_auto_model_switch_history(
                decision,
                current_bundle,
                action,
                "success",
                message,
            )
            logger.info("[AutoModelSwitch] %s", message)
            return self.fallback_config

    @staticmethod
    def _count_new_arch_model_units(cfg: "CAPIConfig") -> int:
        """計算新架構 nested model_mapping 內實際模型數。"""
        total = 0
        for mapping in cfg.model_mapping.values():
            if not isinstance(mapping, dict):
                continue
            total += sum(1 for zone in ("inner", "edge") if mapping.get(zone))
        return total

    def _prewarm_configured_new_arch_inferencers(self) -> None:
        """啟動時建立並預熱所有已配置的新架構 per-machine inferencer。"""
        for machine_id, cfg in self.configs_by_machine.items():
            if not getattr(cfg, "is_new_architecture", False):
                continue
            if machine_id in self.inferencers:
                continue
            self._get_or_create_inferencer(machine_id)

    def _adopt_loaded_config(self, capi_config: "CAPIConfig") -> None:
        """讓 dispatcher/status 與實際 inferencer 共用同一份 loaded config。"""
        existing = self.configs_by_machine.get(capi_config.machine_id)
        if existing is None:
            return

        was_fallback = (
            self.fallback_config is existing
            or (
                self.fallback_config is not None
                and self.fallback_config.machine_id == capi_config.machine_id
            )
        )
        self.configs_by_machine[capi_config.machine_id] = capi_config
        if was_fallback:
            self.fallback_config = capi_config
            self.config = capi_config

    def _health_check_models(self) -> None:
        """啟動時驗證新架構機種的模型檔案是否存在。

        只檢查 is_new_architecture=True 的 config；舊架構 config 不做檢查
        （模型路徑由 _load_inferencer 延遲驗證）。
        若有缺檔，直接 raise，避免新架構機種啟用後首次推論才失敗。
        """
        missing = []
        for machine_id, cfg in self.configs_by_machine.items():
            if not cfg.is_new_architecture:
                continue
            for lighting, mapping in cfg.model_mapping.items():
                if not isinstance(mapping, dict):
                    continue
                for zone in ("inner", "edge"):
                    p = mapping.get(zone)
                    if not p:
                        missing.append(f"  machine={machine_id}, lighting={lighting}, zone={zone}: <empty>")
                        continue
                    model_path = Path(p)
                    if not model_path.is_absolute():
                        model_path = self.base_dir / model_path
                    if not model_path.exists():
                        missing.append(
                            f"  machine={machine_id}, lighting={lighting}, zone={zone}: {model_path}"
                        )

        if missing:
            msg = "\n".join(missing)
            raise RuntimeError(f"[HealthCheck] 以下新架構模型檔案不存在，Server 停止啟動：\n{msg}")
        else:
            new_arch_count = sum(1 for c in self.configs_by_machine.values() if c.is_new_architecture)
            if new_arch_count > 0:
                logger.info(f"[HealthCheck] 新架構模型檔案驗證通過（{new_arch_count} 個機種）")
            else:
                logger.info("[HealthCheck] 無新架構機種，跳過模型檔案驗證")

    def _load_inferencer(self):
        """載入 AI 推論模型"""
        inf_cfg = self.inference_config
        device = inf_cfg.get("device", "auto")

        # 不要在這裡讀 inference.config_path——active bundle 的 source of truth
        # 是 model_configs[]，由 _load_model_configs 挑出 fallback_config，重讀
        # 會蓋掉「啟用」剛切過去的新 bundle。
        capi_config = self.fallback_config

        logger.info(
            f"Loading inferencer: machine='{capi_config.machine_id}' "
            f"from {capi_config.config_path}"
        )

        # DB 設定覆蓋: 首次啟動自動從 YAML 匯入, 後續以 DB 為主
        db_dict = {}
        try:
            # 優先從 YAML 同步新增的參數至 DB (會自動跳過已存在的)
            count = self.db.init_config_from_yaml(capi_config)
            if count > 0:
                logger.info(f"Seeded {count} new config params from YAML to DB")

            # 從 DB 讀取最終設定實體
            db_params = self.db.get_all_config_params()
            if db_params:
                # 建立 dict for quick lookup
                db_dict = {p["param_name"]: p for p in db_params}
                capi_config.apply_db_overrides(db_params)
                logger.info(f"Applied {len(db_params)} config overrides from DB")
        except Exception as e:
            logger.warning(f"Failed to load DB config, using YAML values: {e}")

        # model_path 和 threshold 統一由 config 管理 (DB 優先, YAML fallback)。
        # 新架構使用 nested model_mapping，舊版 model.pt 不再作為 fallback 載入。
        model_path = None if capi_config.is_new_architecture else (capi_config.model_path or "./model.pt")
        threshold = capi_config.anomaly_threshold

        # 多模型模式: 當 capi_config 有 model_mapping 時，model_path 僅作為 fallback
        if capi_config.model_mapping:
            logger.info(f"Multi-model mode: {len(capi_config.model_mapping)} prefix mappings detected")
            for prefix, mpath in capi_config.model_mapping.items():
                logger.info(f"  {prefix} → {mpath}")
        else:
            logger.info(f"Single-model mode: {model_path}")

        logger.info(f"Loading model(s) (device={device}, default_threshold={threshold})")
        self.inferencer = CAPIInferencer(
            config=capi_config,
            model_path=model_path,
            device=device,
            threshold=threshold,
            station_adapter=self.station_adapter,
        )

        if capi_config.is_new_architecture:
            loaded, total = self.inferencer.preload_v2_models()
            self.inferencers[capi_config.machine_id] = self.inferencer
            logger.info(f"[Startup] Preloaded new-arch models for machine='{capi_config.machine_id}' ({loaded}/{total})")
        
        # 同步 CV Edge 設定到 Inferencer
        try:
            from capi_edge_cv import EdgeInspectionConfig
            edge_cfg = EdgeInspectionConfig.from_db_params(db_dict)
            self.inferencer.update_edge_config(edge_cfg)
        except Exception as e:
            logger.warning(f"Failed to load CV Edge config from DB: {e}")

        self._prewarm_configured_new_arch_inferencers()
        
        # 更新全域狀態的模型資訊
        with server_status.lock:
            if capi_config.is_new_architecture:
                loaded_count = len(getattr(self.inferencer, "_model_cache_v2", {}))
                total_count = self._count_new_arch_model_units(capi_config)
                server_status.model_version = f"New-Arch ({loaded_count}/{total_count} loaded)"
            elif capi_config.model_mapping:
                # 多模型模式：顯示已載入數量
                loaded_count = len(self.inferencer._inferencers)
                total_count = len(capi_config.model_mapping)
                server_status.model_version = f"Multi-Model ({loaded_count}/{total_count} loaded)"
            else:
                # 單一模型模式：顯示檔名和修改時間
                try:
                    mtime = os.path.getmtime(model_path)
                    mtime_str = datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M')
                    server_status.model_version = f"{Path(model_path).name} ({mtime_str})"
                except Exception:
                    server_status.model_version = Path(model_path).name
                
            # 判斷是否為 GPU 並取得型號
            display_device = device.upper()
            try:
                import torch
                if torch.cuda.is_available() and device != "cpu":
                    gpu_name = torch.cuda.get_device_name(0)
                    display_device = f"GPU ({gpu_name})"
            except Exception:
                pass
                
            server_status.device = display_device
            server_status.threshold = threshold
            server_status.is_new_architecture = bool(
                self.fallback_config and self.fallback_config.is_new_architecture
            )
            if not (self.fallback_config and self.fallback_config.is_new_architecture):
                server_status.threshold_mapping = dict(capi_config.threshold_mapping)

        self._publish_active_bundle_status()

        logger.info("Model loaded successfully")

    def reload_runtime_config_from_db(self) -> int:
        """同步 DB runtime 參數，不重建 PatchCore 模型或清空模型 cache。"""
        db = getattr(self, "db", None) or getattr(self, "database", None)
        if db is None:
            raise RuntimeError("Database not initialized")

        db_params = db.get_all_config_params()
        db_dict = {p["param_name"]: p for p in db_params}

        configs = []

        def sync_config(cfg: Optional["CAPIConfig"]) -> None:
            if cfg is None or any(cfg is existing for existing in configs):
                return
            cfg.apply_db_overrides(db_params)
            configs.append(cfg)

        for cfg in getattr(self, "configs_by_machine", {}).values():
            sync_config(cfg)
        sync_config(getattr(self, "fallback_config", None))
        sync_config(getattr(self, "config", None))

        inferencers = []

        def collect_inferencer(inferencer: Optional[CAPIInferencer]) -> None:
            if inferencer is None or any(inferencer is existing for existing in inferencers):
                return
            sync_config(getattr(inferencer, "config", None))
            inferencers.append(inferencer)

        collect_inferencer(getattr(self, "inferencer", None))
        for inferencer in getattr(self, "inferencers", {}).values():
            collect_inferencer(inferencer)

        if inferencers:
            try:
                from capi_edge_cv import EdgeInspectionConfig
                edge_cfg = EdgeInspectionConfig.from_db_params(db_dict)
                for inferencer in inferencers:
                    if hasattr(inferencer, "update_edge_config"):
                        inferencer.update_edge_config(edge_cfg)
            except Exception as e:
                logger.warning(f"Failed to reload CV Edge config from DB: {e}")

        fallback_cfg = getattr(self, "fallback_config", None)
        if fallback_cfg is not None:
            with server_status.lock:
                server_status.threshold = fallback_cfg.anomaly_threshold
                server_status.is_new_architecture = bool(fallback_cfg.is_new_architecture)
                if not fallback_cfg.is_new_architecture:
                    server_status.threshold_mapping = dict(fallback_cfg.threshold_mapping)

        self._publish_active_bundle_status()
        logger.info(
            "Runtime config reloaded from DB: %s config(s), %s inferencer(s)",
            len(configs),
            len(inferencers),
        )
        return len(inferencers)

    def _publish_active_bundle_status(self) -> None:
        """把 active bundle 的資訊寫進 server_status 供 dashboard 顯示。

        舊架構（legacy capi_3f.yaml 沒被任何 bundle 取代）：保留 _load_inferencer
        寫入的 flat dict，此處 no-op。
        """
        cfg = self.fallback_config
        if cfg is None or not cfg.is_new_architecture:
            return
        if not cfg.model_mapping:
            return
        first_unit = next(iter(cfg.model_mapping.values()))
        bundle_name = Path(first_unit["inner"]).parent.name
        inferencer = getattr(self, "inferencers", {}).get(cfg.machine_id)
        loaded_units = len(getattr(inferencer, "_model_cache_v2", {})) if inferencer else 0
        total_units = self._count_new_arch_model_units(cfg)

        with server_status.lock:
            server_status.threshold_mapping = cfg.threshold_mapping
            server_status.model_version = (
                f"Bundle {bundle_name} "
                f"({len(cfg.model_mapping)} lighting × inner/edge, {loaded_units}/{total_units} loaded)"
            )

    def apply_threshold_inplace(
        self, machine_id: str, lighting: str, zone: str, value: float,
    ) -> bool:
        """即時更新 active config 的 threshold（不重啟、不重載 model）。

        因 process_panel_v2 每次推論從 self.config.threshold_mapping 即時讀取，
        改 dict 即生效。同步更新 server_status 讓 dashboard 反映。

        Returns:
            True  → 找到對應 active config 並已套用
            False → 無對應（可能 bundle 未 activate，或 lighting/zone 不存在）
        """
        cfg = self.configs_by_machine.get(machine_id)
        if cfg is None or not getattr(cfg, "is_new_architecture", False):
            return False
        light_map = cfg.threshold_mapping.get(lighting)
        if not isinstance(light_map, dict) or zone not in light_map:
            return False
        light_map[zone] = round(float(value), 4)
        self._publish_active_bundle_status()
        return True

    def start(self):
        """啟動伺服器"""
        print("[SERVER] Starting...", flush=True)
        logger.info("=" * 60)
        if self.training_only:
            logger.info(
                "%s AI Server Starting (TRAINING-ONLY mode: no inference, no TCP)",
                self.station_profile.upper(),
            )
        else:
            logger.info(
                "%s AI Inference Server Starting",
                self.station_profile.upper(),
            )
        logger.info("=" * 60)

        # 載入模型（training-only 模式跳過，把 GPU 留給訓練 subprocess）
        if self.training_only:
            print("[SERVER] TRAINING-ONLY mode: skipping model load", flush=True)
            logger.info("Skipping inferencer load (training-only mode)")
        else:
            print("[SERVER] Loading model...", flush=True)
            try:
                self._load_inferencer()
                print("[SERVER] Model loaded OK", flush=True)
            except Exception as e:
                print(f"[SERVER] Model load FAILED: {e}", flush=True)
                logger.error(f"Failed to load model: {e}")
                logger.warning("Server will start without model (ERR for all requests)")

        # SIGTERM 可能在模型載入期間到達；不要在收到停止要求後繼續綁定 Web/TCP port。
        if getattr(self, "_stop_requested", False):
            logger.info("Stop requested during startup; aborting server startup")
            return

        # 啟動 Web 伺服器
        web_cfg = self.server_config.get("web", {})
        if web_cfg.get("enabled", True):
            web_host = web_cfg.get("host", "0.0.0.0")
            web_port = web_cfg.get("port", 8080)
            try:
                log_file = self.server_config.get("logging", {}).get("file", "")
                self._web_thread = start_web_server_thread(
                    web_host, web_port, self.db,
                    str(self.heatmap_manager.base_dir),
                    server_status,
                    inferencer=self.inferencer,
                    heatmap_manager=self.heatmap_manager,
                    gpu_lock=self._gpu_lock,
                    capi_server_instance=self,
                    log_file=log_file or None,
                )
                self._web_server = getattr(self._web_thread, "web_server", None)
                print(f"[SERVER] Web server: http://{web_host}:{web_port}", flush=True)
                logger.info(f"Web server: http://{web_host}:{web_port}")
            except Exception as e:
                logger.error(f"Failed to start web server: {e}")

        if getattr(self, "_stop_requested", False):
            logger.info("Stop requested during startup; aborting server startup")
            return

        self._running = True

        # 啟動清理排程（thread 啟動前必須先讓 lifecycle 進入 running）
        self._start_cleanup_scheduler()
        self._start_cuda_memory_monitor()

        with server_status.lock:
            server_status.is_running = True
            server_status.start_time = time.time()

        if self.training_only:
            # TRAINING-ONLY：不開 TCP 監聽，主執行緒 idle 等 signal_handler 把
            # _running 設 False 後優雅退出。
            print(f"[SERVER] TRAINING-ONLY mode active. Web UI only on web port.", flush=True)
            logger.info("TRAINING-ONLY mode — TCP listener disabled.")
            logger.info("=" * 60)
            try:
                while self._running:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
            logger.info("Server stopped")
            return

        # 建立 TCP Socket
        self._server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_socket.bind((self.host, self.port))
        self._server_socket.listen(self.max_connections)
        self._server_socket.settimeout(1.0)  # 讓主迴圈可以定期檢查 _running

        print(f"[SERVER] TCP listening on {self.host}:{self.port}", flush=True)
        logger.info(f"TCP server listening on {self.host}:{self.port}")
        logger.info(f"Max connections: {self.max_connections}")
        logger.info(f"Path mapping: {self.path_mapping}")
        logger.info("Waiting for connections...")
        logger.info("=" * 60)

        # 主迴圈
        while self._running:
            try:
                client_socket, client_addr = self._server_socket.accept()
                print(f"[SERVER] ACCEPT from {client_addr}", flush=True)
                logger.info(f"New connection from {client_addr}")
                thread = threading.Thread(
                    target=self._handle_client,
                    args=(client_socket, client_addr),
                    daemon=True,
                    name=f"client-{client_addr[0]}:{client_addr[1]}"
                )
                thread.start()
            except socket.timeout:
                continue
            except OSError as e:
                if self._running:
                    print(f"[SERVER] Socket OSError: {e}", flush=True)
                    logger.error(f"Socket error: {e}, server stopping")
                break

        logger.info("Server stopped")

    def _log_gpu_memory_status(self, stage: str) -> None:
        """Sample process memory and cached model counts without synchronizing CUDA."""
        try:
            # Copy registries because model switching may run during a periodic
            # sample. Counts are a best-effort snapshot, not an inference barrier.
            inferencers = list(getattr(self, "inferencers", {}).copy().values())
            inferencers.append(getattr(self, "inferencer", None))
            unique = {id(inf): inf for inf in inferencers if inf is not None}
            model_ids = set()
            scratch_count = 0
            for inf in unique.values():
                for attr in ("_model_cache_v2", "_inferencers"):
                    model_ids.update(
                        id(model) for model in getattr(inf, attr, {}).copy().values()
                        if model is not None
                    )
                model = getattr(inf, "inferencer", None)
                if model is not None:
                    model_ids.add(id(model))
                scratch_count += int(getattr(inf, "scratch_filter", None) is not None)
            cfg = getattr(self, "fallback_config", None)
            CAPIInferencer._log_cuda_memory(
                f"{stage} machine={getattr(cfg, 'machine_id', '-')} "
                f"inferencers={len(unique)} patchcore_models={len(model_ids)} "
                f"scratch_models={scratch_count}",
                synchronize=False,
            )
        except Exception as exc:
            logger.warning("[CUDA-MEM] %s status unavailable: %s", stage, exc)

    def _maybe_clear_cuda_cache_after_panel(self, *, glass_id: str) -> None:
        """Caller holds _gpu_lock; run only after successful scoring/judgment.

        Release unused allocator cache only. Never unload models, change scores,
        reset peak counters, or initialize CUDA on a CPU-only service.
        """
        try:
            policy = getattr(self, "server_config", {}).get("inference", {}).get(
                "cuda_cache_cleanup", {}
            )
            enabled = policy.get("enabled", True)
            if not isinstance(enabled, bool):
                raise ValueError("cuda_cache_cleanup.enabled must be a boolean")
            if not enabled:
                return
            min_unused = float(policy.get("min_unused_mib", 2048))
            max_free = float(policy.get("max_device_free_mib", 2048))
            cooldown = float(policy.get("cooldown_seconds", 60))
            if (not all(math.isfinite(value) for value in (min_unused, max_free, cooldown))
                    or min_unused <= 0 or max_free < 0 or cooldown < 0):
                raise ValueError("invalid cuda_cache_cleanup thresholds or cooldown")
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            if not getattr(self, "_cuda_cache_cleanup_config_warned", False):
                logger.warning("[CUDA-MEM] post-panel cleanup disabled by invalid config: %s", exc)
                self._cuda_cache_cleanup_config_warned = True
            return

        try:
            now = time.monotonic()
            last_attempt = getattr(self, "_last_cuda_cache_cleanup_attempt", None)
            if last_attempt is not None and now - last_attempt < cooldown:
                return
            import torch
            if not torch.cuda.is_initialized() or not torch.cuda.is_available():
                return
            mib = 1024 * 1024
            unused = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if unused < min_unused * mib:
                return
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes > max_free * mib:
                return
            # Throttle attempts even when the cleanup fails or releases nothing.
            # Shared server state covers all model IDs using this GPU lock.
            self._last_cuda_cache_cleanup_attempt = now
            CAPIInferencer._clear_cuda_cache(f"post-panel glass={glass_id}")
        except Exception as exc:
            # A completed inference must not become ERR because of maintenance.
            logger.warning("[CUDA-MEM] post-panel cleanup glass=%s failed: %s", glass_id, exc)

    def _start_cuda_memory_monitor(self):
        """Write one small diagnostic line every five minutes, including while idle."""
        raw_interval = self.server_config.get("inference", {}).get(
            "cuda_memory_log_interval_seconds", 300
        )
        try:
            interval = int(raw_interval)
            if interval < 0:
                raise ValueError("negative interval")
        except (TypeError, ValueError, OverflowError):
            logger.warning("Invalid cuda_memory_log_interval_seconds=%r; using 300", raw_interval)
            interval = 300
        if interval == 0:
            return None
        if self._cuda_memory_thread is not None and self._cuda_memory_thread.is_alive():
            return self._cuda_memory_thread
        self._cuda_memory_stop_event.clear()

        def monitor():
            while not self._cuda_memory_stop_event.wait(interval):
                if not self._running:
                    break
                self._log_gpu_memory_status("periodic")

        self._cuda_memory_thread = threading.Thread(
            target=monitor, name="cuda-memory-monitor", daemon=True,
        )
        self._cuda_memory_thread.start()
        return self._cuda_memory_thread

    def _start_cleanup_scheduler(self):
        if self._cleanup_thread is not None and self._cleanup_thread.is_alive():
            return self._cleanup_thread
        self._cleanup_stop_event.clear()

        mark_shadow_cfg = self.server_config.get("mark_shadow", {}) or {}
        mark_shadow_db_path = (
            os.environ.get("CAPI_MARK_SHADOW_DB_PATH")
            or mark_shadow_cfg.get("database_path")
            or "/aidata/capi_ai/mark_shadow/data/mark_shadow.db"
        )
        mark_shadow_db_path = str(Path(mark_shadow_db_path).expanduser())
        mark_shadow_base_dir = str(Path(mark_shadow_db_path).parent)
        def _scheduler_loop():
            next_run = None
            scheduled_time = None
            last_run_date = None
            previous_policy = None
            last_policy_check = None
            while self._running:
                if self._cleanup_stop_event.is_set():
                    return
                # Re-read the persisted policy even while disabled. Settings
                # changes take effect without restarting or loading ML models.
                policy_check_time = datetime.now()
                try:
                    db = getattr(self, "db", None)
                    saved = db.get_config_param(RETENTION_PARAM) if db else None
                    policy = resolve_retention_policy(
                        self.server_config, saved["decoded_value"] if saved else None,
                    )
                except Exception as exc:
                    logger.error("[Cleanup] Invalid/unavailable policy; skipping cleanup: %s", exc)
                    next_run = None
                    self._cleanup_stop_event.wait(60)
                    continue
                previous_check = last_policy_check
                last_policy_check = policy_check_time
                was_enabled = previous_policy is not None and previous_policy["enabled"]
                if policy != previous_policy:
                    logger.info("[Cleanup] Active policy: %s", policy)
                    previous_policy = policy
                schedule_changed = scheduled_time != policy["schedule_time"]
                if schedule_changed:
                    scheduled_time = policy["schedule_time"]
                    # A new daily time is a new schedule, even after today's
                    # earlier cleanup completed or failed.
                    last_run_date = None
                    next_run = None
                if not policy["enabled"]:
                    next_run = None
                    self._cleanup_stop_event.wait(60)
                    continue
                now = datetime.now()
                if next_run is None:
                    reference_time = now
                    if schedule_changed or not was_enabled:
                        # Anchor changes before this polling interval so a
                        # newly due time is caught up instead of skipped.
                        reference_time = previous_check or policy_check_time
                    next_run = next_cleanup_time(reference_time, scheduled_time, last_run_date)
                    logger.info("[Cleanup] Next scheduled cleanup: %s", next_run)
                sleep_secs = (next_run - now).total_seconds()
                if sleep_secs > 0:
                    self._cleanup_stop_event.wait(min(sleep_secs, 60))
                    continue
                if not self._running or self._cleanup_stop_event.is_set():
                    return
                try:
                    logger.info("[Cleanup] Starting scheduled database cleanup...")
                    stats = self.db.cleanup_old_records(
                        policy["ok_retain_days"],
                        policy["ng_retain_days"],
                        policy["tile_retain_days"],
                        policy["vacuum_after_cleanup"],
                        policy["heatmap_retain_days"],
                        heatmap_base_dir=self.heatmap_manager.base_dir,
                        mark_shadow_base_dir=mark_shadow_base_dir,
                        mark_shadow_db_path=mark_shadow_db_path,
                    )
                    logger.info(
                        f"[Cleanup] Done — "
                        f"inference_records={stats['inference_records_deleted']}, "
                        f"tile_results={stats['tile_results_deleted']}, "
                        f"heatmap_dirs={stats['heatmap_dirs_deleted']}, "
                        f"heatmap_failures={stats['heatmap_dirs_failed']}, "
                        f"heatmap_date_dirs={stats['heatmap_date_dirs_deleted']}, "
                        f"heatmap_date_failures={stats['heatmap_date_dirs_failed']}, "
                        f"within_spec_dirs={stats['within_spec_dirs_deleted']}, "
                        f"within_spec_failures={stats['within_spec_dirs_failed']}, "
                        f"mark_shadow_dirs={stats['mark_shadow_dirs_deleted']}, "
                        f"mark_shadow_failures={stats['mark_shadow_dirs_failed']}, "
                        f"mark_shadow_paths_cleared={stats['mark_shadow_paths_cleared']}, "
                        f"mark_shadow_path_clear_failures={stats['mark_shadow_paths_clear_failed']}"
                    )
                except Exception as e:
                    logger.error(f"[Cleanup] Failed: {e}")
                finally:
                    # A late run across midnight consumes its scheduled date,
                    # leaving the following day's normal occurrence available.
                    last_run_date = next_run.date()
                    next_run = None

        self._cleanup_thread = threading.Thread(
            target=_scheduler_loop,
            name="cleanup-scheduler",
            daemon=True,
        )
        self._cleanup_thread.start()
        return self._cleanup_thread

    def stop(self):
        """停止伺服器"""
        logger.info("Stopping server...")
        self._stop_requested = True
        self._running = False
        self._cleanup_stop_event.set()
        cuda_stop_event = getattr(self, "_cuda_memory_stop_event", None)
        if cuda_stop_event is not None:
            cuda_stop_event.set()
        cuda_thread = getattr(self, "_cuda_memory_thread", None)
        if cuda_thread is not None and cuda_thread is not threading.current_thread():
            cuda_thread.join(timeout=1.0)
            if not cuda_thread.is_alive():
                self._cuda_memory_thread = None
        try:
            from capi_mark_shadow import stop_mark_shadow

            stop_mark_shadow()
        except Exception as exc:
            logger.warning("Failed to stop MARK shadow client: %s", exc)

        cleanup_thread = self._cleanup_thread
        if cleanup_thread is not None and cleanup_thread is not threading.current_thread():
            cleanup_thread.join(timeout=1.0)
            if cleanup_thread.is_alive():
                logger.warning("[Cleanup] Scheduler did not stop within 1 second")
            else:
                self._cleanup_thread = None
        
        with server_status.lock:
            server_status.is_running = False
            
        # 等待背景儲存任務完成
        logger.info("Waiting for background save tasks to complete...")
        executor = None
        with self._async_executor_lock:
            if not self._async_executor_shutdown:
                self._async_executor_shutdown = True
                executor = self._async_executor
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)
            logger.info("Background save tasks completed")
        else:
            logger.info("Background save executor already stopped")

        model_switch_executor = getattr(self, "_model_switch_executor", None)
        if model_switch_executor is not None:
            model_switch_executor.shutdown(wait=True, cancel_futures=False)
            
        if self._server_socket:
            try:
                self._server_socket.close()
            except Exception:
                pass

        web_server = getattr(self, "_web_server", None)
        if web_server is not None:
            try:
                web_server.shutdown()
            except Exception:
                pass
            try:
                web_server.server_close()
            except Exception:
                pass
            self._web_server = None

        web_thread = getattr(self, "_web_thread", None)
        if web_thread is not None and web_thread is not threading.current_thread():
            web_thread.join(timeout=1.0)
            self._web_thread = None

    def _queue_save_results_async(self, *args, **kwargs):
        """Queue result persistence, falling back when the server is shutting down."""
        if kwargs.get("side_white_params") is not None:
            kwargs["side_white_params"] = dict(kwargs["side_white_params"])
        if kwargs.get("side_white_context") is not None:
            kwargs["side_white_context"] = copy.deepcopy(kwargs["side_white_context"])
            from capi_side_white import snapshot_front_geometries
            kwargs["side_white_context"]["front_geometries"] = snapshot_front_geometries(
                kwargs.get("results", args[2] if len(args) > 2 else ()),
                rotate_180=kwargs.get("side_white_rotate_180", False),
            )
        with self._async_executor_lock:
            if self._async_executor_shutdown:
                should_save_sync = True
            else:
                try:
                    self._async_executor.submit(self._save_results_async, *args, **kwargs)
                    return
                except RuntimeError as e:
                    if "cannot schedule new futures" not in str(e):
                        raise
                    self._async_executor_shutdown = True
                    should_save_sync = True

        if should_save_sync:
            logger.warning("Async save executor is stopped; saving result synchronously")
            self._save_results_async(*args, **kwargs)

    def _queue_client_model_switch(self, parsed):
        """Snapshot the report and persist switches in order without waiting for DB I/O."""
        if not parsed:
            return
        report = {key: parsed.get(key) for key in ("machine_no", "model_id")}
        switched_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            self._model_switch_executor.submit(
                track_client_model_switch,
                self.db, server_status.last_model_by_machine, server_status.lock,
                report, switched_at=switched_at,
            )
        except RuntimeError as exc:
            # Shutdown must never fall back to synchronous DB writes before a reply.
            logger.warning("[ClientModelSwitch] 無法排入機種切換追蹤: %s", exc)

    def _handle_client(self, client_socket: socket.socket, client_addr: tuple):
        """處理客戶端連線（長連線模式）
        
        連線建立後持續等待資料，處理完一筆請求後不斷線，
        繼續等待下一筆請求，直到客戶端主動斷開或 idle timeout。
        """
        print(f"[HANDLER] Start for {client_addr}", flush=True)
        
        # 標記連線
        client_key = f"{client_addr[0]}:{client_addr[1]}"
        with server_status.lock:
            server_status.active_connections += 1
            server_status.connected_machines.add(client_key)

        # idle timeout: 0 表示不超時，否則使用設定值 (建議 600 秒)
        idle_timeout = self.recv_timeout if self.recv_timeout > 0 else None
        client_socket.settimeout(idle_timeout)
        connection_context = (
            f"conn={uuid.uuid4().hex} local={client_socket.getsockname()} peer={client_addr}"
        )
        connected_at = time.monotonic()
        logger.info("[TCP_OPEN] %s timeout=%s", connection_context, idle_timeout)

        machine_label = None  # 在解析到機台資訊後更新
        request_count = 0     # 此連線處理的請求數
        request_no = 0
        request_context = connection_context
        close_reason = "handler_exit"
        raw_data = b""  # 跨 recv 與請求保留尚未完成的 bytes，避免半筆資料被提前解析
        peer_eof = False

        try:
            # ── 長連線主迴圈 ──
            while True:
                request_context = f"{connection_context} req={request_no + 1}"
                request_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                request_data = None
                parsed = None
                request_config = None
                mark_shadow_result_ids = []
                from capi_mark_shadow import reset_mark_shadow_request_results

                reset_mark_shadow_request_results()

                try:
                    while True:
                        frame, raw_data, boundary = _extract_request_frame(raw_data)
                        frame_bytes = len(raw_data) if frame is None else len(frame)
                        if frame_bytes > _MAX_REQUEST_BUFFER_BYTES:
                            close_reason = "frame_buffer_limit"
                            logger.error("[TCP_FRAME_LIMIT] %s bytes=%s", request_context, frame_bytes)
                            return
                        if frame is not None:
                            break
                        if _legacy_request_ready(raw_data):
                            # Legacy clients omit delimiters. Drain available bytes before a syntax-based fallback.
                            # A quiet interval is only a compatibility heuristic, not proof of a complete message.
                            if peer_eof or not select.select(
                                [client_socket], [], [], _LEGACY_REQUEST_IDLE_SECONDS,
                            )[0]:
                                frame, raw_data = raw_data, b""
                                boundary = "eof" if peer_eof else "legacy_idle"
                                break
                        if peer_eof:
                            if raw_data:
                                logger.warning(
                                    "[TCP_FRAME_INCOMPLETE] %s buffered_bytes=%s preview=%r",
                                    request_context, len(raw_data), raw_data[:160],
                                )
                            return
                        logger.info("[TCP_RECV_WAIT] %s buffered_bytes=%s", request_context, len(raw_data))
                        chunk = client_socket.recv(self.recv_buffer_size)
                        if not chunk:
                            peer_eof = True
                            close_reason = "peer_eof"
                            logger.info("[TCP_RECV_EOF] %s buffered_bytes=%s", request_context, len(raw_data))
                            logger.info(f"[{client_addr}] Client disconnected after {request_count} request(s)")
                            continue
                        raw_data += chunk
                        logger.info(
                            "[TCP_RECV] %s bytes=%s buffered_bytes=%s",
                            request_context, len(chunk), len(raw_data),
                        )
                        print(f"[HANDLER] Received {len(raw_data)} bytes", flush=True)
                except (TimeoutError, socket.timeout):
                    close_reason = "recv_timeout"
                    logger.warning(
                        "[TCP_RECV_TIMEOUT] %s timeout=%s buffered_bytes=%s",
                        request_context, idle_timeout, len(raw_data),
                    )
                    logger.info(f"[{client_addr}] Idle timeout after {request_count} request(s), closing")
                    return

                logger.info(
                    "[TCP_FRAME] %s boundary=%s bytes=%s remaining_bytes=%s",
                    request_context, boundary, len(frame), len(raw_data),
                )
                request_data = frame.decode("utf-8", errors="ignore").strip()

                request_no += 1
                logger.info(f"[{client_addr}] << {request_data} [{request_context}]")

                inference_started = False  # 追蹤是否已遞增 active_inferences
                try:
                    # 解析請求
                    parsed = parse_request(request_data)
                    request_context += f" Glass={parsed['glass_id']} Machine={parsed['machine_no']}"
                    logger.info("[TCP_REQUEST] %s", request_context)
                    request_config = self._ensure_auto_model_switch_for_request(parsed)
                    machine_label = f"{client_addr[0]} ({parsed['machine_no']})"

                    with server_status.lock:
                        server_status.total_requests += 1
                        server_status.active_inferences += 1
                        inference_started = True
                        # 將包含機台名稱的連線標籤存入
                        if client_key in server_status.connected_machines:
                            server_status.connected_machines.remove(client_key)
                        server_status.connected_machines.add(machine_label)

                    logger.info(
                        f"[{client_addr}] Glass={parsed['glass_id']} "
                        f"Model={parsed['model_id']} Machine={parsed['machine_no']} "
                        f"MJ={parsed['machine_judgment']} Dir={parsed['image_dir']}"
                    )

                    # 畫異 (HY) — 跳過推論，client 回覆轉成 QJPG 畫異 defect code
                    if parsed["machine_judgment"] == "HY":
                        logger.info(f"[{client_addr}] 機檢判定=HY (畫異)，跳過推論")
                        ai_judgment = "ERR:HY"
                        response = build_dual_protocol_response(parsed, ai_judgment, [], request_config)
                        response_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                        logger.info(f"[{client_addr}] >> {_response_log_text(response)} (skipped) [{request_context}]")
                        with server_status.lock:
                            server_status.active_inferences = max(0, server_status.active_inferences - 1)
                            server_status.total_err += 1
                            server_status.last_inference_time = response_time
                            server_status.last_judgment_result = {
                                "glass_id": parsed["glass_id"],
                                "model_id": parsed["model_id"],
                                "machine_no": parsed["machine_no"],
                                "judgment": "ERR",
                                "detail": ai_judgment,
                                "time": datetime.now().strftime("%H:%M:%S"),
                                "duration": "0.00s"
                            }
                        self._queue_client_model_switch(parsed)
                        _send_response(client_socket, response, request_context, kind="hy")
                        request_count += 1
                        self._queue_save_results_async(
                            client_addr, parsed, [],
                            ai_judgment, "[]",
                            request_time, response_time, 0.0,
                            False, None, None,
                            client_request_text=request_data,
                            client_response_text=response,
                        )
                        continue

                    # 執行推論與側拍放行判定；主推論 Heatmap 於回覆後儲存。
                    start_time = time.time()
                    InferenceLogCapture.start_capture()
                    ai_judgment, ng_details, inference_results, is_duplicate, omit_image_raw, aoi_report, omit_overexposed, omit_overexposure_info, within_spec_info = self._process_request(parsed)
                    from capi_mark_shadow import consume_mark_shadow_request_results

                    mark_shadow_result_ids = consume_mark_shadow_request_results()
                    processing_seconds = time.time() - start_time

                    # 重複投片時在 LOG 標記
                    if is_duplicate:
                        logger.warning(f"[{client_addr}] [DUPLICATE_PANEL] 重複投片，已選取最新圖片推論，判定={ai_judgment}")

                    # 組裝回覆
                    response = build_dual_protocol_response(
                        parsed,
                        ai_judgment,
                        inference_results,
                        request_config,
                    )

                    response_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

                    dup_tag = " [DUPLICATE]" if is_duplicate else ""
                    logger.info(f"[{client_addr}] >> {_response_log_text(response)} ({processing_seconds:.2f}s){dup_tag} [{request_context}]")
                    
                    # 更新全域狀態 - 判定結果與推論結束
                    j_simple = "OK" if ai_judgment in ("OK", "OK-i", "OK-s") else ("NG" if ai_judgment.startswith("NG") else "ERR")
                    with server_status.lock:
                        server_status.active_inferences = max(0, server_status.active_inferences - 1)
                        server_status.last_inference_time = response_time
                        if j_simple == "OK": server_status.total_ok += 1
                        elif j_simple == "NG": server_status.total_ng += 1
                        else: server_status.total_err += 1
                        
                        server_status.last_judgment_result = {
                            "glass_id": parsed["glass_id"],
                            "model_id": parsed["model_id"],
                            "machine_no": parsed["machine_no"],
                            "judgment": j_simple,
                            "detail": ai_judgment if ai_judgment in ("OK-i", "OK-s") or j_simple != "OK" else "OK",
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "duration": f"{processing_seconds:.2f}s"
                        }

                    self._queue_client_model_switch(parsed)
                    # 🚀 先發送回覆（不等 Heatmap 儲存）
                    try:
                        _send_response(client_socket, response, request_context)
                        request_count += 1

                        # 停止日誌擷取
                        captured_log = InferenceLogCapture.stop_capture()

                        # 🔄 非同步儲存 Heatmap + DB（背景執行，不阻塞下一筆請求）
                        self._queue_save_results_async(
                            client_addr, parsed, inference_results,
                            ai_judgment, ng_details,
                            request_time, response_time, processing_seconds,
                            is_duplicate, aoi_report,
                            omit_image_raw,
                            captured_log,
                            omit_overexposed, omit_overexposure_info,
                            within_spec_info,
                            client_request_text=request_data,
                            client_response_text=response,
                            mark_shadow_result_ids=mark_shadow_result_ids,
                            side_white_enabled=bool(getattr(request_config, "side_white_detection_enabled", False)),
                            side_white_rotate_180=bool(getattr(request_config, "inference_rotate_180_enabled", False)),
                            side_white_params=getattr(request_config, "side_white_detection_params", None),
                            side_white_context=self._snapshot_side_white_context(parsed, request_config),
                        )
                    except BaseException:
                        self._abort_pending_nas_ops(parsed, within_spec_info)
                        raise

                except ProtocolError as e:
                    if not mark_shadow_result_ids:
                        from capi_mark_shadow import consume_mark_shadow_request_results

                        mark_shadow_result_ids = consume_mark_shadow_request_results()
                    InferenceLogCapture.stop_capture()  # 清除擷取緩衝區
                    if inference_started:
                        with server_status.lock:
                            server_status.active_inferences = max(0, server_status.active_inferences - 1)
                    logger.error(f"[{client_addr}] Protocol error: {e}")
                    error_msg = f"ERR:PROTOCOL_ERROR ({str(e)[:80]})"
                    if parsed:
                        response = build_dual_protocol_response(parsed, error_msg, [], request_config)
                    else:
                        response = build_dual_protocol_response(None, error_msg, [], None)
                    try:
                        _send_response(client_socket, response, request_context, kind="protocol_error")
                    except Exception:
                        pass
                    self._save_error_record(
                        request_time,
                        parsed,
                        request_data,
                        str(e),
                        response,
                        mark_shadow_result_ids=mark_shadow_result_ids,
                    )
                    # 協議錯誤不斷線，繼續等待下一筆

                except Exception as e:
                    if not mark_shadow_result_ids:
                        from capi_mark_shadow import consume_mark_shadow_request_results

                        mark_shadow_result_ids = consume_mark_shadow_request_results()
                    InferenceLogCapture.stop_capture()  # 清除擷取緩衝區
                    if inference_started:
                        with server_status.lock:
                            server_status.active_inferences = max(0, server_status.active_inferences - 1)
                    logger.error(f"[{client_addr}] Unexpected error: {e}", exc_info=True)
                    server_status.record_gpu_error(e)
                    error_msg = f"ERR:INTERNAL_ERROR ({type(e).__name__})"
                    if parsed:
                        response = build_dual_protocol_response(parsed, error_msg, [], request_config)
                    else:
                        response = build_dual_protocol_response(None, error_msg, [], None)
                    self._queue_client_model_switch(parsed)
                    try:
                        _send_response(client_socket, response, request_context, kind="internal_error")
                    except Exception:
                        close_reason = "error_response_send_failed"
                        return  # 發送失敗，連線已斷
                    self._save_error_record(
                        request_time,
                        parsed,
                        request_data,
                        str(e),
                        response,
                        mark_shadow_result_ids=mark_shadow_result_ids,
                    )
                    # 內部錯誤不斷線，繼續等待下一筆

        except (ConnectionResetError, BrokenPipeError, OSError) as e:
            close_reason = "socket_error"
            logger.error(
                "[TCP_SOCKET_ERROR] %s error=%s errno=%s detail=%s",
                request_context, type(e).__name__, getattr(e, "errno", None), e,
                exc_info=True,
            )
            # 連線層級錯誤 — 客戶端強制斷開
            logger.info(f"[{client_addr}] Connection lost: {e}")

        finally:
            try:
                client_socket.close()
            except Exception:
                pass
                
            # 清理連線狀態
            with server_status.lock:
                server_status.active_connections = max(0, server_status.active_connections - 1)
                
                if client_key in server_status.connected_machines:
                    server_status.connected_machines.remove(client_key)
                if machine_label and machine_label in server_status.connected_machines:
                    server_status.connected_machines.remove(machine_label)
                    
            logger.info(f"[{client_addr}] Connection closed (handled {request_count} request(s))")
            logger.info(
                "[TCP_CLOSE] %s reason=%s requests_received=%s handled=%s duration_s=%.3f",
                request_context, close_reason, request_no, request_count,
                time.monotonic() - connected_at,
            )

    def _load_within_spec_rules_for_inference(self, inferencer: Optional[CAPIInferencer]) -> Dict[str, Any]:
        rules = None
        try:
            raw = self.db.get_config_param("within_spec_judgment_rules") if self.db else None
            if isinstance(raw, dict) and "decoded_value" in raw:
                rules = raw.get("decoded_value")
            elif isinstance(raw, dict) and "param_value" in raw:
                try:
                    rules = json.loads(raw.get("param_value") or "{}")
                except Exception:
                    rules = None
            elif isinstance(raw, str) and raw.strip():
                try:
                    rules = json.loads(raw)
                except Exception:
                    rules = None
            elif isinstance(raw, dict):
                rules = raw
        except Exception as e:
            logger.warning("Failed to load within-spec rules from DB: %s", e)

        if not rules and inferencer is not None:
            rules = getattr(getattr(inferencer, "config", None), "within_spec_judgment_rules", None)
        if not rules:
            rules = CAPIConfig().within_spec_judgment_rules
        return CAPIConfig._normalize_within_spec_judgment_rules(rules)

    def _evaluate_within_spec_for_inference(
        self,
        parsed: Dict[str, Any],
        results: List[ImageResult],
        inferencer: Optional[CAPIInferencer],
    ) -> Optional[Dict[str, Any]]:
        started = time.time()
        nas_within_operation = None
        context = {
            "glass_id": parsed.get("glass_id", ""),
            "model_id": parsed.get("model_id", ""),
            "machine_no": parsed.get("machine_no", ""),
            "machine_judgment": parsed.get("machine_judgment", ""),
        }
        try:
            detail = {
                "model_id": parsed.get("model_id", ""),
                "machine_id": parsed.get("model_id", ""),
                "machine_no": parsed.get("machine_no", ""),
                "images": results_to_db_data(results, {}),
                "source": "inference",
            }
            _attach_runtime_dust_masks_to_within_spec_detail(detail, results)
            _attach_no_detect_regions_to_within_spec_detail(
                detail,
                inferencer,
                parsed.get("model_id", ""),
            )
            visual_dir, visual_prefix = _within_spec_auto_visual_output(
                str(getattr(getattr(self, "heatmap_manager", None), "base_dir", "") or ""),
                parsed.get("glass_id", ""),
            )
            station = getattr(self, "station_adapter", None) or getattr(inferencer, "station_adapter", None)
            deferred_visual_jobs = [] if use_capi_aoi_fast_path(
                getattr(inferencer, "config", None), getattr(station, "profile", ""),
            ) else None
            from contextlib import nullcontext
            root = getattr(getattr(self, "heatmap_manager", None), "base_dir", None)
            capture = (producer_capture(self.db, visual_dir, heatmap_root=root, timeout=0.3)
                       if deferred_visual_jobs is None else nullcontext(None))
            with capture as nas_within_operation:
                eval_result = _evaluate_within_spec_suggestion_detail(
                    detail,
                    self._load_within_spec_rules_for_inference(inferencer),
                    parsed.get("model_id", ""),
                    visual_output_dir=visual_dir,
                    visual_url_prefix=visual_prefix,
                    rotate_180=bool(getattr(inferencer, "_rotate_detection_images_180", False)),
                    deferred_visual_jobs=deferred_visual_jobs,
                    station_adapter=station,
                )
            suggestion = eval_result.get("suggestion")
            panel_totals = eval_result.get("panel_totals") or []
            panel_within = bool(panel_totals) and all(bool(item.get("within")) for item in panel_totals)
            eval_result["source"] = "inference"
            eval_result["inference_context"] = context
            converted = bool(suggestion and suggestion.get("suggested") and panel_within)
            panel_reason = _format_within_spec_panel_summary(eval_result)
            if converted:
                reason = panel_reason or suggestion.get("reason", "")
                status = "within_spec"
            elif suggestion and suggestion.get("suggested"):
                reason = panel_reason or "部分項目符合規格內，但整片 PANEL 尚有項目未符合"
                status = "not_within_spec"
            elif panel_totals:
                reason = panel_reason or "未符合規格內條件"
                status = "not_within_spec"
            else:
                reason = panel_reason or "未取得可比對的規格內點數結果"
                status = "not_evaluable"
            saved_suggestion = suggestion if converted else None
            if saved_suggestion and reason:
                saved_suggestion = dict(saved_suggestion)
                saved_suggestion["reason"] = reason
            eval_result["inference_auto_decision"] = {
                "converted_to_ok_i": converted,
                "status": status,
                "reason": reason,
                "requires_all_panel_totals_within": True,
            }

            logger.info(
                "[within-spec] Glass=%s decision_ms=%.1f deferred_visuals=%d",
                parsed.get("glass_id", ""), (time.time() - started) * 1000,
                len(deferred_visual_jobs or []),
            )
            return {
                "suggestion": saved_suggestion,
                "raw_suggestion": suggestion,
                "detail": eval_result,
                "processing_seconds": time.time() - started,
                "converted": converted,
                "status": status,
                "reason": reason,
                "_visual_jobs": deferred_visual_jobs,
                "_visual_dir": visual_dir,
                "_nas_operation": nas_within_operation,
            }
        except Exception as e:
            if nas_within_operation:
                self.db.abort_nas_scope(nas_within_operation)
            logger.warning(
                "Within-spec inference check failed for glass=%s: %s",
                parsed.get("glass_id", ""),
                e,
                exc_info=True,
            )
            return {
                "suggestion": None,
                "raw_suggestion": None,
                "detail": {
                    "source": "inference",
                    "inference_context": context,
                    "inference_auto_decision": {
                        "converted_to_ok_i": False,
                        "status": "check_failed",
                        "reason": f"規格內檢查失敗：{type(e).__name__}",
                        "requires_all_panel_totals_within": True,
                    },
                    "error_message": str(e),
                    "steps": [{"message": "推論階段規格內檢查失敗", "error": str(e)}],
                },
                "processing_seconds": time.time() - started,
                "converted": False,
                "status": "check_failed",
                "reason": f"規格內檢查失敗：{type(e).__name__}",
                "error_message": str(e),
            }

    def _use_client_product_resolution(self) -> bool:
        """CarUX 廠別：產品解析度採用 Client 傳入值，不依機種第六碼查表。"""
        server_config = getattr(self, "server_config", None) or {}
        facility = str((server_config.get("mes_report") or {}).get("facility") or "")
        return facility.strip().upper() == "CARUX"

    def _process_request(
        self,
        parsed: Dict,
    ) -> Tuple[str, str, List, bool, Any, Dict, bool, str, Optional[Dict[str, Any]]]:
        """
        處理推論與側拍放行判定（主推論 Heatmap 於背景儲存）

        Returns:
            (ai_judgment, ng_details_json, inference_results, ..., within_spec_info)
            - inference_results: List[ImageResult] 供背景儲存使用
        """
        # 依 model_id 取得對應推論器（per-machine dispatcher）
        parsed.pop("_side_white_payload", None)
        parsed.pop("_side_white_output_dir", None)
        parsed.pop("front_decision", None)
        parsed.pop("aoi_passthrough_records", None)
        model_id = parsed.get("model_id", "")
        inferencer = self._get_or_create_inferencer(model_id)

        # 檢查推論器
        if inferencer is None:
            return "ERR:MODEL_NOT_LOADED", "[]", [], False, None, {}, False, "", None

        use_client_res = self._use_client_product_resolution()
        product_resolution = resolve_request_product_resolution(
            model_id,
            getattr(inferencer.config, "model_resolution_map", None),
            client_resolution=parsed.get("resolution"),
            use_client_resolution=use_client_res,
        )
        if use_client_res:
            parsed["_resolved_product_resolution"] = product_resolution
        station_adapter = (
            getattr(self, "station_adapter", None)
            or getattr(inferencer, "station_adapter", None)
            or create_station_adapter("capi")
        )

        # 原日期不存在才依序找隔日、昨日；同步實際路徑供 DB 與背景檢查使用。
        # 原始通訊內容仍由 client_request_text 保留。
        parsed["image_dir"], panel_dir = resolve_panel_image_directory(
            parsed["image_dir"], self.path_mapping,
        )
        image_dir = str(panel_dir)

        if not panel_dir.exists():
            return f"ERR:DIR_NOT_FOUND ({image_dir})", "[]", [], False, None, {}, False, "", None

        if not panel_dir.is_dir():
            return f"ERR:NOT_A_DIR ({image_dir})", "[]", [], False, None, {}, False, "", None

        logger.info(f"Inference directory: {panel_dir}")
        carux_report_only = uses_carux_report(
            getattr(self, "server_config", None), parsed.get("machine_no"),
        )
        carux_report_dir = resolve_carux_report_dir(
            getattr(self, "server_config", None), parsed.get("machine_no"), panel_dir,
        )

        aoi_report_override = None
        image_abnormal_enabled = bool(
            getattr(inferencer.config, "image_abnormal_detection_enabled", False)
        )
        direct_aoi_report = (
            getattr(station_adapter, "profile", "capi") == "aapi"
        )
        if image_abnormal_enabled or direct_aoi_report:
            try:
                aoi_report_override = inferencer._parse_aoi_report_txt(
                    panel_dir,
                    glass_id=parsed.get("glass_id", ""),
                    machine_judgment=parsed.get("machine_judgment", ""),
                    report_payload=parsed.get("aoi_report_payload", ""),
                    **({"carux_report_dir": carux_report_dir, "model_id": model_id,
                        "carux_report_only": True} if carux_report_only else {}),
                )
            except Exception as exc:
                logger.error(
                    "AOI report parse failed: Glass=%s Station=%s Error=%s",
                    parsed.get("glass_id", ""),
                    getattr(station_adapter, "profile", "capi"),
                    exc,
                    exc_info=True,
                )
                return (
                    f"ERR:AOI_REPORT_FAILED ({type(exc).__name__}: {str(exc)[:100]})",
                    "[]", [], False, None, {}, False, "", None,
                )

        if image_abnormal_enabled:
            image_abnormal = check_image_abnormal_precheck(
                panel_dir,
                inferencer.config,
                report_prefixes=list((aoi_report_override or {}).keys()),
                product_resolution=product_resolution,
                rotate_180=getattr(inferencer, "_rotate_detection_images_180", False),
                image_prefix_resolver=station_adapter.image_prefix,
                screen_alias_resolver=station_adapter.model_prefix,
                boundary_reference_priority=station_adapter.boundary_reference_priority,
                station_profile=station_adapter.profile,
            )
            if image_abnormal:
                screen = image_abnormal["screen"]
                detail = image_abnormal["detail"]
                logger.warning(
                    "畫異預檢命中: Glass=%s Screen=%s Image=%s %s",
                    parsed.get("glass_id", ""),
                    screen,
                    image_abnormal.get("image_name", ""),
                    detail,
                )
                return f"ERR:HY:{screen}", "[]", [], False, None, {}, False, "", None

        # GPU 排隊 — 確保同一時刻只有一個推論任務使用 GPU
        # 注意：Heatmap 儲存已移至背景執行，GPU lock 只保護推論
        with self._gpu_lock, panel_image_cache(
            enabled=use_capi_aoi_fast_path(inferencer.config, station_adapter.profile),
            panel=str(panel_dir),
        ):
            logger.info(
                "[inference-perf] revision=2 hostname=%s station=%s aoi_fast_path=%s source=%s",
                getattr(self, "station_hostname", socket.gethostname()),
                station_adapter.profile,
                use_capi_aoi_fast_path(inferencer.config, station_adapter.profile),
                Path(__file__).resolve(),
            )
            try:
                # 呼叫 process_panel 進行推論
                panel_result = inferencer.process_panel(
                    panel_dir,
                    cpu_workers=self.cpu_workers,
                    product_resolution=product_resolution,
                    bomb_info=parsed.get("bomb_info"),
                    model_id=parsed.get("model_id"),
                    machine_no=parsed.get("machine_no"),
                    glass_id=parsed.get("glass_id"),
                    aoi_report_override=aoi_report_override,
                    machine_judgment=parsed.get("machine_judgment"),
                    client_product_resolution=(
                        product_resolution if use_client_res else None
                    ),
                    **({"carux_report_dir": carux_report_dir, "carux_report_only": True}
                       if carux_report_only else {}),
                )

                # process_panel 回傳: (results, omit_vis, omit_overexposed, omit_info, is_duplicate, omit_image, aoi_report)
                results = panel_result[0]
                omit_overexposed = panel_result[2] if len(panel_result) > 2 else False
                omit_overexposure_info = panel_result[3] if len(panel_result) > 3 else ""
                is_duplicate = panel_result[4]
                omit_image_raw = panel_result[5] if len(panel_result) > 5 else None
                aoi_report = panel_result[6] if len(panel_result) > 6 else {}
                passthrough_defects = [
                    defect for defects in (aoi_report or {}).values()
                    for defect in defects
                    if defect.defect_code in AOI_PASSTHROUGH_CODES
                ]

                try:
                    white_frame_path = station_adapter.find_white_frame_image(panel_dir)
                    if white_frame_path is not None:
                        white_frame_kwargs = _white_frame_aoi_kwargs(
                            station_adapter, aoi_report, inferencer.config, model_id,
                            bomb_info=parsed.get("bomb_info"), product_resolution=product_resolution,
                        )
                        white_frame_inspection = inspect_white_frame_image(
                            white_frame_path,
                            rotate_180=getattr(
                                inferencer,
                                "_rotate_detection_images_180",
                                False,
                            ),
                            **white_frame_kwargs,
                        )
                        white_result = _white_frame_image_result(white_frame_inspection)
                        results.append(white_result)
                        payload = white_frame_inspection.payload
                        side_summary = ", ".join(
                            f"{side}={payload.get('sides', {}).get(side, {}).get('status', 'UNKNOWN')}"
                            for side in ("top", "right", "bottom", "left")
                        )
                        logger.info(
                            "[WHITE_FRAME] Image=%s Algorithm=%s Status=%s Sides=[%s] "
                            "Angle=%s TT=%sms FormalJudgment=%s Reason=%s",
                            white_frame_path.name,
                            payload.get("algorithm", "white-frame-cv-v1"),
                            payload.get("status", "UNREADABLE"),
                            side_summary,
                            payload.get("angle_deg", "-"),
                            payload.get("processing_ms", 0),
                            "NG" if payload.get("status") == "NG" else "unchanged",
                            payload.get("reason", "-") or "-",
                        )
                except Exception as exc:
                    logger.warning(
                        "[WHITE_FRAME] Inspection failed: %s",
                        exc,
                        exc_info=True,
                    )

                if is_duplicate:
                    logger.warning(
                        f"重複投片 (DUPLICATE_PANEL): {panel_dir} — "
                        f"已依建立時間選出最新圖片繼續推論，結果將標記 [DUPLICATE]"
                    )

                if not results:
                    return "ERR:NO_IMAGES_FOUND", "[]", [], False, None, {}, False, "", None

                # 彙總判定
                ai_judgment, ng_details = aggregate_judgment(results)

                # 加上 CV Edge 判定
                for result in results:
                    if hasattr(result, 'edge_defects') and result.edge_defects:
                        ai_judgment, ng_details = append_cv_edge_to_judgment(
                            ai_judgment, ng_details, result.edge_defects, result.image_path.stem
                        )

                within_spec_info = None
                ai_judgment, ng_details, within_spec_info = resolve_front_judgment(
                    parsed, results, ai_judgment, ng_details, passthrough_defects,
                    lambda: self._evaluate_within_spec_for_inference(parsed, results, inferencer),
                )

                if getattr(inferencer.config, "side_white_detection_enabled", False):
                    side_base = Path(getattr(getattr(self, "heatmap_manager", None), "base_dir", "heatmaps"))
                    output_dir = (side_base
                                  / datetime.now().strftime("%Y%m%d") / f"side_white_{uuid.uuid4().hex}")
                    with producer_capture(self.db, output_dir, timeout=0.3) as nas_side_operation:
                        ai_judgment = apply_side_white_inference(
                            parsed, results, ai_judgment, ng_details, aoi_report, inferencer.config,
                            output_dir, self._snapshot_side_white_context(parsed, inferencer.config),
                        )
                    if nas_side_operation:
                        parsed["_nas_side_operation"] = nas_side_operation

                # All score/judgment computation is complete. Keep the GPU lock
                # until optional cache maintenance finishes; never reacquire it.
                self._maybe_clear_cuda_cache_after_panel(glass_id=parsed.get("glass_id", ""))
                return ai_judgment, ng_details, results, is_duplicate, omit_image_raw, aoi_report, omit_overexposed, omit_overexposure_info, within_spec_info

            except Exception as e:
                self._abort_pending_nas_ops(parsed, locals().get("within_spec_info"))
                logger.error(f"Inference error: {e}", exc_info=True)
                server_status.record_gpu_error(e)
                return f"ERR:INFERENCE_FAILED ({type(e).__name__}: {str(e)[:100]})", "[]", [], False, None, {}, False, "", None

    def _abort_pending_nas_ops(self, parsed: Optional[Dict], within_spec_info: Optional[Dict]):
        """Abort any pre-response NAS scopes if handoff to async save did not occur."""
        db = getattr(self, "db", None)
        if db is None:
            return
        ops = []
        if isinstance(parsed, dict):
            side_op = parsed.pop("_nas_side_operation", None)
            if side_op:
                ops.append(side_op)
        if isinstance(within_spec_info, dict):
            within_op = within_spec_info.pop("_nas_operation", None)
            if within_op:
                ops.append(within_op)
        for op in ops:
            try:
                db.abort_nas_scope(op)
            except Exception:
                logger.exception("Unable to abort pending NAS producer scope")


    def _save_results_async(
        self,
        client_addr: tuple,
        parsed: Dict,
        results: List,
        ai_judgment: str,
        ng_details: str,
        request_time: str,
        response_time: str,
        processing_seconds: float,
        is_duplicate: bool = False,
        aoi_report: Optional[Dict] = None,
        omit_image_raw: Any = None,
        inference_log: str = "",
        omit_overexposed: bool = False,
        omit_overexposure_info: str = "",
        within_spec_info: Optional[Dict[str, Any]] = None,
        client_request_text: str = "",
        client_response_text: str = "",
        mark_shadow_result_ids: Optional[List[int]] = None,
        side_white_enabled: bool = False,
        side_white_rotate_180: bool = False,
        side_white_params: Optional[Dict] = None,
        side_white_context: Optional[Dict] = None,
    ):
        """
        非同步儲存 Heatmap 和 DB 記錄（在背景執行緒中執行）

        此方法在回覆客戶端後才執行，不影響回應速度。
        """
        save_start = time.time()
        nas_heatmap_operation = None
        nas_side_operation = parsed.pop("_nas_side_operation", None)
        nas_within_operations = []
        try:
            record_inferencer = None

            if within_spec_info:
                inline_operation = within_spec_info.pop("_nas_operation", None)
                if inline_operation:
                    nas_within_operations.append(inline_operation)
                visual_dir = within_spec_info.pop("_visual_dir", None)
                visual_jobs = within_spec_info.pop("_visual_jobs", None)
                if visual_jobs:
                    root = getattr(getattr(self, "heatmap_manager", None), "base_dir", None)
                    within_scope = visual_dir
                    if not within_scope and isinstance(visual_jobs[0], dict):
                        within_scope = (visual_jobs[0].get("kwargs") or {}).get("output_dir")
                    within_scope = within_scope or root
                    with producer_capture(self.db, within_scope, heatmap_root=root, timeout=3.0) as nas_within_operation:
                        _flush_within_spec_visual_jobs(visual_jobs)
                    if nas_within_operation:
                        nas_within_operations.append(nas_within_operation)

            # 儲存熱力圖
            heatmap_info = {}
            if results:
                try:
                    # 使用與推論時相同的 inferencer（per-machine dispatcher）
                    if record_inferencer is None:
                        record_inferencer = self._get_or_create_inferencer(parsed.get("model_id", ""))
                    heatmap_scope = getattr(self.heatmap_manager, "base_dir", None)
                    extra_heatmap_kwargs = {}
                    if hasattr(self.heatmap_manager, "get_save_dir") and callable(self.heatmap_manager.get_save_dir):
                        hm_date = time.strftime("%Y%m%d")
                        run_tag = f"run_{datetime.now().strftime('%H%M%S_%f')}_{uuid.uuid4().hex[:6]}"
                        heatmap_scope = self.heatmap_manager.get_save_dir(
                            parsed["glass_id"], date_str=hm_date, run_tag=run_tag,
                        )
                        extra_heatmap_kwargs = {"date_str": hm_date, "run_tag": run_tag}
                    with producer_capture(self.db, heatmap_scope, timeout=3.0) as nas_heatmap_operation:
                        heatmap_info = self.heatmap_manager.save_panel_heatmaps(
                            glass_id=parsed["glass_id"],
                            results=results,
                            inferencer=record_inferencer,
                            save_overview=self.save_overview,
                            save_tile_detail=self.save_tile_detail,
                            omit_image=omit_image_raw,
                            **extra_heatmap_kwargs,
                        )
                except Exception as e:
                    nas_heatmap_operation = None
                    logger.error(f"[{client_addr}] Async heatmap save error: {e}")

            # 轉換為 DB 格式
            image_results_data = results_to_db_data(results, heatmap_info) if results else []

            # 儲存到資料庫
            total_images = len(image_results_data)
            ng_images = sum(1 for d in image_results_data if d.get("is_ng"))
            aoi_report_has_defects = _aoi_report_has_defects(aoi_report)
            stored_machine_judgment = _stored_machine_judgment_for_record(
                parsed["machine_judgment"],
                results,
                aoi_report,
            )
            if stored_machine_judgment != parsed["machine_judgment"]:
                if aoi_report_has_defects and stored_machine_judgment == "NG":
                    logger.info(
                        "[AOI_REPORT_MACHINE_NG] Glass=%s machine_judgment %s -> NG for DB storage",
                        parsed.get("glass_id", ""),
                        parsed.get("machine_judgment", ""),
                    )
                else:
                    logger.info(
                        "[BOMB_ONLY_PANEL] Glass=%s machine_judgment %s -> OK for DB storage",
                        parsed.get("glass_id", ""),
                        parsed.get("machine_judgment", ""),
                    )

            # 組合 error_message：重複投片加上標記
            if is_duplicate:
                dup_note = "[DUPLICATE_PANEL] 重複投片，已依建立時間選取最新圖片推論"
                err_suffix = ai_judgment if ai_judgment.startswith("ERR") else ""
                error_message = f"{dup_note}\n{err_suffix}".strip()
            else:
                error_message = ai_judgment if ai_judgment.startswith("ERR") else ""

            if within_spec_info:
                within_spec_note = _format_within_spec_inference_note(within_spec_info, WITHIN_SPEC_LOGS_URL)
                inference_log = f"{(inference_log or '').rstrip()}\n{within_spec_note}".strip()

            client_bomb_info_str = json.dumps(parsed["bomb_info"], ensure_ascii=False) if parsed.get("bomb_info") else ""
            preprocess_pipeline = getattr(
                getattr(record_inferencer, "config", None),
                "image_preprocess_pipeline",
                [],
            )
            preprocess_pipelines = getattr(
                getattr(record_inferencer, "config", None),
                "image_preprocess_pipelines",
                {},
            )
            from capi_image_preprocess_lab import summarize_preprocess_timings
            preprocess_timing = summarize_preprocess_timings(
                getattr(r, "preprocess_steps", []) for r in results
            )

            # 序列化 AOI 機台檢測座標 (TXT 報告解析結果)
            aoi_machine_coords_str = _serialize_aoi_machine_coords(aoi_report)

            record_id = self.db.save_inference_record(
                glass_id=parsed["glass_id"],
                model_id=parsed["model_id"],
                machine_no=parsed["machine_no"],
                resolution=parsed["resolution"],
                machine_judgment=stored_machine_judgment,
                ai_judgment=ai_judgment,
                image_dir=parsed["image_dir"],
                total_images=total_images,
                ng_images=ng_images,
                ng_details=ng_details,
                request_time=request_time,
                response_time=response_time,
                processing_seconds=processing_seconds,
                heatmap_dir=heatmap_info.get("dir", ""),
                error_message=error_message,
                client_bomb_info=client_bomb_info_str,
                client_request_text=client_request_text,
                client_response_text=client_response_text,
                aoi_machine_coords=aoi_machine_coords_str,
                image_results_data=image_results_data,
                inference_log=inference_log,
                omit_overexposed=int(omit_overexposed),
                omit_overexposure_info=omit_overexposure_info,
                image_preprocess_pipeline=preprocess_pipeline,
                image_preprocess_pipelines=preprocess_pipelines,
                image_preprocess_timing=preprocess_timing,
                **({"nas_operations": [nas_heatmap_operation]} if nas_heatmap_operation else {}),
            )
            nas_heatmap_operation = None

            all_mark_shadow_result_ids = sorted(
                {
                    int(getattr(result, "mark_shadow_result_id", 0) or 0)
                    for result in results
                    if int(getattr(result, "mark_shadow_result_id", 0) or 0) > 0
                }.union(
                    {
                        int(result_id)
                        for result_id in (mark_shadow_result_ids or [])
                        if int(result_id or 0) > 0
                    }
                )
            )
            if all_mark_shadow_result_ids:
                try:
                    from capi_mark_shadow import (
                        link_mark_shadow_results_to_inference,
                    )

                    linked_count = link_mark_shadow_results_to_inference(
                        all_mark_shadow_result_ids,
                        record_id,
                    )
                    if linked_count != len(all_mark_shadow_result_ids):
                        logger.warning(
                            "MARK inference link incomplete: record_id=%s "
                            "mark_result_ids=%s linked=%s",
                            record_id,
                            all_mark_shadow_result_ids,
                            linked_count,
                        )
                except Exception as exc:
                    logger.warning(
                        "MARK inference link failed: record_id=%s "
                        "mark_result_ids=%s error=%s",
                        record_id,
                        all_mark_shadow_result_ids,
                        exc,
                    )

            if within_spec_info:
                self.db.save_within_spec_review_log(
                    client_record_id=None,
                    inference_record_id=record_id,
                    suggestion=within_spec_info.get("suggestion"),
                    detail=within_spec_info.get("detail") or {},
                    processing_seconds=within_spec_info.get("processing_seconds", 0.0),
                    error_message=within_spec_info.get("error_message", ""),
                    source="inference",
                    nas_generation=0,
                    **({"nas_operations": nas_within_operations} if nas_within_operations else {}),
                )
                nas_within_operations = []

            if parsed.get("_side_white_payload") is not None:
                self.db.save_side_white_result(
                    record_id, parsed["_side_white_payload"],
                    heatmap_dir=parsed.get("_side_white_output_dir", ""),
                    nas_generation=0,
                    **({"nas_operations": [nas_side_operation]} if nas_side_operation else {}),
                )
                nas_side_operation = None
            elif side_white_enabled:
                from capi_side_white import prepare_aoi_context
                side_context = prepare_aoi_context(
                    side_white_context, aoi_machine_coords_str, ng_details, image_results_data,
                    rotate_180=side_white_rotate_180, formal_results=results,
                )
                if side_context is not None:
                    self._save_side_white_result(record_id, parsed, heatmap_info, side_white_rotate_180,
                                                 side_white_params, side_context, nas_generation=0)

            dup_tag = " [DUPLICATE]" if is_duplicate else ""
            save_time = time.time() - save_start
            logger.info(f"[{client_addr}] Async save completed: heatmap+DB in {save_time:.2f}s{dup_tag}")

        except Exception as e:
            if nas_heatmap_operation:
                self.db.abort_nas_scope(nas_heatmap_operation)
            logger.error(f"[{client_addr}] Async save failed: {e}", exc_info=True)
        finally:
            if nas_side_operation:
                self.db.abort_nas_scope(nas_side_operation)
            for operation in nas_within_operations:
                self.db.abort_nas_scope(operation)


    def _snapshot_side_white_context(self, parsed, config):
        if not getattr(config, "side_white_detection_enabled", False):
            return None
        from capi_side_white import snapshot_context
        warning = ""
        try:
            inferencer = self._get_or_create_inferencer(parsed.get("model_id", ""))
            edge_config = getattr(getattr(inferencer, "edge_inspector", None), "config", None)
        except Exception as exc:
            edge_config = None
            warning = f"不檢測區域快照無法取得：{exc}"
        context = snapshot_context(config, edge_config, parsed)
        if warning:
            context["zone_warning"] = warning
        context["station_profile"] = getattr(self, "station_profile", "capi")
        return context

    def _save_side_white_result(self, record_id, parsed, heatmap_info, rotate_180, params=None, context=None, *, nas_generation=None):
        """Run after the formal response; side results never enter ImageResult aggregation."""
        from capi_side_white import inspect_side_white_folder

        base_dir = Path(heatmap_info["dir"]) if heatmap_info.get("dir") else (
            Path(getattr(getattr(self, "heatmap_manager", None), "base_dir", "heatmaps"))
            / datetime.now().strftime("%Y%m%d"))
        output_dir = base_dir / f"side_white_{record_id}"
        folder = Path(resolve_unc_path(parsed["image_dir"], self.path_mapping))
        with producer_capture(self.db, output_dir) as nas_operation:
            payload = inspect_side_white_folder(folder, output_dir, rotate_180=rotate_180,
                                                params=params, context=context)
        try:
            self.db.save_side_white_result(record_id, payload, heatmap_dir=str(output_dir.resolve()) if payload.get("artifacts") else "", nas_generation=nas_generation,
                                           **({"nas_operations": [nas_operation]} if nas_operation else {}))
            nas_operation = None
            mapping = payload.get("mapping", {})
            logger.info("[SIDE_WHITE] record=%s status=%s candidates=%s TT=%sms mapping=%s geometry=%s "
                        "side=%s front=%s rotation=%s reason=%s formal_judgment=unchanged",
                        record_id, payload["status"], len(payload["candidates"]), payload.get("processing_ms", 0),
                        mapping.get("status"), mapping.get("front_geometry_source"),
                        payload.get("side_image"), payload.get("front_image"), rotate_180,
                        payload.get("reason") or mapping.get("reason", ""))
        except Exception as exc:
            if nas_operation:
                self.db.abort_nas_scope(nas_operation)
            logger.warning("[SIDE_WHITE] Result save failed for record=%s: %s", record_id, exc, exc_info=True)

    def _save_error_record(
        self,
        request_time: str,
        parsed: Optional[Dict],
        raw_data: Optional[str],
        error: str,
        client_response_text: str = "",
        mark_shadow_result_ids: Optional[List[int]] = None,
    ):
        """儲存錯誤記錄到資料庫"""
        try:
            record_id = self.db.save_inference_record(
                glass_id=parsed["glass_id"] if parsed else "",
                model_id=parsed["model_id"] if parsed else "",
                machine_no=parsed["machine_no"] if parsed else "",
                resolution=parsed["resolution"] if parsed else (0, 0),
                machine_judgment=parsed["machine_judgment"] if parsed else "",
                ai_judgment="ERR",
                image_dir=parsed["image_dir"] if parsed else "",
                total_images=0, ng_images=0, ng_details="[]",
                request_time=request_time,
                response_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                processing_seconds=0.0,
                error_message=f"{error}\nRaw: {raw_data[:200] if raw_data else 'N/A'}",
                client_request_text=raw_data or "",
                client_response_text=client_response_text or "",
            )
        except Exception as db_err:
            logger.error(f"Failed to save error record: {db_err}")
            return

        if mark_shadow_result_ids:
            try:
                from capi_mark_shadow import (
                    link_mark_shadow_results_to_inference,
                )

                link_mark_shadow_results_to_inference(
                    mark_shadow_result_ids,
                    record_id,
                )
            except Exception as exc:
                logger.warning(
                    "MARK error-record link failed: record_id=%s "
                    "mark_result_ids=%s error=%s",
                    record_id,
                    mark_shadow_result_ids,
                    exc,
                )


# ── CLI ────────────────────────────────────────────────

def main():
    station_name = resolve_station_profile_from_hostname(
        socket.gethostname(),
        default_if_unknown="capi",
    ).upper()
    parser = argparse.ArgumentParser(description=f"{station_name} AI Inference Server")
    parser.add_argument(
        "--config", "-c",
        default="server_config.yaml",
        help="Server configuration YAML file (default: server_config.yaml)"
    )
    parser.add_argument(
        "--test-protocol",
        action="store_true",
        help="Run protocol parsing tests and exit"
    )
    parser.add_argument(
        "--training-only",
        action="store_true",
        help="Training-only mode: skip inferencer load and TCP listener, "
             "leave full GPU available for the training subprocess."
    )
    args = parser.parse_args()

    if args.test_protocol:
        _run_protocol_tests()
        return

    # 檢查設定檔
    if not Path(args.config).exists():
        print(f"Error: Config file not found: {args.config}")
        sys.exit(1)

    # 建立伺服器
    server = CAPIServer(args.config, training_only=args.training_only)

    # Signal handlers
    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}, shutting down...")
        server.stop()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # 啟動伺服器
    server.start()


def _run_protocol_tests():
    """協議解析測試"""
    print("=" * 60)
    print("Protocol Parsing Tests")
    print("=" * 60)

    # Test 1: 正常解析
    test_data = r"AOI@YPB21Y015A13;GN156HCAB6G0S;CAPI1403;1920,1080;OK;\\192.168.2.101\d\TIANMU\yuantu\GN116BCAA240S\20260225\T55BR592AE22"
    parsed = parse_request(test_data)
    assert parsed["glass_id"] == "YPB21Y015A13", f"glass_id mismatch: {parsed['glass_id']}"
    assert parsed["model_id"] == "GN156HCAB6G0S"
    assert parsed["machine_no"] == "CAPI1403"
    assert parsed["resolution"] == (1920, 1080)
    assert parsed["machine_judgment"] == "OK"
    print(f"✅ Test 1 PASSED: {parsed}")

    # Test 2: 路徑轉換
    path_mapping = {"\\\\192.168.2.101\\d": "/capi01"}
    linux_path = resolve_unc_path(r"\\192.168.2.101\d\TIANMU\yuantu\test", path_mapping)
    assert linux_path == "/capi01/TIANMU/yuantu/test", f"Path mismatch: {linux_path}"
    print(f"✅ Test 2 PASSED: UNC → {linux_path}")

    # Test 3: 回覆組裝
    response = build_qjpg_response({"glass_id": "GLASS001", "resolution": (1920, 1080)}, "OK", [], CAPIConfig())
    expected = "@QJPG-GLASS001;NG;00;OK,"
    assert response == expected, f"Response mismatch: {response}"
    print(f"✅ Test 3 PASSED: {response}")

    # Test 4: NG 判定回覆
    response = build_qjpg_response({"glass_id": "GLASS002", "resolution": (1920, 1080)}, "NG", [], CAPIConfig())
    print(f"✅ Test 4 PASSED: {response}")

    # Test 5: ERR 回覆
    response = build_qjpg_response({"glass_id": "GLASS003", "resolution": (1920, 1080)}, "ERR:MODEL_NOT_LOADED", [], CAPIConfig())
    print(f"✅ Test 5 PASSED: {response}")

    # Test 6: 無效格式
    try:
        parse_request("INVALID DATA")
        print("❌ Test 6 FAILED: should have raised")
    except ProtocolError:
        print("✅ Test 6 PASSED: invalid prefix detected")

    # Test 7: 欄位不足
    try:
        parse_request("AOI@a;b;c")
        print("❌ Test 7 FAILED: should have raised")
    except ProtocolError:
        print("✅ Test 7 PASSED: insufficient fields detected")

    # Test 8: 路徑映射 — 大小寫不敏感
    linux_path = resolve_unc_path(r"\\192.168.2.101\D\data\test", path_mapping)
    assert "/capi01" in linux_path, f"Case insensitive path mismatch: {linux_path}"
    print(f"✅ Test 8 PASSED: case insensitive → {linux_path}")

    print("\n" + "=" * 60)
    print("All protocol tests PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
