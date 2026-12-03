"""Validate model diagnoses and render Traditional Chinese, source-grounded explanations."""

from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field


class VisualAttachment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    tile_key: str
    mime_type: Literal["image/jpeg", "image/png"]
    data_b64: str


class StationEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    evidence: dict[str, str | int | float | bool | None]
    images: list[VisualAttachment] = Field(default_factory=list, max_length=2)


Check = Literal["review_images", "review_tiles", "review_within_spec", "review_log"]

CauseCode = Literal[
    "ai_not_detected",
    "detected_low_score",
    "postprocess_misfilter",
    "within_spec_anomaly",
    "borderline_overkill",
    "dust_or_scratch_overkill",
    "edge_or_side_trigger",
    "confirmed_defect",
    "system_or_input_error",
    "insufficient_evidence",
]


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    evidence_keys: list[str] = Field(min_length=1, max_length=6)
    next_checks: list[Check] = Field(min_length=1, max_length=3)
    suspected_cause: CauseCode | None = None
    visual_summary: str = Field(default="", max_length=300)
    diagnostic_summary: str = Field(default="", max_length=400)
    focus_target: str = Field(default="", max_length=160)


class TokenUsage(BaseModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)


class RunMetrics(BaseModel):
    latency_ms: int = Field(ge=0)
    status: str
    token_usage: TokenUsage | None = None


class Explanation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    suspected_cause: str = ""
    suspected_cause_code: str = ""
    visual_summary: str = ""
    visual_tiles: list[str] = Field(default_factory=list)
    conclusion: str
    evidence_chain: list[str]
    key_points: list[str] = Field(default_factory=list, max_length=4)
    next_checks: list[str]
    missing_data: list[str]
    trace_id: str
    metrics: RunMetrics | None = None


class ErrorResponse(BaseModel):
    detail: str
    trace_id: str
    metrics: RunMetrics | None = None


CAUSE_LABELS = {
    "ai_not_detected": "疑似漏檢：AI 完全未檢出",
    "detected_low_score": "疑似漏檢：有檢出但分數偏低",
    "postprocess_misfilter": "疑似漏檢：後處理誤濾（灰塵／刮痕／排除區）",
    "within_spec_anomaly": "規格內判定異常或放行爭議",
    "borderline_overkill": "疑似過檢：壓線超標或無明顯實物缺陷",
    "dust_or_scratch_overkill": "疑似過檢：灰塵遮罩不足或表面刮痕／髒污",
    "edge_or_side_trigger": "邊緣規則、過曝或側拍觸發",
    "confirmed_defect": "明確異常：熱區與數值一致超標",
    "system_or_input_error": "檢測或輸入異常（ERR／畫異）",
    "insufficient_evidence": "資料不足，暫無法初步定因",
}

CHECKS = {
    "review_images": "打開原圖，對照標出的位置。",
    "review_tiles": "放大標出的切片組合圖，核對熱區集中度、AOI 座標與 OMIT 灰塵遮罩。",
    "review_within_spec": "打開規格明細，核對尺寸、點數與未測得點數切片。",
    "review_log": "查看這片的檢查紀錄，確認各步驟的過濾與轉判結果。",
}

LABELS = {
    "final_result": "AI 最終判定", "machine_judgment": "機台判定",
    "total_images": "影像總數", "ng_images": "NG 影像數",
    "processing_seconds": "處理秒數", "omit_overexposed": "OMIT 影像過曝",
    "has_error": "有錯誤訊息", "edge_defect_count": "CV 邊緣缺陷數",
    "side_white_status": "側拍白畫面狀態", "side_white_candidate_count": "側拍候選數",
    "is_ng": "判為 NG", "is_dust_only": "僅灰塵", "lighting": "光源畫面",
    "anomaly_count": "異常數", "max_score": "最高分數",
    "image_index": "所屬影像樣本序號", "tile_id": "切片編號", "score": "分數",
    "score_ratio": "分數／門檻比值", "is_anomaly": "異常標記",
    "is_dust": "疑似灰塵／刮痕標記", "dust_iou": "灰塵遮罩重疊指標",
    "is_bomb": "炸彈模擬缺陷標記", "scratch_filtered": "刮傷已過濾",
    "scratch_score": "刮痕分類分數", "is_exclude_zone": "位於排除區",
    "is_aoi_coord": "AOI 座標切片", "aoi_point_number": "AOI 點位編號",
    "aoi_peak_distance_px": "熱區峰值距 AOI 座標（px）",
    "zone": "區域", "edge_light_leak_rescued": "邊緣漏光 Rescue 觸發",
    "has_heatmap": "已保存熱力組合圖", "detector": "檢測器", "score_threshold": "分數門檻",
    "source": "來源", "suggested": "建議規格內", "status": "狀態", "reason": "理由",
    "original_result": "原始 AI 判定", "within_spec_status": "規格內檢查結果",
    "target_tiles": "目標切片數", "evaluated_tiles": "已評估切片數",
    "white_frame_bypassed_within_spec": "白框跳過規格內轉判", "within_spec_scope": "規格內評估範圍",
    "recognized_event_in_excerpt": "日誌節錄含可辨識判定事件", "result_id": "影像資料列 ID",
    "non_dot_residue_count": "非點狀殘留數", "missed_dot_tile_count": "未測得點數的切片數",
    "max_size_mm": "最大尺寸（mm）", "threshold_mm": "尺寸上限（mm）",
    "total_count": "畫面總點數", "screen_count_limit": "畫面點數上限",
    "max_tile_count": "單切片最大點數", "tile_count_threshold": "單切片點數上限",
}


def field_label(key):
    parts = key.split(".")
    label = LABELS.get(parts[-1], parts[-1])
    group = {"within_spec": "關聯規格內計算紀錄", "log": "推論日誌"}.get(parts[0], "")
    if len(parts) == 3 and parts[0] in ("image", "tile"):
        group = ("影像樣本" if parts[0] == "image" else "切片樣本") + " " + parts[1]
    return f"{group} {label}".strip()


def _value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


SPEC_LIMITS = (
    ("within_spec.max_size_mm", "within_spec.threshold_mm", "最大缺陷尺寸", "毫米"),
    ("within_spec.total_count", "within_spec.screen_count_limit", "整個畫面共有", "點"),
    ("within_spec.max_tile_count", "within_spec.tile_count_threshold", "同一區塊最多有", "點"),
)

SPEC_RESULTS = {
    "within_spec": "規格檢查通過。",
    "not_within_spec": "規格檢查沒通過。",
    "not_evaluable": "資料不足，無法確認是否符合規格。",
    "check_failed": "規格檢查出錯，沒有得出結果。",
}

SPEC_REASONS = {
    "未符合規格內條件": "有項目沒通過規格檢查。",
    "未取得可比對的規格內點數結果": "沒有量到可以和規格比對的點數。",
    "部分項目符合規格內，但整片 PANEL 尚有項目未符合": "有些項目合格，整片仍有項目沒通過。",
}

ERROR_REASONS = {
    "ERR:AOI_REPORT_FAILED": "無法讀取機台的檢查報告。",
    "ERR:DIR_NOT_FOUND": "找不到存放影像的資料夾。",
    "ERR:NOT_A_DIR": "指定的影像位置不是資料夾。",
    "ERR:NO_IMAGES_FOUND": "找不到可檢查的影像。",
    "ERR:MODEL_NOT_LOADED": "檢測模型還沒載入。",
    "ERR:HY": "檢查紀錄標為畫異。",
    "ERR:PROTOCOL_ERROR": "機台傳來的資料格式有誤。",
    "ERR:INFERENCE_FAILED": "影像檢查沒能完成。",
}


class _SpecReading(NamedTuple):
    sentence: str
    point: str
    keys: tuple[str, str]


def _measurement(label, value, limit):
    if isinstance(value, float):
        short = format(value, ".4g")
        rounded = float(short)
        if rounded != value and (limit is None or not min(value, rounded) <= limit <= max(value, rounded)):
            return f"{label}約 {short}"
    return f"{label} {value}"


def _spec_findings(evidence, selected_keys):
    exceeded, in_range = [], []
    for field, limit_key, label, unit in SPEC_LIMITS:
        value, limit = evidence.get(field), evidence.get(limit_key)
        if value is None or limit is None:
            continue
        measured = f"{_measurement(label, value, limit)} {unit}"
        maximum = f"{limit} {unit}"
        if value > limit:
            comparison = f"超過上限 {maximum}"
        elif value == limit:
            comparison = f"剛好等於上限 {maximum}"
        else:
            comparison = f"在 {maximum}的上限內"
        outcome = "超標" if value > limit else "合格"
        findings = exceeded if value > limit else in_range
        findings.append(_SpecReading(f"{measured}，{comparison}。", f"{measured}（上限 {maximum}，{outcome}）",
                                     (field, limit_key)))
    for findings in (exceeded, in_range):
        findings.sort(key=lambda item: not any(key in selected_keys for key in item.keys))
    return exceeded, in_range


def _spec_explanation(evidence, selected_keys):
    exceeded, in_range = _spec_findings(evidence, selected_keys)
    passing = in_range[:1] if exceeded else in_range[:2]
    readings = exceeded + passing
    keys = [key for item in readings for key in item.keys]
    logged = evidence.get("log.within_spec_status")
    related = evidence.get("within_spec.status")
    source = evidence.get("within_spec.source")
    bypassed = evidence.get("log.white_frame_bypassed_within_spec") is True
    front_only = evidence.get("log.within_spec_scope") == "front"

    original = []
    if bypassed:
        original.append("白框判為 NG，這次跳過了規格放行檢查。")
        keys.append("log.white_frame_bypassed_within_spec")
    if logged in SPEC_RESULTS:
        scope = "正面一般缺陷的" if front_only else ""
        original.append(f"檢測當時，{scope}{SPEC_RESULTS[logged]}")
        keys.append("log.within_spec_status")
        if front_only:
            keys.append("log.within_spec_scope")

    differs = bool(logged and related and logged != related) or (logged == "within_spec" and bool(exceeded))
    if source == "review":
        prefix = "事後複檢顯示，"
    elif source == "inference" and (not logged or differs or bypassed):
        prefix = "規格明細（可能是事後重算）顯示，"
    else:
        prefix = "規格明細顯示，"

    notes = []
    if related in SPEC_RESULTS and related != logged:
        notes.append(SPEC_RESULTS[related])
        keys.append("within_spec.status")
    reason = evidence.get("within_spec.reason")
    if reason in SPEC_REASONS and (reason != "未符合規格內條件" or not (readings or logged or related)):
        notes.append(SPEC_REASONS[reason])
        keys.append("within_spec.reason")
    if source == "review" and not related and not readings and evidence.get("within_spec.suggested") is not None:
        notes.append("建議按規格放行。" if evidence["within_spec.suggested"] else "沒有建議按規格放行。")
        keys.append("within_spec.suggested")
    if not original and evidence.get("record.final_result") == "NG":
        if source == "review" and (readings or notes):
            original.append("現有紀錄看不出當時判為 NG 的原因。")
        elif passing and not (exceeded or notes or related):
            original.append("現有的合格數值還不能說明整片判為 NG 的原因。")

    qualify = source == "review" or differs or bypassed or not logged
    points = [(prefix if qualify else "") + item.point for item in readings]
    if not points and notes:
        points.append(prefix + notes[0])
    missed_dots = evidence.get("within_spec.missed_dot_tile_count")
    if isinstance(missed_dots, int) and missed_dots > 0:
        points.append(f"{prefix if qualify else ''}有 {missed_dots} 個切片未測得點數，規格內點數統計可能異常。")
        keys.append("within_spec.missed_dot_tile_count")
    non_dot = evidence.get("within_spec.non_dot_residue_count")
    if isinstance(non_dot, int) and non_dot > 0:
        points.append(f"{prefix if qualify else ''}有 {non_dot} 處非點狀殘留。")
        keys.append("within_spec.non_dot_residue_count")

    if original and (bypassed or front_only or qualify or logged != "not_within_spec" or not exceeded):
        show_detail = (notes or exceeded) and not bypassed and source != "review"
        detail = prefix + "".join(notes + [item.sentence for item in exceeded]) if show_detail else ""
        return "".join(original) + detail, points, keys
    if exceeded:
        return prefix + exceeded[0].sentence, points, keys
    if notes:
        return prefix + notes[0], points, keys
    if passing:
        return prefix + passing[0].sentence, points, keys
    return "", points, keys


def _missing_data(evidence):
    notes = []
    scores = [value for key, value in evidence.items() if key.endswith(".score")]
    if scores and all(score is None for score in scores):
        notes.append("這筆紀錄未保存區塊的異常分數。")
    if (any(field in evidence or limit in evidence for field, limit, _, _ in SPEC_LIMITS)
            and not any(evidence.get(field) is not None and evidence.get(limit) is not None
                        for field, limit, _, _ in SPEC_LIMITS)):
        notes.append("這筆紀錄未保存完整的尺寸或點數，無法和規格上限比較。")
    return notes


def _sample_locators(keys, evidence):
    locators = []
    for key in keys:
        parts = key.split(".")
        if len(parts) != 3:
            continue
        group, index, _ = parts
        if group == "tile":
            prefix = f"tile.{index}."
            locators.extend([prefix + "tile_id", prefix + "aoi_point_number", prefix + "image_index"])
            index = evidence.get(prefix + "image_index")
        if group in ("image", "tile") and index is not None:
            locators.extend([f"image.{index}.result_id", f"image.{index}.lighting"])
    return [key for key in locators if evidence.get(key) is not None]


def format_tile_label(evidence, tile_key):
    """Build a human-friendly tile label using lighting prefix and 1-based point/tile numbering."""
    prefix = tile_key + "."
    img_idx = evidence.get(prefix + "image_index")
    lighting = evidence.get(f"image.{img_idx}.lighting") if img_idx is not None else None
    point_num = evidence.get(prefix + "aoi_point_number")
    is_aoi = evidence.get(prefix + "is_aoi_coord") is True
    tile_id = evidence.get(prefix + "tile_id")

    if isinstance(point_num, int) and point_num >= 1:
        unit = f"AOI 點位 #{point_num}"
    elif is_aoi and isinstance(tile_id, int) and tile_id >= 0:
        unit = f"AOI 點位 #{tile_id + 1}"
    elif isinstance(tile_id, int):
        unit = f"切片 #{tile_id + 1}" if tile_id == 0 else f"切片 #{tile_id}"
    else:
        unit = tile_key

    if lighting:
        return f"{lighting} · {unit}"
    if img_idx is not None:
        return f"影像樣本 {img_idx} · {unit}"
    return unit


def _tile_prefixes(evidence, selected_keys):
    candidates = [k for k in selected_keys if k.startswith("tile.")]
    candidates.extend(k for k in evidence if k.startswith("tile."))
    return list(dict.fromkeys(k.rpartition(".")[0] for k in candidates))


def _tile_observation(evidence, selected_keys):
    prefixes = _tile_prefixes(evidence, selected_keys)
    # Prioritize explicitly cited tile first, then any informative tile (filtered, AOI below-threshold, or anomaly).
    for prefix in prefixes:
        tile_id = evidence.get(prefix + ".tile_id")
        img_idx = evidence.get(prefix + ".image_index")
        lighting = evidence.get(f"image.{img_idx}.lighting") if img_idx is not None else None
        point_num = evidence.get(prefix + ".aoi_point_number")
        is_aoi = evidence.get(prefix + ".is_aoi_coord") is True
        if lighting or point_num is not None or (is_aoi and tile_id == 0):
            sample = format_tile_label(evidence, prefix)
        elif tile_id is not None:
            sample = f"影像中編號 {tile_id + 1 if tile_id == 0 else tile_id} 的區塊"
        else:
            sample = "影像中有一個區塊"
        score_key, limit_key = prefix + ".score", prefix + ".score_threshold"
        score, limit = evidence.get(score_key), evidence.get(limit_key)
        dist_key = prefix + ".aoi_peak_distance_px"
        dist = evidence.get(dist_key)
        ratio_key = prefix + ".score_ratio"
        ratio = evidence.get(ratio_key)
        aoi_key = prefix + ".is_aoi_coord"
        is_aoi = evidence.get(aoi_key) is True

        # 1. Filtered tiles (dust, scratch, exclude zone)
        if evidence.get(prefix + ".is_dust") is True:
            keys = [prefix + ".is_dust"]
            note = f"{sample}被標為疑似灰塵或刮痕"
            iou = evidence.get(prefix + ".dust_iou")
            if iou is not None:
                note += f"（重疊指標 {_measurement('', iou, None).strip()}）"
                keys.append(prefix + ".dust_iou")
            if score is not None and limit is not None:
                note += f"，{_measurement('異常分數', score, limit)}（門檻 {limit}）"
                keys.extend([score_key, limit_key])
            return note + "。", keys

        if evidence.get(prefix + ".scratch_filtered") is True:
            keys = [prefix + ".scratch_filtered"]
            note = f"{sample}已被刮傷規則過濾"
            scratch_score = evidence.get(prefix + ".scratch_score")
            if scratch_score is not None:
                note += f"（刮痕分數 {_measurement('', scratch_score, None).strip()}）"
                keys.append(prefix + ".scratch_score")
            return note + "。", keys

        if evidence.get(prefix + ".is_exclude_zone") is True:
            return f"{sample}位於排除區而未計入異常。", [prefix + ".is_exclude_zone"]

        # 2. AOI-coord tile below threshold (key miss-detection clue)
        if is_aoi and evidence.get(prefix + ".is_anomaly") is False:
            keys = [aoi_key, prefix + ".is_anomaly"]
            note = f"{sample}對應 AOI 報點但未達異常門檻"
            if score is not None:
                note += "，" + _measurement("異常分數", score, limit)
                keys.append(score_key)
                if limit is not None:
                    note += f"，低於判定標準 {limit}"
                    keys.append(limit_key)
                if ratio is not None:
                    keys.append(ratio_key)
            if dist is not None:
                note += f"，熱區峰值距 AOI 座標 {dist} px"
                keys.append(dist_key)
            return note + "。", keys

        # 3. Anomalous tile
        detector, anomaly = prefix + ".detector", prefix + ".is_anomaly"
        if evidence.get(anomaly) is not True:
            continue
        keys = [anomaly]
        note = f"{sample}被標為異常"
        if evidence.get(prefix + ".is_bomb") is True:
            note += "（模擬缺陷）"
            keys.append(prefix + ".is_bomb")
        if evidence.get(prefix + ".edge_light_leak_rescued") is True:
            note += "（邊緣漏光 Rescue 觸發）"
            keys.append(prefix + ".edge_light_leak_rescued")
        if evidence.get(detector) == "patchcore" and score is not None:
            note += "，" + _measurement("異常分數", score, limit)
            keys.extend([detector, score_key])
            if limit is not None:
                relation = "等於" if score == limit else ("高於" if score > limit else "低於")
                note += f"，{relation}判定標準 {limit}"
                keys.append(limit_key)
            elif limit_key in evidence:
                note += "，這筆紀錄未保存判定標準"
        if dist is not None:
            note += f"，熱區峰值距 AOI 座標 {dist} px"
            keys.append(dist_key)
        return note + "。", keys
    return "", []


def _record_extra_points(evidence):
    points, keys = [], []
    edge_count = evidence.get("record.edge_defect_count")
    if isinstance(edge_count, int) and edge_count > 0:
        points.append(f"CV 邊緣檢測回報 {edge_count} 處邊緣缺陷。")
        keys.append("record.edge_defect_count")
    if evidence.get("record.omit_overexposed") is True:
        points.append("OMIT 灰塵檢查影像有過曝標記。")
        keys.append("record.omit_overexposed")
    side_status = evidence.get("record.side_white_status")
    side_count = evidence.get("record.side_white_candidate_count")
    if side_status and side_status not in ("NO_IMAGE",):
        extra = f"（候選 {side_count} 處）" if isinstance(side_count, int) else ""
        points.append(f"側拍白畫面狀態：{side_status}{extra}。")
        keys.append("record.side_white_status")
        if isinstance(side_count, int):
            keys.append("record.side_white_candidate_count")
    return points, keys


def _infer_cause_code(evidence) -> CauseCode:
    final = evidence.get("record.final_result")
    machine = evidence.get("record.machine_judgment")
    if isinstance(final, str) and (final.startswith("ERR") or final == "HY"):
        return "system_or_input_error"
    if final == "OK-i" or evidence.get("log.within_spec_status") in ("not_evaluable", "check_failed"):
        return "within_spec_anomaly"
    if isinstance(evidence.get("within_spec.missed_dot_tile_count"), int) and evidence["within_spec.missed_dot_tile_count"] > 0:
        return "within_spec_anomaly"
    if final == "OK-s" or evidence.get("log.white_frame_bypassed_within_spec") is True:
        return "edge_or_side_trigger"
    if evidence.get("record.omit_overexposed") is True or (evidence.get("record.edge_defect_count") or 0) > 0:
        return "edge_or_side_trigger"

    prefixes = _tile_prefixes(evidence, [])
    has_filtered = False
    has_low_score_aoi = False
    has_unaligned_aoi = False
    has_borderline_ng = False
    has_clear_ng = False
    for prefix in prefixes:
        if any(evidence.get(prefix + flag) is True for flag in (".is_dust", ".scratch_filtered", ".is_exclude_zone")):
            has_filtered = True
        if evidence.get(prefix + ".edge_light_leak_rescued") is True:
            return "edge_or_side_trigger"
        is_aoi = evidence.get(prefix + ".is_aoi_coord") is True
        is_anom = evidence.get(prefix + ".is_anomaly")
        ratio = evidence.get(prefix + ".score_ratio")
        dist = evidence.get(prefix + ".aoi_peak_distance_px")
        if is_aoi and is_anom is False:
            if isinstance(ratio, (int, float)) and ratio >= 0.6 and (dist is None or dist <= 80):
                has_low_score_aoi = True
            else:
                has_unaligned_aoi = True
        elif is_anom is True:
            if isinstance(ratio, (int, float)) and ratio <= 1.15:
                has_borderline_ng = True
            else:
                has_clear_ng = True

    if final == "OK" and machine == "NG":
        if has_filtered:
            return "postprocess_misfilter"
        if has_low_score_aoi:
            return "detected_low_score"
        if has_unaligned_aoi:
            return "ai_not_detected"
    if has_filtered and final == "OK":
        return "postprocess_misfilter"
    if has_low_score_aoi:
        return "detected_low_score"
    if has_unaligned_aoi:
        return "ai_not_detected"
    if final == "NG":
        if has_borderline_ng and not has_clear_ng:
            return "borderline_overkill"
        if has_clear_ng or evidence.get("log.within_spec_status") == "not_within_spec":
            return "confirmed_defect"
    return "insufficient_evidence"


def _visual_tile_labels(evidence, images):
    labels = []
    for item in images or ():
        tile_key = item["tile_key"] if isinstance(item, dict) else item.tile_key
        labels.append(format_tile_label(evidence, tile_key))
    return labels


def _has_substantive_evidence(evidence, images):
    if images:
        return True
    for key, value in evidence.items():
        if value is None:
            continue
        if key.startswith(("tile.", "within_spec.", "log.")):
            return True
        if key in ("record.edge_defect_count", "record.side_white_status", "record.omit_overexposed") and value:
            return True
    return False


def render_bomb_explanation(evidence, analysis, bomb_fields, trace_id) -> Explanation | None:
    if not bomb_fields or evidence.get("record.final_result") != "OK":
        return None
    if evidence.get("record.machine_judgment") not in (None, "OK"):
        return None
    if any(evidence.get(key) for key in (
        "record.has_error", "record.ng_images", "record.edge_defect_count", "record.omit_overexposed",
        "record.side_white_candidate_count", "log.original_result", "log.white_frame_bypassed_within_spec",
    )) or evidence.get("record.side_white_status") == "ERROR":
        return None
    if any(value is not None for key, value in analysis.items() if key.startswith("tile.")):
        return None
    if any(value is True for key, value in analysis.items() if key.endswith(".is_ng")):
        return None

    keys = ["record.final_result", *bomb_fields]
    locators = _sample_locators(bomb_fields, evidence)
    lightings = list(dict.fromkeys(evidence[key] for key in locators if key.endswith(".lighting")))
    subject = "、".join(lightings) if lightings else "此紀錄"
    return Explanation(
        suspected_cause="BOMB（模擬缺陷）",
        suspected_cause_code="bomb_simulation",
        conclusion=f"這片判為 OK。{subject} 有 BOMB（模擬缺陷）標記。",
        key_points=["已依推論紀錄將這些模擬缺陷從一般 NG 判定排除。"],
        evidence_chain=[f"{field_label(key)}（{key}）= {_value(evidence[key])}"
                        for key in dict.fromkeys(keys + locators)],
        next_checks=[],
        missing_data=[],
        trace_id=trace_id,
    )


def render_explanation(
    evidence,
    selection: Selection | None,
    trace_id: str,
    *,
    images=None,
) -> Explanation:
    selected_keys = selection.evidence_keys if selection is not None else []
    if any(evidence.get(key) is None for key in selected_keys):
        raise ValueError("引用了不存在或未保存的證據")

    final = evidence.get("record.final_result")
    keys = ["record.final_result"] if final is not None else []
    headline = {
        "OK-i": "這片判為 OK-i，按規格放行。",
        "OK-s": "這片判為 OK-s，側拍檢查後放行。",
        "HY": "這片的判定是畫異（HY）。",
    }.get(final, f"這片判為 {final}。")
    if final is None:
        headline = "這筆紀錄未保存判定結果。" if "record.final_result" in evidence else "無法讀取這片的判定結果。"
    elif final.startswith("ERR"):
        headline = "這片的檢測出錯（ERR）。" + ERROR_REASONS.get(final, "")
    original = evidence.get("log.original_result")
    if original is not None and original != final:
        headline += f"最初的檢查結果是 {original}。"
        keys.append("log.original_result")

    spec, points, spec_keys = _spec_explanation(evidence, selected_keys)
    observation, tile_keys = _tile_observation(evidence, selected_keys)
    extra_points, extra_keys = _record_extra_points(evidence)

    parts = [headline]
    if observation:
        if len(points) < 3:
            points.append(observation)
        parts.append(observation)
    if spec:
        parts.append(spec)
    for pt in extra_points:
        if len(points) < 4:
            points.append(pt)
    if not spec and not observation:
        ng, total = evidence.get("record.ng_images"), evidence.get("record.total_images")
        if ng is not None:
            count = f"有 {ng} 張影像判為 NG。"
            points.append(count)
            parts.append(count)
            keys.append("record.ng_images")
        if total is not None:
            count = f"這次共檢查 {total} 張影像。"
            points.append(count)
            keys.append("record.total_images")
        if final is not None and final not in ERROR_REASONS and not extra_points:
            parts.append("現有紀錄看不出具體原因。")

    substantive = _has_substantive_evidence(evidence, images)
    cause_code = (
        selection.suspected_cause
        if selection is not None and selection.suspected_cause is not None
        else _infer_cause_code(evidence)
    )
    cause_label = CAUSE_LABELS.get(cause_code, "")

    diagnostic_summary = ""
    if selection is not None and substantive and selection.diagnostic_summary.strip():
        diagnostic_summary = " ".join(selection.diagnostic_summary.strip().split())
    if diagnostic_summary:
        parts.append(diagnostic_summary)

    visual_tiles = _visual_tile_labels(evidence, images)
    visual_summary = ""
    if images and selection is not None and selection.visual_summary.strip():
        visual_summary = " ".join(selection.visual_summary.strip().split())

    keys.extend(spec_keys)
    keys.extend(tile_keys)
    keys.extend(extra_keys)
    keys.extend(selected_keys)
    if not any(key != "record.final_result" for key in keys):
        for key in ("record.total_images", "record.processing_seconds", "record.machine_judgment"):
            if evidence.get(key) is not None:
                keys.append(key)
                break
    if evidence.get("within_spec.source") and any(k.startswith("within_spec.") for k in keys):
        keys.append("within_spec.source")
    keys.extend(_sample_locators(keys, evidence))

    checks = selection.next_checks if selection is not None else ["review_log"]
    rendered_checks = [CHECKS[check] for check in dict.fromkeys(checks)]
    focus_target = (
        " ".join(selection.focus_target.strip().split())
        if selection is not None and substantive and selection.focus_target.strip()
        else ""
    )
    if focus_target:
        rendered_checks = [f"優先核對：{focus_target}"] + rendered_checks

    return Explanation(
        suspected_cause=cause_label,
        suspected_cause_code=cause_code,
        visual_summary=visual_summary,
        visual_tiles=visual_tiles,
        conclusion="\n".join(parts) if len(parts) > 2 else "".join(parts),
        key_points=points[:4],
        evidence_chain=[
            f"{field_label(key)}（{key}）= {_value(evidence[key])}" for key in dict.fromkeys(keys)
        ],
        next_checks=rendered_checks,
        missing_data=_missing_data(evidence),
        trace_id=trace_id,
    )
