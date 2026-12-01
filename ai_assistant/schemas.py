"""Validate citations and turn them into Traditional Chinese, source-grounded text."""

from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field


class StationEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    evidence: dict[str, str | int | float | bool | None]


Check = Literal["review_images", "review_tiles", "review_within_spec", "review_log"]


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    evidence_keys: list[str] = Field(min_length=1, max_length=6)
    next_checks: list[Check] = Field(min_length=1, max_length=3)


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

    conclusion: str
    evidence_chain: list[str]
    key_points: list[str] = Field(default_factory=list, max_length=3)
    next_checks: list[str]
    missing_data: list[str]
    trace_id: str
    metrics: RunMetrics | None = None


class ErrorResponse(BaseModel):
    detail: str
    trace_id: str
    metrics: RunMetrics | None = None


CHECKS = {
    "review_images": "打開原圖，對照標出的位置。",
    "review_tiles": "放大標出的區塊，查看異常位置。",
    "review_within_spec": "打開規格明細，核對尺寸和點數。",
    "review_log": "查看這片的檢查紀錄，確認各步驟的結果。",
}

LABELS = {
    "final_result": "AI 最終判定", "machine_judgment": "機台判定",
    "total_images": "影像總數", "ng_images": "NG 影像數",
    "processing_seconds": "處理秒數", "omit_overexposed": "OMIT 影像過曝",
    "has_error": "有錯誤訊息", "is_ng": "判為 NG", "is_dust_only": "僅灰塵",
    "anomaly_count": "異常數", "max_score": "最高分數",
    "image_index": "所屬影像樣本序號", "tile_id": "切片編號", "score": "分數",
    "is_anomaly": "異常標記", "is_dust": "疑似灰塵／刮痕標記", "dust_iou": "灰塵遮罩重疊指標",
    "is_bomb": "炸彈模擬缺陷標記", "scratch_filtered": "刮傷已過濾",
    "is_exclude_zone": "位於排除區", "detector": "檢測器", "score_threshold": "分數門檻",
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
    # Use the model's choices to prioritize readings within the same outcome.
    for findings in (exceeded, in_range):
        findings.sort(key=lambda item: not any(key in selected_keys for key in item.keys))
    return exceeded, in_range


def _spec_explanation(evidence, selected_keys, detailed):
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

    # Related measurements may be from a later calculation or a manual review.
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
    if detailed:
        # Put the in-range reading before the exceeded one to explain mixed results.
        reading_text = [item.sentence for item in passing + exceeded]
        detail = prefix + "".join(notes + reading_text) if notes or reading_text else ""
        return "".join(original) + detail, points, keys
    if original and (bypassed or front_only or qualify or logged != "not_within_spec" or not exceeded):
        return original[0], points, keys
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
            locators.extend([prefix + "tile_id", prefix + "image_index"])
            index = evidence.get(prefix + "image_index")
        if group in ("image", "tile") and index is not None:
            locators.append(f"image.{index}.result_id")
    return [key for key in locators if evidence.get(key) is not None]


def _tile_observation(evidence, selected_keys, detailed):
    candidates = [k for k in selected_keys if k.startswith("tile.")]
    # NG images and anomalous tiles occur first in the builder's bounded sample.
    if detailed or (evidence.get("record.final_result") == "NG" and not evidence.get("log.within_spec_status")):
        candidates.extend(k for k in evidence if k.startswith("tile."))
    for prefix in dict.fromkeys(k.rpartition(".")[0] for k in candidates):
        tile_id = evidence.get(prefix + ".tile_id")
        sample = f"影像中編號 {tile_id} 的區塊" if tile_id is not None else "影像中有一個區塊"
        dust_key = prefix + ".is_dust"
        if evidence.get(dust_key) is True:
            return f"{sample}被標為疑似灰塵或刮痕。", [dust_key]

        detector, anomaly = prefix + ".detector", prefix + ".is_anomaly"
        if evidence.get(anomaly) is not True:
            continue
        keys = [anomaly]
        note = f"{sample}被標為異常"
        if evidence.get(prefix + ".is_bomb") is True:
            note += "（模擬缺陷）"
            keys.append(prefix + ".is_bomb")
        score_key, limit_key = prefix + ".score", prefix + ".score_threshold"
        score, limit = evidence.get(score_key), evidence.get(limit_key)
        if evidence.get(detector) == "patchcore" and score is not None:
            note += "，" + _measurement("異常分數", score, limit)
            keys.extend([detector, score_key])
            if limit is not None:
                relation = "等於" if score == limit else ("高於" if score > limit else "低於")
                note += f"，{relation}判定標準 {limit}"
                keys.append(limit_key)
            elif limit_key in evidence:
                note += "，這筆紀錄未保存判定標準"
        return note + "。", keys
    return "", []


def render_explanation(evidence, selection: Selection | None, trace_id: str, *, detailed=False) -> Explanation:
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

    spec, points, spec_keys = _spec_explanation(evidence, selected_keys, detailed)
    observation, tile_keys = _tile_observation(evidence, selected_keys, detailed)
    parts = [headline]
    if observation:
        if len(points) < 2:
            points.append(observation)
        if detailed or not spec:
            parts.append(observation)
    if spec:
        parts.append(spec)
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
            if detailed:
                parts.append(count)
            keys.append("record.total_images")
        if final is not None and final not in ERROR_REASONS:
            parts.append("現有紀錄看不出具體原因。")

    keys.extend(spec_keys)
    keys.extend(tile_keys)
    keys.extend(selected_keys)
    if not any(key != "record.final_result" for key in keys):
        for key in ("record.total_images", "record.processing_seconds", "record.machine_judgment"):
            if evidence.get(key) is not None:
                keys.append(key)
                break
    # Preserve review provenance even if the model only selects an isolated review fact.
    if evidence.get("within_spec.source") and any(k.startswith("within_spec.") for k in keys):
        keys.append("within_spec.source")
    keys.extend(_sample_locators(keys, evidence))
    checks = selection.next_checks if selection is not None else ["review_log"]
    return Explanation(
        conclusion=("\n" if detailed else "").join(parts),
        key_points=points[:3],
        evidence_chain=[
            f"{field_label(key)}（{key}）= {_value(evidence[key])}" for key in dict.fromkeys(keys)
        ],
        next_checks=[CHECKS[check] for check in dict.fromkeys(checks)],
        missing_data=_missing_data(evidence),
        trace_id=trace_id,
    )
