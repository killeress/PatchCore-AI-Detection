"""Validate citations and turn them into Traditional Chinese, source-grounded text."""

from typing import Literal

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
    next_checks: list[str]
    missing_data: list[str]
    trace_id: str
    metrics: RunMetrics | None = None


class ErrorResponse(BaseModel):
    detail: str
    trace_id: str
    metrics: RunMetrics | None = None


CHECKS = {
    "review_images": "逐張核對影像判定與熱圖，確認異常位置。",
    "review_tiles": "核對可疑切片的分數、門檻與排除標記。",
    "review_within_spec": "查看規格內明細，核對本次推論與事後複檢的來源及理由。",
    "review_log": "回看此筆推論日誌，核對各步驟的判定順序。",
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


def _decision_summary(evidence):
    final = evidence.get("record.final_result")
    conclusion = f"此筆 AI 最終判定為 {final}。" if final is not None else "此筆 AI 最終判定未保存。"
    if "record.final_result" not in evidence:
        conclusion = "此筆 AI 最終判定欄位無法解讀。"
    keys = ["record.final_result"] if final is not None else []
    original = evidence.get("log.original_result")
    if original is not None and original != final:
        conclusion += f"推論日誌記載原始判定為 {original}。"
        keys.append("log.original_result")

    if evidence.get("log.white_frame_bypassed_within_spec") is True:
        conclusion += "推論日誌記載白框 NG 跳過規格內轉判。"
        keys.append("log.white_frame_bypassed_within_spec")

    # A manual review can be newer than the actual decision and may disagree with it.
    source = evidence.get("within_spec.source")
    source_label = {"inference": "標為 inference（可含重算）的", "review": "事後複檢的"}.get(source, "")
    status_key = "log.within_spec_status" if evidence.get("log.within_spec_status") else "within_spec.status"
    status = evidence.get(status_key)
    if status is not None:
        status_label = {
            "within_spec": "符合規格內", "not_within_spec": "未符合規格內",
            "not_evaluable": "無法評估", "check_failed": "檢查失敗",
        }.get(status, status)
        prefix = "推論日誌的" if status_key.startswith("log.") else source_label + "關聯紀錄之"
        if evidence.get("log.within_spec_scope") == "front" and status_key.startswith("log."):
            prefix += "正面一般缺陷"
            keys.append("log.within_spec_scope")
        conclusion += f"{prefix}規格內檢查結果為「{status_label}」。"
        keys.append(status_key)

    reason = evidence.get("within_spec.reason")
    if reason is not None:
        conclusion += f"{source_label}關聯規格內計算紀錄所載理由為「{reason}」。"
        keys.append("within_spec.reason")
    for field, limit, label, unit in (
        ("max_size_mm", "threshold_mm", "最大尺寸", " mm"),
        ("total_count", "screen_count_limit", "畫面總點數", ""),
        ("max_tile_count", "tile_count_threshold", "單切片最大點數", ""),
    ):
        field, limit = "within_spec." + field, "within_spec." + limit
        if evidence.get(field) is not None and evidence.get(limit) is not None and evidence[field] > evidence[limit]:
            conclusion += f"{source_label}關聯規格內明細記載{label} {evidence[field]}{unit}，超過上限 {evidence[limit]}{unit}。"
            keys.extend([field, limit])
            break
    if len(keys) <= 1 and evidence.get("record.ng_images") is not None:
        conclusion += f"當時記錄的 NG 影像數為 {evidence['record.ng_images']}。"
        keys.append("record.ng_images")
    has_detail = any(
        value is not None and key.startswith(("image.", "tile.", "within_spec.", "log."))
        and key not in ("log.recognized_event_in_excerpt", "within_spec.source")
        for key, value in evidence.items()
    )
    if not has_detail:
        conclusion += "可引用的摘要不足以確認具體判定原因。"
    return conclusion, keys


def _missing_data(evidence):
    groups = {}
    for key, value in evidence.items():
        if value is None:
            group, _, field = key.rpartition(".")
            groups.setdefault(group, []).append(LABELS.get(field, field))
    return [f"{group} 的{'、'.join(labels)}未保存於本次證據包。" for group, labels in groups.items()]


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


def _tile_observation(evidence, selected_keys):
    candidates = [k for k in selected_keys if k.startswith("tile.")]
    # NG images and anomalous tiles occur first in the builder's bounded sample.
    if evidence.get("record.final_result") == "NG" and not evidence.get("log.within_spec_status"):
        candidates.extend(k for k in evidence if k.startswith("tile."))
    for prefix in dict.fromkeys(k.rpartition(".")[0] for k in candidates):
        index = prefix.split(".")[1]
        sample = f"切片樣本 {index}"
        dust_key = prefix + ".is_dust"
        if evidence.get(dust_key) is True:
            return f"{sample} 記有疑似灰塵／刮痕排除標記。", [dust_key]

        detector, anomaly = prefix + ".detector", prefix + ".is_anomaly"
        if evidence.get(detector) != "patchcore" or evidence.get(anomaly) is not True:
            continue
        note = f"{sample} 的檢測器為 PatchCore，紀錄中的異常標記為真"
        keys = [detector, anomaly]
        score_key, limit_key = prefix + ".score", prefix + ".score_threshold"
        score, limit = evidence.get(score_key), evidence.get(limit_key)
        if score is not None:
            note += f"，分數為 {score}"
            keys.append(score_key)
            if limit is not None:
                relation = "等於" if score == limit else ("高於" if score > limit else "低於")
                note += f"，{relation}已保存的門檻 {limit}"
                keys.append(limit_key)
            elif limit_key in evidence:
                note += "，門檻未保存"
        return note + "。", keys
    return "", []


def render_explanation(evidence, selection: Selection | None, trace_id: str) -> Explanation:
    selected_keys = selection.evidence_keys if selection is not None else []
    if any(evidence.get(key) is None for key in selected_keys):
        raise ValueError("引用了不存在或未保存的證據")

    conclusion, keys = _decision_summary(evidence)
    observation, tile_keys = _tile_observation(evidence, selected_keys)
    conclusion += observation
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
        conclusion=conclusion,
        evidence_chain=[
            f"{field_label(key)}（{key}）= {_value(evidence[key])}" for key in dict.fromkeys(keys)
        ],
        next_checks=[CHECKS[check] for check in dict.fromkeys(checks)],
        missing_data=_missing_data(evidence),
        trace_id=trace_id,
    )
