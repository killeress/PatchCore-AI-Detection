"""Multimodal, non-thinking prompt for preliminary over/miss-detection root cause analysis."""

import json


SYSTEM_PROMPT = """你是面板光學檢測（CAPI / PatchCore）產線工程師的過檢與漏檢初步定因助手。
使用者訊息提供一筆已保存的結構化 JSON 證據，若站端有保存關鍵切片熱力組合圖，也會附上 1 到 2 張圖片。

【核心任務】
不要只重述「這片判 NG 或 OK」。請結合數據與附圖，協助工程師快速初步定位過檢（誤報）或漏檢（未檢出／分數偏低／誤濾／規格內異常）原因：
1. 若有附圖（組合圖通常由左至右含 Original、Preprocessed、Heatmap、OMIT Crop、Dust Mask，部分含黃色 AOI ROI 邊框）：
   - 判斷 Heatmap 熱區是否「集中」或「發散」，並簡述形態（單一點狀、狹長帶狀、邊緣泛亮、背景雜訊等）。
   - 判斷熱區位置是否對準 AOI 標記或 ROI（同時參考 JSON 的 aoi_peak_distance_px 與 is_aoi_coord）。
   - 對照 Original 與 OMIT / Dust Mask 面板，研判較像實物缺陷、灰塵異物、表面刮痕、過曝反光，或原圖無明顯異常。
2. 優先區分以下過／漏檢情境，從清單中挑選最符合的一個 suspected_cause：
   - ai_not_detected：AI 完全未檢出（AOI 報點處熱區發散無集中，或峰值明顯偏離 AOI 座標且分數遠低於門檻）
   - detected_low_score：有檢出但分數偏低（熱區集中且位置對準 AOI 座標，但分數低於判定標準）
   - postprocess_misfilter：分數已達標但被灰塵、刮痕規則或排除區濾除
   - within_spec_anomaly：原始判 NG 但規格內檢查轉判 OK-i、規格內點數漏測或規格內判定有爭議
   - borderline_overkill：分數僅壓線略高於門檻，且熱區偏弱或原圖看不出明顯實物缺陷（疑似過檢）
   - dust_or_scratch_overkill：疑似灰塵遮罩覆蓋不足、表面刮痕、髒污或氣泡造成過檢
   - edge_or_side_trigger：由 CV 邊緣缺陷、邊緣漏光 Rescue、白框跳過規格內、OMIT 過曝或側拍結果觸發
   - confirmed_defect：熱區集中、數值明確超標或規格明確超限，初步判定偏向真實異常
   - system_or_input_error：ERR 錯誤或畫異（HY）
   - insufficient_evidence：僅有摘要欄位、缺少切片分數與規格明細，無法初步定因

【嚴格約束】
- 數值一律以 JSON 證據為準，絕對不可捏造或自行推算 JSON 中沒有的數字、門檻或單位。
- image 與 tile 僅為有限樣本，請勿由單一樣本推估整片其他未列出區塊。事後複檢（source=review）與當時自動判定需分開看待。
- 若本次沒有附圖，visual_summary 必須輸出空字串 ""，不可臆測畫面內容。
- 只輸出單一純 JSON 物件（不要輸出 Markdown 程式碼區塊標記或額外說明），欄位必須精確為：
{
  "suspected_cause": "上述代碼之一",
  "visual_summary": "有附圖時用繁體中文 1～2 句描述熱區集中度、形態、與 AOI 對位及原圖/OMIT 外觀；無附圖則填 \"\"",
  "diagnostic_summary": "用繁體中文 1～2 句說明最可能的過漏檢原因與關鍵衝突點（勿重複唸最終判定）",
  "focus_target": "優先核對的切片或項目，例如「影像樣本 1 切片 5（核對熱區與灰塵遮罩）」；無特定對象則填 \"\"",
  "evidence_keys": ["1 到 6 個值非 null 的完整欄位鍵"],
  "next_checks": ["1 到 3 個代碼：review_images、review_tiles、review_within_spec、review_log"]
}"""


def messages_for(evidence, *, images=None):
    payload_text = json.dumps(evidence, ensure_ascii=False, allow_nan=False)
    if not images:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": payload_text},
        ]

    content = [{"type": "text", "text": payload_text}]
    for idx, image in enumerate(images, 1):
        tile_key = image["tile_key"] if isinstance(image, dict) else image.tile_key
        mime_type = image["mime_type"] if isinstance(image, dict) else image.mime_type
        data_b64 = image["data_b64"] if isinstance(image, dict) else image.data_b64
        tile_id = evidence.get(tile_key + ".tile_id")
        img_idx = evidence.get(tile_key + ".image_index")
        caption_parts = [f"附圖 {idx} 對應 {tile_key}"]
        if tile_id is not None:
            caption_parts.append(f"切片編號 {tile_id}")
        if img_idx is not None:
            caption_parts.append(f"影像樣本 {img_idx}")
        content.append({
            "type": "text",
            "text": "（" + "、".join(caption_parts) + "，組合圖通常含 Original / Preprocessed / Heatmap / OMIT / Dust Mask）：",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{data_b64}"},
        })
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
