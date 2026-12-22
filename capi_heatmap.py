"""
CAPI 熱力圖管理模組

負責生成、儲存和管理推論結果的熱力圖。
儲存的熱力圖可透過 Web 服務查閱。

目錄結構:
    {base_dir}/{YYYYMMDD}/{glass_id}/
        overview_{image_name}.{save_format}   — 全圖異常標記總覽
        heatmap_{image_name}_tile{N}.{save_format} — 單一 tile 熱力圖
"""

import cv2
import numpy as np
from pathlib import Path
from capi_edge_cv import clamp_median_kernel, compute_fg_aware_diff
from capi_tile_diagnostics import edge_ng_evidence
from capi_aoi_alignment import tile_local_points
from capi_dust_review import build_aoi_roi_core_mask
from typing import List, Dict, Optional, Tuple, Any
import time
from functools import lru_cache
try:
    from capi_nas_state import file_write_intent
except Exception:
    from contextlib import nullcontext
    def file_write_intent(path):
        return nullcontext(None)


def heatmap_to_uint8(anomaly_map: np.ndarray) -> np.ndarray:
    """Fixed display scale only; preserve unclipped scores in the input array."""
    values = np.asarray(anomaly_map, dtype=np.float32)
    return (np.clip(values, 0.0, 1.0) * 255.0).astype(np.uint8)


def normalize_heatmap_for_display(
    anomaly_map: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Normalize an anomaly map to uint8 [0, 255] for colormap display.

    Ignores zeroed/masked-out pixels when computing the min-max stretch so a
    small outside-panel or exclusion mask does not push flat normal background
    scores into orange/red. Display-only; never changes anomaly scores.
    """
    values = np.asarray(anomaly_map, dtype=np.float32)
    if values.size == 0:
        return np.zeros(values.shape, dtype=np.uint8)
    finite = np.isfinite(values)
    mask_full = None
    mask_any = None
    if valid_mask is not None:
        vm = np.asarray(valid_mask)
        if vm.ndim == 3:
            vm = cv2.cvtColor(vm, cv2.COLOR_BGR2GRAY)
        vm_bin = (vm > 0).astype(np.float32)
        if vm_bin.shape[:2] != values.shape[:2]:
            resized = cv2.resize(
                vm_bin, (values.shape[1], values.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            mask_full = resized >= (1.0 - 1e-3)
            mask_any = resized > 0.0
        else:
            mask_full = vm_bin > 0.0
            mask_any = mask_full

    if mask_full is not None:
        active = finite & mask_full & (values > 0.0)
        if not np.any(active):
            active = finite & mask_any & (values > 0.0)
    else:
        active = finite & (values > 0.0)

    if not np.any(active):
        if mask_any is not None:
            active = finite & mask_any
        else:
            active = finite
        if not np.any(active):
            return np.zeros(values.shape, dtype=np.uint8)

    vmin = float(np.min(values[active]))
    vmax = float(np.max(values[active]))
    norm = np.zeros(values.shape, dtype=np.uint8)
    if vmax > vmin:
        paint = finite & (mask_any if mask_any is not None else True) & (values > 0.0)
        if not np.any(paint):
            paint = active
        scaled = (values[paint] - vmin) / (vmax - vmin) * 255.0
        norm[paint] = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    elif vmax > 0.0 and not bool(np.all(active)):
        # Constant positive hotspot on a zeroed background stays visible.
        norm[active] = 255
    return norm


def _blend_color_on_mask(image: np.ndarray, mask: np.ndarray, color, alpha: float = 0.5):
    """在 mask > 0 的像素上疊加半透明顏色 (in-place 修改 image)"""
    pixels = mask > 0
    if np.any(pixels):
        image[pixels] = (
            image[pixels].astype(np.float32) * (1 - alpha) +
            np.array(color, dtype=np.float32) * alpha
        ).clip(0, 255).astype(np.uint8)


@lru_cache(maxsize=1)
def _roi_threshold_label_mask():
    # Pre-rendered「ROI 內達門檻區域」: also works on Linux without CJK fonts.
    path = Path(__file__).parent / "static" / "images" / "aoi_roi_threshold_label.png"
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)


def draw_roi_threshold_label(panel: np.ndarray) -> None:
    mask = _roi_threshold_label_mask()
    width = min(panel.shape[1] - 10, round(mask.shape[1] * 18 / mask.shape[0]))
    mask = cv2.resize(mask, (width, 18), interpolation=cv2.INTER_AREA)
    cv2.rectangle(panel, (2, 2), (width + 8, 25), (20, 20, 20), -1)
    alpha = mask[:, :, None].astype(np.float32) / 255.0
    patch = panel[5:23, 5:5 + width]
    patch[:] = (patch * (1 - alpha) + np.array((0, 200, 255)) * alpha).astype(np.uint8)


def _aoi_roi_outline_mask(roi_mask: np.ndarray, shape, thickness: int = 1) -> np.ndarray:
    h, w = shape[:2]
    allowed = cv2.resize((roi_mask > 0).astype(np.uint8), (w, h),
                         interpolation=cv2.INTER_NEAREST)
    expanded = cv2.dilate(allowed, np.ones((2 * thickness + 1, 2 * thickness + 1), np.uint8))
    return (expanded > 0) & (allowed == 0)


def _draw_aoi_roi_outline(panel: np.ndarray, roi_mask: Optional[np.ndarray]) -> None:
    if roi_mask is not None:
        panel[_aoi_roi_outline_mask(roi_mask, panel.shape)] = (255, 255, 0)


def build_dust_iou_debug_image(
    tile_image: np.ndarray,
    anomaly_map: np.ndarray,
    dust_mask: np.ndarray,
    heatmap_binary: np.ndarray,
    iou: float,
    top_percent: float,
    is_dust: bool,
    region_details: Optional[list] = None,
    region_labels: Optional[np.ndarray] = None,
    aoi_roi_enabled: bool = False,
    original_image: Optional[np.ndarray] = None,
    metric_name: str = "COV",
    iou_threshold: float = 0.01,
    roi_core_display: bool = False,
    roi_mask: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    產生灰塵 IOU 交叉驗證的 Debug 可視化圖

    顯示：
      左上: Heatmap 疊加原圖 (紅色=異常熱區)
      右上: 灰塵遮罩 (黃色=灰塵區域)
      左下: 原圖＋半透明熱區遮罩 (AOI ROI 使用達門檻區域標籤)
      右下: 逐區域判定結果 (紅色=真實缺陷, 綠色=灰塵區域, 藍色=僅灰塵遮罩)

    Args:
        tile_image: 原始 tile 圖片
        anomaly_map: 異常熱圖 (float)
        dust_mask: 灰塵遮罩 (uint8, 255=灰塵)
        heatmap_binary: 二值化熱區遮罩
        iou: 計算出的 IOU 值
        top_percent: 使用的百分位數
        is_dust: 最終判定是否為灰塵
        region_details: 逐區域判定詳情 (from check_dust_per_region)

    Returns:
        Debug 可視化圖 (BGR)
    """

    sz = 256  # 每個子圖大小

    # --- 準備基底圖 ---
    if len(tile_image.shape) == 2:
        base = cv2.cvtColor(tile_image, cv2.COLOR_GRAY2BGR)
    elif tile_image.shape[2] == 1:
        base = cv2.cvtColor(tile_image, cv2.COLOR_GRAY2BGR)
    else:
        base = tile_image.copy()
    base = cv2.resize(base, (sz, sz))
    mask_base = (cv2.resize(ensure_bgr(original_image), (sz, sz))
                 if original_image is not None else base)

    # --- 左上: Heatmap Overlay ---
    if anomaly_map is not None:
        norm = normalize_heatmap_for_display(anomaly_map, valid_mask=valid_mask)
        norm = cv2.resize(norm, (sz, sz))
        heatmap_color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        panel_tl = cv2.addWeighted(base, 0.5, heatmap_color, 0.5, 0)
    else:
        panel_tl = base.copy()
    cv2.putText(panel_tl, "Heatmap", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # --- 右上: 灰塵遮罩 ---
    panel_tr = base.copy()
    if dust_mask is not None:
        dm = dust_mask
        if len(dm.shape) == 3:
            dm = cv2.cvtColor(dm, cv2.COLOR_BGR2GRAY)
        dm = cv2.resize(dm, (sz, sz), interpolation=cv2.INTER_NEAREST)
        dust_overlay = np.zeros_like(panel_tr)
        dust_overlay[dm > 0] = (0, 255, 255)  # 黃色
        panel_tr = cv2.addWeighted(panel_tr, 0.6, dust_overlay, 0.4, 0)
    cv2.putText(panel_tr, "Dust Mask", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

    # --- 左下: 熱區二值化 ---
    panel_bl = mask_base.copy()
    if heatmap_binary is not None:
        hb = cv2.resize(heatmap_binary, (sz, sz), interpolation=cv2.INTER_NEAREST)
        _blend_color_on_mask(panel_bl, hb, (255, 255, 255), alpha=0.35)
    if roi_core_display:
        cv2.putText(panel_bl, f"Top {top_percent:g}% (ROI)", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)
    elif aoi_roi_enabled:
        draw_roi_threshold_label(panel_bl)
    else:
        cv2.putText(panel_bl, f"Top {top_percent:g}%", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

    # --- 右下: 逐區域判定結果 ---
    panel_br = mask_base.copy()
    if region_details is not None and heatmap_binary is not None and dust_mask is not None:
        # 使用逐區域判定結果上色 (labels 由 check_dust_per_region 傳入，避免重複計算)
        if region_labels is not None:
            labels = region_labels
        else:
            _, labels = cv2.connectedComponents(heatmap_binary.copy(), connectivity=8)
        num_labels = int(labels.max()) + 1
        region_dust_map = {r["label_id"]: r["is_dust"] for r in region_details}

        # 縮放 labels 到 sz x sz
        labels_resized = cv2.resize(labels.astype(np.float32), (sz, sz),
                                    interpolation=cv2.INTER_NEAREST).astype(np.int32)

        dm = dust_mask
        if len(dm.shape) == 3:
            dm = cv2.cvtColor(dm, cv2.COLOR_BGR2GRAY)
        dm = cv2.resize(dm, (sz, sz), interpolation=cv2.INTER_NEAREST)

        # 先畫僅灰塵遮罩區域 (藍色)
        hb_resized = cv2.resize(heatmap_binary, (sz, sz), interpolation=cv2.INTER_NEAREST)
        dust_only = (dm > 0) & (hb_resized == 0)
        _blend_color_on_mask(panel_br, dust_only, (255, 100, 0), alpha=0.35)

        # 逐區域上色
        region_peak_dust_map = {r["label_id"]: r.get("peak_in_dust", True) for r in region_details}
        orig_h, orig_w = heatmap_binary.shape[:2]
        scale_x = sz / orig_w
        scale_y = sz / orig_h
        for label_id in range(1, num_labels):
            region_mask = (labels_resized == label_id) & (hb_resized > 0)
            if region_dust_map.get(label_id, False):
                _blend_color_on_mask(panel_br, region_mask, (0, 200, 0), alpha=0.35)
            else:
                _blend_color_on_mask(panel_br, region_mask, (0, 0, 255), alpha=0.35)

        # 在每個 region 的峰值位置畫標記
        for r in region_details:
            reviewed_real_peak = r.get("real_feature_peak_yx") if not r["is_dust"] else None
            py, px = reviewed_real_peak if reviewed_real_peak is not None else r["peak_yx"]
            sx = int(px * scale_x)
            sy = int(py * scale_y)
            peak_in = False if reviewed_real_peak is not None else r.get("peak_in_dust", True)
            if peak_in:
                # 峰值在灰塵上 → 黃色圓點
                cv2.circle(panel_br, (sx, sy), 4, (0, 255, 255), -1)
            else:
                # 峰值不在灰塵上 → 白色十字 (關鍵：這是被救回的真實缺陷)
                cv2.drawMarker(panel_br, (sx, sy), (255, 255, 255),
                               cv2.MARKER_CROSS, 10, 2)

        real_count = sum(1 for r in region_details if not r["is_dust"])
        dust_count = sum(1 for r in region_details if r["is_dust"])
        verdict_text = f"R:{real_count} D:{dust_count}"
    elif heatmap_binary is not None and dust_mask is not None:
        # Fallback: 舊版整塊分析
        hb = cv2.resize(heatmap_binary, (sz, sz), interpolation=cv2.INTER_NEAREST)
        dm = dust_mask
        if len(dm.shape) == 3:
            dm = cv2.cvtColor(dm, cv2.COLOR_BGR2GRAY)
        dm = cv2.resize(dm, (sz, sz), interpolation=cv2.INTER_NEAREST)

        heat_only = (hb > 0) & (dm == 0)
        dust_only = (dm > 0) & (hb == 0)
        overlap = (hb > 0) & (dm > 0)

        _blend_color_on_mask(panel_br, heat_only, (0, 0, 255), alpha=0.35)
        _blend_color_on_mask(panel_br, dust_only, (255, 100, 0), alpha=0.35)
        _blend_color_on_mask(panel_br, overlap, (0, 255, 0), alpha=0.35)
        verdict_text = "DUST" if is_dust else "REAL_NG"
    else:
        verdict_text = "DUST" if is_dust else "REAL_NG"

    verdict_color = (0, 200, 255) if is_dust else (0, 0, 255)
    # 顯示 per-region max coverage（實際判定用的值）而非 overall
    if region_details:
        region_max_cov = max(r["coverage"] for r in region_details)
        peak_out_count = sum(1 for r in region_details
                             if r["coverage"] >= iou_threshold
                             and not r.get("peak_in_dust", True))
        peak_hint = f" PeakOut:{peak_out_count}" if peak_out_count > 0 else ""
        cv2.putText(panel_br, f"Region{metric_name}:{region_max_cov:.3f} {verdict_text}{peak_hint}", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, verdict_color, 1)
    else:
        cv2.putText(panel_br, f"{metric_name}:{iou:.3f} {verdict_text}", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, verdict_color, 1)

    for panel in (panel_tl, panel_tr, panel_bl, panel_br):
        _draw_aoi_roi_outline(panel, roi_mask)

    # --- 組合 2x2 ---
    top_row = np.hstack([panel_tl, panel_tr])
    bottom_row = np.hstack([panel_bl, panel_br])
    debug_img = np.vstack([top_row, bottom_row])

    return debug_img


def build_two_stage_debug_image(
    tile_image: np.ndarray,
    anomaly_map: np.ndarray,
    dust_mask_no_ext: np.ndarray,
    features: list,
    is_dust: bool,
    top_percent: float = 5.0,
    display_anomaly_map: Optional[np.ndarray] = None,
    heatmap_binary: Optional[np.ndarray] = None,
    evaluation_mask: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    產生兩階段灰塵判定的 Debug 可視化圖

    顯示：
      左上: Heatmap + Hot Zone 框
      右上: 原圖 + Dust Mask (黃, ext=0) + 特徵點標記
      左下: 原圖放大 (hot zone 區域)
      右下: 特徵判定結果 (紅=REAL, 綠=DUST)
    """
    sz = 256

    # --- base image ---
    if len(tile_image.shape) == 2:
        base = cv2.cvtColor(tile_image, cv2.COLOR_GRAY2BGR)
    elif tile_image.shape[2] == 1:
        base = cv2.cvtColor(tile_image, cv2.COLOR_GRAY2BGR)
    else:
        base = tile_image.copy()
    tile_h, tile_w = base.shape[:2]
    base_sm = cv2.resize(base, (sz, sz))

    anomaly_f = np.asarray(anomaly_map, dtype=np.float32)
    anomaly_f = np.maximum(anomaly_f, 0.0)
    h_am, w_am = anomaly_f.shape
    scale_tile = tile_w / w_am

    # --- dust mask prep ---
    dm = np.asarray(dust_mask_no_ext, dtype=np.uint8)
    if len(dm.shape) == 3:
        dm = cv2.cvtColor(dm, cv2.COLOR_BGR2GRAY)
    if dm.shape != (tile_h, tile_w):
        dm = cv2.resize(dm, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)

    # --- hot zone detection (same as check_dust_two_stage) ---
    pos_vals = anomaly_f[anomaly_f > 0]
    hot_thr = np.percentile(pos_vals, 95) if len(pos_vals) > 0 else 0
    hot_mask = (anomaly_f >= hot_thr).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    hot_mask = cv2.dilate(hot_mask, kernel, iterations=2)
    if evaluation_mask is not None:
        allowed = cv2.resize((evaluation_mask > 0).astype(np.uint8), (w_am, h_am),
                             interpolation=cv2.INTER_NEAREST)
        hot_mask[allowed == 0] = 0

    # --- 左上: Heatmap + Hot Zone ---
    display_values = anomaly_f if display_anomaly_map is None else display_anomaly_map
    norm = normalize_heatmap_for_display(display_values, valid_mask=valid_mask)
    norm_rsz = cv2.resize(norm, (sz, sz))
    hm_color = cv2.applyColorMap(norm_rsz, cv2.COLORMAP_JET)
    panel_tl = cv2.addWeighted(base_sm, 0.5, hm_color, 0.5, 0)
    # draw hot zone contour
    hot_rsz = cv2.resize(hot_mask, (sz, sz), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(hot_rsz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(panel_tl, contours, -1, (0, 255, 0), 1)
    cv2.putText(panel_tl, "Heatmap+HotZone", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # --- 右上: 原圖 + Dust Mask + 特徵標記 ---
    panel_tr = base_sm.copy()
    dm_sm = cv2.resize(dm, (sz, sz), interpolation=cv2.INTER_NEAREST)
    dust_ol = np.zeros_like(panel_tr)
    dust_ol[dm_sm > 0] = (0, 255, 255)
    panel_tr = cv2.addWeighted(panel_tr, 0.6, dust_ol, 0.4, 0)
    sx, sy = sz / tile_w, sz / tile_h

    def _feature_color(feat):
        return (255, 255, 0) if feat["is_dust"] else (0, 0, 255)

    def _feature_contour_small(feat):
        contour_points = feat.get("feature_contour") or []
        if not contour_points:
            return None
        pts = [
            [int(round(float(px) * sx)), int(round(float(py) * sy))]
            for px, py in contour_points
        ]
        if len(pts) < 2:
            return None
        return np.asarray(pts, dtype=np.int32).reshape((-1, 1, 2))

    def _draw_feature(panel, feat, fill=False):
        fx, fy = feat["abs_pos"]
        dx, dy = int(round(float(fx) * sx)), int(round(float(fy) * sy))
        color = _feature_color(feat)
        contour = _feature_contour_small(feat)
        if contour is not None:
            if fill:
                overlay = panel.copy()
                cv2.drawContours(overlay, [contour], -1, color, -1)
                cv2.addWeighted(overlay, 0.65, panel, 0.35, 0, dst=panel)
                cv2.drawContours(panel, [contour], -1, (255, 255, 255), 1)
            else:
                cv2.drawContours(panel, [contour], -1, (0, 0, 0), 3)
                cv2.drawContours(panel, [contour], -1, color, 2)
        else:
            cv2.circle(panel, (dx, dy), 5, color, -1 if fill else 2)
            if fill:
                cv2.circle(panel, (dx, dy), 6, (255, 255, 255), 1)

        cv2.drawMarker(panel, (dx, dy), (0, 0, 0), cv2.MARKER_CROSS, 10, 3)
        cv2.drawMarker(panel, (dx, dy), color, cv2.MARKER_CROSS, 10, 1)
        return dx, dy, color

    for feat in features:
        dx, dy, color = _draw_feature(panel_tr, feat, fill=False)
        label = "D" if feat["is_dust"] else "R"
        cv2.putText(panel_tr, label, (dx + 7, dy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    cv2.putText(panel_tr, "Feature contour (R=Real C=Dust)", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

    # --- 左下: 熱區二值化 (Top X%) ---
    panel_bl = np.zeros((sz, sz, 3), dtype=np.uint8)
    pos_vals = anomaly_f[anomaly_f > 0]
    if heatmap_binary is not None:
        hb_rsz = cv2.resize(heatmap_binary, (sz, sz), interpolation=cv2.INTER_NEAREST)
        panel_bl[hb_rsz > 0] = (255, 255, 255)
    elif len(pos_vals) > 0:
        thr = np.percentile(pos_vals, 100 - top_percent)
        hb = (anomaly_f >= thr).astype(np.uint8) * 255
        hb_rsz = cv2.resize(hb, (sz, sz), interpolation=cv2.INTER_NEAREST)
        panel_bl[hb_rsz > 0] = (255, 255, 255)
    scope = " (ROI)" if evaluation_mask is not None else ""
    cv2.putText(panel_bl, f"Top {top_percent:g}%{scope}", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

    # --- 右下: 判定結果 ---
    panel_br = np.zeros((sz, sz, 3), dtype=np.uint8)
    # dust mask as blue background
    panel_br[dm_sm > 0] = (180, 80, 0)
    # feature areas
    real_count = sum(1 for f in features if not f["is_dust"])
    dust_count = sum(1 for f in features if f["is_dust"])
    for feat in features:
        _draw_feature(panel_br, feat, fill=True)

    verdict_color = (0, 0, 255) if not is_dust else (0, 200, 255)
    verdict_text = f"R:{real_count} D:{dust_count}"
    cv2.putText(panel_br, f"TwoStage {verdict_text}", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, verdict_color, 1)
    cv2.putText(panel_br, "B=DustMask R=Real C=Dust", (5, sz - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (128, 128, 128), 1)

    for panel in (panel_tl, panel_tr, panel_bl, panel_br):
        _draw_aoi_roi_outline(panel, evaluation_mask)

    # --- 組合 2x2 ---
    top_row = np.hstack([panel_tl, panel_tr])
    bottom_row = np.hstack([panel_bl, panel_br])
    return np.vstack([top_row, bottom_row])


def build_aoi_roi_debug_panel(
    tile_image: np.ndarray,
    anomaly_map: Optional[np.ndarray],
    heatmap_binary: Optional[np.ndarray],
    dust_mask: Optional[np.ndarray],
    roi_mask: Optional[np.ndarray],
    tile_size: int = 512,
    top_percent: Optional[float] = None,
    original_image: Optional[np.ndarray] = None,
    is_dust: bool = False,
    region_details: Optional[list] = None,
    decision_binary: Optional[np.ndarray] = None,
    iou: float = 0.0,
    metric_name: str = "COV",
    iou_threshold: float = 0.01,
    valid_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """AOI Top% 核心沿用一般灰塵診斷圖，保留完整 tile 的底圖與比例。"""
    if (heatmap_binary is None or dust_mask is None or roi_mask is None
            or not np.any(roi_mask)):
        return None
    h, w = roi_mask.shape
    allowed = roi_mask > 0

    def _scoped_mask(values):
        if values.ndim == 3:
            values = cv2.cvtColor(values, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize((values > 0).astype(np.uint8), (w, h),
                             interpolation=cv2.INTER_NEAREST)
        return ((resized > 0) & allowed).astype(np.uint8) * 255

    core = _scoped_mask(heatmap_binary)
    dust = _scoped_mask(dust_mask)
    labels = None
    if decision_binary is not None:
        _, labels = cv2.connectedComponents(_scoped_mask(decision_binary), connectivity=8)
    debug = build_dust_iou_debug_image(
        tile_image, anomaly_map, dust, core, iou,
        100.0 if top_percent is None else top_percent, is_dust,
        region_details=region_details, region_labels=labels,
        original_image=original_image, metric_name=metric_name,
        iou_threshold=iou_threshold, roi_core_display=True, roi_mask=roi_mask,
        valid_mask=valid_mask,
    )
    return cv2.resize(debug, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)


def _draw_dashed_contour(
    img: np.ndarray,
    fg_inner: np.ndarray,
    color: tuple,
    dash_len: int = 6,
    gap_len: int = 4,
) -> None:
    """fg_inner 的輪廓以沿路徑 dash_len on / gap_len off 的虛線畫在 img 上。
    使用 CHAIN_APPROX_NONE 取每個輪廓像素，確保水平/垂直線都能正確顯示。"""
    cnts, _ = cv2.findContours(fg_inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cnt in cnts:
        pts = cnt[:, 0, :]          # shape (N, 2)
        n = len(pts)
        if n < 2:
            continue
        draw = True
        count = 0
        for i in range(n):
            j = (i + 1) % n
            if draw:
                cv2.line(img, tuple(pts[i]), tuple(pts[j]), color, 1, cv2.LINE_AA)
            count += 1
            if count >= (dash_len if draw else gap_len):
                count = 0
                draw = not draw


def ensure_bgr(img: np.ndarray) -> np.ndarray:
    """將 grayscale / 單通道 ndarray 統一轉為 BGR，多通道直接 copy"""
    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()


def render_pc_masked_roi(roi_bgr: np.ndarray, fg_mask: Optional[np.ndarray]) -> np.ndarray:
    """Panel 1: Original ROI，panel 外區塗暗紅 + 對角斜線標示 masked 區"""
    panel = roi_bgr.copy()
    if fg_mask is None:
        return panel
    panel[fg_mask == 0] = (0, 0, 60)
    # 對角斜線 mask (向量化，不用 Python loop)
    h, w = panel.shape[:2]
    yy, xx = np.indices((h, w))
    hatch = ((xx - yy) % 12 == 0)
    stripe = hatch & (fg_mask == 0)
    panel[stripe] = (0, 0, 120)
    return panel


def render_pc_overlay(
    roi_bgr: np.ndarray,
    fg_mask: Optional[np.ndarray],
    anomaly_map: Optional[np.ndarray],
) -> np.ndarray:
    """Panel 2: 將 anomaly_map 歸一化 + JET colormap 半透明疊加於 ROI 上，panel 外塗暗紅"""
    h, w = roi_bgr.shape[:2]
    panel = roi_bgr.copy()
    if anomaly_map is None or anomaly_map.size == 0:
        cv2.putText(panel, "No anomaly map", (20, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return panel
    amap = np.asarray(anomaly_map, dtype=np.float32)
    if amap.shape[:2] != (h, w):
        amap = cv2.resize(amap, (w, h))
    if fg_mask is not None:
        amap = amap * (fg_mask.astype(np.float32) / 255.0)
    peak = float(np.max(amap)) if amap.size > 0 else 0.0
    if peak > 1e-6:
        amap_u8 = (amap / peak * 255.0).clip(0, 255).astype(np.uint8)
    else:
        amap_u8 = np.zeros((h, w), dtype=np.uint8)
    heatmap = cv2.applyColorMap(amap_u8, cv2.COLORMAP_JET)
    panel = cv2.addWeighted(roi_bgr, 0.5, heatmap, 0.5, 0)
    if fg_mask is not None:
        panel[fg_mask == 0] = (0, 0, 60)
    return panel


def _region_display_tag(region: dict) -> str:
    status = region.get("bomb_status")
    if status == "PARTIAL_BOMB":
        return "NG (partial BOMB)"
    if status == "BOMB":
        return "BOMB"
    if status == "IGNORED_BY_AOI_BOMB":
        return "IGNORED (AOI BOMB)"
    return "DUST" if region.get("is_dust") else "REAL_NG"


def _bomb_region_summary(regions: list) -> str:
    statuses = [region["bomb_status"] for region in regions]
    summary = (
        f"BOMB:{statuses.count('BOMB')} Partial:{statuses.count('PARTIAL_BOMB')} "
        f"Remaining NG:{sum(s in ('REAL_NG', 'PARTIAL_BOMB') for s in statuses)} "
        f"Dust:{statuses.count('DUST')}"
    )
    ignored = statuses.count('IGNORED_BY_AOI_BOMB')
    return summary + (f" Ignored:{ignored}" if ignored else "")


def build_bomb_region_debug_panel(
    diagnostics: dict, tile_size: int, tile_image: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Show final region evidence instead of the cached dust-only verdicts."""
    binary = diagnostics["heatmap_binary"]
    _count, labels = cv2.connectedComponents((binary > 0).astype(np.uint8), connectivity=8)
    panel = np.zeros((*binary.shape, 3), dtype=np.uint8)
    for region in diagnostics["regions"]:
        color = (0, 255, 0) if region.get("is_dust") else (0, 0, 255)
        panel[labels == region["label_id"]] = color
    if diagnostics.get("ignored_mask") is not None:
        panel[diagnostics["ignored_mask"] > 0] = (128, 128, 128)
    panel[diagnostics["excluded_mask"] > 0] = (255, 0, 255)
    if tile_image is not None:
        base = cv2.resize(ensure_bgr(tile_image), (binary.shape[1], binary.shape[0]))
        active = np.any(panel > 0, axis=2)
        base[active] = (base[active] * 0.65 + panel[active] * 0.35).astype(np.uint8)
        panel = base
    panel = cv2.resize(panel, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)
    cv2.putText(panel, _bomb_region_summary(diagnostics["regions"]), (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return panel


def build_region_zoom_panels(
    heatmap_binary: Optional[np.ndarray],
    dust_mask: Optional[np.ndarray],
    region_details: Optional[list],
    tile_size: int = 512,
    metric_name: str = "COV",
    iou_threshold: float = 0.01,
    high_cov_threshold: Optional[float] = None,
    max_panels: int = 3,
    method_label: str = "",
    bomb_excluded_mask: Optional[np.ndarray] = None,
    bomb_ignored_mask: Optional[np.ndarray] = None,
    bomb_priority_applied: bool = False,
    tile_image: Optional[np.ndarray] = None,
    display_heatmap_binary: Optional[np.ndarray] = None,
    display_top_percent: Optional[float] = None,
    roi_mask: Optional[np.ndarray] = None,
    shared_core_decision: bool = False,
) -> List[Tuple[np.ndarray, str]]:
    """為每個異常區域生成放大面板（二值化 heatmap + 灰塵遮罩疊加 + 計算數值標註）。

    Args:
        heatmap_binary: 二值化 heatmap（來自 check_dust_per_region）
        dust_mask: 灰塵遮罩（原始尺寸）
        region_details: per-region 判定結果列表
        tile_size: 面板大小
        metric_name: "COV" 或 "IOU"
        iou_threshold: 判定閾值
        max_panels: 最多生成幾張
        tile_image: 原始 tile，提供時在原圖上疊加半透明遮罩
        display_heatmap_binary: 可選的顯示核心；正式判定及數值仍使用原始區域

    Returns:
        [(panel_image, label_text), ...] 最多 max_panels 筆
    """
    if not region_details or heatmap_binary is None:
        return []

    # 保留的 NG 優先，再顯示已排除的 BOMB/DUST；同類依分數排序。
    sorted_regions = sorted(
        region_details,
        key=lambda r: (
            3 if r.get("is_dust", False) else 2 if r.get("bomb_status") == "IGNORED_BY_AOI_BOMB"
            else 1 if r.get("bomb_status") == "BOMB" else 0,
            -float(r.get("max_score", 0.0)),
            int(r.get("label_id", 0)),
        ),
    )[:max_panels]

    # 準備 tile_size 尺寸的二值化圖與灰塵遮罩
    heat_bin = heatmap_binary
    if len(heat_bin.shape) == 3:
        heat_bin = heat_bin[:, :, 0]
    display_bin = heat_bin
    decision_labels = None
    if display_heatmap_binary is not None:
        display_bin = cv2.resize(display_heatmap_binary, (heat_bin.shape[1], heat_bin.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)
        _, decision_labels = cv2.connectedComponents((heat_bin > 0).astype(np.uint8), connectivity=8)
    heat_resized = cv2.resize(display_bin, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)
    bomb_resized = None
    if bomb_excluded_mask is not None:
        bomb_resized = cv2.resize(bomb_excluded_mask, (tile_size, tile_size),
                                  interpolation=cv2.INTER_NEAREST)
    ignored_resized = None
    if bomb_ignored_mask is not None:
        ignored_resized = cv2.resize(bomb_ignored_mask, (tile_size, tile_size),
                                     interpolation=cv2.INTER_NEAREST)

    dm_resized = None
    if dust_mask is not None:
        dm = dust_mask
        if len(dm.shape) == 3:
            dm = cv2.cvtColor(dm, cv2.COLOR_BGR2GRAY)
        dm_resized = cv2.resize(dm, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)

    h_src, w_src = heatmap_binary.shape[:2]
    roi_border = (_aoi_roi_outline_mask(roi_mask, (tile_size, tile_size))
                  if roi_mask is not None else None)
    original = (cv2.resize(ensure_bgr(tile_image), (tile_size, tile_size))
                if tile_image is not None else None)
    results = []

    for region in sorted_regions:
        try:
            # 原圖覆核保留的真缺陷優先於較強的灰塵 heatmap 峰值。
            peak_yx = region["peak_yx"]
            if (region.get("feature_reviewed") and not region.get("is_dust")
                    and region.get("bomb_status") not in
                    ("BOMB", "PARTIAL_BOMB", "IGNORED_BY_AOI_BOMB")):
                reviewed_peak = region.get("real_feature_peak_yx")
                if reviewed_peak is not None:
                    peak_yx = reviewed_peak
            peak_y = int(peak_yx[0] * tile_size / h_src)
            peak_x = int(peak_yx[1] * tile_size / w_src)

            crop_sz = tile_size // 2
            y1 = max(0, peak_y - crop_sz // 2)
            x1 = max(0, peak_x - crop_sz // 2)
            y2 = min(tile_size, y1 + crop_sz)
            x2 = min(tile_size, x1 + crop_sz)
            if y2 - y1 < crop_sz:
                y1 = max(0, y2 - crop_sz)
            if x2 - x1 < crop_sz:
                x1 = max(0, x2 - crop_sz)

            # 底圖：二值化 heatmap 區域（白色）在黑色背景上
            heat_crop = heat_resized[y1:y2, x1:x2]
            base = np.zeros((crop_sz, crop_sz, 3), dtype=np.uint8)
            base[heat_crop > 0] = (255, 255, 255)  # 白色 = 熱區

            # 疊加灰塵遮罩（黃色）與重疊區域（綠色）
            if dm_resized is not None:
                dm_crop = dm_resized[y1:y2, x1:x2]
                dust_only = (dm_crop > 0) & (heat_crop == 0)
                overlap = (heat_crop > 0) & (dm_crop > 0)
                base[dust_only] = (0, 255, 255)   # 黃色 (BGR) = 僅灰塵
                base[overlap] = (0, 255, 0)        # 綠色 = 重疊

            if bomb_resized is not None:
                base[bomb_resized[y1:y2, x1:x2] > 0] = (255, 0, 255)
            if ignored_resized is not None:
                base[ignored_resized[y1:y2, x1:x2] > 0] = (128, 128, 128)

            if original is not None:
                background = original[y1:y2, x1:x2].copy()
                active = np.any(base > 0, axis=2)
                background[active] = (background[active] * 0.65 + base[active] * 0.35).astype(np.uint8)
                base = background

            if roi_border is not None:
                base[roi_border[y1:y2, x1:x2]] = (255, 255, 0)
            panel = cv2.resize(base, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)

            # Dark backing keeps scores/reasons readable on bright source images.
            core_view = decision_labels is not None and display_top_percent is not None
            extra_y = 160 if method_label else 135
            header_bottom = (extra_y + (15 if shared_core_decision else 40)
                             if core_view else 145 if method_label else 120)
            cv2.rectangle(panel, (0, 0), (tile_size - 1, header_bottom),
                          (20, 20, 20), -1)
            cv2.rectangle(panel, (0, tile_size - 30), (tile_size - 1, tile_size - 1),
                          (20, 20, 20), -1)

            # 標註計算過程
            cov = region["coverage"]
            area = region["area"]
            dust_ol = region["dust_overlap"]
            has_metric_denominator = "metric_denominator" in region
            metric_denominator = region.get("metric_denominator", area)
            is_dust = region["is_dust"]
            score = float(region.get("max_score", 0.0))
            tag = _region_display_tag(region)
            tag_color = (255, 0, 255) if tag == "BOMB" else (0, 200, 255) if is_dust else (0, 0, 255)
            if region.get("bomb_status") == "IGNORED_BY_AOI_BOMB":
                tag_color = (160, 160, 160)

            cv2.putText(panel, f"{tag}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, tag_color, 2)
            if metric_name == "IOU" and not has_metric_denominator:
                metric_text = f"{metric_name}: {cov:.4f} (overlap:{dust_ol})"
            else:
                metric_text = f"{metric_name}: {dust_ol}/{metric_denominator} = {cov:.4f}"
            if core_view and not shared_core_decision:
                metric_text = "Decision " + metric_text
            cv2.putText(panel, metric_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
            cv2.putText(panel, f"Score: {score:.4f}", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
            peak_in = region.get("peak_in_dust", True)
            sub_rescue = region.get("dust_sub_peak_rescue", False)
            thr_str = f"Thr:{iou_threshold:.3f}"
            if region.get("bomb_status") == "IGNORED_BY_AOI_BOMB":
                reason = "Not evaluated: AOI bomb priority"
            elif tag == "BOMB" and bomb_priority_applied:
                reason = "AOI bomb priority: region excluded"
            elif tag == "BOMB":
                reason = f"BOMB excluded: {region['bomb_excluded_px']} px"
            elif region.get("bomb_status") == "PARTIAL_BOMB":
                reason = (f"BOMB: {region['bomb_excluded_px']} px; "
                          f"remaining NG: {region['bomb_remaining_px']} px")
            elif region.get("roi_residual_method") == "grid_original_roi":
                status = region["roi_residual_status"]
                reason = ("GRID: Core in dust + original clear -> DUST" if status == "clear" else
                          "GRID: Unmatched original feature -> REAL_NG" if status == "remaining" else
                          "GRID: Dust unconfirmed -> KEEP_NG")
            elif region.get("roi_residual_status"):
                status = region["roi_residual_status"]
                reason = ("ROI_RESIDUAL 2/2 clear -> DUST" if status == "clear" else
                          "ROI_RESIDUAL Remaining -> REAL_NG" if status == "remaining" else
                          "ROI_RESIDUAL Unconfirmed -> KEEP_NG")
            elif region.get("feature_reviewed"):
                matched = int(region.get("feature_review_matched", 0))
                unmatched = int(region.get("feature_review_unmatched", 0))
                outcome = "DUST" if is_dust else "REAL_NG"
                reason = f"FEATURE_MATCH Dust:{matched} Real:{unmatched} -> {outcome}"
                if region.get("feature_review_reason") == "no_matched_features":
                    reason = f"FEATURE_MATCH NoMatch Dust:{matched} Real:{unmatched} -> {outcome}"
            elif is_dust and peak_in:
                reason = f"PeakInDust {metric_name}>={thr_str} -> DUST"
            elif is_dust and sub_rescue:
                reason = f"SubPeakRescue {metric_name}>={thr_str} -> DUST"
            elif is_dust:
                if high_cov_threshold is not None:
                    reason = f"HighCOV>=Thr:{high_cov_threshold:.3f} -> DUST"
                else:
                    reason = "HighCOV -> DUST"
            elif cov < iou_threshold:
                reason = f"{metric_name}:{cov:.3f}<Thr:{iou_threshold:.3f} -> REAL_NG"
            else:
                reason = f"PeakNotInDust {metric_name}:{cov:.3f} -> REAL_NG"
            cv2.putText(panel, reason, (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, tag_color, 1)

            # 判定方式 label
            if method_label:
                ml_color = (0, 200, 255) if "DUST" in method_label else (0, 100, 255)
                cv2.putText(panel, f"[{method_label}]", (10, 135),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, ml_color, 1)

            if core_view and shared_core_decision:
                cv2.putText(panel, f"ROI Top {display_top_percent:g}% (decision / display)",
                            (10, extra_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
            elif core_view:
                region_core = (display_bin > 0) & (decision_labels == region["label_id"])
                core_area = int(np.count_nonzero(region_core))
                core_overlap = 0
                if dust_mask is not None:
                    core_dust = dust_mask
                    if core_dust.ndim == 3:
                        core_dust = cv2.cvtColor(core_dust, cv2.COLOR_BGR2GRAY)
                    core_dust = cv2.resize(core_dust, (w_src, h_src), interpolation=cv2.INTER_NEAREST)
                    core_overlap = int(np.count_nonzero(region_core & (core_dust > 0)))
                core_cov = core_overlap / core_area if core_area else 0.0
                cv2.putText(panel, f"View: ROI Top {display_top_percent:g}% core", (10, extra_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
                cv2.putText(panel, f"Core COV: {core_overlap}/{core_area} = {core_cov:.4f} (display)",
                            (10, extra_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

            # 圖例
            legend_y = tile_size - 15
            legend = ("White=Heat Yellow=Dust Green=Overlap Magenta=BOMB"
                      if bomb_resized is not None else "White=Heat  Yellow=Dust  Green=Overlap")
            if bomb_priority_applied:
                legend = "Magenta=BOMB Gray=Ignored Yellow=Dust Green=Overlap"
            elif core_view:
                legend = "White=Core  Yellow=Dust  Green=Overlap"
            cv2.putText(panel, legend, (10, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)

            method_suffix = f" [{method_label}]" if method_label else ""
            label = (
                f"Region#{region['label_id']} {tag} "
                f"Score:{score:.4f} {metric_name}:{cov:.3f}{method_suffix}"
            )
            results.append((panel, label))
        except Exception as e:
            print(f"⚠️ Region zoom panel #{region.get('label_id', '?')} failed: {e}")

    return results


def build_feature_zoom_panels(
    heatmap_binary: Optional[np.ndarray],
    dust_mask: Optional[np.ndarray],
    ts_features: Optional[list],
    tile_w_orig: int,
    tile_h_orig: int,
    tile_size: int = 512,
    max_panels: int = 3,
    final_label: str = "",
    roi_mask: Optional[np.ndarray] = None,
) -> List[Tuple[np.ndarray, str]]:
    """為每個 TWO_STAGE feature 生成放大面板（與 Original 上的 D/R 圈一一對應）。

    輸入的 ts_features 來自 check_dust_two_stage，欄位：
      - abs_pos: (x, y) tile pixel 座標
      - area: feature 像素數
      - type: "bright" / "dark"
      - feature_contour: 實際 feature mask 輪廓（tile pixel 座標）
      - dust_overlap: feature mask 內落在 dust_mask 的像素數
      - dust_ratio: feature 與 dust_mask 的重疊比例
      - dust_association_ratio: feature 落在灰塵核心關聯外擴區的比例
      - dust_distance_px: feature 到灰塵核心的最短距離
      - is_dust: dust_ratio 是否達門檻
      - zone_dust_cov: feature 所屬 hot zone 與 dust_mask 的覆蓋率
      - dust_reason: "feature_overlap" / "association_halo" / "zone_dominated" / "clean"

    Returns:
        [(panel_image, label_text), ...] 最多 max_panels 筆
    """
    if not ts_features:
        return []

    # REAL feature 是最終保留 NG 的依據，debug 顯示時優先排在前面；
    # 同類 feature 內再按 area 降序，避免大面積 dust 把 real feature 擠掉。
    sorted_feats = [
        feat for _orig_idx, feat in sorted(
            enumerate(ts_features),
            key=lambda item: (
                bool(item[1].get("is_dust", False)),
                -int(item[1].get("area", 0)),
                item[0],
            ),
        )
    ][:max_panels]

    if heatmap_binary is not None:
        heat_bin = heatmap_binary
        if len(heat_bin.shape) == 3:
            heat_bin = heat_bin[:, :, 0]
        heat_resized = cv2.resize(heat_bin, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)
    else:
        heat_resized = np.zeros((tile_size, tile_size), dtype=np.uint8)

    dm_resized = None
    if dust_mask is not None:
        dm = dust_mask
        if len(dm.shape) == 3:
            dm = cv2.cvtColor(dm, cv2.COLOR_BGR2GRAY)
        dm_resized = cv2.resize(dm, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)

    sx = tile_size / max(1, tile_w_orig)
    sy = tile_size / max(1, tile_h_orig)
    roi_border = (_aoi_roi_outline_mask(roi_mask, (tile_size, tile_size))
                  if roi_mask is not None else None)
    results = []

    for idx, feat in enumerate(sorted_feats, start=1):
        try:
            abs_x, abs_y = feat["abs_pos"]
            cx = int(abs_x * sx)
            cy = int(abs_y * sy)

            crop_sz = tile_size // 2
            y1 = max(0, cy - crop_sz // 2)
            x1 = max(0, cx - crop_sz // 2)
            y2 = min(tile_size, y1 + crop_sz)
            x2 = min(tile_size, x1 + crop_sz)
            if y2 - y1 < crop_sz:
                y1 = max(0, y2 - crop_sz)
            if x2 - x1 < crop_sz:
                x1 = max(0, x2 - crop_sz)

            heat_crop = heat_resized[y1:y2, x1:x2]
            base = np.zeros((crop_sz, crop_sz, 3), dtype=np.uint8)
            base[heat_crop > 0] = (255, 255, 255)

            if dm_resized is not None:
                dm_crop = dm_resized[y1:y2, x1:x2]
                dust_only = (dm_crop > 0) & (heat_crop == 0)
                overlap = (heat_crop > 0) & (dm_crop > 0)
                base[dust_only] = (0, 255, 255)
                base[overlap] = (0, 255, 0)

            if roi_border is not None:
                base[roi_border[y1:y2, x1:x2]] = (255, 255, 0)
            panel = cv2.resize(base, (tile_size, tile_size), interpolation=cv2.INTER_NEAREST)

            is_dust = bool(feat.get("is_dust", False))
            dust_ratio = float(feat.get("dust_ratio", 0.0))
            area = int(feat.get("area", 0))
            dust_overlap = int(feat.get("dust_overlap", round(dust_ratio * area)))
            association_overlap = int(feat.get("dust_association_overlap", 0))
            association_ratio = float(feat.get("dust_association_ratio", 0.0))
            dust_distance_px = feat.get("dust_distance_px")
            spot_type = feat.get("type", "?")
            zone_dust_cov = feat.get("zone_dust_cov", None)
            dust_reason = str(feat.get("dust_reason", ""))
            tag = "DUST" if is_dust else "REAL"
            if is_dust and dust_reason == "association_halo":
                tag = "DUST-HALO"
            elif is_dust and dust_reason == "zone_dominated":
                tag = "DUST-ZONE"
            elif is_dust and dust_reason == "small_core_residual":
                tag = "DUST-VERIFIED"
            tag_color = (0, 200, 255) if is_dust else (0, 0, 255)
            outline_color = (255, 255, 0) if is_dust else (0, 0, 255)
            zoom_scale = tile_size / max(1, crop_sz)
            contour_points = feat.get("feature_contour") or []
            if contour_points:
                pts = []
                for px, py in contour_points:
                    panel_x = int(round((float(px) * sx - x1) * zoom_scale))
                    panel_y = int(round((float(py) * sy - y1) * zoom_scale))
                    pts.append([panel_x, panel_y])
                contour = np.asarray(pts, dtype=np.int32).reshape((-1, 1, 2))
                if len(contour) >= 2:
                    cv2.drawContours(panel, [contour], -1, (0, 0, 0), 5)
                    cv2.drawContours(panel, [contour], -1, outline_color, 3)

            marker_x = int(round((cx - x1) * zoom_scale))
            marker_y = int(round((cy - y1) * zoom_scale))
            cv2.drawMarker(
                panel,
                (marker_x, marker_y),
                (0, 0, 0),
                cv2.MARKER_CROSS,
                18,
                4,
            )
            cv2.drawMarker(
                panel,
                (marker_x, marker_y),
                outline_color,
                cv2.MARKER_CROSS,
                18,
                2,
            )

            cv2.putText(panel, f"Feature: {tag}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, tag_color, 2)
            cv2.putText(panel, f"FeatureDust: {dust_overlap}/{area} = {dust_ratio:.3f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
            distance_text = (
                f"{float(dust_distance_px):.1f}px"
                if dust_distance_px is not None
                else "n/a"
            )
            cv2.putText(
                panel,
                f"AssocDust: {association_overlap}/{area} = {association_ratio:.3f}  Dist:{distance_text}",
                (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (220, 220, 220),
                1,
            )
            cv2.putText(panel, f"Type: {spot_type}  Pos:({abs_x},{abs_y})", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
            text_y = 135
            if zone_dust_cov is not None:
                cv2.putText(panel, f"ZoneDustCOV: {float(zone_dust_cov):.3f}", (10, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
                text_y += 25

            if final_label:
                final_color = (0, 200, 255) if "DUST" in final_label else (0, 100, 255)
                cv2.putText(panel, f"Final: {final_label}", (10, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, final_color, 1)
                text_y += 25
            if feat.get("residual_confirmed"):
                cv2.putText(panel, "Verified: raw core + whole ROI", (10, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

            legend_y = tile_size - 15
            cv2.putText(panel, "BG: W=Heat Y=Dust G=Heat&Dust", (10, legend_y - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)
            cv2.putText(panel, "Feature outline: Red=REAL Cyan=DUST", (10, legend_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

            final_suffix = f" Final:{final_label}" if final_label else ""
            label = f"Feat#{idx} Feature:{tag} ratio:{dust_ratio:.3f}{final_suffix}"
            results.append((panel, label))
        except Exception as e:
            print(f"⚠️ Feature zoom panel #{idx} failed: {e}")

    return results


class HeatmapManager:
    """熱力圖生成與儲存管理"""

    def __init__(self, base_dir: str, save_format: str = "png"):
        """
        Args:
            base_dir: 熱力圖儲存根目錄
            save_format: 儲存格式 (png / jpg)
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.save_format = save_format.lower()

    @classmethod
    def for_inference_records(cls, heatmap_config: Dict[str, Any]) -> "HeatmapManager":
        """Use JPEG for new records even when a station retains the legacy save_format."""
        record_format = str(heatmap_config.get("record_image_format", "jpg")).strip().lower()
        if record_format == "jpeg":
            record_format = "jpg"
        if record_format not in ("jpg", "png"):
            raise ValueError("heatmap.record_image_format must be jpg or png")
        return cls(heatmap_config.get("base_dir", "/data/capi_ai/heatmaps"), record_format)

    def _write_image(self, filepath: Path, image: np.ndarray) -> str:
        with file_write_intent(filepath) as intent:
            if self.save_format in ("jpg", "jpeg"):
                ok = cv2.imwrite(str(filepath), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                ok = cv2.imwrite(str(filepath), image)
            if intent is not None:
                intent["succeeded"] = bool(ok)
        if not ok:
            raise OSError(f"無法寫入推論圖片 {filepath}")
        return str(filepath)

    @staticmethod
    def _draw_split_color_header(header, info_text, verdict, verdict_color, x=10, y=30, font_scale=0.7):
        """繪製分色 header: 資訊段白色 + verdict 段跟隨判定顏色"""
        cv2.putText(header, info_text, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (220, 220, 220), 2)
        (info_w, _), _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        cv2.putText(header, verdict, (x + info_w, y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, verdict_color, 2)

    def _render_edge_header(
        self,
        width: int,
        info: str,
        verdict: str,
        verdict_color: Tuple[int, int, int],
        extra_right: str = "",
        height: int = 50,
        font_scale: float = 0.65,
    ) -> np.ndarray:
        """Phase 7.2-C: Edge defect 組合圖通用 header helper。

        Layout:
          [左側 info 白字] [verdict 大字彩色] ............ [右側 extra_right 灰字]

        Verdict 字大小 = font_scale × 1.5，thickness=2 突出。

        Args:
            width: header 寬度（通常 = composite width）
            info: 左側資訊字串，白字
            verdict: 判定結果字串（NG / OK (dust) / ...）
            verdict_color: verdict 字顏色 BGR
            extra_right: 右側可選輔助字串（灰字）— 用於 PC shift/fallback 資訊
            height: header 高度（預設 50）
            font_scale: info 字體 scale（verdict 會自動 × 1.5 放大）

        Returns:
            header image (height, width, 3) uint8
        """
        header = np.zeros((height, width, 3), dtype=np.uint8)
        # info 白字
        cv2.putText(header, info, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (220, 220, 220), 2)
        (info_w, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        # verdict 大字（緊跟 info 後方）
        verdict_scale = font_scale * 1.5
        cv2.putText(header, verdict, (10 + info_w, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, verdict_scale, verdict_color, 2)
        # 右側 extra 字（若有）
        if extra_right:
            (ex_w, _), _ = cv2.getTextSize(extra_right, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(header, extra_right, (width - ex_w - 10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 255), 1)
        return header

    def get_save_dir(self, glass_id: str, date_str: str = "", run_tag: str = "") -> Path:
        """
        取得儲存目錄路徑

        Args:
            glass_id: 玻璃 ID
            date_str: 日期字串 (YYYYMMDD)，空值則使用今天
            run_tag: 可選的單次推論子目錄標籤（隔離同日重複投片與重推路徑）
        """
        if not date_str:
            date_str = time.strftime("%Y%m%d")
        save_dir = self.base_dir / date_str / glass_id
        if run_tag:
            safe_tag = "".join(
                ch if ch.isalnum() or ch in "_.-" else "_"
                for ch in str(run_tag).strip()
            ).strip(".")[:80]
            if safe_tag:
                save_dir = save_dir / safe_tag
        save_dir.mkdir(parents=True, exist_ok=True)
        return save_dir

    def generate_heatmap_overlay(
        self,
        tile_image: np.ndarray,
        anomaly_map: np.ndarray,
        alpha: float = 0.5,
        valid_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        將 anomaly_map 以熱力圖方式疊加到原始 tile 上

        Args:
            tile_image: 原始 tile 圖片 (BGR 或灰階)
            anomaly_map: 異常熱圖 (2D float)
            alpha: 熱力圖透明度
            valid_mask: 有效區域遮罩（可選，0 區域不納入 min-max 色階）

        Returns:
            疊加後的 BGR 圖片
        """
        # 確保 tile 為 BGR
        if len(tile_image.shape) == 2:
            base = cv2.cvtColor(tile_image, cv2.COLOR_GRAY2BGR)
        elif tile_image.shape[2] == 1:
            base = cv2.cvtColor(tile_image, cv2.COLOR_GRAY2BGR)
        else:
            base = tile_image.copy()

        # 將 anomaly_map 正規化到 0-255（僅用於顯示，排除遮罩歸零像素）
        norm_map = normalize_heatmap_for_display(anomaly_map, valid_mask=valid_mask)

        # 調整大小匹配 tile
        if norm_map.shape != base.shape[:2]:
            norm_map = cv2.resize(norm_map, (base.shape[1], base.shape[0]))

        # 套用 colormap
        heatmap = cv2.applyColorMap(norm_map, cv2.COLORMAP_JET)

        # 疊加
        result = cv2.addWeighted(heatmap, alpha, base, 1 - alpha, 0)

        return result

    def save_tile_heatmap(
        self,
        save_dir: Path,
        image_name: str,
        tile_id: int,
        tile_image: np.ndarray,
        anomaly_map: np.ndarray,
        score: float,
        tile_info: Any = None,
        score_threshold: float = 0.5,
        iou_threshold: float = 0.01,
        dust_metric: str = "coverage",
        dust_high_cov_threshold: Optional[float] = None,
        dust_heatmap_top_percent: float = 5.0,
    ) -> str:
        """
        儲存單一 tile 的組合圖 (Original | Preprocessed | Heatmap | OMIT Crop | Dust Mask)

        完全參照 capi_missed_detection_analyzer.py 的四面板格式。
        如果沒有 OMIT/Dust 資料，則退化為 3-panel (Original | Preprocessed | Heatmap)。

        Args:
            tile_info: TileInfo 物件 (可選)，含 omit_crop_image, dust_mask 等
            score_threshold: 判定異常的分數門檻值
            iou_threshold: 判定灰塵的 IOU 門檻值

        Returns:
            儲存的檔案路徑
        """
        tile_size = 512
        is_half_spot = getattr(tile_info, 'is_half_spot_detection', False) if tile_info else False
        is_bright_spot = (getattr(tile_info, 'is_bright_spot_detection', False) or is_half_spot) if tile_info else False
        tile_score_threshold = getattr(tile_info, 'score_threshold', None) if tile_info else None
        if tile_score_threshold is not None:
            try:
                score_threshold = float(tile_score_threshold)
            except (TypeError, ValueError):
                pass

        roi = (getattr(tile_info, 'decision_context', None) or {}).get('aoi_judgment_roi', {})
        roi_mask = getattr(tile_info, 'aoi_roi_mask', None)

        def _draw_roi(panel):
            if not roi.get('enabled') or roi_mask is None:
                return panel
            panel = panel.copy()
            # Keep full-tile brightness/colors; draw outside the ROI so defects
            # on the evaluated boundary remain unobstructed.
            panel[_aoi_roi_outline_mask(roi_mask, panel.shape, thickness=2)] = (255, 255, 0)
            return panel

        def _roi_banner(composite):
            if not roi.get('enabled'):
                return composite
            result = "BOMB -> OK" if getattr(tile_info, 'is_bomb', False) else (
                "DUST -> OK" if getattr(tile_info, 'is_suspected_dust_or_scratch', False) else (
                "OK" if getattr(tile_info, 'is_aoi_coord_below_threshold', False)
                or getattr(tile_info, 'scratch_filtered', False)
                or getattr(tile_info, 'is_in_exclude_zone', False) else "NG"))
            banner = np.full((88, composite.shape[1], 3), (48, 40, 14), dtype=np.uint8)
            ax, ay = roi['aoi_product_xy']
            headline = (f"AOI ONLY +/-{roi['radius_product_px']} product px | "
                        f"AOI ({ax}, {ay}) | ROI RESULT: {result}")
            alignment = (tile_info.decision_context or {}).get("edge_aoi_alignment")
            if alignment:
                headline += f" | EDGE ALIGNED {alignment['tilt_deg']:+.2f} deg"
            crop_cov = (tile_info.decision_context or {}).get("aoi_crop_coverage") or {}
            if getattr(tile_info, 'insufficient_coverage', False) or crop_cov.get("insufficient_coverage"):
                headline += " | COVERAGE INSUFFICIENT"
            cv2.putText(banner, headline, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 0), 2)
            detail = (f"ROI score: {score:.4f} | THR: {score_threshold:.4f} | "
                      f"Full tile score: {roi['full_tile_score']:.4f} (reference only) | "
                      "CYAN BOX = EVALUATED | OUTSIDE IGNORED")
            cv2.putText(banner, detail, (14, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 240, 240), 1)
            return np.vstack([banner, composite])

        def _to_bgr_panel(img: np.ndarray) -> np.ndarray:
            panel = img.copy()
            if len(panel.shape) == 2:
                panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
            elif len(panel.shape) == 3 and panel.shape[2] == 1:
                panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
            return cv2.resize(panel, (tile_size, tile_size))

        original_src = getattr(tile_info, "original_image", None) if tile_info else None
        if original_src is None:
            original_src = tile_image

        orig = _to_bgr_panel(original_src)
        preprocessed = _to_bgr_panel(tile_image)

        # === B0F 二值化偵測模式，保留 OMIT 灰塵過濾證據 ===
        if is_bright_spot:
            is_bomb = getattr(tile_info, 'is_bomb', False) if tile_info else False
            bomb_code = getattr(tile_info, 'bomb_defect_code', '') if tile_info else ''
            is_dust = getattr(tile_info, 'is_suspected_dust_or_scratch', False)
            source_binary = getattr(tile_info, 'dust_heatmap_binary', None)

            # 紅色保留 NG；綠色顯示經 OMIT 灰塵過濾排除的原始候選。
            if anomaly_map is not None:
                binary_vis = preprocessed.copy()
                binary_resized = cv2.resize(
                    heatmap_to_uint8(anomaly_map), (tile_size, tile_size),
                    interpolation=cv2.INTER_NEAREST,
                )
                if source_binary is not None:
                    candidates = cv2.resize(
                        (source_binary > 0).astype(np.uint8), (tile_size, tile_size),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    binary_vis[(candidates > 0) & (binary_resized == 0)] = (0, 200, 0)
                # 紅色高亮標記偵測到的亮點區域
                binary_vis[binary_resized > 0] = (0, 0, 255)
                # 半透明混合
                binary_panel = cv2.addWeighted(preprocessed, 0.5, binary_vis, 0.5, 0)
            else:
                binary_panel = preprocessed.copy()
                cv2.putText(binary_panel, "No Binary", (150, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 128, 128), 2)

            binary_label = "Binarization (R=NG G=Filtered)" if source_binary is not None else "Binarization"
            labels = ["Original", "Preprocessed", binary_label]
            panels = [_draw_roi(p) for p in (orig, preprocessed, binary_panel)]

            omit_crop = getattr(tile_info, 'omit_crop_image', None)
            dust_mask = getattr(tile_info, 'dust_mask', None)
            dust_debug = getattr(tile_info, 'dust_iou_debug_image', None)
            if any(data is not None for data in (omit_crop, dust_mask, dust_debug)):
                def _diagnostic_panel(data, missing_label):
                    if data is not None:
                        return _to_bgr_panel(data)
                    panel = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                    cv2.putText(panel, missing_label, (130, 260),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 128, 128), 2)
                    return panel

                omit_panel = _diagnostic_panel(omit_crop, "No OMIT")
                if dust_mask is not None:
                    dust_panel = omit_panel.copy()
                    mask = cv2.resize(dust_mask, (tile_size, tile_size),
                                      interpolation=cv2.INTER_NEAREST)
                    _blend_color_on_mask(dust_panel, mask, (0, 255, 255), alpha=0.4)
                else:
                    dust_panel = _diagnostic_panel(None, "No Dust Data")
                debug_panel = _diagnostic_panel(dust_debug, "No Dust Debug")
                panels.extend([_draw_roi(omit_panel), _draw_roi(dust_panel), debug_panel])
                labels.extend(["OMIT Crop", "Dust Mask", "Dust Debug (G=Dust R=RealNG B=DustOnly)"])

            # --- 橫向拼接 ---
            composite = np.hstack(panels)
            comp_h, comp_w = composite.shape[:2]

            # --- 標籤列 ---
            label_h = 40
            label_bar = np.zeros((label_h, comp_w, 3), dtype=np.uint8)
            for i_lbl, lbl in enumerate(labels):
                lx = i_lbl * tile_size + 10
                text_width = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
                label_scale = 0.7 * min(1.0, (tile_size - 20) / max(1, text_width))
                cv2.putText(label_bar, lbl, (lx, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, label_scale, (200, 200, 200), 2)

            # --- 頂部 Header ---
            header_h = 60
            header = np.zeros((header_h, comp_w, 3), dtype=np.uint8)

            # 取得偵測統計
            if is_half_spot:
                max_diff = getattr(tile_info, 'half_spot_max_diff', 0)
                diff_thr = getattr(tile_info, 'half_spot_diff_threshold', 0)
                spot_area = getattr(tile_info, 'half_spot_area', 0)
                spot_min_area = getattr(tile_info, 'half_spot_min_area', 0)
                spot_label = "HALF"
            else:
                max_diff = getattr(tile_info, 'bright_spot_max_diff', 0) if tile_info else 0
                diff_thr = getattr(tile_info, 'bright_spot_diff_threshold', 0) if tile_info else 0
                spot_area = getattr(tile_info, 'bright_spot_area', 0) if tile_info else 0
                spot_min_area = getattr(tile_info, 'bright_spot_min_area', 0) if tile_info else 0
                spot_label = "B0F"

            if is_bomb:
                verdict = f"BOMB: {bomb_code} (Filtered as OK)"
                verdict_color = (255, 0, 255)
            elif is_dust:
                verdict = "DUST (Filtered as OK)"
                verdict_color = (0, 200, 255)
            elif score > 0:
                verdict = "NG"
                verdict_color = (0, 0, 255)
            else:
                verdict = "OK"
                verdict_color = (0, 255, 0)

            # 資訊段 + 判定段分色顯示
            info_text = f"{spot_label} | Diff:{max_diff} Area:{spot_area}px | DiffThr:{diff_thr} MinArea:{spot_min_area} | "
            self._draw_split_color_header(header, info_text, verdict, verdict_color, y=25, font_scale=0.6)
            detail_line = f"Tile#{tile_id} | {image_name}"
            mura = (getattr(tile_info, 'decision_context', None) or {}).get('black_mura') or {}
            if mura.get('enabled'):
                detail_line += (f" | DoG8/64 Max:{mura['max_residual']:.3f} Thr:{mura['threshold']:.3f}"
                                f" MinArea:{mura['min_area']}")
            dust_detail = getattr(tile_info, 'dust_detail_text', '')
            if dust_detail:
                detail_line += " | " + str(dust_detail).replace('\u2192', '->').replace('\u2190', '<-')
            cv2.putText(header, detail_line, (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

            final = _roi_banner(np.vstack([header, composite, label_bar]))

            filename = f"heatmap_{image_name}_tile{tile_id}.{self.save_format}"
            return self._write_image(save_dir / filename, final)

        # --- Panel 2: Heatmap Overlay ---
        tile_valid_mask = getattr(tile_info, 'mask', None) if tile_info is not None else None
        if anomaly_map is not None:
            display_map = getattr(tile_info, 'aoi_roi_full_map', None)
            if display_map is None:
                display_map = anomaly_map
            norm_map = normalize_heatmap_for_display(display_map, valid_mask=tile_valid_mask)
            heatmap_color = cv2.applyColorMap(norm_map, cv2.COLORMAP_JET)
            heatmap_color = cv2.resize(heatmap_color, (tile_size, tile_size))
            heatmap_panel = cv2.addWeighted(preprocessed, 0.5, heatmap_color, 0.5, 0)
        else:
            heatmap_panel = preprocessed.copy()
            cv2.putText(heatmap_panel, "No Heatmap", (150, 260),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 128, 128), 2)

        # --- Draw two-stage feature markers on Original & Heatmap ---
        ts_features = getattr(tile_info, 'dust_two_stage_features', None) if tile_info else None
        if ts_features:
            tile_h_orig, tile_w_orig = getattr(tile_info, 'height', tile_size), getattr(tile_info, 'width', tile_size)
            sx = tile_size / tile_w_orig
            sy = tile_size / tile_h_orig
            tile_x0 = getattr(tile_info, 'x', 0)
            tile_y0 = getattr(tile_info, 'y', 0)
            for feat in ts_features:
                abs_x, abs_y = feat["abs_pos"]
                # abs_pos is relative to tile origin, convert to panel coords
                dx = int(abs_x * sx)
                dy = int(abs_y * sy)
                if not (0 <= dx < tile_size and 0 <= dy < tile_size):
                    continue
                is_dust_feat = feat.get("is_dust", False)
                color = (0, 200, 0) if is_dust_feat else (0, 0, 255)
                marker_r = max(8, int(feat.get("area", 5) ** 0.5 * 2))
                # 只畫在 Heatmap panel；Original 保持乾淨
                cv2.circle(heatmap_panel, (dx, dy), marker_r, color, 2)
                label = "D" if is_dust_feat else "R"
                cv2.putText(heatmap_panel, label, (dx + marker_r + 3, dy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Keep low-coverage review evidence separate from two-stage/BOMB features.
        review_features = getattr(tile_info, 'dust_low_coverage_features', None) if tile_info else None
        if review_features:
            sx = tile_size / max(1, getattr(tile_info, 'width', tile_size))
            sy = tile_size / max(1, getattr(tile_info, 'height', tile_size))
            for feature in sorted(review_features, key=lambda f: not f.get('is_dust', False)):
                matched = bool(feature.get('is_dust', False))
                position = (feature.get('abs_pos') if matched else
                            feature.get('real_pos', feature.get('abs_pos')))
                if position is None:
                    continue
                dx, dy = int(position[0] * sx), int(position[1] * sy)
                if not (0 <= dx < tile_size and 0 <= dy < tile_size):
                    continue
                color = (0, 200, 0) if matched else (0, 0, 255)
                contour = feature.get('feature_contour')
                if contour is not None and len(contour) >= 2:
                    points = np.rint(np.asarray(contour).reshape(-1, 2) * [sx, sy]).astype(np.int32)
                    cv2.polylines(heatmap_panel, [points], True, color, 2)
                else:
                    cv2.circle(heatmap_panel, (dx, dy), 8, color, 2)
                cv2.putText(heatmap_panel, 'FM-D' if matched else 'FM-R', (dx + 10, dy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        residual_review = ((getattr(tile_info, 'decision_context', None) or {}).get('aoi_dust_residual') or {})
        residual_xy = residual_review.get('remaining_image_xy')
        if residual_review.get('status') != 'clear' and residual_xy is not None:
            sx = tile_size / max(1, getattr(tile_info, 'width', tile_size))
            sy = tile_size / max(1, getattr(tile_info, 'height', tile_size))
            lx, ly = tile_local_points(tile_info, residual_xy)
            rx, ry = int(lx * sx), int(ly * sy)
            if 0 <= rx < tile_size and 0 <= ry < tile_size:
                cv2.drawMarker(heatmap_panel, (rx, ry), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
                peak_label = 'RAW' if residual_review.get('method') == 'grid_original_roi' else 'ROI-R'
                cv2.putText(heatmap_panel, peak_label, (rx + 10, ry + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # --- Panel 3 & 4 & 5: OMIT Crop & Dust Mask & IOU Debug (如果有 tile_info) ---
        has_omit = False
        iou_debug_panel = None
        if tile_info is not None:
            omit_crop = getattr(tile_info, 'omit_crop_image', None)
            dust_mask = getattr(tile_info, 'dust_mask', None)
            dust_iou = getattr(tile_info, 'dust_heatmap_iou', 0.0)
            dust_detail = getattr(tile_info, 'dust_detail_text', '')
            is_dust = getattr(tile_info, 'is_suspected_dust_or_scratch', False)
            is_bomb = getattr(tile_info, 'is_bomb', False)
            bomb_code = getattr(tile_info, 'bomb_defect_code', '')
            dust_iou_debug = getattr(tile_info, 'dust_iou_debug_image', None)

            if omit_crop is not None:
                has_omit = True
                omit_panel = omit_crop.copy()
                if len(omit_panel.shape) == 2:
                    omit_panel = cv2.cvtColor(omit_panel, cv2.COLOR_GRAY2BGR)
                elif len(omit_panel.shape) == 3 and omit_panel.shape[2] == 1:
                    omit_panel = cv2.cvtColor(omit_panel, cv2.COLOR_GRAY2BGR)
                omit_panel = cv2.resize(omit_panel, (tile_size, tile_size))
            else:
                omit_panel = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                cv2.putText(omit_panel, "No OMIT", (170, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 128, 128), 2)
                has_omit = True  # 仍然顯示多面板

            if dust_mask is not None:
                dust_panel = omit_panel.copy()
                dust_colored = np.zeros_like(dust_panel)
                dust_resized = cv2.resize(dust_mask, (tile_size, tile_size))
                dust_colored[dust_resized > 0] = (0, 255, 255)
                dust_panel = cv2.addWeighted(dust_panel, 0.6, dust_colored, 0.4, 0)

            else:
                dust_panel = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                cv2.putText(dust_panel, "No Dust Data", (140, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 128, 128), 2)

            # Panel 5: IOU Debug 可視化 (2x2 重疊分析圖)
            if dust_iou_debug is not None:
                iou_debug_panel = cv2.resize(dust_iou_debug, (tile_size, tile_size))
            else:
                iou_debug_panel = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                cv2.putText(iou_debug_panel, "No IOU Debug", (130, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 128, 128), 2)
        else:
            is_dust = False
            is_bomb = False
            bomb_code = ''
            dust_detail = ''
            dust_iou = 0.0

        # --- 決定 Metric Name ---
        metric_name = "COV" if str(dust_metric).lower() == "coverage" else "IOU"
        if dust_detail and "IOU:" in dust_detail:
            metric_name = "IOU"
        elif dust_detail and "COV:" in dust_detail:
            metric_name = "COV"

        # --- Panel 6+: Zoom (逐 feature/區域放大，最多 3 張) ---
        # 優先用 TWO_STAGE features (與 Original 上的 D/R 圈一一對應)；
        # 沒跑 two_stage 時才退回 PER_REGION region_details。
        zoom_results = []
        roi_overlap_debug = False
        bomb_diagnostics = getattr(tile_info, 'bomb_region_diagnostics', None) if tile_info else None
        ts_features = getattr(tile_info, 'dust_two_stage_features', None) if tile_info else None
        roi_core = None
        dust_scope = roi.get('dust_scope')
        shared_core_decision = dust_scope in ('roi', 'roi_top_percent')
        roi_top_percent = float(roi.get('dust_top_percent', roi.get('display_top_percent', dust_heatmap_top_percent)))
        if has_omit and roi.get('enabled') and roi_mask is not None and not bomb_diagnostics:
            decision_binary = getattr(tile_info, 'dust_heatmap_binary', None)
            display_map = getattr(tile_info, 'aoi_roi_full_map', None)
            if display_map is None:
                display_map = anomaly_map
            if decision_binary is not None and display_map is not None:
                if shared_core_decision:
                    # Render the stored formal core verbatim; do not take Top% twice.
                    roi_core = decision_binary.copy()
                else:
                    roi_core = build_aoi_roi_core_mask(display_map, decision_binary, roi_mask, roi_top_percent)
                display_dust = dust_mask
                if "TWO_STAGE" in dust_detail:
                    precise_dust = getattr(tile_info, 'dust_two_stage_dust_mask', None)
                    if precise_dust is not None:
                        display_dust = precise_dust
                if "TWO_STAGE" in dust_detail and dust_scope == 'roi' and dust_iou_debug is not None:
                    # This panel was drawn with the same scoped and exclusion-weighted
                    # heatmap used to find the features, before score thresholding.
                    roi_debug = iou_debug_panel
                elif "TWO_STAGE" in dust_detail and display_dust is not None:
                    roi_debug = build_two_stage_debug_image(
                        tile_image, anomaly_map, display_dust, ts_features or [], is_dust,
                        top_percent=roi_top_percent, display_anomaly_map=display_map,
                        heatmap_binary=roi_core, evaluation_mask=roi_mask,
                        **({"valid_mask": tile_valid_mask} if tile_valid_mask is not None else {}),
                    )
                else:
                    roi_debug = build_aoi_roi_debug_panel(
                        tile_image, display_map, roi_core, display_dust, roi_mask,
                        tile_size, top_percent=roi_top_percent, original_image=original_src,
                        is_dust=is_dust, region_details=getattr(tile_info, 'dust_region_details', None),
                        decision_binary=decision_binary, iou=dust_iou,
                        metric_name=metric_name, iou_threshold=iou_threshold,
                        **({"valid_mask": tile_valid_mask} if tile_valid_mask is not None else {}),
                    )
                if roi_debug is not None:
                    iou_debug_panel = roi_debug
                    roi_overlap_debug = True
        if has_omit and bomb_diagnostics:
            iou_debug_panel = build_bomb_region_debug_panel(bomb_diagnostics, tile_size, original_src)
            zoom_results = build_region_zoom_panels(
                bomb_diagnostics['heatmap_binary'], dust_mask, bomb_diagnostics['regions'],
                tile_size=tile_size,
                metric_name=metric_name,
                iou_threshold=iou_threshold,
                high_cov_threshold=dust_high_cov_threshold,
                bomb_excluded_mask=bomb_diagnostics['excluded_mask'],
                bomb_ignored_mask=bomb_diagnostics.get('ignored_mask'),
                bomb_priority_applied=bomb_diagnostics.get('priority_applied', False),
                tile_image=original_src,
            )
        elif has_omit and ts_features:
            heatmap_binary = getattr(tile_info, 'dust_heatmap_binary', None)
            ts_dust_mask = getattr(tile_info, 'dust_two_stage_dust_mask', None)
            if ts_dust_mask is None:
                ts_dust_mask = dust_mask
            ts_is_dust = getattr(tile_info, 'is_suspected_dust_or_scratch', False)
            final_label = "DUST_OK" if ts_is_dust else "REAL_NG"
            tile_h_orig = getattr(tile_info, 'height', tile_size)
            tile_w_orig = getattr(tile_info, 'width', tile_size)
            zoom_results = build_feature_zoom_panels(
                roi_core if roi_core is not None else heatmap_binary, ts_dust_mask, ts_features,
                tile_w_orig=tile_w_orig, tile_h_orig=tile_h_orig,
                tile_size=tile_size,
                final_label=final_label,
                roi_mask=roi_mask if roi.get('enabled') else None,
            )
        elif has_omit and tile_info is not None and getattr(tile_info, 'dust_region_details', None):
            region_details = getattr(tile_info, 'dust_region_details', None)
            heatmap_binary = getattr(tile_info, 'dust_heatmap_binary', None)
            zoom_results = build_region_zoom_panels(
                heatmap_binary, dust_mask, region_details,
                tile_size=tile_size,
                metric_name=metric_name,
                iou_threshold=iou_threshold,
                high_cov_threshold=dust_high_cov_threshold,
                tile_image=original_src,
                display_heatmap_binary=roi_core if roi_overlap_debug else None,
                display_top_percent=roi_top_percent if roi_overlap_debug else None,
                roi_mask=roi_mask if roi.get('enabled') else None,
                shared_core_decision=shared_core_decision,
            )

        # --- 底部獨立標籤列（不蓋到面板內容）---
        if has_omit:
            is_two_stage = "TWO_STAGE" in dust_detail
            if bomb_diagnostics:
                debug_label = ("Final: M=BOMB Gray=Ignored G=DUST"
                               if bomb_diagnostics.get('priority_applied')
                               else "Final: M=BOMB R=NG G=DUST")
            elif roi_overlap_debug:
                kind = "TwoStage" if is_two_stage else metric_name
                debug_label = f"{kind} Debug | ROI Top {roi_top_percent:g}%"
            elif is_two_stage:
                debug_label = "TwoStage Debug (G=Dust R=Real B=DustMask)"
            else:
                debug_label = f"{metric_name} Debug (G=Dust R=RealNG B=DustOnly)"
            cov_scope = "ROI Core" if dust_scope == 'roi_top_percent' else "Overall"
            labels = ["Original", "Preprocessed", "Heatmap", "OMIT Crop", f"Dust Mask ({cov_scope}{metric_name}:{dust_iou:.3f})", debug_label]
            panels = [orig, preprocessed, heatmap_panel, omit_panel, dust_panel, iou_debug_panel]
            for zoom_img, zoom_label in zoom_results:
                panels.append(zoom_img)
                labels.append(zoom_label)
        else:
            labels = ["Original", "Preprocessed", "Heatmap"]
            panels = [orig, preprocessed, heatmap_panel]

        # First five panels share full tile coordinates; debug/zoom panels do not.
        panels[:5 if has_omit else 3] = [_draw_roi(p) for p in panels[:5 if has_omit else 3]]
        # --- 橫向拼接 ---
        composite = np.hstack(panels)
        comp_h, comp_w = composite.shape[:2]

        # --- 標籤列（獨立一行）---
        label_h = 40
        label_bar = np.zeros((label_h, comp_w, 3), dtype=np.uint8)
        for i, lbl in enumerate(labels):
            lx = i * tile_size + 10
            text_width = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
            label_scale = 0.7 * min(1.0, (tile_size - 20) / max(1, text_width))
            cv2.putText(label_bar, lbl, (lx, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, label_scale, (200, 200, 200), 2)

        # --- 頂部 Header ---
        header_h = 60
        header = np.zeros((header_h, comp_w, 3), dtype=np.uint8)

        dust_region_cov = getattr(tile_info, 'dust_region_max_cov', 0.0) if tile_info else 0.0

        is_below_threshold = score < score_threshold
        is_aoi_track_only = bool(getattr(tile_info, 'is_aoi_coord_below_threshold', False)) if tile_info else False
        crop_cov = ((getattr(tile_info, 'decision_context', None) or {}).get('aoi_crop_coverage') or {}) if tile_info else {}
        is_insufficient_coverage = bool(
            getattr(tile_info, 'insufficient_coverage', False) or crop_cov.get('insufficient_coverage')
        ) if tile_info else False
        edge_evidence = edge_ng_evidence({
            "is_anomaly": (not is_below_threshold and not is_aoi_track_only) or is_insufficient_coverage,
            "is_dust": is_dust,
            "is_bomb": is_bomb,
            "scratch_filtered": getattr(tile_info, 'scratch_filtered', False),
            "is_exclude_zone": getattr(tile_info, 'is_in_exclude_zone', False),
            "edge_light_leak_result": getattr(tile_info, 'edge_light_leak_result', None),
            "dust_detail_text": dust_detail,
        })

        if is_bomb:
            verdict = f"BOMB: {bomb_code} (Filtered as OK)"
            if bomb_diagnostics and bomb_diagnostics.get('priority_applied'):
                verdict = "BOMB: AOI priority (Filtered as OK)"
            verdict_color = (255, 0, 255)  # 洋紅色
        elif is_dust:
            review = (getattr(tile_info, 'decision_context', None) or {}).get('aoi_dust_residual') or {}
            if review.get('status') == 'clear' and review.get('method') == 'grid_original_roi':
                verdict = "DUST (Filtered as OK) | GRID: Top 0.4% in dust + original clear"
            elif review.get('status') == 'clear':
                verdict = "DUST (Filtered as OK) | ROI_RESIDUAL 2/2 clear"
            elif "TWO_STAGE" in str(dust_detail):
                verdict = "DUST (Filtered as OK) | TWO_STAGE -> DUST"
            elif any(r.get('feature_reviewed')
                     for r in (getattr(tile_info, 'dust_region_details', None) or [])):
                reviewed = [r for r in tile_info.dust_region_details if r.get('feature_reviewed')]
                matched = sum(int(r.get('feature_review_matched', 0)) for r in reviewed)
                unmatched = sum(int(r.get('feature_review_unmatched', 0)) for r in reviewed)
                verdict = f"DUST (Filtered as OK) | FEATURE_MATCH Dust:{matched} Real:{unmatched}"
            elif getattr(tile_info, 'dust_region_details', None):
                verdict = f"DUST (Filtered as OK) | Region{metric_name}:{dust_region_cov:.3f}>={iou_threshold:.3f}"
            elif dust_detail:
                compact_detail = str(dust_detail).replace('\u2192', '->').replace('\u2190', '<-')
                verdict = f"DUST (Filtered as OK) | {compact_detail[:70]}"
            else:
                verdict = "DUST (Filtered as OK)"
            verdict_color = (0, 200, 255)
        elif is_insufficient_coverage:
            verdict = "NG (Insufficient Coverage - Review)"
            verdict_color = (0, 0, 255)
        elif is_below_threshold:
            verdict = f"AI OK | Score < THR ({score_threshold:.4f})"
            verdict_color = (0, 255, 255)
        elif edge_evidence:
            verdict = f"NG (Edge: {edge_evidence['anomaly_type']} {edge_evidence['side'].upper()})"
            verdict_color = (0, 0, 255)
        else:
            verdict = "NG (Detected)"
            verdict_color = (0, 0, 255)

        scratch_score_val = float(getattr(tile_info, 'scratch_score', 0.0) or 0.0) if tile_info else 0.0
        scratch_filtered_val = bool(getattr(tile_info, 'scratch_filtered', False)) if tile_info else False

        if scratch_filtered_val and not is_bomb and not is_dust:
            match = (getattr(tile_info, 'decision_context', None) or {}).get('scratch_same_position')
            if match:
                verdict = f"[SCR] Same AOI OK ({match['source_image']}, {match['distance_product_px']:.2f} product px)"
            else:
                verdict = f"[SCR] Scratch Filter OK (score={scratch_score_val:.3f})"
            verdict_color = (180, 220, 100)  # 青綠色

        header_text = f"Score: {score:.4f} | {verdict}"
        cv2.putText(header, header_text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, verdict_color, 2)

        if edge_evidence:
            detail_line = (
                f"DUST -> EDGE_LIGHT_LEAK_RESCUE -> NG | "
                f"delta={edge_evidence['max_delta']} "
                f"length={edge_evidence['continuous_length']} "
                f"dust={edge_evidence['dust_overlap']}"
            )
        elif bomb_diagnostics:
            detail_line = _bomb_region_summary(bomb_diagnostics['regions'])
        elif dust_detail:
            detail_line = str(dust_detail)[:120].replace('\u2192', '->').replace('\u2190', '<-')
            for metric_token in ("COV", "IOU"):
                detail_line = detail_line.replace(f'>={metric_token}_THR', f'>={iou_threshold:.3f}')
                detail_line = detail_line.replace(f'<{metric_token}_THR', f'<{iou_threshold:.3f}')
            if is_aoi_track_only or is_below_threshold:
                detail_line = f"TRACK_ONLY Score<THR; dust diagnostic: {detail_line}"[:120]
        else:
            detail_line = f"Tile#{tile_id} | {image_name}"
        if scratch_score_val >= 0.001 and not scratch_filtered_val:
            detail_line = f"{detail_line} | SCR:{scratch_score_val:.3f}"
        cv2.putText(header, detail_line, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        final = _roi_banner(np.vstack([header, composite, label_bar]))

        filename = f"heatmap_{image_name}_tile{tile_id}.{self.save_format}"
        return self._write_image(save_dir / filename, final)

    def save_edge_defect_image(
        self,
        save_dir: Path,
        image_name: str,
        edge_index: int,
        edge_defect: Any,
        full_image: np.ndarray,
        omit_image: np.ndarray = None,
        edge_config: Any = None,
        dust_check_fn: Any = None,
        dust_iou_fn: Any = None,
        dust_iou_threshold: float = 0.3,
        dust_heatmap_top_percent: float = 5.0,
        dust_metric: str = "coverage",
        check_dust_per_region_fn: Any = None,
        generate_dust_debug_fn: Any = None,
    ) -> str:
        """
        儲存 CV 邊緣缺陷比較圖 (Original ROI | Defect Highlight | OMIT ROI | Defect vs OMIT Overlay)

        Panel 1: 原始 ROI
        Panel 2: 原圖 + 缺陷 BBox 標註 (不使用熱力圖疊加)
        Panel 3: OMIT 圖同座標 ROI 裁切 (無圖像處理)
        Panel 4: 缺陷 mask 與 OMIT 異物 mask 疊加比對 (IOU/COV 位置交叉驗證)

        Args:
            save_dir: 儲存目錄
            image_name: 圖片名稱
            edge_index: 缺陷序號
            edge_defect: EdgeDefect 物件
            full_image: 原始完整圖片
            omit_image: OMIT 完整圖片 (與原圖尺寸一致)
            edge_config: EdgeInspectionConfig (用於取得 blur/median 參數)
            dust_check_fn: check_dust_or_scratch_feature 函數引用
            dust_iou_fn: compute_dust_heatmap_iou 函數引用
            dust_iou_threshold: IOU/COV 閾值
            dust_heatmap_top_percent: 灰塵熱區取前百分比
            dust_metric: "coverage" 或 "iou"

        Returns:
            儲存的檔案路徑
        """
        # Phase 5: inspector_mode='patchcore' → PC renderer
        # Phase 6: inspector_mode='fusion' + source_inspector='patchcore' → PC renderer
        inspector_mode = getattr(edge_defect, 'inspector_mode', 'cv')
        source_inspector = getattr(edge_defect, 'source_inspector', '')
        if inspector_mode == 'patchcore' or (
            inspector_mode == 'fusion' and source_inspector == 'patchcore'
        ):
            return self._save_patchcore_edge_image(
                save_dir, image_name, edge_index, edge_defect,
                full_image, omit_image,
                dust_check_fn=dust_check_fn,
                edge_config=edge_config,
                check_dust_per_region_fn=check_dust_per_region_fn,
                generate_dust_debug_fn=generate_dust_debug_fn,
                dust_heatmap_top_percent=dust_heatmap_top_percent,
                dust_iou_threshold=dust_iou_threshold,
                dust_metric=dust_metric,
            )
        # Phase 7.2-B: fusion 的 CV defect 走新 3 板 renderer
        if inspector_mode == 'fusion' and source_inspector == 'cv':
            return self._save_cv_fusion_edge_image(
                save_dir, image_name, edge_index, edge_defect,
                full_image, omit_image,
                edge_config=edge_config,
                dust_check_fn=dust_check_fn,
                dust_iou_threshold=dust_iou_threshold,
                dust_metric=dust_metric,
                panel_polygon=getattr(edge_defect, 'panel_polygon', None),
            )
        # 四邊 CV / 非 fusion CV 繼續走舊主分支（保留現有 4 板邏輯）

        bx, by, bw, bh = edge_defect.bbox
        max_diff = edge_defect.max_diff
        area = edge_defect.area
        side = edge_defect.side
        is_dust = getattr(edge_defect, 'is_suspected_dust_or_scratch', False)
        is_bomb = getattr(edge_defect, 'is_bomb', False)
        is_cv_ok = getattr(edge_defect, 'is_cv_ok', False)
        bomb_code = getattr(edge_defect, 'bomb_defect_code', '')
        img_h, img_w = full_image.shape[:2]

        # 計算 ROI 區域 (擴大一些以提供上下文)
        padding = 100
        roi_x1 = max(0, bx - padding)
        roi_y1 = max(0, by - padding)
        roi_x2 = min(img_w, bx + bw + padding)
        roi_y2 = min(img_h, by + bh + padding)

        roi_raw = full_image[roi_y1:roi_y2, roi_x1:roi_x2].copy()

        # 灰階用於計算 diff mask
        if len(roi_raw.shape) == 3:
            roi_gray = cv2.cvtColor(roi_raw, cv2.COLOR_BGR2GRAY)
        elif len(roi_raw.shape) == 2:
            roi_gray = roi_raw
        else:
            roi_gray = roi_raw.reshape(roi_raw.shape[0], roi_raw.shape[1])

        # ROI 轉 BGR 用於顯示
        roi = roi_raw.copy()
        if len(roi.shape) == 2:
            roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        elif len(roi.shape) == 3 and roi.shape[2] == 1:
            roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)

        # Defect BBox 相對 ROI 的座標
        rel_x = bx - roi_x1
        rel_y = by - roi_y1

        # ── 產生 defect binary mask (供 Panel 2 像素標記和 Panel 4 IOU/COV 計算) ──
        # 優先使用 inspect_roi 產生的真實過濾後 mask，避免 heatmap 路徑與判定路徑分歧
        cv_mask = getattr(edge_defect, 'cv_filtered_mask', None)
        cv_mask_offset = getattr(edge_defect, 'cv_mask_offset', None)
        defect_mask = None
        if cv_mask is not None and cv_mask_offset is not None:
            mo_x, mo_y = cv_mask_offset
            mh, mw = cv_mask.shape[:2]
            # 貼到 panel (padding 後 roi) 的對位 offset
            paste_x = mo_x - roi_x1
            paste_y = mo_y - roi_y1
            if (0 <= paste_x < roi_gray.shape[1] and 0 <= paste_y < roi_gray.shape[0]
                    and paste_x + mw <= roi_gray.shape[1] and paste_y + mh <= roi_gray.shape[0]):
                defect_mask = np.zeros(roi_gray.shape[:2], dtype=np.uint8)
                defect_mask[paste_y:paste_y + mh, paste_x:paste_x + mw] = cv_mask

        if defect_mask is None:
            # Fallback：舊紀錄 / 四邊檢測 / cv_mask 缺失時重算 (保持向下相容)
            k = 3
            mk = 65
            if edge_config is not None:
                k = getattr(edge_config, 'blur_kernel', 3)
                mk = getattr(edge_config, 'median_kernel', 65)
            blurred = cv2.GaussianBlur(roi_gray, (k, k), 0)
            mk = clamp_median_kernel(mk, min(roi_gray.shape[:2]) - 1)

            if side == "aoi_edge":
                _, diff = compute_fg_aware_diff(blurred, roi_gray, mk)
            else:
                bg = cv2.medianBlur(blurred, mk)
                diff = cv2.absdiff(blurred, bg)

            edge_threshold = edge_config.get_threshold_for_side(side) if edge_config is not None else 5
            _, defect_mask = cv2.threshold(diff, edge_threshold, 255, cv2.THRESH_BINARY)

            # 只保留缺陷 BBox 範圍內的像素（避免整個 ROI 的紋理雜訊被納入 IOU/COV 計算）
            bbox_only_mask = np.zeros_like(defect_mask)
            bbox_only_mask[rel_y:rel_y + bh, rel_x:rel_x + bw] = 255
            defect_mask = cv2.bitwise_and(defect_mask, bbox_only_mask)

        # ── Panel 1: 原始 ROI ──
        panel_orig = roi.copy()

        # ── Panel 2: Defect Highlight (缺陷像素紅色標記，取代方形框) ──
        # vis_mask = defect_mask 做 3×3 dilate，只用於視覺塗色 (讓 1-3 px 寬薄線
        # resize 到 panel_h=400 後不被 INTER_LINEAR 淡化成看不見)。
        # defect_mask 本身保持原狀，後續 COV/IOU 計算仍用精確面積。
        vis_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        vis_mask = cv2.dilate(defect_mask, vis_kernel, iterations=1)
        panel_highlight = roi.copy()
        if is_bomb:
            highlight_color = (255, 0, 255)   # 洋紅
        elif is_dust:
            highlight_color = (0, 200, 255)   # 橘色
        else:
            highlight_color = (0, 0, 255)     # 紅色
        _blend_color_on_mask(panel_highlight, vis_mask, highlight_color)

        # 統一面板大小
        panel_h = 400
        scale = panel_h / max(panel_orig.shape[0], 1)
        panel_w = int(panel_orig.shape[1] * scale)
        panel_w = max(panel_w, 200)
        panel_orig = cv2.resize(panel_orig, (panel_w, panel_h))
        panel_highlight = cv2.resize(panel_highlight, (panel_w, panel_h))

        # Phase 6: fusion 模式下 CV 來源 → 左上角 [CV] 角標
        if inspector_mode == 'fusion' and source_inspector == 'cv':
            cv2.rectangle(panel_highlight, (5, 5), (60, 28), (0, 0, 0), -1)
            cv2.putText(panel_highlight, "[CV]", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

        # 取得判定參數 + 推算 CV OK 原因（corner 標記與下方 header verdict 共用，確保同步）
        threshold_used = getattr(edge_defect, 'threshold_used', 0)
        min_area_used = getattr(edge_defect, 'min_area_used', 0)
        min_max_diff_used = getattr(edge_defect, 'min_max_diff_used', 0)
        cv_ok_reason = ""
        if is_cv_ok:
            # 推算 OK 原因：由淺入深依序排除
            #   1. diff 未達 threshold → Diff<Thr
            #   2. area 未達 min_area → Area<Min
            #   3. diff 達 threshold 但 < min_max_diff (低對比紋理雜訊) → Diff<MinMaxDiff
            #   4. 以上皆不成立 → 必是 solidity/morph_open 過濾 → Shape filtered
            if threshold_used > 0 and max_diff < threshold_used:
                cv_ok_reason = "Diff<Thr"
            elif min_area_used > 0 and area < min_area_used:
                cv_ok_reason = "Area<Min"
            elif min_max_diff_used > 0 and max_diff < min_max_diff_used:
                cv_ok_reason = f"Diff<MinMaxDiff({min_max_diff_used})"
            elif threshold_used > 0 or min_area_used > 0 or min_max_diff_used > 0:
                cv_ok_reason = "Shape filtered"

        # CV OK 時在 Defect Highlight 角落加標：表明紅色像素是被過濾的候選，非真缺陷
        if is_cv_ok:
            corner_text = f"[!] {cv_ok_reason}" if cv_ok_reason else "[!] CV OK"
            corner_font = cv2.FONT_HERSHEY_SIMPLEX
            corner_scale = 0.5
            corner_thickness = 1
            (tw, th), _ = cv2.getTextSize(corner_text, corner_font, corner_scale, corner_thickness)
            pad = 5
            bx1 = panel_w - tw - 2 * pad - 6
            by1 = 6
            bx2 = panel_w - 6
            by2 = by1 + th + 2 * pad
            overlay = panel_highlight.copy()
            cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.65, panel_highlight, 0.35, 0, panel_highlight)
            cv2.rectangle(panel_highlight, (bx1, by1), (bx2, by2), (0, 165, 255), 1)
            cv2.putText(panel_highlight, corner_text,
                        (bx1 + pad, by1 + pad + th),
                        corner_font, corner_scale, (0, 165, 255), corner_thickness)

        panels = [panel_orig, panel_highlight]
        labels = ["Original ROI", "Defect Highlight"]

        # ── Panel 3 & 4: OMIT ROI + Defect vs OMIT Overlay ──
        metric_name = "COV" if dust_metric == "coverage" else "IOU"
        surface_iou = 0.0
        is_surface = False

        if omit_image is not None:
            oh, ow = omit_image.shape[:2]

            # Panel 3: OMIT 同座標 ROI 裁切 (無圖像處理)
            omit_roi_x1 = max(0, min(roi_x1, ow))
            omit_roi_y1 = max(0, min(roi_y1, oh))
            omit_roi_x2 = max(0, min(roi_x2, ow))
            omit_roi_y2 = max(0, min(roi_y2, oh))

            omit_roi_raw = omit_image[omit_roi_y1:omit_roi_y2, omit_roi_x1:omit_roi_x2].copy()

            # 轉 BGR 用於顯示
            omit_roi = omit_roi_raw.copy()
            if len(omit_roi.shape) == 2:
                omit_roi = cv2.cvtColor(omit_roi, cv2.COLOR_GRAY2BGR)
            elif len(omit_roi.shape) == 3 and omit_roi.shape[2] == 1:
                omit_roi = cv2.cvtColor(omit_roi, cv2.COLOR_GRAY2BGR)

            omit_panel = cv2.resize(omit_roi, (panel_w, panel_h))

            # Panel 4: Defect vs OMIT Overlay (IOU/COV 位置交叉驗證)
            # Step 1: 在 OMIT ROI 上偵測異物 (灰塵/刮痕)
            dust_mask_omit = None
            if dust_check_fn is not None:
                try:
                    is_dust_detected, dust_mask_omit, bright_ratio, detail_text = dust_check_fn(omit_roi_raw)
                except Exception as e:
                    print(f"⚠️ Edge OMIT dust check failed: {e}")
                    is_dust_detected = False

            # Panel 3: 在 OMIT 上標記偵測到的異物（黃色半透明覆蓋）
            if dust_mask_omit is not None and is_dust_detected:
                dm_for_omit = dust_mask_omit
                if len(dm_for_omit.shape) == 3:
                    dm_for_omit = cv2.cvtColor(dm_for_omit, cv2.COLOR_BGR2GRAY)
                dm_vis_omit = cv2.resize(dm_for_omit, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
                _blend_color_on_mask(omit_panel, dm_vis_omit, (0, 255, 255))

            # Step 2: 計算 defect_mask 與 dust_mask 的 IOU/COV
            if dust_mask_omit is not None and is_dust_detected:
                # 將 defect_mask resize 到與 dust_mask_omit 相同尺寸
                if defect_mask.shape != dust_mask_omit.shape[:2]:
                    defect_mask_resized = cv2.resize(defect_mask,
                                                      (dust_mask_omit.shape[1] if len(dust_mask_omit.shape) > 1 else dust_mask_omit.shape[0],
                                                       dust_mask_omit.shape[0]),
                                                      interpolation=cv2.INTER_NEAREST)
                else:
                    defect_mask_resized = defect_mask

                # 確保 dust_mask 為單通道
                dust_mask_single = dust_mask_omit
                if len(dust_mask_single.shape) == 3:
                    dust_mask_single = cv2.cvtColor(dust_mask_single, cv2.COLOR_BGR2GRAY)

                defect_bool = defect_mask_resized > 0
                dust_bool = dust_mask_single > 0

                intersection = np.count_nonzero(defect_bool & dust_bool)

                if dust_metric == "coverage":
                    defect_area_px = np.count_nonzero(defect_bool)
                    surface_iou = float(intersection / defect_area_px) if defect_area_px > 0 else 0.0
                else:
                    union = np.count_nonzero(defect_bool | dust_bool)
                    surface_iou = float(intersection / union) if union > 0 else 0.0

                is_surface = surface_iou >= dust_iou_threshold

            # 產生 Panel 4 可視化圖 (R=僅缺陷, G=重疊, B=僅異物)
            overlay_panel = omit_panel.copy()
            if dust_mask_omit is not None and is_dust_detected:
                # resize masks to panel size (用 vis_mask 保薄線可見度)
                defect_vis = cv2.resize(vis_mask, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
                dust_vis_mask = dust_mask_single if dust_mask_single is not None else dust_mask_omit
                if len(dust_vis_mask.shape) == 3:
                    dust_vis_mask = cv2.cvtColor(dust_vis_mask, cv2.COLOR_BGR2GRAY)
                dust_vis = cv2.resize(dust_vis_mask, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)

                # 只顯示 BBox 周圍區域的 mask (加 margin 以顯示附近異物)
                margin = 30
                vis_rel_x = int(rel_x * scale)
                vis_rel_y = int(rel_y * scale)
                vis_bw = int(bw * scale)
                vis_bh = int(bh * scale)
                vis_x1 = max(0, vis_rel_x - margin)
                vis_y1 = max(0, vis_rel_y - margin)
                vis_x2 = min(panel_w, vis_rel_x + vis_bw + margin)
                vis_y2 = min(panel_h, vis_rel_y + vis_bh + margin)

                # 在 bbox 區域外清除 mask（避免散佈的雜點）
                bbox_vis_mask = np.zeros((panel_h, panel_w), dtype=np.uint8)
                bbox_vis_mask[vis_y1:vis_y2, vis_x1:vis_x2] = 255
                defect_vis = cv2.bitwise_and(defect_vis, bbox_vis_mask)
                dust_vis = cv2.bitwise_and(dust_vis, bbox_vis_mask)

                defect_b = defect_vis > 0
                dust_b = dust_vis > 0
                overlap_b = defect_b & dust_b
                only_defect = defect_b & ~dust_b
                only_dust = dust_b & ~defect_b

                color_layer = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
                color_layer[overlap_b] = (0, 255, 0)    # 綠色 = 重疊
                color_layer[only_defect] = (0, 0, 255)   # 紅色 = 僅缺陷
                color_layer[only_dust] = (255, 0, 0)     # 藍色 = 僅異物

                # 畫 BBox 外框以利辨識
                cv2.rectangle(overlay_panel,
                              (vis_rel_x, vis_rel_y),
                              (vis_rel_x + vis_bw, vis_rel_y + vis_bh),
                              (255, 255, 0), 1)

                overlay_panel = cv2.addWeighted(overlay_panel, 0.5, color_layer, 0.5, 0)
            else:
                cv2.putText(overlay_panel, "No OMIT Dust Data", (10, panel_h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)

            panels.extend([omit_panel, overlay_panel])
            labels.extend(["OMIT ROI", f"Overlay ({metric_name}:{surface_iou:.3f})"])

            # 只把重疊值當作顯示資訊；header verdict 必須跟 inference 已寫入的
            # edge_defect.is_suspected_dust_or_scratch 一致，避免產圖重算改寫判定原因。

        # 橫向拼接 (加入明顯深灰間隔，避免相連處被誤認為缺陷線)
        gap_w = 10
        gap = np.full((panel_h, gap_w, 3), 80, dtype=np.uint8)
        
        spaced_panels = []
        for i, p in enumerate(panels):
            spaced_panels.append(p)
            if i < len(panels) - 1:
                spaced_panels.append(gap)

        composite = np.hstack(spaced_panels)
        comp_h, comp_w = composite.shape[:2]

        # Header
        header_h = 50
        header = np.zeros((header_h, comp_w, 3), dtype=np.uint8)

        # threshold_used / min_area_used / min_max_diff_used / cv_ok_reason 已於 Panel 2 前計算
        if is_cv_ok:
            verdict = f"CV OK ({cv_ok_reason})" if cv_ok_reason else "CV OK"
            verdict_color = (0, 255, 0)
        elif is_bomb:
            verdict = f"BOMB: {bomb_code} (Filtered as OK)"
            verdict_color = (255, 0, 255)
        elif is_dust:
            if surface_iou >= dust_iou_threshold:
                verdict = f"SURFACE ({metric_name}:{surface_iou:.3f}>=Thr:{dust_iou_threshold:.3f}) (Filtered as OK)"
            else:
                verdict = "SURFACE (Filtered as OK)"
            verdict_color = (0, 200, 255)
        else:
            # 非灰塵 NG：若有 COV/IOU 數值也顯示與閾值的比較
            if surface_iou > 0 or (omit_image is not None and dust_check_fn is not None):
                iou_cmp = ">=" if surface_iou >= dust_iou_threshold else "<"
                if surface_iou >= dust_iou_threshold:
                    verdict = f"NG (DustFlag=False; {metric_name}:{surface_iou:.3f}{iou_cmp}Thr:{dust_iou_threshold:.3f})"
                else:
                    verdict = f"NG ({metric_name}:{surface_iou:.3f}{iou_cmp}Thr:{dust_iou_threshold:.3f})"
            else:
                verdict = "NG"
            verdict_color = (0, 0, 255)

        # 組合 header: 實際數值 + 閾值判定符號 + 結果
        threshold_info = ""
        if threshold_used > 0 or min_area_used > 0:
            diff_cmp = ">=" if max_diff >= threshold_used else "<"
            area_cmp = ">=" if area >= min_area_used else "<"
            threshold_info = f" | Diff:{max_diff:.0f}{diff_cmp}Thr:{threshold_used} Area:{area}{area_cmp}MinArea:{min_area_used}"
        else:
            threshold_info = f" | Diff:{max_diff:.0f} Area:{area}px"
        header_text = f"CV Edge [v4]: {side}{threshold_info} | {verdict}"

        # 分段繪製: 數值部分白色，verdict 部分跟隨判定顏色
        verdict_start = header_text.rfind("| " + verdict)
        info_part = header_text[:verdict_start + 2] if verdict_start > 0 else ""
        if info_part:
            self._draw_split_color_header(header, info_part, verdict, verdict_color, y=30, font_scale=0.7)
        else:
            cv2.putText(header, header_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, verdict_color, 2)

        # Label bar
        label_h = 40
        label_bar = np.zeros((label_h, comp_w, 3), dtype=np.uint8)
        for i, lbl in enumerate(labels):
            lx = i * (panel_w + gap_w) + 10
            cv2.putText(label_bar, lbl, (lx, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        final = np.vstack([header, composite, label_bar])

        filename = f"edge_{image_name}_{side}_{edge_index}.{self.save_format}"
        return self._write_image(save_dir / filename, final)

    def _save_cv_fusion_edge_image(
        self,
        save_dir: Path,
        image_name: str,
        edge_index: int,
        edge_defect: Any,
        full_image: np.ndarray,
        omit_image: np.ndarray = None,
        edge_config: Any = None,
        dust_check_fn: Any = None,
        dust_iou_threshold: float = 0.3,
        dust_metric: str = "coverage",
        panel_polygon: Optional[np.ndarray] = None,
        return_array: bool = False,
    ) -> str:
        """Phase 7.2-B: Fusion 模式 CV defect 3 板組合圖
        (Panel 1: Detection / Panel 2: OMIT+Dust / Panel 3: Overlap)"""
        bx, by, bw, bh = edge_defect.bbox
        side = edge_defect.side
        max_diff = int(getattr(edge_defect, 'max_diff', 0))
        area = int(edge_defect.area)
        is_dust = bool(getattr(edge_defect, 'is_suspected_dust_or_scratch', False))
        is_bomb = bool(getattr(edge_defect, 'is_bomb', False))
        is_cv_ok = bool(getattr(edge_defect, 'is_cv_ok', False))
        img_h, img_w = full_image.shape[:2]

        padding = 100
        rx1 = max(0, bx - padding); ry1 = max(0, by - padding)
        rx2 = min(img_w, bx + bw + padding); ry2 = min(img_h, by + bh + padding)
        roi_raw = full_image[ry1:ry2, rx1:rx2].copy()
        roi_bgr = ensure_bgr(roi_raw)

        # --- Panel 1: Detection ---
        panel1 = roi_bgr.copy()

        # 1-a: 僅畫兩條細邊界線，不填充 band 區域（避免遮蓋缺陷）
        # 外線 = polygon 實際邊（面板邊緣）
        # 內線 = 往內縮 band_px 的 CV/PC 分界（虛線）
        band_px = 40
        if edge_config is not None:
            band_px = int(getattr(edge_config, 'aoi_edge_boundary_band_px', 40))
        if panel_polygon is not None and len(panel_polygon) >= 3:
            poly_local = panel_polygon.astype(np.float32).copy()
            poly_local[:, 0] -= rx1; poly_local[:, 1] -= ry1
            # 外線：polygon 邊（實線）
            cv2.polylines(panel1, [poly_local.astype(np.int32)], isClosed=True,
                          color=(255, 100, 0), thickness=1, lineType=cv2.LINE_AA)
            # 內線：fg_inner 的輪廓虛線（沿路徑 6on/4off），不填充整個 band
            fg_mask_vis = np.zeros(panel1.shape[:2], dtype=np.uint8)
            cv2.fillPoly(fg_mask_vis, [poly_local.astype(np.int32)], 255)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * band_px + 1, 2 * band_px + 1))
            fg_inner = cv2.erode(fg_mask_vis, kernel)
            if fg_inner.any():
                _draw_dashed_contour(panel1, fg_inner, (255, 100, 0))
            else:
                # panel 在 ROI 內覆蓋 < 2×band_px → 以 polygon 本身輪廓代替內線
                _draw_dashed_contour(panel1, fg_mask_vis, (255, 100, 0))

        # 1-b: 紅色 defect 像素 (cv_filtered_mask)
        cv_mask = getattr(edge_defect, 'cv_filtered_mask', None)
        cv_mask_offset = getattr(edge_defect, 'cv_mask_offset', None)
        defect_mask = None  # 供 Panel 3 複用
        if cv_mask is not None and cv_mask_offset is not None:
            mo_x, mo_y = cv_mask_offset
            mh, mw = cv_mask.shape[:2]
            # clipping paste：支援 cv_mask_offset 在顯示 ROI 左/上方（fusion 路徑常見）
            src_x = max(0, rx1 - mo_x); src_y = max(0, ry1 - mo_y)
            dst_x = max(0, mo_x - rx1); dst_y = max(0, mo_y - ry1)
            copy_w = min(mw - src_x, panel1.shape[1] - dst_x)
            copy_h = min(mh - src_y, panel1.shape[0] - dst_y)
            if copy_w > 0 and copy_h > 0:
                defect_mask = np.zeros(panel1.shape[:2], dtype=np.uint8)
                defect_mask[dst_y:dst_y + copy_h, dst_x:dst_x + copy_w] = \
                    cv_mask[src_y:src_y + copy_h, src_x:src_x + copy_w]
                vis_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                vis_mask = cv2.dilate(defect_mask, vis_kernel, iterations=1)
                if is_bomb:
                    highlight = (255, 0, 255)
                elif is_dust:
                    highlight = (0, 200, 255)
                else:
                    highlight = (0, 0, 255)
                _blend_color_on_mask(panel1, vis_mask, highlight, alpha=0.55)

        # Dust visualization focus: COV 判定只關心 CV defect 附近的重疊，
        # 因此 OMIT dust 不整片蓋滿 ROI，避免表面雜訊淹沒重點。
        dust_focus_mask = None
        if defect_mask is not None and np.any(defect_mask > 0):
            focus_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
            dust_focus_mask = cv2.dilate(
                (defect_mask > 0).astype(np.uint8) * 255,
                focus_kernel,
                iterations=1,
            )
        else:
            dust_focus_mask = np.zeros(panel1.shape[:2], dtype=np.uint8)
            rel_x = int(bx - rx1)
            rel_y = int(by - ry1)
            focus_pad = 50
            fx1 = max(0, rel_x - focus_pad)
            fy1 = max(0, rel_y - focus_pad)
            fx2 = min(dust_focus_mask.shape[1], rel_x + bw + focus_pad)
            fy2 = min(dust_focus_mask.shape[0], rel_y + bh + focus_pad)
            if fx2 > fx1 and fy2 > fy1:
                dust_focus_mask[fy1:fy2, fx1:fx2] = 255

        # --- Panel 2: OMIT + Dust Overlay ---
        # 變數保留給 B4 Panel 3 / B5 header 使用
        dust_mask_omit = None
        dust_mask_focus = None
        omit_sub = None
        is_dust_detected = False
        if omit_image is not None:
            oh, ow = omit_image.shape[:2]
            osx1 = max(0, rx1); osy1 = max(0, ry1)
            osx2 = min(ow, rx2); osy2 = min(oh, ry2)
            omit_sub = np.zeros(roi_bgr.shape[:2], dtype=np.uint8)
            if osx2 > osx1 and osy2 > osy1:
                omit_crop = omit_image[osy1:osy2, osx1:osx2]
                dx1 = osx1 - rx1; dy1 = osy1 - ry1
                dx2 = dx1 + (osx2 - osx1); dy2 = dy1 + (osy2 - osy1)
                omit_sub[dy1:dy2, dx1:dx2] = omit_crop if omit_crop.ndim == 2 else (
                    cv2.cvtColor(omit_crop, cv2.COLOR_BGR2GRAY)
                )
            panel2 = ensure_bgr(omit_sub)
            if dust_check_fn is not None:
                try:
                    is_dust_detected, dust_mask_raw, _br, _dt = dust_check_fn(omit_sub)
                    if dust_mask_raw is not None:
                        if dust_mask_raw.ndim == 3:
                            dust_mask_raw = cv2.cvtColor(dust_mask_raw, cv2.COLOR_BGR2GRAY)
                        if dust_mask_raw.shape != panel2.shape[:2]:
                            dust_mask_raw = cv2.resize(
                                dust_mask_raw,
                                (panel2.shape[1], panel2.shape[0]),
                                interpolation=cv2.INTER_NEAREST,
                            )
                        dust_mask_omit = dust_mask_raw
                        if dust_focus_mask is not None:
                            focus = dust_focus_mask
                            if focus.shape != dust_mask_omit.shape:
                                focus = cv2.resize(
                                    focus,
                                    (dust_mask_omit.shape[1], dust_mask_omit.shape[0]),
                                    interpolation=cv2.INTER_NEAREST,
                                )
                            dust_mask_focus = cv2.bitwise_and(dust_mask_omit, focus)
                        else:
                            dust_mask_focus = dust_mask_omit
                        if is_dust_detected:
                            _blend_color_on_mask(panel2, dust_mask_focus,
                                                  (0, 255, 255), alpha=0.62)
                except Exception as e:
                    print(f"⚠️ CV Fusion Panel 2 dust check 失敗: {e}")
        else:
            panel2 = np.full(roi_bgr.shape, 40, dtype=np.uint8)
            cv2.putText(panel2, "No OMIT", (10, panel2.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # --- Panel 3: Overlap (OMIT 底 + 紅 defect + 黃 dust + 紫交集) ---
        if omit_image is not None and omit_sub is not None:
            panel3 = ensure_bgr(omit_sub).copy()
        else:
            panel3 = roi_bgr.copy()

        # 組 defect mask（在 panel3 尺寸）— 複用 Panel 1 已計算的 defect_mask
        defect_mask_p3 = None
        if defect_mask is not None:
            defect_mask_p3 = cv2.dilate(
                defect_mask,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                iterations=1,
            )

        dust_mask_for_viz = dust_mask_focus if dust_mask_focus is not None else dust_mask_omit
        if (defect_mask_p3 is not None and dust_mask_for_viz is not None
                and is_dust_detected):
            # 尺寸對齊
            if dust_mask_for_viz.shape != panel3.shape[:2]:
                dust_resized = cv2.resize(dust_mask_for_viz, (panel3.shape[1], panel3.shape[0]),
                                           interpolation=cv2.INTER_NEAREST)
            else:
                dust_resized = dust_mask_for_viz
            defect_b = defect_mask_p3 > 0
            dust_b = dust_resized > 0
            overlap_b = defect_b & dust_b
            only_defect = defect_b & ~dust_b
            only_dust = dust_b & ~defect_b
            color_layer = np.zeros_like(panel3)
            color_layer[only_defect] = (0, 0, 255)    # red: CV only
            color_layer[only_dust] = (0, 255, 255)    # yellow: OMIT dust only
            color_layer[overlap_b] = (220, 0, 180)    # purple: CV ∩ OMIT dust
            colored = (only_defect | only_dust | overlap_b)
            panel3[colored] = cv2.addWeighted(
                panel3, 0.45, color_layer, 0.55, 0
            )[colored]
            panel3[overlap_b] = (220, 0, 180)
        else:
            # No dust mask: still show the CV pixels so NG/OK(CV) cases have context.
            if defect_mask_p3 is not None:
                _blend_color_on_mask(panel3, defect_mask_p3, (0, 0, 255), alpha=0.55)

        panel_h = 400
        scale = panel_h / max(panel1.shape[0], 1)
        panel_w = max(int(panel1.shape[1] * scale), 200)
        panel1_resized = cv2.resize(panel1, (panel_w, panel_h))
        panel2_resized = cv2.resize(panel2, (panel_w, panel_h))
        panel3_resized = cv2.resize(panel3, (panel_w, panel_h))
        panels = [panel1_resized, panel2_resized, panel3_resized]
        labels = ["CV Detection (band)", "OMIT Dust (near CV)", "Overlap (near CV)"]

        gap_w = 10
        gap = np.full((panel_h, gap_w, 3), 80, dtype=np.uint8)
        spaced = []
        for i, p in enumerate(panels):
            spaced.append(p)
            if i < len(panels) - 1:
                spaced.append(gap)
        composite = np.hstack(spaced)
        comp_h, comp_w = composite.shape[:2]

        # Verdict 分類
        if is_bomb:
            verdict = "BOMB (filter OK)"; v_color = (255, 0, 255)
        elif is_cv_ok:
            verdict = "OK (CV filtered)"; v_color = (0, 255, 0)
        elif is_dust:
            verdict = "OK (dust)"; v_color = (0, 255, 0)
        else:
            verdict = "NG"; v_color = (0, 0, 255)

        # COV/IOU 值（若有跑 dust_check + 有 defect + is_dust_detected）
        cov_text = ""
        if (defect_mask_p3 is not None
                and dust_mask_for_viz is not None
                and is_dust_detected):
            if dust_mask_for_viz.shape != defect_mask_p3.shape[:2]:
                dust_cmp = cv2.resize(dust_mask_for_viz, defect_mask_p3.shape[::-1],
                                       interpolation=cv2.INTER_NEAREST)
            else:
                dust_cmp = dust_mask_for_viz
            inter = int(np.count_nonzero((defect_mask_p3 > 0) & (dust_cmp > 0)))
            metric_label = "COV" if dust_metric == "coverage" else "IOU"
            if dust_metric == "coverage":
                defect_area = max(1, int(np.count_nonzero(defect_mask_p3 > 0)))
                cov_val = inter / defect_area
            else:
                union = int(np.count_nonzero((defect_mask_p3 > 0) | (dust_cmp > 0)))
                cov_val = inter / max(1, union)
            cov_text = f" | {metric_label}={cov_val:.2f}"

        header_text_info = f"CV Edge: {side} | MaxDiff:{max_diff} | Area:{area}px{cov_text} | "
        header = self._render_edge_header(
            width=comp_w, info=header_text_info, verdict=verdict, verdict_color=v_color,
        )

        label_h = 40
        label_bar = np.zeros((label_h, comp_w, 3), dtype=np.uint8)
        for i, lbl in enumerate(labels):
            lx = i * (panel_w + gap_w) + 10
            cv2.putText(label_bar, lbl, (lx, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        final = np.vstack([header, composite, label_bar])
        if return_array:
            return final
        filename = f"edge_cvfusion_{image_name}_{side}_{edge_index}.{self.save_format}"
        return self._write_image(save_dir / filename, final)

    def _save_patchcore_edge_image(
        self,
        save_dir: Path,
        image_name: str,
        edge_index: int,
        edge_defect: Any,
        full_image: np.ndarray,
        omit_image: np.ndarray = None,
        dust_check_fn: Any = None,
        edge_config: Any = None,
        check_dust_per_region_fn: Any = None,
        generate_dust_debug_fn: Any = None,
        dust_heatmap_top_percent: float = 5.0,
        dust_iou_threshold: float = 0.3,
        dust_metric: str = "coverage",
        return_array: bool = False,
    ) -> str:
        """PatchCore inspector 邊緣缺陷比較圖。

        Panel 1: Original ROI (AOI centered raw crop + CV band 藍色輪廓，視覺標示 CV/PC 分界)
        Panel 2: Anomaly Heatmap Overlay (半透明 colormap 疊於 ROI 上)
        Panel 3: OMIT ROI (shifted) 原圖，無疊色
        Panel 4: OMIT + 黃色 dust overlay（dust_check_fn 偵測結果）
        Panel 5: Dust Shield — 紅=PC anomaly only, 黃=dust only, 紫=overlap; COV metric

        Args:
            dust_check_fn: 灰塵偵測函數（通常 CAPIInferencer.check_dust_or_scratch_feature），
                           回傳 (is_dust, dust_mask, bright_ratio, detail_text)。
                           None 則跳過 overlay；回傳 is_dust=False 也不 overlay。
            edge_config: EdgeInspectionConfig，用於取得 aoi_edge_boundary_band_px 等參數。
        """
        side = edge_defect.side
        center = edge_defect.center
        bbox = edge_defect.bbox
        score = float(getattr(edge_defect, 'patchcore_score', 0.0))
        threshold = float(getattr(edge_defect, 'patchcore_threshold', 0.0))
        area = int(edge_defect.area)
        is_cv_ok = bool(getattr(edge_defect, 'is_cv_ok', False))
        is_dust = bool(getattr(edge_defect, 'is_suspected_dust_or_scratch', False))
        is_bomb = bool(getattr(edge_defect, 'is_bomb', False))
        bomb_code = getattr(edge_defect, 'bomb_defect_code', '')
        ok_reason = getattr(edge_defect, 'patchcore_ok_reason', '')

        roi = edge_defect.pc_roi
        fg_mask = edge_defect.pc_fg_mask
        anomaly_map = edge_defect.pc_anomaly_map

        # Fallback: 推論 artifact 遺失時用 bbox 擷取避免爆錯
        img_h, img_w = full_image.shape[:2]
        if roi is None:
            bx, by, bw, bh = bbox
            rx1 = max(0, bx); ry1 = max(0, by)
            rx2 = min(img_w, bx + bw); ry2 = min(img_h, by + bh)
            roi = full_image[ry1:ry2, rx1:rx2].copy()
            fg_mask = np.ones(roi.shape[:2], dtype=np.uint8) * 255

        roi_bgr = ensure_bgr(roi)
        # Phase 7.2 A1: Panel 1 = AOI centered raw crop（不疊 mask / marker）
        cx, cy = int(center[0]), int(center[1])
        tile_size = roi.shape[0] if roi is not None else 512
        half = tile_size // 2
        img_h, img_w = full_image.shape[:2]
        shape = (tile_size, tile_size, 3) if full_image.ndim == 3 else (tile_size, tile_size)
        raw_canvas = np.zeros(shape, dtype=full_image.dtype)
        sx1 = max(0, cx - half); sy1 = max(0, cy - half)
        sx2 = min(img_w, cx + half); sy2 = min(img_h, cy + half)
        if sx2 > sx1 and sy2 > sy1:
            dx1 = sx1 - (cx - half); dy1 = sy1 - (cy - half)
            dx2 = dx1 + (sx2 - sx1); dy2 = dy1 + (sy2 - sy1)
            raw_canvas[dy1:dy2, dx1:dx2] = full_image[sy1:sy2, sx1:sx2]
        panel_orig = ensure_bgr(raw_canvas)

        # Phase 7.3: Panel 1 加藍色 CV band 輪廓，視覺標示 CV 管轄區與 PC interior 分界
        panel_polygon_raw = getattr(edge_defect, 'panel_polygon', None)
        band_px_vis = 40
        if edge_config is not None:
            band_px_vis = int(getattr(edge_config, 'aoi_edge_boundary_band_px', 40))
        roi_orig_x = cx - half
        roi_orig_y = cy - half
        if panel_polygon_raw is not None and len(panel_polygon_raw) >= 3:
            poly_local = panel_polygon_raw.astype(np.float32).copy()
            poly_local[:, 0] -= roi_orig_x; poly_local[:, 1] -= roi_orig_y
            # 外線：polygon 邊（實線）
            cv2.polylines(panel_orig, [poly_local.astype(np.int32)], isClosed=True,
                          color=(255, 100, 0), thickness=1, lineType=cv2.LINE_AA)
            # 內線：CV/PC 分界虛線（沿 fg_inner 輪廓 6on/4off）
            fg_vis = np.zeros(panel_orig.shape[:2], dtype=np.uint8)
            cv2.fillPoly(fg_vis, [poly_local.astype(np.int32)], 255)
            k_vis = cv2.getStructuringElement(cv2.MORPH_RECT,
                                              (2 * band_px_vis + 1, 2 * band_px_vis + 1))
            fg_inner = cv2.erode(fg_vis, k_vis)
            if fg_inner.any():
                _draw_dashed_contour(panel_orig, fg_inner, (255, 100, 0))
            else:
                # fg_inner 為空：panel 在 ROI 內覆蓋 < 2×band_px → 直接畫 band 外框虛線
                _draw_dashed_contour(panel_orig, fg_vis, (255, 100, 0))

        panel_heatmap = render_pc_overlay(roi_bgr, fg_mask, anomaly_map)

        panel_h = 400
        scale = panel_h / max(panel_orig.shape[0], 1)
        panel_w = max(int(panel_orig.shape[1] * scale), 200)
        panel_orig = cv2.resize(panel_orig, (panel_w, panel_h))
        panel_heatmap = cv2.resize(panel_heatmap, (panel_w, panel_h))

        # Phase 6: fusion 模式 PC 來源 → 左上角 [PC] 角標
        # Phase 7: 加 shift / fallback 資訊
        edge_inspector_mode = getattr(edge_defect, 'inspector_mode', 'cv')
        edge_source = getattr(edge_defect, 'source_inspector', '')
        if edge_inspector_mode == 'fusion' and edge_source == 'patchcore':
            shift_dx = int(getattr(edge_defect, 'pc_roi_shift_dx', 0))
            shift_dy = int(getattr(edge_defect, 'pc_roi_shift_dy', 0))
            pc_fb = str(getattr(edge_defect, 'pc_roi_fallback_reason', ''))
            if shift_dx or shift_dy:
                badge_text = f"[PC dx={shift_dx:+d} dy={shift_dy:+d}]"
                badge_w = 200
            elif pc_fb == "aoi_exit_roi":
                badge_text = "[PC FB: aoi_exit_roi]"
                badge_w = 280
            elif pc_fb == "concave_polygon":
                badge_text = "[PC FB: concave_polygon]"
                badge_w = 290
            elif pc_fb == "shift_disabled":
                badge_text = "[PC FB: shift_disabled]"
                badge_w = 280
            elif pc_fb == "shift_insufficient":
                # 向後相容：舊 record 可能有此值
                badge_text = "[PC FB: shift_insufficient]"
                badge_w = 310
            elif pc_fb:
                badge_text = f"[PC FB: {pc_fb}]"
                badge_w = 250
            else:
                badge_text = "[PC]"
                badge_w = 60
            cv2.rectangle(panel_heatmap, (5, 5), (badge_w, 28), (0, 0, 0), -1)
            cv2.putText(panel_heatmap, badge_text, (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

        panels = [panel_orig, panel_heatmap]
        labels = ["Original ROI (AOI)", "PatchCore Heatmap"]
        dust_shield_metric_name = "COV" if dust_metric == "coverage" else "IOU"
        dust_shield_value = None

        if omit_image is not None:
            try:
                # 擷取 OMIT 對應 shifted ROI 區域
                omit_src = ensure_bgr(omit_image)
                oh, ow = omit_src.shape[:2]
                tile_size = roi.shape[0]
                ox_origin = int(getattr(edge_defect, "pc_roi_origin_x", 0))
                oy_origin = int(getattr(edge_defect, "pc_roi_origin_y", 0))
                if ox_origin == 0 and oy_origin == 0:
                    cx, cy = int(center[0]), int(center[1])
                    ox_origin = cx - tile_size // 2
                    oy_origin = cy - tile_size // 2
                omit_canvas = np.zeros((tile_size, tile_size, 3), dtype=omit_src.dtype)
                osx1 = max(0, ox_origin); osy1 = max(0, oy_origin)
                osx2 = min(ow, ox_origin + tile_size); osy2 = min(oh, oy_origin + tile_size)
                if osx2 > osx1 and osy2 > osy1:
                    odx1 = osx1 - ox_origin; ody1 = osy1 - oy_origin
                    odx2 = odx1 + (osx2 - osx1); ody2 = ody1 + (osy2 - osy1)
                    omit_canvas[ody1:ody2, odx1:odx2] = omit_src[osy1:osy2, osx1:osx2]

                omit_label_base = "OMIT ROI (shifted)" if (
                    edge_defect.pc_roi_shift_dx or edge_defect.pc_roi_shift_dy
                ) else "OMIT ROI"

                # dust check
                dust_mask_panel = None
                is_dust_detected = False
                if dust_check_fn is not None:
                    try:
                        is_dust_detected, dust_mask_raw, _br, _dt = dust_check_fn(omit_canvas)
                        if dust_mask_raw is not None:
                            if dust_mask_raw.ndim == 3:
                                dust_mask_raw = cv2.cvtColor(dust_mask_raw, cv2.COLOR_BGR2GRAY)
                            dust_mask_panel = dust_mask_raw
                    except Exception as e:
                        print(f"⚠️ PC Panel OMIT dust check 失敗: {e}")

                # Panel 3: OMIT 原圖 (無疊色)
                panels.append(cv2.resize(ensure_bgr(omit_canvas).copy(), (panel_w, panel_h)))
                labels.append(omit_label_base)

                # Panel 4: OMIT + 黃色 dust overlay
                omit_dust_panel = ensure_bgr(omit_canvas).copy()
                if dust_mask_panel is not None and is_dust_detected:
                    _blend_color_on_mask(omit_dust_panel, dust_mask_panel, (0, 255, 255), alpha=0.5)
                panels.append(cv2.resize(omit_dust_panel, (panel_w, panel_h)))
                labels.append("Dust Detection")

                # Panel 5: 與中間區域 tile PC 路徑完全相同的灰塵屏蔽分析圖
                # 使用 check_dust_per_region + generate_dust_iou_debug_image，共用同一套邏輯與參數
                if (check_dust_per_region_fn is not None and generate_dust_debug_fn is not None
                        and dust_mask_panel is not None and anomaly_map is not None):
                    # 先套 fg_mask 清除 panel 外（與 render_pc_overlay 一致）
                    amap_vis = np.asarray(anomaly_map, dtype=np.float32)
                    if fg_mask is not None:
                        fm = cv2.resize(
                            fg_mask, (amap_vis.shape[1], amap_vis.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(np.float32) / 255.0
                        amap_vis = amap_vis * fm

                    try:
                        metric_name = dust_shield_metric_name
                        (has_real, _real_peak, overall_cov,
                         region_details, heatmap_binary, region_labels) = check_dust_per_region_fn(
                            dust_mask_panel,
                            amap_vis,
                            top_percent=dust_heatmap_top_percent,
                            metric=dust_metric,
                            iou_threshold=dust_iou_threshold,
                        )
                        is_dust_shield = not has_real
                        region_max_cov = max((r["coverage"] for r in region_details), default=overall_cov)
                        # Header verdict should show the per-region value used for
                        # the actual dust decision, not the overall dust-area ratio.
                        dust_shield_value = region_max_cov
                        roi_bgr_small = ensure_bgr(
                            cv2.resize(roi if roi is not None else np.zeros((tile_size, tile_size), dtype=np.uint8),
                                       (tile_size, tile_size))
                        )
                        debug_img = generate_dust_debug_fn(
                            tile_image=roi_bgr_small,
                            anomaly_map=amap_vis,
                            dust_mask=dust_mask_panel,
                            heatmap_binary=heatmap_binary,
                            iou=overall_cov,
                            top_percent=dust_heatmap_top_percent,
                            is_dust=is_dust_shield,
                            region_details=region_details,
                            region_labels=region_labels,
                        )
                        panels.append(cv2.resize(debug_img, (panel_w, panel_h)))
                        labels.append(f"Dust Shield (R.{metric_name}:{region_max_cov:.3f})")
                    except Exception as e:
                        print(f"⚠️ PC Panel 5 dust debug 失敗: {e}")
                        panels.append(np.zeros((panel_h, panel_w, 3), dtype=np.uint8))
                        labels.append("Dust Shield (err)")
            except Exception as e:
                print(f"⚠️ PatchCore edge OMIT panel 失敗: {e}")

        # 拼接
        gap_w = 10
        gap = np.full((panel_h, gap_w, 3), 80, dtype=np.uint8)
        spaced = []
        for i, p in enumerate(panels):
            spaced.append(p)
            if i < len(panels) - 1:
                spaced.append(gap)
        composite = np.hstack(spaced)
        comp_h, comp_w = composite.shape[:2]

        # Verdict 分類
        if is_bomb:
            verdict = f"BOMB: {bomb_code} (Filtered as OK)"
            verdict_color = (255, 0, 255)
        elif is_dust:
            if dust_shield_value is not None:
                cmp = ">=" if dust_shield_value >= dust_iou_threshold else "<"
                verdict = (
                    f"DUST ({dust_shield_metric_name}:{dust_shield_value:.3f}"
                    f"{cmp}Thr:{dust_iou_threshold:.3f}) (Filtered as OK)"
                )
            else:
                verdict = "DUST (Filtered as OK)"
            verdict_color = (0, 200, 255)
        elif is_cv_ok:
            reason_txt = ok_reason if ok_reason else ""
            verdict = f"PC OK ({reason_txt})" if reason_txt else "PC OK"
            verdict_color = (0, 255, 0)
        else:
            verdict = "NG"
            verdict_color = (0, 0, 255)

        score_cmp = ">=" if score >= threshold else "<"
        info_part = f"PC Edge [v1]: {side} | Score:{score:.3f}{score_cmp}Thr:{threshold:.3f} | Area:{area}px | "

        # Phase 7.2-C2: extra_right 組 shift / fallback 資訊
        shift_dx = int(getattr(edge_defect, 'pc_roi_shift_dx', 0))
        shift_dy = int(getattr(edge_defect, 'pc_roi_shift_dy', 0))
        pc_fb = str(getattr(edge_defect, 'pc_roi_fallback_reason', ''))
        extra = ""
        if shift_dx or shift_dy:
            extra = f"PC dx={shift_dx:+d} dy={shift_dy:+d}"
        elif pc_fb == "aoi_exit_roi":
            extra = "PC-FB=aoi_exit_roi"
        elif pc_fb == "concave_polygon":
            extra = "PC-FB=concave_polygon"
        elif pc_fb == "shift_disabled":
            extra = "PC-FB=shift_disabled"
        elif pc_fb == "shift_insufficient":
            extra = "PC-FB=shift_insufficient"
        elif pc_fb:
            extra = f"PC-FB={pc_fb}"

        header = self._render_edge_header(
            width=comp_w, info=info_part, verdict=verdict, verdict_color=verdict_color,
            extra_right=extra,
        )

        # Label bar
        label_h = 40
        label_bar = np.zeros((label_h, comp_w, 3), dtype=np.uint8)
        for i, lbl in enumerate(labels):
            lx = i * (panel_w + gap_w) + 10
            cv2.putText(label_bar, lbl, (lx, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        final = np.vstack([header, composite, label_bar])
        if return_array:
            return final
        filename = f"edge_pc_{image_name}_{side}_{edge_index}.{self.save_format}"
        return self._write_image(save_dir / filename, final)

    def save_overview(
        self,
        save_dir: Path,
        image_name: str,
        overview_image: np.ndarray,
    ) -> str:
        """
        儲存全圖總覽

        Args:
            save_dir: 儲存目錄
            image_name: 圖片名稱 (不含副檔名)
            overview_image: 已標記異常的總覽圖 (由 CAPIInferencer.visualize_inference_result 產生)

        Returns:
            儲存的檔案路徑
        """
        filename = f"overview_{image_name}.{self.save_format}"
        filepath = save_dir / filename

        # 縮小儲存 (原圖可能非常大)
        max_dim = 2000
        h, w = overview_image.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            overview_image = cv2.resize(overview_image, (new_w, new_h))

        return self._write_image(filepath, overview_image)

    def save_panel_heatmaps(
        self,
        glass_id: str,
        results: list,
        inferencer: Any,
        save_overview: bool = True,
        save_tile_detail: bool = True,
        date_str: str = "",
        omit_image: np.ndarray = None,
        run_tag: str = "",
    ) -> Dict:
        """
        儲存整個 Panel 的所有熱力圖

        Args:
            glass_id: 玻璃 ID
            results: List[ImageResult] - 推論結果
            inferencer: CAPIInferencer 實例 (用於生成 overview)
            save_overview: 是否儲存全圖總覽
            save_tile_detail: 是否儲存 tile 細節
            date_str: 日期字串
            omit_image: OMIT 原圖 (用於邊緣缺陷 OMIT 交叉驗證)
            run_tag: 可選的單次推論子目錄標籤

        Returns:
            {"dir": save_dir, "files": [...]}
        """
        save_dir = self.get_save_dir(glass_id, date_str, run_tag=run_tag)
        saved_files = []

        for result in results:
            image_name = result.image_path.stem
            
            # 取得當前圖片實際的 threshold
            active_threshold = getattr(inferencer, 'threshold', 0.5)
            if hasattr(inferencer, '_get_image_prefix') and hasattr(inferencer, '_get_threshold_for_prefix'):
                try:
                    img_prefix = inferencer._get_image_prefix(result.image_path.name)
                    active_threshold = inferencer._get_threshold_for_prefix(img_prefix)
                except Exception:
                    pass

            # 儲存全圖總覽 (有 tile 異常或 edge 缺陷時)
            has_edge = hasattr(result, 'edge_defects') and result.edge_defects
            if save_overview and (result.anomaly_tiles or has_edge):
                try:
                    overview = inferencer.visualize_inference_result(
                        result.image_path, result
                    )
                    path = self.save_overview(save_dir, image_name, overview)
                    saved_files.append(path)
                except Exception as e:
                    print(f"⚠️ 儲存 overview 失敗 ({image_name}): {e}")

            # 儲存每個 anomaly tile 的組合圖
            if save_tile_detail:
                for tile, score, anomaly_map in result.anomaly_tiles:
                    if anomaly_map is not None:
                        try:
                            tile_threshold = getattr(tile, "score_threshold", None)
                            score_threshold = (
                                float(tile_threshold)
                                if tile_threshold is not None
                                else active_threshold
                            )
                            path = self.save_tile_heatmap(
                                save_dir, image_name, tile.tile_id,
                                tile.image, anomaly_map, score,
                                tile_info=tile,
                                score_threshold=score_threshold,
                                iou_threshold=inferencer.config.dust_heatmap_iou_threshold,
                                dust_metric=getattr(inferencer.config, 'dust_heatmap_metric', 'coverage'),
                                dust_high_cov_threshold=getattr(inferencer.config, 'dust_high_cov_threshold', None),
                                dust_heatmap_top_percent=getattr(inferencer.config, 'dust_heatmap_top_percent', 5.0),
                            )
                            saved_files.append(path)
                        except Exception as e:
                            print(f"⚠️ 儲存 tile heatmap 失敗 ({image_name} tile{tile.tile_id}): {e}")

            # 儲存 CV 邊緣缺陷比較圖
            if save_tile_detail and hasattr(result, 'edge_defects') and result.edge_defects:
                try:
                    reader = getattr(inferencer, "_read_detection_image", None)
                    full_img = (
                        reader(result.image_path)
                        if reader is not None
                        else cv2.imread(str(result.image_path), cv2.IMREAD_UNCHANGED)
                    )
                    if full_img is not None:
                        # 取得 edge config 和 dust 相關函數
                        edge_config = None
                        dust_check_fn = None
                        dust_iou_threshold = 0.3
                        dust_metric = "coverage"
                        if hasattr(inferencer, 'edge_inspector') and inferencer.edge_inspector:
                            edge_config = inferencer.edge_inspector.config
                        if hasattr(inferencer, 'check_dust_or_scratch_feature'):
                            dust_check_fn = inferencer.check_dust_or_scratch_feature
                        check_dust_per_region_fn = None
                        generate_dust_debug_fn = None
                        dust_heatmap_top_percent = 5.0
                        if hasattr(inferencer, 'config'):
                            dust_iou_threshold = getattr(inferencer.config, 'dust_heatmap_iou_threshold', 0.3)
                            dust_metric = getattr(inferencer.config, 'dust_heatmap_metric', 'coverage')
                            dust_heatmap_top_percent = getattr(inferencer.config, 'dust_heatmap_top_percent', 5.0)
                        if hasattr(inferencer, 'check_dust_per_region'):
                            check_dust_per_region_fn = inferencer.check_dust_per_region
                        if hasattr(inferencer, 'generate_dust_iou_debug_image'):
                            generate_dust_debug_fn = inferencer.generate_dust_iou_debug_image

                        for ei, edge in enumerate(result.edge_defects):
                            try:
                                edge_path = self.save_edge_defect_image(
                                    save_dir,
                                    image_name,
                                    ei,
                                    edge,
                                    full_img,
                                    omit_image=omit_image,
                                    edge_config=edge_config,
                                    dust_check_fn=dust_check_fn,
                                    dust_iou_threshold=dust_iou_threshold,
                                    dust_metric=dust_metric,
                                    dust_heatmap_top_percent=dust_heatmap_top_percent,
                                    check_dust_per_region_fn=check_dust_per_region_fn,
                                    generate_dust_debug_fn=generate_dust_debug_fn,
                                )
                                saved_files.append(edge_path)
                                # 回寫路徑到 edge 物件 (供後續 DB 儲存使用)
                                edge._heatmap_path = edge_path
                            except Exception as e:
                                print(f"⚠️ 儲存 edge defect 圖失敗 ({image_name} {edge.side}_{ei}): {e}")
                except Exception as e:
                    print(f"⚠️ 載入原圖失敗 ({image_name}): {e}")

        return {
            "dir": str(save_dir),
            "files": saved_files,
        }

    def get_heatmap_url(self, filepath: str, web_base: str = "/heatmaps") -> str:
        """
        將檔案路徑轉換為 Web URL

        Args:
            filepath: 熱力圖檔案的絕對路徑
            web_base: Web 服務的靜態檔案基礎路徑
        """
        try:
            rel_path = Path(filepath).relative_to(self.base_dir)
            return f"{web_base}/{rel_path.as_posix()}"
        except ValueError:
            return filepath


if __name__ == "__main__":
    import tempfile

    print("=" * 60)
    print("Heatmap Manager Test")
    print("=" * 60)

    # 建立測試用 manager
    test_dir = Path(tempfile.mkdtemp()) / "heatmaps"
    manager = HeatmapManager(str(test_dir))

    # 建立假的 tile 和 anomaly_map
    tile_img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    anomaly_map = np.random.rand(512, 512).astype(np.float32)
    anomaly_map[200:300, 200:300] = 1.0  # 模擬異常區域

    # 測試 overlay 生成
    overlay = manager.generate_heatmap_overlay(tile_img, anomaly_map)
    print(f"✅ Overlay shape: {overlay.shape}")

    # 測試儲存
    save_dir = manager.get_save_dir("TEST_GLASS_001")
    path = manager.save_tile_heatmap(save_dir, "G0F00000", 15, tile_img, anomaly_map, 0.85)
    print(f"✅ Tile heatmap saved: {path}")

    # 測試 URL 生成
    url = manager.get_heatmap_url(path)
    print(f"✅ Heatmap URL: {url}")

    # 清理
    import shutil
    shutil.rmtree(str(test_dir))
    print("✅ All tests passed!")
