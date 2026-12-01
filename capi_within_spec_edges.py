"""Measure panel black dots at tile boundaries in original-image coordinates."""
import cv2
import numpy as np


def panel_contour(points):
    try:
        contour = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if (contour.shape != (4, 2) or not np.isfinite(contour).all()
            or not cv2.isContourConvex(contour) or cv2.contourArea(contour) < 1):
        return None
    return np.rint(contour).astype(np.int32)


def panel_mask_at(contour, origin, shape):
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, contour - np.asarray(origin, np.int32), 1)
    return mask.astype(bool)


def include_panel_edge_background(gray, background, contour, kernel_size):
    """Supplement the square median along panel edges and return the area sampled."""
    height, width = gray.shape
    radius = kernel_size // 2
    steps = np.arange(-radius, radius + 1)
    band = np.zeros(gray.shape, np.uint8)
    sampled = None
    for a, b in zip(contour, np.roll(contour, -1, axis=0)):
        dx, dy = (b - a).tolist()
        span = max(abs(dx), abs(dy))
        if not span:
            continue
        # Only squares that can reach this side need the extra background estimate.
        band.fill(0)
        thickness = int(np.ceil(2 * radius * (abs(dx) + abs(dy)) / np.hypot(dx, dy)))
        cv2.line(band, tuple(a), tuple(b), 1, thickness)
        ys, xs = np.nonzero(band)
        if not xs.size:
            continue
        if sampled is None:
            sampled = np.zeros(gray.shape, bool)
        sampled[ys, xs] = True
        # A local dark dip along the side survives, while a gradual falloff into
        # a rounded corner also darkens its neighbors and gives little residual.
        x_offsets = np.rint(steps * dx / span).astype(np.intp)
        y_offsets = np.rint(steps * dy / span).astype(np.intp)
        # Bound the temporary sample arrays even when the remeasurement window grows.
        batch = max(1, 65536 // kernel_size)
        for pos in range(0, xs.size, batch):
            x, y = xs[pos:pos + batch], ys[pos:pos + batch]
            samples = gray[np.clip(y[:, None] + y_offsets, 0, height - 1),
                           np.clip(x[:, None] + x_offsets, 0, width - 1)]
            # Opposite neighbors average to the center background on a linear
            # brightness ramp. Use that estimate only at a real local dip,
            # so the monotone transition into the frame cannot seed a mark.
            pair_sums = samples.astype(np.uint16) + samples[:, ::-1]
            pair_sums.partition(radius, axis=1)
            ramp_background = (pair_sums[:, radius] + 1) // 2
            samples.partition(radius, axis=1)
            side_median = samples[:, radius]
            at_dip = side_median > gray[y, x]
            estimate = np.where(at_dip, np.maximum(side_median, ramp_background), side_median)
            background[y, x] = np.maximum(background[y, x], estimate)
    return sampled


def is_tile_edge_stripe(pixels, left, top, box, margin):
    """Straight or L-shaped thin strokes following the original tile sides."""
    if margin <= 0:
        return False
    x1, y1, x2, y2 = box

    def stroke_columns(component, origin, side1, side2):
        length, thickness = component.shape
        counts = np.count_nonzero(component, axis=0)
        positions = np.arange(thickness) + origin
        near = np.minimum(np.abs(positions - side1), np.abs(positions - side2)) < margin
        if thickness * 4 <= length and counts[near].sum() >= 0.9 * counts.sum():
            return near
        # A band must run along at least 3/4 of its length and be at least 4:1.
        support = counts >= length * 0.75
        indices = np.flatnonzero(support)
        if not indices.size or (indices[-1] - indices[0] + 1) * 4 > length:
            return np.zeros_like(support)
        if not near[indices].any():
            return np.zeros_like(support)
        return support

    columns = stroke_columns(pixels, left, x1, x2 - 1)
    rows = stroke_columns(pixels.T, top, y1, y2 - 1)
    along = rows[:, None] | columns[None, :]
    return np.count_nonzero(pixels & along) >= 0.9 * np.count_nonzero(pixels)


def _image_anchor(image, x, y, pixels):
    """Use the darkest observed source pixel, with image scan order breaking ties."""
    h, w = pixels.shape
    gray = image[y:y + h, x:x + w]
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(pixels)
    i = np.argmin(gray[ys, xs])
    return [x + int(xs[i]), y + int(ys[i])]


def _source_components(image, tile_box, seeds, padding, contour, max_area, detect):
    """Grow only the open sides until every seeded contour closes or reaches the source edge."""
    height, width = image.shape[:2]
    tx, ty = tile_box[:2]
    sx, sy, sw, sh = cv2.boundingRect(seeds.astype(np.uint8))
    seed_pixels = seeds[sy:sy + sh, sx:sx + sw]
    seed_x, seed_y = tx + sx, ty + sy
    x1, y1 = max(0, seed_x - padding), max(0, seed_y - padding)
    x2, y2 = min(width, seed_x + sw + padding), min(height, seed_y + sh + padding)
    while True:
        scope = np.zeros((y2 - y1, x2 - x1), bool)
        x, y = seed_x - x1, seed_y - y1
        scope[y:y + sh, x:x + sw] = seed_pixels
        result = detect(image[y1:y2, x1:x2], scope, contour - np.int32([x1, y1]))
        mask = result["mask"]
        if not (mask[:, 0].any() or mask[:, -1].any() or mask[0].any() or mask[-1].any()):
            return result, x1, y1
        # Do not follow an exterior panel border or an already oversized region across a whole TIFF.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        eligible = np.ones(len(stats), dtype=bool)
        eligible[0] = False
        if max_area > 0:
            eligible &= stats[:, cv2.CC_STAT_AREA] <= max_area
        eligible[np.unique(labels[~panel_mask_at(contour, (x1, y1), mask.shape)])] = False
        padding *= 2
        new_box = (
            max(0, x1 - padding) if eligible[labels[:, 0]].any() else x1,
            max(0, y1 - padding) if eligible[labels[0]].any() else y1,
            min(width, x2 + padding) if eligible[labels[:, -1]].any() else x2,
            min(height, y2 + padding) if eligible[labels[-1]].any() else y2,
        )
        if new_box == (x1, y1, x2, y2):
            return result, x1, y1
        x1, y1, x2, y2 = new_box


def _bounds_key(item):
    return (item["x"], item["y"], item["w"], item["h"], item["area_px"])


def measure_black_tile_edges(detected, *, image, box, contour, margin, min_area, max_area,
                             background_kernel, evaluation_mask, detect_source):
    """Keep tile coordinates for overlays/masks, and use full contours for all size metrics."""
    tx, ty, tx2, ty2 = box
    original = detected["mask"]
    if not original.any():
        return False
    height, width = original.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(original, connectivity=8)
    left, top, w, h, area = stats.T
    band = max(1, margin)
    near = (left < band) | (top < band) | (left + w > width - band) | (top + h > height - band)
    touching = (left == 0) | (top == 0) | (left + w == width) | (top + h == height)
    # A tiny sliver at the cut can belong to a dot that exceeds min_area in the source.
    near &= touching | (area >= min_area)
    near[0] = False
    by_bounds = {tuple(row): i for i, row in enumerate(stats)}
    for dot in detected["candidates"]:
        idx = by_bounds[_bounds_key(dot)]
        x, y, dw, dh, _ = stats[idx].tolist()
        dot["image_anchor"] = _image_anchor(image, tx + x, ty + y, labels[y:y+dh, x:x+dw] == idx)
    if not near.any():
        return False

    allowed = panel_mask_at(contour, (tx, ty), original.shape)
    eligible = near.copy()
    eligible[np.unique(labels[~allowed])] = False
    seeds = eligible[labels]
    if evaluation_mask is not None:
        seeds &= evaluation_mask
    remove = near.copy()
    new_mask = np.zeros_like(original)
    kept, rejected, incomplete = [], [], []
    if seeds.any():
        full, ox, oy = _source_components(image, box, seeds, max(32, background_kernel),
                                          contour, max_area, detect_source)
        full_mask = full["mask"]
        _, source_labels, source_stats, _ = cv2.connectedComponentsWithStats(full_mask, connectivity=8)
        source_panel = panel_mask_at(contour, (ox, oy), full_mask.shape)
        measured = {_bounds_key(c): c for c in full["candidates"]}
        filtered = {_bounds_key(c): c for c in full["rejected_candidates"]}
        for idx, row in enumerate(source_stats[1:], 1):
            x, y, dw, dh, full_area = row.tolist()
            gx, gy = ox + x, oy + y
            ix, iy, ix2, iy2 = max(gx, tx), max(gy, ty), min(gx + dw, tx2), min(gy + dh, ty2)
            pixels = source_labels[y:y+dh, x:x+dw] == idx
            visible = pixels[iy-gy:iy2-gy, ix-gx:ix2-gx]
            # The source scope contains only original foreground pixels inside the judgment ROI.
            # Two islands in a tile may be one connected component outside that tile.
            lx, ly, rx, ry = ix - tx, iy - ty, ix2 - tx, iy2 - ty
            shared = labels[ly:ry, lx:rx][visible]
            remove[np.unique(shared[shared != 0])] = True
            vx, vy, vw, vh = cv2.boundingRect(visible.astype(np.uint8))
            tile_geometry = dict(x=lx+vx, y=ly+vy, w=vw, h=vh, area_px=full_area,
                                 image_bbox=[gx, gy, gx+dw, gy+dh], measurement_source="original_image")
            item = measured.get(tuple(row))
            reason = (filtered.get(tuple(row)) or {}).get("reason")
            if not np.all(source_panel[y:y+dh, x:x+dw][pixels]):
                reason = "outside_panel_polygon"
            elif reason != "area_too_large" and is_tile_edge_stripe(pixels, gx, gy, box, margin):
                reason = "edge_aligned_stripe"
            elif item is not None and (
                gx == 0 or gy == 0 or gx + dw == image.shape[1] or gy + dh == image.shape[0]
            ):
                reason = "source_image_incomplete"
            elif item is not None and item["size_mm"] is None:
                reason = "size_calibration_missing"
            if item is not None:
                cx, cy = ox + item["center_x"], oy + item["center_y"]
                tile_geometry.update(image_center=[cx, cy], source_center_tile_xy=[cx-tx, cy-ty])
            if reason or item is None:
                entry = dict(filtered.get(tuple(row)) or {}, **tile_geometry)
                entry["reason"] = reason or "source_component_filtered"
                if reason in ("source_image_incomplete", "size_calibration_missing"):
                    incomplete.append(entry)
                rejected.append(entry)
            else:
                entry = dict(item, **tile_geometry)
                ys, xs = np.nonzero(visible)
                entry.update(center_x=round(lx + float(xs.mean()), 2),
                             center_y=round(ly + float(ys.mean()), 2),
                             image_anchor=_image_anchor(image, gx, gy, pixels))
                kept.append(entry)
                _, _, parts, _ = cv2.connectedComponentsWithStats(visible.astype(np.uint8), connectivity=8)
                entry["tile_component_stats"] = [[lx + int(a), ly + int(b), int(c), int(d), int(e)]
                                                 for a, b, c, d, e in parts[1:]]
            new_mask[ly:ry, lx:rx][visible] = 255
            detected["diff"][ly:ry, lx:rx][visible] = full["diff"][iy-oy:iy2-oy, ix-ox:ix2-ox][visible]

    def retained(items):
        return [item for item in items if not remove[by_bounds[_bounds_key(item)]]]

    # Keep useful evidence for edge signals that disappeared when actual neighbors were available.
    confirmed = set(np.unique(labels[new_mask > 0]))
    for item in detected["rejected_candidates"] + detected["candidates"]:
        idx = by_bounds[_bounds_key(item)]
        if near[idx] and not eligible[idx]:
            rejected.append(dict(item, reason="outside_panel_polygon"))
        elif near[idx] and idx not in confirmed:
            rejected.append(dict(item, reason="source_component_unconfirmed"))
    detected["candidates"] = retained(detected["candidates"]) + kept
    detected["rejected_candidates"] = retained(detected["rejected_candidates"]) + rejected
    detected["incomplete_black_dots"] = incomplete
    detected["mask"] = np.where(remove[labels], new_mask, original | new_mask).astype(np.uint8)
    return True
