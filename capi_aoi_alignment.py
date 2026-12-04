"""Native-resolution sampling and coordinate transforms for tilted edge AOIs."""
from dataclasses import dataclass

import cv2
import numpy as np

from capi_grid_canonicalization import panel_rectified_size
from capi_config import normalize_edge_aoi_min_tilt_deg


def _project(points, matrix):
    points = np.asarray(points, dtype=np.float64)
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(points.shape)


def _pixel(point):
    return tuple(int(round(v)) for v in point)


def measure_panel_tilt_deg(polygon, image_shape):
    """Return consistent four-side mean tilt angle (degrees), or None if unusable/sheared."""
    if polygon is None:
        return None
    q = np.asarray(polygon, dtype=np.float32)
    if q.shape != (4, 2) or not np.isfinite(q).all() or not cv2.isContourConvex(q):
        return None
    height, width = image_shape[:2]
    if np.any(q < 0) or np.any(q > [width - 1, height - 1]):
        return None
    top, right, bottom, left = np.roll(q, -1, axis=0) - q
    # Orient both horizontal sides rightward and both vertical sides downward.
    sides = np.array([top, (right[1], -right[0]), -bottom, (-left[1], left[0])], dtype=float)
    if np.any(sides[:, 0] <= 0):
        return None
    angles = np.degrees(np.arctan2(sides[:, 1], sides[:, 0]))
    angle = float(np.mean(angles))
    # Opposite signs on a badly fitted side must not turn shear or a single outlier into tilt.
    if angle != 0.0 and np.any(angles * np.sign(angle) <= 0):
        return None
    return angle


@dataclass
class TiltedPanel:
    angle_deg: float
    threshold_deg: float
    size: tuple
    camera_shape: tuple
    product_scale: np.ndarray
    plane_to_camera: np.ndarray
    camera_to_plane: np.ndarray

    @classmethod
    def from_polygon(cls, polygon, image_shape, resolution, tile_size, min_angle_deg):
        """Use the fitted TL/TR/BR/BL pixel centres, never extrapolate off the sensor."""
        min_angle_deg = normalize_edge_aoi_min_tilt_deg(min_angle_deg)
        if min(resolution) <= 0:
            return None
        angle = measure_panel_tilt_deg(polygon, image_shape)
        if angle is None or abs(angle) + 1e-5 < min_angle_deg:
            return None
        q = np.asarray(polygon, dtype=np.float32)
        height, width = image_shape[:2]
        size = panel_rectified_size(q)
        if min(size) < tile_size:
            return None
        w, h = size[0] - 1, size[1] - 1
        plane = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        return cls(angle, min_angle_deg, size, (height, width), np.array([w, h]) / resolution,
                   cv2.getPerspectiveTransform(plane, q), cv2.getPerspectiveTransform(q, plane))

    def product_to_image(self, points):
        return _project(np.asarray(points) * self.product_scale, self.plane_to_camera)

    def image_to_product(self, points):
        return _project(points, self.camera_to_plane) / self.product_scale

    def crop_at(self, product_xy, tile_size):
        anchor = np.asarray(product_xy) * self.product_scale
        origin = np.clip(np.rint(anchor).astype(int) - tile_size // 2, 0, np.array(self.size) - tile_size)
        translation = np.eye(3)
        translation[:2, 2] = origin
        to_camera = self.plane_to_camera @ translation
        translation[:2, 2] = -origin
        return AlignedCrop(self, origin, tile_size, to_camera, translation @ self.camera_to_plane)


@dataclass
class AlignedCrop:
    panel: TiltedPanel
    plane_origin: np.ndarray
    size: int
    to_camera: np.ndarray
    from_camera: np.ndarray

    def product_to_local(self, points):
        return np.asarray(points) * self.panel.product_scale - self.plane_origin

    def footprint(self):
        e = self.size - 1
        return _project([[0, 0], [e, 0], [e, e], [0, e]], self.to_camera)

    def sample(self, image, offset_x=0):
        if image.shape[:2] != self.panel.camera_shape:
            raise ValueError("Edge AOI sampling requires a matching camera image size")
        matrix = self.to_camera
        if offset_x:
            matrix = matrix.copy()
            matrix[:, 2] += offset_x * matrix[:, 0]
        return cv2.warpPerspective(image, matrix, (self.size, self.size),
                                   flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)


def tile_image_pixel(tile, x, y):
    """Map a native tile pixel to the camera frame for reporting."""
    alignment = getattr(tile, "alignment", None)
    if alignment is not None:
        return _pixel(_project((x, y), alignment.to_camera))
    return int(getattr(tile, "x", 0)) + int(x), int(getattr(tile, "y", 0)) + int(y)


def tile_outline(tile):
    """Vertices for drawing the inspected footprint on a camera image."""
    if getattr(tile, "alignment", None) is not None:
        return np.rint(tile.alignment.footprint()).astype(np.int32)
    x, y, w, h = tile.x, tile.y, tile.width, tile.height
    return np.int32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])


def tile_local_points(tile, points):
    alignment = getattr(tile, "alignment", None)
    if alignment is not None:
        return _project(points, alignment.from_camera)
    return np.asarray(points) - [getattr(tile, "x", 0), getattr(tile, "y", 0)]


def tile_camera_grid(tile, x, y):
    """Camera positions of heatmap or patch-grid samples (pixel-centre convention of caller)."""
    alignment = getattr(tile, "alignment", None)
    if alignment is None:
        return x + getattr(tile, "x", 0), y + getattr(tile, "y", 0)
    points = _project(np.stack((x, y), axis=-1), alignment.to_camera)
    return points[..., 0], points[..., 1]


def crop_tile_image(image, x, y, width, height, alignment=None, offset_x=0):
    """Sample the same camera pixels for the model, OMIT and optional bubble context."""
    if alignment is not None:
        return alignment.sample(image, offset_x)
    x += offset_x
    h, w = image.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + width), min(h, y + height)
    if (x1, y1, x2, y2) == (x, y, x + width, y + height):
        return image[y1:y2, x1:x2].copy()
    crop = np.zeros((height, width, *image.shape[2:]), dtype=image.dtype)
    if x2 > x1 and y2 > y1:
        crop[y1-y:y2-y, x1-x:x2-x] = image[y1:y2, x1:x2]
    return crop
