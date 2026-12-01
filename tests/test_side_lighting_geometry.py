"""Panel geometry under uneven illumination in side-white captures."""
import cv2
import numpy as np
import pytest

import capi_side_white as sw


def illuminated_panel(background, gain, *, notch=False):
    corners = np.array([[155, 150], [680, 156], [713, 466], [126, 458]], np.int32)
    mask = np.zeros((600, 840), np.uint8)
    cv2.fillConvexPoly(mask, corners, 1)
    if notch:
        mask[:174, 365:425] = 0

    y, x = np.indices(mask.shape, dtype=np.float32)
    # Left end of the upper edge is dimmest. Both the background and the
    # physical perimeter stay distinct even where global Otsu clips the panel.
    contrast = 33 + 75 * (y - 150) / 310 + 12 * (x - 155) / 525
    image = np.rint(background + gain * contrast * mask).astype(np.uint8)
    return image, corners


@pytest.mark.parametrize("background,gain", [(9, 1.0), (36, 0.55)])
@pytest.mark.parametrize("rotated", [False, True])
def test_uneven_illumination_recovers_physical_corners(background, gain, rotated):
    image, expected = illuminated_panel(background, gain)
    if rotated:
        image = cv2.rotate(image, cv2.ROTATE_180)
        expected = (np.array(image.shape[::-1]) - 1 - expected)[[2, 3, 0, 1]]

    quad = sw.detect_panel_quad(image, view="side", rotate_180=rotated)

    assert np.linalg.norm(quad - expected, axis=1).max() < 2


def test_uneven_illumination_with_a_notch_keeps_geometry_unavailable():
    image, _ = illuminated_panel(9, 1.0, notch=True)
    with pytest.raises(sw.PanelLocalizationError):
        sw.detect_panel_quad(image, view="side")


@pytest.mark.parametrize("bridged", [False, True])
def test_panel_remains_separate_from_a_dim_surrounding_frame(bridged):
    image, expected = illuminated_panel(9, 1.0)
    frame_gray = 33
    cv2.rectangle(image, (85, 100), (758, 500), frame_gray, 10)
    if bridged:
        cv2.line(image, (420, 460), (420, 500), frame_gray, 6)
    evidence = {}

    try:
        quad = sw.detect_panel_quad(image, view="side", localization=evidence)
    except sw.PanelLocalizationError:
        # A bridge makes the panel and frame one component. It is safe to
        # withhold localization when they cannot be reliably separated.
        if bridged:
            return
        raise

    assert np.linalg.norm(quad - expected, axis=1).max() < 2
    recovery = evidence["coarse_localization"]
    assert recovery["threshold"] < frame_gray < recovery["otsu_threshold"]


def test_straight_brightness_ramp_is_not_a_physical_edge():
    image = np.full((600, 840), 9, np.uint8)
    rows = np.arange(310, dtype=np.float32)
    image[150:460, 150:691] = np.rint(29 + 0.25 * rows[:, None]).astype(np.uint8)
    expected = np.array([[150, 150], [690, 150], [690, 459], [150, 459]])
    evidence = {}

    quad = sw.detect_panel_quad(image, view="side", localization=evidence)

    assert np.linalg.norm(quad - expected, axis=1).max() < 2
    assert evidence["coarse_localization"]["initial_stage"] == "edge_contrast"


def test_broad_optical_edge_remains_usable():
    image = np.full((1200, 1800), 8, np.uint8)
    expected = np.array([[300, 300], [1500, 300], [1500, 900], [300, 900]], np.int32)
    cv2.fillConvexPoly(image, expected, 80)
    image = cv2.GaussianBlur(image, (0, 0), 12)

    quad = sw.detect_panel_quad(image, view="side")

    assert np.max(np.abs(quad - expected)) < 5.5
