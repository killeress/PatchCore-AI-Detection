from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from capi_config import CAPIConfig
from capi_dust_review import refine_two_stage_feature_masks
from capi_inference import CAPIInferencer


def textured_tile():
    yy, xx = np.indices((100, 100))
    image = np.full(xx.shape, 78, np.uint8)
    image[(xx % 4 == 0) & (yy % 4 == 0)] = 82
    image[(xx % 4 == 2) & (yy % 4 == 2)] = 74
    return image


@pytest.mark.parametrize("invert", [False, True], ids=["bright-fringe", "dark-fringe"])
def test_fringe_drops_but_independent_low_contrast_neighbor_survives(invert):
    yy, xx = np.indices((100, 100))
    image = textured_tile()
    image[(xx - 46)**2 + (yy - 47)**2 <= 12] = 62
    cross = (xx - 51)**2 + (yy - 51)**2 <= 1
    image[cross] = 81
    dust = (((xx - 43)**2 + (yy - 45)**2 <= 17) * 255).astype(np.uint8)
    heat = np.exp(-((xx - 49)**2 + (yy - 49)**2) / 100).astype(np.float32)
    roi = np.zeros_like(image)
    roi[10:90, 10:90] = 1
    worker = object.__new__(CAPIInferencer)
    worker.config = CAPIConfig()
    worker.config.dust_heatmap_top_percent = 1
    if invert:
        image = 255 - image

    def classify(processed, original):
        return worker.check_dust_two_stage(
            processed, heat, dust, .97, score_threshold=.35, evaluation_mask=roi,
            original_image=original,
        )

    def at_cross(features):
        return [f for f in features if f["abs_pos"] == (51, 51)]

    old_ng, _, old_features, _ = classify(image, None)
    assert old_ng and at_cross(old_features)[0]["area"] == 5
    ng, peak, features, note = classify(image, image.copy())
    assert not ng and peak is None and not at_cross(features)
    assert any(f["is_dust"] and f["abs_pos"] == (46, 47) for f in features)
    assert "raw_footprint_rejected=" in note

    # Same five-pixel size; the raw dot is now just outside the normal
    # texture's range. Hold processed input, ROI, model support and dust fixed.
    true_neighbor = image.copy()
    true_neighbor[cross] = 255 - 83 if invert else 83
    ng, peak, features, _ = classify(image, cv2.cvtColor(true_neighbor, cv2.COLOR_GRAY2BGR))
    f, = at_cross(features)
    assert ng and peak == (51, 51) and not f["is_dust"]
    assert f["area"] == 5 and f["type"] == ("dark" if invert else "bright")
    assert f["dust_overlap"] == f["dust_association_overlap"] == 0
    # Missing or differently sized originals cannot disprove that candidate.
    assert classify(image, image[:-1, :])[0]


@pytest.mark.parametrize("polarity", ["bright", "dark"])
def test_growth_stays_in_proposal_and_splits_at_normal_pixels(polarity):
    raw = textured_tile()
    proposal = np.zeros_like(raw)
    proposal[46:51, 41:60] = 255
    raw[46:51, 41:60] = 78
    raw[48, 40:46] = 81
    raw[48, 43] = 85
    raw[48, 50:54] = 81
    raw[48, 51] = 85
    raw[48, 56:59] = 81  # disconnected weak pixels, no seed
    if polarity == "dark":
        raw = 255 - raw
    result, counts = refine_two_stage_feature_masks(
        raw, {polarity: proposal}, None, np.ones_like(raw, dtype=bool), 31, 3,
    )
    expected = np.zeros_like(raw)
    expected[48, 41:46] = expected[48, 50:54] = 255
    np.testing.assert_array_equal(result[polarity], expected)
    assert counts == dict(rejected=0, trimmed=1, insufficient=0)


def test_thin_gaussian_rim_keeps_true_dark_dot_and_rejects_its_bright_surround():
    raw = np.full((128, 128), 100, np.uint8)
    cv2.circle(raw, (58, 55), 4, 65, -1)
    heat = np.zeros_like(raw, dtype=np.float32)
    heat[50:60, 50:70] = 1
    worker = object.__new__(CAPIInferencer)
    worker.config = CAPIConfig()
    ng, _, features, note = worker.check_dust_two_stage(
        raw, heat, np.zeros_like(raw), .9, original_image=raw,
    )
    assert ng and "raw_footprint_rejected=" in note
    f, = features
    assert f["type"] == "dark" and f["abs_pos"] == (58, 55)
    assert f["area"] == np.count_nonzero(raw == 65)


def test_reference_band_uses_only_valid_background_and_excludes_other_proposals():
    raw = np.full((101, 101), 80, np.uint8)
    dark = np.zeros_like(raw)
    dark[45:50, 44:49] = 255
    raw[dark > 0] = 77  # real, low-contrast dark feature
    valid = np.zeros_like(raw, dtype=bool)
    valid[22:76, 22:76] = True
    raw[~valid] = 0
    other = np.zeros_like(raw)
    other[23:28, 30:62] = 255
    raw[other > 0] = 70
    zone = dark > 0
    masks, _ = refine_two_stage_feature_masks(
        raw, {"bright": other, "dark": dark}, valid, zone, 31, 3,
    )
    np.testing.assert_array_equal(masks["dark"], dark)
    # A halo with no independent raw seed would otherwise be rejected here.
    raw[dark > 0] = 80
    masks, counts = refine_two_stage_feature_masks(raw, {"dark": dark}, valid, zone, 31, 3)
    assert not np.any(masks["dark"]) and counts["rejected"] == 1


def test_known_omit_dust_is_excluded_only_from_background_sampling():
    raw = np.full((100, 100), 80, np.uint8)
    proposal = np.zeros_like(raw)
    proposal[48:53, 48:53] = 255
    dust = np.zeros_like(raw)
    dust[::4, ::2] = 255
    raw[dust > 0] = 87
    raw[proposal > 0] = 82  # independent, faint feature; even its dust overlap is left for the classifier
    args = (raw, {"bright": proposal}, None, proposal > 0, 31, 3)
    contaminated, _ = refine_two_stage_feature_masks(*args)
    assert not contaminated["bright"].any()
    clean, _ = refine_two_stage_feature_masks(*args, dust_mask=dust)
    np.testing.assert_array_equal(clean["bright"], proposal)
    _, counts = refine_two_stage_feature_masks(*args, dust_mask=np.full_like(dust, 255))
    assert counts["insufficient"] == 1


@pytest.mark.parametrize("ambiguous", ["one-sided", "sparse", "two-surfaces"])
def test_unreliable_background_preserves_gaussian_candidate(ambiguous):
    raw = np.full((100, 100), 80, np.uint8)
    proposal = np.zeros_like(raw)
    proposal[48:53, 48:53] = 255
    valid = np.ones_like(raw, dtype=bool)
    if ambiguous == "one-sided":
        valid[:45] = False
    elif ambiguous == "sparse":
        valid[:] = False
        valid[47:54, 47:54] = True
    else:
        raw[:, :45] = 60
        raw[:, 55:] = 100
    masks, counts = refine_two_stage_feature_masks(raw, {"bright": proposal}, valid, valid, 31, 3)
    np.testing.assert_array_equal(masks["bright"], proposal)
    assert counts["insufficient"] == 1


def test_invalid_pixels_cannot_close_an_outline_or_confirm_its_interior():
    strong = np.zeros((100, 100), np.uint8)
    cv2.rectangle(strong, (42, 42), (58, 58), 255, 1)
    opened = np.zeros_like(strong)  # the one-pixel outline does not survive opening
    raw = np.full_like(strong, 80)
    raw[47:54, 47:54] = 65
    valid = np.full_like(raw, 255)

    def check():
        masks, _ = refine_two_stage_feature_masks(
            raw, {"dark": opened}, valid, np.ones_like(raw, bool), 31, 3,
            strong_masks={"dark": strong},
        )
        return masks["dark"]

    np.testing.assert_array_equal(check() > 0, raw == 65)
    valid[42, 47:54] = 0
    assert not np.any(check())
    valid[:] = 0
    valid[40:60, 40:60] = 255  # closed outline, insufficient valid background
    assert not np.any(check())
    valid[:] = 255
    raw[:, :35] = 76
    raw[:, 65:] = 84
    raw[42:59, 42:59] = 65  # even a dark interior needs comparable background on all sides
    assert not np.any(check())
