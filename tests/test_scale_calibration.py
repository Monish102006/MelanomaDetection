"""Known-geometry images exercise calibration without model weights or user input."""

import cv2
import numpy as np
import pytest

from src.engine.measurements import extract_lesion_measurements
from src.engine.scale_detection import ScaleCalibration, ScaleDetector


def ruler_image(
    *, spacing=24.0, count=12, side="top", angle=0.0, baseline=False,
    missing=(), ink=35, blur=0.0, resize=1.0, positions=None,
):
    image = np.full((480, 640, 3), (205, 180, 160), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.ellipse(mask, (330, 250), (72, 45), 15, 0, 360, 1, -1)
    image[mask > 0] = (80, 52, 40)
    y = 75 if side == "top" else 400
    positions = np.arange(count) * spacing + 130 if positions is None else positions
    for index, x in enumerate(positions):
        if index in missing:
            continue
        length = 28 if index % 5 == 0 else 17
        cv2.line(image, (round(x), y), (round(x), y + length), (ink,) * 3, 2)
    if baseline:
        cv2.line(image, (round(positions[0]), y), (round(positions[-1]), y), (ink,) * 3, 2)
    if angle:
        transform = cv2.getRotationMatrix2D((320, 240), angle, 1)
        image = cv2.warpAffine(image, transform, (640, 480), borderValue=(205, 180, 160))
        mask = cv2.warpAffine(mask, transform, (640, 480), flags=cv2.INTER_NEAREST)
    if blur:
        image = cv2.GaussianBlur(image, (0, 0), blur)
    if resize != 1:
        size = (round(640 * resize), round(480 * resize))
        image = cv2.resize(image, size)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return image, mask


@pytest.mark.parametrize("side", ["top", "bottom"])
def test_detached_ticks_calibrate_without_practitioner_input(side):
    image, mask = ruler_image(side=side)
    calibration = ScaleDetector().detect(image, method="ruler", lesion_mask=mask)
    assert calibration.calibration_valid, calibration.validation_reason
    assert calibration.pixels_per_mm == pytest.approx(24, rel=0.025)
    assert calibration.interval_mm == 1
    assert calibration.validated_tick_count >= 10


def test_auto_does_not_use_yolo_boxes(monkeypatch):
    def reject_yolo(*args, **kwargs):
        pytest.fail("automatic metric calibration must not use YOLO boxes")
    monkeypatch.setattr(ScaleDetector, "_detect_yolo", reject_yolo, raising=False)
    image, mask = ruler_image()
    calibration = ScaleDetector().detect(image, lesion_mask=mask)
    assert calibration.calibration_valid, calibration.validation_reason
    assert calibration.pixels_per_mm == pytest.approx(24, rel=0.025)


@pytest.mark.parametrize("angle", [-28, 17, 90])
@pytest.mark.parametrize("baseline", [False, True])
def test_rotated_rulers_and_connected_baselines(angle, baseline):
    image, mask = ruler_image(angle=angle, baseline=baseline)
    calibration = ScaleDetector().detect(image, method="ruler", lesion_mask=mask)
    assert calibration.calibration_valid, calibration.validation_reason
    assert calibration.pixels_per_mm == pytest.approx(24, rel=0.035)


@pytest.mark.parametrize("resize", [0.5, 1, 2, 4])
def test_scale_and_physical_diameter_are_resolution_invariant(resize):
    image, mask = ruler_image(resize=resize)
    calibration = ScaleDetector().detect(image, method="ruler", lesion_mask=mask)
    assert calibration.calibration_valid, calibration.validation_reason
    assert calibration.pixels_per_mm == pytest.approx(24 * resize, rel=0.03)
    result = extract_lesion_measurements(image, mask, calibration.pixels_per_mm)
    assert result["diameter_mm"] == pytest.approx(6, abs=0.15)
    assert result["physical_scale_available"]


@pytest.mark.parametrize("spacing", [7, 18.5, 40])
def test_measures_spacing_without_a_fixed_pixel_scale(spacing):
    image, mask = ruler_image(spacing=spacing)
    calibration = ScaleDetector().detect(image, method="ruler", lesion_mask=mask)
    assert calibration.calibration_valid, calibration.validation_reason
    assert calibration.pixels_per_mm == pytest.approx(spacing, rel=0.04)


def test_faint_blurred_marks_and_missing_ticks():
    image, mask = ruler_image(ink=145, blur=0.7, missing=(3, 8))
    calibration = ScaleDetector().detect(image, method="ruler", lesion_mask=mask)
    assert calibration.calibration_valid, calibration.validation_reason
    assert calibration.pixels_per_mm == pytest.approx(24, rel=0.04)
    assert calibration.calibration_uncertainty > 0


@pytest.mark.parametrize("count", [0, 1, 3, 5])
def test_insufficient_ticks_never_invent_millimetres(count):
    image, mask = ruler_image(count=count)
    calibration = ScaleDetector().detect(image, method="ruler", lesion_mask=mask)
    assert not calibration.calibration_valid
    assert calibration.pixels_per_mm is None
    result = extract_lesion_measurements(image, mask, calibration.pixels_per_mm)
    assert not result["physical_scale_available"]
    assert result["lesion_diameter_mm"] is None


def test_irregular_hair_like_strokes_are_not_a_ruler():
    image, mask = ruler_image(positions=np.array([125, 140, 175, 192, 234, 288, 316, 361, 409, 422, 484]))
    calibration = ScaleDetector().detect(image, method="ruler", lesion_mask=mask)
    assert not calibration.calibration_valid
    assert calibration.pixels_per_mm is None


def test_marks_inside_segmented_lesion_are_excluded():
    image, mask = ruler_image(count=0)
    for x in range(270, 390, 12):
        cv2.line(image, (x, 243), (x, 259), (5, 5, 5), 2)
    calibration = ScaleDetector().detect(image, method="ruler", lesion_mask=mask)
    assert not calibration.calibration_valid


def test_conflicting_visible_scales_withhold_physical_measurement():
    image, mask = ruler_image()
    for x in range(100, 501, 40):
        cv2.line(image, (x, 405), (x, 425), (25, 25, 25), 2)
    calibration = ScaleDetector().detect(image, method="ruler", lesion_mask=mask)
    assert not calibration.calibration_valid
    assert calibration.pixels_per_mm is None
    assert "disagree" in calibration.validation_reason


@pytest.mark.parametrize("interval", [None, 0, -1, float("nan"), float("inf")])
def test_unconfigured_or_invalid_interval_cannot_calibrate(interval):
    image, mask = ruler_image()
    calibration = ScaleDetector().detect(
        image, method="ruler", lesion_mask=mask, ruler_tick_interval_mm=interval,
    )
    assert not calibration.calibration_valid
    assert calibration.pixels_per_mm is None


def test_device_interval_is_separate_from_coin_diameter():
    image, mask = ruler_image()
    calibration = ScaleDetector().detect(
        image, lesion_mask=mask, known_diameter_mm=20, ruler_tick_interval_mm=0.5,
    )
    assert calibration.calibration_valid, calibration.validation_reason
    assert calibration.pixels_per_mm == pytest.approx(48, rel=0.03)


def test_resized_segmentation_is_measured_in_original_image_coordinates():
    image = np.zeros((800, 1200, 3), dtype=np.uint8)
    small_mask = np.zeros((200, 300), dtype=np.uint8)
    small_mask[75:126, 110:191] = 1
    expected_mask = cv2.resize(small_mask, (1200, 800), interpolation=cv2.INTER_NEAREST)
    expected = extract_lesion_measurements(image, expected_mask, pixels_per_mm=40)
    actual = extract_lesion_measurements(image, small_mask, pixels_per_mm=40)
    assert actual["diameter_mm"] == expected["diameter_mm"]
    assert actual["area_mm2"] == expected["area_mm2"]
    assert actual["feret_endpoints_px"] == expected["feret_endpoints_px"]


def test_disabled_and_manual_calibration_remain_available():
    image, mask = ruler_image()
    assert not ScaleDetector().detect(image, method="none").calibration_valid
    calibration = ScaleDetector().detect(image, method="manual", known_object_px=100, known_object_mm=5)
    assert calibration.pixels_per_mm == 20
    assert calibration.calibration_valid

