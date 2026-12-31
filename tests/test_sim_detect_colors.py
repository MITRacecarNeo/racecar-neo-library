"""RC27-47: rc_utils.detect_colors(image, colors), as course unit 7.1.5 describes it."""

import cv2 as cv
import numpy as np
import pytest

import racecar_utils as rc_utils

BLUE = ((90, 100, 100), (130, 255, 255), "blue")
RED = ((170, 100, 100), (10, 255, 255), "red")
GREEN = ((40, 100, 100), (80, 255, 255), "green")


def marker_image(marker_id=7, border_bgr=(255, 0, 0)):
    """A white 400x400 image with a 6x6 ArUco marker in a coloured frame, as in RacecarSim."""
    image = np.full((400, 400, 3), 255, np.uint8)
    cv.rectangle(image, (110, 110), (289, 289), border_bgr, 20)
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_6X6_250)
    draw = getattr(cv.aruco, "generateImageMarker", None) or cv.aruco.drawMarker
    pattern = draw(dictionary, marker_id, 120)
    image[140:260, 140:260] = cv.cvtColor(pattern, cv.COLOR_GRAY2BGR)
    return image


def test_the_image_has_one_marker():
    markers = rc_utils.get_ar_markers(marker_image())
    assert [m.get_id() for m in markers] == [7]
    assert markers[0].get_color() == "not detected"


def test_detect_colors_finds_and_colours_the_markers():
    image = marker_image()
    markers = rc_utils.detect_colors(image, [RED, BLUE, GREEN])
    assert [m.get_id() for m in markers] == [7]
    assert markers[0].get_color() == "blue"


def test_detect_colors_on_markers_already_found():
    image = marker_image(border_bgr=(0, 0, 255))
    markers = rc_utils.get_ar_markers(image)
    result = rc_utils.detect_colors(image, [BLUE, RED], markers)
    assert result is markers
    assert markers[0].get_color() == "red"


def test_detect_colors_accepts_unnamed_hsv_pairs():
    """Lab templates define colours as (hsv_lower, hsv_upper) pairs without a name."""
    image = marker_image(border_bgr=(0, 255, 0))
    markers = rc_utils.detect_colors(image, [BLUE[:2], GREEN[:2]])
    assert markers[0].get_color() == "color 1"


def test_detect_colors_without_markers_returns_empty_list():
    blank = np.full((100, 100, 3), 255, np.uint8)
    assert rc_utils.detect_colors(blank, [BLUE]) == []


def test_detect_colors_rejects_a_malformed_color():
    with pytest.raises(ValueError, match="hsv_lower, hsv_upper"):
        rc_utils.detect_colors(marker_image(), [((90, 100, 100),)])


def test_marker_method_is_unchanged():
    image = marker_image()
    marker = rc_utils.get_ar_markers(image)[0]
    marker.detect_colors(image, [RED, BLUE])
    assert marker.get_color() == "blue"
