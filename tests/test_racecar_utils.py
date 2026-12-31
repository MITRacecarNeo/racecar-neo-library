"""Inputs that raised an error, or changed the caller's image, in racecar_utils."""

import cv2 as cv
import numpy as np
import pytest

import racecar_utils as rc_utils

NO_SCAN = np.empty(0)


@pytest.mark.parametrize("samples", [720, 1080])
@pytest.mark.parametrize("window", [(359.9, 10), (359, 10), (-0.1, 10), (359.99, 0)])
def test_a_window_that_starts_just_under_360(samples, window):
    scan = np.full(samples, 100.0, np.float32)
    scan[0] = 50
    angle, distance = rc_utils.get_lidar_closest_point(scan, window)
    assert angle == 0 and distance == pytest.approx(49.99, abs=0.01)


def test_windows_away_from_the_nose_are_unchanged():
    scan = np.full(720, 100.0, np.float32)
    scan[360], scan[700] = 30, 20
    assert rc_utils.get_lidar_closest_point(scan, (90, 270))[0] == 180
    assert rc_utils.get_lidar_closest_point(scan, (340, 20))[0] == 350
    assert rc_utils.get_lidar_closest_point(scan)[0] == 350


@pytest.mark.parametrize("window", [(0, 360), (350, 10), (90, 270)])
def test_an_empty_scan_reads_like_a_scan_without_data(window):
    no_data = rc_utils.get_lidar_closest_point(np.zeros(720), window)[1]
    assert rc_utils.get_lidar_closest_point(NO_SCAN, window) == (0.0, pytest.approx(no_data))
    assert rc_utils.get_lidar_average_distance(NO_SCAN, 90) == 0.0


@pytest.mark.parametrize("kernel_size", [1, 3, 5])
def test_closest_pixel_with_and_without_averaging(kernel_size):
    image = np.full((60, 80), 300.0, np.float32)
    image[20:27, 40:47] = 100
    image[23, 43] = 50
    before = image.copy()
    assert rc_utils.get_closest_pixel(image, kernel_size) == (23, 43)
    assert (image == before).all()


def test_colormap_keeps_the_callers_image():
    image = np.linspace(0, 2000, 4800, dtype=np.float32).reshape(60, 80)
    before = image.copy()
    colors = rc_utils.colormap_depth_image(image)
    assert (image == before).all()
    clipped = rc_utils.colormap_depth_image(np.minimum(image, 1000))
    assert colors.shape == (60, 80, 3) and (colors == clipped).all()


def test_the_area_without_a_contour_is_zero():
    assert rc_utils.get_contour_area(None) == 0
    square = np.array([[[0, 0]], [[10, 0]], [[10, 10]], [[0, 10]]], np.int32)
    assert rc_utils.get_contour_area(square) == 100


def marker_image(marker_type, marker_id):
    draw = getattr(cv.aruco, "generateImageMarker", None) or cv.aruco.drawMarker
    image = np.full((400, 400, 3), 255, np.uint8)
    cv.rectangle(image, (110, 110), (289, 289), (255, 0, 0), 20)
    pattern = draw(cv.aruco.getPredefinedDictionary(marker_type), marker_id, 120)
    image[140:260, 140:260] = pattern[:, :, np.newaxis]
    return image


@pytest.mark.parametrize("marker_type", [cv.aruco.DICT_6X6_250, cv.aruco.DICT_5X5_250])
def test_ar_markers_are_found_colored_and_drawn(marker_type):
    image = marker_image(marker_type, 7)
    colors = [((40, 100, 100), (80, 255, 255), "green"), ((90, 100, 100), (130, 255, 255), "blue")]
    (marker,) = rc_utils.get_ar_markers(image, colors, marker_type)
    assert marker.get_id() == 7
    assert marker.get_color() == "blue"
    assert np.allclose(marker.get_corners(), [[140, 140], [140, 259], [259, 259], [259, 140]], atol=2)
    before = image.copy()
    rc_utils.draw_ar_markers(image, [marker])
    assert (image != before).any()


def test_an_image_without_ar_markers():
    assert rc_utils.get_ar_markers(np.full((100, 100, 3), 255, np.uint8)) == []
