"""get_ar_markers must read the marker ids that OpenCV 4 and OpenCV 5 return.

OpenCV 4.x: ArucoDetector.detectMarkers returns ids shaped (N, 1), or None if nothing was found.
OpenCV 5.x: ids are shaped (N,), and an empty (0,) array if nothing was found.
The fake detector below returns each layout, so the test does not depend on the installed OpenCV.
"""

import numpy as np
import pytest

import racecar_utils as rc_utils

# One marker, corners clockwise from the top-left, in OpenCV (x, y) order.
CORNERS = (np.array([[[10, 20], [50, 20], [50, 60], [10, 60]]], np.float32),)


class FakeDetector:
    result = None

    def __init__(self, dictionary, params):
        pass

    def detectMarkers(self, image):
        return FakeDetector.result


@pytest.fixture
def fake_detector(monkeypatch):
    monkeypatch.setattr(rc_utils.cv.aruco, "ArucoDetector", FakeDetector)
    return FakeDetector


@pytest.mark.parametrize("ids", [np.array([[7]], np.int32), np.array([7], np.int32)],
                         ids=["opencv4 (N,1)", "opencv5 (N,)"])
def test_marker_id_is_read_from_either_layout(fake_detector, ids):
    fake_detector.result = (CORNERS, ids, ())
    markers = rc_utils.get_ar_markers(np.zeros((100, 100, 3), np.uint8))
    assert [m.get_id() for m in markers] == [7]
    # (row, col) order
    assert markers[0].get_corners().tolist() == [[20, 10], [20, 50], [60, 50], [60, 10]]


@pytest.mark.parametrize("ids", [None, np.zeros((0,), np.int32)], ids=["opencv4 None", "opencv5 (0,)"])
def test_no_markers_from_either_layout(fake_detector, ids):
    fake_detector.result = ((), ids, ())
    assert rc_utils.get_ar_markers(np.zeros((100, 100, 3), np.uint8)) == []
