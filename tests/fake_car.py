"""A car without ROS or a simulator: sensors set by the test, commands kept."""

import math
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from controller import Controller
from vision import Detection

FRAME = 1 / 60


def marker(marker_id, side, kind=cv.aruco.DICT_5X5_250):
    make = getattr(cv.aruco, "generateImageMarker", None) or cv.aruco.drawMarker
    return make(cv.aruco.getPredefinedDictionary(kind), marker_id, side)


class Car:
    """The parts of rc that racecar_modules uses. pass_() is one pass of update()."""

    def __init__(self, frame=FRAME):
        self.frame = frame
        self.image = np.full((480, 640, 3), 190, np.uint8)
        self.samples = np.full(1080, 300.0, np.float32)
        self.samples.flags.writeable = False
        self.detections = []
        self.mps = 0.0
        self.yaw_rate = 0.0
        self.pressed = set()
        self.sent = None
        self.max_speed = 0.25
        self.pictures = 0
        self.camera = SimpleNamespace(get_color_image_no_copy=self._picture)
        self.lidar = SimpleNamespace(get_samples=lambda: self.samples)
        self.vision = SimpleNamespace(get_detections=lambda: self.detections)
        self.physics = SimpleNamespace(
            get_encoder_speed=lambda: self.mps,
            get_angular_velocity=lambda: np.array([0, 0, self.yaw_rate]),
        )
        self.controller = SimpleNamespace(
            Button=Controller.Button, was_pressed=lambda button: button in self.pressed
        )
        self.drive = SimpleNamespace(
            set_speed_angle=self._drive,
            set_max_speed=lambda v: setattr(self, "max_speed", v),
            get_max_speed=lambda: self.max_speed,
        )

    def _picture(self):
        self.pictures += 1
        return self.image

    def _drive(self, speed, angle):
        assert -1 <= speed <= 1 and -1 <= angle <= 1
        self.sent = (speed, angle)

    def get_delta_time(self):
        return self.frame

    # -- the world --

    def see(self, line=None, marker_at=None, side=0, marker_id=7, kind=cv.aruco.DICT_5X5_250):
        """Show a blue line at a column, and a marker with its center at a column."""
        self.image = np.full((480, 640, 3), 190, np.uint8)
        if line is not None:
            self.image[300:, line - 20 : line + 20] = (255, 80, 0)
        if marker_at is not None:
            x, y, half = marker_at, 150, side // 2
            self.image[y - half - 15 : y + half + 15, x - half - 15 : x + half + 15] = 255
            card = marker(marker_id, side, kind)
            self.image[y - half : y - half + side, x - half : x - half + side] = card[:, :, None]

    def near(self, meters, behind=False):
        """Put something in the car's path, ahead of the lidar or behind it."""
        samples = np.full(1080, 300.0, np.float32)
        at = 540 if behind else 0
        for k in range(-5, 6):
            samples[(at + k) % 1080] = meters * 100 / math.cos(math.radians(k / 3))
        samples.flags.writeable = False
        self.samples = samples

    def detect(self, name, side, x=320, score=0.9):
        self.detections = [Detection(name, score, (x, 240, side, side))]
