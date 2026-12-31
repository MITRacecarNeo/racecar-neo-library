"""A car without ROS or a simulator: sensors set by the test, commands kept."""

import math
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from controller import Controller
from nav import Nav
from vision import Detection

FRAME = 1 / 60


class FakeNav(Nav):
    """rc.nav whose status the test sets; it keeps what was asked."""

    def __init__(self):
        self.status, self.number, self.asked, self.free = Nav.IDLE, 0, [], True

    def follow(self, points, speed=None):
        self.asked.append((points, speed))
        if self.free:
            self.status, self.number = Nav.NAVIGATING, 0
        return self.free

    def cancel(self):
        self.asked.append("cancel")
        self.status = Nav.CANCELED

    def get_status(self):
        return self.status

    def is_active(self):
        return self.status in (Nav.NAVIGATING, Nav.WAITING, Nav.LOST, Nav.PAUSED)

    def get_waypoint(self):
        return self.number

    go_to = move = run_mission = get_missions = get_distance_left = get_path = wait = (
        None
    )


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
        self.held = set()
        self.sticks = [(0, 0), (0, 0)]
        self.triggers = [0, 0]
        self.sent = None
        self.max_speed = 0.25
        self.pictures = 0
        self.nav = FakeNav()
        self.place, self.localized, self.map = (0.0, 0.0, 0.0), True, "hall"
        self.slam = SimpleNamespace(
            is_localized=lambda: self.localized,
            get_pose_async=lambda: self.place,
            get_map_name=lambda: self.map,
        )
        self.camera = SimpleNamespace(
            get_color_image_no_copy=self._picture,
            get_depth_image=lambda: np.full((480, 640), 100.0, np.float32),
        )
        self.lidar = SimpleNamespace(get_samples=lambda: self.samples)
        self.vision = SimpleNamespace(get_detections=lambda: self.detections)
        self.physics = SimpleNamespace(
            get_encoder_speed=lambda: self.mps,
            get_angular_velocity=lambda: np.array([0, 0, self.yaw_rate]),
        )
        self.controller = SimpleNamespace(
            Button=Controller.Button,
            Joystick=Controller.Joystick,
            Trigger=Controller.Trigger,
            was_pressed=lambda button: button in self.pressed,
            is_down=lambda button: button in self.held,
            get_joystick=lambda stick: self.sticks[stick],
            get_trigger=lambda trigger: self.triggers[trigger],
        )
        self.texts, self.frames, self.released = [], [], 0
        self.display = SimpleNamespace(show_text=self.texts.append)
        self.led = SimpleNamespace(_show_once=self.frames.append, _release=self._release)
        self.drive = SimpleNamespace(
            set_speed_angle=self._drive,
            set_max_speed=lambda v: setattr(self, "max_speed", v),
            get_max_speed=lambda: self.max_speed,
        )

    def _picture(self):
        self.pictures += 1
        return self.image

    def _release(self):
        self.released += 1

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
