"""
Copyright MIT
GNU General Public License v3.0

BWSI Autonomous RACECAR Course
Racecar Neo LTS

File Name: racecar_modules.py
File Description: The behaviors and transitions of the RACECAR Neo Modules app as
functions, for a program made of states. The app's Code button writes programs
that use them.

A program keeps the name of its state in a variable. Each update() calls
begin() first, then one behavior, then asks the questions that end the state::

    import racecar_core
    import racecar_modules as modules

    rc = racecar_core.create_racecar()
    state = ""

    def start():
        global state
        state = "Follow Line"
        modules.restart()

    def update():
        global state
        modules.begin(rc, state)

        if state == "Follow Line":
            modules.line_follow(speed=0.6, h_low=95, h_high=125, s_low=100)
            if modules.line_lost(2):
                state = "Wait"

        elif state == "Wait":
            modules.stop()

Times, distances and turns count from the moment the state started. Sizes are in
pixels: the side of a square as large as the target, in a 640 x 480 picture.
"""

import math
import sys
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

import racecar_behaviors as behaviors
import racecar_utils as rc_utils

MARKER_TYPES = tuple(behaviors.MARKER_TYPES)
WALL_MODES = {"static": behaviors.STATIC, "dynamic": behaviors.DYNAMIC}

_PICTURE_SEC = 1 / behaviors.LINE_RATE_HZ  # between two pictures searched
_SCAN_SEC = 0.1  # between two scans used; the car's lidar sends 7 a second
_STILL_MPS = 0.05  # slower than this is standing
_PICTURE_AREA = 640 * 480
_FULL_THROTTLE_MPS = 4.0  # what Wall Follow's speed_kp takes full throttle for
_SCAN_RANGE_M = 12.0
# The car around its lidar, in meters.
_HALF_CLEAR = 0.21  # half the car's width plus margin
_LIDAR_TO_FRONT = 0.049  # from the lidar to the front bumper
_LIDAR_TO_REAR = 0.298  # from the lidar back to the car's rear end
_BODY_MARGIN = 0.04  # closer behind the rear end than this is the car itself
_MIN_POINTS = 3  # points that make an obstacle; one or two are noise

# Waypoint Follow.
_NAV_RETRY_SEC = 0.5  # between two tries to start it
_NAV_REST_SEC = 1.0  # the car stands this long at each safety stop
_NAV_HELD_SEC = 15.0  # held this long without getting on, a waypoint is out of reach
_NAV_FREE_SEC = 2.0  # driving this long is getting on
_MAP_SEC = 2.0  # the name of the loaded map arrives within this

# Actions.
_TEXT_SEC = 1.0  # the car drops a text it has not heard for 6 s
_LED_SEC = 0.03  # between two frames of a pattern
_GONE_SEC = 0.5  # without begin() for this long the program was stopped
_IMAGES = ("color", "depth", "lidar")

_LINE = {
    "h_low": 0, "h_high": 179, "s_low": 0, "s_high": 255, "v_low": 0, "v_high": 255,
    "crop_top": 0.6, "crop_bottom": 1.0, "min_area": 30,
}
_MARKER = {"marker_id": None, "marker_type": "5x5"}
_OBJECT = {"target_class": None, "score_threshold": 0.5}
_BUTTONS = {name: name for name in "ABXY"}


class _Picture:
    """A camera picture; each search in it runs once, whoever asks."""

    def __init__(self, image: Any, number: int) -> None:
        self.image = image
        self.number = number
        self.size = (image.shape[1], image.shape[0])
        self.found: dict = {}

    def once(self, key: Any, search: Callable[[], Any]) -> Any:
        if key not in self.found:
            self.found[key] = search()
        return self.found[key]


class _Program:
    """What the functions remember between two calls of update()."""

    def __init__(self) -> None:
        self.rc: Any = None
        self.safety_stop = 0.0
        self.map: Optional[str] = None
        self.map_said = False
        self.navigates = False  # rc.nav drives for waypoint_follow()
        self.text = ""  # on the dot matrix
        self.text_at = -math.inf
        self.asked: set = set()  # the displays used in this pass
        self.lit = False  # a pattern is on the LED strip
        self.exits: dict = {}  # the pictures to save at the end of the state
        self.actions: Any = None  # the driver's helper; False without one
        self.warned = ""
        self.began_at = -math.inf  # the last begin(), on the computer's clock
        self.reset()

    def reset(self) -> None:
        self.state: Optional[str] = None
        self.clock = 0.0
        self.speed = 0.0  # m/s, from the encoder
        self.command = (0.0, 0.0)
        self.blocked = False
        self.picture: Optional[_Picture] = None
        self.picture_at = -math.inf
        self.samples: Any = None
        self.scan: Optional[behaviors.Scan] = None
        self.scan_number = 0
        self.scan_at = -math.inf
        self.near: Optional[tuple] = None
        self.enter(None)

    def enter(self, state: Optional[str]) -> None:
        exits, self.exits = self.exits, {}
        if time.monotonic() - self.began_at < _GONE_SEC:
            for image, dataset in exits:
                self.capture(image, dataset)
        self.led_from = 0.0  # when the pattern began, in seconds of the state
        self.led_at = -math.inf
        self.pattern: Any = None
        self.navigates, navigated = False, self.navigates
        if navigated:
            self.rc.nav.cancel()
        self.state = state
        self.blocked = False
        self.seconds = 0.0
        self.meters = 0.0
        self.degrees = 0.0  # positive to the right
        self.still = 0.0  # seconds without movement while told to drive
        self.dt = 0.0
        self.follower: Any = None
        self.used = -1  # the last picture or scan the follower took
        self.ready = False
        self.follows: dict = {}  # what the behavior follows, for the lost questions
        self.memory: dict = {}  # of the questions
        self.steps: list = []
        self.step = 0
        self.left = 0.0
        self.waypoint = 0
        self.first = 0  # the point its drive started at
        self.ended = ""  # how waypoint_follow() ended: finished or unreachable
        self.next_try = 0.0
        self.held_since: Optional[float] = None
        self.free_since: Optional[float] = None

    # -- sensors --

    def look(self) -> Optional[_Picture]:
        """Return the picture to search, a new one LINE_RATE_HZ times a second."""
        if self.picture is None or self.clock - self.picture_at >= _PICTURE_SEC - 1e-6:
            image = self.rc.camera.get_color_image_no_copy()
            if image is not None:
                number = self.picture.number + 1 if self.picture else 0
                self.picture, self.picture_at = _Picture(image, number), self.clock
        return self.picture

    def measure(self) -> tuple:
        """Return the free meters (ahead, behind) from the car's bumpers; None is clear."""
        if self.near is None:
            samples = self._samples()
            # A sample of 0 is no reading: nothing there.
            angles = np.arange(len(samples)) * (2 * math.pi / max(1, len(samples)))
            seen = samples > 0
            forward = (samples * np.cos(angles))[seen]
            aside = (samples * np.sin(angles))[seen]
            path = forward[np.abs(aside) < _HALF_CLEAR]
            # What stands beside the car, behind the line of its front bumper, does not count.
            ahead, behind = path - _LIDAR_TO_FRONT, -path - _LIDAR_TO_REAR
            self.near = (
                self._nearest(ahead[ahead > 0]), self._nearest(behind[behind > _BODY_MARGIN])
            )
        return self.near

    @staticmethod
    def _nearest(distances: np.ndarray) -> Optional[float]:
        near = np.sort(distances)
        return float(near[_MIN_POINTS - 1]) if len(near) >= _MIN_POINTS else None

    def _samples(self) -> np.ndarray:
        """Return the lidar samples in meters, clockwise from the nose."""
        return np.array(self.rc.lidar.get_samples(), dtype=np.float64) / 100

    def look_around(self) -> bool:
        """Take the newest scan for Wall Follow; return whether there is one."""
        if self.clock - self.scan_at >= _SCAN_SEC - 1e-6:
            samples = self._samples()
            if len(samples) and not np.array_equal(samples, self.samples):
                self.samples, self.scan_at = samples, self.clock
                self.scan_number += 1
                # Counterclockwise from the nose, as a Scan is read.
                ranges = np.roll(samples[::-1], 1).tolist()
                turn = 2 * math.pi / len(ranges)
                self.scan = behaviors.Scan(ranges, 0.0, turn, 0.0, _SCAN_RANGE_M, 0.0)
        return self.scan is not None

    def closer(self, distance: float) -> bool:
        """Return whether something is this near, on the side the car drives toward."""
        back = self.speed < 0 if self.navigates else self.command[0] < 0
        near = self.measure()[1 if back else 0]
        return near is not None and near < distance

    # -- actions --

    def helper(self, what: str) -> Any:
        """Return the driver's helper for pictures and recordings, None without one."""
        if self.actions is None:
            self.actions = False
            if "racecar_core_sim" not in sys.modules:
                try:
                    from racecar_neo_ros2_driver import program_actions

                    name = program_actions.name_of(sys.argv[0])
                    self.actions = program_actions.ProgramActions(name)
                except ImportError:
                    pass
            if not self.actions:
                rc_utils.print_warning(f">> {what}() works on the car only.")
        return self.actions or None

    def capture(self, image: str, dataset: Optional[str]) -> None:
        actions = self.helper("capture_image")
        if actions is None:
            return
        if image == "color":
            data = self.rc.camera.get_color_image_no_copy()
        elif image == "depth":
            data = self.rc.camera.get_depth_image()
        else:
            data = self.rc.lidar.get_samples()
        actions.capture(image, data, dataset)

    def begin_actions(self) -> None:
        """Give back a display the last pass did not use, and tell of a problem once."""
        if self.text and "text" not in self.asked:
            self.text = ""
            self.rc.display.show_text("")
        if self.lit and "led" not in self.asked:
            self.lit = False
            self.rc.led._release()
        self.asked.clear()
        self.began_at = time.monotonic()
        if self.actions:
            self.actions.alive()
            if self.actions.problem != self.warned:
                self.warned = self.actions.problem
                if self.warned:
                    rc_utils.print_warning(f">> {self.warned}")

    # -- the map --

    def on_map(self) -> bool:
        """Return whether the loaded map is the program's; say once when it is not."""
        if self.map is None or self.rc.slam.get_map_name() == self.map:
            self.map_said = False
            return True
        if not self.map_said and self.seconds >= _MAP_SEC:
            print(f">> Load the map {self.map}.")
            self.map_said = True
        return False

    def navigate(
        self, points: Sequence[Sequence[Optional[float]]], speed: float
    ) -> None:
        """Have rc.nav drive the points, with the safety stop of the other behaviors."""
        nav = self.rc.nav
        self.command, self.still = (0.0, 0.0), 0.0
        if not self.navigates:
            self.blocked = self.blocked and self.seconds < self.next_try
            self.rc.drive.set_speed_angle(0.0, 0.0)
            if speed <= 0 or self.seconds < self.next_try or not self.on_map():
                return
            self.next_try = self.seconds + _NAV_RETRY_SEC
            mps = behaviors.SLOWEST_MPS + speed * self.rc.drive.get_max_speed() * 0.5
            self.navigates = nav.follow(points[self.waypoint :], round(mps, 2))
            self.first = self.waypoint
            return
        status = nav.get_status()
        self.waypoint = self.first + nav.get_waypoint()
        if not nav.is_active():
            self.navigates = False
            self.ended = "finished" if status == nav.ARRIVED else "unreachable"
            return
        moving = abs(self.speed) >= _STILL_MPS
        if not moving:
            self.free_since = None
            self.still += self.dt if status == nav.NAVIGATING else 0.0
            return
        room = behaviors.room_at(self.speed, self.speed < 0)
        near = self.measure()[1 if self.speed < 0 else 0]
        if self.safety_stop > 0 and near is not None and near < self.safety_stop + room:
            nav.cancel()
            self.navigates, self.blocked, self.free_since = False, True, None
            self.next_try = self.seconds + _NAV_REST_SEC
            self.held_since = (
                self.seconds if self.held_since is None else self.held_since
            )
        elif self.free_since is None:
            self.free_since = self.seconds
        elif self.seconds - self.free_since >= _NAV_FREE_SEC:
            self.held_since = None

    # -- the car --

    def drive(self, speed: float, angle: float, ready: bool = True) -> None:
        if not ready:  # no data in this state so far: the last command stays
            speed, angle = self.command
        self.command = (behaviors.clamp(speed, -1, 1), behaviors.clamp(angle, -1, 1))
        speed, angle = self.command
        moving = abs(self.speed) >= _STILL_MPS
        self.still = 0.0 if speed == 0 or moving else self.still + self.dt
        room = behaviors.stopping_room(speed * self.rc.drive.get_max_speed(), self.speed)
        self.blocked = (
            speed != 0 and self.safety_stop > 0 and self.closer(self.safety_stop + room)
        )
        self.rc.drive.set_speed_angle(0.0 if self.blocked else speed, angle)


_program = _Program()


def _running() -> _Program:
    if _program.rc is None:
        raise RuntimeError("Call modules.begin(rc, state) at the top of update().")
    return _program


# -- the program --


def begin(rc: Any, state: str) -> None:
    """
    Starts one pass of the program. Call it at the top of update().

    Args:
        rc: The racecar, from racecar_core.create_racecar().
        state: The name of the running state. When it changes, every time,
            distance and turn of the state starts from 0.
    """
    p = _program
    p.rc = rc
    dt = float(rc.get_delta_time())
    p.clock += dt
    p.near = None
    p.speed = float(rc.physics.get_encoder_speed())
    if state != p.state:
        p.enter(state)
        p.begin_actions()
        return
    p.begin_actions()
    p.dt = dt
    p.seconds += dt
    p.meters += abs(p.speed) * dt
    # Positive to the left in the library, to the right here.
    p.degrees -= math.degrees(float(rc.physics.get_angular_velocity()[2])) * dt


def restart() -> None:
    """
    Starts the state again: its times, distances and turns begin at 0.

    Call it in start(), and where a state goes back to itself.
    """
    _program.reset()


def set_safety_stop(distance: float) -> None:
    """
    Sets the gap the car leaves to anything in its path when it has to wait.

    The car stops earlier the faster it drives, so that the gap is left once it
    stands. What stands beside the car does not count.

    Args:
        distance: Meters from the bumper. 0 turns the safety stop off, as it is
            until this is called.
    """
    _program.safety_stop = max(0.0, float(distance))


def set_map(name: str) -> None:
    """
    Names the map the program's waypoints are on. With another map or none
    loaded, waypoint_follow() stands still and at_waypoint() is False.
    """
    _program.map = str(name)


# -- behaviors --


def _gains(speed: float, **settings: Any) -> dict:
    return {
        "speed": behaviors.clamp(speed, 0, 1),
        "process_width": 320,
        "max_mps": _FULL_THROTTLE_MPS,
        "stop_distance": 0.0,
        **settings,
    }


def _line_settings(settings: dict) -> dict:
    p = _gains(0, angle_kp=0, angle_kd=0, speed_kp=0) | settings
    behaviors.clean_line(p)
    return p


def _marker_type(name: str) -> str:
    if name not in MARKER_TYPES:
        raise ValueError(f'marker_type is "{name}". Use {" or ".join(MARKER_TYPES)}.')
    return name


def _markers(picture: _Picture, marker_type: str) -> list:
    name = _marker_type(marker_type)
    return picture.once(name, lambda: behaviors.find_markers(picture.image, name))


def _pick_marker(picture: _Picture, settings: dict) -> Optional[dict]:
    wanted = settings["marker_id"]
    target = {"target_marker": "" if wanted is None else str(int(wanted))}
    return behaviors.pick_marker(_markers(picture, settings["marker_type"]), target)


def _pick_object(picture: _Picture, settings: dict) -> Optional[dict]:
    def read() -> list:
        return [
            {
                "cx": d.bbox[0], "cy": d.bbox[1], "w": d.bbox[2], "h": d.bbox[3],
                "score": d.score, "label": d.class_id,
            }
            for d in _program.rc.vision.get_detections()
        ]

    kept = {
        "target_class": settings["target_class"] or "",
        "score_threshold": settings["score_threshold"],
        "max_detections": int(settings.get("max_detections", 100)),
    }
    return behaviors.pick_object(picture.once("objects", read), kept)[1]


def line_follow(
    speed: float = 1,
    h_low: int = 0,
    h_high: int = 179,
    s_low: int = 0,
    s_high: int = 255,
    v_low: int = 0,
    v_high: int = 255,
    crop_top: float = 0.6,
    crop_bottom: float = 1,
    min_area: int = 30,
    angle_kp: float = 1,
    angle_kd: float = 0,
    speed_kp: float = 0,
) -> None:
    """
    Follows a line of a color. Without a line in view the last command stays.

    Args:
        speed: Share of the max speed, 0 to 1.
        h_low, h_high: Hue of the line, 0 to 179. A low above the high wraps
            through 0, for red.
        s_low, s_high: Saturation, 0 to 255.
        v_low, v_high: Value (brightness), 0 to 255.
        crop_top, crop_bottom: Edges of the crop area, 0 (top) to 1 (bottom).
        min_area: Smallest contour that counts, in pixels of a 320 x 240 picture.
        angle_kp, angle_kd: Steering gains on the line's offset, -1 to 1.
        speed_kp: Slows the car as the line leaves the center. 0: constant speed.
    """
    p = _running()
    color = {
        "h_low": h_low, "h_high": h_high, "s_low": s_low, "s_high": s_high,
        "v_low": v_low, "v_high": v_high,
        "crop_top": crop_top, "crop_bottom": crop_bottom, "min_area": min_area,
    }
    p.follows["line"] = color
    settings = _gains(speed, angle_kp=angle_kp, angle_kd=angle_kd, speed_kp=speed_kp) | color
    behaviors.clean_line(settings)
    if not isinstance(p.follower, behaviors.LineFollower):
        p.follower = behaviors.LineFollower()
    picture = p.look()
    if picture is not None and picture.number != p.used:
        p.used = picture.number
        p.follower.look(picture.image, settings)
        p.ready = p.ready or p.follower.found
    p.drive(p.follower.speed, p.follower.steer, p.ready)


def wall_follow(
    speed: float = 1,
    mode: str = "dynamic",
    kp: float = 0.5,
    kd: float = 4,
    speed_kp: float = 0,
    speed_kd: float = 0,
    window: float = 10,
    lookahead: float = 3,
    look_angle: float = 55,
    width: float = 80,
    side_weight: float = 0,
) -> None:
    """
    Drives between walls, by the lidar.

    Args:
        speed: Share of the max speed, 0 to 1.
        mode: "static" keeps the same distance to both walls. "dynamic" steers
            toward the most open heading.
        kp, kd: Steering gains.
        speed_kp, speed_kd: Gains of the speed correction by the encoder. 0: off.
        window: Averaging window of a measured distance, in degrees.
        lookahead: The farthest distance that counts, in meters.
        look_angle: static: where the walls are measured, in degrees off the nose.
        width: dynamic: the headings searched, in degrees either side of the nose.
        side_weight: dynamic: preference for the right in meters per degree.
            Negative prefers the left.
    """
    p = _running()
    if mode not in WALL_MODES:
        raise ValueError(f'mode is "{mode}". Use {" or ".join(WALL_MODES)}.')
    top = p.rc.drive.get_max_speed()
    settings = _gains(
        speed, mode=WALL_MODES[mode], kp=kp, kd=kd, speed_kp=speed_kp, speed_kd=speed_kd,
        window=window, lookahead=lookahead, look_angle=look_angle, width=width,
        side_weight=side_weight,
    )
    # The speed correction works in full throttle; rc.drive takes a share of the max speed.
    settings["speed"] *= top
    if not isinstance(p.follower, behaviors.WallFollower):
        p.follower = behaviors.WallFollower()
    if p.look_around() and p.scan_number != p.used:
        p.used = p.scan_number
        p.follower.look(p.scan, settings, p.speed)
        p.ready = True
    p.drive(p.follower.speed / top if top else 0.0, p.follower.steer, p.ready)


def _follow_target(
    pick: Callable[[_Picture], Optional[dict]], settings: dict, stop_size: float
) -> None:
    p = _running()
    settings["safety_area"] = stop_size * stop_size / _PICTURE_AREA
    behaviors.clean_target(settings, 0.001)
    if not isinstance(p.follower, behaviors.TargetFollower):
        p.follower = behaviors.TargetFollower()
    f, picture = p.follower, p.look()
    if picture is not None and picture.number != p.used:
        p.used = picture.number
        f.see(pick(picture), picture.size, settings, p.clock)
        p.ready = True
    if p.blocked:
        f.speed = 0.0  # rises again from a stand
    f.drive(f.situation(settings, p.clock), settings, p.dt)
    p.drive(f.speed, f.steer, p.ready)


def marker_follow(
    speed: float = 1,
    marker_type: str = "5x5",
    marker_id: Optional[int] = None,
    angle_kp: float = 1,
    angle_kd: float = 0.1,
    speed_kp: float = 1,
    stop_size: float = 100,
    target_hold: float = 0.7,
) -> None:
    """
    Follows an AR marker and stops when it is large enough.

    Args:
        speed: Share of the max speed, 0 to 1.
        marker_type: "5x5", as on the real car's markers, or "6x6", as in the
            simulator.
        marker_id: The marker to follow. None: the largest one.
        angle_kp, angle_kd: Steering gains on the marker's offset, -1 to 1.
        speed_kp: Slows the car as the marker gets larger. 0: constant speed.
        stop_size: The size where the car stops, in pixels.
        target_hold: Seconds the last command is kept after the marker is lost.
    """
    p = _running()
    marker = {"marker_id": marker_id, "marker_type": marker_type}
    p.follows["marker"] = marker
    settings = _gains(
        speed, angle_kp=angle_kp, angle_kd=angle_kd, speed_kp=speed_kp, target_hold=target_hold
    )
    _follow_target(lambda picture: _pick_marker(picture, marker), settings, stop_size)


def car_follow(
    speed: float = 1,
    target_class: Optional[str] = None,
    score_threshold: float = 0.5,
    max_detections: int = 5,
    angle_kp: float = 1,
    angle_kd: float = 0.1,
    speed_kp: float = 1,
    stop_size: float = 215,
    target_hold: float = 0.7,
) -> None:
    """
    Follows an object found by the detection model and stops when it is large enough.

    Args:
        speed: Share of the max speed, 0 to 1.
        target_class: The class to follow, such as "car". None: every class.
        score_threshold: Lowest score that counts, 0 to 1.
        max_detections: How many of the best-scoring detections count.
        angle_kp, angle_kd: Steering gains on the object's offset, -1 to 1.
        speed_kp: Slows the car as the object gets larger. 0: constant speed.
        stop_size: The size where the car stops, in pixels.
        target_hold: Seconds the last command is kept after the object is lost.

    Note:
        The simulator has no detections: there the car stands.
    """
    p = _running()
    wanted = {"target_class": target_class, "score_threshold": score_threshold}
    p.follows["object"] = wanted
    settings = _gains(
        speed, angle_kp=angle_kp, angle_kd=angle_kd, speed_kp=speed_kp, target_hold=target_hold
    )
    kept = {**wanted, "max_detections": max_detections}
    _follow_target(lambda picture: _pick_object(picture, kept), settings, stop_size)


def waypoint_follow(
    points: Sequence[Sequence[Optional[float]]], speed: float = 1
) -> None:
    """
    Drives through points on the loaded map with rc.nav, around what is in the way.

    waypoints_finished() is True after the last point, waypoint_unreachable()
    when the car found no way to one. While the car does not know its place on
    the map it stands, and goes on once it does.

    Args:
        points: One [x, y], [x, y, heading] or [x, y, heading, radius] per point:
            meters on the map, degrees (None: any heading) and the distance in
            meters that counts as reached, 0.25 to 3.
        speed: Share of the max speed, 0 to 1.

    Note:
        The simulator has no navigation: there the car stands.
    """
    p = _running()
    if not p.ended:
        p.navigate(points, behaviors.clamp(speed, 0, 1))
    else:
        p.drive(0, 0)


def instruction_follow(steps: Sequence[Sequence[float]], speed: float = 1) -> None:
    """
    Runs drive steps one after the other, then stands. The safety stop holds them.

    Args:
        steps: The steps, each [seconds, speed, angle]. Speed and angle are from
            -1 to 1, as in rc.drive.set_speed_angle.
        speed: Scales the speed of every step, 0 to 1.

    Example::

        # Forward for 2 seconds, then a right turn for 1 second
        modules.instruction_follow([[2, 0.5, 0], [1, 0.5, 1]])
    """
    p = _running()
    queue = [tuple(step) for step in steps if step[0] > 0]
    if queue != p.steps:
        p.steps, p.step = queue, 0
        p.left = queue[0][0] if queue else 0.0
    elif not p.blocked:
        p.left -= p.dt
        while p.step < len(queue) and p.left <= 1e-9:
            p.step += 1
            p.left += queue[p.step][0] if p.step < len(queue) else 0.0
    p.follows["steps"] = True
    step = queue[p.step] if p.step < len(queue) else (0.0, 0.0, 0.0)
    p.drive(step[1] * behaviors.clamp(speed, 0, 1), step[2])


def manual_drive(
    speed: float = 1,
    forward: str = "left_stick_up",
    backward: str = "left_stick_down",
    left: str = "right_stick_left",
    right: str = "right_stick_right",
) -> None:
    """
    Drives by the controller. RB stays held, as in every other state.

    Args:
        speed: Share of the max speed, 0 to 1.
        forward, backward, left, right: What moves the car that way:
            "left_stick_up", "left_stick_down", "left_stick_left",
            "left_stick_right", the same with "right_stick",
            "left_trigger", "right_trigger", "A", "B", "X", "Y",
            "left_stick_button" or "right_stick_button". A stick or trigger
            moved halfway drives at half the speed; a button at the whole.

    Example::

        # The triggers for the speed, the left stick for the steering
        modules.manual_drive(
            forward="right_trigger", backward="left_trigger",
            left="left_stick_left", right="left_stick_right",
        )
    """
    p = _running()
    ways = {"forward": forward, "backward": backward, "left": left, "right": right}
    for way, control in ways.items():
        if control not in behaviors.CONTROLS:
            names = ", ".join(behaviors.CONTROLS)
            raise ValueError(f'{way} is "{control}". Use one of {names}.')
    c = p.rc.controller
    held = {**_BUTTONS, "left_stick_button": "LJOY", "right_stick_button": "RJOY"}
    hands = behaviors.Hands(
        c.get_joystick(c.Joystick.LEFT),
        c.get_joystick(c.Joystick.RIGHT),
        c.get_trigger(c.Trigger.LEFT),
        c.get_trigger(c.Trigger.RIGHT),
        frozenset(name for name, key in held.items() if c.is_down(c.Button[key])),
    )
    p.drive(*behaviors.hand_drive(hands, {**ways, "speed": behaviors.clamp(speed, 0, 1)}))


def stop() -> None:
    """Stands still with the wheels straight."""
    _running().drive(0.0, 0.0)


# -- actions, called in each pass beside the behavior --


def show_text(text: str) -> None:
    """
    Shows text on the dot matrix while the state runs. Long text scrolls.

    Example::

        if state == "Follow Line":
            modules.line_follow(speed=0.6)
            modules.show_text("Line")
    """
    p = _running()
    text = str(text)
    p.asked.add("text")
    if text != p.text or p.clock - p.text_at >= _TEXT_SEC:
        p.text, p.text_at = text, p.clock
        p.rc.display.show_text(text)


def led_pattern(
    pattern: str = "solid", color: str = "#00a0ff", speed: float = 1
) -> None:
    """
    Plays a pattern on the LED strip while the state runs.

    Args:
        pattern: "solid", "blink", "breathe", "chase" (a light runs around the
            car) or "rainbow".
        color: Red, green and blue as "#rrggbb". A rainbow has its own colors.
        speed: Repeats per second, 0.1 to 3.
    """
    p = _running()
    if pattern not in behaviors.LED_PATTERNS:
        names = ", ".join(behaviors.LED_PATTERNS)
        raise ValueError(f'pattern is "{pattern}". Use one of {names}.')
    p.asked.add("led")
    if pattern != p.pattern:
        p.pattern, p.led_from, p.led_at = pattern, p.seconds, -math.inf
    if p.seconds - p.led_at < _LED_SEC - 1e-6:
        return
    p.led_at, p.lit = p.seconds, True
    hz = behaviors.clamp(speed, *behaviors.LED_HZ)
    try:
        frame = behaviors.led_frame(pattern, color, hz, p.seconds - p.led_from)
    except ValueError:
        raise ValueError(f'color is "{color}". Use one like "#00a0ff".') from None
    p.rc.led._show_once([tuple(frame[i : i + 3]) for i in range(0, len(frame), 3)])


def capture_image(
    image: str = "color", when: str = "enter", dataset: Optional[str] = None
) -> None:
    """
    Saves one picture when the state starts or ends, for Camera Label. It works
    on the car only.

    Args:
        image: "color", "depth" (bright is near) or "lidar" (the scan from
            above: the car in the center, ahead up, 10 m wide).
        when: "enter" or "exit".
        dataset: The dataset in Camera Label. By default it has the name of the
            program's file.
    """
    p = _running()
    if image not in _IMAGES:
        raise ValueError(f'image is "{image}". Use one of {", ".join(_IMAGES)}.')
    if when not in ("enter", "exit"):
        raise ValueError(f'when is "{when}". Use enter or exit.')
    if when == "exit":
        p.exits[image, dataset] = True
        return
    key = ("capture", image, dataset)
    if key not in p.memory:
        p.memory[key] = True
        p.capture(image, dataset)


def record(preset: str) -> None:
    """
    Records the program's run; call it in start(). It works on the car only.

    The recording is paused while RB is released. It ends with
    stop_recording(), with the program, or when START is pressed again.
    Without the recording the program does not start.

    Args:
        preset: The preset of Data Capture, such as "state" or "navigation".
            `racecar log groups` lists them.
    """
    actions = _program.helper("record")
    if actions is None:
        return
    problem = actions.record(str(preset))
    if problem:
        raise RuntimeError(problem)


def stop_recording() -> None:
    """Ends the recording of record()."""
    if _program.actions:
        _program.actions.stop_recording()


# -- questions --


def _target_there(kind: str, settings: dict, size: float = 0) -> Optional[bool]:
    """Return whether a line, marker or object is in the picture; None without a picture."""
    picture = _running().look()
    if picture is None:
        return None
    if kind == "line":
        key = ("line", *settings.values())
        return picture.once(
            key,
            lambda: behaviors.see_line(picture.image, _line_settings(settings)).error is not None,
        )
    pick = _pick_marker if kind == "marker" else _pick_object
    target = pick(picture, settings)
    return target is not None and math.sqrt(target["w"] * target["h"]) >= size


def _lost(kind: str, seconds: float, defaults: dict, given: dict) -> bool:
    p = _running()
    given = {k: v for k, v in given.items() if v is not None}
    settings = defaults | given if given else p.follows.get(kind, defaults)
    there = _target_there(kind, settings)
    key = (kind, *settings.values())
    if there:
        p.memory[key] = p.seconds
    # Counted from the start of the state at the earliest.
    return there is False and p.seconds - p.memory.get(key, 0.0) >= seconds


def marker_seen(
    marker_id: Optional[int] = None, size: float = 80, marker_type: str = "5x5"
) -> bool:
    """
    Returns whether an AR marker of at least a size is in view.

    Args:
        marker_id: The marker to look for. None: every marker.
        size: Smallest size that counts, in pixels.
        marker_type: "5x5", as on the real car's markers, or "6x6", as in the
            simulator.
    """
    return bool(
        _target_there("marker", {"marker_id": marker_id, "marker_type": marker_type}, size)
    )


def object_seen(
    target_class: Optional[str] = None, size: float = 80, score_threshold: float = 0.5
) -> bool:
    """
    Returns whether an object of at least a size is in view.

    Args:
        target_class: The class to look for, such as "car". None: every class.
        size: Smallest size that counts, in pixels.
        score_threshold: Lowest score that counts, 0 to 1.

    Note:
        The simulator has no detections: there the answer is always False.
    """
    settings = {"target_class": target_class, "score_threshold": score_threshold}
    return bool(_target_there("object", settings, size))


def line_seen(
    h_low: int = 0,
    h_high: int = 179,
    s_low: int = 0,
    s_high: int = 255,
    v_low: int = 0,
    v_high: int = 255,
    crop_top: float = 0.6,
    crop_bottom: float = 1,
    min_area: int = 30,
) -> bool:
    """Returns whether a line is in view. The settings are those of line_follow()."""
    return bool(
        _target_there(
            "line",
            {
                "h_low": h_low, "h_high": h_high, "s_low": s_low, "s_high": s_high,
                "v_low": v_low, "v_high": v_high,
                "crop_top": crop_top, "crop_bottom": crop_bottom, "min_area": min_area,
            },
        )
    )


def line_lost(
    seconds: float = 1,
    h_low: Optional[int] = None,
    h_high: Optional[int] = None,
    s_low: Optional[int] = None,
    s_high: Optional[int] = None,
    v_low: Optional[int] = None,
    v_high: Optional[int] = None,
    crop_top: Optional[float] = None,
    crop_bottom: Optional[float] = None,
    min_area: Optional[int] = None,
) -> bool:
    """
    Returns whether the line has been out of view for a time.

    With seconds alone it watches the line that line_follow() follows in this
    state. With settings it looks for a line of its own, as line_seen() does.
    """
    return _lost(
        "line", seconds, _LINE,
        {
            "h_low": h_low, "h_high": h_high, "s_low": s_low, "s_high": s_high,
            "v_low": v_low, "v_high": v_high,
            "crop_top": crop_top, "crop_bottom": crop_bottom, "min_area": min_area,
        },
    )


def marker_lost(
    seconds: float = 1, marker_id: Optional[int] = None, marker_type: Optional[str] = None
) -> bool:
    """
    Returns whether the marker has been out of view for a time.

    With seconds alone it watches the marker that marker_follow() follows in
    this state. With settings it looks for a marker of its own.
    """
    given = {"marker_id": marker_id, "marker_type": marker_type}
    return _lost("marker", seconds, _MARKER, given)


def object_lost(
    seconds: float = 1,
    target_class: Optional[str] = None,
    score_threshold: Optional[float] = None,
) -> bool:
    """
    Returns whether the object has been out of view for a time.

    With seconds alone it watches the object that car_follow() follows in this
    state. With settings it looks for an object of its own.
    """
    given = {"target_class": target_class, "score_threshold": score_threshold}
    return _lost("object", seconds, _OBJECT, given)


def at_waypoint(
    x: float,
    y: float,
    radius: float = 0.5,
    heading: Optional[float] = None,
    tolerance: float = 30,
) -> bool:
    """
    Returns whether the car is at a point on the loaded map.

    Args:
        x, y: The point, in meters.
        radius: How far from it counts, in meters.
        heading: The heading the car must have, in degrees. None: any.
        tolerance: How far off that heading counts, in degrees.
    """
    p = _running()
    pose = (
        p.rc.slam.get_pose_async() if p.rc.slam.is_localized() and p.on_map() else None
    )
    if pose is None or math.hypot(pose[0] - x, pose[1] - y) > radius:
        return False
    return heading is None or abs(math.remainder(pose[2] - heading, 360)) <= tolerance


def waypoints_finished() -> bool:
    """Returns whether waypoint_follow() reached its last point in this state."""
    return _running().ended == "finished"


def waypoint_unreachable() -> bool:
    """Returns whether waypoint_follow() gave up on a point in this state."""
    p = _running()
    held = p.held_since is not None and p.seconds - p.held_since >= _NAV_HELD_SEC
    return held or p.ended == "unreachable"


def localization_lost(seconds: float = 3) -> bool:
    """Returns whether the car has not known its place on the map for a time."""
    p = _running()
    if p.rc.slam.is_localized():
        p.memory.pop("lost", None)
        return False
    return p.seconds - p.memory.setdefault("lost", p.seconds) >= seconds


def localization_found() -> bool:
    """Returns whether the car knows its place on the loaded map."""
    return bool(_running().rc.slam.is_localized())


def safety_stopped(distance: float = 0.8) -> bool:
    """Returns whether something is within a distance (m) of the bumper it drives toward."""
    return _running().closer(distance)


def path_clear(distance: float = 1, seconds: float = 1) -> bool:
    """Returns whether nothing has been within a distance (m) of the path for a time."""
    p, key = _running(), ("path", distance)
    if p.closer(distance):
        p.memory.pop(key, None)
        return False
    return p.seconds - p.memory.setdefault(key, p.seconds) >= seconds


def time_passed(seconds: float = 3) -> bool:
    """Returns whether the state has run for a time."""
    return _running().seconds >= seconds


def distance_driven(meters: float = 1) -> bool:
    """Returns whether the car has driven a distance in this state, forward or backward."""
    return _running().meters >= meters


def turned(degrees: float = 90, direction: str = "either") -> bool:
    """
    Returns whether the car has turned by an angle in this state.

    Args:
        degrees: The angle.
        direction: "left", "right" or "either".
    """
    now = _running().degrees
    angles = {"left": -now, "right": now, "either": abs(now)}
    if direction not in angles:
        raise ValueError(f'direction is "{direction}". Use {", ".join(angles)}.')
    return angles[direction] >= degrees


def button_pressed(button: str = "A") -> bool:
    """Returns whether A, B, X or Y was just pressed: True once for each press."""
    controller = _running().rc.controller
    if button not in _BUTTONS:
        raise ValueError(f'button is "{button}". Use A, B, X or Y.')
    return bool(controller.was_pressed(controller.Button[button]))


def car_stuck(seconds: float = 1) -> bool:
    """Returns whether the car was told to drive and has not moved for a time."""
    p = _running()
    return p.still > 0 and p.still >= seconds


def steps_finished() -> bool:
    """Returns whether instruction_follow() has no steps left in this state."""
    p = _running()
    return bool(p.follows.get("steps")) and p.step >= len(p.steps)
