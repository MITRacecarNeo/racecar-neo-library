"""
What the driving behaviors see and how they steer, apart from ROS.

Shared by the lab dashboards and Modules, so a behavior drives the same in both.
Needs numpy and OpenCV only. Each behavior has functions that find something
(a line, markers, a target, the open heading) and a class that turns it into a
steering angle and a throttle:

    LineFollower    look(picture)           a color line on the floor
    WallFollower    look(scan)              between walls, or to the open heading
    TargetFollower  see(target), drive()    a marker or a detected object

led_frame() is a pattern on the LED strip. stopping_room() is the space the
safety stop of Modules needs to halt the car. Hands is what the controller's
sticks, triggers and buttons do now, and hand_drive() turns it into a throttle
and a steering angle.

`p` is the behavior's settings, with the names used in the dashboards' yaml
files; clean_line, clean_wall and clean_target put them into range. `steer` is
-1 to 1, positive to the car's right. `speed` is 0 to 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import cv2
import numpy as np


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


# -- the LED strip --

LEDS = 84
LED_PATTERNS = ('solid', 'blink', 'breathe', 'chase', 'rainbow')
LED_HZ = (0.1, 3.0)  # over 3 flashes a second can trigger a seizure
CHASE_PART = 0.25  # of the strip, the length of the light that runs around the car


def led_frame(pattern: str, color: str, hz: float, seconds: float) -> bytes:
    """
    Return the strip's red, green and blue values `seconds` after a pattern began.

    color is '#rrggbb'; hz is how often the pattern repeats in a second.
    """
    rgb = np.array(list(bytes.fromhex(color[1:])))
    if rgb.size != 3:
        raise ValueError(f'not a color: {color}')
    turn = seconds * hz % 1.0
    at = np.arange(LEDS) / LEDS
    if pattern == 'rainbow':
        hue = (((at - turn) % 1.0) * 180).astype(np.uint8)
        full = np.full(LEDS, 255, np.uint8)
        return cv2.cvtColor(np.stack([hue, full, full], 1)[None], cv2.COLOR_HSV2RGB).tobytes()
    light = np.ones(LEDS)
    if pattern == 'blink':
        light *= turn < 0.5
    elif pattern == 'breathe':
        light *= (1 - math.cos(2 * math.pi * turn)) / 2
    elif pattern == 'chase':
        light = np.clip(1 - ((turn - at) % 1.0) / CHASE_PART, 0, 1)
    return np.rint(light[:, None] * rgb).astype(np.uint8).tobytes()


# -- the safety stop --

# (throttle, speed in m/s, meters to a stand) forward and in reverse, measured
# on the reference car (config/calibration_stock.yaml in the driver).
STOPS = ((0.25, 0.625, 0.122), (0.5, 0.756, 0.172), (0.75, 0.906, 0.266), (1.0, 1.053, 0.319))
REVERSE_STOPS = ((0.25, 0.705, 0.227), (0.5, 0.906, 0.304), (1.0, 1.194, 0.431))
SLOWEST_MPS = 0.5  # the car holds no lower speed
SCAN_SEC = 0.14  # between two scans of the car's lidar


def room_at(mps: float, reverse: bool = False) -> float:
    """
    Return the meters the car drives on when it is stopped now, at a speed.

    Until the scan that shows an object arrives, it drives on for up to SCAN_SEC.
    """
    rows, v = REVERSE_STOPS if reverse else STOPS, abs(mps)
    speeds, rooms = [r[1] for r in rows], [r[2] for r in rows]
    beyond = max(1.0, v / speeds[-1]) ** 2
    return float(np.interp(v, (0.0, *speeds), (0.0, *rooms))) * beyond + v * SCAN_SEC


def stopping_room(throttle: float, mps: float) -> float:
    """
    Return the meters the car drives on when it is stopped now.

    It counts the faster of the speed the throttle leads to and the measured
    one, so the car starts only where it could also stop.
    """
    if throttle == 0:
        return 0.0
    rows = REVERSE_STOPS if throttle < 0 else STOPS
    throttles, speeds = [r[0] for r in rows], [r[1] for r in rows]
    aim = float(np.interp(abs(throttle), (0.0, *throttles), (SLOWEST_MPS, *speeds)))
    return room_at(max(aim, abs(mps)), throttle < 0)


# -- the controller --

# What can drive the car by hand. LB and RB choose who drives, so they are not here.
CONTROLS = {
    'left_stick_up': 'Left Stick Up',
    'left_stick_down': 'Left Stick Down',
    'left_stick_left': 'Left Stick Left',
    'left_stick_right': 'Left Stick Right',
    'right_stick_up': 'Right Stick Up',
    'right_stick_down': 'Right Stick Down',
    'right_stick_left': 'Right Stick Left',
    'right_stick_right': 'Right Stick Right',
    'left_trigger': 'Left Trigger',
    'right_trigger': 'Right Trigger',
    'A': 'A Button',
    'B': 'B Button',
    'X': 'X Button',
    'Y': 'Y Button',
    'left_stick_button': 'Left Stick Button',
    'right_stick_button': 'Right Stick Button',
}
DIRECTIONS = {
    'forward': 'left_stick_up',
    'backward': 'left_stick_down',
    'left': 'right_stick_left',
    'right': 'right_stick_right',
}


@dataclass(frozen=True)
class Hands:
    """A stick is (x, y), -1 to 1, positive to the right and up; a trigger is 0 to 1."""

    left_stick: tuple[float, float] = (0.0, 0.0)
    right_stick: tuple[float, float] = (0.0, 0.0)
    left_trigger: float = 0.0
    right_trigger: float = 0.0
    down: frozenset[str] = frozenset()  # the buttons held, named as in CONTROLS

    def of(self, control: str) -> float:
        """Return how far a control is moved, 0 to 1."""
        side, _, way = control.partition('_stick_')
        if way in ('up', 'down', 'left', 'right'):
            x, y = self.left_stick if side == 'left' else self.right_stick
            return clamp({'up': y, 'down': -y, 'left': -x, 'right': x}[way], 0, 1)
        if control in ('left_trigger', 'right_trigger'):
            return clamp(getattr(self, control), 0, 1)
        return float(control in self.down)


def hand_drive(hands: Hands, p: dict[str, Any]) -> tuple[float, float]:
    """Return (speed, steer) by the control `p` names for each of the DIRECTIONS."""
    ahead = hands.of(p['forward']) - hands.of(p['backward'])
    return ahead * p['speed'], hands.of(p['right']) - hands.of(p['left'])


# -- line --

LINE_RATE_HZ = 20.0  # pictures searched per second; angle_kd acts on the change between two
MIN_BAND = 0.05  # crop_bottom - crop_top never below this fraction
HSV_MAX = {'h_low': 179, 'h_high': 179, 's_low': 255, 's_high': 255, 'v_low': 255, 'v_high': 255}


def clean_line(p: dict[str, Any]) -> None:
    for k, top_value in HSV_MAX.items():
        p[k] = max(0, min(top_value, int(p[k])))
    p['speed'] = clamp(p['speed'], 0.0, 1.0)
    p['angle_kp'] = max(0.0, float(p['angle_kp']))
    p['angle_kd'] = max(0.0, float(p['angle_kd']))
    p['speed_kp'] = max(0.0, float(p['speed_kp']))
    p['min_area'] = max(1, int(p['min_area']))
    # The band keeps its order and a minimum height, so a slider dragged past
    # its partner pushes the partner along instead of inverting the crop.
    top = clamp(p['crop_top'], 0.0, 1.0 - MIN_BAND)
    bottom = max(top + MIN_BAND, min(1.0, float(p['crop_bottom'])))
    p['crop_top'], p['crop_bottom'] = round(top, 3), round(bottom, 3)


def threshold(hsv: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """
    Return the inRange mask of an HSV image.

    A hue low above its high wraps through 0, so red (which straddles hue
    0/179) is one range rather than two.
    """
    lo = np.array([p['h_low'], p['s_low'], p['v_low']], np.uint8)
    hi = np.array([p['h_high'], p['s_high'], p['v_high']], np.uint8)
    if p['h_low'] <= p['h_high']:
        return cv2.inRange(hsv, lo, hi)
    lo2, hi2 = lo.copy(), hi.copy()
    lo2[0], hi[0] = 0, 179  # [h_low..179] or [0..h_high]
    return cv2.bitwise_or(cv2.inRange(hsv, lo, hi), cv2.inRange(hsv, lo2, hi2))


def find_line(
    mask: np.ndarray, top: int, bottom: int, min_area: float
) -> tuple[np.ndarray, tuple[int, int], float] | None:
    """
    Largest contour in mask[top:bottom] with area >= min_area.

    Returns (contour in full-mask coordinates, (cx, cy), area) or None.
    Same selection the student library's get_largest_contour makes.
    """
    band = mask[top:bottom]
    if band.size == 0:
        return None
    contours, _ = cv2.findContours(band, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for c in contours:
        a = cv2.contourArea(c)
        if a > best_area:
            best, best_area = c, a
    if best is None or best_area < min_area:
        return None
    m = cv2.moments(best)
    if m['m00'] == 0:
        return None
    best = best + np.array([[[0, top]]], dtype=best.dtype)
    return best, (int(m['m10'] / m['m00']), int(m['m01'] / m['m00']) + top), best_area


@dataclass
class LineSight:
    """One picture searched for the line, at process_width."""

    image: np.ndarray  # BGR
    mask: np.ndarray
    top: int  # the crop area's rows
    bottom: int
    contour: np.ndarray | None = None
    center: tuple[int, int] | None = None
    area: float = 0.0
    error: float | None = None  # -1 left edge to 1 right edge; None without a line


def see_line(frame: np.ndarray, p: dict[str, Any]) -> LineSight:
    h, w = frame.shape[:2]
    width = int(p['process_width'])
    image = cv2.resize(frame, (width, max(1, round(width * h / w))))
    height, width = image.shape[:2]
    mask = threshold(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), p)
    sight = LineSight(image, mask, int(p['crop_top'] * height), int(p['crop_bottom'] * height))
    hit = find_line(mask, sight.top, sight.bottom, p['min_area'])
    if hit is not None:
        sight.contour, sight.center, sight.area = hit
        sight.error = (sight.center[0] - width / 2) / (width / 2)
    return sight


@dataclass
class LineFollower:
    """PD steering on the line's offset. Without a line the last command stays."""

    steer: float = 0.0
    speed: float = 0.0
    error: float = 0.0
    found: bool = False
    _started: bool = False

    def look(self, frame: np.ndarray, p: dict[str, Any]) -> LineSight:
        sight = see_line(frame, p)
        self.found = sight.error is not None
        if sight.error is not None:
            change = sight.error - self.error if self._started else 0.0
            self._started = True
            self.steer = clamp(p['angle_kp'] * sight.error + p['angle_kd'] * change, -1.0, 1.0)
            # speed_kp slows the car as the line drifts from the center.
            slowed = p['speed'] * max(0.0, 1.0 - p['speed_kp'] * abs(sight.error))
            self.speed = clamp(slowed, 0.0, 1.0)
            self.error = sight.error
        return sight


# -- walls --

SEARCH_STEP = 2  # degrees between candidate headings (dynamic)
HALF_CLEAR = 0.21  # meters, car half-width plus margin, inflates obstacles
CENTER_BIAS = 0.006  # score penalty per degree off-center, stops ping-pong
STATIC, DYNAMIC = 0, 1


def clean_wall(p: dict[str, Any]) -> None:
    p['speed'] = clamp(p['speed'], 0.0, 1.0)
    # Older yamls spell the mode out.
    p['mode'] = DYNAMIC if str(p['mode']).strip() in ('1', '1.0', 'dynamic') else STATIC


@dataclass
class Scan:
    """
    One lidar scan, read by lab angles: 0 at the nose, positive to the right.

    yaw is the lidar's on the car: a ray at scan angle r points at r + yaw,
    counterclockwise from the nose.
    """

    ranges: Sequence[float]
    angle_min: float
    angle_increment: float
    range_min: float
    range_max: float
    yaw: float

    @classmethod
    def of(cls, msg: Any, yaw: float) -> Scan:
        """Take a LaserScan message."""
        return cls(
            msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max, yaw
        )

    def index_at(self, deg: float) -> int:
        """Return the ray at a lab angle."""
        raw = -math.radians(deg) - self.yaw
        raw = math.atan2(math.sin(raw), math.cos(raw))
        return round((raw - self.angle_min) / self.angle_increment) % len(self.ranges)

    def mean_at(self, deg: float, window: float) -> float:
        """Average range (m) in a `window`-deg cone at a lab angle."""
        n = len(self.ranges)
        center = self.index_at(deg)
        half = max(1, round(math.radians(window / 2) / self.angle_increment))
        near = [self.ranges[(center + k) % n] for k in range(-half, half + 1)]
        near = [r for r in near if self.range_min < r < self.range_max]
        # No return means open space, not zero. Zero would pull toward gaps.
        return sum(near) / len(near) if near else self.range_max


def open_heading(scan: Scan, p: dict[str, Any]) -> tuple[float, float]:
    """Return the most open heading (lab degrees) ahead, and the free meters along it."""
    reach = max(p['lookahead'], 0.1)
    degs = list(range(-int(p['width']), int(p['width']) + 1, SEARCH_STEP))
    dists = [min(scan.mean_at(d, p['window']), reach) for d in degs]
    # An obstacle at d blocks every heading within atan(HALF_CLEAR/d) of it.
    # The car body would sideswipe it there.
    corridor = list(dists)
    for j, d in enumerate(dists):
        if d >= reach:
            continue
        block = math.degrees(math.atan2(HALF_CLEAR, d))
        span = int(block // SEARCH_STEP) + 1
        for i in range(max(0, j - span), min(len(degs), j + span + 1)):
            if abs(degs[i] - degs[j]) <= block and d < corridor[i]:
                corridor[i] = d
    best = max(
        range(len(degs)),
        key=lambda i: corridor[i] - CENTER_BIAS * abs(degs[i]) + p['side_weight'] * degs[i],
    )
    return degs[best], corridor[best]


@dataclass
class WallFollower:
    """
    PD steering between walls.

    static: the error is right minus left, in meters, at look_angle.
    dynamic: the error is the most open heading as a part of the search width.
    """

    steer: float = 0.0
    speed: float = 0.0
    error: float = 0.0
    overlay: dict[str, Any] = field(default_factory=dict)  # what was measured, for a lidar view
    _mode: int | None = None
    _trim: float = 0.0
    _speed_error: float = 0.0

    def look(self, scan: Scan, p: dict[str, Any], measured: float | None) -> None:
        """Steer for one scan. measured: the car's speed in m/s, None when unknown."""
        reach = max(p['lookahead'], 0.1)
        mode = int(p['mode'])
        if mode == DYNAMIC:
            target, road = open_heading(scan, p)
            error = target / p['width']
            seen = {'mode': 'dynamic', 'width': p['width'], 'target_deg': target, 'la': reach}
        else:
            left = min(scan.mean_at(-p['look_angle'], p['window']), reach)
            right = min(scan.mean_at(p['look_angle'], p['window']), reach)
            error = right - left  # above 0: drifted left, steer right
            road = min(scan.mean_at(0, p['window']), reach)
            seen = {
                'mode': 'static',
                'look_angle': p['look_angle'],
                'window': p['window'],
                'left': round(left, 2),
                'right': round(right, 2),
                'la': reach,
            }
        # The two modes measure the error in different units, and the first
        # error is no change.
        if mode != self._mode:
            self.error = error
        self._mode = mode
        self.steer = clamp(p['kp'] * error + p['kd'] * (error - self.error), -1.0, 1.0)
        self.error = error
        self._throttle(p, min(road / reach, 1.0), measured)
        self.overlay = seen | {
            'error': round(error, 4),
            'steer': round(self.steer, 3),
            'speed_cmd': round(self.speed, 3),
        }

    def _throttle(self, p: dict[str, Any], road: float, measured: float | None) -> None:
        """
        Set the throttle: speed as it is, or trimmed by speed_kp and speed_kd.

        The trim moves the measured speed toward speed * max_mps, less where the
        road ahead is short, so corners, battery and surface are corrected.
        """
        speed_error = p['speed'] * p['max_mps'] * road - (measured or 0.0)
        if p['speed'] <= 1e-3:
            self._trim = 0.0
            self.speed = 0.0
        elif (p['speed_kp'] == 0 and p['speed_kd'] == 0) or measured is None:
            self._trim = 0.0
            self.speed = p['speed']
        else:
            # Never integrate up while commanded but not moving (gated).
            blocked = measured < 0.05 and self.speed > 0.3
            if speed_error < 0 or not blocked:
                change = speed_error - self._speed_error
                self._trim += p['speed_kp'] * speed_error + p['speed_kd'] * change
            self._trim = clamp(self._trim, -1.0, 0.3)
            self.speed = clamp(p['speed'] + self._trim, 0.0, 1.0)
        self._speed_error = speed_error


# -- targets: markers and detected objects --

TARGET_RATE_HZ = 15.0  # the rate angle_kd and the throttle's rise are tuned at
SPEED_UP = 0.2  # part of the way to a higher throttle covered in 1/15 s; a lower one is immediate
STALE_SEC = 0.5  # sensor data older than this counts as missing


def clean_target(p: dict[str, Any], smallest_stop: float) -> None:
    p['speed'] = clamp(p['speed'], 0.0, 1.0)
    p['speed_kp'] = clamp(p['speed_kp'], 0.0, 1.0)
    p['angle_kp'] = max(0.0, float(p['angle_kp']))
    p['angle_kd'] = max(0.0, float(p['angle_kd']))
    p['safety_area'] = clamp(p['safety_area'], smallest_stop, 1.0)
    p['stop_distance'] = max(0.0, float(p['stop_distance']))
    p['target_hold'] = max(0.0, float(p['target_hold']))


@dataclass
class TargetFollower:
    """
    Steer toward a target and stop short of it.

    A target is a dict with its center and size in picture pixels (cx, cy, w,
    h). Its size is the part of the picture it covers. Times are seconds on
    one clock.
    """

    steer: float = 0.0
    speed: float = 0.0
    error: float = 0.0  # -1 left edge to 1 right edge
    size: float = 0.0
    target: dict[str, Any] | None = None
    looked_at: float | None = None  # the last picture searched; None before the first
    seen_at: float | None = None  # the last picture with a target

    def see(
        self,
        target: dict[str, Any] | None,
        picture: tuple[int, int],
        p: dict[str, Any],
        now: float,
    ) -> None:
        """Steer for one searched picture (width, height)."""
        self.looked_at, self.target = now, target
        if target is None:
            return
        width, height = picture
        error = (target['cx'] - width / 2) / (width / 2)
        gap = now - self.seen_at if self.seen_at is not None else STALE_SEC
        # The change per 1/15 s, whatever the detection rate; none after a
        # gap, where the last error says nothing.
        change = (error - self.error) / (gap * TARGET_RATE_HZ) if 0 < gap < STALE_SEC else 0
        self.steer = clamp(p['angle_kp'] * error + p['angle_kd'] * change, -1.0, 1.0)
        self.error = error
        self.size = target['w'] * target['h'] / (width * height)
        self.seen_at = now

    def live(self, now: float) -> bool:
        """Return whether pictures still arrive."""
        return self.looked_at is not None and now - self.looked_at <= STALE_SEC

    def held(self, p: dict[str, Any], now: float) -> bool:
        return self.seen_at is not None and now - self.seen_at <= p['target_hold']

    def situation(self, p: dict[str, Any], now: float) -> str:
        """Return following, at_stop_size, holding (just lost) or no_target."""
        if self.target is None or not self.live(now):
            return 'holding' if self.held(p, now) else 'no_target'
        return 'at_stop_size' if self.size >= p['safety_area'] else 'following'

    def drive(self, situation: str, p: dict[str, Any], dt: float = 1 / TARGET_RATE_HZ) -> None:
        """Update the throttle; `situation` may also be a stop from outside."""
        if situation in ('following', 'at_stop_size'):
            near = self.size / p['safety_area']
            goal = p['speed'] * (1.0 - p['speed_kp'] * near) if near < 1.0 else 0.0
            share = 1.0 - (1.0 - SPEED_UP) ** (dt * TARGET_RATE_HZ)
            self.speed = min(goal, self.speed + share * (goal - self.speed))
        elif situation != 'holding':
            self.speed = 0.0
        if situation == 'no_target':
            self.steer = 0.0
        # A lowered speed acts at once, during a hold too.
        self.speed = clamp(min(self.speed, p['speed']), 0.0, 1.0)


# The marker types of the student library's get_ar_markers.
MARKER_TYPES = {'5x5': cv2.aruco.DICT_5X5_250, '6x6': cv2.aruco.DICT_6X6_250}
MARKER_IDS = 250


def find_markers(frame: np.ndarray, marker_type: str) -> list[dict[str, Any]]:
    """
    Return the AR markers in a picture, each as a square with its longest side.

    With the longest side, a marker seen at an angle does not look farther
    away than it is.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    dictionary = cv2.aruco.getPredefinedDictionary(MARKER_TYPES[marker_type])
    if hasattr(cv2.aruco, 'ArucoDetector'):
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(gray)
    else:  # OpenCV before 4.7, as on the car
        corners, ids, _ = cv2.aruco.detectMarkers(
            gray, dictionary, parameters=cv2.aruco.DetectorParameters_create()
        )
    found = []
    numbers = [] if ids is None else ids.ravel()
    # The student library's copy runs on Python 3.9, whose zip() has no strict.
    for quad, marker in zip(corners, numbers):  # noqa: B905
        points = quad.reshape(4, 2)
        sides = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
        side = float(max(sides[0] + sides[2], sides[1] + sides[3]) / 2)
        cx, cy = points.mean(axis=0)
        found.append(
            {
                'cx': float(cx),
                'cy': float(cy),
                'w': side,
                'h': side,
                'label': str(int(marker)),
                'corners': points,
            }
        )
    return found


def pick_marker(found: list[dict[str, Any]], p: dict[str, Any]) -> dict[str, Any] | None:
    """Return the largest marker with the target ID; '' is every ID."""
    wanted = [d for d in found if p['target_marker'] in ('', d['label'])]
    return max(wanted, key=lambda d: d['w'], default=None)


def read_detections(msg: Any) -> list[dict[str, Any]]:
    """Return the detections of a Detection2DArray message, boxes in camera pixels."""
    found = []
    for d in msg.detections:
        best = d.results[0].hypothesis if d.results else None
        found.append(
            {
                'cx': d.bbox.center.position.x,
                'cy': d.bbox.center.position.y,
                'w': d.bbox.size_x,
                'h': d.bbox.size_y,
                'score': round(float(best.score), 3) if best else 1.0,
                'label': str(best.class_id) if best else '',
            }
        )
    return found


def pick_object(
    found: list[dict[str, Any]], p: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Return the detections that count, best first, and the largest of them."""
    kept = [
        d
        for d in found
        if d['score'] >= p['score_threshold'] and p['target_class'] in ('', d['label'])
    ]
    kept = sorted(kept, key=lambda d: d['score'], reverse=True)[: p['max_detections']]
    return kept, max(kept, key=lambda d: d['w'] * d['h'], default=None)
