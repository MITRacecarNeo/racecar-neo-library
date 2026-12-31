"""The behaviors and questions of racecar_modules, on a car without ROS."""

import ast
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

import racecar_modules as modules
from fake_car import Car

BLUE = {"h_low": 95, "h_high": 125, "s_low": 100, "v_low": 80}


@pytest.fixture(autouse=True)
def car():
    modules._program.__init__()
    return Car()


def run(car, seconds, *calls, state="a"):
    """Make passes for a time; return the last answers of the calls."""
    answers = []
    for _ in range(round(seconds / car.frame)):
        modules.begin(car, state)
        answers = [call() for call in calls]
    return answers


def first_true(car, call, *before, state="a", limit=10.0):
    """Return the seconds until a question is true."""
    for n in range(round(limit / car.frame)):
        modules.begin(car, state)
        for each in before:
            each()
        if call():
            return n * car.frame
    return None


def test_begin_comes_first():
    with pytest.raises(RuntimeError, match="begin"):
        modules.stop()


class TestBehaviors:
    def test_line_follow_steers_to_the_line_and_keeps_the_command_without_it(self, car):
        car.see(line=480)
        run(car, 0.2, lambda: modules.line_follow(speed=0.6, **BLUE))
        assert car.sent == (pytest.approx(0.6), pytest.approx(0.5, abs=0.02))
        car.see()
        held = car.sent
        run(car, 0.5, lambda: modules.line_follow(speed=0.6, **BLUE))
        assert car.sent == held

    def test_a_new_state_keeps_the_last_command_until_it_has_data(self, car):
        car.see(line=480)
        run(car, 0.2, lambda: modules.line_follow(speed=0.6, **BLUE))
        car.see()
        run(car, 0.2, lambda: modules.line_follow(speed=0.3, **BLUE), state="b")
        assert car.sent[0] == pytest.approx(0.6)
        run(car, 0.1, modules.stop, state="c")
        assert car.sent == (0, 0)

    def test_pictures_are_searched_20_times_a_second(self, car):
        run(car, 1, lambda: modules.line_follow(**BLUE), lambda: modules.line_lost(5))
        assert 18 <= car.pictures <= 21

    def test_wall_follow_turns_to_the_open_side(self, car):
        samples = np.full(1080, 80.0, np.float32)
        samples[90:300] = 0  # no reading on the right is open space
        car.samples = samples
        modules.set_safety_stop(0)
        run(car, 0.5, lambda: modules.wall_follow(speed=0.5))
        assert car.sent[0] == pytest.approx(0.5) and car.sent[1] > 0.1
        samples = np.full(1080, 150.0, np.float32)
        samples[540:] = 60  # the left wall is closer
        car.samples = samples
        run(car, 0.5, lambda: modules.wall_follow(mode="static", kd=0), state="b")
        assert car.sent[1] == pytest.approx(0.45, abs=0.02)

    def test_wall_follow_speed_correction_uses_the_max_speed(self, car):
        car.max_speed, car.mps = 0.5, 0.0
        modules.begin(car, "a")
        modules.wall_follow(speed=0.5, speed_kp=0.01)
        # 0.25 of full throttle and 0.01 of the 1 m/s missing, as a share of 0.5
        assert car.sent[0] == pytest.approx((0.25 + 0.01) / 0.5)

    def test_marker_follow_stops_at_the_stop_size(self, car):
        car.see(marker_at=480, side=60)
        run(car, 1.5, lambda: modules.marker_follow(speed_kp=0))
        assert car.sent[0] == pytest.approx(1, abs=0.05) and car.sent[1] == pytest.approx(0.5, abs=0.05)
        car.see(marker_at=480, side=110)
        run(car, 0.1, lambda: modules.marker_follow(speed_kp=0))
        assert car.sent[0] == 0

    def test_marker_follow_holds_then_stops_when_the_marker_is_gone(self, car):
        car.see(marker_at=480, side=60)
        run(car, 1, modules.marker_follow)
        car.see()
        run(car, 0.4, modules.marker_follow)
        assert car.sent[0] > 0
        run(car, 0.5, modules.marker_follow)
        assert car.sent == (0, 0)

    def test_marker_types_and_ids(self, car):
        car.see(marker_at=480, side=60, kind=cv.aruco.DICT_6X6_250)
        run(car, 0.3, modules.marker_follow)
        assert car.sent == (0, 0)
        run(car, 0.3, lambda: modules.marker_follow(marker_type="6x6", marker_id=8), state="b")
        assert car.sent == (0, 0)
        run(car, 0.3, lambda: modules.marker_follow(marker_type="6x6", marker_id=7), state="c")
        assert car.sent[0] > 0
        with pytest.raises(ValueError, match="5x5 or 6x6"):
            run(car, 0.1, lambda: modules.marker_follow(marker_type="7x7"))

    def test_car_follow(self, car):
        car.detect("car", 100, x=160)
        run(car, 0.5, modules.car_follow)
        assert car.sent[0] > 0 and car.sent[1] == pytest.approx(-0.5, abs=0.05)
        run(car, 0.5, lambda: modules.car_follow(target_class="person"), state="b")
        assert car.sent == (0, 0)

    def test_instruction_follow_runs_each_step_for_its_time(self, car):
        steps = [[0.5, 1, 0], (0.25, 0.5, -1), [0, 1, 1]]
        ways = []
        for _ in range(60):
            modules.begin(car, "a")
            modules.instruction_follow(steps, speed=0.5)
            ways.append((car.sent, modules.steps_finished()))
        assert [w[0] for w in ways].count((0.5, 0)) == 30
        assert [w[0] for w in ways].count((0.25, -1)) == 15
        assert ways[-1] == ((0, 0), True) and not ways[40][1]

    def test_the_safety_stop_waits_and_holds_the_steps(self, car):
        modules.set_safety_stop(0.1)
        car.near(0.3)
        steps = [[1, 0.5, 0]]
        run(car, 3, lambda: modules.instruction_follow(steps))
        assert car.sent == (0, 0)
        car.near(3)
        run(car, 0.5, lambda: modules.instruction_follow(steps))
        assert car.sent == (0.5, 0)
        modules.set_safety_stop(0)
        car.near(0.2)
        run(car, 0.2, lambda: modules.instruction_follow(steps))
        assert car.sent == (0.5, 0)

    def test_a_faster_car_stops_earlier(self, car):
        modules.set_safety_stop(0.1)
        car.near(0.45)
        drive = lambda: modules.instruction_follow([[9, 1, 0]])
        run(car, 0.1, drive)
        assert car.sent[0] == 1
        car.mps = 1.0
        run(car, 0.1, drive)
        assert car.sent[0] == 0

    def test_a_wall_beside_the_car_does_not_stop_it(self, car):
        """A wall 0.15 m from the lidar on the right, up to the front bumper."""
        modules.set_safety_stop(0.1)
        angles = np.arange(1080) * 2 * np.pi / 1080
        reach = 15 / np.maximum(np.sin(angles), 1e-6)
        car.samples = np.where(
            (reach * np.cos(angles) < 4.9) & (reach < 400), reach, 500
        )
        run(car, 0.1, lambda: modules.instruction_follow([[9, 1, 0]]))
        assert car.sent[0] == 1

    def test_the_safety_stop_looks_where_the_car_drives(self, car):
        modules.set_safety_stop(0.1)
        car.near(0.4)
        run(car, 0.2, lambda: modules.instruction_follow([[1, -0.5, 0]]))
        assert car.sent[0] == -0.5
        car.near(0.6, behind=True)
        run(car, 0.2, lambda: modules.instruction_follow([[1, -0.5, 0]]), modules.safety_stopped)
        assert car.sent[0] == 0


class TestManualDrive:
    def test_the_sticks_drive_the_car(self, car):
        car.sticks = [(0, 0.5), (-0.4, 0)]
        run(car, 0.1, lambda: modules.manual_drive(speed=0.8))
        assert car.sent == pytest.approx((0.4, -0.4))

    def test_other_controls(self, car):
        drive = lambda: modules.manual_drive(
            forward="right_trigger", backward="left_stick_button",
            left="left_stick_left", right="left_stick_right",
        )
        car.triggers, car.sticks = [1, 0.5], [(0.7, 1), (1, 1)]
        run(car, 0.1, drive)
        assert car.sent == pytest.approx((0.5, 0.7))
        car.triggers, car.held = [0, 0], {car.controller.Button.LJOY}
        run(car, 0.1, drive)
        assert car.sent[0] == -1

    def test_a_wrong_control_is_named(self, car):
        with pytest.raises(ValueError, match='left is "RB"'):
            run(car, 0.1, lambda: modules.manual_drive(left="RB"))


class TestQuestions:
    def test_time_distance_and_turn_count_from_the_start_of_the_state(self, car):
        car.mps, car.yaw_rate = -0.5, 1.0
        assert first_true(car, lambda: modules.time_passed(1)) == pytest.approx(1, abs=0.02)
        far = first_true(car, lambda: modules.distance_driven(1), state="b")
        assert far == pytest.approx(2, abs=0.04)
        left = first_true(car, lambda: modules.turned(57.3, "left"), state="c")
        assert left == pytest.approx(1, abs=0.04)
        assert first_true(car, lambda: modules.turned(30, "right"), state="d", limit=2) is None
        assert first_true(car, lambda: modules.turned(30), state="e") is not None

    def test_restart_counts_again_in_the_same_state(self, car):
        run(car, 2, modules.stop)
        modules.restart()
        assert first_true(car, lambda: modules.time_passed(1)) == pytest.approx(1, abs=0.02)

    def test_line_lost_watches_the_line_that_is_followed(self, car):
        car.see(line=320)
        follow = lambda: modules.line_follow(**BLUE)  # noqa: E731
        assert run(car, 2, follow, lambda: modules.line_lost(1))[1] is False
        car.see()
        gone = first_true(car, lambda: modules.line_lost(1), follow)
        assert gone == pytest.approx(1, abs=0.07)

    def test_lost_with_settings_of_its_own(self, car):
        car.see(marker_at=300, side=60)
        assert run(car, 1.5, modules.stop, lambda: modules.marker_lost(1, marker_id=7))[1] is False
        assert run(car, 1.5, modules.stop, lambda: modules.marker_lost(1, marker_id=8))[1] is True
        assert run(car, 0.5, modules.stop, modules.line_seen, state="b")[1] is True
        assert run(car, 0.5, modules.stop, lambda: modules.line_seen(**BLUE))[1] is False

    def test_marker_and_object_sizes(self, car):
        car.see(marker_at=300, side=90)
        assert run(car, 0.1, lambda: modules.marker_seen(7, size=80)) == [True]
        assert run(car, 0.1, lambda: modules.marker_seen(7, size=100)) == [False]
        assert run(car, 0.1, lambda: modules.marker_seen(8)) == [False]
        car.detect("car", 120)
        assert run(car, 0.1, lambda: modules.object_seen("car")) == [True]
        assert run(car, 0.1, lambda: modules.object_seen("car", size=150)) == [False]
        assert run(car, 0.1, lambda: modules.object_seen("car", score_threshold=0.95)) == [False]

    def test_path_clear_waits(self, car):
        car.near(0.7)
        assert run(car, 2, modules.stop, modules.path_clear, modules.safety_stopped)[1:] == [
            False, True,
        ]
        car.near(2)
        assert first_true(car, modules.path_clear) == pytest.approx(1, abs=0.04)

    def test_two_points_are_noise_and_zero_is_no_reading(self, car):
        samples = np.zeros(1080, np.float32)
        samples[:2] = 30
        car.samples = samples
        assert run(car, 0.1, modules.safety_stopped) == [False]

    def test_button_is_true_for_the_press_only(self, car):
        car.pressed = {car.controller.Button.X}
        assert run(car, 0.05, lambda: modules.button_pressed("X"), modules.button_pressed) == [
            True, False,
        ]
        car.pressed = set()
        assert run(car, 0.05, lambda: modules.button_pressed("X")) == [False]
        with pytest.raises(ValueError, match="A, B, X or Y"):
            run(car, 0.05, lambda: modules.button_pressed("Z"))

    def test_car_stuck_only_while_it_should_move(self, car):
        assert run(car, 2, modules.stop, modules.car_stuck)[1] is False
        stuck = first_true(car, modules.car_stuck, modules.wall_follow, state="b")
        assert stuck == pytest.approx(1, abs=0.04)
        car.mps = 0.5
        assert run(car, 2, modules.wall_follow, modules.car_stuck, state="c")[1] is False


class TestMap:
    POINTS = [[1, 0], [2, 0, 90], [3, 0, None, 0.5]]

    def follow(self):
        modules.waypoint_follow(self.POINTS, speed=0.8)

    def test_waypoint_follow_drives_the_points_to_the_end(self, car):
        run(car, 0.1, self.follow)
        assert car.nav.asked == [(self.POINTS, 0.6)] and car.sent == (0, 0)
        car.nav.number = 2
        asked = run(
            car,
            0.1,
            self.follow,
            modules.waypoints_finished,
            modules.waypoint_unreachable,
        )
        assert asked[1:] == [False, False]
        car.nav.status = car.nav.ARRIVED
        asked = run(
            car,
            1,
            self.follow,
            modules.waypoints_finished,
            modules.waypoint_unreachable,
        )
        assert asked[1:] == [True, False] and len(car.nav.asked) == 1

    def test_a_new_state_cancels_it(self, car):
        run(car, 0.1, self.follow)
        run(car, 0.1, modules.stop, modules.waypoints_finished, state="b")
        assert car.nav.asked[1:] == ["cancel"]
        run(car, 0.1, self.follow)
        assert car.nav.asked[2:] == [(self.POINTS, 0.6)]
        modules.restart()
        assert car.nav.asked[-1] == "cancel"

    @pytest.mark.parametrize("status", ["failed", "stalled", "canceled"])
    def test_unreachable(self, car, status):
        run(car, 0.1, self.follow)
        car.nav.status = status
        assert run(car, 0.5, self.follow, modules.waypoint_unreachable)[1] is True
        assert len(car.nav.asked) == 1

    def test_it_tries_again_while_refused_and_stands_on_another_map(self, car, capsys):
        car.nav.free = False
        run(car, 2, self.follow)
        assert 3 <= len(car.nav.asked) <= 5
        car.nav.free, car.nav.asked = True, []
        modules.set_map("lunt")
        run(car, 2, self.follow)
        assert (
            car.nav.asked == [] and capsys.readouterr().out == ">> Load the map lunt.\n"
        )
        car.map = "lunt"
        run(car, 0.6, self.follow)
        assert len(car.nav.asked) == 1

    def test_the_safety_stop_holds_it_and_it_goes_on_at_the_same_point(self, car):
        modules.set_safety_stop(0.1)
        run(car, 0.1, self.follow)
        car.nav.number, car.mps = 1, 0.6
        car.near(0.35)
        run(car, 0.05, self.follow)
        assert car.nav.asked[1:] == ["cancel"]
        car.mps = 0.0
        run(car, 0.9, self.follow)
        assert len(car.nav.asked) == 2
        run(car, 0.2, self.follow)
        assert car.nav.asked[2] == (self.POINTS[1:], 0.6)

    def test_held_for_long_is_unreachable(self, car):
        modules.set_safety_stop(0.1)
        car.near(0.1)

        def follow():
            self.follow()
            car.mps = 0.6 if car.nav.is_active() else 0.0

        seconds = first_true(car, modules.waypoint_unreachable, follow, limit=20)
        assert 14.5 < seconds < 16

    def test_at_waypoint(self, car):
        car.place = (1.3, 2.0, 80.0)
        for want, given in (
            (True, {}),
            (False, {"radius": 0.2}),
            (True, {"heading": 100}),
            (False, {"heading": 200}),
            (True, {"heading": 440, "tolerance": 5}),
        ):
            assert run(car, 0.1, lambda: modules.at_waypoint(1, 2, **given)) == [want]
        car.localized = False
        assert run(car, 0.1, lambda: modules.at_waypoint(1, 2)) == [False]

    def test_localization(self, car):
        both = modules.localization_found, lambda: modules.localization_lost(1)
        assert run(car, 2, *both) == [True, False]
        car.localized = False
        assert run(car, 0.9, *both) == [False, False]
        assert run(car, 0.3, *both) == [False, True]


def test_the_program_of_the_docstring_runs(car, monkeypatch):
    import racecar_core

    monkeypatch.setattr(racecar_core, "create_racecar", lambda: car)
    text = modules.__doc__.split("::\n", 1)[1].split("\nTimes,")[0]
    program = {}
    exec("\n".join(line[4:] for line in text.splitlines()), program)
    program["start"]()
    car.see(line=320)
    for _ in range(60):
        program["update"]()
    assert program["state"] == "Follow Line" and car.sent[0] == pytest.approx(0.6)
    car.see()
    for _ in range(150):
        program["update"]()
    assert program["state"] == "Wait" and car.sent == (0, 0)


@pytest.mark.parametrize("name", ["racecar_modules.py", "racecar_behaviors.py"])
def test_runs_on_python_3_9(name):
    """The student installer uses Python 3.9: no newer syntax, and no zip(strict=)."""
    source = (Path(modules.__file__).parent / name).read_text()
    tree = ast.parse(source, feature_version=(3, 9))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    zips = [n for n in calls if getattr(n.func, "id", "") == "zip"]
    assert not any(k.arg == "strict" for n in zips for k in n.keywords)


class FakeActions:
    def __init__(self):
        self.saved, self.calls, self.problem, self.refuses = [], [], "", ""

    def alive(self):
        pass

    def capture(self, image, data, dataset):
        assert len(data)
        self.saved.append((image, dataset))

    def record(self, preset):
        self.calls.append(preset)
        return self.refuses

    def stop_recording(self):
        self.calls.append("stop")


class TestActions:
    @pytest.fixture
    def actions(self):
        modules._program.actions = FakeActions()
        return modules._program.actions

    def test_text_repeats_and_ends_with_the_state(self, car):
        run(car, 2.5, lambda: modules.show_text("Hi"))
        assert car.texts == ["Hi", "Hi", "Hi"]
        run(car, 0.5, modules.stop, state="b")
        assert car.texts[3:] == [""]

    def test_a_pattern_moves_and_ends_with_the_state(self, car):
        run(car, 1, lambda: modules.led_pattern("chase", "#ff0000", speed=2))
        assert 25 <= len(car.frames) <= 32
        assert len(set(map(tuple, car.frames))) > 10 and len(car.frames[0]) == 84
        assert car.released == 0
        run(car, 0.5, modules.stop, state="b")
        assert car.released == 1

    def test_wrong_patterns_and_images_are_refused(self, car):
        modules.begin(car, "a")
        for call in (
            lambda: modules.led_pattern("disco"),
            lambda: modules.led_pattern("solid", "red"),
            lambda: modules.capture_image("map"),
            lambda: modules.capture_image("color", when="later"),
        ):
            with pytest.raises(ValueError, match="Use"):
                call()

    def test_one_picture_per_entry_and_exit(self, car, actions):
        def both():
            modules.capture_image("color")
            modules.capture_image("lidar", when="exit", dataset="Loop")

        run(car, 0.5, both)
        assert actions.saved == [("color", None)]
        run(car, 0.2, modules.stop, state="b")
        assert actions.saved == [("color", None), ("lidar", "Loop")]
        run(car, 0.2, lambda: modules.capture_image("depth"))
        modules.restart()
        run(car, 0.2, lambda: modules.capture_image("depth"))
        assert actions.saved[2:] == [("depth", None)] * 2

    def test_a_program_stopped_before_has_no_exit(self, car, actions, monkeypatch):
        run(car, 0.2, lambda: modules.capture_image("color", when="exit"))
        modules._program.began_at -= 5
        modules.restart()
        run(car, 0.2, modules.stop)
        assert actions.saved == []

    def test_recording(self, car, actions):
        modules.record("state")
        modules.stop_recording()
        assert actions.calls == ["state", "stop"]
        actions.refuses = "Record Data: Recording by Data Capture."
        with pytest.raises(RuntimeError, match="Data Capture"):
            modules.record("state")

    def test_without_the_car_one_warning(self, car, monkeypatch, capsys):
        monkeypatch.setitem(modules.sys.modules, "racecar_core_sim", object())
        modules.record("state")
        run(car, 0.5, modules.capture_image)
        modules.stop_recording()
        assert capsys.readouterr().out.count("works on the car only") == 1
