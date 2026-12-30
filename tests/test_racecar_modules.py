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
        car.near(0.4)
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

    def test_the_safety_stop_looks_where_the_car_drives(self, car):
        car.near(0.4)
        run(car, 0.2, lambda: modules.instruction_follow([[1, -0.5, 0]]))
        assert car.sent[0] == -0.5
        car.near(0.6, behind=True)
        run(car, 0.2, lambda: modules.instruction_follow([[1, -0.5, 0]]), modules.safety_stopped)
        assert car.sent[0] == 0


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
