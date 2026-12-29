"""An error or an endless loop in the user's program stops the car: a real program process against a test gamepad."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy")
from ackermann_msgs.msg import AckermannDriveStamped  # noqa: E402
from sensor_msgs.msg import Joy  # noqa: E402

LIBRARY = Path(__file__).resolve().parent.parent / "library"
BACK, START = 6, 7
SPEED = 0.125  # 0.5 at the default max speed of 0.25

PROGRAM = """
import sys, time
import racecar_core

rc = racecar_core.create_racecar(False)
mode, runs, began = sys.argv[1], 0, 0.0

def fail(where):
    if mode == where and runs == 1:
        raise RuntimeError("test error in " + where)

def start():
    global runs, began
    if mode == "loading":
        time.sleep(2.0)
    runs, began = runs + 1, time.monotonic()
    rc.drive.set_speed_angle(0.5, 0.2)
    if mode == "telemetry":
        rc.display.show_text(5)
        rc.telemetry.declare_variables("speed", "angle")
        print("declared")
    fail("start")

def update():
    global runs
    rc.drive.set_speed_angle(0.5, 0.2)
    if mode == "telemetry":
        rc.telemetry.record(0.5, 0.2)
    if time.monotonic() - began > 0.6:
        fail("update")
        if mode == "exit":
            sys.exit()
        if mode == "stuck" and runs == 1:
            while True:
                rc.drive.set_speed_angle(0.5, 0.2)
        if mode in ("long", "slow") and runs == 1:
            runs = 2
            time.sleep(3.0 if mode == "long" else 1.2)

def update_slow():
    if time.monotonic() - began > 0.6:
        fail("update_slow")

rc.set_start_update(start, update, update_slow)
rc.set_update_slow_time(0.1)
rc.go()
"""


class Car:
    """The program's process, a gamepad on /joy, and what the program sends on /drive."""

    def __init__(self, mode, folder):
        program = folder / "program.py"
        program.write_text(PROGRAM)
        self.log = folder / "out.txt"
        self.node = rclpy.create_node("test_gamepad")
        self.joy = self.node.create_publisher(Joy, "/joy", 1)
        self.sent = []
        self.node.create_subscription(AckermannDriveStamped, "/drive", self.on_drive, 10)
        self.held = set()
        self.node.create_timer(0.02, self.send)
        with open(self.log, "w") as out:
            self.program = subprocess.Popen(
                [sys.executable, str(program), mode, "-h"],
                stdout=out,
                stderr=subprocess.STDOUT,
                cwd=folder,
            )

    def on_drive(self, message):
        self.sent.append((time.monotonic(), round(message.drive.speed, 4)))

    def send(self):
        message = Joy()
        message.axes = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        message.buttons = [int(i in self.held) for i in range(12)]
        self.joy.publish(message)

    def spin(self, seconds):
        self.wait(lambda: False, seconds)

    def wait(self, check, seconds=15.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if check():
                return True
        return False

    def press(self, *buttons):
        for button in buttons:
            self.held.add(button)
            self.spin(0.15)
        self.held.clear()
        self.spin(0.15)

    def speeds(self, seconds):
        self.sent.clear()
        self.spin(seconds)
        return {speed for _, speed in self.sent}

    def output(self):
        return self.log.read_text()

    def close(self):
        if self.program.poll() is None:
            self.program.kill()
        self.program.wait(5)
        self.node.destroy_node()


@pytest.fixture
def car(monkeypatch, tmp_path):
    # The program inherits these: away from a running car, with its own drive lease.
    monkeypatch.setenv("ROS_DOMAIN_ID", "96")
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.setenv("RACECAR_DRIVE_LEASE_DIR", str(tmp_path))
    monkeypatch.setenv("PYTHONUNBUFFERED", "1")
    # Logs go to labs/logs beside the library, so the program finds it in tmp_path.
    (tmp_path / "library").symlink_to(LIBRARY)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "library"), prepend=os.pathsep)
    rclpy.init()
    cars = []

    def make(mode):
        cars.append(Car(mode, tmp_path))
        assert cars[0].wait(lambda: cars[0].sent), cars[0].output()
        return cars[0]

    yield make
    for made in cars:
        made.close()
    rclpy.try_shutdown()


@pytest.mark.parametrize("where", ["start", "update", "update_slow"])
def test_an_error_stops_the_car_and_start_runs_it_again(car, where):
    c = car(where)
    c.press(START)
    assert c.wait(lambda: "Press START to run it again" in c.output())
    c.spin(0.2)
    assert c.speeds(1.0) == {0.0}
    assert c.output().count("Traceback") == 1 and "test error in " + where in c.output()
    assert c.program.poll() is None

    c.press(START)
    c.spin(0.9)  # past the time of the first error
    assert c.speeds(0.6) == {SPEED}
    c.press(BACK, START)
    assert c.wait(lambda: c.program.poll() is not None, 5)


def test_exit_in_the_program_ends_it(car):
    c = car("exit")
    c.press(START)
    assert c.wait(lambda: c.program.poll() is not None, 8)
    c.spin(0.2)
    assert c.speeds(0.3) == set()  # nothing sent: the car stops on its command timeout
    assert c.output().count("Goodbye!") == 1


STOPPED = "The car stopped because update() has run for more than 1.5 seconds"


def test_an_endless_loop_stops_the_car(car):
    c = car("stuck")
    c.press(START)
    c.sent.clear()
    assert c.wait(lambda: STOPPED in c.output(), 6)
    moving = [at for at, speed in c.sent if speed == SPEED]
    assert 1.5 < moving[-1] - moving[0] < 2.6  # 0.6 s of normal frames, then the limit
    c.spin(0.2)
    assert c.speeds(1.0) == {0.0}  # though the loop keeps setting a speed
    assert c.output().count(STOPPED) == 1
    c.program.send_signal(signal.SIGINT)
    assert c.wait(lambda: c.program.poll() is not None, 8)


def test_the_car_drives_again_when_a_long_call_returns(car):
    c = car("long")
    c.press(START)
    assert c.wait(lambda: STOPPED in c.output(), 6)
    c.spin(0.2)
    assert c.speeds(0.5) == {0.0}
    c.spin(1.5)
    assert c.speeds(0.5) == {SPEED}


def test_a_slow_frame_keeps_driving(car):
    c = car("slow")
    c.press(START)
    assert c.speeds(2.2) == {SPEED}
    assert "The car stopped" not in c.output()


def test_loading_in_start_says_nothing(car):
    c = car("loading")
    c.press(START)
    assert c.wait(lambda: (c.sent or [(0, 0)])[-1][1] == SPEED, 6)
    assert "The car stopped" not in c.output()


def test_a_program_without_errors_is_unchanged(car):
    c = car("none")
    c.press(START)
    c.spin(0.9)
    assert c.speeds(0.5) == {SPEED}
    c.press(BACK)
    assert c.speeds(0.5) == {0.0}


@pytest.mark.parametrize("how", ["buttons", "ctrl_c"])
def test_the_telemetry_graph_is_saved_when_the_program_ends(car, tmp_path, how):
    c = car("telemetry")
    c.press(START)
    assert c.wait(lambda: "declared" in c.output())  # a number on the dot matrix is fine
    c.spin(0.5)
    if how == "buttons":
        c.press(BACK, START)
    else:
        c.program.send_signal(signal.SIGINT)
    assert c.wait(lambda: c.program.poll() is not None, 10)
    assert c.program.returncode == 0 and "Traceback" not in c.output(), c.output()
    graphs = [p for p in (tmp_path / "labs" / "logs").glob("*.png") if p.stat().st_size > 1000]
    assert len(graphs) == 1
