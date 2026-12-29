"""RacecarSim is told once when a program ends, however it ends."""

import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

LIBRARY = Path(__file__).resolve().parent.parent / "library"
CONNECT, START, UPDATE, FINISHED, EXIT = 1, 2, 3, 5, 7
ERROR = 0

PROGRAM = """
import os, signal, sys
sys.path[:0] = [{library!r}, {library!r} + "/simulation"]
import telemetry
telemetry._resolve_log_paths = lambda: ("log.csv", "log.png")  # not in labs/logs
import racecar_core_sim
sim = racecar_core_sim.RacecarSim
sim._RacecarSim__UNITY_PORT = ("127.0.0.1", {sync})
sim._RacecarSim__UNITY_ASYNC_PORT = ("127.0.0.1", {is_async})
{before}
rc = sim(True)
def start():
    {start}
def update():
    {update}
rc.set_start_update(start, update)
rc.go()
"""

posix = pytest.mark.skipif(sys.platform == "win32", reason="Windows ends the process without a signal")


class FakeSim:
    """The simulator's two ports, and one program connected to them."""

    def __init__(self, folder: Path, start: str, update: str, before: str) -> None:
        self.sync, self.is_async = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2))
        for each in (self.sync, self.is_async):
            each.bind(("127.0.0.1", 0))
            each.settimeout(20)
        path = folder / "program.py"
        path.write_text(
            PROGRAM.format(
                library=str(LIBRARY),
                sync=self.sync.getsockname()[1],
                is_async=self.is_async.getsockname()[1],
                start=start,
                update=update,
                before=before,
            )
        )
        self.program = subprocess.Popen(
            [sys.executable, str(path)], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        data, self.address = self.is_async.recvfrom(16)
        assert data[0] == CONNECT
        self.is_async.sendto(bytes([CONNECT, 0]), self.address)

    def call(self, header: int) -> int:
        """Send start or update; return the header of the program's reply."""
        self.sync.sendto(bytes([header]), self.address)
        return self.sync.recvfrom(16)[0][0]

    def end(self) -> tuple[int, str, list[int], list[int]]:
        """Wait for the program; return its exit code, output, and what is left on each port."""
        output, _ = self.program.communicate(timeout=20)
        left = []
        for each in (self.sync, self.is_async):
            each.settimeout(0.2)
            headers = []
            try:
                while True:
                    headers.append(each.recvfrom(16)[0][0])
            except socket.timeout:
                pass
            left.append([header for header in headers if header != CONNECT])
        return self.program.returncode, output, left[0], left[1]


@pytest.fixture
def run(tmp_path):
    started = []

    def begin(start: str = "pass", update: str = "pass", before: str = "") -> FakeSim:
        started.append(FakeSim(tmp_path, start, update, before))
        return started[-1]

    yield begin
    for each in started:
        if each.program.poll() is None:
            each.program.kill()
            each.program.communicate()
        each.sync.close()
        each.is_async.close()


@pytest.mark.parametrize("code", [0, 3])
def test_exit_in_update_is_sent_once_and_keeps_its_code(run, code):
    sim = run(update=f"sys.exit({code})")
    assert sim.call(START) == FINISHED
    assert sim.call(UPDATE) == EXIT
    returned, _, sync, is_async = sim.end()
    assert (returned, sync, is_async) == (code, [], [])


def test_exit_in_start_is_sent(run):
    sim = run(start="sys.exit()")
    assert sim.call(START) == EXIT
    returned, _, sync, is_async = sim.end()
    assert (returned, sync, is_async) == (0, [], [])


def test_error_in_update_still_sends_an_error(run):
    sim = run(update="raise ValueError('student error')")
    assert sim.call(START) == FINISHED
    assert sim.call(UPDATE) == ERROR
    returned, output, sync, is_async = sim.end()
    assert (returned, sync, is_async) == (1, [], [])
    assert "student error" in output


@posix
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_signal_in_a_call_exits_on_the_sync_port(run, name):
    sim = run(update=f"os.kill(os.getpid(), signal.{name})")
    assert sim.call(START) == FINISHED
    assert sim.call(UPDATE) == EXIT
    returned, output, sync, is_async = sim.end()
    assert (returned, sync, is_async) == (0, [], [])
    assert name in output


@posix
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_signal_between_calls_exits_on_the_async_port(run, name):
    sim = run()
    assert sim.call(START) == FINISHED
    sim.program.send_signal(getattr(signal, name))
    returned, _, sync, is_async = sim.end()
    assert (returned, sync, is_async) == (0, [], [EXIT])


@posix
def test_ignored_hangup_stays_ignored(run):
    sim = run(before="signal.signal(signal.SIGHUP, signal.SIG_IGN)")  # as nohup does
    assert sim.call(START) == FINISHED
    sim.program.send_signal(signal.SIGHUP)
    assert sim.call(UPDATE) == FINISHED


@posix
def test_the_programs_own_handler_is_kept(run):
    sim = run(before="signal.signal(signal.SIGTERM, lambda *_: os._exit(9))")
    assert sim.call(START) == FINISHED
    sim.program.send_signal(signal.SIGTERM)
    assert sim.end()[0] == 9
