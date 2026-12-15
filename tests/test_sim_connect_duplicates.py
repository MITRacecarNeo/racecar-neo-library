"""RC27-56: a duplicate connect reply must not end the program.

go() resends `connect` every 0.25 s until RacecarSim answers. RacecarSim answers each request it
has queued, so when one frame takes longer than 0.25 s (level loading, a slow laptop, the WSL
relay) the program receives two or more connect replies. The extra ones arrive after the
handshake, in the start/update loop, and must be ignored there.
"""

import pytest

import racecar_core_sim

H = racecar_core_sim.RacecarSim.Header


class FakeSocket:
    """Replays RacecarSim's datagrams in order and records what the program sends."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []

    def sendto(self, data, address):
        self.sent.append(bytes(data))

    def recvfrom(self, buffer_size):
        data = self.replies.pop(0)
        return data[:buffer_size], ("127.0.0.1", 5065)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(racecar_core_sim.select, "select", lambda r, w, x, t=None: (r, [], []))

    def _run(replies):
        rc = racecar_core_sim.RacecarSim(True)
        sock = FakeSocket(replies)
        rc._RacecarSim__socket = sock
        rc.telemetry.visualize = lambda *a, **k: None
        calls = []
        rc.set_start_update(lambda: calls.append("start"), lambda: calls.append("update"))
        rc.go()
        return calls, sock

    return _run


def connect_reply(car=0):
    return bytes([H.connect, car])


@pytest.mark.parametrize("extra", [1, 3])
def test_duplicate_connect_replies_are_ignored(run, capsys, extra):
    replies = [connect_reply()] + [connect_reply()] * extra + [
        bytes([H.unity_start]),
        bytes([H.unity_update]),
        bytes([H.unity_update]),
        bytes([H.unity_exit]),
    ]
    calls, sock = run(replies)

    assert calls == ["start", "update", "update"]
    assert "unexpected packet" not in capsys.readouterr().out
    assert bytes([H.error]) not in sock.sent
    # One python_finished per start/update, none for the ignored duplicates
    assert sock.sent.count(bytes([H.python_finished])) == 3


def test_other_unexpected_headers_still_end_the_program(run, capsys):
    calls, sock = run([connect_reply(), bytes([H.python_send_next]), bytes([H.unity_start])])

    assert calls == []
    assert "unexpected packet with header [6]" in capsys.readouterr().out
    assert bytes([H.error]) in sock.sent
