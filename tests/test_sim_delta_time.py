"""RC27-34: rc.get_delta_time() is the length of the previous frame, the same for every call in a frame."""

import struct

import racecar_core
import racecar_core_sim


class FakeSocket:
    def __init__(self, deltas):
        self.deltas = list(deltas)
        self.requests = 0

    def sendto(self, data, address):
        if data[0] == racecar_core_sim.RacecarSim.Header.racecar_get_delta_time:
            self.requests += 1

    def recvfrom(self, buffer_size):
        return struct.pack("f", self.deltas.pop(0)), ("127.0.0.1", 5065)


def test_one_value_per_frame():
    rc = racecar_core_sim.RacecarSim(True)
    sock = FakeSocket([0.02, 0.05])
    rc._RacecarSim__socket = sock
    seen = []
    rc.set_start_update(lambda: None, lambda: seen.append((rc.get_delta_time(), rc.get_delta_time())))
    rc._RacecarSim__handle_update()
    rc._RacecarSim__handle_update()
    assert seen[0][0] == seen[0][1]
    assert abs(seen[0][0] - 0.02) < 1e-6 and abs(seen[1][0] - 0.05) < 1e-6
    assert sock.requests == 2  # once per frame, however often it is called


def test_docstring_says_it_is_cached_per_frame():
    doc = " ".join(racecar_core.Racecar.get_delta_time.__doc__.split()).lower()
    assert "previous frame" in doc
    assert "same value" in doc
    assert "not the time since" in doc
