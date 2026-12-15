"""RC27-12: a simulator/library mismatch is loud and tells the student how to fix it.

A fake UDP socket stands in for RacecarSim. Like a real datagram socket on Linux, it
truncates a reply that is longer than the receive buffer.
"""

import numpy as np
import pytest

import racecar_core_sim

UPDATE = "racecar-neo-installer/racecar-student/scripts/update.sh"


class FakeSocket:
    def __init__(self):
        self.replies = []
        self.sent = []

    def sendto(self, data, address):
        self.sent.append(bytes(data))

    def recvfrom(self, buffer_size):
        data = self.replies.pop(0)
        return data[:buffer_size], ("127.0.0.1", 5065)


@pytest.fixture
def sim():
    rc = racecar_core_sim.RacecarSim(True)
    rc._RacecarSim__socket = FakeSocket()
    return rc


def scan(n):
    """A scan whose sample at angle a (degrees, clockwise from the front) reads a + 1 cm."""
    return (np.arange(n, dtype=np.float32) * np.float32(360.0 / n) + 1).astype(np.float32)


def at(samples, degrees):
    return float(samples[round(degrees * len(samples) / 360) % len(samples)])


class TestVersionErrors:
    @pytest.mark.parametrize(
        "error, option",
        [
            (racecar_core_sim.RacecarSim.Error.python_outdated, "library"),
            (racecar_core_sim.RacecarSim.Error.racecarsim_outdated, "sim"),
        ],
    )
    def test_message_names_the_update_step(self, sim, capsys, error, option):
        with pytest.raises(SystemExit):
            sim._RacecarSim__handle_error(error)
        out = capsys.readouterr().out
        assert UPDATE in out
        assert f"'{option}'" in out


class TestLidarSampleCount:
    def test_matching_scan_is_returned_as_is(self, sim, capsys):
        sim._RacecarSim__socket.replies.append(scan(1080).tobytes())
        samples = sim.lidar.get_samples()
        assert samples.shape == (1080,)
        assert samples.dtype == np.float32
        np.testing.assert_array_equal(samples, scan(1080))
        assert "WARNING" not in capsys.readouterr().out

    @pytest.mark.parametrize("sim_samples", [720, 1440])
    def test_other_sample_count_keeps_shape_and_angles(self, sim, capsys, sim_samples):
        sim._RacecarSim__socket.replies.append(scan(sim_samples).tobytes())
        samples = sim.lidar.get_samples()
        assert samples.shape == (sim.lidar.get_num_samples(),)
        for degrees in (0, 45, 90, 180, 270, 359):
            assert at(samples, degrees) == pytest.approx(degrees + 1, abs=0.5)
        out = capsys.readouterr().out
        assert str(sim_samples) in out and UPDATE in out

    def test_warns_only_once(self, sim, capsys):
        for _ in range(3):
            sim._RacecarSim__socket.replies.append(scan(720).tobytes())
            sim.lidar._LidarSim__update()
            sim.lidar.get_samples()
        assert capsys.readouterr().out.count(UPDATE) == 1

    def test_async_read_is_resampled_too(self, sim, capsys):
        sim._RacecarSim__socket.replies.append(scan(720).tobytes())
        samples = sim.lidar.get_samples_async()
        assert samples.shape == (1080,)
        assert at(samples, 90) == pytest.approx(91, abs=0.5)
        assert UPDATE in capsys.readouterr().out

    def test_empty_reply_does_not_crash(self, sim, capsys):
        sim._RacecarSim__socket.replies.append(b"")
        samples = sim.lidar.get_samples()
        assert samples.shape == (1080,)
        assert not samples.any()
