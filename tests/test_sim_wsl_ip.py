"""RacecarSim picks the simulator address: RACECAR_SIM_IP, else the Windows host on WSL2 NAT, else 127.0.0.1.

The /proc files and `wslinfo` are faked, so these tests run on any Linux, WSL or not.
"""

import builtins

import pytest

import racecar_core_sim

WSL1_VERSION = (
    "Linux version 4.4.0-19041-Microsoft (Microsoft@Microsoft.com) (gcc version 5.4.0 (GCC) ) "
    "#3996-Microsoft Thu Jan 01 00:00:00 PST 2026\n"
)
WSL1_OSRELEASE = "4.4.0-19041-Microsoft\n"
WSL2_VERSION = (
    "Linux version 6.6.87.2-microsoft-standard-WSL2 (root@buildhost) (gcc (GCC) 11.2.0) "
    "#1 SMP PREEMPT_DYNAMIC Thu Jun  5 18:30:46 UTC 2025\n"
)
WSL2_OSRELEASE = "6.6.87.2-microsoft-standard-WSL2\n"
# WSL2 kernels before 5.10 had no "WSL2" suffix.
WSL2_OLD_VERSION = "Linux version 4.19.128-microsoft-standard (oe-user@oe-host) #1 SMP\n"
WSL2_OLD_OSRELEASE = "4.19.128-microsoft-standard\n"
NATIVE_VERSION = "Linux version 5.15.0-91-generic (buildd@lcy02-amd64-045) #101-Ubuntu SMP\n"
NATIVE_OSRELEASE = "5.15.0-91-generic\n"


def route(gateway):
    """A /proc/net/route whose default route goes via `gateway` (stored little-endian)."""
    hex_gw = "".join(f"{int(o):02X}" for o in reversed(gateway.split(".")))
    return (
        "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"
        f"eth0\t00000000\t{hex_gw}\t0003\t0\t0\t0\t00000000\t0\t0\t0\n"
        "eth0\t000014AC\t00000000\t0001\t0\t0\t0\t00F0FFFF\t0\t0\t0\n"
    )


@pytest.fixture
def fake_host(monkeypatch):
    """Returns set_host(version, osrelease, gateway, networking_mode), which fakes the machine."""
    monkeypatch.delenv("RACECAR_SIM_IP", raising=False)
    monkeypatch.delenv("DRONE_SIM_IP", raising=False)
    files = {}
    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if str(path).startswith("/proc/"):
            if str(path) not in files:
                raise FileNotFoundError(path)
            import io

            return io.StringIO(files[str(path)])
        return real_open(path, *args, **kwargs)

    # racecar_core_sim looks `open` up in its module globals first, then in builtins.
    monkeypatch.setattr(racecar_core_sim, "open", fake_open, raising=False)

    def set_host(version, osrelease, gateway=None, networking_mode=None):
        files.clear()
        if version is not None:
            files["/proc/version"] = version
        if osrelease is not None:
            files["/proc/sys/kernel/osrelease"] = osrelease
        if gateway is not None:
            files["/proc/net/route"] = route(gateway)
        monkeypatch.setattr(
            racecar_core_sim, "_wsl_networking_mode", lambda: networking_mode, raising=False
        )

    return set_host


def resolve():
    return racecar_core_sim.RacecarSim._RacecarSim__resolve_sim_ip()


def test_env_override_wins(fake_host, monkeypatch):
    fake_host(WSL2_VERSION, WSL2_OSRELEASE, "172.20.0.1", "nat")
    monkeypatch.setenv("RACECAR_SIM_IP", "10.0.0.7")
    assert resolve() == "10.0.0.7"


def test_native_linux_uses_localhost(fake_host):
    fake_host(NATIVE_VERSION, NATIVE_OSRELEASE, "172.20.0.1")
    assert resolve() == "127.0.0.1"


def test_no_proc_uses_localhost(fake_host):
    fake_host(None, None)  # macOS
    assert resolve() == "127.0.0.1"


def test_wsl2_nat_uses_the_windows_host(fake_host):
    fake_host(WSL2_VERSION, WSL2_OSRELEASE, "172.27.144.1", "nat")
    assert resolve() == "172.27.144.1"


def test_old_wsl2_kernel_nat_uses_the_windows_host(fake_host):
    fake_host(WSL2_OLD_VERSION, WSL2_OLD_OSRELEASE, "172.20.0.1", None)  # no wslinfo
    assert resolve() == "172.20.0.1"


def test_wsl2_mirrored_with_a_home_router_uses_localhost(fake_host):
    fake_host(WSL2_VERSION, WSL2_OSRELEASE, "192.168.1.1", "mirrored")
    assert resolve() == "127.0.0.1"


def test_wsl1_on_a_172_lan_uses_localhost(fake_host):
    """RC27-01 / G4-18: WSL1 shares localhost with Windows; a 172.16-31 router is not the sim."""
    fake_host(WSL1_VERSION, WSL1_OSRELEASE, "172.16.0.1")
    assert resolve() == "127.0.0.1"


def test_wsl1_without_osrelease_uses_localhost(fake_host):
    fake_host(WSL1_VERSION, None, "172.31.255.254")
    assert resolve() == "127.0.0.1"


def test_wsl2_mirrored_on_a_172_lan_uses_localhost(fake_host):
    """Mirrored mode shares localhost too, even when the real router is in 172.16.0.0/12."""
    fake_host(WSL2_VERSION, WSL2_OSRELEASE, "172.16.0.1", "mirrored")
    assert resolve() == "127.0.0.1"
