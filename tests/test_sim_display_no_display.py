"""RC27-NEW: rc.display degrades to a one-time warning when Linux/WSL has no display.

On WSL1 (no WSLg) or over SSH, DISPLAY is unset and OpenCV's Qt backend aborts the
whole process inside cv.imshow, so camera labs (lab_e/f/g call show_color_image every
frame) die with "could not connect to display". The check runs in a child process,
because the abort cannot be caught.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

LIBRARY = Path(__file__).resolve().parent.parent / "library"

CHILD = """
import numpy as np
import display_sim

display = display_sim.DisplaySim(None, False)
display.create_window()
for _ in range(3):
    display.show_color_image(np.zeros((48, 64, 3), np.uint8))
    display.show_depth_image(np.ones((48, 64), np.float32) * 100)
    display.show_lidar(np.ones(1080, np.float32) * 100)
print("STILL RUNNING", flush=True)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="X11 display check is Linux-only")
def test_show_without_display_warns_once_and_keeps_running():
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    env["PYTHONPATH"] = os.pathsep.join([str(LIBRARY), str(LIBRARY / "simulation")])
    result = subprocess.run(
        [sys.executable, "-c", CHILD],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout
    assert "STILL RUNNING" in result.stdout
    assert result.stdout.count("DISPLAY") >= 1
    assert result.stdout.count("No display") == 1


def test_headless_never_touches_opencv(monkeypatch):
    import numpy as np

    import display_sim

    calls = []
    monkeypatch.setattr(display_sim.cv, "imshow", lambda *a: calls.append(a))
    monkeypatch.setattr(display_sim.cv, "namedWindow", lambda *a: calls.append(a))
    display = display_sim.DisplaySim(None, True)
    display.create_window()
    display.show_color_image(np.zeros((4, 4, 3), np.uint8))
    assert calls == []


def test_with_a_display_images_are_shown(monkeypatch):
    import numpy as np

    import display_sim

    monkeypatch.setenv("DISPLAY", ":0")
    calls = []
    monkeypatch.setattr(display_sim.cv, "imshow", lambda *a: calls.append("imshow"))
    monkeypatch.setattr(display_sim.cv, "waitKey", lambda *a: calls.append("waitKey"))
    display = display_sim.DisplaySim(None, False)
    display.show_color_image(np.zeros((4, 4, 3), np.uint8))
    assert calls == ["imshow", "waitKey"]
