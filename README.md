# racecar-neo-library
Library for RACECAR Neo physical and simulated autonomous racecar platforms

## Install

The RACECAR Neo installer puts `library/` on the path of `racecar-venv`. To use the library in
another environment (Python 3.9 or newer), install this repository in editable mode:

    pip install -e .

The modules stay in `library/`, so `import racecar_core` and `import racecar_utils` work as
before; telemetry logs go to `labs/logs` next to `library/`.

## Tests

`python3 -m pytest tests` runs the tests. Tests of the real (ROS 2) modules
run where `rclpy` is installed and are skipped elsewhere.
