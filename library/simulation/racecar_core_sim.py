"""
Copyright MIT and Harvey Mudd College
GNU General Public License v3.0
Summer 2020

Manages communication with RacecarSim.
"""

import signal
import struct
import socket
import sys
import select
import threading
from enum import IntEnum
from typing import Callable, Optional

import camera_sim
import controller_sim
import display_sim
import drive_sim
import led_sim
import lidar_sim
import physics_sim
import nav_sim
import slam_sim
import telemetry_sim
import vision_sim

from racecar_core import Racecar
import racecar_utils as rc_utils


def _read_proc_text(path: str) -> str:
    """Returns the lower-cased text of a /proc file, or "" if it cannot be read."""
    try:
        with open(path) as f:
            return f.read().lower()
    except OSError:
        return ""


def _is_wsl2() -> bool:
    """
    True on WSL2 only. WSL1 also reports "Microsoft" in /proc/version, but it shares
    localhost with Windows, so it must use 127.0.0.1 like native Linux. A WSL2 kernel
    release ends in "-microsoft-standard-WSL2" ("-microsoft-standard" before 5.10);
    a WSL1 release looks like "4.4.0-19041-Microsoft". racecar_tool.sh uses the same test.
    """
    text = _read_proc_text("/proc/sys/kernel/osrelease") + " " + _read_proc_text(
        "/proc/version"
    )
    return "wsl2" in text or "microsoft-standard" in text


def _wsl_networking_mode() -> Optional[str]:
    """Returns WSL2's networking mode ("nat", "mirrored", ...) or None if unknown."""
    import subprocess

    try:
        result = subprocess.run(
            ["wslinfo", "--networking-mode"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            universal_newlines=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    mode = result.stdout.strip().lower()
    return mode if result.returncode == 0 and mode else None


class RacecarSim(Racecar):
    # Resolve the simulator IP: use RACECAR_SIM_IP env var if set,
    # otherwise auto-detect the WSL2 Windows host gateway, falling back to localhost.
    @staticmethod
    def __resolve_sim_ip() -> str:
        import os
        env_ip = os.environ.get("RACECAR_SIM_IP") or os.environ.get("DRONE_SIM_IP")
        if env_ip:
            return env_ip
        # Native Linux, macOS and WSL1 share localhost with the simulator
        if not _is_wsl2():
            return "127.0.0.1"
        # In WSL2 NAT mode the Windows host is the default gateway
        # (stored little-endian in /proc/net/route).
        # In WSL2 mirrored mode the default gateway is the real router,
        # and localhost (127.0.0.1) reaches the Windows host directly.
        try:
            with open("/proc/net/route") as f:
                for line in f:
                    fields = line.strip().split()
                    if fields[1] == "00000000":  # default route
                        hex_ip = fields[2]
                        ip = ".".join(
                            str(int(hex_ip[i:i+2], 16))
                            for i in range(6, -1, -2)
                        )
                        # Hyper-V NAT gateways live in 172.16.0.0/12
                        first_octet = int(hex_ip[6:8], 16)
                        second_octet = int(hex_ip[4:6], 16)
                        if first_octet == 172 and 16 <= second_octet <= 31:
                            # A home/school router can also be in 172.16.0.0/12;
                            # in mirrored mode it is not the Windows host
                            if _wsl_networking_mode() == "mirrored":
                                return "127.0.0.1"
                            return ip  # NAT mode — gateway is the Windows host
                        # Gateway is outside Hyper-V range — likely mirrored mode
                        return "127.0.0.1"
        except (OSError, IndexError, ValueError):
            pass
        return "127.0.0.1"

    __IP = __resolve_sim_ip.__func__()
    __UNITY_PORT = (__IP, 5065)
    __UNITY_ASYNC_PORT = (__IP, 5064)
    __VERSION = 2
    # How students update the simulator or this library (racecar-neo-installer)
    __UPDATE_SCRIPT = "~/racecar-neo-installer/racecar-student/scripts/update.sh"

    class Header(IntEnum):
        """
        The packet headers of the communication protocol with RacecarSim.
        """

        error = 0
        connect = 1
        unity_start = 2
        unity_update = 3
        unity_exit = 4
        python_finished = 5
        python_send_next = 6
        python_exit = 7
        racecar_go = 8
        racecar_set_start_update = 9
        racecar_get_delta_time = 10
        racecar_set_update_slow_time = 11
        camera_get_color_image = 12
        camera_get_depth_image = 13
        camera_get_width = 14
        camera_get_height = 15
        controller_is_down = 16
        controller_was_pressed = 17
        controller_was_released = 18
        controller_get_trigger = 19
        controller_get_joystick = 20
        display_show_image = 21
        drive_set_speed_angle = 22
        drive_stop = 23
        drive_set_max_speed = 24
        lidar_get_num_samples = 25
        lidar_get_samples = 26
        physics_get_linear_acceleration = 27
        physics_get_angular_velocity = 28
        physics_get_magnetic_field = 29
        physics_get_encoder_speed = 30
        physics_get_battery_voltage = 31
        physics_get_battery_current = 32
        display_set_matrix = 33
        display_show_text = 34
        led_set_pixels = 35

    class Error(IntEnum):
        """
        The error codes defined in the communication protocol with RacecarSim.
        """

        generic = 0
        timeout = 1
        python_exception = 2
        no_free_car = 3
        python_outdated = 4
        racecarsim_outdated = 5
        fragment_mismatch = 6

    def __send_header(self, function_code: Header, is_async: bool = False) -> None:
        self.__send_data(struct.pack("B", function_code.value), is_async)

    def __send_error(self, error: Error, is_async: bool = False) -> None:
        self.__send_data(struct.pack("BB", self.Header.error, error), is_async)

    def __send_data(self, data: bytes, is_async: bool = False) -> None:
        if is_async:
            self.__socket.sendto(data, self.__UNITY_ASYNC_PORT)
        else:
            self.__socket.sendto(data, self.__UNITY_PORT)

    def __receive_data(self, buffer_size: int = 8) -> bytes:
        data, _ = self.__socket.recvfrom(buffer_size)
        return data

    def __receive_fragmented(
        self, num_fragments: int, total_bytes: int, is_async: bool = False
    ) -> bytes:
        raw_bytes: bytes = bytes()
        fragment_size = total_bytes // num_fragments
        for i in range(0, num_fragments):
            raw_bytes += self.__receive_data(fragment_size)
            self.__send_header(self.Header.python_send_next, is_async)
        return raw_bytes

    def __init__(self, isHeadless: bool = False) -> None:
        self.camera = camera_sim.CameraSim(self)
        self.controller = controller_sim.ControllerSim(self)
        self.display = display_sim.DisplaySim(self, isHeadless)
        self.drive = drive_sim.DriveSim(self)
        self.led = led_sim.LedSim(self)
        self.physics = physics_sim.PhysicsSim(self)
        self.lidar = lidar_sim.LidarSim(self)
        self.telemetry = telemetry_sim.TelemetrySim()
        self.vision = vision_sim.VisionSim()
        self.slam = slam_sim.SlamSim()
        self.nav = nav_sim.NavSim()

        self.__start: Callable[[], None]
        self.__update: Callable[[], None]
        self.__update_slow: Optional[Callable[[], None]]
        self.__update_slow_time: float = 1
        self.__update_slow_counter: float = 0
        self.__delta_time: float = -1

        self.__socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.__in_call: bool = False
        self.__exit_sent: bool = False

        signal.signal(signal.SIGINT, self.__handle_exit_signal)

    def go(self) -> None:
        self.__handle_termination()
        print(">> Python script loaded, awaiting connection from RacecarSim.")

        # Repeatedly try to connect to RacecarSim (async) until we receive a response
        while True:
            self.__send_data(
                struct.pack("BB", self.Header.connect, self.__VERSION), True
            )
            ready = select.select([self.__socket], [], [], 0.25)
            if ready[0]:
                data, _ = self.__socket.recvfrom(2)
                header = int(data[0])
                if header == self.Header.connect.value:
                    car_index = int(data[1])
                    rc_utils.print_colored(
                        f">> Connection established with RacecarSim (assigned to car number {car_index}). Enter user program mode in RacecarSim to begin...",
                        rc_utils.TerminalColor.green,
                    )
                    break
                elif header == self.Header.error.value:
                    self.__handle_error(int(data[1]))
                else:
                    rc_utils.print_error(
                        ">> Invalid handshake with RacecarSim, closing script..."
                    )
                    self.__send_header(self.Header.error)
                    return

        # Respond to start/update commands from RacecarSim (sync) until we receive an
        # exit or error command
        while True:
            data, _ = self.__socket.recvfrom(8)
            header = int(data[0])

            if header == self.Header.connect.value:
                # A duplicate reply to one of the connect requests resent while RacecarSim
                # was busy (a frame longer than 0.25 s). We are already connected: ignore
                # it, and do not answer it with python_finished.
                continue
            elif header == self.Header.unity_start.value:
                try:
                    self.__in_call = True
                    self.set_update_slow_time()
                    self.__start()
                    self.led._LedSim__flush()
                    self.__in_call = False
                except SystemExit:
                    self.__send_exit()
                    raise
                except:
                    self.__send_error(self.Error.python_exception)
                    raise
            elif header == self.Header.unity_update.value:
                try:
                    self.__in_call = True
                    self.__handle_update()
                    self.__in_call = False
                except SystemExit:
                    self.__send_exit()
                    raise
                except:
                    self.__send_error(self.Error.python_exception)
                    raise
            elif header == self.Header.unity_exit.value:
                rc_utils.print_warning(
                    ">> Exit command received from RacecarSim, closing script..."
                )
                break
            elif header == self.Header.error:
                error = int(data[1]) if len(data) > 1 else self.Error.generic
                self.__handle_error(error)
            else:
                rc_utils.print_error(
                    f">> Error: unexpected packet with header [{header}] received from RacecarSim, closing script..."
                )
                self.__send_header(self.Header.error)
                break

            self.__send_header(self.Header.python_finished)
        
        self.telemetry.visualize()

    def set_start_update(
        self,
        start: Callable[[], None],
        update: Callable[[], None],
        update_slow: Optional[Callable[[], None]] = None,
    ) -> None:
        self.__start = start
        self.__update = update
        self.__update_slow = update_slow

    def get_delta_time(self) -> float:
        if self.__delta_time < 0:
            self.__send_header(self.Header.racecar_get_delta_time)
            [value] = struct.unpack("f", self.__receive_data())
            self.__delta_time = value
        return self.__delta_time

    def set_update_slow_time(self, update_slow_time: float = 1.0) -> None:
        self.__update_slow_time = update_slow_time

    def __handle_update(self) -> None:
        self.__update()

        self.__delta_time = -1
        if self.__update_slow is not None:
            self.__update_slow_counter -= self.get_delta_time()
            if self.__update_slow_counter < 0:
                self.__update_slow()
                self.__update_slow_counter = self.__update_slow_time

        self.camera._CameraSim__update()
        self.controller._ControllerSim__update()
        self.lidar._LidarSim__update()
        self.led._LedSim__flush()

    def __handle_termination(self) -> None:
        """
        Ends the program as CTRL-C does when it is stopped with SIGTERM (an IDE stop
        button, the timeout command) or SIGHUP (a closed terminal). Called from go, so a
        notebook keeps its own handling. A signal the program handles, or that is ignored
        (nohup), is left alone.
        """
        if threading.current_thread() is not threading.main_thread():
            return
        for name in ("SIGTERM", "SIGHUP"):
            number = getattr(signal, name, None)  # Windows has no SIGHUP
            if number is not None and signal.getsignal(number) == signal.SIG_DFL:
                signal.signal(number, self.__handle_exit_signal)

    def __send_exit(self) -> None:
        """
        Tells RacecarSim once that the program ends. Without this message the simulator
        waits 5 seconds for a reply and then reports a timeout.
        """
        if self.__exit_sent:
            return
        self.__exit_sent = True
        # RacecarSim reads the sync port while it waits for a start or update call to
        # finish, and the async port at any other time
        self.__send_header(self.Header.python_exit, not self.__in_call)

    def __handle_exit_signal(self, signal_received: int, frame) -> None:
        self.__send_exit()
        name = signal.Signals(signal_received).name
        label = "CTRL-C (SIGINT)" if signal_received == signal.SIGINT else name
        try:
            rc_utils.print_warning(f">> {label} detected. Exit command sent to Unity.")
            print(">> Closing script...")
        except OSError:
            pass  # the terminal is closed
        sys.exit(0)

    def __handle_error(self, error: Error):
        text = ">> Error: "
        if error == self.Error.generic:
            text += "An unknown error has occurred when communicating with RacecarSim."
        elif error == self.Error.timeout:
            text = "The Python script took too long to respond to RacecarSim. If this issue persists, make sure that your script does not block execution."
        elif error == self.Error.no_free_car:
            text += "Unable to connect to RacecarSim because every racecar already has a connected Python script."
        elif error == self.Error.python_outdated:
            text = (
                f"racecar_core (protocol {self.__VERSION}) is out of date and incompatible with RacecarSim. "
                "Update the Python racecar library: run "
                f"'bash {self.__UPDATE_SCRIPT}' and choose 'library'."
            )
        elif error == self.Error.racecarsim_outdated:
            text = (
                f"RacecarSim is out of date and incompatible with racecar_core (protocol {self.__VERSION}). "
                "Close RacecarSim and update it: run "
                f"'bash {self.__UPDATE_SCRIPT}' and choose 'sim', "
                "then run it again and choose 'library' so both come from the same release."
            )
        elif error == self.Error.fragment_mismatch:
            text = "RacecarSim and Python become out of sync while sending a block message."

        rc_utils.print_error(text)
        print(">> Closing script...")
        exit(0)
