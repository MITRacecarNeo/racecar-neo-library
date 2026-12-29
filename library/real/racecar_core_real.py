"""
Copyright MIT
GNU General Public License v3.0

BWSI Autonomous RACECAR Course
Racecar Neo LTS

File Name: racecar_core_real.py
File Description: Contains the Racecar class, the top level of the racecar_core library
"""

# General
from datetime import datetime
import threading
import traceback
from typing import Callable, Optional

# ROS2
import rclpy as ros2
from rclpy.exceptions import ROSInterruptException

# racecar_core modules
import camera_real
import controller_real
import display_real
import drive_real
import led_real
import lidar_real
import nav_real
import physics_real
import slam_real
import telemetry_real
import vision_real

from racecar_core import Racecar
import racecar_utils as rc_utils


class RacecarReal(Racecar):
    # Default number of seconds to wait between calls to update_slow
    __DEFAULT_UPDATE_SLOW_TIME = 1

    # Number of frames per second
    __FRAME_RATE = 60

    def __init__(self, isHeadless: bool = False):
        # initialize ROS 2
        ros2.init()
        self.__executor = ros2.get_global_executor()
        self.__rate_node = ros2.create_node("rate_node")

        # Modules
        self.camera = camera_real.CameraReal()
        self.controller = controller_real.ControllerReal(self)
        self.display = display_real.DisplayReal(isHeadless)
        self.drive = drive_real.DriveReal()
        self.led = led_real.LedReal()
        self.lidar = lidar_real.LidarReal()
        self.physics = physics_real.PhysicsReal()
        self.slam = slam_real.SlamReal()
        self.telemetry = telemetry_real.TelemetryReal()
        self.vision = vision_real.VisionReal()
        # Nothing is created for rc.nav until its first call.
        self.nav = nav_real.NavReal(self.drive, self.slam)

        # Add all nodes to the executor
        rate_added = self.__executor.add_node(self.__rate_node)
        camera_added = self.__executor.add_node(self.camera.node)
        lidar_added = self.__executor.add_node(self.lidar.node)
        controller_added = self.__executor.add_node(self.controller.node)
        physics_added = self.__executor.add_node(self.physics.node)
        display_added = self.__executor.add_node(self.display.node)
        led_added = self.__executor.add_node(self.led.node)
        telemetry_added = self.__executor.add_node(self.telemetry.node)
        vision_added = self.__executor.add_node(self.vision.node)
        slam_added = self.__executor.add_node(self.slam.node)
        # drive owns its own 20 Hz republish timer (independent of __run), so
        # the publisher keeps mux's command_timeout_sec satisfied even when
        # the run loop is wedged under go_async()'s rate.sleep() pattern.
        drive_added = self.__executor.add_node(self.drive.node)
        assert (
            rate_added and lidar_added and camera_added and controller_added
            and physics_added and display_added and led_added and telemetry_added
            and vision_added and slam_added and drive_added
        ), (
            "Issues initializing Racecar nodes. Node status: \n"
            f"Rate operational: {rate_added} | "
            f"Camera operational: {camera_added} | "
            f"Lidar operational: {lidar_added} | "
            f"Controller operational: {controller_added} | "
            f"Physics operational: {physics_added} | "
            f"Display operational: {display_added} | "
            f"Led operational: {led_added} | "
            f"Telemetry operational: {telemetry_added} | "
            f"Vision operational: {vision_added} | "
            f"Slam operational: {slam_added} | "
            f"Drive operational: {drive_added} | "
        )

        # User provided start and update functions
        self.__user_start = None
        self.__user_update = None
        self.__user_update_slow = None

        # True if the main thread should be running
        self.__running = False

        # Variables relating to the run thread
        self.__run_thread = None
        self.__cur_update = self.__default_update
        self.__cur_update_slow = None
        self.__cur_frame_time = datetime.now()
        self.__last_frame_time = datetime.now()
        self.__cur_update_counter = 0
        self.__max_update_counter = 1
        self.set_update_slow_time(self.__DEFAULT_UPDATE_SLOW_TIME)

        # Start run_thread in default drive mode
        self.__handle_back()
        self.__run_thread = threading.Thread(target=self.__run)
        self.__run_thread.daemon = True
        self.__run_thread.start()

        # Async thread handler
        self.__async_thread = None

        # Print welcome message
        print(">> Racecar initialization successful")
        print(
            ">> Controls:\n"
            "    START button = run your program\n"
            "    BACK button = enter default drive mode\n"
            "    BACK + START buttons simultaneously = exit the program\n"
            "    CTRL + C on keyboard = force quit the program"
        )

    def go(self) -> None:
        self.__running = True
        while self.__running:
            try:
                self.__executor.spin_once()
            except KeyboardInterrupt:
                break
        self.__cur_update = self.__noop_update
        self.__cur_update_slow = None
        self.nav._stop()
        try:
            self.telemetry.visualize()
        except Exception as error:
            rc_utils.print_warning(f">> Could not save the telemetry graph: {error}")
        finally:
            ros2.try_shutdown()  # Ctrl + C has already shut it down

    def go_async(self) -> None:
        """
        Start the ROS2 executor in a background thread so the notebook /
        REPL can interact with rc.* synchronously. Unlike go(), this does
        NOT install the default trigger-based driving callback — the
        notebook is the active controller, and a 60 Hz default_update
        racing on self.drive.__message would clobber every set_speed_angle
        call with zero (forward_trigger=0, back_trigger=0 → speed=0).
        """
        self.__running = True
        # Suppress the run loop's continuous __cur_update calls so they
        # don't fight the notebook for drive control. Sensor callbacks
        # still fire from the executor; the run loop's __update_modules
        # call still services controller edge detection, telemetry, etc.
        self.__cur_update = self.__noop_update
        self.__cur_update_slow = None
        self.__async_thread = threading.Thread(target=self.__spin_async, daemon=True)
        self.__async_thread.start()

    def __spin_async(self) -> None:
        while self.__running:
            self.__executor.spin_once()

    def __noop_update(self):
        pass
        
    def set_start_update(
        self,
        start: Callable[[], None],
        update: Callable[[], None],
        update_slow: Optional[Callable[[], None]] = None,
    ) -> None:
        self.__user_start = start
        self.__user_update = update
        self.__user_update_slow = update_slow

    def get_delta_time(self) -> float:
        return (self.__cur_frame_time - self.__last_frame_time).total_seconds()

    def set_update_slow_time(self, time: float = 1.0) -> None:
        self.__max_update_counter = max(1, round(time * self.__FRAME_RATE))

    def __handle_start(self):
        """
        Handles when the START button is pressed by entering user program mode.
        """
        if self.__user_start is None or self.__user_update is None:
            print(
                ">> No user start and update functions found.  "
                "Did you call set_start_update with valid start and "
                "update functions?"
            )
        else:
            print(">> Entering user program mode")
            try:
                self.__call_user("start", self.__user_start)
            except (Exception, SystemExit) as error:
                self.__handle_error(error)
                return
            self.__cur_update = self.__user_update
            self.__cur_update_slow = self.__user_update_slow

    def __handle_back(self):
        """
        Handles when the BACK button is pressed by entering default drive mode.
        """
        print(">> Entering default drive mode")
        self.nav._stop()
        self.__default_start()
        self.__cur_update = self.__default_update
        self.__cur_update_slow = None

    def __handle_exit(self):
        """
        Handles when BACK and START are pressed together by exiting the program.
        """
        print(">> Goodbye!")
        self.nav._stop()
        self.__running = False

    def __handle_error(self, error):
        """
        Handles an error in the user's program: stops the car, shows the error,
        and enters default drive mode. exit() in the program exits it.

        Without this the run thread would end while the drive timer kept
        sending the last speed.
        """
        self.__cur_update = self.__noop_update
        self.__cur_update_slow = None
        self.drive.stop()
        if isinstance(error, SystemExit):
            self.__handle_exit()
            return
        traceback.print_exception(error)
        rc_utils.print_error(
            ">> Your program stopped because of the error above. "
            "Press START to run it again, or BACK + START to exit."
        )
        self.__handle_back()

    def __call_user(self, name, function):
        """
        Calls one of the program's functions; rc.drive stops the car when it runs too long.
        """
        self.drive._call_begins(name)
        try:
            function()
        finally:
            self.drive._call_ends()

    def __run_frame(self):
        """
        Calls the current update and update_modules, and update_slow when due.
        """
        self.__call_user("update", self.__cur_update)
        self.__update_modules()

        # Use a counter to decide when we need to call update_slow
        update_slow = self.__cur_update_slow
        if update_slow is not None:
            self.__cur_update_counter -= 1
            if self.__cur_update_counter <= 0:
                self.__call_user("update_slow", update_slow)
                self.__cur_update_counter = self.__max_update_counter

    def __run(self):
        """
        Runs one frame at a time until the program exits.
        """
        rate = self.__rate_node.create_rate(self.__FRAME_RATE)
        while True:
            self.__last_frame_time = self.__cur_frame_time
            self.__cur_frame_time = datetime.now()
            try:
                self.__run_frame()
            except (Exception, SystemExit) as error:
                self.__handle_error(error)

            try:
                rate.sleep()
            except ROSInterruptException:  # the program is exiting
                return

    def __update_modules(self):
        """
        Calls the update function on each module. Drive is not listed —
        it publishes from its own 20 Hz ROS timer (driven by the executor)
        so it stays alive even when this run loop deadlocks on
        rclpy.Rate.sleep() under go_async().
        """
        self.controller._ControllerReal__update()
        self.camera._CameraReal__update()
        self.physics._PhysicsReal__update()
        self.lidar._LidarReal__update()
        self.vision._VisionReal__update()
        self.slam._SlamReal__update()
        self.telemetry._TelemetryReal__update()

    def __default_start(self):
        """
        The start function for default drive mode.
        """
        self.drive.stop()

    def __default_update(self):
        """
        The update function for default drive mode.

        Controls:
            Left trigger: Accelerate forward
            Right trigger: Accelerate backward
            Left joystick: Turn left and right
            A button: Print "Kachow!" to the terminal
        """
        MAX_SPEED = 0.15  # The speed when the trigger is fully pressed
        MAX_ANGLE = 0.25  # The angle when the joystick is fully moved

        forward_speed = self.controller.get_trigger(self.controller.Trigger.RIGHT)
        back_speed = self.controller.get_trigger(self.controller.Trigger.LEFT)
        speed = (forward_speed - back_speed) * MAX_SPEED

        # If both triggers are pressed, stop for safety
        if forward_speed > 0 and back_speed > 0:
            speed = 0

        angle = (
            self.controller.get_joystick(self.controller.Joystick.LEFT)[0] * MAX_ANGLE
        )

        self.drive.set_speed_angle(speed, angle)

        if self.controller.was_pressed(self.controller.Button.A):
            print("Kachow!")
