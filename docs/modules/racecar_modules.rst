Racecar Modules
===============================================

.. code-block:: python

   import racecar_modules as modules

The behaviors and transitions of the car's Modules app
(``http://<car>:8097``) as functions, for a program made of states. The app's
Code button writes programs that use them, and you can write one yourself.

A behavior drives: ``line_follow``, ``wall_follow``, ``marker_follow``,
``car_follow``, ``waypoint_follow``, ``instruction_follow``, ``manual_drive``
and ``stop``. Call one in each ``update()``. A question ends a state: ``marker_seen``, ``line_lost``,
``path_clear``, ``distance_driven`` and the others return True or False.

.. code-block:: python

   import racecar_core
   import racecar_modules as modules

   rc = racecar_core.create_racecar()
   state = ""


   def start():
       global state
       state = "Hallway"
       modules.restart()
       rc.drive.set_max_speed(0.25)


   def update():
       global state
       modules.begin(rc, state)

       if state == "Hallway":
           modules.wall_follow(speed=0.8)
           if modules.marker_seen(marker_id=7, size=90, marker_type="5x5"):
               state = "Wait"

       elif state == "Wait":
           modules.stop()
           if modules.time_passed(3):
               state = "Hallway"


   if __name__ == "__main__":
       rc.set_start_update(start, update)
       rc.go()

An action shows, saves or records something. Call ``show_text``, ``led_pattern``
and ``capture_image`` beside the behavior of a state; ``capture_image`` saves one
picture when the state starts or ends. Call ``record`` once in ``start()``.

.. code-block:: python

       if state == "Hallway":
           modules.wall_follow(speed=0.8)
           modules.show_text("Hallway")
           modules.led_pattern("chase", color="#ff8000")
           modules.capture_image("color")

- ``capture_image`` and ``record`` work on the car only; the simulator prints one
  warning. Pictures go to a Camera Label dataset with the name of the program's
  file. A recording pauses while RB is released.
- ``begin`` comes first in ``update()``. It notices a new state by its name.
  Where a state goes back to itself, call ``restart``.
- ``waypoint_follow`` and ``at_waypoint`` use the map loaded on the car. Name it
  once in ``start()`` with ``set_map``; with another map the car stands.
  ``waypoint_follow`` ends with ``waypoints_finished`` or
  ``waypoint_unreachable``: ask for both.
- When RB is released for 15 seconds, ``waypoint_follow`` gives up and
  ``waypoint_unreachable`` is True.
- The car does not stop for what is in its path. ``set_safety_stop`` makes it
  wait and leave a gap.
- A sensor that stops sending is not noticed: the last picture or scan stays in
  use.
- Markers are 5x5 on the car and 6x6 in the simulator. The simulator has no
  object detections and no navigation: there ``waypoint_follow`` stands still.
- ``distance_driven`` and ``car_stuck`` read the wheel encoder: wheels that spin
  on the spot count as driving.

.. automodule:: racecar_modules
   :members:
   :exclude-members: MARKER_TYPES, WALL_MODES
