# Car Data in the Simulator

The simulator can connect to a RACECAR Neo, build a map with it, and turn a recording of a real drive into a level. This guide needs simulator v2.9.7 or newer. Connecting needs a car on driver v0.9.4 or newer; opening a recording from a file needs no car.

## Connection

1. Join the car's own Wi-Fi network, `racecar-neo-<car ID>`. It has no internet, so open this guide before you join. A network the car is also on works too, unless it blocks traffic between devices, as some campus networks do.
2. Open the car's home page, `http://<car address>:8080`. Under **Tools**, open **Sim Link** and turn on **Simulator connection**. The switch works only while teleop is running, and it is off again after the car restarts.
3. In the simulator, select **Connect** on the Home screen.
4. Enter the car's address. On the car's own network it is `10.42.0.1`. Leave the ports at `9090` and `8084`.
5. Select **Connect**. Cars you connected to before are listed under **Recent**.

The simulated car now follows the real one inside the car's map. Your Python program does not drive the real car through this connection. Press Esc or select **Disconnect** to leave.

Select **Disconnect** before you change to another car. Every car has the address `10.42.0.1` on its own network. Join the other car's network, then connect again.

Anyone on the same network can connect while **Simulator connection** is on. Turn it off when you are done.

The panel on the left shows:

| Row | Meaning |
| --- | ------- |
| Mode | The map the car uses, or `No map` |
| Pose | `Map`: position from the car's map. `Odometry`: position estimated from the car's motion. `Position uncertain`: the car turns gray until its position agrees with the map again |
| World | Size of the map |
| Scan | How much of the LIDAR scan lies on the map's walls |
| Battery | Battery voltage |
| Link | Time for a message to reach the car and return |

## Map of a Room

1. Stop the car and end any program that drives it. If Web Teleop, Line Follow, or Wall Follow is open, select **Clear apps** on the car's home page, then turn on **Simulator connection** again. Mapping does not start while one of them runs.
2. Type a name for the map and select **Start mapping**.
3. Drive the real car around the room and return to where you started. Walls appear as the car sees them. On the gamepad, hold LB; the left stick sets the speed and the right stick steers. The car limits its speed to about 0.5 m/s while mapping.
4. Select **Save**. The map stays on the car and is copied to your computer. Save before you stop, or the map may be lost.
5. Select **Stop** to end the run.
6. Select **Save world**. The room is now a level in **Map select > Mapped Worlds**.

Without a gamepad, open **Mapper** under **Autonomy** on the car's home page, turn on **Safety override**, and use the **Drive** panel. Keep that page in front while you drive.

## Recordings

The **Recordings** panel lists what the car has recorded.

1. Select **Record**, drive the car, then select **Stop**.
2. Select **Download** beside the recording. The car prepares the file first, which can take a while for a long recording.
3. Select **Open**. The simulator leaves the car and opens the recording as a world.

You can also record on the car and open the file later. Before you record, load a saved map in **Mapper** and let the car find its position, so that the recording has a map to build the world from.

1. On the car's home page, under **Tools**, open **Data Capture**. Choose the **Simulator** preset, enter the kind of floor under **Floor** (for example `carpet`), select **Start**, drive, then select **Stop**.
2. Under **Tools**, open **Data Review** and open the recording. Select the save icon to the right of **Split** to download it as a `.zip` file. Do not unzip it.
3. In the simulator, select **Map select > Mapped Worlds > Open package** and type the path to the file.

## Recorded Drives

Select a world made from a recording in **Mapped Worlds**, then **View recording**. The viewer shows the path on the map, colored by speed, from `S` (start) to `E` (end). **Play** moves through the drive, and these tabs follow it:

- **Plots**: the car's measurements over time.
- **Topics**: every topic in the recording, with its message count and rate.
- **Mission**: the steps of an autonomous mission, when the recording has one.

## Practice in a Mapped World

A mapped world works like any Exploration level: drive it with the keyboard, or run your Python program in it. Your program needs no changes.

Settings for the selected world:

| Setting | Effect |
| ------- | ------ |
| Wall height | Height of the walls. The map is flat, so every wall has the same height |
| Remove specks | Size of the small marks to remove from the map |
| Close open edges | Puts walls where the map ends without one |
| Floor | How far the car rolls after its speed is set to 0. `Default` is the simulator's own floor |

The simulator measures a floor from the recording itself. It is named after the text in **Floor** on the car's **Data Capture** page, or after the recording if that was left empty. Another recording with the same name gets a number, such as `carpet_2`. The field is empty again for each new recording, and it cannot be filled in after the recording ends. To give it enough to measure, include at least two straight stops driving forward and two in reverse: drive straight at a steady speed of at least 0.5 m/s, release the throttle, and let the car roll to a full stop. Wait about a second before the next run. A recording without enough stops uses the `Default` floor. Only stopping is measured, not how well the tires grip in turns.

## Messages

| Message | Remedy |
| ------- | ------ |
| `Cannot reach ... Join the car's network.` | Check your Wi-Fi network and the address |
| `Sim Link is off on ...` | Open **Sim Link** under **Tools** on the car's home page and turn on **Simulator connection** |
| `The Mapper is not running on ...` | Wait a minute if the car just started; otherwise restart the car |
| `No answer from ...` | Wait until the car has finished starting, and check the address |
| `This car's software is too old for this simulator.` | Update the car's driver |
| `This car needs a newer simulator.` | Update the simulator |
| `The car is driving. Stop it to start mapping.` | End the program that drives the car, or select **Clear apps** on the car's home page and turn on **Simulator connection** again. Then start mapping again |
| `No answer from the car. It may still be mapping. Select Stop again.` | Select **Stop** again |
| `Another car answered: ...` | Select **Disconnect**, check which car's network you joined, then connect again |
| `Map name already used on the car` | Type another name |
| `The downloaded recording is damaged. ...` | Select **Download** again |
| `The car could not prepare the recording` | Wait a minute, then select **Download** again |
| `The car's storage is full` | Delete recordings you no longer need on the car |
