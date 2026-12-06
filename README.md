# xArm 5 Pendant

A Python driver and a local 3D control panel for a UFACTORY xArm 5 with a BIO gripper.

- `xarm5.XArm5` — the driver. A thin, cautious layer over UFACTORY's own SDK (`xarm-python-sdk`).
- `xarm5-panel` — a control panel that runs on this computer and opens in the browser. The 3D arm is
  UFACTORY's published `xArm5(XF1300)` CAD model, posed live from the arm's joint angles.
- A built-in simulator, so both work with no arm attached.

## Install

Python 3.10 or newer.

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install -e ".[dev]"
```

## Run the panel

Against the arm (default address `192.168.0.10`):

```bash
.venv/bin/xarm5-panel --ip 192.168.0.10
```

With no hardware:

```bash
.venv/bin/xarm5-panel --sim
```

Options: `--port 8765`, `--no-connect` (start disconnected and connect from the page),
`--no-browser` (do not open the page). `python -m xarm5.server` is the same command.

The panel answers only on this computer (`localhost`). Closing it stops the arm if it is moving,
then disconnects; it does not power the motors down.

### Using it

| | |
|---|---|
| **STOP** (or `Space` / `Esc` anywhere on the page) | Stops the arm at once; it holds position. It does not stop the gripper's fingers mid-stroke. |
| **Power** | Enable / Disable the motors, clear a controller or gripper error. |
| **Move → Joints** | Drag a slider or type an angle to *preview* a pose in orange. Nothing moves until **Move to target**. `−` / `+` jog one joint by the chosen step. **Home** goes to all joints 0°. One move at a time: the motion keys lock while the arm is moving. |
| **Move → Straight line** | Jog the tool point in X / Y / Z (mm) or turn it about the vertical (yaw turns go at the Joints speed). Needs the wrist level; **Level wrist** fixes that. |
| **BIO gripper** | Enable, Open, Close, finger speed. Open and Close act at once, even while the arm is moving. |

Orange keys move the arm. Red is only for STOP and faults.

The STOP on the page is a software stop sent over the network. It is not a substitute for the
red emergency-stop button on the controller: if the panel says it is offline or the arm is not
responding, the page cannot reach the arm — use the physical button.

## Use the driver from Python

```python
from xarm5 import XArm5, XArmError

with XArm5("192.168.0.10") as arm:        # XArm5(simulate=True) needs no hardware
    print(arm.state())                     # joints, tool point, errors, gripper …

    arm.enable()
    arm.set_speed(joint=20, linear=50)     # deg/s and mm/s

    arm.move_joints([0, 20, -50, 30, 0])   # degrees, J1..J5
    arm.jog_joint(1, +5)                   # J1 by +5°
    arm.jog_cartesian(dz=-10)              # tool point 10 mm down, in a straight line
    arm.move_to(250, 0, 150, yaw=0)        # mm, base frame

    arm.gripper_enable()
    arm.gripper_close()
    arm.gripper_open()

    arm.home()
```

Every motion call blocks until the move finishes; pass `wait=False` to return at once. With
`wait=False`, `move_joints`, `move_to` and `home` queue behind a move already running, while the
relative ones (`jog_joint`, `jog_cartesian`, `level_wrist`) are refused until the arm is at rest.
`arm.is_moving()` asks the controller directly; `arm.state()` is the last report, up to a fifth
of a second old.

`arm.stop()` can be called from another thread; it raises only if the arm does not confirm the
stop. Leaving the `with` block on an error (Ctrl-C included), or with a move still running, stops
the arm before disconnecting. Anything the arm refuses raises `XArmError` with the controller's
own explanation; a malformed argument raises `ValueError` before anything is sent. `arm.sdk` is
the underlying `XArmAPI` object if you need something the driver does not wrap.

### What the driver will not do

- Move while the arm is not enabled, has an uncleared error, or has stopped reporting.
- Send a joint target outside the joint limits, or one that is not five finite numbers.
- Exceed 60 °/s or 200 mm/s, or jog further than 30° / 100 mm in one step. A turn of the tool in
  place goes by the joint speed, since the controller reads its speed in °/s.
- Jog, or level the wrist, while the arm is still moving, or work a jog out from a stale pose: it
  reads the pose from the controller first.
- Start a straight-line move with the wrist tilted. The xArm 5 has five axes, so in straight-line
  moves the flange must stay level (`J2 + J3 + J4 = 0`); `level_wrist()` turns J4 to make it so.
- Start a straight-line move to a point it can tell is out of reach.
- Change the tool port's baud rate, except in `gripper_enable()` when the port is not already at
  the BIO gripper's 2,000,000 baud.

## Things to know about this arm

- **Network.** The arm's address is `192.168.0.10`, on the same network as this computer's
  Wi-Fi (router `192.168.0.1`). Keep that address out of the router's hands: either the
  router's DHCP pool starts above `.10`, or `.10` is reserved there for the control box
  (hardware address `04:2B:58:25:D1:60`). The control box has no password, so any device on
  that network can command the arm.
- **Before 2026-12-06** the arm was at `192.168.1.195` on a direct cable to this computer's USB
  Ethernet adapter, which was set to `192.168.1.50` for it. Do not set that adapter to
  `192.168.0.1`: that is the router's own address. To drop its fixed address:

  ```bash
  networksetup -setdhcp "USB 10/100/1000 LAN"
  ```

- **If the arm's address is ever lost:** with the control box off, bridge RI0 to GND, power on
  and wait for the beep. UFACTORY's manual says this resets it to `192.168.1.111`; remove the
  jumper afterwards.

- **Tool load and tool point are not set on the controller.** The tool-point readout is the
  flange centre, not the fingertips, and the controller does not know the gripper's weight. Set
  both in UFACTORY Studio (or with `arm.sdk.set_tcp_offset` / `set_tcp_load`) before relying on
  collision detection or fingertip coordinates.
- **The 3D model is the nominal arm.** The controller's own calibrated kinematics differ from it
  by about 1.3 mm at the tool point. The numbers in the readout come from the controller.
- **The gripper drawn in the 3D view** is UFACTORY's BIO gripper mesh, mounted in an assumed
  orientation. The fingers show open / closed as last commanded, not a measured width.
- **"Pose not confirmed"** appears when the reported joint angles and tool point disagree —
  normally because the emergency stop is pressed in, when the controller reports all joints as 0.

## Development

```bash
.venv/bin/python -m pytest
```

The tests run against the simulator, and check that the simulator accepts nothing the real SDK
would reject. `tools/page_checks.js` is a Playwright script for the page's keyboard and preview
rules; its header says how to run it against a simulator.

The meshes in `xarm5/web/models` were generated once from UFACTORY's STEP file:

```bash
.venv/bin/pip install -e ".[convert]"
```

```bash
.venv/bin/python tools/convert_step.py "xArm5(XF1300).STEP" --gripper-dir path/to/bio
```

`--gripper-dir` is `xarm_description/meshes/gripper/bio` from UFACTORY's `xarm_ros` repository.
three.js is vendored in `xarm5/web/vendor`, so the panel works offline.
