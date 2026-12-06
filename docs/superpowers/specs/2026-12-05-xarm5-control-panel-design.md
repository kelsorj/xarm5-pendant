# xArm 5 + BIO gripper: driver and 3D control panel

Approved 2026-12-05.

## Intent

Control a UFACTORY xArm 5 (XF1300) with a BIO gripper from the Mac it is
cabled to: by hand through a control panel, and from the owner's own Python.

## Goals

- A small Python driver package that is pleasant to script against.
- A control panel whose centrepiece is a live 3D view of the arm, built from
  UFACTORY's published STEP model, mirroring the real arm.
- Everything usable with no hardware attached (simulated arm).

## Non-goals

- Reimplementing UFACTORY's wire protocol.
- Trajectory recording, Blockly-style programming, multi-arm support.
- Plate-handling or instrument-integration helpers (not requested; the driver
  should not make them hard to add later).

## Anti-goals

- The arm moving when the person at the panel did not clearly ask it to.
- A panel that looks connected and healthy when it is not.

## Constraints

- Arm controller is on the Mac's USB-Ethernet adapter. Factory addresses are
  `192.168.1.xxx`; the adapter is moved to `192.168.1.50/24` to reach it.
- STEP model has base, five links and tool head as separate parts. No gripper.
- macOS, Python 3.12, browser already on the machine.

## Approaches

1. **Driver on the vendor SDK + local web panel (picked).** The driver wraps
   `xarm-python-sdk` 1.18.x behind a small typed class; a FastAPI server
   streams state over a WebSocket to a three.js page. Vendor keeps the
   protocol right; the browser gives the best 3D for the least code.
2. **From-scratch protocol driver.** Full control and no dependency, but it
   duplicates maintained vendor code and risks subtle motion bugs on real
   hardware. Rejected.
3. **Native desktop app (Qt).** One window, no server, but the 3D view is a
   much heavier lift and looks worse. Rejected.

## Design

- `xarm5/driver.py`: `XArm5` class. Connect, enable, clear errors, joint
  and Cartesian moves, jog steps, stop, go home, BIO gripper enable / open /
  close / speed, one `state()` snapshot (joints, TCP pose, mode, state, error
  and warning codes with readable text, gripper status). Raises a clear
  exception on any non-zero SDK return code.
- `xarm5/sim.py`: a stand-in for the SDK object with the same surface the
  driver uses, so the driver code path is identical with or without hardware.
- `xarm5/kinematics.py`: forward kinematics for the 3D view and simulator,
  taken from UFACTORY's published xArm 5 link parameters.
- `tools/convert_step.py`: one-time conversion of the STEP into one mesh per
  link, expressed in that link's own frame.
- `server.py`: FastAPI. REST for commands, WebSocket for ~20 Hz state.
- `web/`: three.js scene, joint sliders, Cartesian jog pad, gripper controls,
  speed limit, connection and error readout, always-visible STOP.

## Safety behaviour

- Panel starts disabled; motion controls are inert until Enable is pressed.
- Slider drags show a ghost preview; the arm moves only on an explicit Move.
- Jog buttons move a bounded step per click.
- Speed is capped in the driver, with a low default.
- STOP is always visible and bound to a key.
- Development: read-only against the real arm; motion is tested in simulation
  until the owner says otherwise.

## Left to the builder

Visual design of the panel, mesh decimation level, exact REST shapes, and
whether the BIO gripper is drawn from UFACTORY's separately published model
or a simple stand-in (try the published model first).
