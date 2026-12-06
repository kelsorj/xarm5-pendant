"""Driver for the UFACTORY xArm 5 with a BIO gripper.

    from xarm5 import XArm5

    with XArm5("192.168.0.10") as arm:
        arm.enable()
        arm.move_joints([0, 20, -50, 30, 0])
        arm.jog_cartesian(dz=-20)
        arm.gripper_close()
        print(arm.state().tcp)

Everything is in millimetres and degrees. Every command either does what it
says or raises: ``ValueError`` for a malformed or out-of-range request
(nothing is sent to the arm), ``XArmError`` when the arm refuses or fails.

The driver sits on UFACTORY's own SDK. ``arm.sdk`` is that SDK object, for
anything not wrapped here. Pass ``simulate=True`` to run without hardware.
"""

from __future__ import annotations

import logging
import math
import re
import numbers
import socket
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np

from . import kinematics as kin
from .errors import (XArmError, describe_api_code, describe_controller_error,
                     describe_controller_warn, describe_gripper_error, load_sdk)
from .sim import SimArm

log = logging.getLogger("xarm5.driver")

BIO_GRIPPER_BAUD = 2000000
_HAS_ERROR = 1               # reply status while an error is latched
_HAS_WARN = 2                # reply status while a warning is latched
_TURN_ONLY_MM = 0.01         # a straight-line move shorter than this is a turn in place

GRIPPER_FAULT_UNKNOWN = -1   # the gripper says it has a fault but its error register did not answer
POSE_TOLERANCE_MM = 10.0     # controller calibration differs from the nominal model by about 1 mm
_NEVER = float("-inf")       # time of the last state report, before there has been one
_REPORT_MARGIN = 0.05        # a report this soon after a command may predate its effect
STILL_MOVING = "The arm is still moving. Wait for it to stop, or press STOP."

_STATE_TEXT = {1: "moving", 2: "ready", 3: "paused", 4: "stopped", 5: "stopped", 6: "stopping"}
_MODE_TEXT = {0: "position control", 1: "servo mode", 2: "manual (teach) mode",
              4: "joint velocity mode", 5: "Cartesian velocity mode",
              6: "joint online planning mode", 7: "Cartesian online planning mode"}


def _blank_gripper() -> dict:
    return {"available": False, "enabled": False, "position": "unknown", "moving": False,
            "holding": False, "error_code": 0, "error_text": ""}


@dataclass
class ArmState:
    """One snapshot of the arm. Angles in degrees, lengths in millimetres."""

    connected: bool = False
    simulated: bool = False
    ip: str | None = None
    version: str = ""
    responding: bool = False     # state reports are arriving
    enabled: bool = False        # all five motors are powered
    ready: bool = False          # a motion command would be accepted right now
    moving: bool = False
    mode: int = 0
    state: int = 0
    state_text: str = "disconnected"
    error_code: int = 0
    error_text: str = ""
    warn_code: int = 0
    warn_text: str = ""
    joints: list[float] = field(default_factory=lambda: [0.0] * kin.NUM_JOINTS)
    tcp: list[float] = field(default_factory=lambda: [0.0] * 6)   # x y z roll pitch yaw
    tcp_offset: list[float] = field(default_factory=lambda: [0.0] * 6)
    level: bool = True           # flange level, so Cartesian moves are possible
    pose_known: bool = True      # the joint angles and the tool point agree with each other
    gripper: dict = field(default_factory=_blank_gripper)
    speed: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _firmware(report: str) -> str:
    """The firmware number from the controller's version report.

    The controller answers with the whole report ("5,5,XF1305,AC1304,v2.8.2");
    people want the "v2.8.2" at the end of it.
    """
    found = re.search(r"v?\d+\.\d+\.\d+", report)
    return found.group(0) if found else report


def _pose_agrees(joints: Sequence[float], tcp: Sequence[float], offset: Sequence[float]) -> bool:
    """Whether the reported tool point is where the reported joint angles put it.

    A controller with no servo power (emergency stop pressed in) answers with
    joint angles of zero and a stale tool point; the two then disagree, which
    is how to tell the angles are not real.
    """
    flange = kin.link_transforms(joints)[-1]
    expected_mm = (flange[:3, 3] + flange[:3, :3] @ (np.asarray(offset[:3], float) / 1000.0)) * 1000.0
    return float(np.linalg.norm(expected_mm - np.asarray(tcp[:3], float))) < POSE_TOLERANCE_MM


def _floats(values: Any, count: int) -> list[float] | None:
    """``values`` as ``count`` finite floats, or ``None`` if it is not that."""
    try:
        out = [float(v) for v in list(values)[:count]]
    except (TypeError, ValueError):
        return None
    if len(out) != count or not all(math.isfinite(v) for v in out):
        return None
    return out


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    return float(value)


class XArm5:
    MAX_JOINT_SPEED = 60.0     # deg/s
    MAX_LINEAR_SPEED = 200.0   # mm/s
    MAX_JOG_DEG = 30.0         # largest single jog step
    MAX_JOG_MM = 100.0
    MAX_GRIPPER_SPEED = 4000

    def __init__(self, ip: str | None = None, *, simulate: bool = False,
                 joint_speed: float = 20.0, linear_speed: float = 50.0, sdk: Any = None):
        self.ip = ip
        self.simulate = simulate or isinstance(sdk, SimArm)
        self.joint_speed = 20.0
        self.linear_speed = 50.0
        self.set_speed(joint=joint_speed, linear=linear_speed)
        self.joint_acc = 200.0       # deg/s^2, gentler than the SDK default of 500
        self.linear_acc = 500.0      # mm/s^2, gentler than the SDK default of 2000
        self.gripper_speed = 2000
        self.report_timeout = 2.0    # seconds without a state report before "not responding"
        self.first_report_timeout = 1.0   # how long connect() waits for the first one
        self._sdk = sdk
        self._owns_sdk = sdk is None
        self._lock = threading.Lock()
        self._gripper = _blank_gripper()
        self._gripper_port_ok = False
        self._has_reports = False
        self._last_report = _NEVER
        self._reported = threading.Event()
        self._move_sent = _NEVER     # when the last non-blocking move was accepted
        self._fresh_joints: tuple[float, list[float]] | None = None

    # ------------------------------------------------------------ connection
    @property
    def sdk(self) -> Any:
        """The underlying vendor SDK object (``xarm.wrapper.XArmAPI``) or simulator."""
        return self._sdk

    def connect(self) -> "XArm5":
        if self._sdk is None:
            if self.simulate:
                self._sdk = SimArm()
            else:
                self._probe(self.ip)
                api, _codes = load_sdk()
                # baud_checkset=False: left on, the SDK changes the tool port's baud
                # rate (and reboots the tool) from inside ordinary gripper calls,
                # status reads included. Here that only happens in gripper_enable().
                self._sdk = api(self.ip, is_radian=False, do_not_open=True, baud_checkset=False)
        try:
            self._sdk.connect()
        except Exception as exc:
            self._drop_sdk()
            raise XArmError(f"Could not connect to the arm at {self.ip}: {exc}") from exc
        if not self._sdk.connected:
            self._drop_sdk()
            raise XArmError(f"Could not connect to the arm at {self.ip}.")
        # The SDK's values are blanks until the controller's first state report.
        # Wait for it, so state() is true the moment connect() returns; an arm
        # that stays silent shows as "not responding" rather than as blanks.
        self._last_report = _NEVER
        self._move_sent = _NEVER
        self._reported.clear()
        register = getattr(self._sdk, "register_report_callback", None)
        self._has_reports = callable(register)
        if self._has_reports:
            register(self._on_report)
            self._reported.wait(self.first_report_timeout)
        self._gripper = _blank_gripper()
        self._gripper_port_ok = self._tool_port_is_set_for_gripper()
        self.refresh_gripper()
        return self

    def disconnect(self) -> None:
        sdk = self._sdk
        if sdk is None:
            return
        try:
            sdk.disconnect()
        finally:
            self._gripper = _blank_gripper()
            self._gripper_port_ok = False
            self._fresh_joints = None
            self._drop_sdk()

    def __enter__(self) -> "XArm5":
        return self.connect()

    def __exit__(self, exc_type, *_exc) -> None:
        # Once the script lets go nobody is watching the arm, so it must not be
        # left moving: stop it if the block is left on an error (Ctrl-C included)
        # or with a move still running.
        try:
            if exc_type is not None or self.is_moving():
                self.stop()
        except Exception:
            log.exception("could not stop the arm while leaving the with-block")
        finally:
            self.disconnect()

    def _drop_sdk(self) -> None:
        if self._owns_sdk:
            self._sdk = None

    @staticmethod
    def _probe(ip: str | None) -> None:
        """Fail fast and clearly if nothing is listening at ``ip``."""
        if not ip:
            raise XArmError("No IP address given for the arm.")
        try:
            with socket.create_connection((ip, 502), timeout=2.0):
                pass
        except OSError as exc:
            raise XArmError(
                f"No xArm controller answered at {ip} (port 502): {exc}. "
                "Check the cable, that the controller is on, and that this computer "
                "has an address on the same subnet.") from exc

    def _on_report(self, _data: Any = None) -> None:
        self._last_report = time.monotonic()
        self._reported.set()

    @property
    def _connected(self) -> bool:
        sdk = self._sdk
        try:
            return bool(sdk is not None and sdk.connected)
        except Exception:
            return False

    # ----------------------------------------------------------------- state
    def state(self) -> ArmState:
        """A snapshot of the arm. Never raises and never talks to the arm."""
        speed = {"joint": self.joint_speed, "linear": self.linear_speed,
                 "max_joint": self.MAX_JOINT_SPEED, "max_linear": self.MAX_LINEAR_SPEED}
        base = ArmState(simulated=self.simulate, ip=self.ip, speed=speed)
        sdk = self._sdk
        if not self._connected:
            return base

        def read(name: str, default: Any) -> Any:
            try:
                value = getattr(sdk, name)
            except Exception:
                return default
            return default if value is None else value

        now = time.monotonic()
        responding = not self._has_reports or (now - self._last_report) < self.report_timeout
        joints = _floats(read("angles", None), kin.NUM_JOINTS) or [0.0] * kin.NUM_JOINTS
        tcp = _floats(read("position", None), 6) or [0.0] * 6
        tcp_offset = _floats(read("tcp_offset", None), 6) or [0.0] * 6
        pose_known = _pose_agrees(joints, tcp, tcp_offset)   # both from the same report
        fresh = self._fresh_joints
        if fresh is not None and now - fresh[0] < 0.5:
            joints = list(fresh[1])
        motors = read("motor_enable_states", None)
        try:
            enabled = len(motors) >= kin.NUM_JOINTS and all(int(m) == 1 for m in motors[:kin.NUM_JOINTS])
        except TypeError:
            enabled = False
        error = int(read("error_code", 0) or 0)
        warn = int(read("warn_code", 0) or 0)
        st = int(read("state", 0) or 0)
        mode = int(read("mode", 0) or 0)
        ready = responding and enabled and error == 0 and mode == 0 and st in (1, 2)
        moving = responding and (st == 1 or (st == 2 and self._move_unreported()))
        if not responding:
            text = "not responding"
        elif st == 2 and not enabled:
            text = "motors off"
        else:
            text = _STATE_TEXT.get(st, f"state {st}")
        return ArmState(
            connected=True, simulated=self.simulate, ip=self.ip,
            version=_firmware(str(read("version", ""))), responding=responding, enabled=enabled,
            ready=ready, moving=moving, mode=mode, state=st, state_text=text,
            error_code=error, error_text=describe_controller_error(error),
            warn_code=warn, warn_text=describe_controller_warn(warn),
            joints=joints, tcp=tcp,
            tcp_offset=tcp_offset, level=kin.is_level(joints), pose_known=pose_known,
            gripper=dict(self._gripper), speed=speed)

    def is_moving(self) -> bool:
        """Ask the controller, right now, whether the arm is moving.

        ``state().moving`` comes from the last state report, which can be a
        fifth of a second old. Raises if the controller does not answer.
        """
        return self._moving_now(self._require_connected())

    def _move_unreported(self) -> bool:
        """A non-blocking move was accepted and no state report has shown it yet."""
        return self._has_reports and self._last_report < self._move_sent + _REPORT_MARGIN

    def _moving_now(self, sdk: Any) -> bool:
        if self._move_unreported():
            return True
        try:
            code, st = sdk.get_state()
        except Exception as exc:
            raise XArmError(f"The arm did not say whether it is moving: {exc}") from exc
        if code != 0:
            raise XArmError("The arm did not say whether it is moving: "
                            f"{describe_api_code(code)}.", code, "api")
        return int(st) == 1

    def _require_still(self) -> Any:
        """Ready, and not moving: a relative move only makes sense from rest."""
        sdk = self._require_ready()
        if self._moving_now(sdk):
            raise XArmError(STILL_MOVING)
        return sdk

    def _joints_now(self, sdk: Any) -> list[float]:
        """The joint angles, read from the controller rather than the last report."""
        code, angles = sdk.get_servo_angle(is_radian=False)
        joints = _floats(angles, kin.NUM_JOINTS) if code == 0 else None
        if joints is None:
            raise XArmError("The arm did not report its joint angles.", code, "api")
        return joints

    def _tcp_now(self, sdk: Any) -> list[float]:
        """The tool point, read from the controller rather than the last report."""
        code, pose = sdk.get_position(is_radian=False)
        tcp = _floats(pose, 6) if code == 0 else None
        if tcp is None:
            raise XArmError("The arm did not report its tool position.", code, "api")
        return tcp

    def _sent(self, wait: bool) -> None:
        if not wait:
            self._move_sent = time.monotonic()

    def refresh_joints(self) -> bool:
        """Ask the controller for the joint angles right now.

        The SDK's own state reports arrive five times a second; a display that
        wants smoother motion can call this more often. Returns ``False`` if
        the controller did not answer. Never raises.
        """
        if not self._connected:
            return False
        try:
            code, angles = self._sdk.get_servo_angle(is_radian=False)
        except Exception:
            return False
        joints = _floats(angles, kin.NUM_JOINTS) if code == 0 else None
        if joints is None:
            return False
        self._fresh_joints = (time.monotonic(), joints)
        return True

    # ---------------------------------------------------------- power, state
    def enable(self) -> None:
        """Power the motors and put the arm in position control, ready to move."""
        sdk = self._require_connected()
        error = int(getattr(sdk, "error_code", 0) or 0)
        if error:
            raise XArmError(
                f"Cannot enable: {describe_controller_error(error)}. Clear the error first.",
                error, "controller")
        self._check(sdk.motion_enable(True), "Enabling the motors")
        self._check(sdk.set_mode(0), "Selecting position control")
        self._check(sdk.set_state(0), "Starting the arm")
        # The SDK reports success for these calls regardless, so look at the arm.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            s = self.state()
            if s.ready or s.error_code:
                break
            time.sleep(0.05)
        s = self.state()
        if s.error_code:
            raise XArmError(f"The arm reported an error while enabling: {s.error_text}",
                            s.error_code, "controller")
        if not s.ready:
            raise XArmError(
                f"The arm did not become ready after enabling (it reports '{s.state_text}', "
                f"motors {'on' if s.enabled else 'off'}).")

    def disable(self) -> None:
        """Stop and switch the motors off (the brakes hold the arm)."""
        sdk = self._require_connected()
        self._check(sdk.set_state(4), "Stopping the arm")
        self._move_sent = _NEVER
        self._check(sdk.motion_enable(False), "Switching the motors off")

    def clear_errors(self) -> None:
        """Clear latched errors and warnings on the controller and gripper."""
        sdk = self._require_connected()
        # These two answer with the controller's status, which still flags
        # whichever of the pair is left (1 = an error, 2 = a warning). That is
        # not a failure of the call, so clear both and then look at the arm.
        for call, what in ((sdk.clean_error, "Clearing the error"),
                           (sdk.clean_warn, "Clearing the warning")):
            code = call()
            if code not in (0, None, _HAS_ERROR, _HAS_WARN):
                self._check(code, what)
        if self._gripper_port_ok and self._gripper["error_code"]:
            self._check(sdk.clean_bio_gripper_error(), "Clearing the gripper error")
        self.refresh_gripper()
        code, left = sdk.get_err_warn_code()
        error = int(left[0] or 0) if code == 0 else int(getattr(sdk, "error_code", 0) or 0)
        if error:
            raise XArmError(f"The error did not clear: {describe_controller_error(error)}",
                            error, "controller")

    def stop(self) -> None:
        """Halt immediately and discard queued motion. Safe to call at any time."""
        if not self._connected:
            return
        try:
            self._sdk.emergency_stop()
        except Exception as exc:
            raise XArmError(f"STOP could not be sent: {exc}") from exc
        if self._connected and int(getattr(self._sdk, "state", 4) or 0) not in (4, 5, 6):
            raise XArmError("The arm did not confirm the stop.")
        self._move_sent = _NEVER

    # ---------------------------------------------------------------- motion
    def set_speed(self, joint: float | None = None, linear: float | None = None) -> None:
        """Set the default speeds (deg/s and mm/s), clamped to the driver's caps."""
        if joint is not None:
            self.joint_speed = min(max(_number(joint, "joint speed"), 1.0), self.MAX_JOINT_SPEED)
        if linear is not None:
            self.linear_speed = min(max(_number(linear, "linear speed"), 1.0), self.MAX_LINEAR_SPEED)

    def move_joints(self, angles: Sequence[float], speed: float | None = None,
                    wait: bool = True) -> None:
        """Move all five joints to ``angles`` (degrees)."""
        target = self._validate_joints(angles)
        sp = self._speed(speed, self.joint_speed, self.MAX_JOINT_SPEED)
        sdk = self._require_ready()
        self._check(sdk.set_servo_angle(angle=target, speed=sp, mvacc=self.joint_acc,
                                        wait=wait, is_radian=False), "The joint move")
        self._sent(wait)

    def jog_joint(self, joint: int, delta_deg: float, speed: float | None = None,
                  wait: bool = True) -> None:
        """Turn one joint (1-5) by ``delta_deg`` from where it is now."""
        if isinstance(joint, bool) or not isinstance(joint, int) or not 1 <= joint <= kin.NUM_JOINTS:
            raise ValueError(f"joint must be 1 to {kin.NUM_JOINTS}, got {joint!r}")
        delta = self._step(delta_deg, self.MAX_JOG_DEG, "°")
        target = self._joints_now(self._require_still())
        target[joint - 1] += delta
        self.move_joints(target, speed=speed, wait=wait)

    def home(self, speed: float | None = None, wait: bool = True) -> None:
        """Go to the zero pose (all joints at 0°)."""
        sp = self._speed(speed, self.joint_speed, self.MAX_JOINT_SPEED)
        sdk = self._require_ready()
        self._check(sdk.move_gohome(speed=sp, mvacc=self.joint_acc, wait=wait, is_radian=False),
                    "Going home")
        self._sent(wait)

    def level_wrist(self, speed: float | None = None, wait: bool = True) -> None:
        """Turn J4 so the flange is level again, which re-enables Cartesian moves."""
        target = self._joints_now(self._require_still())
        target[3] = -(target[1] + target[2])
        self.move_joints(target, speed=speed, wait=wait)

    def move_to(self, x: float, y: float, z: float, yaw: float | None = None,
                speed: float | None = None, wait: bool = True) -> None:
        """Move the tool in a straight line to ``(x, y, z)`` mm, optionally turning to ``yaw``.

        The xArm 5 has five axes, so the tool always points straight down in
        Cartesian moves; only its rotation about the vertical (yaw) can change.
        """
        x, y, z = _number(x, "x"), _number(y, "y"), _number(z, "z")
        if yaw is not None:
            yaw = _number(yaw, "yaw")
        if speed is not None:
            self._speed(speed, self.linear_speed, self.MAX_LINEAR_SPEED)   # reject a bad one early
        sdk = self._require_ready()
        # Read the pose from the controller: the last report can be mid-move.
        joints, tcp = self._joints_now(sdk), self._tcp_now(sdk)
        if not kin.is_level(joints):
            raise XArmError(
                "Cartesian moves need the flange level, and it is tilted "
                f"{kin._wrap(joints[1] + joints[2] + joints[3]):.1f}°. "
                "Level the wrist first (level_wrist), or use joint moves.")
        yaw = tcp[5] if yaw is None else yaw
        offset = self.state().tcp_offset
        simple_tool = all(abs(v) < 1e-6 for v in offset[:2] + offset[3:])
        if simple_tool and kin.ik_level(x, y, z, yaw, tcp_z_mm=offset[2], ref_deg=joints) is None:
            raise XArmError(
                f"The point x {x:.1f}, y {y:.1f}, z {z:.1f} mm is out of reach "
                "with the flange level.")
        if math.dist((x, y, z), tcp[:3]) < _TURN_ONLY_MM:
            # With no distance to cover the controller reads the speed as deg/s,
            # so a turn in place goes by the joint speed and its cap.
            sp = self._speed(speed, self.joint_speed, self.MAX_JOINT_SPEED)
        else:
            sp = self._speed(speed, self.linear_speed, self.MAX_LINEAR_SPEED)
        self._check(sdk.set_position(x=x, y=y, z=z, roll=tcp[3], pitch=tcp[4], yaw=yaw,
                                     speed=sp, mvacc=self.linear_acc, wait=wait,
                                     is_radian=False), "The straight-line move")
        self._sent(wait)

    def jog_cartesian(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
                      dyaw: float = 0.0, speed: float | None = None, wait: bool = True) -> None:
        """Shift the tool by a small step (mm) and/or turn it about the vertical (deg)."""
        dx, dy, dz = (self._step(v, self.MAX_JOG_MM, " mm") for v in (dx, dy, dz))
        dyaw = self._step(dyaw, self.MAX_JOG_DEG, "°")
        x, y, z, _roll, _pitch, yaw = self._tcp_now(self._require_still())
        self.move_to(x + dx, y + dy, z + dz, yaw=yaw + dyaw, speed=speed, wait=wait)

    # --------------------------------------------------------------- gripper
    def gripper_enable(self) -> None:
        """Enable the BIO gripper, first setting the tool port to its baud rate if needed.

        This is the only place the driver reconfigures the tool port.
        """
        sdk = self._require_connected()
        if not self._tool_port_is_set_for_gripper():
            self._gripper_call(sdk.set_tgpio_modbus_baudrate(BIO_GRIPPER_BAUD),
                               "Setting the tool port up for the gripper")
        self._gripper_call(sdk.set_bio_gripper_enable(True), "Enabling the gripper")

    def gripper_open(self, wait: bool = True) -> None:
        sdk = self._require_connected()
        self._gripper_call(sdk.open_bio_gripper(speed=self.gripper_speed, wait=wait,
                                                wait_motion=False),
                           "Opening the gripper", position="open")

    def gripper_close(self, wait: bool = True) -> None:
        sdk = self._require_connected()
        self._gripper_call(sdk.close_bio_gripper(speed=self.gripper_speed, wait=wait,
                                                 wait_motion=False),
                           "Closing the gripper", position="closed")

    def gripper_set_speed(self, speed: int) -> None:
        """Set the gripper's finger speed (1-4000; the SDK's default is 2000)."""
        value = _number(speed, "gripper speed")
        if not 1 <= value <= self.MAX_GRIPPER_SPEED:
            raise ValueError(f"gripper speed must be 1 to {self.MAX_GRIPPER_SPEED}, got {speed!r}")
        sdk = self._require_connected()
        self._gripper_call(sdk.set_bio_gripper_speed(int(value)), "Setting the gripper speed")
        self.gripper_speed = int(value)

    def refresh_gripper(self) -> dict:
        """Read the gripper's status. Never raises and never reconfigures the tool port
        (the SDK's automatic baud switching is turned off in :meth:`connect`)."""
        current = dict(self._gripper)
        if not self._connected or not self._gripper_port_ok:
            current.update(available=False, enabled=False, moving=False, holding=False)
            self._gripper = current
            return dict(current)
        sdk = self._sdk
        try:
            code, status = sdk.get_bio_gripper_status()
        except Exception:
            code, status = -1, -1
        if code != 0 or status is None or status < 0:
            current.update(available=False, enabled=False, moving=False, holding=False)
        else:
            motion = status & 0x03
            error = self._read_gripper_error(sdk) if motion == 3 else 0
            text = ("The gripper reports a fault but did not say which one."
                    if error == GRIPPER_FAULT_UNKNOWN else describe_gripper_error(error))
            current.update(available=True, enabled=((status >> 2) & 0x03) == 2,
                           moving=motion == 1, holding=motion == 2,
                           error_code=error, error_text=text)
        self._gripper = current
        return dict(current)

    @staticmethod
    def _read_gripper_error(sdk: Any) -> int:
        """The gripper's error code, once its status says it has a fault."""
        try:
            code, error = sdk.get_bio_gripper_error()
        except Exception:
            return GRIPPER_FAULT_UNKNOWN
        return int(error) if code == 0 and error and error > 0 else GRIPPER_FAULT_UNKNOWN

    def _tool_port_is_set_for_gripper(self) -> bool:
        try:
            code, baud = self._sdk.get_tgpio_modbus_baudrate()
        except Exception:
            return False
        return code == 0 and baud == BIO_GRIPPER_BAUD

    def _gripper_call(self, code: int, what: str, position: str | None = None) -> None:
        if code in (0, None):
            self._gripper_port_ok = True
            if position:
                self._gripper["position"] = position
            self.refresh_gripper()
            return
        self.refresh_gripper()
        error = self._gripper["error_code"]
        if error:
            raise XArmError(f"{what} failed: {describe_gripper_error(error)}", error, "gripper")
        raise XArmError(f"{what} failed: {describe_api_code(code)}.", code, "api")

    # ------------------------------------------------------------- internals
    def _require_connected(self) -> Any:
        if not self._connected:
            raise XArmError("The arm is not connected.")
        return self._sdk

    def _require_ready(self) -> Any:
        sdk = self._require_connected()
        s = self.state()
        if s.ready:
            return sdk
        if not s.responding:
            raise XArmError("The arm is not responding. Check the cable and the controller.")
        if s.error_code:
            raise XArmError(f"The arm has an error: {s.error_text}. Clear it, then enable.",
                            s.error_code, "controller")
        if not s.enabled:
            raise XArmError("The arm is not enabled. Enable it first.")
        if s.mode != 0:
            raise XArmError(f"The arm is in {_MODE_TEXT.get(s.mode, f'mode {s.mode}')}. "
                            "Enable it to return to position control.")
        if s.state == 3:
            raise XArmError("The arm is paused. Enable it to continue.")
        raise XArmError("The arm is stopped. Enable it to continue.")

    def _check(self, code: Any, what: str) -> None:
        if code in (0, None):
            return
        error = int(getattr(self._sdk, "error_code", 0) or 0)
        if code == _HAS_ERROR and error:
            raise XArmError(f"{what} failed: {describe_controller_error(error)}",
                            error, "controller")
        raise XArmError(f"{what} failed: {describe_api_code(code)}.", code, "api")

    @staticmethod
    def _validate_joints(angles: Any) -> list[float]:
        problem = f"a joint target must be {kin.NUM_JOINTS} angles in degrees, got {angles!r}"
        if isinstance(angles, (str, bytes)):
            raise ValueError(problem)
        try:
            values = list(angles)
        except TypeError:
            raise ValueError(problem) from None
        if len(values) != kin.NUM_JOINTS:
            raise ValueError(problem)
        target = [_number(v, f"J{i} target") for i, v in enumerate(values, start=1)]
        kin.check_limits(target)
        return target

    @staticmethod
    def _speed(requested: float | None, default: float, cap: float) -> float:
        if requested is None:
            return default
        value = _number(requested, "speed")
        if value <= 0:
            raise ValueError(f"speed must be positive, got {requested!r}")
        return min(value, cap)

    @staticmethod
    def _step(value: Any, limit: float, unit: str) -> float:
        step = _number(value, "jog step")
        if abs(step) > limit:
            raise ValueError(f"jog step {step:g}{unit} is larger than the {limit:g}{unit} "
                             "allowed per step")
        return step
