"""A simulated xArm 5 with the same surface as the vendor's ``XArmAPI``.

Only the calls the driver uses are implemented, with the vendor's names,
argument names and return shapes, so the driver runs the identical code
path with or without hardware. Units are millimetres and degrees.

Motion is integrated on a background thread at the commanded speed. Like
the controller, the simulator refuses to move until motors are enabled and
the state has been set, queues motions, halts on ``emergency_stop`` and
latches error 21 (kinematic error) for Cartesian targets it cannot reach.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from . import kinematics as kin

# Return codes, identical to xarm.x3.code.APIState (checked by the tests).
NOT_CONNECTED = -1
NOT_READY = -2
JOINT_LIMIT = -7
EMERGENCY_STOP = -9
HAS_ERROR = 1
WARN_SET = 2                 # status of a reply while a warning is latched
NO_REPLY = 3                 # the SDK's code when a tool-port device does not answer
WAIT_FINISH_TIMEOUT = 100

KINEMATIC_ERROR = 21
BIO_BAUD = 2000000

_GRIPPER_STROKE_S = 0.6  # seconds for a full open or close


@dataclass
class _Segment:
    kind: str                      # "joint" or "line"
    target: list[float]            # joint angles, or [x, y, z, roll, pitch, yaw]
    speed: float
    start: list[float] = field(default_factory=list)
    goal: list[float] = field(default_factory=list)
    duration: float = 0.0
    elapsed: float = 0.0
    result: int = 0
    done: threading.Event = field(default_factory=threading.Event)


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class SimArm:
    def __init__(self, tick_hz: float = 100.0, time_scale: float = 1.0):
        self.time_scale = time_scale
        self._dt = 1.0 / tick_hz
        self._lock = threading.RLock()
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self._connected = False
        self._angles = [0.0] * kin.NUM_JOINTS
        self._state = 4
        self._mode = 0
        self._error = 0
        self._warn = 0
        self._enabled = False
        self._queue: deque[_Segment] = deque()
        self._active: _Segment | None = None
        self._last_pose: list[float] | None = None
        self._last_angles: list[float] | None = None

        self.tcp_offset = [0.0] * 6
        self.tgpio_modbus_baud = BIO_BAUD
        self.bio_gripper_is_enabled = False
        self.bio_gripper_error_code = 0
        self.bio_gripper_speed = 0
        self.sim_gripper_opening = 1.0   # 1 fully open, 0 fully closed
        self._gripper_target = 1.0
        self._gripper_idle = threading.Event()
        self._gripper_idle.set()

    # ------------------------------------------------------------ connection
    def connect(self, port=None, baudrate=None, timeout=None, axis=None, **kwargs) -> None:
        with self._lock:
            if self._connected:
                return
            self._connected = True
            self._halt.clear()
            self._thread = threading.Thread(target=self._run, name="SimArm", daemon=True)
            self._thread.start()

    def disconnect(self) -> None:
        with self._lock:
            if not self._connected:
                return
            self._connected = False
            self._flush(NOT_CONNECTED)
        self._halt.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        self._thread = None

    # ------------------------------------------------------------ properties
    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def state(self) -> int:
        return self._state

    @property
    def mode(self) -> int:
        return self._mode

    @property
    def error_code(self) -> int:
        return self._error

    @property
    def warn_code(self) -> int:
        return self._warn

    @property
    def has_error(self) -> bool:
        return self._error != 0

    @property
    def has_warn(self) -> bool:
        return self._warn != 0

    @property
    def angles(self) -> list[float]:
        with self._lock:
            return list(self._angles) + [0.0, 0.0]

    @property
    def position(self) -> list[float]:
        with self._lock:
            return kin.fk(self._angles, tcp_z_mm=self.tcp_offset[2])

    @property
    def version(self) -> str:
        return "simulated"

    @property
    def motor_enable_states(self) -> list[int]:
        on = 1 if self._enabled else 0
        return [on] * kin.NUM_JOINTS + [0, 0, 0]

    @property
    def is_simulation_robot(self) -> bool:
        return False

    # ----------------------------------------------------------- state calls
    def motion_enable(self, enable: bool = True, servo_id=None) -> int:
        with self._lock:
            if not self._connected:
                return NOT_CONNECTED
            # The vendor SDK reports success here even while an error is
            # latched; the motors simply stay off. Callers must read the state.
            if enable and self._error:
                return 0
            self._enabled = bool(enable)
            if not enable:
                self._halt_motion()
            return 0

    def set_mode(self, mode: int = 0, detection_param: int = 0) -> int:
        with self._lock:
            if not self._connected:
                return NOT_CONNECTED
            self._mode = int(mode)
            return 0

    def set_state(self, state: int = 0) -> int:
        with self._lock:
            if not self._connected:
                return NOT_CONNECTED
            if state == 4:
                self._halt_motion()
                return 0
            if state == 0 and not self._error:
                self._state = 1 if self._active or self._queue else 2
            return 0

    def get_state(self):
        return (0, self._state) if self._connected else (NOT_CONNECTED, self._state)

    # Unlike the other state calls, the SDK passes these two answers through
    # raw: the controller's status, which is 1 while an error is still set and
    # 2 while a warning is. Clearing an error with a warning latched answers 2.
    def clean_error(self) -> int:
        with self._lock:
            if not self._connected:
                return NOT_CONNECTED
            self._error = 0
            return WARN_SET if self._warn else 0

    def clean_warn(self) -> int:
        with self._lock:
            if not self._connected:
                return NOT_CONNECTED
            self._warn = 0
            return HAS_ERROR if self._error else 0

    def get_err_warn_code(self, show=False, lang='en'):
        if not self._connected:
            return NOT_CONNECTED, [self._error, self._warn]
        return 0, [self._error, self._warn]

    def emergency_stop(self) -> None:
        with self._lock:
            if self._connected:
                self._halt_motion()

    def inject_error(self, code: int) -> None:
        """Test hook: make the controller report ``code`` as a latched error."""
        with self._lock:
            self._fail(code)

    def inject_warn(self, code: int) -> None:
        """Test hook: make the controller report ``code`` as a latched warning."""
        with self._lock:
            self._warn = int(code)

    # ---------------------------------------------------------------- reads
    def get_servo_angle(self, servo_id=None, is_radian=None, is_real=False):
        if not self._connected:
            return NOT_CONNECTED, [0.0] * 7
        return 0, self.angles

    def get_position(self, is_radian=None):
        if not self._connected:
            return NOT_CONNECTED, [0.0] * 6
        return 0, self.position

    # --------------------------------------------------------------- motion
    def set_servo_angle(self, servo_id=None, angle=None, speed=None, mvacc=None,
                        mvtime=None, relative=False, is_radian=None, wait=False,
                        timeout=None, radius=None, **kwargs) -> int:
        with self._lock:
            code = self._motion_precheck()
            if code:
                return code
            base = self._chain_angles()
            if servo_id is None or servo_id == 8:
                values = [float(a) for a in list(angle)[:kin.NUM_JOINTS]]
                target = [b + v for b, v in zip(base, values)] if relative else values
            else:
                target = list(base)
                index = int(servo_id) - 1
                target[index] = base[index] + float(angle) if relative else float(angle)
            try:
                kin.check_limits(target)
            except ValueError:
                return JOINT_LIMIT
            seg = _Segment("joint", target, float(speed) if speed else 20.0)
            self._enqueue(seg, kin.fk(target, tcp_z_mm=self.tcp_offset[2]), target)
        return self._wait(seg, timeout) if wait else 0

    def set_position(self, x=None, y=None, z=None, roll=None, pitch=None, yaw=None,
                     radius=None, speed=None, mvacc=None, mvtime=None, relative=False,
                     is_radian=None, wait=False, timeout=None, **kwargs) -> int:
        with self._lock:
            code = self._motion_precheck()
            if code:
                return code
            base = self._chain_pose()
            given = [x, y, z, roll, pitch, yaw]
            if relative:
                target = [b + (float(v) if v is not None else 0.0) for b, v in zip(base, given)]
            else:
                target = [float(v) if v is not None else b for b, v in zip(base, given)]
            seg = _Segment("line", target, float(speed) if speed else 100.0)
            self._enqueue(seg, target, None)
        return self._wait(seg, timeout) if wait else 0

    def move_gohome(self, speed=None, mvacc=None, mvtime=None, is_radian=None,
                    wait=False, timeout=None, **kwargs) -> int:
        return self.set_servo_angle(angle=[0.0] * kin.NUM_JOINTS, speed=speed or 50.0,
                                    wait=wait, timeout=timeout)

    # -------------------------------------------------------------- gripper
    # The gripper only hears the tool port at its own baud rate; at any other
    # it does not answer, exactly as on the arm.
    def _gripper_link(self) -> int:
        if not self._connected:
            return NOT_CONNECTED
        return 0 if self.tgpio_modbus_baud == BIO_BAUD else NO_REPLY

    def set_bio_gripper_enable(self, enable=True, wait=True, timeout=3, **kwargs) -> int:
        code = self._gripper_link()
        if code == 0:
            self.bio_gripper_is_enabled = bool(enable)
        return code

    def set_bio_gripper_speed(self, speed, **kwargs) -> int:
        code = self._gripper_link()
        if code == 0:
            self.bio_gripper_speed = int(speed)
        return code

    def open_bio_gripper(self, speed=0, wait=True, timeout=5, **kwargs) -> int:
        return self._move_gripper(1.0, wait, timeout, kwargs.get("wait_motion", True))

    def close_bio_gripper(self, speed=0, wait=True, timeout=5, **kwargs) -> int:
        return self._move_gripper(0.0, wait, timeout, kwargs.get("wait_motion", True))

    def get_bio_gripper_status(self):
        code = self._gripper_link()
        if code != 0:
            return code, -1
        if self.bio_gripper_error_code:
            motion = 3
        else:
            motion = 0 if self._gripper_idle.is_set() else 1
        enabled = 2 if self.bio_gripper_is_enabled else 0
        return 0, motion | (enabled << 2)

    def get_tgpio_modbus_baudrate(self):
        if not self._connected:
            return NOT_CONNECTED, -1
        return 0, self.tgpio_modbus_baud

    def set_tgpio_modbus_baudrate(self, baud) -> int:
        if not self._connected:
            return NOT_CONNECTED
        self.tgpio_modbus_baud = int(baud)
        return 0

    def sim_gripper_fault(self, code: int) -> None:
        """Test hook: make the gripper report a fault."""
        with self._lock:
            self.bio_gripper_error_code = int(code)
            self._gripper_target = self.sim_gripper_opening
            self._gripper_idle.set()

    def get_bio_gripper_error(self):
        code = self._gripper_link()
        return (code, -1) if code != 0 else (0, self.bio_gripper_error_code)

    def clean_bio_gripper_error(self) -> int:
        code = self._gripper_link()
        if code == 0:
            self.bio_gripper_error_code = 0
        return code

    def _move_gripper(self, target: float, wait: bool, timeout: float,
                      wait_motion: bool = True) -> int:
        # The SDK holds a gripper command back until the arm has finished
        # moving, with no time limit, unless called with wait_motion=False.
        while wait_motion and self._connected and self._state == 1:
            time.sleep(self._dt)
        with self._lock:
            code = self._gripper_link()
            if code != 0:
                return code
            self.bio_gripper_is_enabled = True   # the SDK enables on demand too
            self._gripper_target = target
            if self.sim_gripper_opening != target:
                self._gripper_idle.clear()
        if wait and not self._gripper_idle.wait(timeout):
            return WAIT_FINISH_TIMEOUT
        return 0

    # ------------------------------------------------------------ internals
    def _motion_precheck(self) -> int:
        if not self._connected:
            return NOT_CONNECTED
        if not self._enabled or self._error or self._state == 4:
            return NOT_READY
        return 0

    def _chain_angles(self) -> list[float]:
        """Where the next queued joint move starts from."""
        return list(self._last_angles) if self._last_angles is not None else list(self._angles)

    def _chain_pose(self) -> list[float]:
        if self._last_pose is not None:
            return list(self._last_pose)
        return kin.fk(self._angles, tcp_z_mm=self.tcp_offset[2])

    def _enqueue(self, seg: _Segment, end_pose, end_angles) -> None:
        self._queue.append(seg)
        self._last_pose = list(end_pose)
        self._last_angles = list(end_angles) if end_angles is not None else None
        self._state = 1

    def _wait(self, seg: _Segment, timeout) -> int:
        if not seg.done.wait(timeout):
            return WAIT_FINISH_TIMEOUT
        return seg.result

    def _flush(self, result: int) -> None:
        for seg in ([self._active] if self._active else []) + list(self._queue):
            seg.result = result
            seg.done.set()
        self._active = None
        self._queue.clear()
        self._last_pose = None
        self._last_angles = None

    def _halt_motion(self) -> None:
        self._flush(EMERGENCY_STOP)
        self._state = 4

    def _fail(self, code: int) -> None:
        self._error = code
        self._flush(HAS_ERROR)
        self._state = 4

    def _run(self) -> None:
        last = time.monotonic()
        while not self._halt.wait(self._dt):
            now = time.monotonic()
            dt = (now - last) * self.time_scale
            last = now
            with self._lock:
                self._step_gripper(dt)
                self._step_motion(dt)

    def _step_gripper(self, dt: float) -> None:
        if self._gripper_idle.is_set():
            return
        step = dt / _GRIPPER_STROKE_S
        gap = self._gripper_target - self.sim_gripper_opening
        if abs(gap) <= step:
            self.sim_gripper_opening = self._gripper_target
            self._gripper_idle.set()
        else:
            self.sim_gripper_opening += math.copysign(step, gap)

    def _begin(self, seg: _Segment) -> bool:
        seg.start = list(self._angles)
        if seg.kind == "joint":
            seg.goal = list(seg.target)
            travel = max(abs(g - s) for g, s in zip(seg.goal, seg.start))
            seg.duration = travel / max(seg.speed, 1e-6)
            return True
        x, y, z, roll, pitch, yaw = seg.target
        tcp_z = self.tcp_offset[2]
        here = kin.fk(self._angles, tcp_z_mm=tcp_z)
        level_target = abs(abs(_wrap(roll)) - 180.0) < 0.5 and abs(pitch) < 0.5
        if not (kin.is_level(self._angles) and level_target):
            return False
        if kin.ik_level(x, y, z, yaw, tcp_z_mm=tcp_z, ref_deg=self._angles) is None:
            return False
        seg.start = [here[0], here[1], here[2], here[5]]
        seg.goal = [x, y, z, here[5] + _wrap(yaw - here[5])]
        dist = math.dist(seg.start[:3], seg.goal[:3])
        turn = abs(seg.goal[3] - seg.start[3])
        seg.duration = max(dist, turn) / max(seg.speed, 1e-6)
        return True

    def _step_motion(self, dt: float) -> None:
        if self._state == 4:
            return
        seg = self._active
        if seg is None:
            if not self._queue:
                if self._state == 1:
                    self._state = 2
                return
            seg = self._active = self._queue.popleft()
            if not self._begin(seg):
                self._fail(KINEMATIC_ERROR)
                return
            self._state = 1
        seg.elapsed += dt
        s = 1.0 if seg.duration <= 0 else min(1.0, seg.elapsed / seg.duration)
        point = [a + (b - a) * s for a, b in zip(seg.start, seg.goal)]
        if seg.kind == "joint":
            self._angles = point
        else:
            q = kin.ik_level(*point, tcp_z_mm=self.tcp_offset[2], ref_deg=self._angles)
            if q is None:
                self._fail(KINEMATIC_ERROR)
                return
            self._angles = q
        if s >= 1.0:
            seg.result = 0
            seg.done.set()
            self._active = None
            if not self._queue:
                self._state = 2
                self._last_pose = None
                self._last_angles = None
