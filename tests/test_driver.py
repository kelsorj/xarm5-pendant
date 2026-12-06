import inspect
import math
import threading
import time

import pytest

from xarm5 import ArmState, XArm5, XArmError
from xarm5.errors import load_sdk
from xarm5.sim import SimArm

LEVEL = [0.0, 20.0, -50.0, 30.0, 0.0]


class Spy:
    """Wraps a SimArm, records commands, and is as strict as the real SDK.

    Everything the driver touches must exist on UFACTORY's XArmAPI, and every
    call must fit XArmAPI's signature. Without this the simulator can hide a
    call the real arm would reject.
    """

    RECORDED = ("set_servo_angle", "set_position", "move_gohome", "set_tgpio_modbus_baudrate")

    def __init__(self, sim):
        self._sim = sim
        self.calls = []

    def __getattr__(self, name):
        api, _codes = load_sdk()
        real = getattr(api, name)            # AttributeError: the real SDK has no such thing
        attr = getattr(self._sim, name)
        if not callable(attr):
            return attr
        signature = inspect.signature(real)

        def checked(*args, **kwargs):
            signature.bind(None, *args, **kwargs)     # TypeError: the real SDK would reject this call
            if name in self.RECORDED:
                self.calls.append((name, kwargs or args))
            return attr(*args, **kwargs)
        return checked


@pytest.fixture
def spy():
    return Spy(SimArm(time_scale=30.0))


@pytest.fixture
def arm(spy):
    a = XArm5(sdk=spy, simulate=True)
    a.connect()
    yield a
    a.disconnect()


@pytest.fixture
def ready(arm):
    arm.enable()
    return arm


# ------------------------------------------------------------------- state

class ControllerVersion(SimArm):
    """Reports its version the way a real controller does."""

    @property
    def version(self):
        return "5,5,XF1305,AC1304,v2.8.2"


def test_version_is_the_firmware_number_not_the_whole_report():
    arm = XArm5(sdk=ControllerVersion(), simulate=True)
    arm.connect()
    try:
        assert arm.state().version == "v2.8.2"
    finally:
        arm.disconnect()


def test_version_without_a_number_is_passed_through(arm):
    assert arm.state().version == "simulated"


class PowerCut(SimArm):
    """A controller with its emergency stop pressed in: the joint angles read
    zero and the tool point is a stale default that does not belong to them."""

    @property
    def position(self):
        return [201.5, 0.0, 140.5, 180.0, 0.0, 0.0]


def test_pose_is_unknown_when_the_tool_point_and_the_joints_disagree():
    arm = XArm5(sdk=PowerCut(), simulate=True)
    arm.connect()
    try:
        assert arm.state().pose_known is False
    finally:
        arm.disconnect()


def test_pose_is_known_on_a_healthy_arm(ready):
    assert ready.state().pose_known is True
    ready.move_joints([30, 10, -40, 30, 15])
    assert ready.state().pose_known is True
    ready.move_joints([-80, 40, -100, 20, 60])      # not level: still a known pose
    assert ready.state().pose_known is True


def test_pose_check_allows_for_a_tool_offset(ready, spy):
    spy._sim.tcp_offset = [0.0, 0.0, 120.0, 0.0, 0.0, 0.0]
    ready.move_joints(LEVEL)
    s = ready.state()
    assert s.tcp_offset[2] == 120.0
    assert s.pose_known is True


def test_state_before_connect_is_well_formed():
    s = XArm5(simulate=True).state()
    assert isinstance(s, ArmState)
    assert s.connected is False and s.ready is False and s.enabled is False
    assert s.joints == [0.0] * 5
    assert s.tcp == [0.0] * 6
    assert s.state_text == "disconnected"
    d = s.to_dict()
    assert set(d) >= {"connected", "simulated", "ip", "enabled", "ready", "moving", "mode",
                      "state", "state_text", "error_code", "error_text", "warn_code",
                      "warn_text", "joints", "tcp", "level", "gripper", "speed", "version"}


def test_state_after_connect(arm):
    s = arm.state()
    assert s.connected and s.simulated
    assert not s.enabled and not s.ready
    assert s.state_text == "stopped"
    assert s.joints == [0.0] * 5
    assert s.tcp[:3] == pytest.approx([207.0, 0.0, 112.0])
    assert s.level is True
    assert s.speed == {"joint": 20.0, "linear": 50.0, "max_joint": 60.0, "max_linear": 200.0}


def test_state_survives_missing_reports():
    class Blank(SimArm):
        angles = None
        position = []
        motor_enable_states = None

    a = XArm5(sdk=Blank())
    a.connect()
    s = a.state()
    a.disconnect()
    assert s.connected
    assert s.joints == [0.0] * 5 and s.tcp == [0.0] * 6
    assert s.enabled is False and s.ready is False


def test_context_manager_connects_and_disconnects():
    with XArm5(simulate=True) as a:
        assert a.state().connected
    assert not a.state().connected


# ------------------------------------------------------------------ enable

def test_enable_makes_the_arm_ready(arm):
    arm.enable()
    s = arm.state()
    assert s.enabled and s.ready and s.state_text == "ready"


def test_motion_refused_until_enabled(arm, spy):
    with pytest.raises(XArmError, match="(?i)enable"):
        arm.move_joints([10, 0, 0, 0, 0])
    assert spy.calls == []


def test_commands_refused_when_disconnected(spy):
    a = XArm5(sdk=spy)
    with pytest.raises(XArmError, match="(?i)not connected"):
        a.enable()
    with pytest.raises(XArmError, match="(?i)not connected"):
        a.move_joints([0] * 5)


def test_disable_stops_and_powers_down(ready):
    ready.disable()
    s = ready.state()
    assert not s.enabled and not s.ready


# ------------------------------------------------------------- joint moves

def test_move_joints_reaches_target(ready):
    ready.move_joints([30, 10, -20, 10, 45], speed=60)
    assert ready.state().joints == pytest.approx([30, 10, -20, 10, 45], abs=0.01)


@pytest.mark.parametrize("bad", [
    [0, 0, 0, 0],                       # too short
    [0, 0, 0, 0, 0, 0],                 # too long
    [0, 0, math.nan, 0, 0],
    [0, 0, math.inf, 0, 0],
    [0, "ten", 0, 0, 0],
    [0, None, 0, 0, 0],
    "00000",
    None,
])
def test_move_joints_rejects_malformed_targets(ready, spy, bad):
    with pytest.raises(ValueError):
        ready.move_joints(bad)
    assert spy.calls == []


def test_move_joints_rejects_out_of_limit_target(ready, spy):
    with pytest.raises(ValueError, match="J2"):
        ready.move_joints([0, 121, 0, 0, 0])
    assert spy.calls == []


def test_speed_is_capped(ready, spy):
    ready.move_joints([5, 0, 0, 0, 0], speed=500)
    assert spy.calls[-1][1]["speed"] == 60.0
    ready.move_joints(LEVEL, speed=60)
    x, y, z = ready.state().tcp[:3]
    ready.move_to(x + 5, y, z, speed=5000)
    assert spy.calls[-1][1]["speed"] == 200.0


def test_default_speeds_are_used_and_adjustable(ready, spy):
    ready.move_joints([5, 0, 0, 0, 0])
    assert spy.calls[-1][1]["speed"] == 20.0
    ready.set_speed(joint=45, linear=120)
    assert ready.state().speed["joint"] == 45.0
    ready.move_joints([0, 0, 0, 0, 0])
    assert spy.calls[-1][1]["speed"] == 45.0
    ready.set_speed(joint=999, linear=-5)
    assert ready.state().speed == {"joint": 60.0, "linear": 1.0, "max_joint": 60.0, "max_linear": 200.0}


def test_jog_joint_moves_one_joint(ready):
    ready.jog_joint(3, -10)
    assert ready.state().joints == pytest.approx([0, 0, -10, 0, 0], abs=0.01)


def test_jog_is_bounded(ready, spy):
    with pytest.raises(ValueError, match="30"):
        ready.jog_joint(1, 90)
    with pytest.raises(ValueError, match="(?i)joint"):
        ready.jog_joint(6, 1)
    with pytest.raises(ValueError, match="(?i)joint"):
        ready.jog_joint(0, 1)
    with pytest.raises(ValueError, match="100"):
        ready.jog_cartesian(dx=500)
    with pytest.raises(ValueError):
        ready.jog_cartesian(dz=math.nan)
    assert spy.calls == []


def test_jog_joint_respects_limits(ready, spy):
    ready.jog_joint(3, 10)
    with pytest.raises(ValueError, match="J3"):
        ready.jog_joint(3, 10)


def test_home(ready):
    ready.move_joints(LEVEL, speed=60)
    ready.home()
    assert ready.state().joints == pytest.approx([0.0] * 5, abs=0.01)


# --------------------------------------------------------- Cartesian moves

def test_move_to_and_jog_cartesian(ready):
    ready.move_joints(LEVEL, speed=60)
    x, y, z, _roll, _pitch, yaw = ready.state().tcp
    ready.move_to(x + 40, y - 10, z + 20, speed=200)
    assert ready.state().tcp[:3] == pytest.approx([x + 40, y - 10, z + 20], abs=0.05)
    ready.jog_cartesian(dz=-20, dyaw=15)
    s = ready.state()
    assert s.tcp[2] == pytest.approx(z, abs=0.05)
    assert s.tcp[5] == pytest.approx(yaw + 15, abs=0.05)
    assert s.level


def test_cartesian_refused_when_not_level(ready, spy):
    ready.move_joints([0, 0, 0, 20, 0], speed=60)
    assert not ready.state().level
    sent = len(spy.calls)
    with pytest.raises(XArmError, match="(?i)level"):
        ready.jog_cartesian(dx=10)
    assert len(spy.calls) == sent
    assert ready.state().error_code == 0


def test_level_wrist_restores_cartesian_motion(ready):
    ready.move_joints([0, 10, -30, 0, 0], speed=60)
    assert not ready.state().level
    ready.level_wrist()
    assert ready.state().level
    assert ready.state().joints[3] == pytest.approx(20.0, abs=0.01)
    ready.jog_cartesian(dx=5)


def test_unreachable_cartesian_target_is_refused_without_tripping_an_error(ready, spy):
    ready.move_joints(LEVEL, speed=60)
    sent = len(spy.calls)
    with pytest.raises(XArmError, match="(?i)reach"):
        ready.move_to(1500, 0, 200)
    assert len(spy.calls) == sent
    assert ready.state().error_code == 0


# ------------------------------------------------------------------ errors

def test_error_blocks_motion_with_the_controllers_text(ready, spy):
    spy._sim.inject_error(22)
    s = ready.state()
    assert s.error_code == 22 and "Self-Collision" in s.error_text
    assert not s.ready
    with pytest.raises(XArmError, match="Self-Collision.*22|22.*Self-Collision") as info:
        ready.move_joints([10, 0, 0, 0, 0])
    assert info.value.code == 22
    with pytest.raises(XArmError, match="(?i)clear"):
        ready.enable()


def test_clear_errors_recovers(ready, spy):
    spy._sim.inject_error(31)
    ready.clear_errors()
    assert ready.state().error_code == 0
    ready.enable()
    ready.move_joints([10, 0, 0, 0, 0], speed=60)
    assert ready.state().joints[0] == pytest.approx(10, abs=0.01)


def test_nonzero_sdk_code_raises_with_explanation(ready, spy, monkeypatch):
    monkeypatch.setattr(spy._sim, "set_servo_angle", lambda **kwargs: 9)
    with pytest.raises(XArmError, match="(?i)not ready") as info:
        ready.move_joints([10, 0, 0, 0, 0])
    assert info.value.code == 9


# -------------------------------------------------------------------- stop

def test_stop_halts_a_move_in_progress(ready, spy):
    spy._sim.time_scale = 1.0
    ready.move_joints([90, 0, 0, 0, 0], speed=30, wait=False)
    time.sleep(0.15)
    assert ready.state().moving
    ready.stop()
    s = ready.state()
    assert 0.0 < s.joints[0] < 90.0
    assert not s.ready and not s.moving and s.state_text == "stopped"
    with pytest.raises(XArmError, match="(?i)stopped"):
        ready.move_joints([0, 0, 0, 0, 0])


def test_blocking_move_raises_when_stopped_from_another_thread(ready, spy):
    spy._sim.time_scale = 1.0
    threading.Timer(0.15, ready.stop).start()
    with pytest.raises(XArmError, match="(?i)stopped") as info:
        ready.move_joints([90, 0, 0, 0, 0], speed=30)
    assert info.value.code == -9


def test_stop_never_raises_even_when_disconnected():
    XArm5(simulate=True).stop()


# ----------------------------------------------------------------- gripper

def test_gripper_commands(arm):
    assert arm.state().gripper["available"] is True
    assert arm.state().gripper["enabled"] is False
    assert arm.state().gripper["position"] == "unknown"
    arm.gripper_enable()
    assert arm.state().gripper["enabled"] is True
    arm.gripper_close()
    assert arm.state().gripper["position"] == "closed"
    assert arm.sdk._sim.sim_gripper_opening == pytest.approx(0.0)
    arm.gripper_open()
    assert arm.state().gripper["position"] == "open"
    arm.gripper_set_speed(1500)
    assert arm.sdk._sim.bio_gripper_speed == 1500
    with pytest.raises(ValueError):
        arm.gripper_set_speed(0)


def test_gripper_is_not_probed_when_tool_port_is_set_for_something_else():
    probes = []

    class OtherBaud(SimArm):
        def get_tgpio_modbus_baudrate(self):
            return 0, 115200

        def get_bio_gripper_status(self):
            probes.append(1)
            return super().get_bio_gripper_status()

    a = XArm5(sdk=OtherBaud())
    a.connect()
    a.refresh_gripper()
    g = a.state().gripper
    a.disconnect()
    assert probes == []
    assert g["available"] is False


def baud_changes(spy):
    return [args for name, args in spy.calls if name == "set_tgpio_modbus_baudrate"]


def test_real_sdk_is_built_with_its_automatic_baud_switching_off(monkeypatch):
    # With it on, the SDK changes the tool baud rate and reboots the tool from
    # inside ordinary gripper calls, status reads included.
    built = {}

    class FakeApi(SimArm):
        def __init__(self, ip, **options):
            built.update(ip=ip, **options)
            super().__init__()

    monkeypatch.setattr("xarm5.driver.load_sdk", lambda: (FakeApi, None))
    monkeypatch.setattr(XArm5, "_probe", staticmethod(lambda ip: None))
    arm = XArm5("10.1.2.3")
    arm.connect()
    arm.disconnect()
    assert built["ip"] == "10.1.2.3"
    assert built["baud_checkset"] is False
    assert built["do_not_open"] is True and built["is_radian"] is False


def test_reading_the_gripper_never_sets_the_tool_baud_rate(arm, spy):
    for _ in range(3):
        assert arm.refresh_gripper()["available"] is True
    assert baud_changes(spy) == []


def test_gripper_enable_leaves_a_correct_tool_port_alone(arm, spy):
    arm.gripper_enable()
    assert baud_changes(spy) == []


def test_gripper_enable_sets_up_the_tool_port_when_it_is_wrong(spy):
    spy._sim.tgpio_modbus_baud = 115200
    arm = XArm5(sdk=spy, simulate=True)
    arm.connect()
    try:
        assert arm.state().gripper["available"] is False
        assert baud_changes(spy) == []                 # connecting alone changes nothing
        arm.gripper_enable()
        assert baud_changes(spy) == [(2000000,)]
        g = arm.state().gripper
        assert g["available"] is True and g["enabled"] is True
    finally:
        arm.disconnect()


def test_gripper_fault_is_reported(arm):
    arm.gripper_enable()
    arm.sdk._sim.sim_gripper_fault(11)
    arm.refresh_gripper()
    g = arm.state().gripper
    assert g["error_code"] == 11 and "Current" in g["error_text"]
    arm.clear_errors()
    arm.refresh_gripper()
    assert arm.state().gripper["error_code"] == 0


def test_gripper_fault_without_a_readable_code_is_still_a_fault(arm):
    arm.gripper_enable()
    sim = arm.sdk._sim
    sim.sim_gripper_fault(11)
    sim.get_bio_gripper_error = lambda: (3, -1)        # the error register does not answer
    arm.refresh_gripper()
    g = arm.state().gripper
    assert g["error_code"] != 0
    assert "fault" in g["error_text"].lower()


# ------------------------------------------------------------- link health

def test_stale_reports_mark_the_arm_as_not_responding():
    class Silent(SimArm):
        """Has the SDK's report hook, but only reports when the test says so."""

        def register_report_callback(self, callback=None, **kwargs):
            self.report = callback
            return 0

    a = XArm5(sdk=Silent(time_scale=30.0))
    a.report_timeout = 0.05
    a.first_report_timeout = 0.05
    a.connect()
    a.sdk.report({})
    a.enable()
    assert a.state().responding and a.state().ready
    time.sleep(0.12)
    s = a.state()
    assert s.connected and not s.responding and not s.ready
    assert s.state_text == "not responding"
    with pytest.raises(XArmError, match="(?i)not responding"):
        a.move_joints([10, 0, 0, 0, 0])
    a.sdk.report({})
    assert a.state().responding
    a.disconnect()


class Waking(SimArm):
    """Like the real controller: nothing it says can be trusted until its first
    state report, which arrives a moment after the connection opens."""

    def __init__(self, first_report_after, **kwargs):
        super().__init__(**kwargs)
        self.first_report_after = first_report_after
        self.reported = False

    def register_report_callback(self, callback=None, **kwargs):
        def first_report():
            self.reported = True
            callback({})

        timer = threading.Timer(self.first_report_after, first_report)
        timer.daemon = True
        timer.start()
        return 0


def test_connect_waits_for_the_first_state_report():
    a = XArm5(sdk=Waking(first_report_after=0.15))
    a.connect()
    assert a.sdk.reported, "connect() returned before the arm had said anything"
    assert a.state().responding
    a.disconnect()


def test_connect_does_not_wait_forever_for_a_silent_arm():
    a = XArm5(sdk=Waking(first_report_after=30.0))
    a.first_report_timeout = 0.05
    started = time.monotonic()
    a.connect()
    assert time.monotonic() - started < 1.0
    s = a.state()
    assert s.connected and not s.responding and not s.ready
    assert s.state_text == "not responding"
    a.disconnect()


def test_refresh_joints_reads_fresh_angles(ready, spy):
    ready.move_joints([12, 0, 0, 0, 0], speed=60)
    spy._sim.angles  # the simulator is always fresh; the call must simply succeed
    assert ready.refresh_joints() is True
    assert ready.state().joints[0] == pytest.approx(12, abs=0.01)


def test_refresh_joints_reports_failure_without_raising(arm, spy, monkeypatch):
    monkeypatch.setattr(spy._sim, "get_servo_angle", lambda **kwargs: (3, [0.0] * 7))
    assert arm.refresh_joints() is False


def test_connect_without_an_address_is_refused():
    with pytest.raises(XArmError, match="(?i)ip address"):
        XArm5().connect()


def test_connect_to_a_dead_address_fails_fast_and_clearly():
    t0 = time.monotonic()
    with pytest.raises(XArmError, match="(?i)no xarm controller answered"):
        XArm5("127.0.0.1").connect()
    assert time.monotonic() - t0 < 4.0


# ------------------------------------------- one move at a time, from where it is
# Found in review: a jog pressed while the arm was still moving was accepted and
# worked out from wherever the arm happened to be, so the arm overshot and came back.

class Reported(SimArm):
    """Stale like the real SDK: ``angles``, ``position`` and ``state`` are what the
    controller's last state report said (five a second), or the answer to the last
    direct read of that value. After hold(), reports arrive only on report()."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._seen = None
        self._tell = None

    def register_report_callback(self, callback=None, **kwargs):
        self._tell = callback
        callback({})
        return 0

    def _now(self, name):
        return getattr(SimArm, name).fget(self)

    def hold(self):
        self._seen = {name: self._now(name) for name in ("angles", "position", "state")}

    def report(self):
        self.hold()
        self._tell({})

    def _cached(self, name):
        return self._now(name) if self._seen is None else self._seen[name]

    angles = property(lambda self: self._cached("angles"))
    position = property(lambda self: self._cached("position"))
    state = property(lambda self: self._cached("state"))

    def _read(self, name):
        if not self.connected:
            return -1, self._cached(name)
        if self._seen is not None:
            self._seen[name] = self._now(name)
        return 0, self._now(name)

    def get_servo_angle(self, servo_id=None, is_radian=None, is_real=False):
        return self._read("angles")

    def get_position(self, is_radian=None):
        return self._read("position")

    def get_state(self):
        return self._read("state")

    def set_state(self, state=0):
        code = super().set_state(state)
        self.get_state()                         # the SDK re-reads the state here too
        return code

    def emergency_stop(self):
        super().emergency_stop()                 # in the SDK this is set_state(4)
        self.get_state()


@pytest.fixture
def reported():
    sim = Reported(time_scale=30.0)
    a = XArm5(sdk=Spy(sim), simulate=True)
    a.report_timeout = 60.0
    a.connect()
    a.enable()
    yield a, sim
    a.disconnect()


def live_joints(sim):
    return SimArm.angles.fget(sim)[:5]


@pytest.mark.parametrize("jog", [
    lambda a: a.jog_joint(1, 5, wait=False),
    lambda a: a.jog_cartesian(dz=-5, wait=False),
    lambda a: a.level_wrist(wait=False),
])
def test_relative_moves_are_refused_while_the_arm_is_moving(ready, spy, jog):
    ready.move_joints(LEVEL, speed=60)
    spy._sim.time_scale = 1.0
    ready.move_joints([90, 20, -50, 30, 0], speed=30, wait=False)
    time.sleep(0.1)
    sent = len(spy.calls)
    with pytest.raises(XArmError, match="(?i)still moving"):
        jog(ready)
    assert len(spy.calls) == sent, "nothing may be sent"


def test_state_shows_moving_as_soon_as_a_move_is_accepted(reported):
    arm, sim = reported
    sim.time_scale = 1.0
    sim.hold()                                   # the next report is a while away
    arm.move_joints([90, 0, 0, 0, 0], speed=30, wait=False)
    assert arm.state().moving


def test_jog_is_refused_before_any_report_shows_the_move(reported):
    arm, sim = reported
    sim.time_scale = 1.0
    sim.hold()
    arm.move_joints([90, 0, 0, 0, 0], speed=30, wait=False)
    with pytest.raises(XArmError, match="(?i)still moving"):
        arm.jog_joint(1, 5, wait=False)


def test_moving_ends_with_the_first_report_after_the_arm_stops(reported):
    arm, sim = reported
    sim.hold()
    arm.move_joints([10, 0, 0, 0, 0], speed=60, wait=False)
    deadline = time.monotonic() + 2.0
    while SimArm.state.fget(sim) == 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert arm.state().moving, "no report has said it stopped yet"
    time.sleep(0.08)
    sim.report()
    assert not arm.state().moving
    arm.jog_joint(1, 5)                          # and jogging works again
    assert live_joints(sim)[0] == pytest.approx(15, abs=0.01)


def test_stop_ends_moving_at_once(reported):
    arm, sim = reported
    sim.time_scale = 1.0
    sim.hold()
    arm.move_joints([90, 0, 0, 0, 0], speed=30, wait=False)
    arm.stop()
    sim.report()
    assert not arm.state().moving


def test_is_moving_asks_the_controller_not_the_last_report(reported):
    arm, sim = reported
    assert arm.is_moving() is False
    sim.time_scale = 1.0
    sim.hold()
    arm.sdk.set_servo_angle(angle=[90, 0, 0, 0, 0], speed=30, wait=False, is_radian=False)
    assert arm.is_moving() is True               # a move this driver did not send


def test_jog_joint_starts_from_where_the_arm_is_not_the_last_report(reported):
    arm, sim = reported
    sim.hold()
    arm.move_joints([60, 0, 0, 0, 0], speed=60)  # blocks until the arm is there
    arm.jog_joint(2, 5)
    assert live_joints(sim) == pytest.approx([60, 5, 0, 0, 0], abs=0.01)


def test_level_wrist_starts_from_where_the_arm_is_not_the_last_report(reported):
    arm, sim = reported
    sim.hold()
    arm.move_joints([60, 20, -50, 10, 0], speed=60)
    arm.level_wrist()
    assert live_joints(sim) == pytest.approx([60, 20, -50, 30, 0], abs=0.01)


def test_jog_cartesian_starts_from_where_the_arm_is_not_the_last_report(reported):
    arm, sim = reported
    arm.move_joints(LEVEL, speed=60)
    x, y, z = SimArm.position.fget(sim)[:3]
    sim.hold()
    arm.move_to(x + 80, y, z, speed=200)
    arm.jog_cartesian(dz=-10, speed=200)
    assert SimArm.position.fget(sim)[:3] == pytest.approx([x + 80, y, z - 10], abs=0.05)


def test_move_to_judges_level_from_where_the_arm_is_not_the_last_report(reported):
    arm, sim = reported
    arm.move_joints([0, 20, -50, 0, 0], speed=60)
    sim.hold()                                   # the last report saw a tilted wrist
    arm.move_joints(LEVEL, speed=60)
    x, y, z = SimArm.position.fget(sim)[:3]
    arm.move_to(x + 10, y, z, speed=200)
    assert SimArm.position.fget(sim)[0] == pytest.approx(x + 10, abs=0.05)


# ---------------------------------------------------------- turning in place

def test_turning_in_place_goes_at_the_joint_speed_not_the_linear_speed(ready, spy):
    ready.move_joints(LEVEL, speed=60)
    ready.set_speed(joint=20, linear=200)
    ready.jog_cartesian(dyaw=10)
    name, sent = spy.calls[-1]
    assert name == "set_position" and sent["speed"] == 20


def test_turning_in_place_is_capped_at_the_joint_speed_cap(ready, spy):
    ready.move_joints(LEVEL, speed=60)
    ready.jog_cartesian(dyaw=10, speed=150)
    assert spy.calls[-1][1]["speed"] == XArm5.MAX_JOINT_SPEED


def test_a_straight_line_still_goes_at_the_linear_speed(ready, spy):
    ready.move_joints(LEVEL, speed=60)
    ready.set_speed(joint=20, linear=200)
    ready.jog_cartesian(dx=10, dyaw=5)
    assert spy.calls[-1][1]["speed"] == 200


# ------------------------------------------------- gripper while the arm moves

def test_gripper_acts_at_once_while_the_arm_is_moving(ready, spy):
    ready.gripper_enable()
    spy._sim.time_scale = 1.0
    ready.move_joints([90, 0, 0, 0, 0], speed=30, wait=False)     # three seconds
    started = time.monotonic()
    ready.gripper_close()
    assert time.monotonic() - started < 1.5, "the gripper waited for the arm"
    assert spy._sim.sim_gripper_opening == pytest.approx(0.0)
    assert spy._sim.state == 1, "the arm should still be on its way"


# ----------------------------------------------------------- clearing warnings

def test_clear_errors_clears_a_warning_on_its_own(ready, spy):
    spy._sim.inject_warn(12)
    assert ready.state().warn_code == 12
    ready.clear_errors()
    assert ready.state().warn_code == 0


def test_clear_errors_clears_an_error_and_a_warning_together(ready, spy):
    spy._sim.inject_warn(12)
    spy._sim.inject_error(22)
    ready.clear_errors()
    s = ready.state()
    assert s.error_code == 0 and s.warn_code == 0


def test_clear_errors_says_which_error_would_not_clear(spy):
    class EStopIn(SimArm):
        def clean_error(self):
            return 1 if self.connected else -1    # the button is still pressed in

    a = XArm5(sdk=Spy(EStopIn(time_scale=30.0)), simulate=True)
    a.connect()
    a.sdk._sim.inject_error(2)
    with pytest.raises(XArmError, match="(?i)emergency") as info:
        a.clear_errors()
    assert info.value.code == 2
    a.disconnect()


# ------------------------------------------------- leaving a script's with-block

class Witness(SimArm):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.log = []

    def emergency_stop(self):
        self.log.append("stop")
        super().emergency_stop()

    def disconnect(self):
        self.log.append("disconnect")
        super().disconnect()


def test_an_error_inside_the_with_block_stops_the_arm_before_letting_go():
    sim = Witness(time_scale=1.0)
    with pytest.raises(KeyboardInterrupt):
        with XArm5(sdk=sim) as a:
            a.enable()
            a.move_joints([90, 0, 0, 0, 0], speed=30, wait=False)
            raise KeyboardInterrupt
    assert sim.log == ["stop", "disconnect"]


def test_leaving_the_with_block_while_moving_stops_the_arm():
    sim = Witness(time_scale=1.0)
    with XArm5(sdk=sim) as a:
        a.enable()
        a.move_joints([90, 0, 0, 0, 0], speed=30, wait=False)
    assert sim.log == ["stop", "disconnect"]


def test_leaving_the_with_block_with_the_arm_still_just_disconnects():
    sim = Witness(time_scale=30.0)
    with XArm5(sdk=sim) as a:
        a.enable()
        a.move_joints([10, 0, 0, 0, 0], speed=60)
    assert sim.log == ["disconnect"]
