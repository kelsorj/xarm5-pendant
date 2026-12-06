import inspect
import threading
import time

import pytest

from xarm5.errors import load_sdk
from xarm5.sim import SimArm

LEVEL = [0.0, 20.0, -50.0, 30.0, 0.0]


@pytest.fixture
def arm():
    a = SimArm(time_scale=20.0)
    a.connect()
    yield a
    a.disconnect()


@pytest.fixture
def ready(arm):
    assert arm.motion_enable(True) == 0
    assert arm.set_mode(0) == 0
    assert arm.set_state(0) == 0
    return arm


def test_starts_disabled_and_refuses_motion(arm):
    assert arm.connected
    assert arm.state == 4
    assert arm.motor_enable_states[:5] == [0] * 5
    assert arm.set_servo_angle(angle=[10, 0, 0, 0, 0], speed=30, wait=True) == -2
    assert arm.angles[:5] == [0.0] * 5


def test_enable_sequence_makes_it_ready(ready):
    assert ready.state == 2
    assert ready.motor_enable_states[:5] == [1] * 5


def test_joint_move_reaches_target(ready):
    target = [30.0, 10.0, -20.0, 10.0, 45.0]
    assert ready.set_servo_angle(angle=target, speed=60, wait=True) == 0
    assert ready.angles[:5] == pytest.approx(target, abs=0.01)
    assert len(ready.angles) == 7
    assert ready.state == 2
    code, angles = ready.get_servo_angle()
    assert code == 0 and angles[:5] == pytest.approx(target, abs=0.01)


def test_move_takes_time_proportional_to_speed():
    arm = SimArm(time_scale=10.0)
    arm.connect()
    arm.motion_enable(True)
    arm.set_state(0)
    t0 = time.monotonic()
    assert arm.set_servo_angle(angle=[30, 0, 0, 0, 0], speed=30, wait=True) == 0
    elapsed = time.monotonic() - t0
    arm.disconnect()
    # 30 deg at 30 deg/s is one second, run ten times faster.
    assert 0.08 <= elapsed <= 0.35


def test_wait_false_returns_immediately_and_reports_moving(ready):
    ready.time_scale = 1.0
    t0 = time.monotonic()
    assert ready.set_servo_angle(angle=[60, 0, 0, 0, 0], speed=30, wait=False) == 0
    assert time.monotonic() - t0 < 0.1
    time.sleep(0.1)
    assert ready.state == 1
    assert 0.0 < ready.angles[0] < 60.0
    ready.emergency_stop()


def test_estop_halts_mid_move(ready):
    ready.time_scale = 1.0
    ready.set_servo_angle(angle=[90, 0, 0, 0, 0], speed=30, wait=False)
    time.sleep(0.15)
    ready.emergency_stop()
    stopped_at = ready.angles[0]
    assert ready.state == 4
    assert 0.0 < stopped_at < 90.0
    time.sleep(0.1)
    assert ready.angles[0] == stopped_at
    # Stopped means not ready until the state is set again.
    assert ready.set_servo_angle(angle=[0, 0, 0, 0, 0], speed=30, wait=True) == -2


def test_blocking_move_returns_estop_code_when_stopped(ready):
    ready.time_scale = 1.0
    threading.Timer(0.15, ready.emergency_stop).start()
    assert ready.set_servo_angle(angle=[90, 0, 0, 0, 0], speed=30, wait=True) == -9


def test_joint_limit_is_refused(ready):
    assert ready.set_servo_angle(angle=[0, 130, 0, 0, 0], speed=30, wait=True) == -7
    assert ready.angles[:5] == [0.0] * 5
    assert ready.error_code == 0


def test_position_is_forward_kinematics_of_angles(ready):
    assert ready.position[:3] == pytest.approx([207.0, 0.0, 112.0], abs=1e-6)
    code, pose = ready.get_position()
    assert code == 0 and pose[:3] == pytest.approx([207.0, 0.0, 112.0], abs=1e-6)


def test_cartesian_move_is_a_straight_line(ready):
    ready.set_servo_angle(angle=LEVEL, speed=60, wait=True)
    x, y, z, roll, pitch, yaw = ready.position
    ready.time_scale = 2.0
    ready.set_position(x=x + 50, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, speed=100, wait=False)
    samples = []
    while ready.state == 1 or not samples:
        samples.append(list(ready.position))
        time.sleep(0.01)
    assert ready.position[0] == pytest.approx(x + 50, abs=0.05)
    assert all(abs(s[1] - y) < 0.05 and abs(s[2] - z) < 0.05 for s in samples)
    assert len(samples) > 5


def test_cartesian_refused_when_flange_not_level(ready):
    ready.set_servo_angle(angle=[0, 0, 0, 20, 0], speed=60, wait=True)
    x, y, z, roll, pitch, yaw = ready.position
    code = ready.set_position(x=x + 10, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, speed=50, wait=True)
    assert code == 1
    assert ready.error_code == 21
    assert ready.has_error
    assert ready.state == 4


def test_cartesian_out_of_reach_raises_kinematic_error(ready):
    ready.set_servo_angle(angle=LEVEL, speed=60, wait=True)
    code = ready.set_position(x=1500, y=0, z=200, roll=180, pitch=0, yaw=0, speed=200, wait=True)
    assert code == 1
    assert ready.error_code == 21


def test_error_blocks_motion_until_cleared_and_re_enabled(ready):
    ready.inject_error(31)
    assert ready.state == 4
    # Like the vendor SDK, state calls report success even though the latched
    # error keeps the arm stopped; only the state itself tells the truth.
    assert ready.set_state(0) == 0
    assert ready.state == 4
    assert ready.set_servo_angle(angle=[10, 0, 0, 0, 0], speed=30, wait=True) == -2
    assert ready.clean_error() == 0
    assert ready.error_code == 0
    assert ready.motion_enable(True) == 0
    assert ready.set_state(0) == 0
    assert ready.set_servo_angle(angle=[10, 0, 0, 0, 0], speed=60, wait=True) == 0


def test_go_home(ready):
    ready.set_servo_angle(angle=LEVEL, speed=60, wait=True)
    assert ready.move_gohome(speed=60, wait=True) == 0
    assert ready.angles[:5] == pytest.approx([0.0] * 5, abs=0.01)


def test_gripper_open_close(ready):
    code, status = ready.get_bio_gripper_status()
    assert code == 0 and not ready.bio_gripper_is_enabled
    assert ready.set_bio_gripper_enable(True) == 0
    assert ready.bio_gripper_is_enabled
    assert ready.close_bio_gripper(wait=True) == 0
    assert ready.sim_gripper_opening == pytest.approx(0.0)
    assert ready.open_bio_gripper(wait=True) == 0
    assert ready.sim_gripper_opening == pytest.approx(1.0)
    code, status = ready.get_bio_gripper_status()
    assert code == 0
    assert (status >> 2) & 0x03 == 2  # enabled
    assert status & 0x03 == 0         # stopped


def test_disconnected_arm_returns_not_connected():
    arm = SimArm()
    assert not arm.connected
    assert arm.set_state(0) == -1
    assert arm.set_servo_angle(angle=[0] * 5, wait=True) == -1


def test_return_codes_match_the_vendor_sdk():
    from xarm.x3.code import APIState
    from xarm5 import sim

    assert sim.NOT_CONNECTED == APIState.NOT_CONNECTED
    assert sim.NOT_READY == APIState.NOT_READY
    assert sim.JOINT_LIMIT == APIState.JOINT_LIMIT
    assert sim.EMERGENCY_STOP == APIState.EMERGENCY_STOP
    assert sim.HAS_ERROR == APIState.HAS_ERROR
    assert sim.WAIT_FINISH_TIMEOUT == APIState.WAIT_FINISH_TIMEOUT


def test_tool_port_baud_rate_is_reported(arm):
    assert arm.get_tgpio_modbus_baudrate() == (0, 2000000)


def test_gripper_fault_shows_in_status_until_cleared(arm):
    arm.set_bio_gripper_enable(True)
    arm.sim_gripper_fault(11)
    code, status = arm.get_bio_gripper_status()
    assert code == 0 and status & 0x03 == 3
    assert arm.get_bio_gripper_error() == (0, 11)
    assert arm.clean_bio_gripper_error() == 0
    code, status = arm.get_bio_gripper_status()
    assert status & 0x03 == 0
    assert arm.get_bio_gripper_error() == (0, 0)


# ------------------------------------------------- staying true to the SDK
# The simulator stands in for UFACTORY's XArmAPI. If it accepted a call the
# real SDK rejects, code tested here would break on the real arm.

SIM_ONLY = {"inject_error", "inject_warn", "sim_gripper_fault"}
SIM_METHODS = sorted(name for name, member in vars(SimArm).items()
                     if callable(member) and not name.startswith("_") and name not in SIM_ONLY)
SIM_PROPERTIES = sorted(name for name, member in vars(SimArm).items() if isinstance(member, property))


@pytest.mark.parametrize("name", SIM_METHODS)
def test_sim_method_accepts_nothing_the_real_sdk_would_reject(name):
    api, _codes = load_sdk()
    real = inspect.signature(getattr(api, name)).parameters
    mine = inspect.signature(getattr(SimArm, name)).parameters
    takes_any_keyword = any(p.kind is p.VAR_KEYWORD for p in real.values())
    for parameter in mine.values():
        if parameter.kind is parameter.VAR_KEYWORD:
            assert takes_any_keyword, f"the SDK's {name}() takes no extra keywords"
        else:
            assert parameter.name in real, f"the SDK's {name}() has no parameter {parameter.name!r}"


@pytest.mark.parametrize("name", SIM_PROPERTIES)
def test_sim_property_exists_on_the_real_sdk(name):
    api, _codes = load_sdk()
    assert hasattr(api, name)


def test_gripper_does_not_answer_at_the_wrong_baud_rate(arm):
    assert arm.set_tgpio_modbus_baudrate(115200) == 0
    code, _status = arm.get_bio_gripper_status()
    assert code != 0
    assert arm.set_bio_gripper_enable(True) != 0
    assert arm.set_tgpio_modbus_baudrate(2000000) == 0
    assert arm.get_bio_gripper_status()[0] == 0
    assert arm.set_bio_gripper_enable(True) == 0


# --------------------------------------------- behaving like the SDK, not just looking like it
# Found in review: the simulator was more forgiving than the SDK in ways that hid bugs.

def test_gripper_waits_for_the_arm_to_stop_unless_told_not_to(ready):
    ready.time_scale = 1.0
    ready.set_servo_angle(angle=[20, 0, 0, 0, 0], speed=40, wait=False)     # half a second
    assert ready.close_bio_gripper(wait=False) == 0
    assert ready.state == 2, "like the SDK, it waits for the arm first"
    ready.set_servo_angle(angle=[60, 0, 0, 0, 0], speed=40, wait=False)     # a second
    assert ready.open_bio_gripper(wait=False, wait_motion=False) == 0
    assert ready.state == 1


def test_clean_error_answers_with_the_controllers_status_like_the_sdk(ready):
    ready.inject_warn(12)
    ready.inject_error(22)
    assert ready.get_err_warn_code() == (0, [22, 12])
    assert ready.clean_error() == 2          # error gone; 2 = a warning is still set
    assert ready.error_code == 0 and ready.warn_code == 12
    assert ready.clean_warn() == 0
    assert ready.get_err_warn_code() == (0, [0, 0])


def test_clean_warn_answers_1_while_an_error_is_set(ready):
    ready.inject_error(22)
    assert ready.clean_warn() == 1
