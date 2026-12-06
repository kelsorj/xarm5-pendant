import math
import random

import numpy as np
import pytest

from xarm5 import kinematics as kin


def angle_close(a, b, tol=1e-6):
    """True when two angles in degrees are equal modulo 360."""
    return abs((a - b + 180.0) % 360.0 - 180.0) < tol


def test_zero_pose_matches_published_home():
    x, y, z, roll, pitch, yaw = kin.fk([0, 0, 0, 0, 0])
    assert (x, y, z) == pytest.approx((207.0, 0.0, 112.0), abs=1e-6)
    assert angle_close(roll, 180.0)
    assert pitch == pytest.approx(0.0, abs=1e-6)
    assert yaw == pytest.approx(0.0, abs=1e-6)


def test_j1_rotates_about_vertical_axis():
    x, y, z, _roll, _pitch, yaw = kin.fk([90, 0, 0, 0, 0])
    assert (x, y, z) == pytest.approx((0.0, 207.0, 112.0), abs=1e-6)
    assert angle_close(yaw, 90.0)


def test_positive_j2_leans_the_arm_forward():
    # The elbow (J3 frame) sits above the shoulder; leaning forward moves it +X.
    elbow_x0 = kin.link_transforms([0, 0, 0, 0, 0])[3][0, 3]
    elbow_x1 = kin.link_transforms([0, 10, 0, 0, 0])[3][0, 3]
    assert elbow_x0 == pytest.approx(0.0535)
    assert elbow_x1 > elbow_x0 + 0.04


def test_tcp_offset_extends_along_tool_axis():
    # At the zero pose the tool points straight down.
    assert kin.fk([0] * 5, tcp_z_mm=100.0)[2] == pytest.approx(12.0, abs=1e-6)


def test_link_transforms_shape_and_base():
    frames = kin.link_transforms([10, 20, -30, 10, 5])
    assert len(frames) == 6
    assert all(f.shape == (4, 4) for f in frames)
    assert np.allclose(frames[0], np.eye(4))
    assert frames[1][2, 3] == pytest.approx(0.267)


def test_ik_roundtrip_on_random_level_poses():
    rng = random.Random(7)
    checked = 0
    while checked < 200:
        q2 = rng.uniform(-60, 90)
        q3 = rng.uniform(-150, 5)
        q4 = -(q2 + q3)
        lo, hi = kin.JOINT_LIMITS_DEG[3]
        if not lo <= q4 <= hi:
            continue
        q = [rng.uniform(-170, 170), q2, q3, q4, rng.uniform(-170, 170)]
        x, y, z, _r, _p, yaw = kin.fk(q)
        if math.hypot(x, y) < 20:  # J1 is undefined on the base axis
            continue
        sol = kin.ik_level(x, y, z, yaw, ref_deg=q)
        assert sol is not None, q
        x2, y2, z2, r2, p2, yaw2 = kin.fk(sol)
        assert (x2, y2, z2) == pytest.approx((x, y, z), abs=1e-6)
        assert angle_close(yaw2, yaw)
        assert angle_close(r2, 180.0) and abs(p2) < 1e-6
        # Nearest to the reference means we get the same configuration back.
        for a, b in zip(sol, q):
            assert angle_close(a, b, tol=1e-5), (sol, q)
        checked += 1


def test_ik_respects_tcp_offset():
    q = [20, 10, -40, 30, -15]
    x, y, z, _r, _p, yaw = kin.fk(q, tcp_z_mm=120.0)
    sol = kin.ik_level(x, y, z, yaw, tcp_z_mm=120.0, ref_deg=q)
    assert sol == pytest.approx(q, abs=1e-6)


def test_ik_unreachable_returns_none():
    assert kin.ik_level(2000, 0, 100, 0) is None


def test_ik_solutions_always_respect_joint_limits():
    rng = random.Random(3)
    solved = unsolved = 0
    for _ in range(600):
        x, y, z = rng.uniform(-700, 700), rng.uniform(-700, 700), rng.uniform(-300, 1000)
        yaw = rng.uniform(-180, 180)
        sol = kin.ik_level(x, y, z, yaw)
        if sol is None:
            unsolved += 1
            continue
        solved += 1
        kin.check_limits(sol)
        x2, y2, z2, _r, _p, yaw2 = kin.fk(sol)
        assert (x2, y2, z2) == pytest.approx((x, y, z), abs=1e-6)
        assert angle_close(yaw2, yaw)
    assert solved > 50 and unsolved > 50


def test_check_limits_names_the_joint():
    kin.check_limits([0, 120, 0, 0, 0])
    with pytest.raises(ValueError, match="J2"):
        kin.check_limits([0, 121, 0, 0, 0])
    with pytest.raises(ValueError, match="J3"):
        kin.check_limits([0, 0, 12, 0, 0])


def test_is_level():
    assert kin.is_level([0, 0, 0, 0, 0])
    assert kin.is_level([40, 30, -50, 20, 90])
    assert not kin.is_level([0, 0, 0, 10, 0])
