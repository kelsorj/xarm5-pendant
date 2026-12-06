"""Kinematics of the UFACTORY xArm 5.

Link dimensions come from UFACTORY's published ``xarm5.urdf.xacro``. Every
joint turns about the +Z axis of its own frame. Public functions take and
return millimetres and degrees, matching the controller.

The xArm 5 has five axes: J1 turns the whole arm about the vertical, J2-J4
are parallel and work in one vertical plane, J5 spins the tool. The
controller therefore only accepts Cartesian targets with the flange level
(roll 180, pitch 0), which happens exactly when J2 + J3 + J4 = 0.
"""

from __future__ import annotations

import itertools
import math
from typing import Sequence

import numpy as np

NUM_JOINTS = 5

#: Joint frame origins in the parent link frame (metres, radians, URDF order).
JOINT_ORIGINS: list[dict] = [
    {"xyz": (0.0, 0.0, 0.267), "rpy": (0.0, 0.0, 0.0)},
    {"xyz": (0.0, 0.0, 0.0), "rpy": (-math.pi / 2, 0.0, 0.0)},
    {"xyz": (0.0535, -0.2845, 0.0), "rpy": (0.0, 0.0, 0.0)},
    {"xyz": (0.0775, 0.3425, 0.0), "rpy": (0.0, 0.0, 0.0)},
    {"xyz": (0.076, 0.097, 0.0), "rpy": (-math.pi / 2, 0.0, 0.0)},
]

#: Joint travel in degrees (lower, upper).
JOINT_LIMITS_DEG: list[tuple[float, float]] = [
    (-360.0, 360.0),
    (-118.0, 120.0),
    (-225.0, 11.0),
    (-97.0, 180.0),
    (-360.0, 360.0),
]

_LIMIT_TOL = 1e-6


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def _origin_matrix(origin: dict) -> np.ndarray:
    roll, pitch, yaw = origin["rpy"]
    m = np.eye(4)
    m[:3, :3] = _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)
    m[:3, 3] = origin["xyz"]
    return m


_ORIGIN_MATRICES = [_origin_matrix(o) for o in JOINT_ORIGINS]


def link_transforms(q_deg: Sequence[float]) -> list[np.ndarray]:
    """Base-to-frame matrices for the base and links 1-5 (metres)."""
    frames = [np.eye(4)]
    t = np.eye(4)
    for origin, q in zip(_ORIGIN_MATRICES, q_deg):
        joint = np.eye(4)
        joint[:3, :3] = _rot_z(math.radians(q))
        t = t @ origin @ joint
        frames.append(t)
    return frames


def fk(q_deg: Sequence[float], tcp_z_mm: float = 0.0) -> list[float]:
    """Tool pose ``[x, y, z, roll, pitch, yaw]`` in mm and degrees.

    ``tcp_z_mm`` is a tool length along the flange axis (a gripper). Angles
    use the controller's convention: ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.
    """
    t = link_transforms(q_deg)[-1]
    r = t[:3, :3]
    p = (t[:3, 3] + r[:, 2] * (tcp_z_mm / 1000.0)) * 1000.0
    pitch = math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0]))
    if abs(math.cos(pitch)) < 1e-9:  # gimbal lock: fold everything into yaw
        roll = 0.0
        yaw = math.atan2(-r[0, 1], r[1, 1])
    else:
        roll = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(r[1, 0], r[0, 0])
    return [float(p[0]), float(p[1]), float(p[2]),
            math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def _wrap(deg: float) -> float:
    """Wrap an angle into (-180, 180]."""
    return -((-deg + 180.0) % 360.0 - 180.0)


def is_level(q_deg: Sequence[float], tol_deg: float = 0.5) -> bool:
    """True when the flange is level, i.e. Cartesian moves are possible."""
    return abs(_wrap(q_deg[1] + q_deg[2] + q_deg[3])) < tol_deg


def check_limits(q_deg: Sequence[float]) -> None:
    """Raise ``ValueError`` naming the first joint outside its travel."""
    for i, (q, (lo, hi)) in enumerate(zip(q_deg, JOINT_LIMITS_DEG), start=1):
        if not lo - _LIMIT_TOL <= q <= hi + _LIMIT_TOL:
            raise ValueError(
                f"J{i} target {q:.2f}° is outside its range {lo:g}° to {hi:g}°")


def _within_limits_near(index: int, deg: float, ref: float) -> float | None:
    """The 360°-equivalent of ``deg`` inside joint ``index``'s limits nearest ``ref``."""
    lo, hi = JOINT_LIMITS_DEG[index]
    base = _wrap(deg)
    options = [base + 360.0 * k for k in (-2, -1, 0, 1, 2)]
    options = [o for o in options if lo - _LIMIT_TOL <= o <= hi + _LIMIT_TOL]
    if not options:
        return None
    return min(options, key=lambda o: abs(o - ref))


# Planar geometry of the J2-J3-J4 chain, in (radial, up) millimetres at zero.
_UPPER = (53.5, 284.5)      # J2 -> J3
_FORE = (77.5, -342.5)      # J3 -> J4
_WRIST = (76.0, -97.0)      # J4 -> flange, with the flange level
_SHOULDER_Z = 267.0
_L1 = math.hypot(*_UPPER)
_L2 = math.hypot(*_FORE)
_A1 = math.atan2(_UPPER[1], _UPPER[0])
_A2 = math.atan2(_FORE[1], _FORE[0])


def ik_level(x: float, y: float, z: float, yaw_deg: float,
             tcp_z_mm: float = 0.0,
             ref_deg: Sequence[float] | None = None) -> list[float] | None:
    """Joint angles that put the tool at ``(x, y, z)`` mm with the flange level.

    Returns the solution closest to ``ref_deg`` (the zero pose if omitted),
    or ``None`` when the point is out of reach or needs a joint past its
    limit.
    """
    ref = list(ref_deg) if ref_deg is not None else [0.0] * NUM_JOINTS
    r = math.hypot(x, y)
    facing = math.degrees(math.atan2(y, x)) if r > 1e-9 else ref[0]
    wz = z + tcp_z_mm - _WRIST[1] - _SHOULDER_Z

    best: list[float] | None = None
    best_cost = math.inf
    # The arm can face the target or reach over backwards; elbow up or down.
    for (q1, radial), elbow in itertools.product(((facing, r), (facing + 180.0, -r)), (1.0, -1.0)):
        wr = radial - _WRIST[0]
        d2 = wr * wr + wz * wz
        cos_g = (d2 - _L1 * _L1 - _L2 * _L2) / (2.0 * _L1 * _L2)
        if abs(cos_g) > 1.0 + 1e-12:
            continue
        g = elbow * math.acos(max(-1.0, min(1.0, cos_g)))
        # g is the angle from the upper arm to the forearm in the (radial, up)
        # plane. A positive joint angle leans the arm forward, which is a
        # clockwise turn in that plane, hence the subtractions.
        upper_dir = math.atan2(wz, wr) - math.atan2(_L2 * math.sin(g), _L1 + _L2 * math.cos(g))
        q2 = math.degrees(_A1 - upper_dir)
        q3 = math.degrees(_A2 - _A1 - g)
        raw = [q1, q2, q3, -(q2 + q3), q1 - yaw_deg]
        sol = [_within_limits_near(i, a, ref[i]) for i, a in enumerate(raw)]
        if any(a is None for a in sol):
            continue
        # Re-derive J4 after wrapping so the flange stays exactly level.
        level_q4 = _within_limits_near(3, -(sol[1] + sol[2]), ref[3])
        if level_q4 is None:
            continue
        sol[3] = level_q4
        cost = sum((a - b) ** 2 for a, b in zip(sol, ref))
        if cost < best_cost:
            best, best_cost = [float(a) for a in sol], cost
    return best
