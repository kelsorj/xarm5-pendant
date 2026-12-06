# xArm 5 Driver and 3D Control Panel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Python driver for the xArm 5 + BIO gripper and a browser control panel with a live 3D view built from UFACTORY's STEP model.

**Architecture:** `xarm5.XArm5` wraps the vendor SDK object (or `SimArm`, a stand-in with the same surface) and is the only thing that talks to the arm. A FastAPI server owns one driver, exposes commands over REST and pushes state over a WebSocket. A three.js page renders per-link meshes converted once from the STEP file and posed with the same joint origins the Python kinematics uses.

**Tech Stack:** Python 3.12 (uv venv), `xarm-python-sdk` 1.18.x, FastAPI + uvicorn, numpy, pytest; `cadquery-ocp` + `trimesh` for the one-time conversion; three.js (vendored, no CDN at runtime).

**Spec:** `docs/superpowers/specs/2026-12-05-xarm5-control-panel-design.md`

## Global Constraints

- Arm is at `192.168.1.195` (controller ports 502, 30001–30003 open). Mac adapter `USB 10/100/1000 LAN` is `192.168.1.50/24` (was `192.168.0.1/24`).
- Units at every public boundary: millimetres, degrees, mm/s, deg/s.
- Against the real arm during development: connect and read only. No enable, no mode/state change, no motion, no gripper command, no tool-baud change.
- Folder is not a git repository; there are no commit steps.
- No network access at runtime: three.js and meshes are served from `xarm5/web/`.
- Joint origins (parent frame, metres / radians), all axes +Z, from UFACTORY's `xarm5.urdf.xacro`:
  J1 `xyz 0 0 0.267`; J2 `rpy -π/2 0 0`; J3 `xyz 0.0535 -0.2845 0`; J4 `xyz 0.0775 0.3425 0`; J5 `xyz 0.076 0.097 0, rpy -π/2 0 0`.
- Joint limits (deg): J1 ±360; J2 −118…120; J3 −225…11; J4 −97…180; J5 ±360.
- Zero pose TCP must come out at `(207, 0, 112) mm, roll 180°, pitch 0°, yaw 0°`.
- Speed caps in the driver: joints ≤ 60 deg/s (default 20), linear ≤ 200 mm/s (default 50).

## Review Focus

1. Cable pulled / controller off mid-session: panel shows "disconnected" within ~2 s; commands return a readable error, never a stack trace.
2. Command sent while the arm holds an uncleared error or is not enabled: refused with the controller's own error text.
3. Cartesian jog while the flange is not level (xArm 5 has 5 axes; Cartesian moves need roll 180° / pitch 0°): refused with an explanation, no motion.
4. Joint target outside limits, non-numeric, wrong length, NaN: rejected before anything is sent.
5. State not yet reported after connect (SDK returns `None`/empty): `state()` still returns a well-formed snapshot.

Tests for 2–5 live in Tasks 2–4; 1 is exercised in Task 4 (`test_ws_reports_disconnect`).

---

### Task 1: Project scaffold and kinematics

**Files:** Create `pyproject.toml`, `xarm5/__init__.py`, `xarm5/kinematics.py`, `tests/test_kinematics.py`.

**Interfaces — produces:**
- `JOINT_ORIGINS: list[dict]` (`xyz` metres, `rpy` radians), `JOINT_LIMITS_DEG: list[tuple[float, float]]`
- `link_transforms(q_deg: Sequence[float]) -> list[np.ndarray]` — six 4×4 base→frame matrices (base, link1…link5), metres
- `fk(q_deg, tcp_z_mm: float = 0.0) -> list[float]` — `[x, y, z, roll, pitch, yaw]` mm / deg, xArm RPY convention (`Rz(yaw)·Ry(pitch)·Rx(roll)`)
- `ik_level(x, y, z, yaw_deg, tcp_z_mm=0.0, ref_deg=None) -> list[float] | None` — flange-level solution nearest `ref_deg`, `None` if unreachable or outside limits
- `is_level(q_deg, tol_deg=0.5) -> bool`; `check_limits(q_deg) -> None` (raises `ValueError` naming the joint)

- [ ] Create the venv with `uv venv --python 3.12` and install runtime + dev dependencies from `pyproject.toml`.
- [ ] Write tests: `test_zero_pose` (`fk([0]*5)` ≈ `[207, 0, 112, ±180, 0, 0]` within 1e-6); `test_j1_rotates_about_z` (`fk([90,0,0,0,0])` ≈ `x 0, y 207, yaw 90`); `test_ik_roundtrip` (200 random in-limit level poses: `fk(ik_level(...))` reproduces x, y, z, yaw within 1e-6); `test_ik_unreachable` (`ik_level(2000, 0, 100, 0) is None`); `test_check_limits` (J2 = 121 raises, message contains "J2"); `test_is_level` (zero pose level; `[0,0,0,10,0]` not).
- [ ] Run `uv run pytest tests/test_kinematics.py -q` — fails on import.
- [ ] Implement `kinematics.py`. IK: `q1 = atan2(y, x)`; wrist = `(hypot(x, y) − 76, z + 97 + tcp_z − 267)`; two-link planar solve with link vectors `(53.5, 284.5)` and `(77.5, −342.5)`; `q4 = −(q2 + q3)`; `q5 = q1 − yaw`.
- [ ] Run again — all pass.

### Task 2: Simulated arm

**Files:** Create `xarm5/sim.py`, `tests/test_sim.py`.

**Interfaces — produces** `SimArm(tick_hz: float = 100)` exposing the subset of `XArmAPI` the driver uses, same names, same return shapes (`code` or `(code, value)`), degrees/mm:
properties `connected, state, mode, error_code, warn_code, has_error, angles, position, version, motion_enable, tcp_offset`; methods `connect, disconnect, motion_enable, set_mode, set_state, clean_error, clean_warn, get_servo_angle, get_position, set_servo_angle(angle=, speed=, wait=), set_position(x=, y=, z=, roll=, pitch=, yaw=, speed=, wait=), move_gohome, emergency_stop, set_bio_gripper_enable, open_bio_gripper, close_bio_gripper, set_bio_gripper_speed, get_bio_gripper_status, get_bio_gripper_error, clean_bio_gripper_error`. Extra for tests: `inject_error(code: int)`, `time_scale: float` (motion runs `time_scale`× real time).

Behaviour to pin: motion happens on a background thread at the commanded speed; commands return `-2`-style "not ready" codes (use the SDK's own constants) when not enabled or `state` ≠ 0/1/2; unreachable or non-level Cartesian target sets `error_code = 21`, `state = 4`; `emergency_stop` halts within one tick and sets `state = 4`.

- [ ] Write tests: `test_starts_disabled_and_refuses_motion`; `test_joint_move_reaches_target` (`wait=True`, final `angles[:5]` ≈ target within 0.01); `test_move_takes_time` (30° at 30 deg/s with `time_scale=10` takes 0.08–0.3 s); `test_estop_halts` (stop mid-move: joint stays strictly between start and target, `state == 4`); `test_cartesian_move` (level pose, +50 mm X: `position[0]` increases by 50 ± 0.05); `test_cartesian_refused_when_not_level` (`error_code == 21`); `test_gripper_open_close` (status reflects last command).
- [ ] Run — fail. Implement. Run — pass.

### Task 3: Driver

**Files:** Create `xarm5/errors.py`, `xarm5/driver.py`, `tests/test_driver.py`. Modify `xarm5/__init__.py` to export `XArm5`, `XArmError`, `ArmState`.

**Interfaces — consumes** `SimArm`, `kinematics`. **Produces:**
- `class XArmError(RuntimeError)` with `.code: int | None`
- `describe_controller_error(code) -> str`, `describe_api_code(code) -> str` (text taken from the SDK's own tables where present)
- `@dataclass ArmState`: `connected, simulated, ip, enabled, ready, moving, mode, state, state_text, error_code, error_text, warn_code, warn_text, joints: list[float], tcp: list[float], level: bool, gripper: dict, speed: dict, version: str`; `.to_dict()`
- `class XArm5(ip: str | None = None, *, simulate: bool = False, joint_speed=20.0, linear_speed=50.0)` with `connect()`, `disconnect()`, context-manager support, `state() -> ArmState`, `enable()`, `disable()`, `clear_errors()`, `stop()`, `home(wait=True)`, `move_joints(angles, speed=None, wait=True)`, `jog_joint(index, delta_deg, wait=True)`, `move_to(x, y, z, yaw=None, speed=None, wait=True)`, `jog_cartesian(dx=0, dy=0, dz=0, dyaw=0, wait=True)`, `set_speed(joint=None, linear=None)`, `gripper_enable()`, `gripper_open()`, `gripper_close()`, `gripper_set_speed(speed)`, and `.sdk` (the underlying object, for anything not wrapped).
- Caps: `MAX_JOINT_SPEED = 60`, `MAX_LINEAR_SPEED = 200`, `MAX_JOG_DEG = 30`, `MAX_JOG_MM = 100`.

- [ ] Write tests (all on `simulate=True`, `time_scale` raised): `test_state_before_connect_is_well_formed` (no exception; `connected False`, `joints == [0]*5`); `test_motion_refused_until_enabled` (`XArmError`, message mentions "enable"); `test_move_joints_reaches_target`; `test_move_joints_validates` (wrong length, NaN, string, out-of-limit each raise `ValueError` and send nothing — assert on a spy); `test_speed_is_capped` (`speed=500` reaches the SDK as 60); `test_jog_is_bounded` (`jog_joint(0, 90)` raises `ValueError`); `test_cartesian_refused_when_not_level` (message mentions "level"); `test_error_blocks_motion_with_text` (inject 22: message contains the controller's text and "22"); `test_clear_errors_recovers`; `test_stop_halts_and_reports` (`state().ready is False` after); `test_gripper_commands`; `test_nonzero_code_raises` (stub returning 9).
- [ ] Run — fail. Implement. Run — pass.

### Task 4: Server

**Files:** Create `xarm5/server.py`, `tests/test_server.py`.

**Interfaces — consumes** `XArm5`. **Produces** `create_app(driver: XArm5 | None = None, default_ip: str = "192.168.1.195") -> FastAPI` and `main()` (`python -m xarm5.server [--ip IP | --sim] [--port 8765] [--no-connect]`, binds `127.0.0.1` only).

Routes: `GET /` (page), `GET /static/*`, `GET /api/model` (joint origins, limits, mesh file names, caps), `GET /api/state`, `WS /ws` (state JSON at 20 Hz), and `POST /api/{connect, disconnect, enable, disable, clear, stop, home, move_joints, jog_joint, jog_cartesian, speed, gripper}`. Every POST returns `{"ok": true, "state": {...}}` or HTTP 4xx `{"ok": false, "error": "<readable>"}`; `ValueError` → 400, `XArmError` → 409. Motion endpoints call the driver with `wait=False`.

- [ ] Write tests with `TestClient` and a simulated driver: `test_state_shape`; `test_model_matches_kinematics`; `test_motion_before_enable_is_409_with_text`; `test_bad_payload_is_400` (five angles required; NaN; out of limit); `test_enable_move_stop_flow`; `test_ws_streams_state` (two frames, `joints` length 5); `test_ws_reports_disconnect` (after `/api/disconnect`, next frame has `connected false`); `test_stop_always_allowed` (works when disabled and when disconnected).
- [ ] Run — fail. Implement. Run — pass.

### Task 5: Mesh conversion

**Files:** Create `tools/convert_step.py`; output `xarm5/web/models/{base,link1,link2,link3,link4,link5}.glb`, `gripper_{base,left,right}.glb`, `models.json`.

- [ ] Read the STEP with OCP (`STEPCAFControl_Reader`), list the named parts (`J1`…`J5`, `Tool head`) with bounding boxes; tessellate at 0.1 mm linear / 0.3 rad angular deflection, welding vertices per B-rep face only (smooth within a surface, crisp between).
- [ ] Find the STEP→base transform and the pose the model was drawn in by matching cylinder axes in the parts to joint axes from `link_transforms`; express each part in its own link frame (`inv(T_link) · T_step→base · vertices`), metres.
- [ ] Check: for every joint, both neighbouring parts contain a cylindrical face whose axis is within 0.05 mm / 0.1° of that link frame's Z. Print a table; fail loudly otherwise.
- [ ] Export one GLB per link with trimesh. Fetch UFACTORY's BIO gripper meshes (`xarm_ros/xarm_description/meshes/gripper/bio/*.stl`) and `bio_gripper.urdf.xacro`; convert to GLB in the gripper's frames; record finger joint origins, axis and travel in `models.json`.

### Task 6: Control panel

**Files:** Create `xarm5/web/index.html`, `style.css`, `app.js`, `scene.js`, `vendor/three/*`.

- [ ] Vendor three.js (`three.module.min.js` + core, `OrbitControls`, `GLTFLoader`, `BufferGeometryUtils`) with an import map.
- [ ] `scene.js`: build the kinematic tree from `/api/model`, load meshes, expose `setJoints(deg[])`, `setGhost(deg[] | null)`, `setGripper(openFraction)`; Z-up robot inside a Y-up scene; orbit controls; floor grid; TCP axes marker.
- [ ] `app.js` + markup: connection bar (IP, Connect, Simulate, status), Enable/Disable, Clear error, STOP (also Space / Esc), speed, joint rows (slider target → ghost, ± jog, Move / Reset), Cartesian jog pad (X/Y/Z/Yaw with step size; disabled with a reason when not level), gripper (Enable, Open, Close, speed), readouts (joints, TCP, mode/state, error text). Controls that move the arm are inert unless `enabled && ready`.
- [ ] Follow the frontend-design skill for the visual pass.

### Task 7: Verification and README

**Files:** Create `README.md`.

- [ ] `uv run pytest -q` — all pass.
- [ ] Run `--sim`, drive every control in the browser: enable, slider + ghost + Move, each jog, home, STOP mid-move, gripper, error injection and clear; no console errors; screenshot.
- [ ] Run against `192.168.1.195` read-only: page shows the real joints / TCP / state; 3D pose matches reported TCP (`fk(joints)` vs controller `position` within 1 mm, allowing for the configured TCP offset).
- [ ] README: install, run, driver example, safety notes, how to put the adapter back.
