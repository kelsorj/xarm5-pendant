import re
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from xarm5 import XArm5, XArmError, kinematics as kin
from xarm5.server import create_app
from xarm5.sim import SimArm

BASE = "http://127.0.0.1:8765"
WS = "ws://127.0.0.1:8765/ws"


@pytest.fixture
def sim():
    return SimArm(time_scale=30.0)


@pytest.fixture
def driver(sim):
    d = XArm5(sdk=sim, simulate=True)
    d.connect()
    yield d
    d.disconnect()


@pytest.fixture
def client(driver):
    with TestClient(create_app(driver), base_url=BASE) as c:
        yield c


def state(client):
    return client.get("/api/state").json()["state"]


def wait_for(client, predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        s = state(client)
        if predicate(s):
            return s
        time.sleep(0.02)
    raise AssertionError(f"condition not reached; last state: {s}")


# ------------------------------------------------------------------- reads

def test_state_shape(client):
    r = client.get("/api/state")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    s = body["state"]
    assert s["connected"] is True and s["simulated"] is True
    assert len(s["joints"]) == 5 and len(s["tcp"]) == 6
    assert s["gripper"]["position"] == "unknown"


def test_model_matches_kinematics(client):
    m = client.get("/api/model").json()
    assert len(m["joints"]) == 5
    for joint, origin, limits in zip(m["joints"], kin.JOINT_ORIGINS, kin.JOINT_LIMITS_DEG):
        assert joint["xyz"] == list(origin["xyz"])
        assert joint["rpy"] == pytest.approx(list(origin["rpy"]))
        assert joint["limits"] == list(limits)
    assert m["caps"] == {"joint_speed": 60.0, "linear_speed": 200.0, "jog_deg": 30.0,
                         "jog_mm": 100.0, "gripper_speed": 4000}
    assert m["default_ip"] == "192.168.0.10"
    assert "meshes" in m


# ---------------------------------------------------------------- refusals

def test_motion_before_enable_is_409_with_text(client):
    r = client.post("/api/move_joints", json={"angles": [10, 0, 0, 0, 0]})
    assert r.status_code == 409
    body = r.json()
    assert body["ok"] is False
    assert "enable" in body["error"].lower()
    assert "Traceback" not in r.text
    assert body["state"]["joints"] == [0.0] * 5


@pytest.mark.parametrize("path,payload,needle", [
    ("/api/move_joints", {"angles": [0, 0, 0, 0]}, "5 angles"),
    ("/api/move_joints", {"angles": [0, "x", 0, 0, 0]}, "J2"),
    ("/api/move_joints", {"angles": [0, 121, 0, 0, 0]}, "J2"),
    ("/api/move_joints", {}, "5 angles"),
    ("/api/move_joints", [1, 2, 3], "object"),
    ("/api/jog_joint", {"joint": 9, "delta": 1}, "joint"),
    ("/api/jog_joint", {"joint": 1, "delta": 90}, "30"),
    ("/api/jog_cartesian", {"dx": 500}, "100"),
    ("/api/gripper", {"action": "squeeze"}, "action"),
    ("/api/speed", {"joint": "fast"}, "number"),
])
def test_bad_payload_is_400(client, path, payload, needle):
    client.post("/api/enable")
    r = client.post(path, json=payload)
    assert r.status_code == 400, r.text
    assert r.json()["ok"] is False
    assert needle in r.json()["error"]


def test_nan_in_payload_is_400(client):
    client.post("/api/enable")
    r = client.post("/api/move_joints", content='{"angles": [0, NaN, 0, 0, 0]}',
                    headers={"content-type": "application/json"})
    assert r.status_code == 400
    assert state(client)["joints"] == [0.0] * 5


def test_malformed_json_is_400(client):
    r = client.post("/api/move_joints", content="{not json",
                    headers={"content-type": "application/json"})
    assert r.status_code == 400
    assert r.json()["ok"] is False


def test_unexpected_failure_is_a_readable_500(client, driver, monkeypatch):
    def boom():
        raise RuntimeError("boom")

    monkeypatch.setattr(driver, "enable", boom)
    r = client.post("/api/enable")
    assert r.status_code == 500
    assert r.json()["ok"] is False and "boom" in r.json()["error"]
    assert "Traceback" not in r.text


# ------------------------------------------------------------------- flows

def test_enable_move_stop_flow(client, sim):
    r = client.post("/api/enable")
    assert r.status_code == 200 and r.json()["state"]["ready"] is True

    r = client.post("/api/move_joints", json={"angles": [20, 0, 0, 0, 0], "speed": 60})
    assert r.status_code == 200
    wait_for(client, lambda s: abs(s["joints"][0] - 20) < 0.01 and not s["moving"])

    sim.time_scale = 1.0
    t0 = time.monotonic()
    r = client.post("/api/move_joints", json={"angles": [90, 0, 0, 0, 0], "speed": 30})
    assert r.status_code == 200
    assert time.monotonic() - t0 < 0.5, "motion endpoints must not block until the move ends"
    wait_for(client, lambda s: s["moving"] and s["joints"][0] > 22)
    r = client.post("/api/stop")
    assert r.status_code == 200
    s = r.json()["state"]
    assert s["state_text"] == "stopped" and not s["ready"]
    time.sleep(0.2)
    held = state(client)["joints"][0]
    assert 22 < held < 90
    time.sleep(0.2)
    assert state(client)["joints"][0] == held


def test_jog_home_and_level(client):
    client.post("/api/enable")
    assert client.post("/api/jog_joint", json={"joint": 3, "delta": -10}).status_code == 200
    wait_for(client, lambda s: abs(s["joints"][2] + 10) < 0.01 and not s["moving"])

    r = client.post("/api/jog_cartesian", json={"dx": 10})
    assert r.status_code == 409 and "level" in r.json()["error"].lower()

    assert client.post("/api/level").status_code == 200
    s = wait_for(client, lambda s: s["level"] and not s["moving"])
    x = s["tcp"][0]
    assert client.post("/api/jog_cartesian", json={"dx": 10, "dyaw": 5}).status_code == 200
    wait_for(client, lambda s: abs(s["tcp"][0] - (x + 10)) < 0.05 and not s["moving"])

    assert client.post("/api/home").status_code == 200
    wait_for(client, lambda s: all(abs(j) < 0.01 for j in s["joints"]) and not s["moving"])


def test_disable_and_clear(client, sim):
    client.post("/api/enable")
    sim.inject_error(22)
    s = state(client)
    assert s["error_code"] == 22 and "Self-Collision" in s["error_text"]
    r = client.post("/api/enable")
    assert r.status_code == 409 and "clear" in r.json()["error"].lower()
    assert client.post("/api/clear").json()["state"]["error_code"] == 0
    assert client.post("/api/enable").json()["state"]["ready"] is True
    r = client.post("/api/disable")
    assert r.status_code == 200 and r.json()["state"]["enabled"] is False


def test_speed_endpoint(client):
    r = client.post("/api/speed", json={"joint": 45, "linear": 999})
    assert r.status_code == 200
    assert r.json()["state"]["speed"]["joint"] == 45.0
    assert r.json()["state"]["speed"]["linear"] == 200.0


def test_gripper_endpoint(client, sim):
    assert client.post("/api/gripper", json={"action": "enable"}).json()["state"]["gripper"]["enabled"]
    r = client.post("/api/gripper", json={"action": "close"})
    assert r.status_code == 200 and r.json()["state"]["gripper"]["position"] == "closed"
    r = client.post("/api/gripper", json={"action": "open"})
    assert r.json()["state"]["gripper"]["position"] == "open"
    r = client.post("/api/gripper", json={"action": "speed", "speed": 1200})
    assert r.status_code == 200 and sim.bio_gripper_speed == 1200


def test_stop_always_allowed(client):
    assert client.post("/api/stop").status_code == 200          # disabled
    assert client.post("/api/disconnect").status_code == 200
    assert client.post("/api/stop").status_code == 200          # disconnected
    assert state(client)["connected"] is False


# -------------------------------------------------------------- connection

def test_connect_simulated_then_fail_to_reach_a_real_one(client):
    client.post("/api/disconnect")
    r = client.post("/api/connect", json={"simulate": True})
    assert r.status_code == 200
    assert r.json()["state"]["connected"] and r.json()["state"]["simulated"]

    r = client.post("/api/connect", json={"ip": "127.0.0.1"})
    assert r.status_code == 409
    assert "No xArm controller answered at 127.0.0.1" in r.json()["error"]
    s = state(client)
    assert s["connected"] is False and s["simulated"] is False and s["ip"] == "127.0.0.1"


def test_connect_rejects_a_bad_address(client):
    r = client.post("/api/connect", json={"ip": "not an ip; rm -rf"})
    assert r.status_code == 400
    assert "address" in r.json()["error"].lower()


# -------------------------------------------------------------- letting go
# Once the panel lets go of an arm nobody can press STOP, so it stops it first.

@pytest.fixture
def stops(driver, monkeypatch):
    """Whether the arm was moving, for each STOP the server sends."""
    calls = []
    real_stop = driver.stop

    def spy():
        calls.append(driver.state().moving)
        real_stop()

    monkeypatch.setattr(driver, "stop", spy)
    return calls


def start_long_move(client, sim):
    client.post("/api/enable")
    sim.time_scale = 1.0
    assert client.post("/api/move_joints", json={"angles": [90, 0, 0, 0, 0], "speed": 30}).status_code == 200
    wait_for(client, lambda s: s["moving"])


def test_disconnect_stops_a_moving_arm_first(client, sim, stops):
    start_long_move(client, sim)
    assert client.post("/api/disconnect").status_code == 200
    assert stops == [True]
    assert state(client)["connected"] is False


def test_switching_arms_stops_a_moving_arm_first(client, sim, stops):
    start_long_move(client, sim)
    assert client.post("/api/connect", json={"simulate": True}).status_code == 200
    assert stops == [True]


def test_disconnect_leaves_a_still_arm_alone(client, stops):
    client.post("/api/enable")
    assert client.post("/api/disconnect").status_code == 200
    assert stops == []


def test_stays_connected_if_the_stop_fails(client, driver, sim, monkeypatch):
    start_long_move(client, sim)

    def refuse():
        raise XArmError("The arm did not confirm the stop.")

    monkeypatch.setattr(driver, "stop", refuse)
    r = client.post("/api/disconnect")
    assert r.status_code == 409
    assert "did not confirm the stop" in r.json()["error"]
    assert r.json()["state"]["connected"] is True


# -------------------------------------------------------------------- page

def test_index_page_is_served_and_names_files_that_exist(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert r.headers["cache-control"] == "no-store"
    paths = set(re.findall(r'"(/static/[^"]+)"', r.text))
    assert {"/static/app.js", "/static/style.css"} <= paths
    for path in paths:
        if not path.endswith("/"):          # the import map also names a folder
            assert client.get(path).status_code == 200, path


def test_page_scripts_import_only_files_that_are_served(client):
    served = {"three": "/static/vendor/three/three.module.js"}
    for script in ("app.js", "scene.js"):
        source = client.get(f"/static/{script}")
        assert source.status_code == 200, script
        for name in re.findall(r"from '([^']+)'", source.text):
            path = served.get(name, name.replace("three/addons/", "/static/vendor/three/addons/"))
            assert client.get(path).status_code == 200, f"{script} imports {name}"


def test_every_mesh_in_the_manifest_is_served(client):
    meshes = client.get("/api/model").json()["meshes"]
    assert meshes is not None, "run tools/convert_step.py to make the 3D model"
    gripper = meshes["gripper"]
    for name in [*meshes["links"], gripper["base"], gripper["left"], gripper["right"]]:
        r = client.get(f"/static/models/{name}")
        assert r.status_code == 200 and len(r.content) > 1000, name


def test_page_files_are_rechecked_on_every_load(client):
    # Without this a browser may keep running an old app.js after the files change.
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"


# --------------------------------------------------------------- websocket

def test_ws_streams_state(client):
    with client.websocket_connect(WS) as ws:
        a = ws.receive_json()
        b = ws.receive_json()
    assert len(a["joints"]) == 5 and len(b["joints"]) == 5
    assert a["connected"] is True
    assert b["t"] >= a["t"]


def test_ws_reports_disconnect(client):
    with client.websocket_connect(WS) as ws:
        assert ws.receive_json()["connected"] is True
        client.post("/api/disconnect")
        deadline = time.monotonic() + 2.0
        frame = ws.receive_json()
        while frame["connected"] and time.monotonic() < deadline:
            frame = ws.receive_json()
    assert frame["connected"] is False
    assert frame["state_text"] == "disconnected"


def test_ws_follows_motion(client, sim):
    client.post("/api/enable")
    sim.time_scale = 2.0
    with client.websocket_connect(WS) as ws:
        ws.receive_json()
        client.post("/api/move_joints", json={"angles": [30, 0, 0, 0, 0], "speed": 60})
        seen = [ws.receive_json()["joints"][0] for _ in range(8)]
    assert seen == sorted(seen)
    assert len({round(v, 3) for v in seen}) >= 4, seen


# ---------------------------------------------------------------- security

@pytest.mark.parametrize("headers", [
    {"origin": "http://evil.example"},
    {"origin": "http://127.0.0.1.evil.example:8765"},
    {"host": "evil.example:8765"},
    {"origin": "null"},
])
def test_cross_site_requests_cannot_command_the_arm(client, headers):
    r = client.post("/api/enable", headers=headers)
    assert r.status_code == 403
    assert state(client)["enabled"] is False


@pytest.mark.parametrize("host", ["127.0.0.1:8765", "localhost:8765"])
def test_same_origin_requests_are_allowed(client, host):
    headers = {"host": host, "origin": f"http://{host}"}
    assert client.post("/api/enable", headers=headers).status_code == 200


@pytest.mark.parametrize("origin", [
    "http://localhost:3000",          # another program's page on this computer
    "http://127.0.0.1:9999",
    "http://localhost:8765",          # right port, but not the name the request was sent to
    "https://127.0.0.1",
])
def test_other_local_pages_cannot_command_the_arm(client, origin):
    r = client.post("/api/enable", headers={"origin": origin})
    assert r.status_code == 403
    assert state(client)["enabled"] is False


def test_ws_refuses_other_origins(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(WS, headers={"origin": "http://evil.example"}) as ws:
            ws.receive_json()
    # ...and the same socket is accepted from the panel's own origin.
    with client.websocket_connect(WS, headers={"origin": BASE}) as ws:
        assert ws.receive_json()["connected"] is True


# ------------------------------------------------- one move at a time from the page
# Found in review: the page locks its motion keys while the arm moves, but the
# server took the commands anyway, and the page only learns of a move a moment later.

@pytest.mark.parametrize("path, body", [
    ("/api/move_joints", {"angles": [0, 0, 0, 0, 0]}),
    ("/api/home", None),
    ("/api/jog_joint", {"joint": 1, "delta": 5}),
    ("/api/jog_cartesian", {"dz": -5}),
    ("/api/level", None),
])
def test_motion_commands_are_refused_while_the_arm_is_moving(client, sim, path, body):
    start_long_move(client, sim)
    r = client.post(path, json=body)
    assert r.status_code == 409
    assert "still moving" in r.json()["error"]
    time.sleep(0.3)
    s = state(client)
    assert s["moving"] and s["joints"][0] > 0, "the first move must carry on untouched"
    client.post("/api/stop")


def test_stop_and_gripper_still_work_while_the_arm_is_moving(client, sim):
    start_long_move(client, sim)
    assert client.post("/api/gripper", json={"action": "close"}).status_code == 200
    assert state(client)["moving"]
    assert client.post("/api/stop").status_code == 200
    assert not state(client)["moving"]


def test_two_moves_sent_together_cannot_both_be_accepted(client, sim):
    import concurrent.futures
    client.post("/api/enable")
    sim.time_scale = 1.0
    targets = [[40, 0, 0, 0, 0], [-40, 0, 0, 0, 0]]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        codes = sorted(r.status_code for r in pool.map(
            lambda t: client.post("/api/move_joints", json={"angles": t, "speed": 30}), targets))
    assert codes == [200, 409]
    client.post("/api/stop")
