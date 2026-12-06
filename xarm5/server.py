"""Local web server behind the xArm 5 control panel.

    python -m xarm5.server                 # connect to the arm at 192.168.0.10
    python -m xarm5.server --ip 10.0.0.7   # another address
    python -m xarm5.server --sim           # no hardware, simulated arm

The server owns one :class:`~xarm5.driver.XArm5`. Commands arrive as POSTs
and answer ``{"ok": true, "state": {...}}`` or ``{"ok": false, "error":
"..."}``; state is pushed to the page over a WebSocket twenty times a
second. It listens on this computer only and refuses requests that come
from any other web page, so nothing else can drive the arm through it.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import logging
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import kinematics as kin
from .driver import STILL_MOVING, XArm5
from .errors import XArmError

log = logging.getLogger("xarm5.server")

WEB_DIR = Path(__file__).parent / "web"
DEFAULT_IP = "192.168.0.10"
PUSH_HZ = 20.0
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class Panel:
    """The one driver the panel talks to. ``/api/connect`` swaps it."""

    def __init__(self, driver: XArm5 | None, default_ip: str):
        self.default_ip = default_ip
        self.driver = driver if driver is not None else XArm5(default_ip)
        self.lock = threading.Lock()
        self.one_move = threading.Lock()    # motion commands from the page, one at a time
        self._running = threading.Event()
        self._threads: list[threading.Thread] = []

    def snapshot(self) -> dict:
        return self.driver.state().to_dict()

    # Background reads: joints often (smooth 3D), gripper status occasionally.
    def start(self) -> None:
        self._running.set()
        for target in (self._poll_joints, self._poll_gripper):
            thread = threading.Thread(target=target, daemon=True, name=target.__name__)
            thread.start()
            self._threads.append(thread)

    def let_go(self) -> None:
        """Disconnect, stopping the arm first if it is moving.

        Once the panel lets go, nobody can press STOP here. If the stop cannot
        be confirmed this raises and the arm stays connected, so STOP still works.
        """
        driver = self.driver
        if driver.state().moving:
            driver.stop()
        driver.disconnect()

    def shutdown(self) -> None:
        self._running.clear()
        for thread in self._threads:
            thread.join(timeout=3.0)
        self._threads.clear()
        try:
            self.let_go()
        except XArmError as exc:
            log.error("could not stop the arm on shutdown: %s", exc)
            self.driver.disconnect()

    def _poll_joints(self) -> None:
        while self._running.is_set():
            self.driver.refresh_joints()
            time.sleep(1.0 / PUSH_HZ)

    def _poll_gripper(self) -> None:
        while self._running.is_set():
            status = self.driver.refresh_gripper()
            # A gripper that does not answer costs a timeout per try: back off.
            pause = 0.5 if status["available"] else 5.0
            deadline = time.monotonic() + pause
            while self._running.is_set() and time.monotonic() < deadline:
                time.sleep(0.1)


class LocalOnly:
    """Refuse anything that is not this computer's own browser tab.

    Without this, any web page open in the same browser could post to
    ``http://127.0.0.1:<port>/api/home`` and move the arm. Requests must be
    addressed to a loopback name (blocks DNS rebinding) and, if they carry an
    ``Origin``, it must be this very server: same name, same port. That shuts
    out other web sites and also pages served by other programs on this computer.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
            host = headers.get("host", "")
            allowed = self._loopback("//" + host)
            if "origin" in headers:
                allowed = allowed and self._same_origin(headers["origin"], host)
            if not allowed:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    response = JSONResponse(
                        {"ok": False, "error": "This panel only answers its own page on this computer."},
                        status_code=403)
                    await response(scope, receive, send)
                return
        await self.app(scope, receive, send)

    @staticmethod
    def _loopback(url: str) -> bool:
        try:
            return urlsplit(url).hostname in _LOCAL_HOSTS
        except ValueError:
            return False

    @staticmethod
    def _same_origin(origin: str, host: str) -> bool:
        try:
            parts = urlsplit(origin)
        except ValueError:
            return False
        return parts.scheme in ("http", "https") and parts.netloc.lower() == host.lower()


class PageFiles(StaticFiles):
    """The page's files, re-checked by the browser on every load so an edited
    or upgraded page is never run from a stale copy."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _gripper(driver: XArm5, body: dict) -> None:
    action = body.get("action")
    if action == "enable":
        driver.gripper_enable()
    elif action == "open":
        driver.gripper_open()
    elif action == "close":
        driver.gripper_close()
    elif action == "speed":
        driver.gripper_set_speed(body.get("speed"))
    else:
        raise ValueError(f"gripper action must be enable, open, close or speed, got {action!r}")


# Motion commands return as soon as the arm accepts them (wait=False), so the
# page stays live and STOP is never queued behind a move.
#
# The page sends one move at a time and locks its motion keys while the arm is
# moving, but it only learns of a move a moment after it starts. So the rule is
# enforced here: a motion command is refused while the arm is moving, and the
# arm itself is asked, not the last report. STOP never waits behind this.
MOTION = {"home", "level", "move_joints", "jog_joint", "jog_cartesian"}

COMMANDS: dict[str, Callable[[XArm5, dict], Any]] = {
    "enable": lambda d, b: d.enable(),
    "disable": lambda d, b: d.disable(),
    "clear": lambda d, b: d.clear_errors(),
    "stop": lambda d, b: d.stop(),
    "home": lambda d, b: d.home(wait=False),
    "level": lambda d, b: d.level_wrist(wait=False),
    "move_joints": lambda d, b: d.move_joints(b.get("angles"), speed=b.get("speed"), wait=False),
    "jog_joint": lambda d, b: d.jog_joint(b.get("joint"), b.get("delta"), wait=False),
    "jog_cartesian": lambda d, b: d.jog_cartesian(
        dx=b.get("dx", 0), dy=b.get("dy", 0), dz=b.get("dz", 0), dyaw=b.get("dyaw", 0), wait=False),
    "speed": lambda d, b: d.set_speed(joint=b.get("joint"), linear=b.get("linear")),
    "gripper": _gripper,
}


def _model(default_ip: str) -> dict:
    meshes = None
    manifest = WEB_DIR / "models" / "models.json"
    if manifest.exists():
        meshes = json.loads(manifest.read_text())
    return {
        "joints": [{"xyz": list(o["xyz"]), "rpy": list(o["rpy"]), "limits": list(lim)}
                   for o, lim in zip(kin.JOINT_ORIGINS, kin.JOINT_LIMITS_DEG)],
        "meshes": meshes,
        "caps": {"joint_speed": XArm5.MAX_JOINT_SPEED, "linear_speed": XArm5.MAX_LINEAR_SPEED,
                 "jog_deg": XArm5.MAX_JOG_DEG, "jog_mm": XArm5.MAX_JOG_MM,
                 "gripper_speed": XArm5.MAX_GRIPPER_SPEED},
        "default_ip": default_ip,
    }


def create_app(driver: XArm5 | None = None, default_ip: str = DEFAULT_IP) -> FastAPI:
    panel = Panel(driver, default_ip)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        panel.start()
        try:
            yield
        finally:
            await run_in_threadpool(panel.shutdown)

    app = FastAPI(title="xArm 5 control panel", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(LocalOnly)
    app.state.panel = panel

    def ok() -> JSONResponse:
        return JSONResponse({"ok": True, "state": panel.snapshot()})

    def fail(status: int, message: str) -> JSONResponse:
        return JSONResponse({"ok": False, "error": message, "state": panel.snapshot()},
                            status_code=status)

    async def run(request: Request, action: Callable[[dict], Any]) -> JSONResponse:
        try:
            raw = await request.body()
            body = json.loads(raw) if raw.strip() else {}
            if not isinstance(body, dict):
                raise ValueError("The request body must be a JSON object.")
        except json.JSONDecodeError:
            return fail(400, "The request body is not valid JSON.")
        except ValueError as exc:
            return fail(400, str(exc))
        try:
            await run_in_threadpool(action, body)
        except ValueError as exc:
            return fail(400, str(exc))
        except XArmError as exc:
            return fail(409, str(exc))
        except Exception as exc:  # never leak a stack trace to the page
            log.exception("command failed unexpectedly")
            return fail(500, f"Unexpected failure: {exc}")
        return ok()

    def connect(body: dict) -> None:
        simulate = bool(body.get("simulate", False))
        ip = body.get("ip") or panel.default_ip
        if not simulate:
            try:
                ip = str(ipaddress.ip_address(str(ip).strip()))
            except ValueError:
                raise ValueError(f"{ip!r} is not a valid IP address.") from None
        with panel.lock:
            old = panel.driver
            panel.let_go()
            new = XArm5(None if simulate else ip, simulate=simulate,
                        joint_speed=old.joint_speed, linear_speed=old.linear_speed)
            panel.driver = new
            new.connect()

    def disconnect(_body: dict) -> None:
        with panel.lock:
            panel.let_go()

    @app.get("/")
    async def index():
        page = WEB_DIR / "index.html"
        if not page.exists():
            return PlainTextResponse("The control panel page is missing (xarm5/web/index.html).",
                                     status_code=500)
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    async def get_state():
        return ok()

    @app.get("/api/model")
    async def get_model():
        return _model(panel.default_ip)

    @app.post("/api/connect")
    async def post_connect(request: Request):
        return await run(request, connect)

    @app.post("/api/disconnect")
    async def post_disconnect(request: Request):
        return await run(request, disconnect)

    def register(name: str, command: Callable[[XArm5, dict], Any]) -> None:
        def act(body: dict) -> None:
            driver = panel.driver
            if name not in MOTION:
                command(driver, body)
                return
            with panel.one_move:
                if driver.is_moving():
                    raise XArmError(STILL_MOVING)
                command(driver, body)

        async def endpoint(request: Request):
            return await run(request, act)
        app.post(f"/api/{name}", name=name)(endpoint)

    for name, command in COMMANDS.items():
        register(name, command)

    @app.websocket("/ws")
    async def stream(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                frame = panel.snapshot()
                frame["t"] = time.time()
                await ws.send_json(frame)
                await asyncio.sleep(1.0 / PUSH_HZ)
        except (WebSocketDisconnect, RuntimeError):
            pass

    if WEB_DIR.exists():
        app.mount("/static", PageFiles(directory=WEB_DIR), name="static")
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="xArm 5 control panel")
    parser.add_argument("--ip", default=DEFAULT_IP, help=f"arm address (default {DEFAULT_IP})")
    parser.add_argument("--sim", action="store_true", help="use a simulated arm, no hardware")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-connect", action="store_true",
                        help="start without connecting; connect from the page")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = parser.parse_args(argv)

    import uvicorn

    driver = XArm5(simulate=True) if args.sim else XArm5(args.ip)
    if not args.no_connect:
        try:
            driver.connect()
            print(f"Connected to {'the simulated arm' if args.sim else args.ip}.", flush=True)
        except XArmError as exc:
            print(f"Not connected: {exc}", flush=True)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Control panel: {url}   (Ctrl-C to quit)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(driver, default_ip=args.ip), host="127.0.0.1", port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
