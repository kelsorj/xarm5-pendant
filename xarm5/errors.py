"""Readable explanations for the codes the arm and the vendor SDK return."""

from __future__ import annotations

import contextlib
import io
import warnings
from functools import lru_cache


class XArmError(RuntimeError):
    """The arm refused or failed a command.

    ``code`` is the controller's error number when ``kind == "controller"``
    (the Cxx code shown on the control box and in UFACTORY Studio), the
    gripper's when ``kind == "gripper"``, or the SDK return code when
    ``kind == "api"``. It is ``None`` for refusals the driver made itself.
    """

    def __init__(self, message: str, code: int | None = None, kind: str | None = None):
        super().__init__(message)
        self.code = code
        self.kind = kind


@lru_cache(maxsize=1)
def load_sdk():
    """Import the vendor SDK quietly (it prints a banner and compile warnings)."""
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore", SyntaxWarning)
        from xarm.core.config import x_code
        from xarm.wrapper import XArmAPI
    return XArmAPI, x_code


def _from_table(table_name: str, code: int, label: str) -> str:
    try:
        _api, x_code = load_sdk()
        entry = getattr(x_code, table_name).get(int(code))
    except Exception:  # SDK missing or reshaped: fall back to the bare number
        entry = None
    if not entry:
        return f"{label} {code}"
    title = entry["en"]["title"].strip().rstrip(".")
    desc = entry["en"].get("desc", "").strip()
    text = f"{title} ({label} {code})"
    return f"{text}. {desc}" if desc else text


def describe_controller_error(code: int) -> str:
    return "" if not code else _from_table("ControllerErrorCodeMap", code, "error")


def describe_controller_warn(code: int) -> str:
    return "" if not code else _from_table("ControllerWarnCodeMap", code, "warning")


def describe_gripper_error(code: int) -> str:
    return "" if not code else _from_table("BioGripperErrorCodeMap", code, "gripper error")


_API_TEXT = {
    -1: "the arm is not connected",
    -2: "the arm is not ready to move (motors off, stopped, or an error is latched)",
    -3: "the SDK rejected the arguments",
    -4: "the controller does not know this command",
    -6: "the target is outside the Cartesian limits",
    -7: "the target is outside the joint limits",
    -8: "a value is out of range",
    -9: "the motion was stopped",
    1: "the controller has an uncleared error",
    2: "the controller has an uncleared warning",
    3: "the controller did not reply in time",
    4: "the controller's reply was garbled (length)",
    5: "the controller's reply was garbled (sequence)",
    6: "the controller's reply was garbled (protocol)",
    7: "the controller answered a different command",
    8: "the command could not be sent",
    9: "the arm is not ready to move",
    10: "the controller rejected the command",
    11: "the controller reported an unspecified failure",
    12: "the controller rejected a parameter",
    20: "wrong tool port address",
    21: "the tool port does not support that baud rate",
    22: "the tool port baud rate does not match the gripper",
    23: "the gripper's reply had the wrong length",
    100: "timed out waiting for the move to finish",
    101: "lost contact while waiting for the move to finish",
    102: "the gripper reports a fault",
    103: "the gripper is not enabled",
}


def describe_api_code(code: int) -> str:
    text = _API_TEXT.get(int(code), "the SDK reported a failure")
    return f"{text} (code {code})"
