"""The runner must forward the knobs the test harness documents, and the knob's resolver must hold its bounds.

``scripts/run_tests.sh`` starts every per-file pytest under ``env -i`` and forwards ``HERMES_TEST_*``
knobs only through its explicit ``TEST_ENV`` allowlist. A knob that test code reads but the allowlist
omits is a silent no-op for everyone invoking the runner. The kanban e2e worker-exit pin
``HERMES_TEST_WORKER_EXIT_TIMEOUT_S`` (``tests/e2e/core/kanban/_helpers.py``) shipped that way: the
resolver honoured it under bare pytest, the runner dropped it.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.e2e.core.kanban import _helpers as kanban_helpers

_REPO = Path(__file__).resolve().parents[2]
_RUNNER = _REPO / "scripts" / "run_tests.sh"
KNOB = "HERMES_TEST_WORKER_EXIT_TIMEOUT_S"


def _runner_allowlist() -> set[str]:
    text = _RUNNER.read_text(encoding="utf-8")
    match = re.search(r"for _test_var in (.*?); do", text, re.DOTALL)
    assert match, "TEST_ENV allowlist loop not found in scripts/run_tests.sh"
    return set(match.group(1).split())


def test_runner_forwards_the_worker_exit_timeout_pin():
    assert KNOB in _runner_allowlist(), (
        f"{KNOB} is read by _helpers.worker_exit_timeout() but missing from the TEST_ENV allowlist "
        "in scripts/run_tests.sh, so the hermetic env -i drops it and the pin is a silent no-op"
    )


@pytest.mark.platforms("posix")
def test_runner_delivers_worker_exit_timeout_pin_through_env_i(tmp_path):
    """End-to-end proof through the real shell runner: ``env -i`` delivers the pin to the resolver."""
    case = tmp_path / "test_worker_exit_pin_canary.py"
    case.write_text(
        "import os\n"
        "from tests.e2e.core.kanban import _helpers\n"
        "def test_canary():\n"
        f"    assert os.environ.get({KNOB!r}) == '42'\n"
        "    assert _helpers.worker_exit_timeout() == 42.0\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["bash", str(_RUNNER), "-j", "1", str(case)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
        env={
            **os.environ,
            "HERMES_PYTHON": sys.executable,
            "HERMES_TEST_FILE_RETRIES": "0",
            KNOB: "42",
        },
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("load", "cores", "override", "expected"),
    [
        ((12.0, 9.0, 12.0), 12, None, 90.0),  # 1 load/core -> 1x
        ((0.0, 9.0, 0.0), 12, None, 90.0),  # quiet box -> never below 1x
        ((55.23, 9.0, 28.79), 12, None, 315.075),  # load 55/29 on 12 cores -> 3.5x
        ((144.0, 9.0, 144.0), 12, None, 540.0),  # at the cap
        ((200.0, 9.0, 200.0), 12, None, 540.0),  # clamped at 6x
        ((8.0, 9.0, 8.0), 4, None, 180.0),  # core count is the denominator
        ((2.0, 9.0, 2.0), None, None, 180.0),  # cpu_count() None -> 1 core
        ((55.23, 9.0, 28.79), 12, "123", 123.0),  # the pin wins over the scaled value
        ((0.0, 9.0, 0.0), 12, "9999", 9999.0),  # the pin is not clamped
        ((55.23, 9.0, 28.79), 12, "abc", 315.075),  # a non-numeric pin falls back to the scaled value
        ((55.23, 9.0, 28.79), 12, "", 315.075),  # an empty pin falls back to the scaled value
    ],
)
def test_worker_exit_timeout_scales_with_load(monkeypatch, load, cores, override, expected):
    monkeypatch.delenv(KNOB, raising=False)
    if override is not None:
        monkeypatch.setenv(KNOB, override)
    monkeypatch.setattr(os, "getloadavg", lambda: load)
    monkeypatch.setattr(os, "cpu_count", lambda: cores)
    assert kanban_helpers.worker_exit_timeout() == pytest.approx(expected)


def test_worker_exit_timeout_keeps_the_quiet_cap_without_a_load_average(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)

    def _no_loadavg():
        raise OSError("no load average on this platform")

    monkeypatch.setattr(os, "getloadavg", _no_loadavg)
    assert kanban_helpers.worker_exit_timeout() == kanban_helpers.WORKER_EXIT_BASE_S


def test_wait_worker_exit_default_comes_from_the_resolver(monkeypatch):
    resolved: list[float] = []

    def _resolver() -> float:
        resolved.append(0.05)
        return 0.05

    monkeypatch.setattr(kanban_helpers, "worker_exit_timeout", _resolver)
    monkeypatch.setattr(kanban_helpers, "pid_alive", lambda _pid: True)

    class _Board:
        worker_log = staticmethod(lambda tid: "")

    with pytest.raises(AssertionError, match="timed out after 0s waiting for worker 424242 of t_1"):
        kanban_helpers.Board.wait_worker_exit(_Board(), "t_1", 424242)
    assert resolved == [0.05]

    resolved.clear()
    with pytest.raises(AssertionError, match="timed out after 0s waiting for worker 424242 of t_1"):
        kanban_helpers.Board.wait_worker_exit(_Board(), "t_1", 424242, timeout=0.05)
    assert resolved == []
