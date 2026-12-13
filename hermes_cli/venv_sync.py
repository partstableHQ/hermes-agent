"""Pre-venv entry point for PM's dependency transaction.

Stdlib-only at import: launch (``hermes_bootstrap``) imports it before dependencies exist.
All checkout roots use PM's selected generation and facts; sealed payloads
remain build-owned. ``--check`` is passive and never provisions tools.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    _root_str = str(_project_root())
    if _root_str not in sys.path:
        sys.path.insert(0, _root_str)

from hermes_cli.steward import UPDATE_MECHANISMS


#: Systemd service unit patterns for standalone kanban dispatcher daemons
#: (e.g. ``plugins/kanban/systemd/hermes-kanban-dispatcher.service``).
#: When dispatch runs embedded inside a gateway, that gateway unit is already
#: covered by ``hermes-gateway*.service`` below.
DISPATCHER_UNIT_PATTERNS: tuple[str, ...] = (
    "hermes-kanban-dispatcher.service",
    "hermes-kanban-dispatcher-*.service",
)

#: Systemd service unit patterns restarted after a core update / venv resync
#: (all active profile gateways plus any standalone kanban dispatcher daemon).
#: Callers can also pass ``unit_patterns`` directly to
#: ``discover_gateway_units()`` / ``restart_gateway_services()`` /
#: ``finish_update()``.
GATEWAY_UNIT_PATTERNS: tuple[str, ...] = (
    "hermes-gateway.service",
    "hermes-gateway-*.service",
    *DISPATCHER_UNIT_PATTERNS,
)

#: Truthy value forces receipt-only mode (emits ``gateways need restart: <list>``
#: instead of restarting systemd units automatically).
NO_RESTART_ENV = "HERMES_VENV_SYNC_NO_RESTART"

_UNSET = object()
_ACTIVE_UNIT_STATES = frozenset({"active", "activating", "reloading"})
_EXEC_PATH_RE = re.compile(r"\bpath=([^;\s}]+)")
_SAFE_UNIT_CHARS_RE = re.compile(r"[^A-Za-z0-9_.@-]+")


def _is_sealed(project_root: Path) -> bool:
    """A sealed tree ships its interpreter; only checkouts own a venv.

    The stamp file is the authority (shared with hermes_cli.steward).
    A tree with BOTH a stamp and .git is a dev tree — treat as checkout.

    A stamp without a valid ``updateMechanism`` is a build-lane bug and
    must not be silently read as "not sealed" (that is exactly the
    misclassification that made sealed trees look updatable) — same
    guard as hermes_cli.version_info._stamp_version_info.
    """
    if (project_root / ".git").exists():
        return False
    from hermes_cli.steward import read_install_stamp
    from pm.paths import install_stamp_path
    stamp_path = install_stamp_path(project_root)
    data = read_install_stamp(project_root)
    if not data:
        return False
    if data.get("updateMechanism") not in UPDATE_MECHANISMS:
        raise RuntimeError(
            f"install-stamp.json at {stamp_path.parent} is missing a valid "
            f"'updateMechanism' (one of {', '.join(UPDATE_MECHANISMS)}). The "
            "build lane that wrote this stamp must pass --update-mechanism to "
            "scripts/write_install_stamp.py."
        )
    return True


def check_runtime(project_root: Path) -> str | None:
    """One passive startup verdict; callers only choose stderr or logging."""
    import pm
    from hermes_cli.steward import read_install_stamp, sealed_steward

    if (Path(project_root) / ".git").exists() and read_install_stamp(project_root).get("updateMechanism") != "self":
        return None  # A developer's checkout does not owe managed products.

    problems = pm.activate()
    if not problems:
        return None
    steward = sealed_steward(Path(project_root))
    remedy = (f"this {steward}-managed install must rebuild the artifact to fix"
              if steward else "run `hermes pm install`")
    return f"install out of sync ({'; '.join(problems)}) — {remedy}"


def publish_launchers(project_root: Path, *, create: bool = True) -> None:
    """Refresh durable commands; bootstrap repairs only existing PATH exposure."""
    import logging

    from hermes_cli._launchers import ENTRY_POINTS, ensure_install_launchers, expose_cli, resolve_store_python
    from hermes_cli.steward import read_install_stamp

    root = Path(project_root)
    log = logging.getLogger(__name__)
    if _is_sealed(root):
        log.info("launchers: sealed tree at %s keeps its own", root)
        return  # Sealed and external/Nix interpreters retain their own launchers.
    if read_install_stamp(root).get("updateMechanism") == "external":
        log.info("launchers: external runtime at %s keeps its own", root)
        return
    if resolve_store_python(root) is None:
        # A PM tree promises its launchers (tests/install/e2e-assets/
        # source-driver.sh refuses to let --version paper over the gap), so
        # this skip is a half-finished update, never a quiet no-op.
        log.warning("launchers: no managed interpreter under %s; %s not published",
                    root, root / ".hermes" / "bin")
        return
    written = ensure_install_launchers(root, root / ".hermes" / "bin")
    if len(written) != len(ENTRY_POINTS):
        from pm.package import InstallError

        raise InstallError("launchers", "source launcher publication failed", "retry the source update")
    result = expose_cli(root, create=create)
    if not result["ok"]:
        import logging

        logging.getLogger(__name__).warning("CLI exposure failed: %s", result["error"])


def sync(project_root: Path | None = None, *, check: bool = False) -> dict:
    """Report or sync dependencies. A malformed install stamp is a build error."""
    from hermes_cli.update_stage import publish_stage

    root = Path(project_root) if project_root is not None else _project_root()
    if _is_sealed(root):
        return {"state": "sealed", "ok": True}
    if not (root / "pyproject.toml").is_file():
        return {"state": "failed", "ok": False, "detail": f"no pyproject.toml under {root}"}
    try:
        import pm

        if pm.venv_is_current(project_root=root):
            if not check:
                publish_launchers(root)
            return {"state": "current", "ok": True}
        if check:
            return {"state": "would-sync", "ok": True}
        publish_stage("Updating Python dependencies")
        refuse_foreign_owned_venv(root)
        from pm.extras import first_generation_selection

        pm.sync_venv(first_generation_selection(root), explicit=True, project_root=root,
                     evict_incompatible_plugins=True)
        collect_superseded_generations(root)
        publish_launchers(root)
        return {"state": "synced", "ok": True}
    except Exception as exc:
        return {"state": "failed", "ok": False, "detail": str(exc)}


def collect_superseded_generations(project_root: Path) -> None:
    """Collect what a publish just superseded, as the Docker boot already does.

    Without this only a manual `hermes pm gc` reclaimed old environments. Safe
    right after a sync: the collectors skip leased, selected and day-young
    generations and yield to any in-flight install instead of waiting.
    """
    import logging

    from hermes_cli.runtime_state import collect_generations
    from pm.environments import install_state_dir
    from pm.runtime import collect_runtime_generations

    try:
        removed = collect_generations(project_root) + collect_runtime_generations(
            install_state_dir(project_root) / "pm-runtime")
    except (OSError, ValueError) as exc:
        # Reclaiming space must never turn a committed update into a failure.
        logging.getLogger(__name__).warning("dependency generation cleanup skipped: %s", exc)
        return
    if removed:
        logging.getLogger(__name__).info("collected %d unused dependency generations", len(removed))


#: Answered from the tree alone; a metadata query must never wait on (or fail with)
#: a network-bound source-update completion.
_METADATA_FLAGS = frozenset({"-h", "--help", "-V", "--version"})


def _is_read_only_gateway_status(command: list[str]) -> bool:
    """Whether *command* is the recovery diagnostic that must not run an update tail."""
    return command[:2] == ["gateway", "status"]


def completion_pending_path(project_root: Path) -> Path:
    """Marker for a source update whose dependency sync committed but whose tail
    (launchers, products, maintenance) has not finished.

    Lives beside PM's facts, not in the checkout: it is per-install state, and a
    root-level file would trip the ZIP updater's dirty-tree check.
    """
    from pm.environments import install_state_dir

    return install_state_dir(project_root) / "source-completion-pending"


def arm_completion(project_root: Path) -> Path:
    """Persist the tail obligation before selecting a new dependency generation."""
    pending = completion_pending_path(project_root)
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text("source update tail not finished\n", encoding="utf-8")
    return pending


#: Relaunch-driven completion retries are bounded (#122206): a tail that keeps
#: failing re-runs on every launch ("every launch burns ~4 minutes"), so after
#: this many consecutive failures the tail waits out a backoff window before
#: trying again, and past the cap it stops self-starting entirely and leaves
#: the marker for an explicit ``hermes update`` instead. The counter is the
#: tail's own attempt record beside the pending marker: same lifetime, same
#: install scope, cleared by the same success path.
COMPLETION_RETRY_BACKOFF_ATTEMPTS = 2
COMPLETION_RETRY_BACKOFF_SECONDS = 15 * 60
COMPLETION_RETRY_MAX_ATTEMPTS = 6


def _completion_attempts_path(project_root: Path) -> Path:
    return completion_pending_path(project_root).with_name("source-completion-attempts")


#: What a launch-time dependency sync consumes. A failed sync is recorded against
#: these inputs (#139952): relaunching over the same inputs repeats the same doomed
#: repair and backs off, while a corrected source update is a fresh repair.
_SYNC_INPUTS = ("pyproject.toml", "setup.py", "uv.lock", "pm/lock.json")


def _sync_inputs_digest(root: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name in _SYNC_INPUTS:
        try:
            digest.update((root / name).read_bytes())
        except OSError:
            digest.update(b"-")
        digest.update(b"\0")
    return digest.hexdigest()


def _read_completion_attempts(record: Path) -> tuple[int, str | None]:
    """``(attempts, inputs digest or None)``; raises OSError/ValueError when unreadable."""
    lines = record.read_text(encoding="utf-8-sig").split()
    return int(lines[0]) if lines else 0, lines[1] if len(lines) > 1 else None


def _record_completion_attempt(root: Path, *, failed: bool, inputs: str | None = None) -> None:
    """Track consecutive completion-tail failures beside the pending marker.

    The pending marker itself is armed *before* the tail runs (a crash between
    the dependency commit and the tail must leave the obligation), so the
    marker alone cannot distinguish "never tried" from "tried and failed N
    times". The attempts record can: success clears both, failure bumps it.
    *inputs* (a failed dependency sync's input digest) restarts the count when
    the failures before it were for other inputs. A tail attempt (no *inputs*)
    is charged against the tree it runs on, so failed syncs of other inputs --
    which ``completion_retry_state`` already ignores -- never carry into it.
    """
    record = _completion_attempts_path(root)
    if not failed:
        record.unlink(missing_ok=True)
        return
    try:
        attempts, recorded = _read_completion_attempts(record)
    except (OSError, ValueError):
        attempts, recorded = 0, None
    if recorded is not None and recorded != (inputs or _sync_inputs_digest(root)):
        attempts = 0
    try:
        record.write_text(f"{attempts + 1}\n" + (f"{inputs}\n" if inputs else ""), encoding="utf-8")
    except OSError:
        pass  # a read-only install state degrades to unbounded retries, never blocks boot


def _charge_completion_attempt(root: Path) -> tuple[bytes, int, int] | None:
    """Charge the tail attempt BEFORE its child starts (#127284); returns the record it replaced.

    A tail that dies with the launch that started it -- the Desktop stopping its backend at a
    deadline, the kill-on-close job taking the child down with it, a power loss -- never returns
    to be counted, so a charge taken only on a non-zero exit left every later launch at attempt
    0 and the backoff and cap above never engaged. Only success (``clear_completion``) or the
    user's own interrupt (``_refund_completion_attempt``) takes the charge back; re-arming the
    pending marker on the stale-dependency path writes the marker alone and never touches it.
    """
    record = _completion_attempts_path(root)
    try:
        before = record.stat()
        # Bytes, not text: a damaged record must not stop the owed tail from starting.
        previous = (record.read_bytes(), before.st_atime_ns, before.st_mtime_ns)
    except OSError:
        previous = None
    _record_completion_attempt(root, failed=True)
    return previous


def _refund_completion_attempt(root: Path, previous: tuple[bytes, int, int] | None) -> None:
    """A tail the user interrupted (Ctrl+C) did not fail: restore the record its charge replaced,
    age included, so the failures before it keep their backoff window."""
    record = _completion_attempts_path(root)
    try:
        if previous is None:
            record.unlink(missing_ok=True)
            return
        data, atime_ns, mtime_ns = previous
        record.write_bytes(data)
        os.utime(record, ns=(atime_ns, mtime_ns))
    except OSError:
        pass  # bookkeeping never blocks a launch; the charge stands


def record_failed_sync(project_root: Path) -> None:
    """A dependency sync of the tree's current inputs failed: count it against those inputs."""
    root = Path(project_root)
    _record_completion_attempt(root, failed=True, inputs=_sync_inputs_digest(root))


def dependency_sync_failed(project_root: Path) -> bool:
    """A sync of the tree's current dependency inputs is on record as failed (the attempts record
    carries their digest until a completion clears or a tail charge replaces it)."""
    root = Path(project_root)
    try:
        attempts, inputs = _read_completion_attempts(_completion_attempts_path(root))
    except (OSError, ValueError):
        return False
    return attempts > 0 and inputs == _sync_inputs_digest(root)


def completion_retry_state(project_root: Path, *, now=None) -> tuple[bool, int, int]:
    """``(may_retry_now, attempts, backoff_seconds)`` for the owed tail.

    Never raises; an unreadable record answers ``(True, 0, 0)`` — the
    historical unbounded behavior — because a bookkeeping failure must not
    stop a launch from finishing its own update.
    """
    import time as _time

    record = _completion_attempts_path(project_root)
    try:
        attempts, inputs = _read_completion_attempts(record)
    except (OSError, ValueError):
        return True, 0, 0
    if attempts <= 0 or (inputs is not None and inputs != _sync_inputs_digest(project_root)):
        # Failed syncs of other inputs say nothing about this tree's repair.
        return True, 0, 0
    if attempts >= COMPLETION_RETRY_MAX_ATTEMPTS:
        return False, attempts, 0
    if attempts < COMPLETION_RETRY_BACKOFF_ATTEMPTS:
        # A single failure is the historical case (a flaky tail that a plain
        # relaunch fixes): retry immediately, exactly as before (#122206's
        # "the next launch owes the tail only" contract).
        return True, attempts, 0
    try:
        mtime = record.stat().st_mtime
    except OSError:
        return True, attempts, 0
    reference = (now or _time.time)()
    age = max(0.0, reference - mtime)
    if age >= COMPLETION_RETRY_BACKOFF_SECONDS:
        return True, attempts, COMPLETION_RETRY_BACKOFF_SECONDS
    return False, attempts, int(COMPLETION_RETRY_BACKOFF_SECONDS - age)


def clear_completion(root: Path) -> None:
    completion_pending_path(root).unlink(missing_ok=True)
    _completion_attempts_path(root).unlink(missing_ok=True)


def refuse_foreign_owned_venv(project_root: Path) -> None:
    """Refuse cross-user mutation before PM changes the selected environment (#83529)."""
    if not hasattr(os, "geteuid"):
        return
    uid = os.geteuid()  # windows-footgun: ok — guarded POSIX ownership check
    root = Path(project_root)
    # A root-run update on a user's checkout is not safe even if a fresh
    # generation would be allocated: it publishes root-owned state for them.
    from pm.environments import selected_venv
    candidates = [root, root / "venv", root / ".venv", root / ".hermes", selected_venv(root)]
    for venv in (root / "venv", root / ".venv", candidates[-1]):
        for directory in (venv / ("Scripts" if os.name == "nt" else "bin"),
                          *venv.glob("lib/python*/site-packages")):
            if directory.is_dir():
                candidates.append(directory)
                for entry in list(directory.iterdir())[:2000]:
                    candidates.append(entry)
                    if entry.name.endswith(".dist-info") and entry.is_dir():
                        candidates.extend(list(entry.iterdir())[:100])
    for path in candidates:
        try:
            owner = path.lstat().st_uid
        except FileNotFoundError:
            continue
        if owner != uid:
            raise RuntimeError(
                f"refusing to update {root}: {path} is owned by uid {owner}, "
                f"not the current uid {uid}; repair ownership before retrying"
            )


#: The completion tails import the CLI (so prepare_launch) while the pending marker is armed.
#: The lock-ancestry check covers that only under a live claim; an unwritable, expired or
#: absent one (an installer run) would start a tail inside the tail, recursively.
_TAIL_SCRIPTS = frozenset({"source_completion.py", "update_completion.py"})


def _is_tail_script(root: Path, argv0: str) -> bool:
    """Exact own-script identity; argv is not inherited by the processes a tail spawns."""
    script = Path(argv0)
    return script.name in _TAIL_SCRIPTS and script.resolve().parent == root / "hermes_cli"


def _supervised_child() -> bool:
    """A launcher-marked child: booted by a manager, not a user's shell.

    Launcher markers only — not INVOCATION_ID, which systemd exports to every
    descendant: an ordinary hermes command inside a CI runner still owes its repair.
    Parsed as a truthy flag, so an explicit ``0``/``false`` does not suppress the tail.
    """
    return any(
        os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")
        for name in ("HERMES_SUPERVISED_CHILD", "HERMES_S6_SUPERVISED_CHILD")
    )


def _tree_matches_completed_stamp(root: Path) -> bool:
    """True when the checkout is the exact clean tree the last install/update completed.

    Every finished tail records its tree in install-stamp.json (write_source_stamp);
    when that commit is a clean HEAD, the products in the tree were built for it, so a
    stale venv only needs re-provisioning and a marker armed BEFORE that stamp is a
    leftover from a previous home/install, never a rebuild of the same SHA (fresh
    Windows installs and pristine HERMES_HOMEs hit exactly this: #123314). A marker
    armed after the stamp is newer debt (a same-commit ``hermes update`` that failed
    or was killed) and is still owed. Boot-time adoption also stamps HEAD but builds
    nothing, so its stamp (``adoptedAt``) is not evidence; neither is a dirty tree.
    """
    from hermes_cli.steward import read_install_stamp
    from hermes_cli.version_info import _git_version_info

    stamp = read_install_stamp(root)
    commit = stamp.get("commit")
    if not isinstance(commit, str) or not commit or "adoptedAt" in stamp or stamp.get("dirty") is not False:
        return False
    pending = completion_pending_path(root)
    if pending.is_file() and pending.stat().st_mtime >= (root / "install-stamp.json").stat().st_mtime:
        return False
    info = _git_version_info(root, include_untracked=True)
    return info.commit == commit and not info.dirty


# `hermes update` flags that report and exit without changing anything (subcommands/update.py).
_REPORT_ONLY_UPDATE_FLAGS = frozenset({"--check", "--plan", "--list-venv-holders"})


def _may_retry_completion(root: Path, command: list[str], *, current: bool) -> bool:
    """Whether this launch runs the owed repair now; a suppressed one says why when it matters."""
    import sys

    if not current and command[:1] == ["update"] and not _REPORT_ONLY_UPDATE_FLAGS & set(command):
        # `hermes update` is the remedy every backed-off launch names: it always tries the repair.
        # Its report-only forms change nothing, so they stay inside the backoff like any launch.
        return True
    may_retry, attempts, backoff = completion_retry_state(root)
    if not may_retry and attempts >= COMPLETION_RETRY_MAX_ATTEMPTS:
        # The tail has failed often enough that every relaunch re-running it
        # does more harm than good (#122206: "every launch burns ~4 minutes").
        # Leave the marker for an explicit `hermes update`; say so once.
        print(
            f"hermes: a source update could not be finished automatically "
            f"({attempts} attempts); run `hermes update` from a shell to finish it",
            file=sys.stderr, flush=True,
        )
    elif not may_retry and not current:
        # Inside the backoff window a finished-dependencies tail waits silently (the record's age
        # tracks the wait); stale dependencies are worth one line in front of the user.
        print(
            f"hermes: running with the previous dependencies after {attempts} failed syncs; "
            f"next automatic retry in {max(1, backoff // 60)} min, or run `hermes update` to finish it",
            file=sys.stderr, flush=True,
        )
    return may_retry


def _relaunch_target(root: Path, python: Path, *, same: bool) -> Path | None:
    """*python*, unless this process is a relaunch into that same interpreter and is still stale.

    A relaunched child that is still stale would find the same install state in the next child
    too: exec'ing would loop forever (#122513), so it boots as it is. The marker can outlive the
    relaunch that set it (a restore re-execs ``sys.orig_argv``), so a marked child whose sync DID
    make the install current relaunches once more: that next child boots current, never here.
    """
    import sys

    import pm

    if same and getattr(sys, "_hermes_relaunched", False) and not pm.venv_is_current(project_root=root):
        print("hermes: relaunching did not leave this install current; running with the "
              "dependencies it has — run `hermes update` to finish it", file=sys.stderr, flush=True)
        return None
    return python


def prepare_launch(project_root: Path, argv: list[str]) -> Path | None:
    """Finish a self-managed source update before importing app dependencies.

    PM's successful input stamp signals a finished dependency sync; the
    ``source-completion-pending`` marker signals the tail still owed after it,
    so a tail that failed is retried on the next launch WITHOUT rebuilding
    dependencies that are already current. Old updaters need not write a
    marker (and cannot accidentally clear this obligation).
    A supervised child leaves that tail to ``hermes update`` when its dependencies
    are current: its manager restarts it on every start, so a sticky marker would
    re-run the tail (and its environment builds) on each boot until the disk fills.
    Return the store interpreter when this process must restart cleanly.
    """
    import os
    import sys

    root = Path(project_root).resolve()
    # sys.argv[0] is this process's script identity; *argv* carries only the command.
    if _is_tail_script(root, sys.argv[0]):
        return None

    from hermes_cli._parser import command_argv
    from hermes_cli.steward import read_install_stamp

    command = command_argv(argv)
    if (command[:1] == ["pm"]
            or _METADATA_FLAGS & set(argv)
            # This is the recovery path shown by the Desktop when a pending update has
            # fenced the gateway. Completing that same tail first can take minutes and
            # leaves the user without the fence diagnosis or a usable restart remedy.
            or _is_read_only_gateway_status(command)
            or os.environ.get("HERMES_DISABLE_LAZY_INSTALLS", "").lower() in ("1", "true", "yes")
            or not (root / ".git").exists()
            or not (root / "pyproject.toml").is_file()):
        return None
    from pm.environments import named_install_state_dir

    if named_install_state_dir() is not None:
        return None  # It keeps the interpreter its launcher chose; the install's update is not its to finish.
    stamp = read_install_stamp(root)
    if not stamp:
        from hermes_cli.post_update import step_adopt_blessed_checkout

        step_adopt_blessed_checkout(root)
        stamp = read_install_stamp(root)
    if stamp.get("updateMechanism") != "self":
        return None  # Developer checkouts and packaged runtimes retain their owner.

    import pm
    from hermes_cli._launchers import resolve_store_python
    from hermes_cli.update_lock import UpdateLock, read_live_update

    current = pm.venv_is_current(project_root=root)
    from pm.environments import owning_home_root

    owner = owning_home_root(root)
    if owner is not None:
        return _prepare_borrowed_launch(root, owner, current=current)
    pending = completion_pending_path(root)
    owed_to_cli = current and pending.is_file() and _supervised_child()
    if not _may_retry_completion(root, command, current=current):
        if not current:
            # No repair ran, so this install is exactly as stale as it was: a relaunch would land
            # back here with the same answer and exec again, forever. Boot on the previous
            # dependency generation, as a launch whose sync failed does.
            return None
    elif not owed_to_cli and (not current or pending.is_file()):
        # The marker alone first (a process the live update spawned runs under its claim and
        # inherits no checkout lock); install_root still names the checkout whose held lock
        # keeps a dead update's marker (R6: refused as held, never reclaimed).
        lock = UpdateLock(install_root=root, checkout_first=False)
        if not lock.acquire():
            raise RuntimeError("an update is still running; wait for it to exit, then relaunch Hermes")
        try:
            # Under the launching update's own claim (its pid is our ancestor) a process it
            # spawned owes no tail: that obligation is the updater's.
            if not lock.acquired and read_live_update(install_root=root) is not None:
                if current:
                    return None
                if dependency_sync_failed(root):
                    # A sync of these inputs is on record as failed: a gateway the update resumes
                    # now would repeat it before serving, inside the resume's readiness window (#145470).
                    raise RuntimeError("a dependency sync for these inputs already failed")
                # A process the update spawns before its dependencies are current (a restarted
                # gateway) would boot on a tree built for another interpreter. Sync — never the
                # tail, which is the updater's — then relaunch below into a current install.
                _sync_source_dependencies(root, arm=False)
                if not pm.venv_is_current(project_root=root):
                    # Relaunching would land back here and sync again, forever.
                    raise RuntimeError("dependency sync left this install out of date")
            else:
                # The tail mutates the checkout: ACQUIRE its lock (R2), never sample it. A free
                # marker over a held checkout lock is a killed update whose tree (its completion
                # child) still runs.
                if not lock.acquire_checkout(root):
                    raise RuntimeError("an update is still running; wait for it to exit, then relaunch Hermes")
                _finish_source_update(root, current=current, pending=pending)
        finally:
            lock.release()
    python = resolve_store_python(root)
    if python is None:
        raise RuntimeError("source update has no managed Python; run `hermes pm install`")
    # Lexical identity, never resolve(): PM spells the store path through
    # HERMES_HOME (which may carry '..') while sys.executable arrives
    # normalized, so a raw compare re-execs every child forever (#122513). A
    # venv interpreter symlinked to the same binary is still a different
    # interpreter (its own sys.prefix) and must re-exec once.
    same = os.path.normcase(os.path.abspath(python)) == os.path.normcase(os.path.abspath(sys.executable))
    if not current or not same:
        publish_launchers(root)
        return _relaunch_target(root, python, same=same)
    if owed_to_cli:
        # Left owed, not dropped: say so (once, in the process that boots) where an
        # operator of the unit will read it.
        print("hermes: a source update is unfinished; run `hermes update` from a shell to finish it",
              file=sys.stderr, flush=True)
    return None


def _prepare_borrowed_launch(root: Path, owner: Path, *, current: bool) -> Path | None:
    """Launch a checkout that another data root owns (#123238).

    Dependency state is per data root, so a borrowing root -- a test's temporary
    ``HERMES_HOME``, a per-task home -- still gets an environment of its own, synced exactly
    as a process spawned under a live update syncs. The rest is the checkout's, and so the
    owner's: launchers, product builds, post-update maintenance, the install stamp and the
    owner's own update markers. None of it is armed, run or published from here, so a
    borrowing launch cannot rebind the shared launchers, rebuild products another root is
    serving, or race the owner's tail under a lock that lives in a different home.
    """
    import os
    import sys
    import pm
    from hermes_cli._launchers import resolve_store_python
    from hermes_cli.update_lock import UpdateLock

    if not current:
        lock = UpdateLock(install_root=root, checkout_first=False)  # R6, as in prepare_launch
        if not lock.acquire():
            raise RuntimeError("an update is still running; wait for it to exit, then relaunch Hermes")
        try:
            _sync_source_dependencies(root, arm=False, borrowed_from=owner)
        finally:
            lock.release()
        if not pm.venv_is_current(project_root=root):
            # Relaunching would land back here and sync again, forever.
            raise RuntimeError("dependency sync left this install out of date")
    python = resolve_store_python(root)
    if python is None:
        raise RuntimeError("source update has no managed Python; run `hermes pm install`")
    same = os.path.normcase(os.path.abspath(python)) == os.path.normcase(os.path.abspath(sys.executable))
    return python if not current or not same else None


def _finish_source_update(root: Path, *, current: bool, pending: Path) -> None:
    """Sync dependencies when they are stale, then run the tail the marker still owes."""
    import sys
    from hermes_cli._early_recovery import _marker_owner_is_live
    from pm.environments import activation_environment

    if not current:
        # Existing markers guard liveness, never create the completion obligation.
        # Current post-sync verification children can boot under a live updater.
        legacy_markers = (root / ".update-incomplete", root / ".lazy-refresh-incomplete")
        if any(_marker_owner_is_live(marker) for marker in legacy_markers):
            raise RuntimeError("an update is still running; wait for it to exit, then relaunch Hermes")
        print("hermes: completing source-update dependencies...", file=sys.stderr, flush=True)
        completed = _tree_matches_completed_stamp(root)
        # ponytail: commit-only match; a product dir deleted by hand is rebuilt on demand
        # by its own entry point (the TUI/web freshness gates), not here.
        try:
            _sync_source_dependencies(root, arm=not completed)
        except Exception:
            # The pending marker is armed before this sync. A sync failure is
            # therefore an automatic completion failure too: without recording
            # it, every Desktop relaunch bypasses the retry backoff and starts
            # the same expensive repair again.
            if not completed:
                record_failed_sync(root)
            raise
        if completed:
            clear_completion(root)
            _post_finish_gateway_restart(root)
            return
    elif _tree_matches_completed_stamp(root):
        # The stamp names HEAD, so the last install/update already built this tree:
        # a pending marker is a leftover from a previous home/install, not an
        # interrupted update, and owing nothing is quieter than announcing one.
        clear_completion(root)
        return
    else:
        print("hermes: finishing an interrupted source update...", file=sys.stderr, flush=True)
    # Sync commits the dependency generation, but a source update also owes
    # the product builds and the post-build maintenance -- the tail every
    # install and finished update shares (hermes_cli/source_completion.py).
    # Those builds need PM's selected interpreter with its dependencies
    # activated, so hand that file THIS interpreter and let it re-exec
    # itself, exactly as the installers do.
    desktop_app = root / "apps/desktop"
    desktop = ((desktop_app / "dist/index.html").is_file()
               or any((desktop_app / "release").glob("*")))
    # The tail's progress lines go to stderr: this is an automatic repair in
    # front of whatever command the user ran, and that command may be
    # emitting machine-readable stdout (a JSON probe, a piped query).
    from hermes_cli.update_custody import CustodyRefused, run

    # The completion child stays in this launch's checkout custody (POSIX: it inherits the lock
    # fd; Windows: created suspended and bound to the lock owner's kill-on-close job), so a
    # contender never sees the checkout free while it builds. A child the job refuses never runs:
    # the tail stays owed.
    charged_over = _charge_completion_attempt(root)
    try:
        code = run(
            [sys.executable, "-I", "-B", "-u",
             str(root / "hermes_cli/source_completion.py"),
             "--source", str(root), "--finish-update",
             *(("--desktop",) if desktop else ())],
            inherit_lock=True, cwd=root, env=activation_environment(root), stdout=sys.__stderr__,
        ).returncode
    except CustodyRefused as exc:
        print(f"hermes: {exc.reason}", file=sys.stderr, flush=True)
        code = 1
    except KeyboardInterrupt:
        _refund_completion_attempt(root, charged_over)
        raise
    except OSError:
        # A child that could not be spawned did not spend a completion attempt.
        _refund_completion_attempt(root, charged_over)
        raise
    if code != 0:
        # Already charged; the backoff window runs from this failure, not from the start.
        with suppress(OSError):
            os.utime(_completion_attempts_path(root))
        raise RuntimeError(
            "source update completion failed; run `hermes update` to finish it"
        )
    clear_completion(root)
    _post_finish_gateway_restart(root)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _emit(message: str, stream=None) -> None:
    target = sys.stdout if stream is None else stream
    print(message, file=target, flush=True)


def install_tree_mtime(project_root: Path) -> float:
    """Latest mtime (UTC epoch seconds) across core code/update markers and selected PM venv."""
    root = Path(project_root).resolve()
    candidates: list[Path] = [
        root / ".git" / "HEAD",
        root / ".git" / "logs" / "HEAD",
        root / "pyproject.toml",
        root / "uv.lock",
        root / "install-stamp.json",
        root / ".hermes" / "bin" / "hermes",
    ]
    with suppress(Exception):
        from pm.environments import install_state_dir, selected_venv

        state_dir = install_state_dir(root)
        venv_dir = selected_venv(root)
        candidates.extend([state_dir / "facts.json", venv_dir, venv_dir / "pyvenv.cfg"])
    latest = 0.0
    for candidate in candidates:
        try:
            mtime = candidate.stat().st_mtime
        except OSError:
            continue
        latest = max(latest, mtime)
    if latest == 0.0:
        with suppress(OSError):
            latest = root.stat().st_mtime
    return latest


def _own_systemd_unit() -> str | None:
    """Service unit whose cgroup contains this process (Linux only), else None."""
    if os.name != "posix" or not sys.platform.startswith("linux"):
        return None
    try:
        text = Path("/proc/self/cgroup").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        units = [
            seg
            for seg in parts[2].split("/")
            if seg.endswith(".service") and not seg.startswith("user@")
        ]
        if units:
            return units[-1]
    return None


def _parse_active_enter_epoch(value: str) -> float | None:
    """Parse systemd's ActiveEnterTimestamp into UTC epoch seconds."""
    text = (value or "").strip()
    if not text or text.lower() in ("n/a", "0"):
        return None
    if text.startswith("@"):
        try:
            epoch = float(text[1:])
            return epoch if epoch > 0 else None
        except ValueError:
            return None
    for candidate in (text, text.replace(" UTC", "+00:00")):
        with suppress(ValueError):
            dt = datetime.fromisoformat(candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.timestamp()
    for fmt in (
        "%a %Y-%m-%d %H:%M:%S UTC",
        "%Y-%m-%d %H:%M:%S UTC",
        "%a %Y-%m-%d %H:%M:%S %Z",
        "%Y-%m-%d %H:%M:%S %Z",
    ):
        with suppress(ValueError):
            dt = datetime.strptime(text, fmt)
            if text.endswith(" UTC"):
                dt = dt.replace(tzinfo=UTC)
            return dt.timestamp()
    return None


def _parse_systemctl_show(stdout: str) -> dict[str, str]:
    props: dict[str, str] = {}
    for line in (stdout or "").splitlines():
        key, sep, val = line.partition("=")
        if sep:
            props[key.strip()] = val.strip()
    return props


def _wrapper_references_root(raw_path: str, root_str: str) -> bool:
    """True when *raw_path* is a small shebang wrapper script pointing into *root_str*."""
    try:
        candidate = Path(raw_path)
        st = candidate.stat()
        if not candidate.is_file() or st.st_size <= 0 or st.st_size > 16384:
            return False
        head = candidate.read_bytes()
    except OSError:
        return False
    if not head.startswith(b"#!"):
        return False
    return root_str in head.decode("utf-8", errors="replace")


def _proc_cmdline_references_root(main_pid: int, root_str: str) -> bool:
    """Linux read-only fallback: check ``/proc/<MainPID>/cmdline`` for *root_str*.

    Covers units like ``plugins/kanban/systemd/hermes-kanban-dispatcher.service``
    whose ``ExecStart`` uses ``/usr/bin/env hermes ...`` so the checkout path
    appears in the running interpreter's cmdline rather than in ``ExecStart``.
    """
    if main_pid <= 0 or os.name != "posix" or not sys.platform.startswith("linux"):
        return False
    try:
        raw = Path(f"/proc/{main_pid}/cmdline").read_bytes()
    except OSError:
        return False
    text = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace")
    return root_str in text


def _unit_matches_project_root(
    props: dict[str, str],
    root: Path,
    *,
    allow_proc_fallback: bool = False,
) -> bool:
    """True when a systemd unit's ExecStart/WorkingDirectory/live cmdline runs from *root*."""
    root_resolved = Path(root).resolve()
    root_str = str(root_resolved)
    exec_start = props.get("ExecStart", "")
    if root_str in exec_start:
        return True
    for match in _EXEC_PATH_RE.finditer(exec_start):
        raw_path = match.group(1).strip().strip('"').strip("'")
        if not raw_path:
            continue
        norm = os.path.normpath(raw_path)
        if norm == root_str or norm.startswith(root_str + os.sep):
            return True
        try:
            resolved = Path(raw_path).resolve()
            if resolved == root_resolved or resolved.is_relative_to(root_resolved):
                return True
        except (OSError, ValueError):
            continue
        if _wrapper_references_root(raw_path, root_str):
            return True
    workdir = props.get("WorkingDirectory", "")
    if workdir:
        norm_wd = os.path.normpath(workdir)
        if norm_wd == root_str or norm_wd.startswith(root_str + os.sep):
            return True
    if allow_proc_fallback:
        try:
            main_pid = int(props.get("MainPID") or 0)
        except ValueError:
            main_pid = 0
        if main_pid > 0 and _proc_cmdline_references_root(main_pid, root_str):
            return True
    return False


def _systemd_unit_from_cgroup_text(text: str) -> tuple[str, str] | None:
    """Parse ``(scope, unit.service)`` from a Linux ``/proc/<pid>/cgroup`` body."""
    for line in (text or "").splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        path = parts[2]
        segments = [seg for seg in path.split("/") if seg]
        scope = "user" if any(seg.startswith("user@") and seg.endswith(".service") for seg in segments) else "system"
        services = [
            seg
            for seg in segments
            if seg.endswith(".service") and not seg.startswith("user@")
        ]
        if services:
            return scope, services[-1]
    return None


def _resolve_dispatcher_lock_path(hermes_home: Path | None = None) -> Path:
    if hermes_home is not None:
        base = Path(hermes_home)
    else:
        env_home = os.environ.get("HERMES_HOME", "").strip()
        if env_home:
            base = Path(env_home)
        else:
            try:
                from hermes_constants import get_default_hermes_root

                base = Path(get_default_hermes_root())
            except Exception:
                base = Path.home() / ".hermes"
    # Match kanban_db.kanban_home(): when HERMES_HOME points at a profile
    # subdirectory (<root>/profiles/<name>), the box-wide singleton lock lives
    # at <root>/kanban/.dispatcher.lock.
    if base.parent.name == "profiles" and not (base / "kanban" / ".dispatcher.lock").exists():
        root_candidate = base.parent.parent / "kanban" / ".dispatcher.lock"
        if root_candidate.exists():
            return root_candidate
    return base / "kanban" / ".dispatcher.lock"


def discover_dispatcher_lock_owner(lock_path: Path | None = None) -> dict | None:
    """Read-only probe of ``/proc/locks`` for the live kanban ``.dispatcher.lock`` holder.

    Never acquires ``flock`` — taking the lock for even an instant could make a
    booting gateway lose the singleton dispatcher race permanently.
    """
    if os.name != "posix" or not sys.platform.startswith("linux"):
        return None
    target = Path(lock_path) if lock_path is not None else _resolve_dispatcher_lock_path()
    try:
        st = target.stat()
    except OSError:
        return None
    want_dev = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}"
    want_ino = str(st.st_ino)
    try:
        locks_text = Path("/proc/locks").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in locks_text.splitlines():
        fields = line.split()
        if len(fields) < 6 or fields[1] != "FLOCK":
            continue
        devino = fields[5]
        if devino.count(":") < 2:
            continue
        dev, _, ino = devino.rpartition(":")
        if dev != want_dev or ino != want_ino:
            continue
        try:
            pid = int(fields[4])
        except ValueError:
            continue
        try:
            cgroup = Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8", errors="replace")
        except OSError:
            cgroup = ""
        parsed = _systemd_unit_from_cgroup_text(cgroup)
        return {
            "lock_path": str(target),
            "pid": pid,
            "scope": parsed[0] if parsed else None,
            "unit": parsed[1] if parsed else None,
        }
    return None


def _run_systemd_cmd(run, argv: list[str], *, timeout: float = 15.0):
    runner = subprocess.run if run is None else run
    try:
        return runner(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _scope_systemctl_cmd(systemctl: str, scope: str) -> list[str]:
    return [systemctl, "--user"] if scope == "user" else [systemctl]


def _query_unit_properties(
    systemctl: str,
    scope: str,
    unit: str,
    *,
    run=None,
) -> dict[str, str]:
    cmd = _scope_systemctl_cmd(systemctl, scope) + [
        "show",
        unit,
        "--property=Id",
        "--property=ActiveState",
        "--property=SubState",
        "--property=MainPID",
        "--property=ActiveEnterTimestamp",
        "--property=ActiveEnterTimestampMonotonic",
        "--property=ExecStart",
        "--property=WorkingDirectory",
        "--timestamp=unix",
        "--no-pager",
    ]
    res = _run_systemd_cmd(run, cmd, timeout=10.0)
    if res is None or getattr(res, "returncode", 1) != 0:
        return {}
    return _parse_systemctl_show(getattr(res, "stdout", ""))


def discover_gateway_units(
    project_root: Path | None = None,
    *,
    scopes: tuple[str, ...] = ("system", "user"),
    unit_patterns: tuple[str, ...] = GATEWAY_UNIT_PATTERNS,
    match_project_root: bool = True,
    run=None,
    systemctl: str | None = None,
) -> list[dict]:
    """Enumerate active systemd gateway & dispatcher units matching *unit_patterns*."""
    root = Path(project_root).resolve() if project_root is not None else _project_root()
    systemctl_bin = (
        systemctl
        if systemctl is not None
        else (shutil.which("systemctl") if os.name == "posix" else None)
    )
    if not systemctl_bin:
        return []
    tree_mtime = install_tree_mtime(root)
    allow_proc = run is None
    lock_owner = discover_dispatcher_lock_owner() if allow_proc else None
    lock_key = (
        (lock_owner["scope"], lock_owner["unit"])
        if lock_owner and lock_owner.get("scope") and lock_owner.get("unit")
        else None
    )
    discovered: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def _append_unit(scope: str, unit: str, active: str, sub: str, props: dict[str, str]) -> None:
        key = (scope, unit)
        if key in seen:
            return
        if match_project_root and not _unit_matches_project_root(
            props, root, allow_proc_fallback=allow_proc
        ):
            return
        seen.add(key)
        enter_raw = props.get("ActiveEnterTimestamp", "")
        enter_epoch = _parse_active_enter_epoch(enter_raw)
        try:
            main_pid = int(props.get("MainPID") or 0)
        except ValueError:
            main_pid = 0
        try:
            enter_mono = int(props.get("ActiveEnterTimestampMonotonic") or 0)
        except ValueError:
            enter_mono = 0
        stale = enter_epoch is None or (tree_mtime > 0 and enter_epoch < int(tree_mtime))
        discovered.append(
            {
                "scope": scope,
                "unit": unit,
                "active_state": props.get("ActiveState", active),
                "sub_state": props.get("SubState", sub),
                "main_pid": main_pid,
                "active_enter_timestamp": enter_raw,
                "active_enter_epoch": enter_epoch,
                "active_enter_monotonic": enter_mono,
                "stale": stale,
                "is_dispatcher_owner": (key == lock_key),
            }
        )

    for scope in scopes:
        cmd = _scope_systemctl_cmd(systemctl_bin, scope) + [
            "list-units",
            "--type=service",
            "--all",
            "--no-legend",
            "--no-pager",
            *unit_patterns,
        ]
        res = _run_systemd_cmd(run, cmd, timeout=10.0)
        if res is None or getattr(res, "returncode", 1) != 0:
            continue
        for line in (getattr(res, "stdout", "") or "").splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            idx = 1 if parts[0] in ("*", "●", "×") else 0
            if len(parts) < idx + 4:
                continue
            unit, _load, active, sub = parts[idx : idx + 4]
            if not unit.endswith(".service"):
                continue
            if not any(fnmatch.fnmatchcase(unit, pat) for pat in unit_patterns):
                continue
            if active not in _ACTIVE_UNIT_STATES:
                continue
            if (scope, unit) in seen:
                continue
            props = _query_unit_properties(systemctl_bin, scope, unit, run=run)
            _append_unit(scope, unit, active, sub, props)

    # Also catch an active custom-named systemd unit holding .dispatcher.lock
    # when running with the default unit pattern set (match_project_root still
    # isolates unrelated checkouts).
    if (
        lock_key is not None
        and lock_key not in seen
        and lock_key[0] in scopes
        and unit_patterns == GATEWAY_UNIT_PATTERNS
    ):
        props = _query_unit_properties(systemctl_bin, lock_key[0], lock_key[1], run=run)
        active = props.get("ActiveState", "")
        if active in _ACTIVE_UNIT_STATES:
            _append_unit(lock_key[0], lock_key[1], active, props.get("SubState", ""), props)

    discovered.sort(key=lambda item: (item["scope"], item["unit"]))
    return discovered


def _can_manage_system_units(run=None) -> tuple[bool, bool]:
    """Return ``(allowed, needs_sudo)`` for system-scope systemd units."""
    geteuid = getattr(os, "geteuid", None)
    if geteuid is not None and geteuid() == 0:
        return True, False
    res = _run_systemd_cmd(run, ["sudo", "-n", "true"], timeout=5.0)
    if res is not None and getattr(res, "returncode", 1) == 0:
        return True, True
    return False, True


def _transient_restart_unit_name(unit: str, index: int) -> str:
    stem = _SAFE_UNIT_CHARS_RE.sub("-", unit.removesuffix(".service")).strip("-") or "unit"
    return f"hermes-venv-sync-restart-{stem[:40]}-{int(time.time())}-{os.getpid()}-{index}"


def _systemd_run_restart_argv(
    *,
    scope: str,
    unit: str,
    systemctl: str,
    systemd_run: str | None,
    needs_sudo: bool,
    detached: bool,
    transient_unit: str,
) -> list[str] | None:
    """Build the systemd-run (or direct systemctl fallback) argv to restart *unit*.

    Returns None when a detached restart is required (caller is inside *unit*'s
    own cgroup) and ``systemd-run`` is unavailable, so the caller can emit a
    manual receipt instead of killing itself mid-command.
    """
    prefix = ["sudo", "-n"] if (scope == "system" and needs_sudo) else []
    systemctl_restart = _scope_systemctl_cmd(systemctl, scope) + [
        "--no-ask-password",
        "restart",
        unit,
    ]
    if systemd_run:
        run_cmd = [systemd_run]
        if scope == "user":
            run_cmd.append("--user")
        run_cmd.extend(
            [
                "--collect",
                "--quiet",
                f"--unit={transient_unit}",
                f"--description=Hermes venv_sync post-update restart ({unit})",
                "--no-block" if detached else "--wait",
                "--",
                *systemctl_restart,
            ]
        )
        return prefix + run_cmd
    if detached:
        return None
    return prefix + systemctl_restart


def _verify_unit_fresh(
    systemctl: str,
    scope: str,
    unit: str,
    *,
    min_epoch: int,
    pre_monotonic: int,
    pre_pid: int,
    timeout: float,
    run=None,
    sleep=time.sleep,
) -> dict:
    """Poll systemd until *unit* is active with a fresh ActiveEnterTimestamp."""
    deadline = time.monotonic() + max(timeout, 0.5)
    last_props: dict[str, str] = {}
    while True:
        props = _query_unit_properties(systemctl, scope, unit, run=run)
        if props:
            last_props = props
            active = props.get("ActiveState", "")
            enter_raw = props.get("ActiveEnterTimestamp", "")
            enter_epoch = _parse_active_enter_epoch(enter_raw)
            try:
                post_pid = int(props.get("MainPID") or 0)
            except ValueError:
                post_pid = 0
            try:
                post_mono = int(props.get("ActiveEnterTimestampMonotonic") or 0)
            except ValueError:
                post_mono = 0
            epoch_ok = enter_epoch is not None and enter_epoch >= min_epoch
            advanced = (
                (pre_monotonic > 0 and post_mono > pre_monotonic)
                or (pre_pid > 0 and post_pid > 0 and post_pid != pre_pid)
                or (pre_monotonic == 0 and pre_pid == 0 and epoch_ok)
            )
            if active == "active" and epoch_ok and advanced:
                return {
                    "ok": True,
                    "active_state": active,
                    "main_pid": post_pid,
                    "active_enter_timestamp": enter_raw,
                    "active_enter_epoch": enter_epoch,
                    "active_enter_monotonic": post_mono,
                }
        if time.monotonic() >= deadline:
            break
        sleep(0.5)
    return {
        "ok": False,
        "active_state": last_props.get("ActiveState", "unknown"),
        "main_pid": int(last_props.get("MainPID") or 0)
        if (last_props.get("MainPID") or "").isdigit()
        else 0,
        "active_enter_timestamp": last_props.get("ActiveEnterTimestamp", ""),
        "active_enter_epoch": _parse_active_enter_epoch(
            last_props.get("ActiveEnterTimestamp", "")
        ),
    }


def restart_gateway_services(
    project_root: Path | None = None,
    *,
    dry_run: bool = False,
    restart: bool | None = None,
    scopes: tuple[str, ...] = ("system", "user"),
    unit_patterns: tuple[str, ...] = GATEWAY_UNIT_PATTERNS,
    match_project_root: bool = True,
    verify_timeout: float = 15.0,
    run=None,
    systemctl: str | None = None,
    systemd_run: str | None = None,
    own_unit: object = _UNSET,
    out_stream=None,
    sleep=time.sleep,
) -> dict:
    """Restart all active systemd hermes-gateway units belonging to *project_root*.

    Uses ``systemd-run`` transient units (``--wait`` for peer units, ``--no-block``
    ordered last for the caller's own unit) so restarting a gateway cannot kill
    the updater mid-loop. When ``dry_run=True`` or restart is disabled via
    ``restart=False`` / ``HERMES_VENV_SYNC_NO_RESTART=1``, emits a parseable
    ``gateways need restart: <list>`` receipt without touching any service.
    """
    root = Path(project_root).resolve() if project_root is not None else _project_root()
    tree_mtime = install_tree_mtime(root)
    do_restart = (not _env_flag(NO_RESTART_ENV)) if restart is None else bool(restart)
    systemctl_bin = (
        systemctl
        if systemctl is not None
        else (shutil.which("systemctl") if os.name == "posix" else None)
    )
    base_result = {
        "ok": True,
        "dry_run": dry_run,
        "mode": "dry-run" if dry_run else ("auto-restart" if do_restart else "receipt-only"),
        "project_root": str(root),
        "install_tree_mtime": tree_mtime,
        "discovered_units": [],
        "restarted": [],
        "scheduled_self_restart": [],
        "needs_restart": [],
        "failed": [],
        "receipt": None,
        "planned_commands": [],
    }
    if not systemctl_bin:
        base_result["skipped"] = "no-systemd"
        return base_result

    units = discover_gateway_units(
        root,
        scopes=scopes,
        unit_patterns=unit_patterns,
        match_project_root=match_project_root,
        run=run,
        systemctl=systemctl_bin,
    )
    base_result["discovered_units"] = units
    if not units:
        base_result["skipped"] = "no-active-gateways"
        return base_result

    self_unit = _own_systemd_unit() if own_unit is _UNSET else own_unit
    ordered = sorted(
        units,
        key=lambda item: (
            1 if (self_unit and item["unit"] == self_unit) else 0,
            item["scope"],
            item["unit"],
        ),
    )
    systemd_run_bin = (
        systemd_run if systemd_run is not None else shutil.which("systemd-run")
    )

    if dry_run or not do_restart:
        needs = [u["unit"] for u in ordered]
        receipt = f"gateways need restart: {', '.join(needs)}"
        planned: list[dict] = []
        if dry_run:
            can_sys, sys_needs_sudo = _can_manage_system_units(run=run)
            for idx, item in enumerate(ordered):
                is_self = bool(self_unit and item["unit"] == self_unit)
                transient = _transient_restart_unit_name(item["unit"], idx)
                argv = _systemd_run_restart_argv(
                    scope=item["scope"],
                    unit=item["unit"],
                    systemctl=systemctl_bin,
                    systemd_run=systemd_run_bin,
                    needs_sudo=(item["scope"] == "system" and sys_needs_sudo),
                    detached=is_self,
                    transient_unit=transient,
                )
                planned.append(
                    {
                        "scope": item["scope"],
                        "unit": item["unit"],
                        "detached": is_self,
                        "stale": item["stale"],
                        "privileged": True if item["scope"] == "user" else can_sys,
                        "argv": argv,
                    }
                )
                if out_stream is not False:
                    cmd_str = " ".join(argv) if argv else "(receipt-only: no systemd-run for self-unit)"
                    tag = "stale" if item["stale"] else "fresh"
                    _emit(
                        f"  [dry-run] {item['scope']}/{item['unit']} "
                        f"({tag}, ActiveEnterTimestamp={item['active_enter_timestamp'] or 'n/a'}): {cmd_str}",
                        out_stream,
                    )
        if out_stream is not False:
            _emit(receipt, out_stream)
        base_result["needs_restart"] = needs
        base_result["receipt"] = receipt
        base_result["planned_commands"] = planned
        return base_result

    sys_priv_cache: tuple[bool, bool] | None = None
    min_epoch = int(tree_mtime)
    for idx, item in enumerate(ordered):
        scope = item["scope"]
        unit = item["unit"]
        is_self = bool(self_unit and unit == self_unit)
        needs_sudo = False
        if scope == "system":
            if sys_priv_cache is None:
                sys_priv_cache = _can_manage_system_units(run=run)
            allowed, needs_sudo = sys_priv_cache
            if not allowed:
                base_result["needs_restart"].append(unit)
                base_result["failed"].append(
                    {"scope": scope, "unit": unit, "reason": "no non-interactive root/sudo privileges"}
                )
                if out_stream is not False:
                    _emit(
                        f"  ⚠ {unit}: skipped automatic restart (no root/passwordless sudo)",
                        out_stream,
                    )
                continue

        transient = _transient_restart_unit_name(unit, idx)
        argv = _systemd_run_restart_argv(
            scope=scope,
            unit=unit,
            systemctl=systemctl_bin,
            systemd_run=systemd_run_bin,
            needs_sudo=needs_sudo,
            detached=is_self,
            transient_unit=transient,
        )
        if argv is None:
            base_result["needs_restart"].append(unit)
            base_result["failed"].append(
                {"scope": scope, "unit": unit, "reason": "systemd-run unavailable for self-unit detached restart"}
            )
            if out_stream is not False:
                _emit(
                    f"  ⚠ {unit}: inside own cgroup and systemd-run unavailable; restart manually",
                    out_stream,
                )
            continue

        # Clear any prior start-limit-hit / failed state before restarting.
        reset_prefix = ["sudo", "-n"] if (scope == "system" and needs_sudo) else []
        reset_cmd = reset_prefix + _scope_systemctl_cmd(systemctl_bin, scope) + [
            "--no-ask-password",
            "reset-failed",
            unit,
        ]
        _run_systemd_cmd(run, reset_cmd, timeout=10.0)

        res = _run_systemd_cmd(run, argv, timeout=15.0 if is_self else 90.0)
        if res is None or getattr(res, "returncode", 1) != 0:
            err = (
                (getattr(res, "stderr", "") or "").strip()
                if res is not None
                else "command timed out or failed to launch"
            )
            base_result["needs_restart"].append(unit)
            base_result["failed"].append({"scope": scope, "unit": unit, "reason": err or "restart failed"})
            if out_stream is not False:
                _emit(f"  ✗ {unit}: restart failed ({err or 'non-zero exit'})", out_stream)
            continue

        if is_self:
            base_result["scheduled_self_restart"].append(
                {"scope": scope, "unit": unit, "transient_unit": f"{transient}.service"}
            )
            if out_stream is not False:
                _emit(
                    f"  ✓ {unit}: scheduled detached restart via {transient}.service",
                    out_stream,
                )
            continue

        verified = _verify_unit_fresh(
            systemctl_bin,
            scope,
            unit,
            min_epoch=min_epoch,
            pre_monotonic=item["active_enter_monotonic"],
            pre_pid=item["main_pid"],
            timeout=verify_timeout,
            run=run,
            sleep=sleep,
        )
        if verified["ok"]:
            base_result["restarted"].append(
                {
                    "scope": scope,
                    "unit": unit,
                    "transient_unit": f"{transient}.service" if systemd_run_bin else None,
                    "main_pid": verified["main_pid"],
                    "active_enter_timestamp": verified["active_enter_timestamp"],
                    "active_enter_epoch": verified["active_enter_epoch"],
                }
            )
            if out_stream is not False:
                _emit(
                    f"  ✓ Restarted {unit} (pid={verified['main_pid']}, "
                    f"ActiveEnterTimestamp={verified['active_enter_timestamp']})",
                    out_stream,
                )
        else:
            base_result["needs_restart"].append(unit)
            base_result["failed"].append(
                {
                    "scope": scope,
                    "unit": unit,
                    "reason": (
                        f"unit did not verify fresh active after restart "
                        f"(ActiveState={verified['active_state']}, "
                        f"ActiveEnterTimestamp={verified['active_enter_timestamp'] or 'n/a'})"
                    ),
                }
            )
            if out_stream is not False:
                _emit(
                    f"  ✗ {unit}: did not reach fresh active state "
                    f"(ActiveState={verified['active_state']})",
                    out_stream,
                )

    if base_result["needs_restart"]:
        receipt = f"gateways need restart: {', '.join(base_result['needs_restart'])}"
        base_result["receipt"] = receipt
        if out_stream is not False:
            _emit(receipt, out_stream)
    base_result["ok"] = not base_result["failed"] and not base_result["needs_restart"]
    return base_result


def _post_finish_gateway_restart(root: Path) -> None:
    """Best-effort gateway restart hook at the end of ``_finish_source_update``."""
    try:
        restart_gateway_services(root, out_stream=sys.stderr)
    except Exception as exc:
        print(
            f"hermes: post-update gateway restart check failed ({exc}); "
            "run `python -m hermes_cli.venv_sync finish-update` to restart gateways",
            file=sys.stderr,
            flush=True,
        )


def finish_update(
    project_root: Path | None = None,
    *,
    dry_run: bool = False,
    restart: bool | None = None,
    skip_sync: bool = False,
    scopes: tuple[str, ...] = ("system", "user"),
    unit_patterns: tuple[str, ...] = GATEWAY_UNIT_PATTERNS,
    match_project_root: bool = True,
    verify_timeout: float = 15.0,
    run=None,
    systemctl: str | None = None,
    systemd_run: str | None = None,
    own_unit: object = _UNSET,
    out_stream=None,
    sleep=time.sleep,
) -> dict:
    """Finish a core update / venv resync and restart all systemd gateway units."""
    root = Path(project_root).resolve() if project_root is not None else _project_root()
    sync_result: dict | None = None
    if not skip_sync:
        sync_result = sync(root, check=dry_run)
        if not sync_result.get("ok"):
            return {
                "ok": False,
                "state": "sync-failed",
                "dry_run": dry_run,
                "sync": sync_result,
                "gateways": None,
            }
    gw_result = restart_gateway_services(
        root,
        dry_run=dry_run,
        restart=restart,
        scopes=scopes,
        unit_patterns=unit_patterns,
        match_project_root=match_project_root,
        verify_timeout=verify_timeout,
        run=run,
        systemctl=systemctl,
        systemd_run=systemd_run,
        own_unit=own_unit,
        out_stream=out_stream,
        sleep=sleep,
    )
    if dry_run:
        state = "dry-run"
    elif gw_result["ok"]:
        state = "receipt-only" if gw_result.get("mode") == "receipt-only" else "finished"
    else:
        state = "needs-restart"
    return {
        "ok": bool(gw_result["ok"]),
        "state": state,
        "dry_run": dry_run,
        "sync": sync_result,
        "gateways": gw_result,
    }


def _sync_source_dependencies(root: Path, *, arm: bool, borrowed_from: Path | None = None) -> None:
    """Commit the tree's dependency generation; *arm* also owes the tail afterwards.

    *borrowed_from* names the data root that owns the checkout when this one only borrows
    it: the sync is this root's own, but the checkout's update markers stay the owner's.
    """
    import sys
    import pm
    from pm.client import ensure_tools_for_sync
    from pm.extras import first_generation_selection

    if borrowed_from is not None:
        print(f"hermes: preparing dependencies for this data root (the checkout's updates belong to "
              f"{borrowed_from})...", file=sys.stderr, flush=True)
    elif not arm:
        print("hermes: preparing dependencies for this update...", file=sys.stderr, flush=True)
    refuse_foreign_owned_venv(root)
    if arm:
        # Owed from before the sync commits: a crash between the commit and the
        # tail must leave the tail, not a "current" install with nothing built.
        arm_completion(root)
    # Main-era installs have no PM ledger; carry what their venv held.
    # Established PM installs retain their recorded extras and plugin union instead.
    extras = first_generation_selection(root)
    # Same order as `hermes update`: an interrupted update or a hand-run
    # `git pull` leaves this tree's lockfile ahead of the installed tools.
    ensure_tools_for_sync()
    pm.sync_venv(extras, explicit=True, project_root=root, evict_incompatible_plugins=True)
    collect_superseded_generations(root)
    if borrowed_from is not None:
        return  # The checkout's markers describe the owner's environment, not this one.
    # These can predate the swap. Once PM commits the replacement they
    # must not make early recovery immediately rebuild it a second time.
    for name in (".update-incomplete", ".lazy-refresh-incomplete"):
        (root / name).unlink(missing_ok=True)


def relaunch_command(
    python: Path, root: Path, argv: list[str], original: list[str], module: str | None,
) -> list[str]:
    """Re-enter the same script/module/launcher with the managed interpreter.

    An old venv may use a different Python ABI. Do not add the new generation
    to that interpreter, and do not depend on its obsolete editable finder.
    """
    # Preserve interpreter options, not application flags with the same names.
    options: list[str] = []
    index = 1
    while index < len(original):
        option = original[index]
        if option in ("-c", "-m", "--", "-") or not option.startswith("-"):
            break
        options.append(option)
        index += 1
        if option in ("-W", "-X") and index < len(original):
            options.append(original[index])
            index += 1
    # _hermes_relaunched marks the child this starts (not processes it spawns) for _relaunch_target;
    # a restore re-execs sys.orig_argv and keeps it, which is why that guard re-checks currency.
    prefix = (f"import sys, runpy; sys.path.insert(0, {str(root)!r}); sys.argv = {argv!r}; "
              "sys._hermes_relaunched = True; ")
    if argv[0] == "-m" and original[index:index + 1] == ["-m"]:
        # Python is still locating the module (a package's __init__ imported the bootstrap):
        # argv[0] is "-m" and __main__ has no spec yet, so the module name is on the command line.
        module = original[index + 1]
    if argv[0] == "-c":
        body = f"exec({original[index + 1]!r})"
    elif module and module != "__main__":
        body = f"runpy.run_module({module!r}, run_name='__main__', alter_sys=True)"
    else:
        # distlib .exe launchers are executable zip files with __main__, not
        # importable modules named '__main__'. run_path handles both shapes.
        body = f"runpy.run_path({str(Path(argv[0]).absolute())!r}, run_name='__main__')"
    return [str(python), *options, "-I", "-c", prefix + body]


def _scopes_from_arg(value: str) -> tuple[str, ...]:
    if value == "system":
        return ("system",)
    if value == "user":
        return ("user",)
    return ("system", "user")


def main(argv: list | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    is_finish = "finish-update" in raw_argv or "--finish-update" in raw_argv
    if is_finish:
        filtered = [tok for tok in raw_argv if tok not in ("finish-update", "--finish-update")]
        parser = argparse.ArgumentParser(
            prog="hermes_cli.venv_sync finish-update",
            description="Finish a core update/venv resync and restart all hermes-gateway-*.service units.",
        )
        parser.add_argument("--project-root", default=None)
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="discover units and print planned systemd-run commands + receipt without changing anything",
        )
        parser.add_argument(
            "--no-restart",
            "--receipt-only",
            dest="receipt_only",
            action="store_true",
            help="do not restart gateways; emit 'gateways need restart: <list>' receipt instead",
        )
        parser.add_argument(
            "--skip-sync",
            action="store_true",
            help="skip venv sync and run only the post-update gateway restart pass",
        )
        parser.add_argument(
            "--scope",
            choices=("all", "system", "user"),
            default="all",
            help="systemd scope(s) to scan (default: all)",
        )
        parser.add_argument(
            "--unit-pattern",
            action="append",
            default=[],
            help="additional systemd unit glob/name to include in restart pass (repeatable)",
        )
        parser.add_argument("--json", action="store_true")
        args = parser.parse_args(filtered)

        effective_patterns = tuple(dict.fromkeys((*GATEWAY_UNIT_PATTERNS, *args.unit_pattern)))
        result = finish_update(
            Path(args.project_root) if args.project_root else None,
            dry_run=args.dry_run,
            restart=False if args.receipt_only else None,
            skip_sync=args.skip_sync,
            scopes=_scopes_from_arg(args.scope),
            unit_patterns=effective_patterns,
            out_stream=False if args.json else sys.stdout,
        )
        if args.json:
            print(json.dumps(result))
        else:
            sync_part = ""
            if result.get("sync"):
                sync_detail = f" ({result['sync']['detail']})" if result["sync"].get("detail") else ""
                sync_part = f", venv={result['sync']['state']}{sync_detail}"
            print(f"venv finish-update: {result['state']}{sync_part}")
        return 0 if result["ok"] else 1

    parser = argparse.ArgumentParser(
        prog="hermes_cli.venv_sync",
        epilog="Subcommands:\n  finish-update   Sync venv and restart all hermes-gateway-*.service units "
        "(supports --dry-run, --receipt-only/--no-restart, --skip-sync, --scope, --json).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--project-root", default=None)
    parser.add_argument(
        "--check", action="store_true", help="report; change nothing"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(raw_argv)

    result = sync(
        Path(args.project_root) if args.project_root else None, check=args.check
    )

    if args.json:
        print(json.dumps(result))
    else:
        detail = f" ({result['detail']})" if result.get("detail") else ""
        print(f"venv sync: {result['state']}{detail}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
