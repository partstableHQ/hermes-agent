"""Spawn-time fleet-safeguard seat/zai caps for the kanban dispatcher.

Topical sibling of ``kanban_db_dispatch`` (extracted under the code-health
file ratchet when the gate landed). The dispatcher's per-tick gate enforces
the fleet-safeguard caps AT SPAWN TIME: previously they applied only via the
external poller's hold tick (~5 min cadence), leaving a minutes-wide window
in which the dispatcher could spawn past the caps (CEO reset 2026-12-20).
Config: ``FLEET_SAFEGUARD_CONFIG`` (default
/opt/winston-feedback-poller/fleet-safeguard.json).

ALL fail-open modes — every off-switch this gate has, in one place (QC B3):

1. Config unreadable (missing file, bad JSON, ``FLEET_SAFEGUARD_CONFIG``
   pointing nowhere): :meth:`_SafeguardSpawnGate.load` returns ``None`` and
   the whole gate is disabled for that tick, with a stderr note. Dispatch
   proceeds uncapped.
2. A cap key absent or 0: that ONE cap is disabled — ``zai_concurrency_cap``,
   ``seat_cap_non_checker`` and ``seat_checker_reserved`` fail open
   independently.
3. ``qc_profile`` absent/empty: the checker-seat branch never fires; every
   profile counts as non-checker.

Fail-open is deliberate — a missing or zeroed config can never deadlock
dispatch. There is no fourth off-switch: the per-assignee running map the
gate counts is populated unconditionally by the dispatcher (see
``_dispatch_once_locked`` and its ``_count_spawn``), regardless of
``kanban.max_in_progress_per_profile``.

Undo: restore kanban_db_dispatch.py.bak-20261220-presafeguard
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, TYPE_CHECKING

import hermes_yaml as yaml

from hermes_cli.config_backend import (
    ConfigBackendUnavailable,
    read_config_doc_readonly,
)

if TYPE_CHECKING:
    from hermes_cli.kanban_db_dispatch import DispatchResult


def _safeguard_config_path() -> str:
    """``FLEET_SAFEGUARD_CONFIG`` env override, else the fleet default.

    Read at call time: a module constant would freeze the launching process's
    environment (HX005) and pin the path before a test sandbox (or a later
    ``monkeypatch.setenv``) can redirect it.
    """
    return os.environ.get(
        "FLEET_SAFEGUARD_CONFIG", "/opt/winston-feedback-poller/fleet-safeguard.json"
    )


def _safeguard_profiles_root() -> Path:
    """Profiles root for the gate's provider lookups: ``<hermes root>/profiles``.

    ``get_default_hermes_root()`` honours ``HERMES_HOME`` (env override; a
    named-profile home resolves to its hermes root) and falls back to the
    platform default home — the same derivation
    ``hermes_cli.profiles._get_profiles_root`` uses, without importing that
    module into the dispatch chain. Deriving from ``HERMES_HOME`` (instead of
    a hardcoded path) keeps repo tests isolated on fleet boxes carrying real
    safeguard config (QC B2, PR #16 round 1): tests run against a sandboxed
    home, so the gate reads the sandbox's (absent) profiles, never live ones.
    """
    from hermes_constants import get_default_hermes_root

    return get_default_hermes_root() / "profiles"


class _SafeguardSpawnGate:
    """Spawn-time enforcement of the fleet-safeguard seat + zai caps.

    Counts running tasks by class (checker profile vs others; zai-effective vs
    others) from the same per-assignee running map the per-profile cap uses, so
    spawns consumed earlier in the same tick count exactly like its own.
    """

    def __init__(self, cfg: dict, per_profile_running: dict[str, int]):
        self.zai_cap = int(cfg.get("zai_concurrency_cap") or 0)
        self.nonchecker_cap = int(cfg.get("seat_cap_non_checker") or 0)
        self.checker_cap = int(cfg.get("seat_checker_reserved") or 0)
        self.qc_profile = (cfg.get("qc_profile") or "").strip()
        self.per_profile_running = per_profile_running
        self._zai_cache: dict[str, bool] = {}

    @classmethod
    def load(cls, per_profile_running: dict[str, int]) -> Optional[_SafeguardSpawnGate]:
        # Read through the config router like every other config file (the
        # JSON guard config parses as YAML; verified equal on the live file).
        try:
            cfg = read_config_doc_readonly(_safeguard_config_path())
        except (ConfigBackendUnavailable, OSError, yaml.YAMLError) as exc:
            print(
                f"kanban dispatcher: fleet-safeguard config unreadable ({exc}); "
                "spawn-time seat/zai caps disabled this tick",
                file=sys.stderr,
            )
            return None
        if not isinstance(cfg, dict):
            print(
                "kanban dispatcher: fleet-safeguard config empty or not a mapping; "
                "spawn-time seat/zai caps disabled this tick",
                file=sys.stderr,
            )
            return None
        return cls(cfg, per_profile_running)

    def _profile_provider(self, profile: str) -> str:
        """Explicit ``provider:`` string from the profile's config.yaml.

        Config.yaml is backend-routed (``config_backend``), never hand-opened.
        Fail-open per the contract above: any read problem (profile absent,
        unreadable file, parse error, backend unavailable) yields "" and the
        conservative zai classification applies.
        """
        try:
            doc = read_config_doc_readonly(
                _safeguard_profiles_root() / profile / "config.yaml"
            )
        except (ConfigBackendUnavailable, OSError, yaml.YAMLError):
            return ""
        if not isinstance(doc, dict):
            return ""
        provider = doc.get("provider")
        return provider.strip() if isinstance(provider, str) else ""

    def _is_zai(self, profile: str) -> bool:
        """Conservative: unknown/missing/auto providers COUNT toward the zai cap
        so an unlisted profile can never bypass it; only an explicit non-zai
        provider opts out. Cached per gate instance (one per dispatch tick)."""
        cached = self._zai_cache.get(profile)
        if cached is None:
            cached = self._profile_provider(profile) not in (
                "anthropic", "openai", "google", "solstice", "nous",
            )
            self._zai_cache[profile] = cached
        return cached

    def evaluate(self, assignee: str) -> Optional[str]:
        """Return a hold reason when ``assignee`` would exceed a cap, else None."""
        running = self.per_profile_running
        checker_running = running.get(self.qc_profile, 0) if self.qc_profile else 0
        nonchecker_running = sum(v for k, v in running.items() if k != self.qc_profile)
        zai_running = sum(v for k, v in running.items() if self._is_zai(k))
        if self.qc_profile and assignee == self.qc_profile:
            if self.checker_cap and checker_running >= self.checker_cap:
                return f"seat_checker_reserved at cap ({checker_running}/{self.checker_cap})"
        elif self.nonchecker_cap and nonchecker_running >= self.nonchecker_cap:
            return f"seat_cap_non_checker at cap ({nonchecker_running}/{self.nonchecker_cap})"
        if self.zai_cap and self._is_zai(assignee) and zai_running >= self.zai_cap:
            return f"zai_concurrency_cap at cap ({zai_running}/{self.zai_cap})"
        return None


def _safeguard_hold_reason(
    gate: Optional[_SafeguardSpawnGate],
    result: DispatchResult,
    task_id: str,
    assignee: str,
) -> bool:
    """Apply the gate to one spawnable row; True (and bucketed) when held.

    Extracted from ``_dispatch_lane_task`` so the caller pays a single branch
    for the gate (code-health CC ratchet) while the gate logic stays here,
    next to the fail-open contract it implements.
    """
    if gate is None:
        return False
    reason = gate.evaluate(assignee)
    if reason is None:
        return False
    result.skipped_safeguard_capped.append((task_id, assignee, reason))
    return True
