"""CPU ceiling/weight for ``hermes-worker-*.scope`` (t_b33114ed).

A ``systemd-run --user --scope`` worker scope carried ``MemoryMax`` but no CPU ceiling/weight:
``cpu.max``=``max`` (uncapped) at ``cpu.weight``=100 (default, below the persistent owner gateways'
700 from the t_51a8dfb3 drop-ins). One build storm (tsc/vitest/go build) in a worker scope could
consume the whole host's CPU with nothing to stop it, and nothing kept real gateway event loops
ahead of it under contention. Defaults match Tony's home-box resgov sizing (2026-12-08): user.slice
itself is capped at 200% (2 cores) aggregate, so 400% bounds one worker scope comfortably under
that, and 300 keeps it below the persistent gateways' weight. Env overrides mirror
``TERMINAL_LOCAL_MEMORY_MAX_MB`` (``tools/process_registry.py::_worker_memory_max_bytes``).
"""

import os

_WORKER_SCOPE_CPU_QUOTA_ENV = "HERMES_WORKER_SCOPE_CPU_QUOTA_PCT"
_WORKER_SCOPE_CPU_WEIGHT_ENV = "HERMES_WORKER_SCOPE_CPU_WEIGHT"
_DEFAULT_WORKER_SCOPE_CPU_QUOTA_PCT = 400
_DEFAULT_WORKER_SCOPE_CPU_WEIGHT = 300


def worker_scope_cpu_quota_pct() -> int:
    override = os.getenv(_WORKER_SCOPE_CPU_QUOTA_ENV, "").strip()
    if override.isdigit() and int(override) > 0:
        return int(override)
    return _DEFAULT_WORKER_SCOPE_CPU_QUOTA_PCT


def worker_scope_cpu_weight() -> int:
    override = os.getenv(_WORKER_SCOPE_CPU_WEIGHT_ENV, "").strip()
    if override.isdigit() and int(override) > 0:
        return int(override)
    return _DEFAULT_WORKER_SCOPE_CPU_WEIGHT
