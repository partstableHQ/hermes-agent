"""CPU ceiling/weight on ``hermes-worker-*.scope`` systemd-run spawns (t_b33114ed)."""

from gateway import systemd_scope as cpu_gov


def test_systemd_scope_argv_carries_cpu_quota_and_weight_defaults(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_WORKER_SCOPE_CPU_QUOTA_PCT", raising=False)
    monkeypatch.delenv("HERMES_WORKER_SCOPE_CPU_WEIGHT", raising=False)
    argv = cpu_gov._systemd_scope_argv("/usr/bin/systemd-run", "hermes-worker-test", "/bin/true")
    assert "CPUQuota=400%" in argv
    assert "CPUWeight=300" in argv
    # Below the persistent owner gateways' CPUWeight=700 (t_51a8dfb3 drop-ins): under contention
    # a real gateway event loop must win over a worker-scope build.
    weight = next(v for v in argv if v.startswith("CPUWeight="))
    assert int(weight.split("=", 1)[1]) < 700


def test_worker_scope_cpu_quota_and_weight_honor_env_overrides(monkeypatch) -> None:
    monkeypatch.delenv("HERMES_WORKER_SCOPE_CPU_QUOTA_PCT", raising=False)
    monkeypatch.delenv("HERMES_WORKER_SCOPE_CPU_WEIGHT", raising=False)
    assert cpu_gov.worker_scope_cpu_quota_pct() == cpu_gov._DEFAULT_WORKER_SCOPE_CPU_QUOTA_PCT
    assert cpu_gov.worker_scope_cpu_weight() == cpu_gov._DEFAULT_WORKER_SCOPE_CPU_WEIGHT

    monkeypatch.setenv("HERMES_WORKER_SCOPE_CPU_QUOTA_PCT", "250")
    monkeypatch.setenv("HERMES_WORKER_SCOPE_CPU_WEIGHT", "50")
    assert cpu_gov.worker_scope_cpu_quota_pct() == 250
    assert cpu_gov.worker_scope_cpu_weight() == 50

    # Invalid/non-positive overrides fall back to the default rather than emitting garbage into
    # a systemd-run --property (a zero/negative CPUQuota is refused by systemd itself).
    monkeypatch.setenv("HERMES_WORKER_SCOPE_CPU_QUOTA_PCT", "not-a-number")
    monkeypatch.setenv("HERMES_WORKER_SCOPE_CPU_WEIGHT", "-5")
    assert cpu_gov.worker_scope_cpu_quota_pct() == cpu_gov._DEFAULT_WORKER_SCOPE_CPU_QUOTA_PCT
    assert cpu_gov.worker_scope_cpu_weight() == cpu_gov._DEFAULT_WORKER_SCOPE_CPU_WEIGHT


def test_foreground_scope_has_no_worker_cpu_caps(monkeypatch) -> None:
    # memory_max=False is the foreground-command scope: own cgroup, no worker caps at all.
    argv = cpu_gov._systemd_scope_argv("/usr/bin/systemd-run", "hermes-fg-test", "/bin/true", memory_max=False)
    assert not any(v.startswith(("CPUQuota=", "CPUWeight=", "MemoryMax=")) for v in argv)
