import json
import os

import pytest

from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError


def test_outbox_freezes_failed_payload_and_reopens_exclusively(tmp_path):
    scope = {'session_id': 's', 'execution_id': 'w', 'epoch': 1}
    rows = [{'role': 'user', 'content': 'frozen'}]
    def unavailable(method, **params):
        rows[0]['content'] = 'caller changed'
        raise TimeoutError('offline')
    store = RuntimeSessionStore(unavailable, scope, tmp_path / 'private')
    try:
        with pytest.raises(TimeoutError):
            store.append_messages_batch('s', rows)
        disk = json.loads(store.path.read_text())
        assert disk['pending'][0]['payload']['messages'][0]['content'] == 'frozen'
        assert store.journal['pending'] == disk['pending']
        with pytest.raises(WorkerPersistenceError, match='outbox_in_use'):
            RuntimeSessionStore(unavailable, scope, tmp_path / 'private')
        with pytest.raises(WorkerPersistenceError, match='offline'):
            store.queue_token_counts('s', input_tokens=1)
    finally:
        with pytest.raises(WorkerPersistenceError, match='offline'):
            store.close()
    seen = []
    def commit(method, **params):
        seen.append(params)
        return {'count': 1, 'annotations': [{'_row_id': 42}]}
    restored = RuntimeSessionStore(commit, scope, tmp_path / 'private')
    try:
        assert restored.retry_pending() == []  # reopening already reconciled the acknowledged journal
        assert seen[0]['payload']['messages'][0]['content'] == 'frozen'
        assert json.loads(restored.path.read_text())['pending'] == []
    finally:
        restored.close()


@pytest.mark.platforms('posix')
def test_outbox_has_private_posix_mode(tmp_path):
    store = RuntimeSessionStore(lambda *a, **k: {}, {'session_id': 's'}, tmp_path / 'private')
    try:
        assert store.path.stat().st_mode & 0o077 == 0
    finally:
        store.close()


def test_outbox_capacity_failure_does_not_advance_or_discard(tmp_path):
    def unavailable(*args, **kwargs):
        raise TimeoutError('offline')
    store = RuntimeSessionStore(unavailable, {'session_id': 's'}, tmp_path / 'private', max_bytes=500)
    try:
        before = store.path.read_bytes()
        with pytest.raises(WorkerPersistenceError, match='outbox_full'):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'x' * 1000}])
        assert store.path.read_bytes() == before
        assert store.failure == 'outbox_full'
    finally:
        with pytest.raises(WorkerPersistenceError, match='outbox_full'):
            store.close()


def test_worker_turn_wait_callbacks_remain_local(tmp_path):
    attempts, notices = [], []
    def rpc(method, **params):
        attempts.append(params)
        return {'value': len(attempts) > 1}
    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    try:
        assert store.acquire_session_turn_lease('s', 'holder', wait_seconds=3,
            poll_interval_seconds=.01, on_wait=notices.append)
        assert notices and len(attempts) == 2
        assert all(set(row['payload']) == {'holder', 'ttl_seconds'} for row in attempts)
        assert not store.acquire_session_turn_lease('s', 'holder', should_abort=lambda: True)
    finally:
        store.close()


def test_outbox_filesystem_failure_is_sticky(tmp_path, monkeypatch):
    store = RuntimeSessionStore(lambda *a, **k: {}, {'session_id': 's'}, tmp_path / 'private')
    def fail_replace(*args):
        raise OSError('disk unavailable')
    monkeypatch.setattr('agent.runtime_session_store.os.replace', fail_replace)
    try:
        with pytest.raises(OSError, match='disk unavailable'):
            store.queue_token_counts('s', input_tokens=1)
        assert store.failure == 'disk unavailable'
    finally:
        store._outbox_owner.close()


def test_outbox_journal_survives_a_cross_device_rename(tmp_path, monkeypatch):
    """The journal publishes through utils.atomic_replace: a bind-mounted outbox whose rename
    fails EXDEV falls back to copy+fsync instead of failing every worker write, and the
    journal stays owner-only (POSIX mode bits; Windows has none to check)."""
    import errno
    import stat
    real_replace = os.replace
    def exdev_replace(src, dst):
        if str(dst).endswith('pending.json'):
            raise OSError(errno.EXDEV, 'cross-device link')
        return real_replace(src, dst)
    monkeypatch.setattr(os, 'replace', exdev_replace)
    store = RuntimeSessionStore(lambda *a, **k: {}, {'session_id': 's'}, tmp_path / 'private')
    try:
        journal = store.path
        assert json.loads(journal.read_text())['scope'] == {'session_id': 's'}
        if os.name == 'posix':
            assert stat.S_IMODE(journal.stat().st_mode) == 0o600
        assert [p.name for p in journal.parent.iterdir() if p.name.startswith('.pending-')] == []
    finally:
        store._outbox_owner.close()


def test_worker_store_persists_and_restores_the_tools_prefix_pin(tmp_path):
    """persist_agent_tool_names writes the pin through the worker facade and a rebuilt worker
    agent reads it back from the same row (F26). Without the facade method the pin stays NULL
    and a config flip between turns silently forks the cached tools[] prefix."""
    from types import SimpleNamespace
    from hermes_state import SessionDB
    from hermes_state_runtime import begin_runtime_epoch, mutate_worker_execution, register_worker_execution
    from tools.mcp_tool_agent import persist_agent_tool_names
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('owned', 'cli', system_prompt='prefix')
        epoch = begin_runtime_epoch(db, instance_id='fixture')
        scope = dict(epoch=epoch, execution_id='worker', session_id='owned', generation=0)
        register_worker_execution(db, **scope, kind='compute', adoption_secret='test-secret')
        store = RuntimeSessionStore(lambda method, **p: mutate_worker_execution(db, **p), scope, tmp_path / 'outbox')
        try:
            tools = [{'type': 'function', 'function': {'name': n, 'parameters': {}}}
                     for n in ('terminal', 'tool_search', 'tool_describe', 'tool_call')]
            persist_agent_tool_names(SimpleNamespace(_session_db=store, session_id='owned', tools=tools))
            db.create_session('direct', 'cli', system_prompt='prefix')
            persist_agent_tool_names(SimpleNamespace(_session_db=db, session_id='direct', tools=tools))
            # The same pin the direct store writes (the RPC canonicalizes key order for its receipt
            # digest): a worker-pinned session rebuilt in-process reads back version + tools intact.
            assert json.loads(db.get_session('owned')['tool_names']) == json.loads(db.get_session('direct')['tool_names'])
            assert json.loads(store.get_session('owned')['tool_names'])['tools'] == tools
            with pytest.raises(WorkerPersistenceError, match='permission_denied'):
                store.update_session_tool_names('foreign', ['terminal'])
            with pytest.raises(Exception, match='invalid_params'):
                store.update_session_tool_names('owned', [{'not': 'a name'}])
        finally:
            store._outbox_owner.close()
    finally:
        db.close()


def test_owner_unavailable_discovery_failure_is_transient():
    """The discovery-timeout shape (WorkerRPC._connection raising 'owner_unavailable') is
    strictly SAFER to retry than a receipt timeout: NO bytes were ever sent to the owner on
    that path, so a fresh dial cannot double-apply anything. It must classify transient like
    the receipt-timeout and transport cases (t_aca86e24; field data: ts-dev run 21609 crashed
    on this exact path one minute after a real 'loop stalled >10.0s' owner log line)."""
    from agent.runtime_session_store import _transient_persist_failure
    assert _transient_persist_failure(TimeoutError('receipt wait fired'))
    assert _transient_persist_failure(OSError('socket dropped'))
    assert _transient_persist_failure(WorkerPersistenceError('owner_unavailable'))
    assert not _transient_persist_failure(WorkerPersistenceError('outbox_full'))
    assert not _transient_persist_failure(WorkerPersistenceError('permission_denied'))
    assert not _transient_persist_failure(ValueError('unrelated'))


def test_owner_unavailable_redrives_with_the_same_bounded_backoff(tmp_path, monkeypatch):
    """An owner_unavailable discovery failure must redrive the head entry with the receipt
    budget (2/8/20s) instead of latching the store dead on the first stall; past the budget
    it latches as before, and the frozen entry is kept for replay."""
    from types import SimpleNamespace
    import time as time_module
    import agent.runtime_session_store as session_store
    sleeps, calls = [], []

    def rpc(method, **params):
        calls.append(params['sequence'])
        raise WorkerPersistenceError('owner_unavailable')

    monkeypatch.setattr(session_store, 'time',
                        SimpleNamespace(monotonic=time_module.monotonic, sleep=sleeps.append))
    store = RuntimeSessionStore(rpc, {'session_id': 's'}, tmp_path / 'private')
    try:
        with pytest.raises(WorkerPersistenceError, match='owner_unavailable'):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'hi'}])
        assert calls == [1, 1, 1, 1]  # one initial send plus the full retry budget
        assert sleeps == [2.0, 8.0, 20.0]
        assert len(store.journal['pending']) == 1  # kept for the next replay or adoption
    finally:
        store._outbox_owner.close()


def test_reopened_store_redrives_a_frozen_owner_unavailable_entry(tmp_path, monkeypatch):
    """Recovery path: the store reopens after an owner_unavailable crash, its first replay
    redrive may hit the same stall once (retried, no bytes lost) and then commit -- and the
    resent entry is byte-identical, so the owner's exact-retry receipt cannot double-apply."""
    from types import SimpleNamespace
    import time as time_module
    import agent.runtime_session_store as session_store
    rows = [{'role': 'user', 'content': 'frozen'}]
    sleeps, seen = [], []

    def unavailable(method, **params):
        rows[0]['content'] = 'caller changed'
        raise WorkerPersistenceError('owner_unavailable')

    monkeypatch.setattr(session_store, 'time',
                        SimpleNamespace(monotonic=time_module.monotonic, sleep=sleeps.append))
    store = RuntimeSessionStore(unavailable, {'session_id': 's'}, tmp_path / 'private')
    try:
        with pytest.raises(WorkerPersistenceError, match='owner_unavailable'):
            store.append_messages_batch('s', rows)
    finally:
        store._outbox_owner.close()
    assert rows[0]['content'] == 'caller changed'
    assert sleeps == [2.0, 8.0, 20.0]  # the enqueue itself redrives with the full budget

    def flaky_commit(method, **params):
        seen.append(params)
        if len(seen) == 1:
            raise WorkerPersistenceError('owner_unavailable')
        return {'count': 1, 'annotations': [{'_row_id': 42}]}

    restored = RuntimeSessionStore(flaky_commit, {'session_id': 's'}, tmp_path / 'private')
    try:
        assert restored.journal['pending'] == []
        assert restored.failure is None
        assert len(seen) == 2  # one stall, then the commit
        assert sleeps == [2.0, 8.0, 20.0, 2.0]
        assert seen[0]['payload'] == seen[1]['payload']  # exact-retry: same entry resent
        assert seen[1]['payload']['messages'][0]['content'] == 'frozen'
    finally:
        restored.close()
