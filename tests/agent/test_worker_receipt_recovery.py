"""A worker whose owner stalls past the receipt wait resends the same journal entry instead of failing.

A stalled gateway event loop can leave one ``worker.persist`` unanswered for longer than the worker's
receipt wait. The owner's receipts are exact-retry per (execution, sequence, digest), so the store
redials and resends that entry while ``RECEIPT_RECOVERY_S`` has room for another attempt as slow as the
slowest so far; before,
the first timeout stuck as the store's failure and every later save, lease refresh and close failed
with it (#147839).
"""
import json
import ssl
import threading
from types import SimpleNamespace

import pytest

import agent.runtime_session_store as session_store
from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError, WorkerRPC

SCOPE = {'session_id': 's', 'execution_id': 'w', 'epoch': 1}


@pytest.fixture
def stalling_owner(monkeypatch):
    """A real loopback owner behind real ``WorkerRPC``: it commits the first request it reads but never
    replies (like a frozen loop), and answers a resend with the receipt it already stored."""
    from websockets.sync.server import serve
    from hermes_cli import gateway_client, gateway_runtime
    import hermes_cli.gateway_runtime_discovery as discovery

    state = SimpleNamespace(connections=0, committed=[], receipts={}, swallow=1)

    def handler(ws):
        state.connections += 1
        for raw in ws:
            request = json.loads(raw)
            sequence = request['params']['sequence']
            if sequence not in state.receipts:
                state.committed.append(sequence)
                state.receipts[sequence] = {'count': 1, 'annotations': [{}], 'value': True}
            if state.swallow:
                state.swallow -= 1
                continue
            ws.send(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': state.receipts[sequence]}))

    with serve(handler, '127.0.0.1', 0, subprotocols=['hermes-gateway-v1']) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        endpoint = SimpleNamespace(api_origin=f'http://127.0.0.1:{server.socket.getsockname()[1]}', control_home=None)
        monkeypatch.setattr(gateway_runtime, 'discover_gateway_endpoint',
                            lambda home, timeout: SimpleNamespace(state='ready', endpoint=endpoint))
        monkeypatch.setattr(discovery, 'query_identify', lambda home, timeout: {'pid': -1})
        monkeypatch.setattr(gateway_client, '_session_ticket', lambda home, endpoint, purpose: 'ticket')
        receive = session_store._OwnerLink.receive
        monkeypatch.setattr(session_store._OwnerLink, 'receive', lambda link, timeout: receive(link, min(timeout, 2.0)))
        try:
            yield state
        finally:
            server.shutdown()


def test_a_stalled_save_is_resent_and_the_turn_keeps_saving(stalling_owner, tmp_path):
    rpc = WorkerRPC(tmp_path)
    store = RuntimeSessionStore(rpc, SCOPE, tmp_path / 'private')
    try:
        assert store.append_messages_batch('s', [{'role': 'user', 'content': 'hi'}]) == 1
        assert store.refresh_session_turn_lease('s', 'holder') is True
        assert store.failure is None
        # One commit per entry: the resend resolved the first send's receipt on a new connection.
        assert (stalling_owner.connections, stalling_owner.committed) == (2, [1, 2])
    finally:
        store.close()
        rpc.close()


def _owner_unavailable():
    return session_store.WorkerOwnerUnavailable('owner_unavailable')


def _receipt_timeout():
    return session_store.WorkerReceiptTimeout('worker_receipt_timeout')


# ``wait`` is what one unanswered attempt costs on the fake clock: 20 s, and 75 s, the receive wait
# ``_worker_rpc_patience_s`` gives on main (a real attempt adds its dial). After the first, no attempt
# starts unless the window still has room for one as slow as the slowest so far.
@pytest.mark.parametrize('after_timeout, wait, cost, sends, elapsed', [
    # Silent for the whole window: the ninth 20 s attempt reaches it; with 75 s attempts a third would
    # end at 225 s, so the failure stands after the second, at 150 s.
    (_receipt_timeout, 20.0, 20.0, 9, 180.0),
    (_receipt_timeout, 75.0, 75.0, 2, 150.0),
    # Redials refused or failing once the owner went silent: each pauses 1 s and the same entry is resent,
    # until the window has less room left than the slowest attempt took; then the last failure stands.
    (ConnectionRefusedError, 20.0, 0.0, 142, 161.0),
    (_owner_unavailable, 20.0, 0.0, 142, 161.0),
    (ConnectionRefusedError, 75.0, 0.0, 32, 106.0),
    (FileNotFoundError, 20.0, 0.0, 142, 161.0),
    # An owner answer (here the same text discovery uses) and a local failure end the resends at once.
    (lambda: WorkerPersistenceError('owner_unavailable'), 20.0, 0.0, 2, 20.0),
    (PermissionError, 20.0, 0.0, 2, 20.0),
    (lambda: ssl.SSLError('tls'), 20.0, 0.0, 2, 20.0),
])
def test_resends_stop_at_the_window_or_the_owners_answer(tmp_path, monkeypatch, after_timeout, wait, cost,
                                                         sends, elapsed):
    clock = SimpleNamespace(now=1000.0)

    def sleep(seconds):
        clock.now += seconds
    monkeypatch.setattr(session_store, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    calls = []

    def rpc(method, **params):
        calls.append(params['sequence'])
        if len(calls) == 1:
            clock.now += wait
            raise _receipt_timeout()
        clock.now += cost
        raise after_timeout()

    store = RuntimeSessionStore(rpc, SCOPE, tmp_path / 'private')
    try:
        with pytest.raises(type(after_timeout())):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'hi'}])
        assert (calls, clock.now - 1000.0) == ([1] * sends, elapsed)
        assert store.failure == str(after_timeout())
        assert len(store.journal['pending']) == 1  # kept for the next explicit retry or adoption
        with pytest.raises(WorkerPersistenceError):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'later'}])  # still sticky
    finally:
        store._outbox_owner.close()


def _owner_stalled():
    return session_store.WorkerOwnerStalled('owner_unavailable')


@pytest.mark.parametrize('first_failure, unavailable, sends, elapsed, failure', [
    # The owner's loop answers discovery again after two stalled probes: the entry is sent once.
    (_owner_stalled, 2, 3, 12.0, None),
    # Discovery's probe keeps timing out: each 5 s probe pauses 1 s until the window is spent.
    (_owner_stalled, None, 30, 180.0, 'owner_unavailable'),
    # No owner at all (stopped or killed): the first failure stands, as before.
    (_owner_unavailable, None, 1, 5.0, 'owner_unavailable'),
])
def test_a_first_attempt_stalled_discovery_redials_within_the_window(tmp_path, monkeypatch, first_failure,
                                                                     unavailable, sends, elapsed, failure):
    """A discovery probe that times out before any byte is sent (a stalled owner loop under load) is a
    stall, not a refusal: before, the very first one latched the store and the worker died with
    'Kanban owner refused' (t_611f7177). A missing owner still fails fast."""
    clock = SimpleNamespace(now=1000.0)

    def sleep(seconds):
        clock.now += seconds
    monkeypatch.setattr(session_store, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    calls = []

    def rpc(method, **params):
        calls.append(params['sequence'])
        if unavailable is None or len(calls) <= unavailable:
            clock.now += 5.0  # discovery's own timeout
            raise first_failure()
        return {'count': 1, 'annotations': [{}], 'value': True}

    store = RuntimeSessionStore(rpc, SCOPE, tmp_path / 'private')
    try:
        if failure is None:
            assert store.append_messages_batch('s', [{'role': 'user', 'content': 'hi'}]) == 1
            assert store.failure is None
            assert store.journal['pending'] == []
        else:
            with pytest.raises(session_store.WorkerOwnerUnavailable):
                store.append_messages_batch('s', [{'role': 'user', 'content': 'hi'}])
            assert store.failure == failure
            assert len(store.journal['pending']) == 1
        assert (calls, clock.now - 1000.0) == ([1] * sends, elapsed)
    finally:
        store._outbox_owner.close()


@pytest.mark.parametrize('discovery, raised', [
    (SimpleNamespace(state='inaccessible', reason_code='control_timeout', endpoint=None), 'WorkerOwnerStalled'),
    (SimpleNamespace(state='stopped', reason_code=None, endpoint=None), 'WorkerOwnerUnavailable'),
])
def test_discovery_names_a_stalled_owner_apart_from_a_missing_one(tmp_path, monkeypatch, discovery, raised):
    from hermes_cli import gateway_runtime
    monkeypatch.setattr(gateway_runtime, 'discover_gateway_endpoint', lambda home, timeout: discovery)
    rpc = WorkerRPC(tmp_path)
    try:
        with pytest.raises(session_store.WorkerOwnerUnavailable) as caught:
            rpc('worker.persist', **SCOPE, sequence=1)
        assert type(caught.value).__name__ == raised
        assert str(caught.value) == 'owner_unavailable'
    finally:
        rpc.close()
