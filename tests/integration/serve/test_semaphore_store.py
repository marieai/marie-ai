import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import grpc
import pytest

from marie.serve.discovery.etcd_client import EtcdClient
from marie.state.semaphore_store import CapacityDoc, SemaphoreHolder, SemaphoreStore
from marie.state.slot_capacity_manager import SlotCapacityManager


class _TransactionProxy:
    def __init__(
        self,
        transaction: Any,
        commit: Callable[[Any], tuple[bool, Any]],
    ) -> None:
        self._transaction = transaction
        self._commit = commit

    def __getattr__(self, name: str) -> Any:
        return getattr(self._transaction, name)

    def commit(self) -> tuple[bool, Any]:
        return self._commit(self._transaction)


@pytest.fixture(scope="function")
def etcd_client():
    # Unique namespace per test: the teardown below range-deletes the client's
    # entire namespace, which on the default "marie" namespace wiped the live
    # keyspace (2026-07-09 outage). Never point this at "marie".
    c = EtcdClient(
        os.environ.get("ETCD_TEST_HOST", "localhost"),
        int(os.environ.get("ETCD_TEST_PORT", "2379")),
        namespace=f"marie-test-{uuid.uuid4().hex[:8]}",
    )
    yield c
    try:
        c.delete_prefix("")
    except Exception:
        pass
    finally:
        c.close()


@pytest.fixture(scope="function")
def sema(etcd_client: EtcdClient):
    return SemaphoreStore(etcd_client, default_lease_ttl=5)


def _slot() -> str:
    return f"slot-{uuid.uuid4()}"


def _ticket() -> str:
    return f"t-{uuid.uuid4()}"


def test_reserve_and_release_each_use_one_read_and_one_write_transaction(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    slot = _slot()
    sema.set_capacity(slot, 2)
    client = sema.etcd.client
    transaction = client.transaction
    calls = []

    def record(compare, success, failure):
        calls.append(bool(compare))
        return transaction(compare, success, failure)

    monkeypatch.setattr(client, "transaction", record)
    assert sema.reserve_many(slot, ["a", "b"], node="worker") == {"a", "b"}
    assert sema.release(slot, "a", owner="worker:a")
    assert calls == [False, True, False, True]
    assert sema.read_count(slot) == 1


def test_capacity_set_get(sema: SemaphoreStore):
    slot = _slot()
    assert sema.get_capacity(slot) is None

    sema.set_capacity(slot, 3)
    assert sema.get_capacity(slot) == 3

    # update capacity
    sema.set_capacity(slot, 5)
    assert sema.get_capacity(slot) == 5


@pytest.mark.parametrize("keep_empty_executor", [False, True])
def test_removed_executor_stays_unavailable_after_holder_release(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch, keep_empty_executor: bool
) -> None:
    monkeypatch.setenv("MARIE_CAPACITY_ZERO_ON_ABSENT", "true")
    monkeypatch.setenv("MARIE_SLOTS_PER_NODE", "1")
    slot = _slot()
    manager = SlotCapacityManager(sema)
    nodes = {slot: [{"address": "grpc://worker:1234"}]}
    manager.refresh_from_nodes(nodes)
    assert sema.reserve(slot, "old-job", node="worker", owner="old-job")

    rows, _, _ = manager.refresh_from_nodes({slot: []} if keep_empty_executor else {})
    assert rows == [(slot, 1, 0, 1, 0, 1, "CLAMPED")]
    assert manager.compute_summary_rows_and_totals()[0] == rows
    assert sema.renew(slot, "old-job", owner="old-job")
    assert sema.release(slot, "old-job", owner="old-job")

    # A new store instance must enforce the discovered limit without a refresh.
    restarted_store = SemaphoreStore(sema.etcd)
    assert restarted_store.available_slot_count(slot) == 0
    assert restarted_store.available_count_all()[slot] == 0
    assert restarted_store.snapshot_all()[slot]["available"] == 0
    assert not restarted_store.reserve(slot, "new-job", node="worker")
    assert restarted_store.reserve_many(slot, ["new-job"], node="worker") == set()

    manager.refresh_from_nodes(nodes)
    assert restarted_store.available_slot_count(slot) == 1
    assert restarted_store.reserve(slot, "new-job", node="worker")


def test_refresh_reports_capacity_after_downscale(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MARIE_SLOTS_LLM_PER_NODE", "1")
    sema.set_capacity_safe("llm", 3)
    manager = SlotCapacityManager(sema)

    rows, totals, summary = manager.refresh_from_nodes(
        {"llm": [{"address": "worker:1"}]}
    )

    assert rows == [("llm", 1, 1, 0, 1, 0, "")]
    assert totals["available"] == 1
    assert sema.available_count_all() == {"llm": 1}
    assert [cell.strip() for cell in summary.splitlines()[3].split("|")] == [
        "llm",
        "1",
        "1",
        "0",
        "1",
        "0",
        "",
    ]


def test_capacity_downscale_does_not_reopen_released_slots(
    sema: SemaphoreStore,
) -> None:
    slot = _slot()
    sema.set_capacity(slot, 3)
    assert sema.reserve_many(slot, ["a", "b", "c"], node="worker") == {"a", "b", "c"}
    assert sema.set_capacity_safe(slot, 1) == 3
    assert sema.release(slot, "a", owner="worker:a")
    assert sema.available_slot_count(slot) == 0
    assert not sema.reserve(slot, "new-job", node="worker")
    assert sema.reserve_many(slot, ["new-job"], node="worker") == set()
    assert sema.release(slot, "b", owner="worker:b")
    assert sema.available_count_all()[slot] == 0
    assert sema.release(slot, "c", owner="worker:c")
    assert sema.available_slot_count(slot) == 1
    assert sema.reserve_many(slot, ["d", "e"], node="worker") == {"d"}


def test_capacity_target_changes_when_clamped_limit_is_unchanged(
    sema: SemaphoreStore,
) -> None:
    slot = _slot()
    sema.set_capacity(slot, 2)
    assert sema.reserve_many(slot, ["a", "b"], node="worker") == {"a", "b"}
    assert sema.set_capacity_safe(slot, 0) == 2
    assert sema.set_capacity_safe(slot, 1) == 2
    assert sema.release(slot, "a", owner="worker:a")
    assert sema.available_slot_count(slot) == 0
    assert sema.release(slot, "b", owner="worker:b")
    assert sema.available_slot_count(slot) == 1


def test_failed_capacity_refresh_preserves_previous_admission_target(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    slot = _slot()
    sema.set_capacity(slot, 1)
    assert sema.reserve(slot, "a", node="worker")
    sema.set_capacity_safe(slot, 0)

    def fail_update(*args: Any, **kwargs: Any) -> int:
        raise RuntimeError("capacity update failed")

    monkeypatch.setattr(sema, "set_capacity_safe", fail_update)
    manager = SlotCapacityManager(sema)
    with pytest.raises(RuntimeError, match="capacity update failed"):
        manager.refresh_from_nodes({slot: []})
    assert sema.release(slot, "a", owner="worker:a")
    assert sema.available_slot_count(slot) == 0


def test_point_and_aggregate_count_grammars_with_legacy_capacity(
    sema: SemaphoreStore,
) -> None:
    slot = _slot()
    sema.etcd.put(f"capacity/{slot}", '{"limit":"5"}')
    sema.etcd.put(f"semaphores/{slot}/count", "4\x1c")

    assert sema.get_capacity(slot) == 5
    assert sema.read_count(slot) == 4
    assert sema.available_slot_count(slot) == 1
    assert sema.read_count_all()[slot] == 0
    assert sema.available_count_all()[slot] == 5
    # Polling sees five slots, but the reservation rechecks the stored counter.
    assert sema.reserve_many(slot, ["a", "b"], node="worker") == {"a"}
    assert not sema.reserve(slot, "b", node="worker")


@pytest.mark.parametrize(
    "raw_capacity, error",
    [
        ("null", AttributeError),
        ("[]", AttributeError),
        ("{", ValueError),
        ('{"limit":"x"}', ValueError),
        ('{"limit":1e999}', OverflowError),
        ('{"limit":1,"requested_limit":"x"}', ValueError),
    ],
)
def test_malformed_capacity_document_blocks_admission(
    sema: SemaphoreStore, raw_capacity: str, error: type[Exception]
) -> None:
    slot = _slot()
    sema.etcd.put(f"capacity/{slot}", raw_capacity)
    assert sema.get_capacity(slot) is None
    with pytest.raises(error):
        sema.set_capacity_safe(slot, 2)
    assert sema.available_slot_count(slot) == 0
    assert sema.capacities_all()[slot] == 0
    assert sema.available_count_all()[slot] == 0
    assert sema.snapshot_all()[slot]["available"] == 0
    assert not sema.reserve(slot, "a", node="worker")
    assert sema.reserve_many(slot, ["a"], node="worker") == set()


def test_reservation_refuses_unexpected_decoder_error_while_availability_raises(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    slot = _slot()
    sema.set_capacity(slot, 1)

    def fail_decode(raw: bytes) -> CapacityDoc:
        raise RecursionError("nested capacity document")

    monkeypatch.setattr(CapacityDoc, "from_json", fail_decode)
    assert sema.get_capacity(slot) is None
    assert not sema.reserve(slot, "a", node="worker")
    assert sema.reserve_many(slot, ["a"], node="worker") == set()
    with pytest.raises(RecursionError):
        sema.available_slot_count(slot)
    with pytest.raises(RecursionError):
        sema.capacities_all()


def test_point_read_outage_propagates_before_decoding(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    outage = grpc.RpcError("point read failed")

    def fail_get(*args: Any, **kwargs: Any) -> None:
        raise outage

    monkeypatch.setattr(sema.etcd, "get", fail_get)
    monkeypatch.setattr(sema.etcd, "transaction", fail_get)
    for read in (sema.get_capacity, sema.available_slot_count, sema.read_count):
        with pytest.raises(grpc.RpcError) as caught:
            read("llm")
        assert caught.value is outage
    with pytest.raises(grpc.RpcError):
        sema.reserve("llm", "a", node="worker")
    with pytest.raises(grpc.RpcError):
        sema.reserve_many("llm", ["a"], node="worker")


def test_failed_capacity_refresh_still_blocks_other_absent_executors(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MARIE_CAPACITY_ZERO_ON_ABSENT", "true")
    removed_slot = _slot()
    broken_slot = _slot()
    sema.set_capacity_safe(removed_slot, 1)
    assert sema.reserve(removed_slot, "a", node="worker")
    sema.etcd.put(f"semaphores/{broken_slot}/count", "invalid")

    manager = SlotCapacityManager(sema)
    with pytest.raises(RuntimeError, match="malformed count"):
        manager.refresh_from_nodes({broken_slot: [{"address": "grpc://worker:1234"}]})

    assert sema.release(removed_slot, "a", owner="worker:a")
    assert sema.available_slot_count(removed_slot) == 0
    assert not sema.reserve(removed_slot, "b", node="worker")


def test_available_count_and_read_count(sema: SemaphoreStore):
    slot = _slot()
    sema.set_capacity(slot, 2)

    assert sema.read_count(slot) == 0
    assert sema.available_slot_count(slot) == 2

    ok1 = sema.reserve(slot, _ticket(), node="n1")
    ok2 = sema.reserve(slot, _ticket(), node="n2")

    assert ok1 is True and ok2 is True
    assert sema.read_count(slot) == 2
    assert sema.available_slot_count(slot) == 0

    # third should fail due to capacity
    ok3 = sema.reserve(slot, _ticket(), node="n3")
    assert ok3 is False


def test_reserve_success_and_release(sema: SemaphoreStore):
    slot = _slot()
    sema.set_capacity(slot, 1)

    ticket = _ticket()
    ok_r = sema.reserve(slot, ticket, node="node")
    assert ok_r is True
    assert sema.read_count(slot) == 1

    ok_rel = sema.release(slot, ticket, owner=f"node:{ticket}")
    assert ok_rel is True
    assert sema.read_count(slot) == 0
    assert sema.available_slot_count(slot) == 1


def test_owned_release_rejects_wrong_owner(sema: SemaphoreStore) -> None:
    slot, ticket = _slot(), _ticket()
    sema.set_capacity(slot, 1)
    assert sema.reserve(slot, ticket, node="n", owner="A")

    assert not sema.release(slot, ticket, owner="B")
    assert sema.get_holder(slot, ticket).owner == "A"
    assert sema.read_count(slot) == 1
    assert sema.release(slot, ticket, owner="A")
    assert sema.get_holder(slot, ticket) is None
    assert sema.read_count(slot) == 0


@pytest.mark.parametrize("raw", ['{"owner":1}', "null", "invalid"])
def test_owned_release_rejects_invalid_holder_before_counter_repair(
    sema: SemaphoreStore, raw: str
) -> None:
    slot, ticket = _slot(), _ticket()
    key = f"semaphores/{slot}/holders/{ticket}"
    count_key = f"semaphores/{slot}/count"
    sema.etcd.put(key, raw)
    sema.etcd.put(count_key, "invalid")

    assert not sema.release(slot, ticket, owner="A")
    assert sema.etcd.get(key) == raw
    assert sema.etcd.get(count_key) == "invalid"


def test_release_repairs_missing_counter_for_legacy_holder(
    sema: SemaphoreStore,
) -> None:
    slot, ticket = _slot(), _ticket()
    key = f"semaphores/{slot}/holders/{ticket}"
    sema.etcd.put(key, json.dumps({"job_id": ticket, "node": "worker"}))

    result = sema.release_owned_result(slot, ticket, owner="worker", max_retries=2)

    assert result.success and result.reason == "released"
    assert result.attempts == 2
    assert sema.etcd.get(key) is None
    assert sema.etcd.get(f"semaphores/{slot}/count") == "0"


def test_owned_release_rechecks_owner_after_contention(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    slot, ticket = _slot(), _ticket()
    sema.set_capacity(slot, 1)
    assert sema.reserve(slot, ticket, node="n", owner="A")
    read_with_count = sema._read_with_count

    def replace_after_read(key: str, count_key: str) -> tuple:
        observed = read_with_count(key, count_key)
        monkeypatch.setattr(sema, "_read_with_count", read_with_count)
        assert sema.release(slot, ticket, owner="A")
        assert sema.reserve(slot, ticket, node="n", owner="B")
        return observed

    monkeypatch.setattr(sema, "_read_with_count", replace_after_read)
    assert not sema.release(slot, ticket, owner="A")
    assert sema.get_holder(slot, ticket).owner == "B"
    assert sema.read_count(slot) == 1


def test_attempt_bound_holder_rejects_stale_renew_and_release(
    sema: SemaphoreStore,
) -> None:
    slot = _slot()
    ticket = _ticket()
    sema.set_capacity(slot, 1)
    assert sema.reserve(
        slot,
        ticket,
        node="scheduler",
        owner=ticket,
        run_attempt_id="attempt-1",
    )

    holder = sema.get_holder(slot, ticket)
    assert holder is not None
    assert holder.run_attempt_id == "attempt-1"
    assert sema.validate_holder(
        slot,
        ticket,
        owner=ticket,
        run_attempt_id="attempt-1",
    )
    assert not sema.validate_holder(
        slot,
        ticket,
        owner=ticket,
        run_attempt_id="attempt-2",
    )
    assert not sema.renew(
        slot,
        ticket,
        owner=ticket,
        run_attempt_id="attempt-2",
    )
    stale_release = sema.release_owned_result(
        slot,
        ticket,
        owner=ticket,
        run_attempt_id="attempt-2",
    )
    assert not stale_release
    assert stale_release.reason == "attempt_mismatch"
    assert sema.release(
        slot,
        ticket,
        owner=ticket,
        run_attempt_id="attempt-1",
    )


def test_renew_keeps_existing_holder_lease(sema: SemaphoreStore) -> None:
    slot = _slot()
    ticket = _ticket()
    sema.set_capacity(slot, 1)
    assert sema.reserve(
        slot,
        ticket,
        node="scheduler",
        owner=ticket,
        run_attempt_id="attempt-1",
    )
    _raw_before, meta_before = sema._get_holder_raw(slot, ticket)

    assert sema.renew(
        slot,
        ticket,
        owner=ticket,
        run_attempt_id="attempt-1",
    )

    _raw_after, meta_after = sema._get_holder_raw(slot, ticket)
    assert meta_before.lease_id == meta_after.lease_id


def test_concurrent_owned_releases_retry_counter_contention(
    sema: SemaphoreStore,
) -> None:
    slot = _slot()
    tickets = [_ticket(), _ticket()]
    sema.set_capacity(slot, 2)
    for ticket in tickets:
        assert sema.reserve(slot, ticket, node="scheduler", owner=ticket)

    real_txn = sema.etcd.txn
    commit_barrier = threading.Barrier(2)
    commit_lock = threading.Lock()
    commit_count = 0

    def contended_commit(transaction: Any) -> tuple[bool, Any]:
        nonlocal commit_count
        with commit_lock:
            commit_count += 1
            synchronize = commit_count <= 2
        if synchronize:
            commit_barrier.wait(timeout=2.0)
        return transaction.commit()

    def contended_txn() -> _TransactionProxy:
        return _TransactionProxy(real_txn(), contended_commit)

    sema.etcd.txn = contended_txn
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(
                executor.map(
                    lambda ticket: sema.release_owned_result(
                        slot,
                        ticket,
                        owner=ticket,
                    ),
                    tickets,
                )
            )
    finally:
        sema.etcd.txn = real_txn

    assert all(result.success for result in results)
    assert max(result.attempts for result in results) >= 2
    assert sema.read_count(slot) == 0
    assert sema.list_holders(slot) == {}


def test_absent_holder_release_reconciles_stale_counter(
    sema: SemaphoreStore,
) -> None:
    slot = _slot()
    ticket = _ticket()
    sema.set_capacity(slot, 1)
    assert sema.reserve(slot, ticket, node="scheduler", owner=ticket)

    sema.etcd.delete(f"semaphores/{slot}/holders/{ticket}")
    assert sema.read_count(slot) == 1

    result = sema.release_owned_result(slot, ticket, owner=ticket)

    assert result.success
    assert result.reason == "already_absent"
    assert result.holder_absent
    assert result.counter_reconciled
    assert sema.read_count(slot) == 0


def test_reconcile_retries_counter_contention(sema: SemaphoreStore) -> None:
    slot = _slot()
    sema.set_capacity(slot, 2)
    assert sema.reserve(slot, "t1", node="scheduler")
    sema.etcd.put(f"semaphores/{slot}/count", "2")

    real_txn = sema.etcd.txn
    failed_commits = 0

    def contended_commit(transaction: Any) -> tuple[bool, Any]:
        nonlocal failed_commits
        failed_commits += 1
        if failed_commits <= 2:
            return False, []
        return transaction.commit()

    def contended_txn() -> _TransactionProxy:
        return _TransactionProxy(real_txn(), contended_commit)

    sema.etcd.txn = contended_txn
    try:
        assert sema.reconcile(slot) == 1
    finally:
        sema.etcd.txn = real_txn

    assert failed_commits == 3
    assert sema.read_count(slot) == 1


@pytest.mark.parametrize("change", ["replace", "attach_lease", "remove"])
def test_reconcile_all_preserves_replacement_holder(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    slot, ticket = _slot(), _ticket()
    key = f"semaphores/{slot}/holders/{ticket}"
    prefix = sema.etcd._mangle_key(f"semaphores/{slot}/holders/")
    original = json.dumps(
        {"ticket_id": ticket, "owner": "worker", "run_attempt_id": "A"}
    )
    sema.set_capacity(slot, 1)
    sema.etcd.put(key, original)
    sema.etcd.put(f"semaphores/{slot}/count", "1")
    get_prefix = sema.etcd.client.get_prefix

    def change_after_scan(scan_prefix: bytes) -> Any:
        rows = list(get_prefix(scan_prefix))
        if scan_prefix == prefix:
            monkeypatch.setattr(sema.etcd.client, "get_prefix", get_prefix)
            if change == "attach_lease":
                sema.etcd.put(key, original, lease=sema.etcd.lease(30))
            else:
                assert sema.release(slot, ticket, owner="worker", run_attempt_id="A")
                if change == "replace":
                    assert sema.reserve(
                        slot,
                        ticket,
                        node="n",
                        owner="worker",
                        run_attempt_id="B",
                        ttl=30,
                    )
        return rows

    monkeypatch.setattr(sema.etcd.client, "get_prefix", change_after_scan)
    result = sema.reconcile_all()[slot]

    assert result["deleted_orphans"] == 0
    if change == "remove":
        assert sema.get_holder(slot, ticket) is None
        assert sema.read_count(slot) == 0
    else:
        assert sema.validate_holder(
            slot,
            ticket,
            owner="worker",
            run_attempt_id="B" if change == "replace" else "A",
        )
        assert sema.read_count(slot) == 1


def test_reconcile_all_deletes_only_unchanged_orphan(sema: SemaphoreStore) -> None:
    slot, ticket = _slot(), _ticket()
    sema.etcd.put(f"semaphores/{slot}/holders/{ticket}", "{}")
    sema.etcd.put(f"semaphores/{slot}/count", "1")

    result = sema.reconcile_all()[slot]

    attempts = result.pop("reconcile_attempts")
    assert attempts >= 1
    assert result == {
        "before_count": 1,
        "after_count": 0,
        "deleted_orphans": 1,
        "malformed_holders": 0,
        "counter_reconciled": True,
    }
    assert sema.get_holder(slot, ticket) is None
    assert sema.read_count(slot) == 0


def test_reserve_many_reserves_available_tickets(sema: SemaphoreStore):
    slot = _slot()
    sema.set_capacity(slot, 3)

    tickets = [_ticket() for _ in range(3)]
    run_attempt_ids = {
        ticket: f"attempt-{index}" for index, ticket in enumerate(tickets)
    }
    reserved = sema.reserve_many(
        slot,
        tickets,
        node="scheduler",
        owner_by_ticket={ticket: ticket for ticket in tickets},
        run_attempt_id_by_ticket=run_attempt_ids,
    )

    assert reserved == set(tickets)
    assert sema.read_count(slot) == 3

    holders = sema.list_holders(slot)
    assert set(holders) == set(tickets)
    for ticket in tickets:
        assert holders[ticket].owner == ticket
        assert holders[ticket].run_attempt_id == run_attempt_ids[ticket]


def test_reserve_many_caps_at_available_capacity(sema: SemaphoreStore):
    slot = _slot()
    sema.set_capacity(slot, 2)

    tickets = [_ticket() for _ in range(4)]
    reserved = sema.reserve_many(slot, tickets, node="scheduler")

    assert reserved == set(tickets[:2])
    assert sema.read_count(slot) == 2
    assert sema.available_slot_count(slot) == 0


@pytest.mark.parametrize(
    "change,expected,fallback",
    [
        ("up", {"a", "b"}, []),
        ("down", {"a", "b"}, []),
        ("two", {"a", "b"}, ["a", "b"]),
        ("full", {"a"}, ["a", "b"]),
        ("downscale", set(), ["a", "b"]),
        ("existing", {"b"}, ["a", "b"]),
    ],
)
def test_contended_small_batch_rechecks_counter_capacity_and_holders(
    sema: SemaphoreStore,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
    expected: set[str],
    fallback: list[str],
) -> None:
    slot = _slot()
    peer = SemaphoreStore(sema.etcd)
    sema.set_capacity(slot, 4 if change == "full" else 6)
    assert peer.reserve(slot, "initial", node="peer")
    read = sema._read_with_count
    reads = 0

    def concurrent_write(key: str, count_key: str) -> tuple:
        nonlocal reads
        snapshot = read(key, count_key)
        reads += 1
        if reads == 1:
            assert peer.reserve(slot, "first", node="peer")
        elif reads == 2:
            if change in {"up", "full"}:
                assert peer.reserve(slot, "second", node="peer")
            elif change == "down":
                assert peer.release(slot, "first", owner="peer:first")
            elif change == "two":
                assert peer.reserve_many(slot, ["second", "third"], node="peer") == {
                    "second",
                    "third",
                }
            elif change == "downscale":
                peer.set_capacity_safe(slot, 2)
            else:
                assert peer.reserve(slot, "a", node="peer")
        return snapshot

    serial_calls = []
    reserve = sema.reserve

    def serial(slot_type: str, ticket_id: str, **kwargs: Any) -> bool:
        serial_calls.append(ticket_id)
        return reserve(slot_type, ticket_id, **kwargs)

    monkeypatch.setattr(sema, "_read_with_count", concurrent_write)
    monkeypatch.setattr(sema, "reserve", serial)
    assert sema.reserve_many(slot, ["a", "b"], node="worker", max_retries=2) == expected
    assert serial_calls == fallback
    holders = sema.list_holders(slot)
    assert sema.read_count(slot) == len(holders)
    for ticket in expected:
        assert holders[ticket].owner == f"worker:{ticket}"
    if change == "existing":
        assert holders["a"].owner == "peer:a"


def test_large_contended_holder_uses_flat_request(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    slot = _slot()
    sema.set_capacity(slot, 4)
    peer = SemaphoreStore(sema.etcd)
    read = sema._read_with_count

    def move_counter(key: str, count_key: str) -> tuple:
        observed = read(key, count_key)
        monkeypatch.setattr(sema, "_read_with_count", read)
        assert peer.reserve(slot, "peer", node="peer")
        return observed

    monkeypatch.setattr(sema, "_read_with_count", move_counter)
    owner = "x" * 540_000
    assert sema.reserve_many(slot, ["a"], node="w", owner_by_ticket={"a": owner}) == {
        "a"
    }
    assert sema.get_holder(slot, "a").owner == owner
    assert sema.read_count(slot) == 2


def test_reserve_many_falls_back_when_one_ticket_exists(sema: SemaphoreStore):
    slot = _slot()
    sema.set_capacity(slot, 3)

    existing = _ticket()
    first_new = _ticket()
    second_new = _ticket()
    assert sema.reserve(slot, existing, node="scheduler") is True

    reserved = sema.reserve_many(
        slot,
        [existing, first_new, second_new],
        node="scheduler",
    )

    assert reserved == {first_new, second_new}
    assert sema.read_count(slot) == 3


def test_owned_release_of_unknown_ticket_preserves_other_holder(sema: SemaphoreStore):
    slot, ticket = _slot(), _ticket()
    sema.set_capacity(slot, 1)
    assert sema.release(slot, ticket, owner="A")
    assert sema.reserve(slot, ticket, node="n", owner="A")

    result = sema.release_owned_result(slot, _ticket(), owner="A")
    assert result.success and result.reason == "already_absent"
    assert sema.get_holder(slot, ticket).owner == "A"
    assert sema.read_count(slot) == 1


def test_list_holders(sema: SemaphoreStore):
    slot = _slot()
    sema.set_capacity(slot, 3)

    t1, t2 = _ticket(), _ticket()
    assert sema.reserve(slot, t1, node="n1") is True
    assert sema.reserve(slot, t2, node="n2") is True

    holders = sema.list_holders(slot)
    assert isinstance(holders, dict)
    assert t1 in holders and t2 in holders
    assert isinstance(holders[t1], SemaphoreHolder)
    assert holders[t1].ticket_id == t1
    assert holders[t2].node == "n2"


def test_reconcile_updates_counter(sema: SemaphoreStore):
    slot = _slot()
    sema.set_capacity(slot, 5)

    # reserve three
    tickets = [_ticket() for _ in range(3)]
    for i, t in enumerate(tickets):
        assert sema.reserve(slot, t, node=f"n{i}") is True

    # manually skew the counter down by one using direct put via client to emulate drift
    cnt_key = f"semaphores/{slot}/count"
    sema.etcd.put(cnt_key, "1")

    # before reconcile, read_count sees 1
    assert sema.read_count(slot) == 1

    # reconcile should compute from holders (=3) and CAS to update
    new_count = sema.reconcile(slot)
    assert new_count == 3
    assert sema.read_count(slot) == 3

    # release one and reconcile again
    assert sema.release(slot, tickets[0], owner=f"n0:{tickets[0]}") is True
    # Intentionally skew count up
    sema.etcd.put(cnt_key, "10")
    assert sema.reconcile(slot) in (
        2,
        10,
    )  # if CAS lost due to concurrent ops it's okay
    # ensure final count is at least consistent after a deterministic reconcile
    fixed = sema.reconcile(slot)
    assert fixed == 2


def test_lease_ttl_does_not_block_basic_flow(sema: SemaphoreStore):
    slot = _slot()
    sema.set_capacity(slot, 2)

    t = _ticket()
    # use a shorter ttl to ensure lease mechanics don't raise in basic reserve path
    ok = sema.reserve(slot, t, node="node", ttl=2)
    assert ok is True

    # wait a bit (not necessarily beyond ttl to keep test quick)
    time.sleep(0.05)

    # release should still work if holder exists
    assert sema.release(slot, t, owner=f"node:{t}") is True


def test_list_slot_types_and_capacities_all(sema: SemaphoreStore):
    s1, s2, s3 = _slot(), _slot(), _slot()

    # set capacities for three slot types
    sema.set_capacity(s1, 3)
    sema.set_capacity(s2, 1)
    sema.set_capacity(s3, 0)  # still should appear in slots and capacities

    # create activity for s1 to ensure semaphores/ paths exist too
    t1 = _ticket()
    assert sema.reserve(s1, t1, node="n1") is True

    slots = sema.list_slot_types()
    assert {s1, s2, s3}.issubset(slots)

    caps = sema.capacities_all()
    assert caps.get(s1) == 3
    assert caps.get(s2) == 1
    assert caps.get(s3) == 0


def test_read_count_all_and_holder_counts_and_list_holders_all(sema: SemaphoreStore):
    s1, s2, s3 = _slot(), _slot(), _slot()

    sema.set_capacity(s1, 3)
    sema.set_capacity(s2, 2)
    sema.set_capacity(s3, 5)

    # reservations
    t1a, t1b = _ticket(), _ticket()
    t2a = _ticket()

    assert sema.reserve(s1, t1a, node="n1") is True
    assert sema.reserve(s1, t1b, node="n1") is True
    assert sema.reserve(s2, t2a, node="n2") is True
    # s3 has no holders

    # read_count_all should reflect used counts
    used = sema.read_count_all()
    assert used.get(s1) == 2
    assert used.get(s2) == 1
    # even if no counter exists yet, slot must be present with 0
    assert used.get(s3, 0) == 0

    # holder_counts_all should match number of holders per slot
    hcnt = sema.holder_counts_all()
    assert hcnt.get(s1) == 2
    assert hcnt.get(s2) == 1
    assert hcnt.get(s3) == 0  # ensured present with zero

    # list_holders_all returns mapping per slot, including empty for s3
    all_holders = sema.list_holders_all()
    assert s1 in all_holders and s2 in all_holders and s3 in all_holders
    assert isinstance(all_holders[s1], dict) and isinstance(all_holders[s2], dict)
    assert isinstance(all_holders[s3], dict) and len(all_holders[s3]) == 0

    # specific tickets present and parsed as SemaphoreHolder
    assert t1a in all_holders[s1] and isinstance(all_holders[s1][t1a], SemaphoreHolder)
    assert all_holders[s1][t1a].ticket_id == t1a
    assert t2a in all_holders[s2]


def test_available_count_all(sema: SemaphoreStore, mocker):
    s1, s2 = _slot(), _slot()
    sema.set_capacity(s1, 2)
    sema.set_capacity(s2, 1)

    t1 = _ticket()
    assert sema.reserve(s1, t1, node="n1") is True

    stub = sema.etcd.client.kvstub
    ranges = mocker.spy(stub, "Range")
    transaction = mocker.spy(stub, "Txn")
    avail = sema.available_count_all()
    # s1: cap 2, used 1
    assert avail.get(s1) == 1
    # s2: cap 1, used 0
    assert avail.get(s2) == 1
    transaction.assert_called_once()
    ranges.assert_not_called()
    request = transaction.call_args.args[0]
    assert not request.compare and not request.failure
    assert [op.WhichOneof("request") for op in request.success] == [
        "request_range",
        "request_range",
    ]
    assert all(not op.request_range.serializable for op in request.success)
    assert [op.request_range.key for op in request.success] == [
        sema.etcd._mangle_key("capacity/"),
        sema.etcd._mangle_key("semaphores/"),
    ]


def test_oversized_availability_snapshot_pins_the_second_range(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each prefix fits the client's 1 MiB response limit independently.
    padding = "x" * (600 * 1024)
    sema.etcd.put("capacity/slot", json.dumps({"limit": 4, "padding": padding}))
    sema.etcd.put("semaphores/slot/holders/ticket", padding)
    sema.etcd.put("semaphores/slot/count", "1")
    client = sema.etcd.client
    get_range = client.get_prefix_response

    def read_then_change(prefix, **kwargs):
        response = get_range(prefix, **kwargs)
        if prefix == sema.etcd._mangle_key("capacity/"):
            txn = sema.etcd.txn()
            txn.put("capacity/slot", '{"limit":7}')
            txn.put("semaphores/slot/count", "3")
            assert txn.commit()[0]
        return response

    monkeypatch.setattr(client, "get_prefix_response", read_then_change)
    assert sema.available_count_all() == {"slot": 3}
    assert sema.available_count_all() == {"slot": 4}


@pytest.mark.parametrize(
    "cap,count",
    [('{"limit":4,"requested_limit":2}', "1"), ('{"limit":1}', "oops"), ("{", "0")],
)
def test_reservation_availability_matches_point_decoding(
    sema: SemaphoreStore, cap: str, count: str
) -> None:
    sema.etcd.put("capacity/slot", cap)
    sema.etcd.put("semaphores/slot/count", count)
    sema.etcd.put("semaphores/slot/holders/legacy", "{}")
    sema.etcd.put("semaphores/slot/holders/malformed", "{")
    tickets = ["legacy", "malformed", "absent"]
    occupied, available = sema.reservation_availability("slot", tickets)
    assert occupied == {ticket for ticket in tickets if sema.get_holder("slot", ticket)}
    assert occupied == {"legacy"}
    assert available == sema.available_slot_count("slot")


@pytest.mark.asyncio
async def test_oversized_miss_snapshot_falls_back_to_individual_tickets(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from marie.scheduler.psql import PostgreSQLJobScheduler, SemaphoreReservationStatus

    value = json.dumps({"owner": "x" * (600 * 1024)})
    sema.set_capacity("slot", 5)
    for ticket in ["a", "b"]:
        sema.etcd.put(f"semaphores/slot/holders/{ticket}", value)
    get_holder = sema.get_holder
    points = []

    def record(slot: str, ticket: str) -> SemaphoreHolder | None:
        points.append(ticket)
        return get_holder(slot, ticket)

    monkeypatch.setattr(sema, "get_holder", record)
    scheduler = object.__new__(PostgreSQLJobScheduler)
    scheduler._semaphore_store = sema
    assert await scheduler._classify_reservation_misses(
        "slot", ["a", "b", "absent"]
    ) == {
        "a": SemaphoreReservationStatus.TICKET_EXISTS,
        "b": SemaphoreReservationStatus.TICKET_EXISTS,
        "absent": SemaphoreReservationStatus.CONTENTION,
    }
    assert points == ["a", "b", "absent"]


def test_snapshot_all_basic_and_with_holders(sema: SemaphoreStore):
    s1, s2, s3 = _slot(), _slot(), _slot()
    sema.set_capacity(s1, 3)
    sema.set_capacity(s2, 1)
    sema.set_capacity(s3, 2)

    t1a, t1b, t2a = _ticket(), _ticket(), _ticket()
    assert sema.reserve(s1, t1a, node="n1") is True
    assert sema.reserve(s1, t1b, node="n1") is True
    assert sema.reserve(s2, t2a, node="n2") is True
    # s3 has no holders

    snap = sema.snapshot_all(include_holders=False)
    # Ensure all slots present
    assert set([s1, s2, s3]).issubset(snap.keys())

    # Validate core fields
    assert snap[s1]["capacity"] == 3
    assert snap[s1]["used"] == 2
    assert snap[s1]["available"] == 1
    assert snap[s1]["holder_count"] == 2
    assert "holders" not in snap[s1]

    assert snap[s2]["capacity"] == 1
    assert snap[s2]["used"] == 1
    assert snap[s2]["available"] == 0
    assert snap[s2]["holder_count"] == 1

    assert snap[s3]["capacity"] == 2
    assert snap[s3]["used"] == 0
    assert snap[s3]["available"] == 2
    assert snap[s3]["holder_count"] == 0

    # Now include holders
    snap_h = sema.snapshot_all(include_holders=True)
    assert "holders" in snap_h[s1]
    assert isinstance(snap_h[s1]["holders"], dict)
    assert t1a in snap_h[s1]["holders"]
    assert isinstance(snap_h[s1]["holders"][t1a], SemaphoreHolder)
    # s3 should include empty holders map
    assert isinstance(snap_h[s3]["holders"], dict) and len(snap_h[s3]["holders"]) == 0


@pytest.mark.parametrize("counter_value", [None, "invalid"])
@pytest.mark.parametrize("max_retries", [1, 5])
def test_release_repairs_counter_without_losing_other_holders(
    sema: SemaphoreStore, counter_value: str | None, max_retries: int
) -> None:
    slot = _slot()
    sema.set_capacity(slot, 3)
    tickets = [_ticket() for _ in range(3)]
    for ticket in tickets:
        assert sema.reserve(slot, ticket, node="worker", owner="worker", ttl=30)
    count_key = f"semaphores/{slot}/count"
    if counter_value is None:
        sema.etcd.delete(count_key)
    else:
        sema.etcd.put(count_key, counter_value)

    if max_retries == 1:
        # Repair uses the first iteration. A fresh call can then release safely.
        result = sema.release_owned_result(
            slot, tickets[0], owner="worker", max_retries=1
        )
        assert not result and result.retryable
        assert sema.read_count(slot) == 3
        assert set(sema.list_holders(slot)) == set(tickets)
    assert sema.release(slot, tickets[0], owner="worker", max_retries=max_retries)

    assert sema.read_count(slot) == 2
    assert set(sema.list_holders(slot)) == set(tickets[1:])
    assert sema.available_slot_count(slot) == 1
    assert sema.reserve(slot, _ticket(), node="replacement", ttl=30)
    assert not sema.reserve(slot, _ticket(), node="overflow", ttl=30)


def test_release_repair_preserves_a_concurrent_reservation(
    sema: SemaphoreStore, monkeypatch
) -> None:
    slot = _slot()
    sema.set_capacity(slot, 3)
    tickets = [_ticket() for _ in range(2)]
    for ticket in tickets:
        assert sema.reserve(slot, ticket, node="worker", owner="worker", ttl=30)
    sema.etcd.delete(f"semaphores/{slot}/count")
    get_prefix = sema.etcd.client.get_prefix
    injected = False
    concurrent_ticket = _ticket()

    def reserve_during_scan(key, *args, **kwargs):
        nonlocal injected
        snapshot = list(get_prefix(key, *args, **kwargs))
        if not injected and "/holders/" in str(key):
            injected = True
            assert sema.reserve(slot, concurrent_ticket, node="concurrent", ttl=30)
        return iter(snapshot)

    monkeypatch.setattr(sema.etcd.client, "get_prefix", reserve_during_scan)

    assert sema.release(slot, tickets[0], owner="worker")

    assert injected
    assert sema.read_count(slot) == 2
    assert set(sema.list_holders(slot)) == {tickets[1], concurrent_ticket}
    assert sema.reserve(slot, _ticket(), node="replacement", ttl=30)
    assert not sema.reserve(slot, _ticket(), node="overflow", ttl=30)


@pytest.mark.parametrize("counter_value", [None, "invalid"])
def test_release_leaves_holder_intact_when_counter_repair_fails(
    sema: SemaphoreStore, monkeypatch: pytest.MonkeyPatch, counter_value: str | None
) -> None:
    slot = _slot()
    sema.set_capacity(slot, 2)
    ticket = _ticket()
    assert sema.reserve(slot, ticket, node="worker", owner="worker", ttl=30)
    count_key = f"semaphores/{slot}/count"
    if counter_value is None:
        sema.etcd.delete(count_key)
    else:
        sema.etcd.put(count_key, counter_value)
    monkeypatch.setattr(
        sema, "_reconcile_count", lambda *_args, **_kwargs: (1, False, 5)
    )

    result = sema.release_owned_result(slot, ticket, owner="worker")
    assert not result.success and result.reason == "reconcile_contention"
    assert result.retryable and result.attempts == 6
    assert result.counter_reconciled is False and not result.holder_absent
    assert sema.get_holder(slot, ticket) is not None
    assert sema.etcd.get(count_key) == counter_value


def test_release_owned_with_missing_counter(sema: SemaphoreStore):
    """
    Bug #2 fix: Test that release() handles missing counter gracefully
    while still enforcing ownership checks.
    """
    slot = _slot()
    sema.set_capacity(slot, 2)

    # Reserve with specific owner
    ticket = _ticket()
    owner = "worker-123"
    assert sema.reserve(slot, ticket, node="node1", owner=owner) is True
    assert sema.read_count(slot) == 1

    # Verify holder has correct owner
    holder = sema.get_holder(slot, ticket)
    assert holder is not None
    assert holder.owner == owner

    # Simulate counter deletion
    cnt_key = f"semaphores/{slot}/count"
    sema.etcd.delete(cnt_key)

    # Verify counter is missing but holder still exists
    assert sema.read_count(slot) == 0
    holders = sema.list_holders(slot)
    assert ticket in holders

    # The fix: release() should succeed with correct owner
    ok_rel = sema.release(slot, ticket, owner=owner)
    assert ok_rel is True

    # After release:
    # - Holder should be deleted
    # - Counter should be initialized to 0
    assert sema.read_count(slot) == 0
    holders_after = sema.list_holders(slot)
    assert ticket not in holders_after


def test_release_owned_with_missing_counter_wrong_owner(sema: SemaphoreStore):
    """
    Bug #2 fix: Test that release() still enforces ownership checks
    even when counter is missing.
    """
    slot = _slot()
    sema.set_capacity(slot, 2)

    # Reserve with specific owner
    ticket = _ticket()
    correct_owner = "worker-123"
    wrong_owner = "worker-456"
    assert sema.reserve(slot, ticket, node="node1", owner=correct_owner) is True

    # Simulate counter deletion
    cnt_key = f"semaphores/{slot}/count"
    sema.etcd.delete(cnt_key)

    # Attempt to release with wrong owner should fail
    ok_rel = sema.release(slot, ticket, owner=wrong_owner)
    assert ok_rel is False

    # Holder should still exist (not released)
    holders = sema.list_holders(slot)
    assert ticket in holders

    # Now release with correct owner should succeed
    ok_rel_correct = sema.release(slot, ticket, owner=correct_owner)
    assert ok_rel_correct is True

    # Holder should now be deleted
    holders_after = sema.list_holders(slot)
    assert ticket not in holders_after


def test_multiple_releases_with_missing_counter(sema: SemaphoreStore):
    """
    Bug #2 fix: Test that multiple holders can be released when counter is missing.
    """
    slot = _slot()
    sema.set_capacity(slot, 3)

    # Reserve multiple slots
    t1, t2, t3 = _ticket(), _ticket(), _ticket()
    assert sema.reserve(slot, t1, node="n1") is True
    assert sema.reserve(slot, t2, node="n2") is True
    assert sema.reserve(slot, t3, node="n3") is True
    assert sema.read_count(slot) == 3

    # Simulate counter deletion
    cnt_key = f"semaphores/{slot}/count"
    sema.etcd.delete(cnt_key)

    # Release all three - each should succeed
    assert sema.release(slot, t1, owner=f"n1:{t1}") is True
    assert sema.release(slot, t2, owner=f"n2:{t2}") is True
    assert sema.release(slot, t3, owner=f"n3:{t3}") is True

    # All holders should be gone
    holders_after = sema.list_holders(slot)
    assert len(holders_after) == 0
    assert sema.read_count(slot) == 0


def test_set_capacity_safe_never_below_concurrent_usage(sema):
    slot = _slot()
    sema.set_capacity(slot, 2)
    assert sema.reserve(slot, "t1", node="n1")  # used = 1

    real_get_raw = sema._get_raw
    injected = {"done": False}

    def racing_get_raw(key):
        val = real_get_raw(key)
        if key.endswith("/count") and not injected["done"]:
            injected["done"] = (
                True  # guard BEFORE reserving (reserve re-enters _get_raw)
            )
            assert sema.reserve(slot, "t2", node="n2")  # commits after the count read
        return val

    sema._get_raw = racing_get_raw
    try:
        sema.set_capacity_safe(slot, 0)
    finally:
        sema._get_raw = real_get_raw

    assert sema.read_count(slot) == 2
    assert sema.get_capacity(slot) >= 2  # old code writes 1 → capacity < used


def test_set_capacity_safe_create_path_guards_count(sema, etcd_client):
    """Create path (no capacity key yet): the count must be txn-guarded too —
    a bare put_if_absent would commit a target computed from a stale count."""
    slot = _slot()
    # count exists without a capacity key (e.g. capacity key was deleted)
    etcd_client.put(f"semaphores/{slot}/count", "5")

    real_get_raw = sema._get_raw
    injected = {"done": False}

    def racing_get_raw(key):
        val = real_get_raw(key)
        if key.endswith("/count") and not injected["done"]:
            injected["done"] = True
            # count jumps AFTER set_capacity_safe read it, BEFORE it writes
            etcd_client.put(f"semaphores/{slot}/count", "8")
        return val

    sema._get_raw = racing_get_raw
    try:
        result = sema.set_capacity_safe(slot, 3)
    finally:
        sema._get_raw = real_get_raw

    assert result >= 8  # recomputed from the fresh count
    assert sema.get_capacity(slot) >= 8  # old create path writes 5 < used 8


def test_set_capacity_safe_refuses_malformed_count(sema, etcd_client):
    slot = _slot()
    etcd_client.put(f"semaphores/{slot}/count", "not-an-int")
    with pytest.raises(RuntimeError, match="malformed count"):
        sema.set_capacity_safe(slot, 3)


def test_reconcile_concurrent_reserve_does_not_undercount(sema):
    slot = _slot()
    sema.set_capacity(slot, 3)
    assert sema.reserve(slot, "t1", node="n1")  # count = 1

    real_get_prefix = sema.etcd.client.get_prefix
    injected = {"done": False}

    def racing_get_prefix(key, *args, **kwargs):
        results = list(real_get_prefix(key, *args, **kwargs))
        kb = key if isinstance(key, bytes) else str(key).encode()
        if b"/holders/" in kb and not injected["done"]:
            injected["done"] = True
            assert sema.reserve(slot, "t2", node="n2")  # commits mid-reconcile
        return iter(results)

    sema.etcd.client.get_prefix = racing_get_prefix
    try:
        sema.reconcile(slot)
    finally:
        sema.etcd.client.get_prefix = real_get_prefix

    # old order: reconcile reads count AFTER the racing reserve (sees 2),
    # scanned holders BEFORE it (saw 1) -> CAS passes -> count clobbered to 1.
    assert sema.read_count(slot) == 2
    assert sema.reserve(slot, "t3", node="n3") is True
    assert sema.read_count(slot) == 3


def test_malformed_count_reserve_and_release_self_repair(sema, etcd_client):
    slot = _slot()
    sema.set_capacity(slot, 2)
    etcd_client.put(f"semaphores/{slot}/count", "not-an-int")

    assert sema.read_count(slot) == 0  # already tolerant today
    assert sema.reserve(slot, "t1", node="n1") is True  # ValueError today
    assert sema.read_count(slot) == 1
    assert sema.release(slot, "t1", owner="n1:t1") is True
    assert sema.read_count(slot) == 0


def test_reconcile_repairs_malformed_count(sema, etcd_client):
    slot = _slot()
    sema.set_capacity(slot, 2)
    assert sema.reserve(slot, "t1", node="n1")
    etcd_client.put(f"semaphores/{slot}/count", "not-an-int")

    assert sema.reconcile(slot) == 1  # ValueError today
    assert sema.read_count(slot) == 1


def test_fixture_cleanup_is_scoped_to_test_namespace(etcd_client):
    """Guard for the 2026-07-09 outage class: the fixture teardown
    (delete_prefix("")) must only ever range-delete the fixture's own
    namespace, and that namespace must never be the production "marie"."""
    live = EtcdClient(
        os.environ.get("ETCD_TEST_HOST", "localhost"),
        int(os.environ.get("ETCD_TEST_PORT", "2379")),
        namespace=f"marie-wipe-guard-{uuid.uuid4().hex[:8]}",
    )
    try:
        live.put("sentinel", "alive")
        etcd_client.put("victim", "x")

        # the exact teardown call the fixture performs
        etcd_client.delete_prefix("")

        assert etcd_client.get("victim") is None
        assert live.get("sentinel") is not None  # other namespaces untouched
        assert etcd_client.ns != "marie"
    finally:
        live.delete_prefix("")
        live.close()


def test_scan_raises_typed_error_when_channel_closed(sema):
    from marie.state.semaphore_store import EtcdStoreUnavailable

    def _boom(_prefix):
        raise ValueError("Cannot invoke RPC on closed channel!")

    sema.etcd.client.get_prefix = _boom
    try:
        with pytest.raises(EtcdStoreUnavailable):
            sema.list_slot_types()
        with pytest.raises(EtcdStoreUnavailable):
            sema.capacities_all()
        with pytest.raises(EtcdStoreUnavailable):
            sema.snapshot_all()
    finally:
        del sema.etcd.client.get_prefix


def test_scan_raises_typed_error_on_connection_failed(sema):
    """etcd3's own _manage_grpc_errors translates a real outage (server down)
    into etcd3.exceptions.ConnectionFailedError before it ever reaches
    _scan_prefixes as a grpc.RpcError — the helper must still classify it."""
    import etcd3.exceptions

    from marie.state.semaphore_store import EtcdStoreUnavailable

    def _boom(**kwargs):
        raise etcd3.exceptions.ConnectionFailedError()

    sema.etcd.client.transaction = _boom
    try:
        with pytest.raises(EtcdStoreUnavailable):
            sema.available_count_all()
    finally:
        del sema.etcd.client.transaction


def test_scan_raises_typed_error_on_connection_timeout(sema):
    """Same as above for the paused-etcd/DEADLINE_EXCEEDED case, which etcd3
    translates into ConnectionTimeoutError before _scan_prefixes sees it."""
    import etcd3.exceptions

    from marie.state.semaphore_store import EtcdStoreUnavailable

    def _boom(**kwargs):
        raise etcd3.exceptions.ConnectionTimeoutError()

    sema.etcd.client.transaction = _boom
    try:
        with pytest.raises(EtcdStoreUnavailable):
            sema.available_count_all()
    finally:
        del sema.etcd.client.transaction


def test_scan_typed_error_covers_both_closed_channel_phrasings(sema, monkeypatch):
    from marie.state.semaphore_store import EtcdStoreUnavailable

    for msg in (
        "Cannot invoke RPC on closed channel!",
        "Cannot invoke RPC: Channel closed!",
    ):

        def _boom(_msg=msg, **kwargs):
            raise ValueError(_msg)

        monkeypatch.setattr(sema.etcd.client, "transaction", _boom, raising=False)
        with pytest.raises(EtcdStoreUnavailable):
            sema.available_count_all()
        monkeypatch.undo()
        del sema.etcd.client.transaction
