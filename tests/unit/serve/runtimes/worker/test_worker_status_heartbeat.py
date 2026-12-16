import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from grpc_health.v1.health_pb2 import HealthCheckResponse

from marie.serve.discovery.base import ConnectionState
from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler


@pytest.mark.asyncio
@pytest.mark.parametrize("returned_error", [False, True])
async def test_failed_job_metadata_omits_diagnostics_by_default(
    monkeypatch, returned_error: bool
) -> None:
    monkeypatch.delenv("MARIE_SILENCE_EXCEPTIONS", raising=False)
    handler = object.__new__(WorkerRequestHandler)
    handler.logger = MagicMock()
    handler._deployment = "annotator_llm"
    handler.is_dry_run = MagicMock(return_value=False)
    handler._sem_untrack = MagicMock(return_value=None)
    handler._request_attributes = MagicMock(return_value={})
    handler._schedule_deployment_ready_after_terminal = MagicMock()
    handler._job_info_client = SimpleNamespace(put_status=AsyncMock())

    try:
        raise RuntimeError("request failed")
    except RuntimeError as error:
        await handler._record_failed_job(
            "job-1",
            [],
            None if returned_error else error,
            {},
            return_data={
                "error_details": {
                    "type": "RuntimeError",
                    "message": "request failed",
                    "filename": "/internal/worker/task.py",
                    "traceback": "internal traceback",
                    "cause": {"message": "internal downstream details"},
                }
            },
        )

    handler._job_info_client.put_status.assert_awaited_once()
    runtime_env = handler._job_info_client.put_status.call_args.kwargs[
        "jobinfo_replace_kwargs"
    ]["runtime_env"]
    assert set(runtime_env["error"]) == {
        "type",
        "message",
        "filename",
        "name",
        "line_no",
    }
    assert "/internal/" not in runtime_env["error"]["filename"]


def test_worker_status_updates_include_executor_details() -> None:
    handler = object.__new__(WorkerRequestHandler)
    handler._node = "worker-1:5000"
    handler._deployment = "annotator_llm"
    handler._worker_id = "annotator_llm/rep-0@worker-1:5000"
    handler._status_store = MagicMock()
    handler._status_store.set_not_serving.return_value = True
    handler._status_store.set_serving.return_value = True
    details = {"feature": {"mode": "enabled"}}
    handler._executor = SimpleNamespace(
        deployment_status_details=MagicMock(return_value=details)
    )
    handler._claim_and_mark = MagicMock(
        side_effect=lambda **kwargs: kwargs["final_apply"](7)
    )

    assert handler._claim_and_mark_ready() is True
    handler._status_store.set_not_serving.assert_called_once_with(
        handler._node,
        handler._deployment,
        handler._worker_id,
        details=details,
        epoch=7,
    )

    assert handler._claim_and_mark_serving() is True
    handler._status_store.set_serving.assert_called_once_with(
        handler._node,
        handler._deployment,
        handler._worker_id,
        details=details,
        epoch=7,
    )
    assert handler._executor.deployment_status_details.call_count == 2


@pytest.mark.parametrize(
    ("transition", "status_method"),
    [
        ("_claim_and_mark_ready", "set_not_serving"),
        ("_claim_and_mark_serving", "set_serving"),
    ],
)
def test_worker_status_transition_survives_executor_metadata_failure(
    transition: str, status_method: str
) -> None:
    handler = object.__new__(WorkerRequestHandler)
    handler.logger = MagicMock()
    handler._node = "worker-1:5000"
    handler._deployment = "annotator_llm"
    handler._worker_id = "annotator_llm/rep-0@worker-1:5000"
    handler._desired_store = MagicMock()
    handler._desired_store.get.return_value = SimpleNamespace(
        phase="SCHEDULED", epoch=1
    )
    handler._status_store = MagicMock()
    handler._status_store.claim.return_value = True
    getattr(handler._status_store, status_method).return_value = True
    handler._status_epoch = None
    handler._status_epoch_lock = threading.Lock()
    handler._executor = SimpleNamespace(
        deployment_status_details=MagicMock(side_effect=RuntimeError("metadata failed"))
    )

    assert getattr(handler, transition)() is True
    getattr(handler._status_store, status_method).assert_called_once_with(
        handler._node,
        handler._deployment,
        handler._worker_id,
        details={},
        epoch=1,
    )


def _handler(connection_state: ConnectionState) -> WorkerRequestHandler:
    handler = object.__new__(WorkerRequestHandler)
    handler.logger = MagicMock()
    handler._node = "worker-1:5000"
    handler._deployment = "mock_executor"
    handler._worker_id = "mock_executor/rep-0@worker-1:5000"
    handler._status_epoch = 1
    handler._status_epoch_lock = threading.Lock()
    handler._worker_state = HealthCheckResponse.ServingStatus.NOT_SERVING
    handler._lease_reacquire_lock = threading.Lock()
    handler._etcd_client = MagicMock()
    handler._etcd_client.get_connection_state.return_value = connection_state
    handler._desired_store = MagicMock()
    handler._desired_store.get.return_value = SimpleNamespace(phase="SCHEDULED")
    handler._status_store = MagicMock()
    handler._status_store.read.return_value = None
    handler._status_lease_cache = MagicMock()
    handler._claim_and_mark_ready = MagicMock(return_value=True)
    handler._claim_and_mark_serving = MagicMock(return_value=True)
    handler._sem_renew_all_if_due = MagicMock()
    handler._status_hb_stop = threading.Event()
    handler._hb_supervisor_stop = threading.Event()
    handler._status_hb_thread = None
    handler._heartbeat_time = 60.0
    handler._base_heartbeat = 60.0
    handler._status_heartbeat_write_interval = 10.0
    handler._last_status_heartbeat_write = 0.0
    return handler


def test_missing_desired_state_is_distinct_from_an_ownership_conflict() -> None:
    handler = _handler(ConnectionState.CONNECTED)
    handler._desired_store.get.return_value = None
    assert not WorkerRequestHandler._claim_and_mark_ready(handler)
    handler.logger.warning.assert_not_called()
    assert not WorkerRequestHandler._claim_and_mark_serving(handler)
    handler._status_store.claim.assert_not_called()
    handler.logger.warning.assert_called_once()
    assert "missing desired state" in handler.logger.warning.call_args.args[0]

    handler._desired_store.get.return_value = SimpleNamespace(phase="SCHEDULED", epoch=2)
    handler._status_store.claim.return_value = False
    handler._status_store.read.return_value = SimpleNamespace(owner="other", epoch=3)
    assert not WorkerRequestHandler._claim_and_mark_serving(handler)
    handler._status_store.set_serving.assert_not_called()
    message = handler.logger.warning.call_args.args[0]
    assert "desired_epoch=2 owner=other status_epoch=3" in message


def test_stale_heartbeat_does_not_reclaim_a_newer_epoch() -> None:
    handler = _handler(ConnectionState.CONNECTED)
    handler._desired_store.get.return_value = SimpleNamespace(
        phase="SCHEDULED", epoch=2
    )
    handler._status_store.read.return_value = SimpleNamespace(
        owner=handler._worker_id, epoch=2
    )
    handler._status_store.heartbeat.return_value = False

    assert handler._status_heartbeat_once() is False

    assert handler._status_store.heartbeat.call_args.kwargs["epoch"] == 1
    handler._claim_and_mark_ready.assert_not_called()
    handler._claim_and_mark_serving.assert_not_called()
    assert handler._status_epoch == 1


def test_heartbeat_without_a_claim_recovers_before_writing() -> None:
    handler = _handler(ConnectionState.CONNECTED)
    handler._status_epoch = None

    assert handler._status_heartbeat_once() is True

    handler._status_store.heartbeat.assert_not_called()
    handler._claim_and_mark_ready.assert_called_once_with()


@pytest.mark.parametrize("applied", [False, True])
def test_status_transition_uses_the_captured_claim_epoch(applied: bool) -> None:
    handler = _handler(ConnectionState.CONNECTED)
    handler._desired_store.get.return_value = SimpleNamespace(
        phase="SCHEDULED", epoch=2
    )
    handler._status_store.claim.return_value = True

    def concurrent_transition() -> dict:
        handler._status_epoch = 3
        return {}

    handler._executor = SimpleNamespace(
        deployment_status_details=MagicMock(side_effect=concurrent_transition)
    )
    handler._status_store.set_serving.return_value = applied

    assert WorkerRequestHandler._claim_and_mark_serving(handler) is applied

    assert handler._status_store.set_serving.call_args.kwargs["epoch"] == 2
    assert handler._status_epoch == 3


def test_reconnect_invalidates_status_lease_before_reclaim() -> None:
    handler = _handler(ConnectionState.CONNECTED)
    calls: list[str] = []
    handler._status_lease_cache.invalidate.side_effect = lambda _key: calls.append(
        "invalidate"
    )
    handler._claim_and_mark_ready.side_effect = lambda: calls.append("reclaim") or True

    handler._on_etcd_connected(SimpleNamespace())

    assert calls == ["invalidate", "reclaim"]


def test_disconnect_invalidates_status_lease() -> None:
    handler = _handler(ConnectionState.DISCONNECTED)

    handler._on_etcd_disconnected(SimpleNamespace(error=RuntimeError("offline")))

    handler._status_lease_cache.invalidate.assert_called_once_with(
        f"{handler._node}/{handler._deployment}"
    )


def test_status_lease_invalidation_forces_next_timestamp_write() -> None:
    handler = _handler(ConnectionState.CONNECTED)
    handler._last_status_heartbeat_write = 100.0

    handler._status_lease_invalidator()

    assert handler._last_status_heartbeat_write == 0.0


def test_reconnect_does_not_log_success_when_reclaim_is_rejected() -> None:
    handler = _handler(ConnectionState.CONNECTED)
    handler._claim_and_mark_ready.return_value = False

    handler._on_etcd_connected(SimpleNamespace())

    success_messages = [
        call.args[0]
        for call in handler.logger.info.call_args_list
        if call.args and "Re-claimed status" in call.args[0]
    ]
    assert success_messages == []


def test_reconnect_without_desired_state_is_dormant() -> None:
    handler = _handler(ConnectionState.CONNECTED)
    handler._desired_store.get.return_value = None

    handler._on_etcd_connected(SimpleNamespace())

    handler.logger.warning.assert_not_called()
    handler._claim_and_mark_ready.assert_not_called()
    success_messages = [
        call.args[0]
        for call in handler.logger.info.call_args_list
        if call.args and "Re-claimed status" in call.args[0]
    ]
    assert success_messages == []


@pytest.mark.parametrize(
    "connection_state",
    [
        ConnectionState.DISCONNECTED,
        ConnectionState.RECONNECTING,
        ConnectionState.FAILED,
    ],
)
def test_disconnected_worker_skips_status_heartbeat_and_reclaim(
    connection_state: ConnectionState,
) -> None:
    handler = _handler(connection_state)

    assert handler._status_heartbeat_once() is None
    handler._status_store.heartbeat.assert_not_called()
    handler._claim_and_mark_ready.assert_not_called()
    handler._claim_and_mark_serving.assert_not_called()
    handler._sem_renew_all_if_due.assert_not_called()


def test_missing_status_is_reclaimed_after_connectivity_returns() -> None:
    handler = _handler(ConnectionState.DISCONNECTED)

    assert handler._status_heartbeat_once() is None

    handler._etcd_client.get_connection_state.return_value = ConnectionState.CONNECTED
    handler._status_store.heartbeat.return_value = False

    assert handler._status_heartbeat_once() is True
    handler._status_store.heartbeat.assert_called_once_with(
        handler._node,
        handler._deployment,
        handler._worker_id,
        persist_timestamp=True,
        epoch=1,
    )
    handler._claim_and_mark_ready.assert_called_once_with()
    handler._sem_renew_all_if_due.assert_called_once_with()


def test_status_heartbeat_skips_redundant_timestamp_write(monkeypatch) -> None:
    handler = _handler(ConnectionState.CONNECTED)
    handler._last_status_heartbeat_write = 100.0
    handler._status_store.heartbeat.return_value = True
    monkeypatch.setattr(
        "marie.serve.runtimes.worker.request_handling.time.monotonic", lambda: 105.0
    )

    assert handler._status_heartbeat_once() is True

    handler._status_store.heartbeat.assert_called_once_with(
        handler._node,
        handler._deployment,
        handler._worker_id,
        persist_timestamp=False,
        epoch=1,
    )
    assert handler._last_status_heartbeat_write == 100.0
    handler._sem_renew_all_if_due.assert_called_once_with()


def test_status_heartbeat_persists_after_write_interval(monkeypatch) -> None:
    handler = _handler(ConnectionState.CONNECTED)
    handler._last_status_heartbeat_write = 100.0
    handler._status_store.heartbeat.return_value = True
    monkeypatch.setattr(
        "marie.serve.runtimes.worker.request_handling.time.monotonic", lambda: 111.0
    )

    assert handler._status_heartbeat_once() is True

    handler._status_store.heartbeat.assert_called_once_with(
        handler._node,
        handler._deployment,
        handler._worker_id,
        persist_timestamp=True,
        epoch=1,
    )
    assert handler._last_status_heartbeat_write == 111.0


def test_failed_persisted_heartbeat_does_not_advance_write_time(
    monkeypatch,
) -> None:
    handler = _handler(ConnectionState.CONNECTED)
    handler._last_status_heartbeat_write = 100.0
    handler._status_store.heartbeat.return_value = False
    monkeypatch.setattr(
        "marie.serve.runtimes.worker.request_handling.time.monotonic", lambda: 111.0
    )

    assert handler._status_heartbeat_once() is True

    assert handler._last_status_heartbeat_write == 100.0
    handler._claim_and_mark_ready.assert_called_once_with()


def test_missing_status_without_desired_state_is_dormant() -> None:
    handler = _handler(ConnectionState.CONNECTED)
    handler._desired_store.get.return_value = None
    handler._status_store.heartbeat.return_value = False

    assert handler._status_heartbeat_once() is None
    handler._claim_and_mark_ready.assert_not_called()
    handler._claim_and_mark_serving.assert_not_called()
    handler._sem_renew_all_if_due.assert_called_once_with()


def test_status_reclaim_is_skipped_if_connection_drops_during_heartbeat() -> None:
    handler = _handler(ConnectionState.CONNECTED)

    def disconnect_during_heartbeat(*_args, **_kwargs) -> bool:
        handler._etcd_client.get_connection_state.return_value = (
            ConnectionState.DISCONNECTED
        )
        return False

    handler._status_store.heartbeat.side_effect = disconnect_during_heartbeat

    assert handler._status_heartbeat_once() is None
    handler._claim_and_mark_ready.assert_not_called()
    handler._sem_renew_all_if_due.assert_not_called()


def test_shutdown_interrupts_heartbeat_wait() -> None:
    handler = _handler(ConnectionState.CONNECTED)

    handler.setup_heartbeat()
    assert handler._status_hb_thread is not None
    assert handler._status_hb_thread.is_alive()

    handler.shutdown_heartbeat()

    assert not handler._status_hb_thread.is_alive()


def test_shutdown_suppresses_in_flight_recovery_error() -> None:
    handler = _handler(ConnectionState.CONNECTED)
    recovery_started = threading.Event()

    def fail_during_shutdown(*_args) -> bool:
        recovery_started.set()
        assert handler._hb_supervisor_stop.wait(timeout=1.0)
        raise ValueError("Cannot invoke RPC: Channel closed!")

    handler._heartbeat_time = 0.01
    handler._status_store.heartbeat.side_effect = RuntimeError(
        "requested lease not found"
    )
    handler._desired_store.get.side_effect = fail_during_shutdown
    handler.setup_heartbeat()
    assert recovery_started.wait(timeout=1.0)

    handler.shutdown_heartbeat()

    assert not handler._status_hb_thread.is_alive()
    handler.logger.warning.assert_not_called()
    handler.logger.error.assert_not_called()
