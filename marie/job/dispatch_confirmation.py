import asyncio
from typing import Callable, NamedTuple


class InactiveRunAttempt(RuntimeError):
    """PostgreSQL fenced worker admission for an expired or superseded lease."""


class WorkerAttemptAlreadyRunning(RuntimeError):
    """Another worker has already admitted this exact run attempt."""


class DispatchRejected(RuntimeError):
    """The attempt stopped before an executor RPC could start."""


class DispatchUnresolved(RuntimeError):
    """The handoff escaped the waiter and may still reach a worker."""


class DispatchConfirmation(asyncio.Event):
    """One scheduler attempt's signal, shared with its detached supervisor."""

    def __init__(self) -> None:
        super().__init__()
        self.handed_off = False
        self.send_detached = False
        self.rejection: DispatchRejected | None = None

    def reject(self, reason: str) -> None:
        if not self.is_set():
            self.rejection = DispatchRejected(reason)
            self.set()

    async def admitted(self) -> None:
        await self.wait()
        if self.rejection is not None:
            raise self.rejection


class DispatchCallbacks(NamedTuple):
    """The scheduler's pre-send callback must finish before starting the RPC."""

    before_send: Callable
    after_send: Callable | None
    on_failure: Callable
