import asyncio
from typing import Awaitable, Callable, NamedTuple
from uuid import UUID


class InactiveRunAttempt(RuntimeError):
    """PostgreSQL fenced worker admission for an expired or superseded lease."""


class WorkerAttemptAlreadyRunning(RuntimeError):
    """Another worker has already admitted this exact run attempt."""


class DispatchRejected(RuntimeError):
    """The attempt stopped before an executor RPC could start."""


class DispatchUnresolved(RuntimeError):
    """The handoff escaped the waiter and may still reach a worker."""


class DispatchAdmission(NamedTuple):
    """Scheduler authority bound to a single job, owner and run attempt."""

    requires_claim: bool
    reserve: Callable[[int, UUID | None, str], Awaitable[bool]]


class DispatchConfirmation(asyncio.Event):
    """One scheduler attempt's signal, shared with its detached supervisor."""

    def __init__(self) -> None:
        super().__init__()
        self.admission: DispatchAdmission | None = None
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
    """Confirm ordinary delivery before send and claimed delivery only after adoption."""

    before_send: Callable
    after_send: Callable | None
    on_failure: Callable
    admission: DispatchAdmission | None = None
    prepare_target: Callable[[str, str], Awaitable[int]] | None = None
