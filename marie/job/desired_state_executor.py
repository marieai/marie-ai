import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Optional, TypeVar

from marie.state.state_store import DesiredDoc, DesiredStore

_T = TypeVar("_T")


class DesiredStateExecutor:
    def __init__(
        self,
        store: DesiredStore,
        *,
        max_workers: int = 16,
        max_pending: int = 128,
    ) -> None:
        if max_workers <= 0:
            raise ValueError("max_workers must be greater than zero")
        if max_pending <= 0:
            raise ValueError("max_pending must be greater than zero")

        self._store = store
        self._slots = asyncio.Semaphore(max_pending)
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="desired-state",
        )
        self._closed = False

    async def schedule_new_epoch(
        self,
        node: str,
        deployment: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> DesiredDoc:
        return await self._submit(
            lambda: self._store.schedule_new_epoch(node, deployment, params)
        )

    async def prepare_target(self, node: str, deployment: str) -> int:
        """Make the deployment visible before a direct RPC can reach the worker."""
        desired = await self._submit(
            lambda: self._store.ensure_scheduled(node, deployment)
        )
        return desired.epoch

    async def record_claim(
        self, node: str, deployment: str, epoch: int, job_id: str
    ) -> DesiredDoc | None:
        """Attach the job only after adoption, keeping the epoch the worker claimed."""
        return await self._submit(
            lambda: self._store.update_params(
                node,
                deployment,
                lambda params: {**params, "job_id": job_id},
                expected_epoch=epoch,
            )
        )

    async def _submit(self, operation: Callable[[], _T]) -> _T:
        if self._closed:
            raise RuntimeError("Desired-state executor is closed")

        await self._slots.acquire()
        if self._closed:
            self._slots.release()
            raise RuntimeError("Desired-state executor is closed")

        loop = asyncio.get_running_loop()
        try:
            future = loop.run_in_executor(self._executor, operation)
        except Exception:
            self._slots.release()
            raise

        future.add_done_callback(lambda _: self._slots.release())
        return await asyncio.shield(future)

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
