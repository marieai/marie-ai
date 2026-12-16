import asyncio
from collections import defaultdict
from itertools import count
from typing import AsyncIterator, Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse

from docarray import DocList
from marie.instrumentation.context import using_attributes

from marie.api import ASSET_PAYLOAD_KEYS, AssetKeyDoc, parse_payload_to_docs
from marie.constants import __default_endpoint__
from marie.excepts import ExecutorError, InternalNetworkError
from marie.job.common import RUNTIME_PARAMETER_KEYS, JobInfo, JobStatus
from marie.job.dispatch_confirmation import DispatchCallbacks, DispatchRejected
from marie.job.job_distributor import DocumentArray, JobDistributor, SendCb
from marie.logging_core.logger import MarieLogger
from marie.serve.runtimes.gateway.streamer import GatewayStreamer
from marie.types_core.request.data import DataRequest, Request


class GatewayJobDistributor(JobDistributor):
    def __init__(
        self,
        gateway_streamer: Optional[GatewayStreamer] = None,
        deployment_nodes: Optional[Dict[str, List]] = None,
        logger: Optional[MarieLogger] = None,
        ready_event: Optional[asyncio.Event] = None,
    ):
        """
        GatewayJobDistributor constructor.
        :param gateway_streamer: GatewayStreamer instance to be used to send the jobs to executors.
        :param deployment_nodes: Optional dictionary with the nodes that are going to be used in the graph. If not provided, the graph will be built using the executor_addresses.
        :param logger: Optional logger to be used by the GatewayJobDistributor.
        :param ready_event: Retained for compatibility with existing callers.
        """
        self.logger = logger or MarieLogger(self.__class__.__name__)
        self.streamer = gateway_streamer
        self.deployment_nodes = deployment_nodes or {}
        self._inflight: dict[tuple[str, str | None], asyncio.Task] = {}
        self._latest_attempt: dict[str, str | None] = {}
        self._probes: dict[str, asyncio.Task] = {}
        self._worker_order = defaultdict(count)

    def _validate_preconditions(
        self, submission_id: str, job_info: JobInfo, send_callback: Optional[SendCb]
    ):
        if job_info.status != JobStatus.PENDING:
            raise RuntimeError(
                f"Job {submission_id} not in PENDING state (is {job_info.status})."
            )
        if self.streamer is None:
            raise RuntimeError("Gateway streamer is not initialized")
        if self.deployment_nodes is None:
            raise RuntimeError("Deployment nodes are not initialized")
        if send_callback is None:
            raise ValueError("send_callback must be provided")
        if (
            isinstance(send_callback, DispatchCallbacks)
            and send_callback.admission is None
        ):
            raise DispatchRejected("Missing scheduler admission")

    async def _build_payload(
        self, submission_id: str, job_info: JobInfo, *, preserve_reference: bool = False
    ) -> tuple[dict, AssetKeyDoc | None]:
        # The parser removes the datasource key. Keep retry metadata independent.
        metadata = dict(job_info.metadata.get("metadata", {}))
        if any(key in metadata for key in ASSET_PAYLOAD_KEYS):
            if preserve_reference:
                keys = metadata.keys() & set(ASSET_PAYLOAD_KEYS)
                if keys not in ({"uri"}, {"srcUrl"}):
                    raise ValueError(
                        "Claimed delivery requires a single asset reference"
                    )
                asset_parameters, asset_doc = await parse_payload_to_docs(
                    metadata, clear_payload=False
                )
            else:
                asset_parameters, asset_doc = await parse_payload_to_docs(metadata)
        else:
            asset_parameters, asset_doc = {}, None
        parameters = {
            key: value
            for key, value in metadata.items()
            if key not in ASSET_PAYLOAD_KEYS and key not in RUNTIME_PARAMETER_KEYS
        }
        parameters.update(asset_parameters)
        if asset_doc is not None:
            parameters["uri"] = asset_doc.asset_key
        parameters["job_id"] = submission_id
        parameters["payload"] = metadata

        # Runtime identity comes from the scheduler envelope.
        for key in RUNTIME_PARAMETER_KEYS - {'job_id', 'payload', '__results__'}:
            if key in job_info.metadata:
                parameters[key] = job_info.metadata[key]

        return parameters, asset_doc

    def _resolve_endpoint(self, submission_id: str, entrypoint: str):
        # returns (target_executor, endpoint)
        # split out “executor://path” if present
        if "://" in entrypoint:
            target, ep = entrypoint.split("://", 1)
        else:
            target, ep = None, entrypoint
        if not ep.startswith("/"):
            ep = "/" + ep

        found = False
        for exec_name, nodes in self.deployment_nodes.items():
            if target and exec_name != target:
                continue
            for node in nodes:
                if node["endpoint"] == ep:
                    found = True
                    break
            if not found:
                for node in nodes:
                    if node["endpoint"] == __default_endpoint__:
                        ep = __default_endpoint__
                        found = True
                        break
            if found:
                return exec_name, ep

        avail = [
            f"{e}:{n['endpoint']}"
            for e, nl in self.deployment_nodes.items()
            for n in nl
        ]
        raise RuntimeError(
            f"[{submission_id}] Invalid entrypoint {ep} for executor {target}. "
            f"Available: {avail}"
        )

    def _resolve_session_id(self, submission_id: str, job_info: JobInfo) -> str:
        """Resolve the OTel session ID: prefer dag_id, fall back to submission_id."""
        if job_info.metadata and "dag_id" in job_info.metadata:
            return job_info.metadata["dag_id"]
        return submission_id

    async def send(
        self,
        submission_id: str,
        job_info: JobInfo,
        send_callback: Optional[SendCb] = None,
    ) -> DataRequest:
        try:
            self._validate_preconditions(submission_id, job_info, send_callback)

            target_exec, endpoint = self._resolve_endpoint(
                submission_id, job_info.entrypoint
            )
            nodes = [
                n
                for n in self.deployment_nodes[target_exec]
                if n["endpoint"] == endpoint
            ]
            admission = (
                send_callback.admission
                if isinstance(send_callback, DispatchCallbacks)
                else None
            )

            def uses_claim(node: dict) -> bool:
                return bool(
                    node.get("requires_claim")
                    or (
                        admission
                        and admission.requires_claim
                        and node.get("supports_claim")
                    )
                )

            protocols = {uses_claim(n) for n in nodes}
            if len(protocols) != 1:
                # Only scheduler-required claims can bypass ordinary load balancing.
                # Never use a leaf with conflicting discovery records.
                if not nodes or not admission or not admission.requires_claim:
                    raise DispatchRejected("Mixed worker admission protocols")
                by_address: dict[str, bool] = {}
                for node in nodes:
                    address = node.get("address") or ""
                    leaf = (urlparse(address).netloc or address).lower()
                    protocol = uses_claim(node)
                    if not leaf or by_address.setdefault(leaf, protocol) != protocol:
                        raise DispatchRejected("Mixed worker admission protocols")
                nodes = [n for n in nodes if uses_claim(n)]
            claimed = True in protocols
            if claimed:
                if not isinstance(send_callback, DispatchCallbacks):
                    raise DispatchRejected("Scheduled worker admission required")
                if job_info.entrypoint != f"{target_exec}://{endpoint.lstrip('/')}":
                    raise DispatchRejected(
                        "Claimed delivery requires an exact endpoint"
                    )
            elif admission and admission.requires_claim:
                if any(n.get("supports_claim") is False for n in nodes):
                    raise DispatchRejected(
                        "Worker sandbox unavailable. Check the installed release, "
                        "node identity and scheduler store on the worker."
                    )
                raise DispatchRejected("Job requires a claim-capable worker")
            parameters, asset_doc = await self._build_payload(
                submission_id, job_info, preserve_reference=claimed
            )

            # build the DataRequest
            request = DataRequest()
            request.document_array_cls = DocList[AssetKeyDoc]()
            request.header.exec_endpoint = endpoint
            if target_exec:
                request.header.target_executor = target_exec
            request.parameters = parameters
            request.data.docs = DocList[AssetKeyDoc](
                [asset_doc] if asset_doc is not None else []
            )

            session_id = self._resolve_session_id(submission_id, job_info)
            self.logger.debug(
                f"[{submission_id}] Publishing job via single-send (session={session_id})"
            )
        except Exception as error:
            if isinstance(send_callback, DispatchCallbacks):
                raise DispatchRejected(f"prepare_request: {error}") from error
            raise

        if claimed:
            from marie.job.attempt_dispatch import dispatch

            return await dispatch(
                request,
                nodes,
                send_callback,
                probes=self._probes,
                start=next(self._worker_order[target_exec]),
            )

        with using_attributes(session_id=session_id):
            return await self.streamer.process_single_data(
                request=request,
                send_callback=send_callback,
            )

    async def send_stream(
        self,
        submission_id: str,
        job_info: JobInfo,
        send_callback: Optional[SendCb] = None,
    ) -> AsyncIterator[Tuple[Union[DocumentArray, "Request"], ExecutorError]]:
        self._validate_preconditions(submission_id, job_info, send_callback)

        target_exec, endpoint = self._resolve_endpoint(
            submission_id, job_info.entrypoint
        )
        if any(
            n.get("requires_claim")
            for n in self.deployment_nodes[target_exec]
            if n["endpoint"] == endpoint
        ) or (
            isinstance(send_callback, DispatchCallbacks)
            and send_callback.admission
            and send_callback.admission.requires_claim
        ):
            raise DispatchRejected("Claimed delivery requires a single request")
        parameters, asset_doc = await self._build_payload(submission_id, job_info)

        session_id = self._resolve_session_id(submission_id, job_info)
        self.logger.info(
            f"[{submission_id}] Publishing job via stream_send (session={session_id})"
        )
        docs = DocList[AssetKeyDoc]([asset_doc] if asset_doc is not None else [])

        with using_attributes(session_id=session_id):
            try:
                async for item, err in self.streamer.stream_docs(
                    docs=docs,
                    return_results=False,
                    exec_endpoint=endpoint,
                    target_executor=target_exec,
                    parameters=parameters,
                    request_id=submission_id,
                    send_callback=send_callback,
                ):
                    self.logger.info(
                        f"[{submission_id}] Stream send job published successfully"
                    )
                    yield item, err

            except InternalNetworkError as err:
                self.logger.error(f"Stream send failed ({err.code()}): {err.details()}")
                raise

    async def send_nowait(
        self,
        submission_id: str,
        job_info: JobInfo,
        send_callback: SendCb,
        *,
        wait_for_ack: float = 0.0,
    ) -> asyncio.Task:
        """Schedule delivery immediately. The callback reports acknowledgement."""
        attempt_id = (job_info.metadata or {}).get("run_attempt_id")
        key = (submission_id, attempt_id)
        existing = self._inflight.get(key)
        if attempt_id is not None and existing is not None and not existing.done():
            return existing
        task = asyncio.create_task(
            self.send(
                submission_id=submission_id,
                job_info=job_info,
                send_callback=send_callback,
            ),
            name=f"job:{submission_id}",
        )
        self._inflight[key] = task
        self._latest_attempt[submission_id] = attempt_id

        def _done(t: asyncio.Task):
            if self._inflight.get(key) is t:
                del self._inflight[key]
                if self._latest_attempt.get(submission_id) == attempt_id:
                    self._latest_attempt.pop(submission_id, None)
            if t.cancelled():
                self.logger.warning("Job task cancelled for %s", submission_id)
                return
            exc = t.exception()
            if exc:
                self.logger.error("Job task crashed for %s: %s", submission_id, exc)

        task.add_done_callback(_done)

        return task

    async def wait_for_result(
        self,
        submission_id: str,
        *,
        timeout: Optional[float] = None,
        run_attempt_id: str | None = None,
    ) -> DataRequest:
        task = self._inflight.get(
            (submission_id, run_attempt_id or self._latest_attempt.get(submission_id))
        )
        if not task:
            raise RuntimeError(f"No inflight job for {submission_id}")
        return await asyncio.wait_for(task, timeout=timeout)

    def cancel_job(
        self, submission_id: str, *, run_attempt_id: str | None = None
    ) -> bool:
        t = self._inflight.get(
            (submission_id, run_attempt_id or self._latest_attempt.get(submission_id))
        )
        if not t:
            return False
        t.cancel()
        return True

    async def close(self):
        self.logger.debug("Closing GatewayJobDistributor")
        await self.streamer.close()
