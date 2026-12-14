import asyncio
import functools
import time
from typing import (
    TYPE_CHECKING,
    AsyncGenerator,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import grpc
from grpc.aio import AioRpcError
from marie.engine.circuit_breaker import CircuitBreakerConfig

from marie.constants import __default_endpoint__
from marie.enums import PollingType
from marie.excepts import EstablishGrpcConnectionError, InternalNetworkError
from marie.job.dispatch_confirmation import DispatchCallbacks, DispatchRejected
from marie.logging_core.logger import MarieLogger
from marie.proto import jina_pb2
from marie.serve.networking.balancer.load_balancer import ConnectionLease, LoadBalancer
from marie.serve.networking.connection_pool_map import _ConnectionPoolMap
from marie.serve.networking.connection_stub import create_async_channel_stub
from marie.serve.networking.instrumentation import _NetworkingHistograms
from marie.serve.networking.replica_list import _ReplicaList
from marie.serve.networking.utils import DEFAULT_MINIMUM_RETRIES
from marie.types_core.request import Request
from marie.types_core.request.data import SingleDocumentRequest

if TYPE_CHECKING:  # pragma: no cover
    from grpc.aio._interceptor import ClientInterceptor
    from opentelemetry.instrumentation.grpc._client import (
        OpenTelemetryClientInterceptor,
    )
    from opentelemetry.metrics import Meter

import asyncio
import inspect

default_endpoints_proto = jina_pb2.EndpointsProto()
default_endpoints_proto.endpoints.extend([__default_endpoint__])


class GrpcConnectionPool:
    """
    Manages a list of grpc connections.

    :param logger: the logger to use
    :param compression: The compression algorithm to be used by this GRPCConnectionPool when sending data to GRPC
    """

    K8S_PORT_USES_AFTER = 8079
    K8S_PORT_USES_BEFORE = 8078
    K8S_PORT = 8080
    K8S_PORT_MONITORING = 9090

    def __init__(
        self,
        runtime_name,
        logger: Optional[MarieLogger] = None,
        compression: Optional[str] = None,
        meter: Optional["Meter"] = None,
        aio_tracing_client_interceptors: Optional[Sequence["ClientInterceptor"]] = None,
        tracing_client_interceptor: Optional["OpenTelemetryClientInterceptor"] = None,
        channel_options: Optional[list] = None,
        load_balancer_type: Optional[str] = "round_robin",
        circuit_breaker_config: Optional[CircuitBreakerConfig] = None,
    ):
        self._logger = logger or MarieLogger(self.__class__.__name__)
        self.channel_options = channel_options

        self.compression = (
            getattr(grpc.Compression, compression)
            if compression
            else grpc.Compression.NoCompression
        )

        if meter:
            self._histograms = _NetworkingHistograms(
                sending_requests_time_metrics=meter.create_histogram(
                    name="marie_sending_request_seconds",
                    unit="s",
                    description="Time spent between sending a request to the Executor/Head and receiving the response",
                ),
                received_response_bytes=meter.create_histogram(
                    name="marie_received_response_bytes",
                    unit="By",
                    description="Size in bytes of the response returned from the Head/Executor",
                ),
                send_requests_bytes_metrics=meter.create_histogram(
                    name="marie_sent_request_bytes",
                    unit="By",
                    description="Size in bytes of the request sent to the Head/Executor",
                ),
                histogram_metric_labels={"runtime_name": runtime_name},
            )
        else:
            self._histograms = _NetworkingHistograms()

        self.aio_tracing_client_interceptors = aio_tracing_client_interceptors
        self.tracing_client_interceptor = tracing_client_interceptor
        self._connections = _ConnectionPoolMap(
            runtime_name=runtime_name,
            logger=self._logger,
            histograms=self._histograms,
            aio_tracing_client_interceptors=self.aio_tracing_client_interceptors,
            tracing_client_interceptor=self.tracing_client_interceptor,
            channel_options=self.channel_options,
            load_balancer_type=load_balancer_type,
            circuit_breaker_config=circuit_breaker_config,
        )
        self._deployment_address_map = {}

    def send_requests(
        self,
        requests: List[Request],
        deployment: str,
        head: bool = False,
        shard_id: Optional[int] = None,
        polling_type: PollingType = PollingType.ANY,
        endpoint: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        retries: Optional[int] = -1,
    ) -> List[asyncio.Task]:
        """Send a request to target via one or all of the pooled connections, depending on polling_type

        :param requests: request (DataRequest) to send
        :param deployment: name of the Jina deployment to send the request to
        :param head: If True it is send to the head, otherwise to the worker pods
        :param shard_id: Send to a specific shard of the deployment, ignored for polling ALL
        :param polling_type: defines if the request should be send to any or all pooled connections for the target
        :param endpoint: endpoint to target with the requests
        :param metadata: metadata to send with the requests
        :param timeout: timeout for sending the requests
        :param retries: number of retries per gRPC call. If <0 it defaults to max(3, num_replicas)
        :return: list of asyncio.Task items for each send call
        """
        print('deployment name to send requests to:', deployment)
        results = []
        connections = []
        if polling_type == PollingType.ANY:
            replica_list = self._connections.get_replicas(deployment, head, shard_id)
            if replica_list:
                connections.append(replica_list)
        elif polling_type == PollingType.ALL:
            shard_replica_lists = self._connections.get_replicas_all_shards(deployment)
            for replica_list in shard_replica_lists:
                connections.append(replica_list)
        else:
            raise ValueError(f"Unsupported polling type {polling_type}")

        for replica_list in connections:
            task = self._send_requests(
                requests,
                replica_list,
                endpoint=endpoint,
                metadata=metadata,
                timeout=timeout,
                retries=retries,
            )
            results.append(task)

        return results

    def send_discover_endpoint(
        self,
        deployment: str,
        head: bool = True,
        shard_id: Optional[int] = None,
        timeout: Optional[float] = None,
        retries: Optional[int] = -1,
    ):
        """Sends a discover Endpoint call to target.

        :param deployment: name of the Jina deployment to send the request to
        :param head: If True it is send to the head, otherwise to the worker pods
        :param shard_id: Send to a specific shard of the deployment, ignored for polling ALL
        :param timeout: timeout for sending the requests
        :param retries: number of retries per gRPC call. If <0 it defaults to max(3, num_replicas)
        :return: coroutine items to send call
        """
        connection_list = self._connections.get_replicas(
            deployment, head, shard_id, True
        )
        if connection_list:
            return self._send_discover_endpoint(
                timeout=timeout, connection_list=connection_list, retries=retries
            )
        else:
            self._logger.debug(
                f"no available connections for deployment {deployment} and shard {shard_id}"
            )
            return None

    def send_requests_once(
        self,
        requests: List[Request],
        deployment: str,
        metadata: Optional[Dict[str, str]] = None,
        head: bool = False,
        shard_id: Optional[int] = None,
        endpoint: Optional[str] = None,
        timeout: Optional[float] = None,
        retries: Optional[int] = -1,
        send_callback: Optional[Callable[[List[Request]], None]] = None,
    ) -> Optional[asyncio.Task]:
        """Send a request to target via only one of the pooled connections

        :param requests: request to send
        :param deployment: name of the Jina deployment to send the request to
        :param metadata: metadata to send with the request
        :param head: If True it is send to the head, otherwise to the worker pods
        :param shard_id: Send to a specific shard of the deployment, ignored for polling ALL
        :param endpoint: endpoint to target with the requests
        :param timeout: timeout for sending the requests
        :param retries: number of retries per gRPC call. If <0 it defaults to max(3, num_replicas)
        :param send_callback: callback function to call after the request has been sent
        :return: asyncio.Task representing the send call
        """
        replicas = self._connections.get_replicas(deployment, head, shard_id)
        (self._logger.debug(f'found replicas for deployment {deployment}'))
        if replicas:
            result = self._send_requests(
                requests,
                replicas,
                endpoint=endpoint,
                metadata=metadata,
                timeout=timeout,
                retries=retries,
                send_callback=send_callback,
            )
            if result is None:
                self._logger.warning(
                    f"no available connections for deployment {deployment} and shard {shard_id}"
                )
            return result
        else:
            self._logger.warning(
                f"no available connections for deployment {deployment} and shard {shard_id}"
            )
            if isinstance(send_callback, DispatchCallbacks):
                raise DispatchRejected(f"no_available_replicas: {deployment}")
            return None

    def send_single_document_request(
        self,
        request: SingleDocumentRequest,
        deployment: str,
        metadata: Optional[Dict[str, str]] = None,
        head: bool = False,
        endpoint: Optional[str] = None,
        timeout: Optional[float] = None,
        retries: Optional[int] = -1,
    ) -> Optional[AsyncGenerator]:
        """Send a request to target via only one of the pooled connections

        :param request: request to send
        :param deployment: name of the Jina deployment to send the request to
        :param metadata: metadata to send with the request
        :param head: If True it is send to the head, otherwise to the worker pods
        :param endpoint: endpoint to target with the requests
        :param timeout: timeout for sending the requests
        :param retries: number of retries per gRPC call. If <0 it defaults to max(3, num_replicas)
        :return: asyncio.Task representing the send call
        """
        replicas = self._connections.get_replicas(deployment, head)
        if replicas:
            result_async_generator = self._send_single_doc_request(
                request,
                replicas,
                endpoint=endpoint,
                metadata=metadata,
                timeout=timeout,
                retries=retries,
            )
            return result_async_generator
        else:
            self._logger.debug(f"no available connections for deployment {deployment}")
            return None

    def add_connection(
        self,
        deployment: str,
        address: str,
        head: bool = False,
        shard_id: Optional[int] = None,
    ):
        """
        Adds a connection for a deployment to this connection pool

        :param deployment: The deployment the connection belongs to, like 'encoder'
        :param head: True if the connection is for a head
        :param address: Address used for the grpc connection, format is <host>:<port>
        :param shard_id: Optional parameter to indicate this connection belongs to a shard, ignored for heads
        """
        if head:
            self._connections.add_head(deployment, address, 0)
        else:
            if shard_id is None:
                shard_id = 0
            self._connections.add_replica(deployment, shard_id, address)
        self._deployment_address_map[deployment] = address

    async def remove_connection(
        self,
        deployment: str,
        address: str,
        head: bool = False,
        shard_id: Optional[int] = None,
    ):
        """
        Removes a connection to a deployment

        :param deployment: The deployment the connection belongs to, like 'encoder'
        :param address: Address used for the grpc connection, format is <host>:<port>
        :param head: True if the connection is for a head
        :param shard_id: Optional parameter to indicate this connection belongs to a shard, ignored for heads
        :return: The removed connection, None if it did not exist
        """
        if head:
            return await self._connections.remove_head(deployment, address)
        else:
            if shard_id is None:
                shard_id = 0
            return await self._connections.remove_replica(deployment, address, shard_id)

    async def close(self):
        """
        Closes the connection pool
        """
        await self._connections.close()

    def get_node_stats(self) -> list[dict]:
        """Return current load-balancer state for every executor node."""
        return self._connections.get_node_stats()

    async def _handle_aiorpcerror(
        self,
        error: AioRpcError,
        retry_i: int = 0,
        request_id: str = "",
        tried_addresses: Optional[
            Set[str]
        ] = None,  # same deployment can have multiple addresses (replicas)
        total_num_tries: int = 1,  # number of retries + 1
        current_address: str = "",  # the specific address that was contacted during this attempt
        current_deployment: str = "",  # the specific deployment that was contacted during this attempt
        connection_list: Optional[_ReplicaList] = None,
        task_type: str = "DataRequest",
        connection_lease: Optional[ConnectionLease] = None,
    ) -> "Optional[Union[AioRpcError, InternalNetworkError]]":
        tried_addresses = tried_addresses or set()
        status = error.code()
        not_leader = (
            status == grpc.StatusCode.UNAVAILABLE
            and 'not the leader' in error.details()
        )
        if (
            connection_list
            and current_address
            and not not_leader
            and status
            in {
                grpc.StatusCode.UNAVAILABLE,
                grpc.StatusCode.DEADLINE_EXCEEDED,
                grpc.StatusCode.INTERNAL,
                grpc.StatusCode.UNKNOWN,
            }
        ):
            connection_list.get_load_balancer().record_failure(
                current_address, lease=connection_lease
            )

        retryable = status in {
            grpc.StatusCode.UNAVAILABLE,
            grpc.StatusCode.DEADLINE_EXCEEDED,
            grpc.StatusCode.NOT_FOUND,
            grpc.StatusCode.INTERNAL,
            grpc.StatusCode.UNKNOWN,
        }
        if not retryable and status != grpc.StatusCode.CANCELLED:
            return error

        if (
            status == grpc.StatusCode.UNAVAILABLE
            and not not_leader
            and connection_list is not None
            and connection_lease is not None
        ):
            connection = connection_lease.connection
            if connection.channel.get_state() in {
                grpc.ChannelConnectivity.TRANSIENT_FAILURE,
                grpc.ChannelConnectivity.SHUTDOWN,
            }:
                await connection_list.reset_connection(
                    current_address,
                    current_deployment,
                    expected_connection=connection,
                )

        if not retryable or retry_i >= total_num_tries - 1:
            return InternalNetworkError(
                og_exception=error,
                request_id=request_id,
                dest_addr=set(tried_addresses),
                details=error.details(),
            )
        return None

    async def _acquire_request_connection(
        self,
        connections: _ReplicaList,
        tried_addresses: Set[str],
        request_id: str = '',
        last_error: Optional[AioRpcError] = None,
    ) -> ConnectionLease:
        try:
            try:
                lease = await connections.acquire_connection(
                    exclude_addresses=tried_addresses
                )
            except EstablishGrpcConnectionError:
                if not tried_addresses:
                    raise
                lease = await connections.acquire_connection()
        except EstablishGrpcConnectionError as error:
            if last_error is None:
                last_error = AioRpcError(
                    grpc.StatusCode.UNAVAILABLE, (), (), str(error), str(error)
                )
            addresses = set(tried_addresses) or {
                connection.address for connection in connections.get_all_connections()
            }
            raise InternalNetworkError(
                og_exception=last_error,
                request_id=request_id,
                dest_addr=addresses,
                details=last_error.details(),
            ) from error
        tried_addresses.add(lease.connection.address)
        return lease

    def _send_single_doc_request(
        self,
        request: SingleDocumentRequest,
        connections: _ReplicaList,
        endpoint: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        retries: Optional[int] = -1,
    ) -> "asyncio.Task[Union[Tuple, AioRpcError, InternalNetworkError]]":
        # this wraps the awaitable object from grpc as a coroutine so it can be used as a task
        # the grpc call function is not a coroutine but some _AioCall

        if endpoint:
            metadata = metadata or {}
            metadata["endpoint"] = endpoint

        if metadata:
            metadata = tuple(metadata.items())

        async def async_generator_wrapper():
            tried_addresses = set()
            last_error = None
            emitted = False
            if retries is None or retries < 0:
                total_num_tries = (
                    max(DEFAULT_MINIMUM_RETRIES, len(connections.get_all_connections()))
                    + 1
                )
            else:
                total_num_tries = 1 + retries  # try once, then do all the retries
            for i in range(total_num_tries):
                lease = None
                try:
                    lease = await self._acquire_request_connection(
                        connections, tried_addresses, request.request_id, last_error
                    )
                    current_connection = lease.connection
                    async for (
                        resp,
                        metadata_resp,
                    ) in current_connection.send_single_doc_request(
                        request=request,
                        metadata=metadata,
                        compression=self.compression,
                        timeout=timeout,
                    ):
                        emitted = True
                        yield resp, metadata_resp
                    # Record success in circuit breaker (if enabled)
                    connections.get_load_balancer().record_success(
                        current_connection.address, lease=lease
                    )
                    return
                except InternalNetworkError as e:
                    yield e, None
                    return
                except AioRpcError as e:
                    last_error = e
                    error = await self._handle_aiorpcerror(
                        error=e,
                        retry_i=i,
                        request_id=request.request_id,
                        tried_addresses=tried_addresses,
                        total_num_tries=i + 1 if emitted else total_num_tries,
                        current_address=current_connection.address,
                        current_deployment=current_connection.deployment_name,
                        connection_list=connections,
                        task_type="SingleDocumentRequest",
                        connection_lease=lease,
                    )
                    if error:
                        yield error, None
                        return
                except Exception as e:
                    yield e, None
                    return
                finally:
                    if lease is not None:
                        connections.release_connection(lease)

        return async_generator_wrapper()

    async def _safe_send_callback(
        self,
        send_callback: Optional[Callable],
        *callback_args,
        timeout: float = 0.25,
        fire_and_forget: bool = False,
    ) -> None:
        """
        Run a user-provided callback safely.

        - Supports sync or async callbacks.
        - Time-boxed with `timeout`.
        - `fire_and_forget=True` detaches the task so it can't block the hot path.
        - Never raises; logs any failure.
        """
        if not callable(send_callback):
            return

        async def _run_once():
            try:
                if inspect.iscoroutinefunction(send_callback):
                    await asyncio.wait_for(
                        send_callback(*callback_args), timeout=timeout
                    )
                else:
                    loop = asyncio.get_running_loop()
                    func = functools.partial(send_callback, *callback_args)
                    # time-box a sync function by running it in a thread and waiting
                    await asyncio.wait_for(
                        loop.run_in_executor(None, func), timeout=timeout
                    )
            except asyncio.TimeoutError:
                self._logger.warning(
                    "send_callback timed out after %.3fs (callback=%r, args=%s)",
                    timeout,
                    getattr(send_callback, "__name__", repr(send_callback)),
                    callback_args,
                )
            except asyncio.CancelledError:
                # Do not swallow cancellation; just log and re-raise so upper layers can cancel cleanly if needed
                self._logger.debug(
                    "send_callback was cancelled (callback=%r)", send_callback
                )
                raise
            except Exception as e:
                self._logger.error(
                    "send_callback failed (ignored): %s (callback=%r, args=%s)",
                    e,
                    getattr(send_callback, "__name__", repr(send_callback)),
                    callback_args,
                    exc_info=True,
                )

        if fire_and_forget:
            # Detach; make sure exceptions are contained
            async def _bg():
                try:
                    await _run_once()
                except Exception:
                    # already logged inside _run_once
                    pass

            asyncio.create_task(_bg())
        else:
            await _run_once()

    def _send_requests(
        self,
        requests: List[Request],
        connections: _ReplicaList,
        endpoint: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        retries: Optional[int] = -1,
        # send_callback: Optional[Callable[[List[Request], Dict[str, str]], None]] = None,
        send_callback: Optional[
            Tuple[Optional[Callable], Optional[Callable], Optional[Callable]]
        ] = None,
    ) -> "asyncio.Task[Union[Tuple, AioRpcError, InternalNetworkError]]":
        # this wraps the awaitable object from grpc as a coroutine so it can be used as a task
        # the grpc call function is not a coroutine but some _AioCall

        pre_send_cb, after_send_cb, on_failure_cb = None, None, None
        if isinstance(send_callback, DispatchCallbacks):
            pre_send_cb, after_send_cb, on_failure_cb = send_callback[:3]
        elif isinstance(send_callback, tuple) and len(send_callback) == 3:
            pre_send_cb, after_send_cb, on_failure_cb = send_callback

        # print('send_callback : ', send_callback)
        # print('pre_send_cb is:', pre_send_cb)
        # print('after_send_cb is:', after_send_cb)
        # print('on_failure_cb is:', on_failure_cb)

        if endpoint:
            metadata = metadata or {}
            metadata["endpoint"] = endpoint

        if metadata:
            metadata = tuple(metadata.items())

        async def task_wrapper():
            tried_addresses = set()
            last_error = None
            if isinstance(send_callback, DispatchCallbacks):
                # A lost response cannot prove the worker did not start this attempt.
                total_num_tries = 1
            elif retries is None or retries < 0:
                total_num_tries = (
                    max(DEFAULT_MINIMUM_RETRIES, len(connections.get_all_connections()))
                    + 1
                )
            else:
                total_num_tries = 1 + retries  # try once, then do all the retries
            for i in range(total_num_tries):
                lease = None
                try:
                    try:
                        lease = await self._acquire_request_connection(
                            connections,
                            tried_addresses,
                            requests[0].request_id,
                            last_error,
                        )
                    except Exception as error:
                        if isinstance(send_callback, DispatchCallbacks):
                            return DispatchRejected(f"connection_unavailable: {error}")
                        raise
                    current_connection = lease.connection
                    ctx = {
                        "request_id": requests[0].request_id,
                        "address": current_connection.address,
                        "deployment": current_connection.deployment_name,
                    }
                    # 1) BEFORE the RPC (awaited)
                    if isinstance(send_callback, DispatchCallbacks):
                        try:
                            await asyncio.wait_for(
                                pre_send_cb(requests, ctx), timeout=3.0
                            )
                        except Exception as error:
                            raise DispatchRejected(
                                f"pre_send_rejected: {error}"
                            ) from error
                    else:
                        await self._safe_send_callback(
                            pre_send_cb, requests, ctx, timeout=3.0
                        )

                    # 2) Start the RPC and 3) start AFTER-SEND at the *same time*
                    rpc_task = asyncio.create_task(
                        current_connection.send_requests(
                            requests=requests,
                            metadata=metadata,
                            compression=self.compression,
                            timeout=timeout,
                        )
                    )

                    # Fire-and-forget AFTER-SEND now, with result=None
                    if after_send_cb is not None:

                        async def _after_send_now():
                            try:
                                await self._safe_send_callback(
                                    after_send_cb, requests, ctx, None, timeout=3.0
                                )
                            except Exception as e:
                                self._logger.warning(
                                    "after_send_callback (concurrent) failed (ignored): %s",
                                    e,
                                    exc_info=True,
                                )

                        asyncio.create_task(_after_send_now())
                    # Await ONLY the RPC and return it
                    result = await rpc_task
                    # Record success in circuit breaker (if enabled)
                    connections.get_load_balancer().record_success(
                        current_connection.address, lease=lease
                    )
                    return result
                except InternalNetworkError as e:
                    return e
                except AioRpcError as e:
                    last_error = e
                    error = await self._handle_aiorpcerror(
                        error=e,
                        retry_i=i,
                        request_id=requests[0].request_id,
                        tried_addresses=tried_addresses,
                        total_num_tries=total_num_tries,
                        current_address=current_connection.address,
                        current_deployment=current_connection.deployment_name,
                        connection_list=connections,
                        task_type="DataRequest",
                        connection_lease=lease,
                    )
                    if error:
                        return error
                except Exception as e:
                    return e
                finally:
                    if lease is not None:
                        connections.release_connection(lease)

        return asyncio.create_task(task_wrapper())

    def _send_discover_endpoint(
        self,
        connection_list: _ReplicaList,
        timeout: Optional[float] = None,
        retries: Optional[int] = -1,
    ):
        # this wraps the awaitable object from grpc as a coroutine so it can be used as a task
        # the grpc call function is not a coroutine but some _AioCall
        async def task_coroutine():
            tried_addresses = set()
            last_error = None
            if retries is None or retries < 0:
                total_num_tries = (
                    max(
                        DEFAULT_MINIMUM_RETRIES,
                        len(connection_list.get_all_connections()),
                    )
                    + 1
                )
            else:
                total_num_tries = 1 + retries  # try once, then do all the retries
            for i in range(total_num_tries):
                lease = await self._acquire_request_connection(
                    connection_list, tried_addresses, last_error=last_error
                )
                connection = lease.connection
                try:
                    result = await connection.send_discover_endpoint(
                        timeout=timeout,
                    )
                    # Record success in circuit breaker (if enabled)
                    connection_list.get_load_balancer().record_success(
                        connection.address, lease=lease
                    )
                    return result
                except AioRpcError as e:
                    last_error = e
                    error = await self._handle_aiorpcerror(
                        error=e,
                        retry_i=i,
                        tried_addresses=tried_addresses,
                        current_address=connection.address,
                        current_deployment=connection.deployment_name,
                        connection_list=connection_list,
                        total_num_tries=total_num_tries,
                        task_type="EndpointDiscovery",
                        connection_lease=lease,
                    )
                    if error:
                        raise error
                except AttributeError:
                    return default_endpoints_proto, None
                finally:
                    connection_list.release_connection(lease)

        return task_coroutine()

    def _get_all_replicas(self, deployment):
        replica_set = set()
        replica_set.update(self._connections.get_replicas_all_shards(deployment))
        replica_set.add(
            self._connections.get_replicas(deployment=deployment, head=True)
        )

        return set(filter(None, replica_set))
