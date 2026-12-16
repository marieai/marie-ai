import argparse
import asyncio
import functools
import json
import os
import random
import tempfile
import threading
import time
import traceback
import uuid
import warnings
from contextlib import ExitStack
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Generator,
    List,
    Optional,
    Tuple,
    Union,
)

from google.protobuf.struct_pb2 import Struct
from grpc_health.v1 import health_pb2
from grpc_health.v1.health_pb2 import HealthCheckResponse

from marie._docarray import DocumentArray, docarray_v2
from marie.constants import __default_endpoint__
from marie.excepts import BadConfigSource, RuntimeTerminated
from marie.helper import get_full_version, get_internal_ip
from marie.importer import ImportExtensions
from marie.job.common import (
    RUNTIME_PARAMETER_KEYS,
    JobInfoStorageClient,
    JobStatus,
    get_job_attempt,
    validate_job_output,
    validate_job_suspension,
)
from marie.job.dispatch_confirmation import (
    InactiveRunAttempt,
    WorkerAttemptAlreadyRunning,
)
from marie.job.lease_cache import LeaseCache, is_poisoned_lease_client_error
from marie.logging_core.mdc import MDC
from marie.proto import jina_pb2
from marie.serve.discovery.base import ConnectionState
from marie.serve.discovery.container import EtcdConfig
from marie.serve.discovery.etcd_manager import (
    close_etcd_client,
    convert_to_etcd_args,
    get_etcd_client,
)
from marie.serve.executors import BaseExecutor, __dry_run_endpoint__, close_executor
from marie.serve.instrumentation import MetricsTimer
from marie.serve.networking.utils import host_is_local
from marie.serve.runtimes.worker.batch_queue import BatchQueue
from marie.state.semaphore_store import SemaphoreReleaseResult, SemaphoreStore
from marie.state.state_store import DesiredStore, StatusStore
from marie.storage.kv.psql import PostgreSQLKV
from marie.types_core.request.data import DataRequest, SingleDocumentRequest
from marie.utils.error import serialize_error
from marie.utils.network import get_ip_address
from marie.utils.scheduler_trace import scheduler_trace
from marie.utils.types import strtobool

if docarray_v2:
    from docarray import DocList

if TYPE_CHECKING:  # pragma: no cover
    import grpc
    from opentelemetry import metrics, trace
    from opentelemetry.context.context import Context
    from opentelemetry.propagate import Context

    from marie.logging_core.logger import MarieLogger
    from marie.types_core.request import Request


STATUS_HEARTBEAT_WRITE_INTERVAL_S = 10.0


def _is_missing_lease_error(exc: Exception) -> bool:
    """
    Return True if 'exc' indicates that the etcd lease is missing/expired (NOT_FOUND or equivalent).
    Safe even if grpc is not installed.
    """
    try:
        import grpc

        if isinstance(exc, grpc.RpcError):
            code = exc.code()
            msg = str(exc)
            return (code == grpc.StatusCode.NOT_FOUND) or (
                "lease not found" in msg.lower()
            )
    except Exception:
        pass
    return "requested lease not found" in str(exc).lower()


def next_heartbeat_delay(base: float, jitter_fraction=0.15):
    # jitter_fraction in [0.10, 0.20]
    j = random.uniform(-jitter_fraction, jitter_fraction)
    return max(1.0, base * (1.0 + j))


def _status_lease_timings(etcd_config: EtcdConfig) -> Tuple[int, float]:
    lease_time = max(2, int(etcd_config.lease_sec or 0))
    heartbeat_time = float(etcd_config.heartbeat_sec or 0)
    if heartbeat_time <= 0:
        heartbeat_time = max(1.0, 0.25 * lease_time)
    else:
        heartbeat_time = max(1.0, heartbeat_time)
    return lease_time, min(heartbeat_time, max(1.0, 0.5 * lease_time))


def _semaphore_release_trace_fields(
    result: SemaphoreReleaseResult | bool,
) -> dict[str, Any]:
    released = bool(result)
    return {
        "released": released,
        "release_reason": getattr(
            result,
            "reason",
            "released" if released else "release_failed",
        ),
        "release_attempts": getattr(result, "attempts", 1),
        "release_retryable": getattr(result, "retryable", False),
        "holder_absent": getattr(result, "holder_absent", False),
        "counter_reconciled": getattr(result, "counter_reconciled", None),
    }


# GB:MOD
# marie/deployments/<host:port>/<deployment>/status
class WorkerRequestHandler:
    """Object to encapsulate the code related to handle the data requests passing to executor and its returned values"""

    _KEY_RESULT = "__results__"

    def __init__(
        self,
        args: "argparse.Namespace",
        logger: "MarieLogger",
        tracer_provider: Optional["trace.TracerProvider"] = None,
        meter_provider: Optional["metrics.MeterProvider"] = None,
        meter=None,
        tracer=None,
        deployment_name: str = "",
        node_info: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        """Initialize private parameters and execute private loading functions.

        :param args: args from CLI
        :param logger: the logger provided by the user
        :param tracer_provider: Optional tracer_provider that will be provided to the executor for tracing
        :param meter_provider: Optional meter_provider that will be provided to the executor for metrics
        :param meter: meter object from runtime
        :param tracer: tracer object from runtime
        :param deployment_name: name of the deployment to use as Executor name to set in requests
        :param node_info: optional node info to be passed to the executor
        :param kwargs: extra keyword arguments
        """
        super().__init__()
        self.meter = meter
        self.tracer = tracer
        self.args = args
        self.logger = logger
        self._is_closed = False

        runtime_name = kwargs.get("runtime_name", None)
        node_info['deployment_name'] = deployment_name
        host = node_info.get('host')
        node_info['host'] = get_internal_ip() if host and host_is_local(host) else host
        self.node_info = node_info

        if self.meter:
            self._receiving_request_seconds = self.meter.create_histogram(
                name="marie_receiving_request_seconds",
                description="Time spent processing request",
            )
            self._failed_requests_counter = self.meter.create_counter(
                name="marie_failed_requests",
                description="Number of failed requests",
            )

            self._successful_requests_counter = self.meter.create_counter(
                name="marie_successful_requests",
                description="Number of successful requests",
            )
        else:
            self._receiving_request_seconds = None
            self._failed_requests_counter = None
            self._successful_requests_counter = None
        self._metric_attributes = {"runtime_name": self.args.name}
        self._load_executor(
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
        )
        meter = (
            meter_provider.get_meter(self.__class__.__name__)
            if meter_provider
            else None
        )
        self._init_monitoring(meter)
        self.deployment_name = deployment_name
        # In order to support batching parameters separately, we have to lazily create batch queues
        # So we store the config for each endpoint in the initialization
        self._batchqueue_config: Dict[str, Dict] = {}
        # the below is of "shape" exec_endpoint_name -> parameters_key -> batch_queue
        self._batchqueue_instances: Dict[str, Dict[str, BatchQueue]] = {}
        self._init_batchqueue_dict()
        self._snapshot = None
        self._did_snapshot_raise_exception = None
        self._restore = None
        self._did_restore_raise_exception = None
        self._snapshot_thread = None
        self._restore_thread = None
        self._snapshot_parent_directory = tempfile.mkdtemp()
        self._hot_reload_task = None
        if self.args.reload:
            self._hot_reload_task = asyncio.create_task(self._hot_reload())

        self._job_info_client = self._init_job_info_client(
            getattr(self.args, "kv_store_kwargs", None)
        )
        configure_attempt = getattr(self._executor, 'configure_attempt_worker', None)
        if configure_attempt is not None:
            configure_attempt()
        if (
            getattr(self._executor, "_attempt_worker", None) is not None
            and self._job_info_client is None
        ):
            raise RuntimeError("Sandbox workers require the scheduler PostgreSQL store")

        bind_catalog = getattr(self._executor, 'set_agent_model_catalog', None)
        if bind_catalog is not None and self._job_info_client is not None:
            bind_catalog(self._job_info_client.storage.connection_pool)

        # discovery
        args_dict = {k: v for k, v in vars(self.args).items() if v is not None}
        etcd_args = convert_to_etcd_args(args_dict)

        etcd_config = EtcdConfig.from_dict(etcd_args)
        self._lease_time, self._heartbeat_time = _status_lease_timings(etcd_config)
        if (
            self._lease_time != etcd_config.lease_sec
            or self._heartbeat_time != etcd_config.heartbeat_sec
        ):
            self.logger.warning(
                f"Adjusted worker status lease timing: configured lease={etcd_config.lease_sec}s heartbeat={etcd_config.heartbeat_sec}s -> lease={self._lease_time}s heartbeat={self._heartbeat_time}s"
            )

        self._etcd_client = get_etcd_client(etcd_args)
        self._lease_reacquire_lock = threading.Lock()

        _host = self.node_info["host"]
        _port = self.node_info["port"]
        self._node = f"{_host}:{_port}"
        self._deployment = self.node_info["deployment_name"]
        self._worker_id = f"{self.args.name}@{self._node}"
        self._status_epoch: int | None = None
        self._status_epoch_lock = threading.Lock()

        # Short TTL for auto-GC of /status; heartbeat will keep it alive while the worker lives
        self._status_lease_cache = LeaseCache(
            self._etcd_client,
            ttl=self._lease_time,
            margin=self._heartbeat_time,
            logger=self.logger,
        )
        self._desired_store = DesiredStore(self._etcd_client)
        self._status_store = StatusStore(
            self._etcd_client,
            lease_getter=self._status_lease_getter,
            lease_invalidator=self._status_lease_invalidator,
            logger=self.logger,
        )

        self._sem_default_ttl = 30  # seconds
        self._semaphore = SemaphoreStore(
            self._etcd_client, default_lease_ttl=self._sem_default_ttl
        )
        # Active tickets we should keep alive: job_id -> {"slot": str, "ttl": int, "last": float}
        self._active_sem_tickets: dict[str, dict] = {}
        self._sem_ticket_lock = threading.Lock()
        self._sem_renew_fraction = 0.4

        self._worker_state = health_pb2.HealthCheckResponse.ServingStatus.NOT_SERVING
        self._last_logged_status = None
        self._last_status_log_ts = 0.0
        self._status_log_interval = 60.0  # seconds
        self._readiness_update_tasks: set[asyncio.Task] = set()

        # The fast loop maintains the status lease and semaphore tickets. Persist
        # heartbeat_at less frequently to avoid redundant etcd document writes.
        self._base_heartbeat = self._heartbeat_time
        self._status_heartbeat_write_interval = STATUS_HEARTBEAT_WRITE_INTERVAL_S
        self._last_status_heartbeat_write = 0.0
        self._status_hb_thread = None
        self._status_hb_stop = threading.Event()
        self._hb_supervisor_stop = threading.Event()

        # Claim ownership and publish explicit readiness on boot
        self._claim_and_mark_ready()
        self.setup_heartbeat()
        attempt = getattr(self._executor, "_attempt_worker", None)
        if attempt is not None:
            attempt.start_recovery(self)

    def _http_fastapi_default_app(self, **kwargs):
        from marie.serve.runtimes.worker.http_fastapi_app import (  # For Gateway, it works as for head
            get_fastapi_app,
        )

        request_models_map = self._executor._get_endpoint_models_dict()

        def call_handle(request):
            is_generator = request_models_map[request.header.exec_endpoint][
                "is_generator"
            ]

            return self.process_single_data(
                request, None, http=True, is_generator=is_generator
            )

        app = get_fastapi_app(
            request_models_map=request_models_map, caller=call_handle, **kwargs
        )

        @app.on_event("shutdown")
        async def _shutdown():
            await self.close()

        from marie.helper import extend_rest_interface

        return extend_rest_interface(app)

    def _http_fastapi_csp_app(self, **kwargs):
        from marie.serve.runtimes.worker.http_csp_app import get_fastapi_app

        request_models_map = self._executor._get_endpoint_models_dict()

        def call_handle(request):
            is_generator = request_models_map[request.header.exec_endpoint][
                "is_generator"
            ]

            return self.process_single_data(
                request, None, http=True, is_generator=is_generator
            )

        app = get_fastapi_app(
            request_models_map=request_models_map, caller=call_handle, **kwargs
        )

        @app.on_event("shutdown")
        async def _shutdown():
            await self.close()

        return app

    async def _hot_reload(self):
        import inspect

        executor_file = inspect.getfile(self._executor.__class__)
        watched_files = set([executor_file] + (self.args.py_modules or []))
        executor_base_path = os.path.dirname(os.path.abspath(executor_file))
        extra_paths = [
            os.path.join(path, name)
            for path, subdirs, files in os.walk(executor_base_path)
            for name in files
        ]
        extra_python_paths = list(filter(lambda x: x.endswith(".py"), extra_paths))
        for extra_python_file in extra_python_paths:
            watched_files.add(extra_python_file)

        with ImportExtensions(
            required=True,
            logger=self.logger,
            help_text="""hot reload requires watchfiles dependency to be installed. You can do `uv add
                watchfiles""",
        ):
            from watchfiles import awatch

        async for changes in awatch(*watched_files):
            changed_files = [changed_file for _, changed_file in changes]
            self.logger.info(
                f"detected changes in: {changed_files}. Refreshing the Executor"
            )
            self._refresh_executor(changed_files)
            self.logger.info(f"Executor refreshed")

    def _all_batch_queues(self) -> List[BatchQueue]:
        """Returns a list of all batch queue instances
        :return: List of all batch queues for this request handler
        """
        return [
            batch_queue
            for param_to_queue in self._batchqueue_instances.values()
            for batch_queue in param_to_queue.values()
        ]

    def _init_batchqueue_dict(self):
        """Determines how endpoints and method names map to batch queues. Afterwards, this method initializes the
        dynamic batching state of the request handler:
            * _batchqueue_instances of "shape" exec_endpoint_name -> parameters_key -> batch_queue
            * _batchqueue_config mapping each exec_endpoint_name to a dynamic batching configuration
        """
        if getattr(self._executor, "dynamic_batching", None) is not None:
            # We need to sort the keys into endpoints and functions
            # Endpoints allow specific configurations while functions allow configs to be applied to all endpoints of the function
            self.logger.debug(
                f"Executor Dynamic Batching configs: {self._executor.dynamic_batching}"
            )
            dbatch_endpoints = []
            dbatch_functions = []
            request_models_map = self._executor._get_endpoint_models_dict()

            for key, dbatch_config in self._executor.dynamic_batching.items():
                if (
                    request_models_map.get(key, {})
                    .get("parameters", {})
                    .get("model", None)
                    is not None
                ):
                    error_msg = f"Executor Dynamic Batching cannot be used for endpoint {key} because it depends on parameters."
                    self.logger.error(error_msg)
                    raise Exception(error_msg)

                if key.startswith("/"):
                    dbatch_endpoints.append((key, dbatch_config))
                else:
                    dbatch_functions.append((key, dbatch_config))

            # Specific endpoint configs take precedence over function configs
            for endpoint, dbatch_config in dbatch_endpoints:
                self._batchqueue_config[endpoint] = dbatch_config

            # Process function configs
            func_endpoints: Dict[str, List[str]] = {
                func.fn.__name__: [] for func in self._executor.requests.values()
            }
            for endpoint, func in self._executor.requests.items():
                if func.fn.__name__ in func_endpoints:
                    # For SageMaker, not all endpoints are there
                    func_endpoints[func.fn.__name__].append(endpoint)
            for func_name, dbatch_config in dbatch_functions:
                if (
                    func_name in func_endpoints
                ):  # For SageMaker, not all endpoints are there
                    for endpoint in func_endpoints[func_name]:
                        if endpoint not in self._batchqueue_config:
                            self._batchqueue_config[endpoint] = dbatch_config
                        else:
                            # we need to eventually copy the `custom_metric`
                            if dbatch_config.get('custom_metric', None) is not None:
                                self._batchqueue_config[endpoint]['custom_metric'] = (
                                    dbatch_config.get('custom_metric')
                                )

            keys_to_remove = []
            for k, batch_config in self._batchqueue_config.items():
                if not batch_config.get("use_dynamic_batching", True):
                    keys_to_remove.append(k)

            for k in keys_to_remove:
                self._batchqueue_config.pop(k)

            self.logger.debug(
                f"Endpoint Batch Queue Configs: {self._batchqueue_config}"
            )

            self._batchqueue_instances = {
                endpoint: {} for endpoint in self._batchqueue_config.keys()
            }

    def _init_monitoring(
        self,
        meter: Optional["metrics.Meter"] = None,
    ):
        """Initialize the monitoring system.

        :param meter: Optional metrics meter for monitoring
        """
        if meter:
            self._document_processed_counter = meter.create_counter(
                name="marie_document_processed",
                description="Number of Documents that have been processed by the executor",
            )

            self._request_size_histogram = meter.create_histogram(
                name="marie_received_request_bytes",
                description="The size in bytes of the request returned to the gateway",
            )

            self._sent_response_size_histogram = meter.create_histogram(
                name="marie_sent_response_bytes",
                description="The size in bytes of the response sent to the gateway",
            )
        else:
            self._document_processed_counter = None
            self._request_size_histogram = None
            self._sent_response_size_histogram = None

    def _load_executor(
        self,
        tracer_provider: Optional["trace.TracerProvider"] = None,
        meter_provider: Optional["metrics.MeterProvider"] = None,
    ):
        """
        Load the executor to this runtime, specified by ``uses`` CLI argument.
        :param tracer_provider: Optional tracer_provider that will be provided to the executor for tracing
        :param meter_provider: Optional meter_provider that will be provided to the executor for metrics
        """
        try:
            self._executor: BaseExecutor = BaseExecutor.load_config(
                self.args.uses,
                uses_with=self.args.uses_with,
                uses_metas=self.args.uses_metas,
                uses_requests=self.args.uses_requests,
                uses_dynamic_batching=self.args.uses_dynamic_batching,
                runtime_args={  # these are not parsed to the yaml config file but are pass directly during init
                    "workspace": self.args.workspace,
                    "shard_id": self.args.shard_id,
                    "shards": self.args.shards,
                    "replicas": self.args.replicas,
                    "name": self.args.name,
                    "provider": self.args.provider,
                    "provider_endpoint": self.args.provider_endpoint,
                    "tracer_provider": tracer_provider,
                    "meter_provider": meter_provider,
                    "allow_concurrent": self.args.allow_concurrent,
                },
                py_modules=self.args.py_modules,
                extra_search_paths=self.args.extra_search_paths,
            )
            self.logger.debug(f"{self._executor} is successfully loaded!")

        except BadConfigSource:
            self.logger.error(f"fail to load config from {self.args.uses}")
            raise
        except FileNotFoundError:
            self.logger.error(f"fail to load file dependency")
            raise
        except Exception:
            self.logger.critical(f"can not load the executor from {self.args.uses}")
            raise

    def _refresh_executor(self, changed_files):
        import copy
        import importlib
        import inspect
        import sys

        try:
            sys_mod_files_modules = {
                getattr(module, "__file__", ""): module
                for module in sys.modules.values()
            }

            for file in changed_files:
                if file in sys_mod_files_modules:
                    file_module = sys_mod_files_modules[file]
                    # TODO: unable to reload main module (for instance, Executor implementation and Executor.serve are
                    #  in the same file). Raising a warning for now
                    if file_module.__name__ == "__main__":
                        self.logger.warning(
                            "The main module file was changed, cannot reload Executor, please restart "
                            "the application"
                        )
                    self.logger.debug(f"Reloading {file_module}")
                    try:
                        importlib.reload(file_module)
                    except ModuleNotFoundError:
                        spec = importlib.util.spec_from_file_location(
                            file_module.__name__, file_module.__file__
                        )
                        spec.loader.exec_module(file_module)

                    self.logger.debug(f"Reloaded {file_module} successfully")
                else:
                    self.logger.debug(
                        f"Changed file {file} was not previously imported."
                    )
        except Exception as exc:
            self.logger.error(
                f"Exception when refreshing Executor when changes detected in {changed_files}: {exc}"
            )
            raise exc

        executor_module = inspect.getmodule(self._executor.__class__)
        try:
            importlib.reload(executor_module)
        except ModuleNotFoundError:
            spec = importlib.util.spec_from_file_location(
                executor_module.__name__, executor_module.__file__
            )
            spec.loader.exec_module(file_module)
        requests = copy.copy(self._executor.requests)
        old_cls = self._executor.__class__
        new_cls = getattr(importlib.import_module(old_cls.__module__), old_cls.__name__)
        new_executor = new_cls.__new__(new_cls)
        new_executor.__dict__ = self._executor.__dict__
        for k, v in requests.items():
            requests[k] = getattr(new_executor.__class__, requests[k].fn.__name__)
        self._executor = new_executor
        self._executor.requests.clear()
        requests = {k: v.__name__ for k, v in requests.items()}
        self._executor._add_requests(requests)

    @staticmethod
    def _parse_params(parameters: Union[Dict, Struct], executor_name: str):
        parsed_params = dict(parameters)
        specific_parameters = parsed_params.get(executor_name, None)
        if specific_parameters:
            parsed_params.update(**specific_parameters)
            for key in RUNTIME_PARAMETER_KEYS:
                if key in parameters:
                    parsed_params[key] = parameters[key]
                else:
                    parsed_params.pop(key, None)

        return parsed_params

    @staticmethod
    def _metric_attributes(executor_endpoint, executor, runtime_name):
        return {
            "executor_endpoint": executor_endpoint,
            "executor": executor,
            "runtime_name": runtime_name,
        }

    def _record_request_size_monitoring(self, requests):
        if self._request_size_histogram:
            for req in requests:
                attributes = WorkerRequestHandler._metric_attributes(
                    requests[0].header.exec_endpoint,
                    self._executor.__class__.__name__,
                    self.args.name,
                )
                self._request_size_histogram.record(req.nbytes, attributes=attributes)

    def _record_docs_processed_monitoring(self, requests, len_docs: int):
        if self._document_processed_counter:
            attributes = WorkerRequestHandler._metric_attributes(
                requests[0].header.exec_endpoint,
                self._executor.__class__.__name__,
                self.args.name,
            )
            self._document_processed_counter.add(len_docs, attributes=attributes)

    def _record_response_size_monitoring(self, requests):
        if self._sent_response_size_histogram:
            attributes = WorkerRequestHandler._metric_attributes(
                requests[0].header.exec_endpoint,
                self._executor.__class__.__name__,
                self.args.name,
            )
            self._sent_response_size_histogram.record(
                requests[0].nbytes, attributes=attributes
            )

    @staticmethod
    def _job_suspension(result: Any) -> dict | None:
        if isinstance(result, dict) and 'job_suspension' in result:
            if 'job_output' in result:
                raise ValueError('job_suspension cannot be combined with job_output')
            return validate_job_suspension(result['job_suspension'])
        if isinstance(result, DocumentArray):
            for document in result:
                marker = getattr(document, 'job_suspension', None)
                if marker is not None:
                    if len(result) != 1:
                        raise ValueError(
                            'job_suspension requires a single document result'
                        )
                    if getattr(document, 'job_output', None) is not None:
                        raise ValueError(
                            'job_suspension cannot be combined with job_output'
                        )
                    return validate_job_suspension(marker)
        return None

    @staticmethod
    def _job_output(result: Any) -> dict | None:
        if isinstance(result, dict) and "job_output" in result:
            return validate_job_output(result["job_output"])
        if isinstance(result, DocumentArray):
            for document in result:
                value = getattr(document, "job_output", None)
                if value is not None:
                    if len(result) != 1:
                        raise ValueError("job_output requires a single document result")
                    return validate_job_output(value)
        return None

    def _set_result(self, requests, return_data, docs, http=False):
        # assigning result back to request
        if return_data is not None:
            suspension = self._job_suspension(return_data)
            if isinstance(return_data, DocumentArray):
                docs = return_data
                output = self._job_output(return_data)
                if suspension is not None or output is not None:
                    params = requests[0].parameters
                    params.setdefault(self._KEY_RESULT, {})[self.args.name] = (
                        {'job_suspension': suspension}
                        if suspension is not None
                        else {'job_output': output}
                    )
                    requests[0].parameters = params
            # GB: Allow us to return list[dict] or dict
            elif isinstance(return_data, (dict, list)):
                self._job_output(return_data)
                params = requests[0].parameters
                results_key = self._KEY_RESULT

                if not results_key in params.keys():
                    params[results_key] = dict()

                params[results_key].update(
                    {
                        self.args.name: (
                            {'job_suspension': suspension}
                            if suspension is not None
                            else return_data
                        )
                    }
                )
                requests[0].parameters = params

            else:
                raise TypeError(
                    f"The return type must be DocList / Dict / `None`, "
                    f"but getting {return_data!r}"
                )
        if not http:
            WorkerRequestHandler.replace_docs(
                requests[0], docs, self.args.output_array_type
            )
        else:
            requests[0].direct_docs = docs
        return docs

    def _setup_req_doc_array_cls(self, requests, exec_endpoint, is_response=False):
        """Set the request document_array_cls.

        :param requests: the requests to execute
        :param exec_endpoint: the execution endpoint to use
        :param is_response: flag indicating if the schema needs to come from request or response
        """
        endpoint_info = self._executor.requests[exec_endpoint]
        for req in requests:
            try:
                if not docarray_v2:
                    req.document_array_cls = DocumentArray
                else:
                    if (
                        not endpoint_info.is_generator
                        and not endpoint_info.is_singleton_doc
                    ):
                        req.document_array_cls = (
                            endpoint_info.request_schema
                            if not is_response
                            else endpoint_info.response_schema
                        )
                    else:
                        req.document_array_cls = (
                            DocList[endpoint_info.request_schema]
                            if not is_response
                            else DocList[endpoint_info.response_schema]
                        )
            except AttributeError:
                pass

    def _setup_requests(
        self,
        requests: List["DataRequest"],
        exec_endpoint: str,
    ):
        """Execute a request using the executor.

        :param requests: the requests to execute
        :param exec_endpoint: the execution endpoint to use
        :return: the result of the execution
        """

        self._record_request_size_monitoring(requests)
        params = self._parse_params(requests[0].parameters, self._executor.metas.name)
        self._setup_req_doc_array_cls(requests, exec_endpoint, is_response=False)

        return requests, params

    async def handle_generator(
        self, requests: List["DataRequest"], tracing_context: Optional["Context"] = None
    ) -> Generator:
        """Prepares and executes a request for generator endpoints.

        :param requests: The messages to handle containing a DataRequest
        :param tracing_context: Optional OpenTelemetry tracing context from the originating request.
        :returns: the processed message
        """
        # skip executor if endpoints mismatch
        exec_endpoint: str = requests[0].header.exec_endpoint
        if exec_endpoint not in self._executor.requests:
            if __default_endpoint__ in self._executor.requests:
                exec_endpoint = __default_endpoint__
            else:
                raise RuntimeError(
                    f"Request endpoint must match one of the available endpoints."
                )

        requests, params = self._setup_requests(requests, exec_endpoint)
        if exec_endpoint in self._batchqueue_config:
            warnings.warn(
                "Batching is not supported for generator executors endpoints. Ignoring batch size."
            )
        doc = requests[0].docs[0]
        docs_matrix, docs_map = None, None
        return await self._executor.__acall__(
            req_endpoint=exec_endpoint,
            doc=doc,
            parameters=params,
            docs_matrix=docs_matrix,
            docs_map=docs_map,
            tracing_context=tracing_context,
        )

    async def handle(
        self,
        requests: List["DataRequest"],
        http=False,
        tracing_context: Optional["Context"] = None,
    ) -> DataRequest:
        """Initialize private parameters and execute private loading functions.

        :param requests: The messages to handle containing a DataRequest
        :param http: Flag indicating if it is used by the HTTP server for some optims
        :param tracing_context: Optional OpenTelemetry tracing context from the originating request.
        :returns: the processed message
        """

        # skip executor if endpoints mismatch
        exec_endpoint: str = requests[0].header.exec_endpoint
        if exec_endpoint not in self._executor.requests:
            if __default_endpoint__ in self._executor.requests:
                exec_endpoint = __default_endpoint__
            else:
                self.logger.debug(
                    f"skip executor: endpoint mismatch. "
                    f"Request endpoint: `{exec_endpoint}`. "
                    "Available endpoints: "
                    f'{", ".join(list(self._executor.requests.keys()))}'
                )
                return requests[0]

        requests, params = self._setup_requests(requests, exec_endpoint)
        job_id = None
        if params is not None:
            job_id = params.get("job_id", None)
        dag_id = params.get("dag_id") if params is not None else None

        if job_id is None:
            raise RuntimeError(
                f"Job ID is not provided in the parameters for endpoint {exec_endpoint}. "
                "Please ensure that the job_id is included in the request parameters."
            )

        self.logger.info(f"requests TO MONITOR : {exec_endpoint} -- {job_id}")
        scheduler_trace(
            "executor_request_received",
            job_id=job_id,
            dag_id=dag_id,
            endpoint=exec_endpoint,
            deployment=self._deployment,
            runtime_name=self.args.name,
            executor=self._executor.__class__.__name__,
            host=get_ip_address(flush_cache=False),
        )
        await self._record_started_job(job_id, requests, params)
        expected_attempt = get_job_attempt(
            params.get("run_owner"), params.get("run_attempt_id")
        )

        len_docs = len(requests[0].docs)  # TODO we can optimize here and access the
        if exec_endpoint in self._batchqueue_config:
            assert len(requests) == 1, "dynamic batching does not support no_reduce"

            param_key = json.dumps(params, sort_keys=True)
            if param_key not in self._batchqueue_instances[exec_endpoint]:
                self._batchqueue_instances[exec_endpoint][param_key] = BatchQueue(
                    functools.partial(self._executor.__acall__, exec_endpoint),
                    request_docarray_cls=self._executor.requests[
                        exec_endpoint
                    ].request_schema,
                    response_docarray_cls=self._executor.requests[
                        exec_endpoint
                    ].response_schema,
                    output_array_type=self.args.output_array_type,
                    params=params,
                    **self._batchqueue_config[exec_endpoint],
                )
            # This is necessary because push might need to await for the queue to be emptied
            queue = await self._batchqueue_instances[exec_endpoint][param_key].push(
                requests[0], http=http
            )
            item = await queue.get()
            queue.task_done()
            if isinstance(item, Exception):
                raise item
        else:
            docs = WorkerRequestHandler.get_docs_from_request(requests)
            docs_matrix, docs_map = WorkerRequestHandler._get_docs_matrix_from_request(
                requests
            )

            client_disconnected = False

            async def executor_completion_callback(
                job_id: str,
                requests: List["DataRequest"],
                return_data: Any,
                raised_exception: Exception,
            ):
                scheduler_trace(
                    "executor_callback_invoked",
                    job_id=job_id,
                    dag_id=dag_id,
                    endpoint=exec_endpoint,
                    deployment=self._deployment,
                    has_exception=raised_exception is not None,
                )
                self.logger.info(
                    f"[callback] executor_completion_callback invoked for job_id={job_id}, "
                    f"has_exception={raised_exception is not None}"
                )
                self.logger.debug(f"executor_completion_callback : {job_id}")
                self.logger.debug(f"requests FROM MONITOR : {requests}")

                # TODO : add support for handling client disconnect rejects
                additional_metadata = {"client_disconnected": client_disconnected}
                if dag_id:
                    additional_metadata["dag_id"] = dag_id

                # Detect failure from raised exception OR from a returned error status
                failed = raised_exception is not None or (
                    isinstance(return_data, dict)
                    and return_data.get("status") == "error"
                )

                if failed:
                    if raised_exception:
                        val = "".join(
                            traceback.format_exception(
                                raised_exception, limit=None, chain=True
                            )
                        )
                        self.logger.error(
                            f"{raised_exception!r} during  executor handling"
                            + f'\n add "--quiet-error" to suppress the exception details'
                            + f"\n {val}"
                        )
                    else:
                        self.logger.error(
                            f"Executor returned error status for job_id={job_id}: "
                            f"{return_data.get('error')}"
                        )

                    await self._record_failed_job(
                        job_id,
                        requests,
                        raised_exception,
                        additional_metadata,
                        return_data=return_data,
                        expected_attempt=expected_attempt,
                    )
                else:
                    await self._record_successful_job(
                        job_id,
                        requests,
                        additional_metadata,
                        return_data=return_data,
                        expected_attempt=expected_attempt,
                    )

                self.logger.info(
                    f"[callback] executor_completion_callback completed for job_id={job_id}"
                )
                scheduler_trace(
                    "executor_callback_completed",
                    job_id=job_id,
                    dag_id=dag_id,
                    endpoint=exec_endpoint,
                    deployment=self._deployment,
                    failed=failed,
                )

            try:
                # we adding a callback to track when the executor have finished as the client disconnect will trigger
                # `asyncio.CancelledError` however the Task is still running in the background with success or exception
                return_data = await self._executor.__acall__(
                    req_endpoint=exec_endpoint,
                    docs=docs,
                    parameters=params,
                    docs_matrix=docs_matrix,
                    docs_map=docs_map,
                    tracing_context=tracing_context,
                    completion_callback=functools.partial(
                        executor_completion_callback, job_id, requests
                    ),
                )
                _ = self._set_result(requests, return_data, docs, http=http)
            except asyncio.CancelledError:
                # Differentiate between client disconnect and other cancellation sources
                # This is important for ETCD state management
                self.logger.warning(
                    f"Task was cancelled (could be due to client disconnect or system shutdown). "
                    f"Job: {getattr(self, '_job_id', 'unknown')}, "
                    f"Active semaphores: {len(self._active_sem_tickets) if hasattr(self, '_active_sem_tickets') else 'unknown'}"
                )
                # Ensure semaphore cleanup happens properly during cancellation
                try:
                    self._sem_untrack(job_id, expected_attempt=expected_attempt)
                except Exception as e:
                    self.logger.error(
                        f"Failed to cleanup semaphores during task cancellation: {e}"
                    )
                raise
            except Exception as e:
                self.logger.error(f"Error during __acall__ {client_disconnected}: {e}")
                raise e

        for req in requests:
            req.add_executor(self.deployment_name)

        self._record_docs_processed_monitoring(requests, len_docs)
        try:
            self._setup_req_doc_array_cls(requests, exec_endpoint, is_response=True)
        except AttributeError:
            pass
        self._record_response_size_monitoring(requests)
        return requests[0]

    @staticmethod
    def replace_docs(
        request: List["DataRequest"], docs: "DocumentArray", ndarray_type: str = None
    ) -> None:
        """Replaces the docs in a message with new Documents.

        :param request: The request object
        :param docs: the new docs to be used
        :param ndarray_type: type tensor and embedding will be converted to
        """
        request.data.set_docs_convert_arrays(docs, ndarray_type=ndarray_type)

    @staticmethod
    def replace_parameters(request: List["DataRequest"], parameters: Dict) -> None:
        """Replaces the parameters in a message with new Documents.

        :param request: The request object
        :param parameters: the new parameters to be used
        """
        request.parameters = parameters

    @staticmethod
    def merge_routes(requests: List["DataRequest"]) -> None:
        """Merges all routes found in requests into the first message

        :param requests: The messages containing the requests with the routes to merge
        """
        if len(requests) <= 1:
            return
        existing_executor_routes = [r.executor for r in requests[0].routes]
        for request in requests[1:]:
            for route in request.routes:
                if route.executor not in existing_executor_routes:
                    requests[0].routes.append(route)
                    existing_executor_routes.append(route.executor)

    async def close(self) -> None:
        """Close the data request handler, by closing the executor and the batch queues."""
        self.logger.debug(f"Closing Request Handler")
        if self._hot_reload_task is not None:
            self._hot_reload_task.cancel()
        close_etcd = not self._is_closed
        if close_etcd:
            self.shutdown_heartbeat()
            self.logger.debug(f"Await closing all the batching queues")
            await asyncio.gather(*[q.close() for q in self._all_batch_queues()])
            await close_executor(self._executor)
            if self._job_info_client is not None:
                await self._job_info_client.close()
            self._is_closed = True

        try:
            self._sem_untrack_all(release=True)
        finally:
            if close_etcd:
                close_etcd_client(self._etcd_client)
        self.logger.debug(f"Request Handler closed")

    @staticmethod
    def _get_docs_matrix_from_request(
        requests: List["DataRequest"],
    ) -> Tuple[Optional[List["DocumentArray"]], Optional[Dict[str, "DocumentArray"]]]:
        """
        Returns a docs matrix from a list of DataRequest objects.

        :param requests: List of DataRequest objects
        :return: docs matrix and doc: list of DocumentArray objects
        """
        docs_map = {}
        docs_matrix = []
        for req in requests:
            docs_matrix.append(req.docs)
            docs_map[req.last_executor] = req.docs

        # to unify all length=0 DocumentArray (or any other results) will simply considered as None
        # otherwise, the executor has to handle [None, None, None] or [DocArray(0), DocArray(0), DocArray(0)]
        len_r = sum(len(r) for r in docs_matrix)
        if len_r == 0:
            docs_matrix = None

        return docs_matrix, docs_map

    @staticmethod
    def get_parameters_dict_from_request(
        requests: List["DataRequest"],
    ) -> "Dict":
        """
        Returns a parameters dict from a list of DataRequest objects.
        :param requests: List of DataRequest objects
        :return: parameters matrix: list of parameters (Dict) objects
        """
        key_result = WorkerRequestHandler._KEY_RESULT
        parameters = requests[0].parameters
        if key_result not in parameters.keys():
            parameters[key_result] = dict()
        # we only merge the results and make the assumption that the others params does not change during execution

        for req in requests:
            parameters[key_result].update(req.parameters.get(key_result, dict()))

        return parameters

    @staticmethod
    def get_docs_from_request(
        requests: List["DataRequest"],
    ) -> "DocumentArray":
        """
        Gets a field from the message

        :param requests: requests to get the docs from

        :returns: DocumentArray extracted from the field from all messages
        """
        if len(requests) > 1:
            result = DocumentArray(d for r in requests for d in getattr(r, "docs"))
        else:
            result = getattr(requests[0], "docs")

        return result

    @staticmethod
    def reduce(docs_matrix: List["DocumentArray"]) -> Optional["DocumentArray"]:
        """
        Reduces a list of DocumentArrays into one DocumentArray. Changes are applied to the first
        DocumentArray in-place.

        Reduction consists in reducing every DocumentArray in `docs_matrix` sequentially using
        :class:`DocumentArray`.:method:`reduce`.
        The resulting DocumentArray contains Documents of all DocumentArrays.
        If a Document exists in many DocumentArrays, data properties are merged with priority to the left-most
        DocumentArrays (that is, if a data attribute is set in a Document belonging to many DocumentArrays, the
        attribute value of the left-most DocumentArray is kept).
        Matches and chunks of a Document belonging to many DocumentArrays are also reduced in the same way.
        Other non-data properties are ignored.

        .. note::
            - Matches are not kept in a sorted order when they are reduced. You might want to re-sort them in a later
                step.
            - The final result depends on the order of DocumentArrays when applying reduction.

        :param docs_matrix: List of DocumentArrays to be reduced
        :return: the resulting DocumentArray
        """
        if docs_matrix:
            if not docarray_v2:
                da = docs_matrix[0]
                da.reduce_all(docs_matrix[1:])
            else:
                from docarray.utils.reduce import reduce_all

                da = reduce_all(docs_matrix)
            return da

    @staticmethod
    def reduce_requests(requests: List["DataRequest"]) -> "DataRequest":
        """
        Reduces a list of requests containing DocumentArrays into one request object. Changes are applied to the first
        request object in-place.

        Reduction consists in reducing every DocumentArray in `requests` sequentially using
        :class:`DocumentArray`.:method:`reduce`.
        The resulting DataRequest object contains Documents of all DocumentArrays inside requests.

        :param requests: List of DataRequest objects
        :return: the resulting DataRequest
        """
        response_request = requests[0]
        for i, worker_result in enumerate(requests):
            if worker_result.status.code == jina_pb2.StatusProto.SUCCESS:
                response_request = worker_result
                break
        docs_matrix, _ = WorkerRequestHandler._get_docs_matrix_from_request(requests)

        # Reduction is applied in-place to the first DocumentArray in the matrix
        da = WorkerRequestHandler.reduce(docs_matrix)
        WorkerRequestHandler.replace_docs(response_request, da)

        params = WorkerRequestHandler.get_parameters_dict_from_request(requests)
        WorkerRequestHandler.replace_parameters(response_request, params)

        return response_request

    # serving part
    async def process_single_data(
        self,
        request: DataRequest,
        context,
        http: bool = False,
        is_generator: bool = False,
    ) -> DataRequest:
        """
        Process the received requests and return the result as a new request

        :param request: the data request to process
        :param context: grpc context
        :param http: Flag indicating if it is used by the HTTP server for some optims
        :param is_generator: whether the request should be handled with streaming
        :returns: the response request
        """
        self.logger.debug("recv a process_single_data request")
        return await self.process_data(
            [request], context, http=http, is_generator=is_generator
        )

    async def stream_doc(
        self, request: SingleDocumentRequest, context: "grpc.aio.ServicerContext"
    ) -> SingleDocumentRequest:
        """
        Process the received requests and return the result as a new request, used for streaming behavior, one doc IN, several out

        :param request: the data request to process
        :param context: grpc context
        :yields: the response request
        """
        self.logger.debug("recv an stream_doc request")
        request_endpoint = self._executor.requests.get(
            request.header.exec_endpoint
        ) or self._executor.requests.get(__default_endpoint__)

        if request_endpoint is None:
            self.logger.debug(
                f"skip executor: endpoint mismatch. "
                f"Request endpoint: `{request.header.exec_endpoint}`. "
                "Available endpoints: "
                f'{", ".join(list(self._executor.requests.keys()))}'
            )
            yield request

        is_generator = getattr(request_endpoint.fn, "__is_generator__", False)
        if not is_generator:
            ex = ValueError("endpoint must be generator")
            self.logger.error(
                (
                    f"{ex!r}"
                    + f'\n add "--quiet-error" to suppress the exception details'
                    if not self.args.quiet_error
                    else ""
                ),
                exc_info=not self.args.quiet_error,
            )
            request.add_exception(ex)
            yield request
        else:
            request_schema = request_endpoint.request_schema
            data_request = DataRequest()
            data_request.header.exec_endpoint = request.header.exec_endpoint
            data_request.header.request_id = request.header.request_id
            if not docarray_v2:
                from docarray import Document

                data_request.data.docs = DocumentArray(
                    [Document.from_protobuf(request.document)]
                )
            else:
                from docarray import DocList

                data_request.data.docs = DocList[request_endpoint.request_schema](
                    [request_schema.from_protobuf(request.document)]
                )

            result = await self.process_data(
                [data_request], context, is_generator=is_generator
            )
            async for doc in result:
                if not isinstance(doc, request_endpoint.response_schema):
                    ex = ValueError(
                        f"output document type {doc.__class__.__name__} does not match the endpoint output type {request_endpoint.response_schema.__name__}"
                    )
                    self.logger.error(
                        (
                            f"{ex!r}"
                            + f'\n add "--quiet-error" to suppress the exception details'
                            if not self.args.quiet_error
                            else ""
                        ),
                        exc_info=not self.args.quiet_error,
                    )
                    req = SingleDocumentRequest()
                    req.add_exception(ex)
                else:
                    req = SingleDocumentRequest()
                    req.document_cls = doc.__class__
                    req.data.doc = doc

                self.logger.debug("yielding response")
                yield req

    async def endpoint_discovery(self, empty, context) -> jina_pb2.EndpointsProto:
        """
        Process the the call requested and return the list of Endpoints exposed by the Executor wrapped inside this Runtime

        :param empty: The service expects an empty protobuf message
        :param context: grpc context
        :returns: the response request
        """
        from google.protobuf import json_format

        self.logger.debug("recv an endpoint discovery request")
        endpoints_proto = jina_pb2.EndpointsProto()
        endpoints_proto.endpoints.extend(list(self._executor.requests.keys()))
        endpoints_proto.write_endpoints.extend(list(self._executor.write_endpoints))
        schemas = self._executor._get_endpoint_models_dict()
        if docarray_v2:
            from docarray.documents.legacy import LegacyDocument

            from marie.serve.runtimes.helper import _create_aux_model_doc_list_to_list

            legacy_doc_schema = LegacyDocument.schema()
            for endpoint_name, inner_dict in schemas.items():
                if inner_dict["input"]["model"].schema() == legacy_doc_schema:
                    inner_dict["input"]["model"] = legacy_doc_schema
                else:
                    inner_dict["input"]["model"] = _create_aux_model_doc_list_to_list(
                        inner_dict["input"]["model"]
                    ).schema()

                if inner_dict["output"]["model"].schema() == legacy_doc_schema:
                    inner_dict["output"]["model"] = legacy_doc_schema
                else:
                    inner_dict["output"]["model"] = _create_aux_model_doc_list_to_list(
                        inner_dict["output"]["model"]
                    ).schema()

                if inner_dict["parameters"]["model"] is not None:
                    inner_dict["parameters"]["model"] = inner_dict["parameters"][
                        "model"
                    ].schema()
        else:
            for endpoint_name, inner_dict in schemas.items():
                inner_dict["input"]["model"] = inner_dict["input"]["model"].schema()
                inner_dict["output"]["model"] = inner_dict["output"]["model"].schema()
                inner_dict["parameters"] = {}
        attempt = getattr(self._executor, '_attempt_worker', None)
        optional = getattr(self._executor, 'optional_claim_endpoint', None)
        metadata = []
        if optional:
            metadata.append(('marie-claim-endpoint', optional))
        if attempt is not None:
            metadata.append(('marie-attempt-v1', str(attempt.incarnation)))
        if metadata and context is not None:
            context.set_trailing_metadata(tuple(metadata))
        json_format.ParseDict(schemas, endpoints_proto.schemas)
        return endpoints_proto

    def _extract_tracing_context(
        self, metadata: "grpc.aio.Metadata"
    ) -> Optional["Context"]:
        if self.tracer:
            from opentelemetry.propagate import extract

            context = extract(dict(metadata))
            return context

        return None

    async def process_data(
        self,
        requests: List[DataRequest],
        context,
        http=False,
        is_generator: bool = False,
    ) -> DataRequest:
        """
        Process the received requests and return the result as a new request

        :param requests: the data requests to process
        :param context: grpc context
        :param http: Flag indicating if it is used by the HTTP server for some optims
        :param is_generator: whether the request should be handled with streaming
        :returns: the response request
        """
        with (
            MetricsTimer(self._receiving_request_seconds, self._metric_attributes),
            ExitStack() as log_scope,
        ):
            try:
                if self.logger.debug_enabled:
                    self.logger.debug(
                        f"recv DataRequest at {requests[0].header.exec_endpoint} with id: {requests[0].header.request_id}"
                    )

                if context is not None:
                    tracing_context = self._extract_tracing_context(
                        context.invocation_metadata()
                    )
                else:
                    tracing_context = None

                attempt = getattr(self._executor, '_attempt_worker', None)
                optional = getattr(self._executor, 'optional_claim_endpoint', None)
                if optional and context is not None:
                    headers = dict(context.invocation_metadata())
                    if 'marie-proof' in headers or 'marie-worker' in headers:
                        if (
                            attempt is None
                            or requests[0].header.exec_endpoint != optional
                        ):
                            raise PermissionError('Claim unavailable for this endpoint')
                        return await attempt.handle(self, requests, context)
                if (
                    attempt is not None
                    and not optional
                    and not self.is_dry_run(requests)
                ):
                    return await attempt.handle(self, requests, context)
                if len(requests) == 1:
                    job_id = (requests[0].parameters or {}).get("job_id")
                    if isinstance(job_id, str) and job_id:
                        log_scope.enter_context(MDC.request_scope(job_id))
                if is_generator:
                    result = await self.handle_generator(
                        requests=requests, tracing_context=tracing_context
                    )
                else:
                    result = await self.handle(
                        requests=requests, http=http, tracing_context=tracing_context
                    )

                if self._successful_requests_counter:
                    self._successful_requests_counter.add(
                        1, attributes=self._metric_attributes
                    )
                if self.logger.debug_enabled:
                    if isinstance(result, DataRequest):
                        self.logger.debug(
                            f"return DataRequest from {result.header.exec_endpoint} with id: {result.header.request_id}"
                        )
                return result
            except (RuntimeError, Exception) as ex:
                self.logger.error(
                    (
                        f"{ex!r}"
                        + f'\n add "--quiet-error" to suppress the exception details'
                        if not self.args.quiet_error
                        else ""
                    ),
                    exc_info=not self.args.quiet_error,
                )

                requests[0].add_exception(ex, self._executor)
                if context is not None:
                    context.set_trailing_metadata((("is-error", "true"),))
                if self._failed_requests_counter:
                    self._failed_requests_counter.add(
                        1, attributes=self._metric_attributes
                    )

                if (
                    self.args.exit_on_exceptions
                    and type(ex).__name__ in self.args.exit_on_exceptions
                ):
                    self.logger.info('Exiting because of "--exit-on-exceptions".')
                    raise RuntimeTerminated
                return requests[0]

    async def _status(self, empty, context) -> jina_pb2.JinaInfoProto:
        """
        Process the the call requested and return the JinaInfo of the Runtime

        :param empty: The service expects an empty protobuf message
        :param context: grpc context
        :returns: the response request
        """
        self.logger.debug("recv _status request")
        info_proto = jina_pb2.JinaInfoProto()
        version, env_info = get_full_version()
        for k, v in version.items():
            info_proto.jina[k] = str(v)
        for k, v in env_info.items():
            info_proto.envs[k] = str(v)
        return info_proto

    async def stream(
        self, request_iterator, context=None, *args, **kwargs
    ) -> AsyncIterator["Request"]:
        """
        stream requests from client iterator and stream responses back.

        :param request_iterator: iterator of requests
        :param context: context of the grpc call
        :param args: positional arguments
        :param kwargs: keyword arguments
        :yield: responses to the request
        """
        self.logger.debug("recv a stream request")
        async for request in request_iterator:
            yield await self.process_data([request], context)

    Call = stream

    def _create_snapshot_status(
        self,
        snapshot_directory: str,
    ) -> "jina_pb2.SnapshotStatusProto":
        _id = str(uuid.uuid4())
        self.logger.debug(f"Generated snapshot id: {_id}")
        return jina_pb2.SnapshotStatusProto(
            id=jina_pb2.SnapshotId(value=_id),
            status=jina_pb2.SnapshotStatusProto.Status.RUNNING,
            snapshot_file=os.path.join(
                os.path.join(snapshot_directory, _id), "state.bin"
            ),
        )

    def _create_restore_status(
        self,
    ) -> "jina_pb2.SnapshotStatusProto":
        _id = str(uuid.uuid4())
        self.logger.debug(f"Generated restore id: {_id}")
        return jina_pb2.RestoreSnapshotStatusProto(
            id=jina_pb2.RestoreId(value=_id),
            status=jina_pb2.RestoreSnapshotStatusProto.Status.RUNNING,
        )

    async def snapshot(self, request, context) -> "jina_pb2.SnapshotStatusProto":
        """
        method to start a snapshot process of the Executor
        :param request: the empty request
        :param context: grpc context

        :return: the status of the snapshot
        """
        self.logger.debug("Calling snapshot")
        if (
            self._snapshot
            and self._snapshot_thread
            and self._snapshot_thread.is_alive()
        ):
            raise RuntimeError(
                f"A snapshot with id {self._snapshot.id.value} is currently in progress. Cannot start another."
            )
        else:
            self._snapshot = self._create_snapshot_status(
                self._snapshot_parent_directory,
            )
            self._did_snapshot_raise_exception = threading.Event()
            self._snapshot_thread = threading.Thread(
                target=self._executor._run_snapshot,
                args=(self._snapshot.snapshot_file, self._did_snapshot_raise_exception),
            )
            self._snapshot_thread.start()
            return self._snapshot

    async def snapshot_status(
        self, request: "jina_pb2.SnapshotId", context
    ) -> "jina_pb2.SnapshotStatusProto":
        """
        method to start a snapshot process of the Executor
        :param request: the snapshot Id to get the status from
        :param context: grpc context

        :return: the status of the snapshot
        """
        self.logger.debug(
            f'Checking status of snapshot with ID of request {request.value} and current snapshot {self._snapshot.id.value if self._snapshot else "DOES NOT EXIST"}'
        )
        if not self._snapshot or (self._snapshot.id.value != request.value):
            return jina_pb2.SnapshotStatusProto(
                id=jina_pb2.SnapshotId(value=request.value),
                status=jina_pb2.SnapshotStatusProto.Status.NOT_FOUND,
            )
        elif self._snapshot_thread and self._snapshot_thread.is_alive():
            return jina_pb2.SnapshotStatusProto(
                id=jina_pb2.SnapshotId(value=request.value),
                status=jina_pb2.SnapshotStatusProto.Status.RUNNING,
            )
        elif self._snapshot_thread and not self._snapshot_thread.is_alive():
            status = jina_pb2.SnapshotStatusProto.Status.SUCCEEDED
            if self._did_snapshot_raise_exception.is_set():
                status = jina_pb2.SnapshotStatusProto.Status.FAILED
            self._did_snapshot_raise_exception = None
            return jina_pb2.SnapshotStatusProto(
                id=jina_pb2.SnapshotId(value=request.value),
                status=status,
            )

        return jina_pb2.SnapshotStatusProto(
            id=jina_pb2.SnapshotId(value=request.value),
            status=jina_pb2.SnapshotStatusProto.Status.NOT_FOUND,
        )

    async def restore(self, request: "jina_pb2.RestoreSnapshotCommand", context):
        """
        method to start a restore process of the Executor
        :param request: the command request with the path from where to restore the Executor
        :param context: grpc context

        :return: the status of the snapshot
        """
        self.logger.debug(f"Calling restore")
        if self._restore and self._restore_thread and self._restore_thread.is_alive():
            raise RuntimeError(
                f"A restore with id {self._restore.id.value} is currently in progress. Cannot start another."
            )
        else:
            self._restore = self._create_restore_status()
            self._did_restore_raise_exception = threading.Event()
            self._restore_thread = threading.Thread(
                target=self._executor._run_restore,
                args=(request.snapshot_file, self._did_restore_raise_exception),
            )
            self._restore_thread.start()
        return self._restore

    async def restore_status(
        self, request, context
    ) -> "jina_pb2.RestoreSnapshotStatusProto":
        """
        method to start a snapshot process of the Executor
        :param request: the request with the Restore ID from which to get status
        :param context: grpc context

        :return: the status of the snapshot
        """
        self.logger.debug(
            f'Checking status of restore with ID of request {request.value} and current restore {self._restore.id.value if self._restore else "DOES NOT EXIST"}'
        )
        if not self._restore or (self._restore.id.value != request.value):
            return jina_pb2.RestoreSnapshotStatusProto(
                id=jina_pb2.RestoreId(value=request.value),
                status=jina_pb2.RestoreSnapshotStatusProto.Status.NOT_FOUND,
            )
        elif self._restore_thread and self._restore_thread.is_alive():
            return jina_pb2.RestoreSnapshotStatusProto(
                id=jina_pb2.RestoreId(value=request.value),
                status=jina_pb2.RestoreSnapshotStatusProto.Status.RUNNING,
            )
        elif self._restore_thread and not self._restore_thread.is_alive():
            status = jina_pb2.RestoreSnapshotStatusProto.Status.SUCCEEDED
            if self._did_restore_raise_exception.is_set():
                status = jina_pb2.RestoreSnapshotStatusProto.Status.FAILED
            self._did_restore_raise_exception = None
            return jina_pb2.RestoreSnapshotStatusProto(
                id=jina_pb2.RestoreId(value=request.value),
                status=status,
            )

        return jina_pb2.RestoreSnapshotStatusProto(
            id=jina_pb2.RestoreId(value=request.value),
            status=jina_pb2.RestoreSnapshotStatusProto.Status.NOT_FOUND,
        )

    def _init_job_info_client(
        self, kv_store_kwargs: Optional[Dict]
    ) -> Optional[JobInfoStorageClient]:
        if kv_store_kwargs is None:
            self.logger.warning(
                "kv_store_kwargs is not provided, job info client will not be initialized"
            )
            return None
        expected_keys = [
            "provider",
            "hostname",
            "port",
            "username",
            "password",
            "database",
        ]
        if not all(key in kv_store_kwargs for key in expected_keys):
            raise ValueError(
                f"kv_store_kwargs must contain the following keys: {expected_keys}"
            )
        storage = PostgreSQLKV(config=kv_store_kwargs, reset=False)
        return JobInfoStorageClient(storage)

    def is_dry_run(self, requests: List["DataRequest"]) -> bool:
        """Check if the request is a dry run."""
        if not requests or not requests[0].header:
            return False
        exec_endpoint: str = requests[0].header.exec_endpoint
        if exec_endpoint not in self._executor.requests:
            if __default_endpoint__ in self._executor.requests:
                exec_endpoint = __default_endpoint__
        if exec_endpoint == __dry_run_endpoint__:
            return True
        return False

    async def _record_failed_job(
        self,
        job_id: str,
        requests: List["DataRequest"],
        e: Optional[Exception],
        metadata_attributes: Optional[Dict],
        return_data: Any = None,
        *,
        expected_attempt: tuple[str, str] | None = None,
    ) -> None:
        self.logger.info(f"[lifecycle] Recording job failure for {job_id} - {e}")
        if self.is_dry_run(requests):
            self.logger.debug(
                f"Dry run mode - skipping job failure recording for {job_id}"
            )
            return
        dag_id = metadata_attributes.get("dag_id") if metadata_attributes else None

        # TODO :
        #   We will need to set to the UNKNOWN state from the JobSupervisor after the node failed N attempts
        #   or the health check failed N times.

        # Always untrack & release on terminal
        self.logger.info(f"[lifecycle] Calling _sem_untrack for failed job {job_id}")
        scheduler_trace(
            "executor_slot_release_start",
            job_id=job_id,
            dag_id=dag_id,
            deployment=self._deployment,
            terminal_status=JobStatus.FAILED.value,
        )
        release_result = self._sem_untrack(
            job_id, release=True, expected_attempt=expected_attempt
        )
        release_fields = _semaphore_release_trace_fields(release_result)
        scheduler_trace(
            (
                "executor_slot_released"
                if release_fields["released"]
                else "executor_slot_release_failed"
            ),
            job_id=job_id,
            dag_id=dag_id,
            deployment=self._deployment,
            terminal_status=JobStatus.FAILED.value,
            **release_fields,
        )

        if job_id is not None and self._job_info_client is not None:
            try:
                silence_exceptions = strtobool(
                    os.environ.get("MARIE_SILENCE_EXCEPTIONS", "false")
                )
                exc = serialize_error(
                    e,
                    return_data,
                    default_message="Internal Server Error - request handler failed",
                    silence_exceptions=silence_exceptions,
                )

                request_attributes = self._request_attributes(requests)
                if metadata_attributes:
                    request_attributes.update(metadata_attributes)

                scheduler_trace(
                    "executor_terminal_status_write_started",
                    job_id=job_id,
                    dag_id=dag_id,
                    deployment=self._deployment,
                    status=JobStatus.FAILED.value,
                )
                await self._job_info_client.put_status(
                    job_id,
                    JobStatus.FAILED,
                    expected_attempt=expected_attempt,
                    jobinfo_replace_kwargs={
                        "runtime_env": {
                            "attributes": request_attributes,
                            "error": exc,
                        }
                    },
                )
                scheduler_trace(
                    "executor_failed_recorded",
                    job_id=job_id,
                    dag_id=dag_id,
                    deployment=self._deployment,
                    error_type=exc["type"],
                )
            except Exception as e:
                self.logger.error(f"Error recording job status FAILED {job_id} : {e}")
        self._schedule_deployment_ready_after_terminal(
            job_id=job_id,
            dag_id=dag_id,
            terminal_status=JobStatus.FAILED.value,
        )

    async def _record_started_job(
        self, job_id: str, requests: List["DataRequest"], params
    ):
        if self.is_dry_run(requests):
            return

        run_owner = params.get("run_owner") if params else None
        run_attempt_id = params.get("run_attempt_id") if params else None
        scheduler_managed = bool(run_owner or run_attempt_id)
        if scheduler_managed and (not run_owner or not run_attempt_id):
            raise RuntimeError(
                f"Incomplete durable run identity for job {job_id}: "
                f"run_owner={run_owner}, run_attempt_id={run_attempt_id}"
            )
        if scheduler_managed and self._job_info_client is None:
            raise RuntimeError(
                "Worker admission requires the scheduler's PostgreSQL job store"
            )

        self.logger.info(f"Record job started: {job_id}")
        self._worker_state = health_pb2.HealthCheckResponse.ServingStatus.SERVING
        dag_id = params.get("dag_id") if params is not None else None
        scheduler_trace(
            "executor_start_recording",
            job_id=job_id,
            dag_id=dag_id,
            deployment=self._deployment,
            runtime_name=self.args.name,
        )

        try:
            await asyncio.to_thread(self._set_deployment_status, self._worker_state)
        except Exception as set_status_error:
            self.logger.error(
                f"Failed to set SERVING during _record_started_job: {set_status_error}"
            )

        slot_type = self._deployment
        tracked = self._sem_track(
            job_id,
            slot_type,
            run_attempt_id=run_attempt_id,
            ttl=self._sem_default_ttl,
        )
        if scheduler_managed and not tracked:
            raise RuntimeError(
                f"Semaphore ticket rejected for job {job_id}, "
                f"run_attempt_id={run_attempt_id}"
            )
        if not scheduler_managed and not tracked:
            self.logger.warning(
                f"[sem] legacy request is running without tracked capacity: {job_id}"
            )
        scheduler_trace(
            "executor_slot_tracking_result",
            job_id=job_id,
            dag_id=dag_id,
            deployment=self._deployment,
            slot_type=slot_type,
            ttl_seconds=self._sem_default_ttl,
            run_attempt_id=run_attempt_id,
            tracked=tracked,
        )

        if job_id is not None and self._job_info_client is not None:
            try:
                self.logger.info(
                    f"[lifecycle] Recording RUNNING status for job {job_id}"
                )
                recorded = await self._job_info_client.put_status(
                    job_id,
                    JobStatus.RUNNING,
                    expected_attempt=get_job_attempt(run_owner, run_attempt_id),
                    **(
                        {
                            "worker_lease_seconds": params.get(
                                "run_lease_seconds", self._sem_default_ttl
                            )
                        }
                        if scheduler_managed
                        else {}
                    ),
                    jobinfo_replace_kwargs={
                        "runtime_env": {
                            # "params": params,
                            "attributes": self._request_attributes(requests),
                        }
                    },
                )
            except Exception as e:
                self.logger.error(f"Error recording job status RUNNING {job_id} : {e}")
                if scheduler_managed:
                    self._sem_untrack(
                        job_id,
                        release=isinstance(e, InactiveRunAttempt),
                        expected_attempt=(run_owner, run_attempt_id),
                    )
                    self._schedule_deployment_ready_after_terminal(
                        job_id, dag_id, "admission_failed"
                    )
                    raise
                return
            if scheduler_managed and recorded is None:
                self._sem_untrack(job_id, expected_attempt=(run_owner, run_attempt_id))
                self._schedule_deployment_ready_after_terminal(
                    job_id, dag_id, "stale_attempt"
                )
                raise RuntimeError(
                    f"Run attempt {run_attempt_id} is no longer active for job {job_id}"
                )
            scheduler_trace(
                "executor_running_recorded",
                job_id=job_id,
                dag_id=dag_id,
                deployment=self._deployment,
            )

    async def _record_successful_job(
        self,
        job_id: str,
        requests: List["DataRequest"],
        metadata_attributes: Optional[Dict],
        return_data: Any = None,
        *,
        expected_attempt: tuple[str, str] | None = None,
    ):
        if self.is_dry_run(requests):
            self.logger.debug(
                f"Dry run mode - skipping job success recording for {job_id}"
            )
            return
        try:
            suspension = self._job_suspension(return_data)
            output = self._job_output(return_data)
        except ValueError as exc:
            await self._record_failed_job(
                job_id,
                requests,
                exc,
                metadata_attributes,
                expected_attempt=expected_attempt,
            )
            return
        dag_id = metadata_attributes.get("dag_id") if metadata_attributes else None

        status = JobStatus.SUSPENDED if suspension is not None else JobStatus.SUCCEEDED

        self.logger.info(
            f"[lifecycle] Recording job outcome {status.value} for {job_id}"
        )

        # Always untrack & release on terminal
        self.logger.info(f"[lifecycle] Calling _sem_untrack for finished job {job_id}")
        scheduler_trace(
            "executor_slot_release_start",
            job_id=job_id,
            dag_id=dag_id,
            deployment=self._deployment,
            terminal_status=status.value,
        )
        release_result = self._sem_untrack(
            job_id, release=True, expected_attempt=expected_attempt
        )
        release_fields = _semaphore_release_trace_fields(release_result)
        scheduler_trace(
            (
                "executor_slot_released"
                if release_fields["released"]
                else "executor_slot_release_failed"
            ),
            job_id=job_id,
            dag_id=dag_id,
            deployment=self._deployment,
            terminal_status=status.value,
            **release_fields,
        )

        if job_id is not None and self._job_info_client is not None:
            try:
                request_attributes = self._request_attributes(requests)
                if metadata_attributes:
                    request_attributes.update(metadata_attributes)

                scheduler_trace(
                    "executor_terminal_status_write_started",
                    job_id=job_id,
                    dag_id=dag_id,
                    deployment=self._deployment,
                    status=status.value,
                )
                runtime_env = {'attributes': request_attributes}
                if suspension is not None:
                    runtime_env['job_suspension'] = suspension
                elif output is not None:
                    runtime_env["job_output"] = output
                elif isinstance(return_data, DocumentArray):
                    runtime_env['output'] = json.loads(return_data.to_json())
                elif isinstance(return_data, (dict, list)):
                    reference = (
                        return_data.get('input_ref')
                        if isinstance(return_data, dict)
                        else None
                    )
                    if (
                        isinstance(reference, dict)
                        and reference.get('kind') == 'extraction'
                    ):
                        runtime_env['output'] = {'input_ref': reference}
                    else:
                        runtime_env['output'] = return_data
                await self._job_info_client.put_status(
                    job_id,
                    status,
                    expected_attempt=expected_attempt,
                    jobinfo_replace_kwargs={"runtime_env": runtime_env},
                )
                scheduler_trace(
                    (
                        'executor_suspended_recorded'
                        if suspension is not None
                        else 'executor_success_recorded'
                    ),
                    job_id=job_id,
                    dag_id=dag_id,
                    deployment=self._deployment,
                )
            except Exception as e:
                self.logger.error(
                    f"Error recording job status {status.value} {job_id} : {e}"
                )
        self._schedule_deployment_ready_after_terminal(
            job_id=job_id,
            dag_id=dag_id,
            terminal_status=status.value,
        )

    def _request_attributes(self, requests: List["DataRequest"]) -> Dict:
        exec_endpoint: str = requests[0].header.exec_endpoint
        if exec_endpoint not in self._executor.requests:
            if __default_endpoint__ in self._executor.requests:
                exec_endpoint = __default_endpoint__

        return {
            "executor_endpoint": exec_endpoint,
            "executor": self._executor.__class__.__name__,
            "runtime_name": self.args.name,
            "host": get_ip_address(flush_cache=False),
        }

    def _schedule_deployment_ready_after_terminal(
        self, job_id: str, dag_id: Optional[str], terminal_status: str
    ) -> None:
        task = asyncio.create_task(
            self._mark_deployment_ready_after_terminal(
                job_id=job_id,
                dag_id=dag_id,
                terminal_status=terminal_status,
            )
        )
        self._readiness_update_tasks.add(task)
        task.add_done_callback(self._readiness_update_tasks.discard)

    async def _mark_deployment_ready_after_terminal(
        self, job_id: str, dag_id: Optional[str], terminal_status: str
    ) -> None:
        scheduler_trace(
            "executor_readiness_update_start",
            job_id=job_id,
            dag_id=dag_id,
            deployment=self._deployment,
            terminal_status=terminal_status,
        )
        try:
            updated = await asyncio.to_thread(self._set_deployment_ready_if_idle)
        except Exception as exc:
            self.logger.error(
                f"Failed to set NOT_SERVING after terminal job {job_id}: {exc}"
            )
            scheduler_trace(
                "executor_readiness_update_failed",
                job_id=job_id,
                dag_id=dag_id,
                deployment=self._deployment,
                terminal_status=terminal_status,
                error=repr(exc),
            )
            return

        if not updated:
            scheduler_trace(
                "executor_readiness_update_skipped",
                job_id=job_id,
                dag_id=dag_id,
                deployment=self._deployment,
                terminal_status=terminal_status,
                active_tickets=list(self._active_sem_tickets.keys()),
            )
            return

        scheduler_trace(
            "executor_readiness_updated",
            job_id=job_id,
            dag_id=dag_id,
            deployment=self._deployment,
            terminal_status=terminal_status,
        )

        if self._active_sem_tickets:
            scheduler_trace(
                "executor_readiness_update_race",
                job_id=job_id,
                dag_id=dag_id,
                deployment=self._deployment,
                terminal_status=terminal_status,
                active_tickets=list(self._active_sem_tickets.keys()),
            )
            await asyncio.to_thread(
                self._set_deployment_status,
                health_pb2.HealthCheckResponse.ServingStatus.SERVING,
            )

    def _set_deployment_ready_if_idle(self) -> bool:
        if self._active_sem_tickets:
            return False
        self._set_deployment_status(
            health_pb2.HealthCheckResponse.ServingStatus.NOT_SERVING
        )
        return True

    def _set_deployment_status(
        self, status: health_pb2.HealthCheckResponse.ServingStatus
    ):
        """
        Centralized status transition:
          - Log transition
          - Update local state
          - Reflect into /status (worker-owned, via StatusStore)
          - Start/stop status heartbeat
        """
        now = time.time()
        name = health_pb2.HealthCheckResponse.ServingStatus.Name(status)

        if self._last_logged_status != status:
            self.logger.info(f"Setting deployment status: {name}")
            self._last_logged_status = status
            self._last_status_log_ts = now
        elif (now - self._last_status_log_ts) >= self._status_log_interval:
            self.logger.debug(f"Reaffirming deployment status: {name}")
            self._last_status_log_ts = now

        if status != self._worker_state:
            self.logger.info(
                f"Updating deployment status from "
                f"{health_pb2.HealthCheckResponse.ServingStatus.Name(self._worker_state)} "
                f"to {name}"
            )

        # Update local state immediately
        self._worker_state = status
        try:
            if status == health_pb2.HealthCheckResponse.ServingStatus.SERVING:
                # Busy: ensure claim exists with SERVING semantics
                self._claim_and_mark_serving()
            elif status in (
                health_pb2.HealthCheckResponse.ServingStatus.NOT_SERVING,
                health_pb2.HealthCheckResponse.ServingStatus.SERVICE_UNKNOWN,
                health_pb2.HealthCheckResponse.ServingStatus.UNKNOWN,
            ):
                # Idle/ready: explicitly claim and publish NOT_SERVING
                self._claim_and_mark_ready()
            else:
                # Rare: write status directly
                try:
                    epoch = self._status_epoch
                    if epoch is None:
                        return
                    self._status_store.set_status(
                        self._node,
                        self._deployment,
                        self._worker_id,
                        status,
                        epoch=epoch,
                    )
                except Exception as e:
                    self.logger.debug(f"set_status({name}) error: {e}")
        except Exception as exc:
            self.logger.error(f"Failed to reflect status '{name}' into /status: {exc}")

    def _reclaim_status(self) -> Optional[bool]:
        with self._lease_reacquire_lock:
            if self._hb_supervisor_stop.is_set():
                return None
            if self._etcd_client.get_connection_state() in (
                ConnectionState.DISCONNECTED,
                ConnectionState.RECONNECTING,
                ConnectionState.FAILED,
            ):
                return None

            if self._status_epoch is not None:
                current = self._status_store.read(self._node, self._deployment)
                if current is not None and (
                    current.owner != self._worker_id
                    or current.epoch != self._status_epoch
                ):
                    return False

            desired = self._desired_store.get(self._node, self._deployment)
            if not desired or desired.phase != "SCHEDULED":
                return None

            if self._hb_supervisor_stop.is_set():
                return None
            if self._worker_state == HealthCheckResponse.ServingStatus.SERVING:
                return self._claim_and_mark_serving()
            return self._claim_and_mark_ready()

    def _status_heartbeat_once(self) -> Optional[bool]:
        if self._hb_supervisor_stop.is_set():
            return None
        connection_state = self._etcd_client.get_connection_state()
        if connection_state in (
            ConnectionState.DISCONNECTED,
            ConnectionState.RECONNECTING,
            ConnectionState.FAILED,
        ):
            self.logger.debug(
                f"Skipping heartbeat - connection state: {connection_state.name}"
            )
            return None

        now = time.monotonic()
        persist_timestamp = (
            now - self._last_status_heartbeat_write
            >= self._status_heartbeat_write_interval
        )
        epoch = self._status_epoch
        ok = epoch is not None and self._status_store.heartbeat(
            self._node,
            self._deployment,
            self._worker_id,
            epoch=epoch,
            persist_timestamp=persist_timestamp,
        )
        if ok and persist_timestamp:
            self._last_status_heartbeat_write = now
        if not ok:
            ok = self._reclaim_status()
        connection_state = self._etcd_client.get_connection_state()
        if not self._hb_supervisor_stop.is_set() and connection_state not in (
            ConnectionState.DISCONNECTED,
            ConnectionState.RECONNECTING,
            ConnectionState.FAILED,
        ):
            self._sem_renew_all_if_due()
        return ok

    def setup_heartbeat(self) -> None:
        self.logger.info("Calling heartbeat setup")

        self._etcd_client.add_connection_event_handler(
            ConnectionState.CONNECTED, self._on_etcd_connected
        )
        self._etcd_client.add_connection_event_handler(
            ConnectionState.DISCONNECTED, self._on_etcd_disconnected
        )
        self._etcd_client.add_connection_event_handler(
            ConnectionState.RECONNECTING, self._on_etcd_reconnecting
        )
        self._etcd_client.add_connection_event_handler(
            ConnectionState.FAILED, self._on_etcd_failed
        )

        def _heartbeat_setup() -> None:
            self.logger.debug(
                f"Starting heartbeat thread, interval: {self._heartbeat_time}s"
            )
            consecutive_failures = 0
            max_consecutive_failures = 3

            if self._hb_supervisor_stop.wait(self._heartbeat_time):
                return

            while not self._hb_supervisor_stop.is_set():
                if self._status_hb_stop.is_set():
                    if self._hb_supervisor_stop.wait(
                        next_heartbeat_delay(self._base_heartbeat)
                    ):
                        break
                    continue

                try:
                    ok = self._status_heartbeat_once()
                    if ok is None:
                        consecutive_failures = 0
                    elif ok:
                        if consecutive_failures:
                            self.logger.info(
                                f"Status heartbeat recovered after {consecutive_failures} failures"
                            )
                        consecutive_failures = 0
                    else:
                        consecutive_failures += 1
                        self.logger.debug(
                            "Status heartbeat: status doc missing or owner mismatch "
                            f"(consecutive failures: {consecutive_failures}/"
                            f"{max_consecutive_failures})"
                        )
                        if consecutive_failures == max_consecutive_failures:
                            current_status = self._status_store.read(
                                self._node, self._deployment
                            )
                            self.logger.error(
                                "Repeated heartbeat failures. Current status in etcd: "
                                f"{current_status}, expected owner: {self._worker_id}"
                            )
                except Exception as error:
                    if self._hb_supervisor_stop.is_set():
                        break
                    if is_poisoned_lease_client_error(error):
                        self._status_lease_invalidator()
                        self.logger.debug(
                            f"Status heartbeat waiting for etcd reconnect: {error}"
                        )
                    elif _is_missing_lease_error(error):
                        self._status_lease_invalidator()
                        try:
                            reclaimed = self._reclaim_status()
                        except Exception as reclaim_error:
                            if self._hb_supervisor_stop.is_set():
                                break
                            if is_poisoned_lease_client_error(reclaim_error):
                                self._status_lease_invalidator()
                                self.logger.debug(
                                    "Status heartbeat waiting for etcd reconnect: "
                                    f"{reclaim_error}"
                                )
                            else:
                                self.logger.error(
                                    f"status heartbeat recovery failed: {reclaim_error}"
                                )
                        else:
                            if reclaimed is False:
                                self.logger.warning(
                                    "Status heartbeat could not reclaim status ownership"
                                )
                    else:
                        self.logger.error(
                            f"status heartbeat error (non-fatal): {error}"
                        )

                if self._hb_supervisor_stop.wait(
                    next_heartbeat_delay(self._base_heartbeat)
                ):
                    break

        self._status_hb_thread = threading.Thread(target=_heartbeat_setup, daemon=True)
        self._status_hb_thread.start()

    def _on_etcd_connected(self, event):
        """Handle etcd connection established."""
        if self._hb_supervisor_stop.is_set():
            return
        self.logger.info("Request handler: etcd connection established")
        current_state = self._etcd_client.get_connection_state()
        self.logger.info(f"Event handler - connection state is now: {current_state}")

        self._status_lease_invalidator()
        try:
            reclaimed = self._reclaim_status()
            if reclaimed is None:
                return
            if reclaimed is False:
                self.logger.warning(
                    "Could not re-claim status after reconnect; another owner may hold it"
                )
            elif self._worker_state == HealthCheckResponse.ServingStatus.SERVING:
                self.logger.info("Re-claimed status as SERVING after reconnect")
            else:
                self.logger.info("Re-claimed status as NOT_SERVING after reconnect")
        except Exception as e:
            self.logger.warning(f"post-reconnect status reassert failed: {e}")

    def _on_etcd_disconnected(self, event):
        """Handle etcd connection lost."""
        self._status_lease_invalidator()
        self.logger.warning(f"Request handler: etcd connection lost - {event.error}")
        current_state = self._etcd_client.get_connection_state()
        self.logger.info(f"Event handler - connection state is now: {current_state}")

    def _on_etcd_reconnecting(self, event):
        """Handle etcd reconnection attempt."""
        self.logger.info("Request handler: etcd reconnection in progress")
        current_state = self._etcd_client.get_connection_state()
        self.logger.info(f"Event handler - connection state is now: {current_state}")

    def _on_etcd_failed(self, event):
        """Handle etcd connection failed permanently."""
        self.logger.error(
            f"Request handler: etcd connection failed permanently - {event.error}"
        )
        current_state = self._etcd_client.get_connection_state()
        self.logger.info(f"Event handler - connection state is now: {current_state}")

    def _status_lease_getter(self):
        # Cache key can be per (node,deployment)
        return self._status_lease_cache.get_or_refresh(
            f"{self._node}/{self._deployment}"
        )

    def _status_lease_invalidator(self):
        self._last_status_heartbeat_write = 0.0
        self._status_lease_cache.invalidate(f"{self._node}/{self._deployment}")

    def _claim_and_mark(
        self,
        *,
        initial_status: HealthCheckResponse.ServingStatus,
        final_apply: Callable[[int], bool],
        log_action: str,
    ) -> bool:
        """
        Common helper to claim /status (epoch-fenced) and then apply a final status transition.

        Args:
            initial_status: Status to write as part of the claim (what the doc should be set to
                            _during_ the claim handshake).
            final_apply: Callable that applies the final state using the claimed epoch.
            log_action: Short string used in logs to indicate the action (e.g., 'claim+serving').

        Returns:
            True if we own the status doc for the current epoch and applied (or confirmed) the final state;
            False if we couldn't claim or are out-of-epoch.
        """
        self.logger.debug(
            f"Request handler: {log_action} {self._node}/{self._deployment}"
        )

        d = self._desired_store.get(self._node, self._deployment)
        if not d or d.phase != "SCHEDULED":
            # Missing intent is normal on boot, before the first dispatch.
            if initial_status == HealthCheckResponse.ServingStatus.SERVING:
                reason = f"phase={d.phase}" if d else "missing desired state"
                self.logger.warning(
                    f"Cannot publish SERVING for {self._node}/{self._deployment}: {reason}"
                )
            return False

        # Attempt to claim with the provided initial status.
        # This is idempotent and safe against already-claimed docs for the same owner/epoch.
        claimed = self._status_store.claim(
            self._node,
            self._deployment,
            self._worker_id,
            d.epoch,
            initial_status=initial_status,
        )

        # Read back to verify ownership & epoch fencing
        st = self._status_store.read(self._node, self._deployment)

        eval_cond = claimed or (
            st and st.owner == self._worker_id and st.epoch == d.epoch
        )
        if eval_cond:
            try:
                applied = final_apply(d.epoch)
                if applied:
                    with self._status_epoch_lock:
                        self._status_epoch = max(self._status_epoch or 0, d.epoch)
                else:
                    self.logger.warning(
                        f"Status update rejected for {self._worker_id} "
                        f"action={log_action} epoch={d.epoch}"
                    )
                return applied
            except Exception as e:
                self.logger.warning(
                    f"Status update failed for {self._worker_id} "
                    f"action={log_action} epoch={d.epoch}: {e}"
                )
                return False

        self.logger.warning(
            f"Status claim rejected for {self._worker_id} action={log_action} "
            f"desired_epoch={d.epoch} owner={st.owner if st else None} "
            f"status_epoch={st.epoch if st else None}"
        )
        return False

    def _safe_deployment_status_details(self) -> Dict[str, Any]:
        try:
            return self._executor.deployment_status_details()
        except Exception as error:
            self.logger.warning(
                f"Could not collect executor deployment status details: {error}"
            )
            return {}

    def _claim_and_mark_serving(self) -> bool:
        """
        Claim /status and set SERVING (busy).
        Safe if already claimed by this worker; no-op if another owner wrote it.
        """
        return self._claim_and_mark(
            initial_status=HealthCheckResponse.ServingStatus.SERVING,
            final_apply=lambda epoch: self._status_store.set_serving(
                self._node,
                self._deployment,
                self._worker_id,
                details=self._safe_deployment_status_details(),
                epoch=epoch,
            ),
            log_action="claim+serving",
        )

    def _claim_and_mark_ready(self) -> bool:
        """
        Claim /status and set NOT_SERVING (idle/ready).
        Safe if already claimed by this worker; idempotent across reconnects.
        """
        return self._claim_and_mark(
            initial_status=HealthCheckResponse.ServingStatus.NOT_SERVING,
            final_apply=lambda epoch: self._status_store.set_not_serving(
                self._node,
                self._deployment,
                self._worker_id,
                details=self._safe_deployment_status_details(),
                epoch=epoch,
            ),
            log_action="claim+ready",
        )

    def _start_status_heartbeat(self):
        """Enable the existing heartbeat loop started in setup_heartbeat()."""
        # allow the already-running thread to emit heartbeats
        self._status_hb_stop.clear()

        try:
            epoch = self._status_epoch
            if epoch is not None and self._status_store.heartbeat(
                self._node,
                self._deployment,
                self._worker_id,
                epoch=epoch,
            ):
                self._last_status_heartbeat_write = time.monotonic()
        except Exception as e:
            self.logger.warning(f"one-shot status heartbeat failed (non-fatal): {e}")

    def _stop_status_heartbeat(self):
        self._status_hb_stop.set()

    def shutdown_heartbeat(self) -> None:
        self._stop_status_heartbeat()
        self._hb_supervisor_stop.set()
        self._etcd_client.remove_connection_event_handler(
            ConnectionState.CONNECTED, self._on_etcd_connected
        )
        self._etcd_client.remove_connection_event_handler(
            ConnectionState.DISCONNECTED, self._on_etcd_disconnected
        )
        self._etcd_client.remove_connection_event_handler(
            ConnectionState.RECONNECTING, self._on_etcd_reconnecting
        )
        self._etcd_client.remove_connection_event_handler(
            ConnectionState.FAILED, self._on_etcd_failed
        )
        if self._status_hb_thread and self._status_hb_thread.is_alive():
            self._status_hb_thread.join(timeout=2.0)

    def _sem_track(
        self,
        job_id: str,
        slot_type: str,
        *,
        run_attempt_id: str | None,
        ttl: int | None = None,
    ) -> bool:
        """
        Adopt the scheduler's ticket for a durable run attempt. Legacy requests
        without attempt identity retain the previous renew-or-reserve behavior.
        """
        if not job_id or not slot_type:
            return False
        if run_attempt_id is None:
            return self._sem_track_legacy(job_id, slot_type, ttl=ttl)

        ttl = int(ttl or self._sem_default_ttl)
        owner = job_id  # must match supervisor's owner / scheduler

        with self._sem_ticket_lock:
            active = self._active_sem_tickets.get(job_id)
            if active and active.get("run_attempt_id") == run_attempt_id:
                raise WorkerAttemptAlreadyRunning(
                    f"Run attempt {run_attempt_id} already started"
                )
            try:
                ok = self._semaphore.validate_holder(
                    slot_type,
                    job_id,
                    owner=owner,
                    run_attempt_id=run_attempt_id,
                )
                if not ok:
                    self.logger.error(
                        f"[sem] could not adopt ticket {job_id}@{slot_type} "
                        f"for run_attempt_id={run_attempt_id}"
                    )
                    return False

                self._active_sem_tickets[job_id] = {
                    "slot": slot_type,
                    "ttl": ttl,
                    "last": time.monotonic(),
                    "owner": owner,
                    "run_attempt_id": run_attempt_id,
                }
                self.logger.debug(
                    f"[sem] adopted ticket {job_id} for slot '{slot_type}' (ttl={ttl}, owner={owner})"
                )
                return True
            except Exception as e:
                self.logger.error(
                    f"[sem] adopt/track failed for {job_id}@{slot_type}: {e}"
                )
                return False

    def _sem_track_legacy(
        self, job_id: str, slot_type: str, *, ttl: int | None = None
    ) -> bool:
        ttl = int(ttl or self._sem_default_ttl)
        owner = job_id

        with self._sem_ticket_lock:
            try:
                ok = self._semaphore.renew(
                    slot_type,
                    job_id,
                    owner=owner,
                )
                if not ok:
                    ok = self._semaphore.reserve(
                        slot_type=slot_type,
                        ticket_id=job_id,
                        node=self._node,
                        ttl=ttl,
                        owner=owner,
                    )
                if not ok:
                    return False

                self._active_sem_tickets[job_id] = {
                    "slot": slot_type,
                    "ttl": ttl,
                    "last": time.monotonic(),
                    "owner": owner,
                    "run_attempt_id": None,
                }
                return True
            except Exception as error:
                self.logger.error(
                    f"[sem] legacy track failed for {job_id}@{slot_type}: {error}"
                )
                return False

    def _sem_release_ticket(
        self,
        job_id: str,
        meta: dict[str, Any],
    ) -> SemaphoreReleaseResult:
        slot = meta["slot"]
        owner = meta.get("owner") or job_id
        run_attempt_id = meta.get("run_attempt_id")

        try:
            result = self._semaphore.release_owned_result(
                slot,
                job_id,
                owner=owner,
                run_attempt_id=run_attempt_id,
            )
            self.logger.debug(
                f"[sem] release ticket {job_id}@{slot} -> "
                f"{result.success} ({result.reason}, attempts={result.attempts})"
            )
            return result
        except Exception as error:
            self.logger.error(
                f"[sem] release failed for {job_id}@{slot}: {error}",
                exc_info=True,
            )
            return SemaphoreReleaseResult(
                success=False,
                reason="etcd_error",
                attempts=0,
                retryable=True,
            )

    def _sem_untrack(
        self,
        job_id: str,
        release: bool = True,
        *,
        expected_attempt: tuple[str, str] | None = None,
    ) -> SemaphoreReleaseResult:
        with self._sem_ticket_lock:
            meta = self._active_sem_tickets.get(job_id)
            if not meta:
                self.logger.warning(
                    f"[sem] untrack called for {job_id} but no active ticket found "
                    f"(active tickets: {list(self._active_sem_tickets.keys())})"
                )
                return SemaphoreReleaseResult(
                    success=False,
                    reason="not_tracked",
                    attempts=0,
                )
            if (
                expected_attempt is not None
                and meta.get("run_attempt_id") != expected_attempt[1]
            ):
                return SemaphoreReleaseResult(
                    success=False, reason="stale_attempt", attempts=0
                )
            if not release:
                self._active_sem_tickets.pop(job_id, None)
                self.logger.debug(
                    f"[sem] untrack {job_id} without release (release=False)"
                )
                return SemaphoreReleaseResult(
                    success=True,
                    reason="untracked",
                    attempts=0,
                )

            meta["release_pending"] = True
            result = self._sem_release_ticket(job_id, meta)
            if result.success or not result.retryable:
                self._active_sem_tickets.pop(job_id, None)
            return result

    def _sem_untrack_all(self, release: bool = True) -> None:
        with self._sem_ticket_lock:
            job_ids = list(self._active_sem_tickets)
        for jid in job_ids:
            self._sem_untrack(jid, release=release)

    def _sem_renew_all_if_due(self) -> None:
        """Renew tickets slightly before TTL, with owner fencing."""

        now = time.monotonic()
        with self._sem_ticket_lock:
            job_ids = list(self._active_sem_tickets)

        for jid in job_ids:
            with self._sem_ticket_lock:
                meta = self._active_sem_tickets.get(jid)
                if meta is None:
                    continue

                if meta.get("release_pending"):
                    result = self._sem_release_ticket(jid, meta)
                    if result.success or not result.retryable:
                        self._active_sem_tickets.pop(jid, None)
                    scheduler_trace(
                        (
                            "executor_slot_release_retry_succeeded"
                            if result.success
                            else (
                                "executor_slot_release_retry_deferred"
                                if result.retryable
                                else "executor_slot_release_retry_failed"
                            )
                        ),
                        job_id=jid,
                        deployment=self._deployment,
                        slot_type=meta["slot"],
                        **_semaphore_release_trace_fields(result),
                    )
                    continue

                ttl = max(5, int(meta.get("ttl") or self._sem_default_ttl))
                renew_interval = max(5, int(ttl * self._sem_renew_fraction))
                if (now - float(meta.get("last", 0.0))) < renew_interval:
                    continue

                slot = meta["slot"]
                owner = meta.get("owner") or jid
                run_attempt_id = meta.get("run_attempt_id")

                try:
                    ok = self._semaphore.renew(
                        slot,
                        jid,
                        owner=owner,
                        run_attempt_id=run_attempt_id,
                    )
                    meta["last"] = now
                    if not ok:
                        self.logger.warning(
                            f"[sem] renew miss for {jid}@{slot} (owner={owner})"
                        )
                except Exception as e:
                    self.logger.error(f"[sem] renew error for {jid}@{slot}: {e}")
