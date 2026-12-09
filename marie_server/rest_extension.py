import asyncio
import os
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional

from docarray import DocList
from fastapi import HTTPException, Request

from marie._core.utils import run_background_task
from marie.api import (
    parse_payload_to_docs,
    value_from_payload_or_args,
)
from marie.api.docs import AssetKeyDoc
from marie.auth.api_key_manager import APIKeyManager
from marie.job.job_manager import generate_job_id
from marie.logging_core.mdc import MDC
from marie.logging_core.predefined import default_logger as logger
from marie.messaging.publisher import (
    DISABLED_JOB_EVENTS,
    UNBOUND_JOB_EVENTS,
    JobEventScope,
    publish_job_event,
)
from marie.runtime import Client, Flow
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool
from marie.types_core.request.data import DataRequest
from marie.utils.types import strtobool

if TYPE_CHECKING:  # pragma: no cover
    from fastapi import FastAPI, Request


async def coro_scheduler(queue: asyncio.Queue, limit: int = 2) -> AsyncIterator:
    pending = set()
    while True:
        # print("size of pending = ", len(pending))
        while len(pending) < limit:
            item = queue.get()
            # pending.add(run_background_task(item))
            pending.add(asyncio.ensure_future(item))

        if not pending:
            continue

        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        while done:
            val = done.pop()
            yield val.result()


async def coro_consumer(queue: asyncio.Queue, limit: int = 2):
    async for scheduled_coro in coro_scheduler(queue, limit):
        try:
            await scheduled_coro
            # run_background_task(coroutine=scheduled)
        except Exception as e:
            logger.error(f"Error: {e}", exc_info=True)
            raise e


def extend_rest_interface(flow: Flow, prefetch: int, app: "FastAPI") -> "FastAPI":
    """Register executors REST endpoints that do not depend on DocumentArray
    :param flow: Marie Flow
    :param prefetch: Prefetch
    :param app: FastAPI app
    :return:
    """

    from .executors.classifier.mserve_torch import extend_rest_interface_classifier
    from .executors.extract.mserve_torch import extend_rest_interface_extract
    from .executors.ner.mserve_torch import extend_rest_interface_ner
    from .executors.overlay.mserve_torch import extend_rest_interface_overlay

    scheduler_config = flow._gateway_kwargs.get('job_scheduler_kwargs')
    app.state.job_events_enabled = (flow._gateway_kwargs.get('event_bus') or {}).get(
        'enabled', True
    )
    if scheduler_config and app.state.job_events_enabled:
        pool = AsyncPostgresConnectionPool()

        previous_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(application):
            async with previous_lifespan(application) as state:
                await pool.initialize(scheduler_config, autocommit=True)
                try:
                    yield state
                finally:
                    await pool.close()

        app.router.lifespan_context = lifespan
        app.state.job_event_pool = pool

    client = Client(
        host="0.0.0.0",
        port=52000,
        protocol="grpc",
        request_size=-1,
        asyncio=True,
        prefetch=prefetch,
    )

    backpressure_queue = asyncio.Queue()
    run_background_task(
        coroutine=coro_consumer(queue=backpressure_queue, limit=prefetch)
    )

    extend_rest_interface_extract(app, client, queue=backpressure_queue)
    extend_rest_interface_classifier(app, client, queue=backpressure_queue)

    extend_rest_interface_ner(app, client)
    extend_rest_interface_overlay(app, client)

    extend_rest_interface_status(app, client)

    return app


def extend_rest_interface_status(app: "FastAPI", client: Client) -> None:
    """
    :param client:
    :param app:
    :return:
    """

    @app.get("/health/status", tags=["status", "rest-api"])
    async def health_status():
        # compatible with dry_run \
        return {"code": 0, "description": "", "exception": None}


def parse_response_to_payload(
    resp: DataRequest, expect_return_value: Optional[bool] = True
):
    """
    We get raw response `marie.types_core.request.data.DataRequest` and we will extract the returned payload (Dictionary object)
    If the executor is not returning any value, we will return empty dictionary object. This is perfectly valid response
    as we are not expecting any value from the executor.

    :param expect_return_value:  if True, we expect that the response will contain `__results__` key
    :param resp: response from the executor
    :return:  payload
    """

    if "__results__" in resp.parameters:
        results = resp.parameters["__results__"]
        payload = list(results.values())[0]
        return payload

    if expect_return_value:
        # raise ValueError("Response does not contain __results__ key")
        return {
            "status": "FAILED",
            "message": "are you calling valid endpoint, __results__ missing in params",
        }

    return {}


async def handle_request(
    api_key: str | None,
    api_tag: str,
    request: Request,
    client: Client,
    handler: callable,
    endpoint: str,
    queue: asyncio.Queue | None = None,
    validate_payload_callback: Optional[callable] = None,
):
    """
    Handle request from REST API
    :param api_key:  API Key
    :param api_tag:  API Tag (e.g. extract, ner, overlay)
    :param request:  FastAPI request object
    :param client:  Marie Client
    :param handler:  Handler function
    :param endpoint: Endpoint URL to call on the client
    :param validate_payload_callback: Callback function to validate payload
    :param queue:  asyncio.Queue to handle backpressure
    :return:
    """

    silence_exceptions = strtobool(os.environ.get("MARIE_SILENCE_EXCEPTIONS", False))

    try:
        job_id = generate_job_id()
        MDC.put("request_id", job_id)
        payload = await request.json()

        if validate_payload_callback:
            status, msg = validate_payload_callback(payload)
            if not status:
                return {"jobid": job_id, "status": "failed", "message": msg}

        logger.info(f"handle_request[{api_tag}] : {job_id}")
        sync = strtobool(value_from_payload_or_args(payload, "sync", default=False))

        use_queue = False

        enabled = getattr(request.app.state, 'job_events_enabled', True)
        scope = APIKeyManager.job_event_scope(api_key) if enabled else None
        event_pool = getattr(request.app.state, 'job_event_pool', None)
        if scope is None:
            logger.info(
                "Job %s notifications %s",
                job_id,
                UNBOUND_JOB_EVENTS if enabled else DISABLED_JOB_EVENTS,
            )
        if scope is not None and event_pool is None:
            raise HTTPException(
                503, 'Tenant notifications require a scheduler database'
            )
        coroutine = process_request(
            scope,
            event_pool,
            api_tag,
            job_id,
            payload,
            # partial(handler, client, endpoint=endpoint),
            handler,
            client,
            endpoint,
        )

        if use_queue:
            # handle backpressure using asyncio.Queue
            # This is a temporary solution to handle backpressure
            # TODO :  replace this with a job_distributor class
            if queue:
                try:
                    queue.put_nowait(coroutine)
                except asyncio.QueueFull:
                    return {
                        "jobid": job_id,
                        "status": "failed",
                        "message": "limit reached",
                    }
            else:
                raise ValueError("queue is not defined in handle_request")

        else:
            # task = run_background_task(coroutine=coroutine)
            #  = [task]
            future = [asyncio.ensure_future(coroutine)]
            if sync:
                results = await asyncio.gather(*future, return_exceptions=True)
                if isinstance(results[0], Exception):
                    raise results[0]
                return results[0]
            else:
                # schedule the job and return immediately
                pass

        result = {"jobid": job_id, "status": "ok"}
        if scope is None:
            result["event_notifications"] = (
                UNBOUND_JOB_EVENTS if enabled else DISABLED_JOB_EVENTS
            )
        return result
    except Exception as e:
        # print traceback
        logger.error(f"Error: {e}", exc_info=True)
        code = 500
        detail = "Internal Server Error"

        if not silence_exceptions:
            if isinstance(e, HTTPException):
                code = e.status_code
                detail = e.detail
            else:
                detail = e.__str__()

        return {"status": "error", "error": {"code": code, "message": detail}}
        # raise HTTPException(status_code=500, detail="Internal Server Error")


async def process_document_request(
    client: Client, input_docs: DocList[AssetKeyDoc], parameters: dict, endpoint: str
):
    """
    Process document request
    :param client:
    :param input_docs:
    :param parameters:
    :param endpoint:
    :return:
    """
    try:
        payload = {}
        # TODO :  add prefetch
        async for resp in client.post(
            on=endpoint,
            inputs=input_docs,
            parameters=parameters,
            request_size=-1,
            return_responses=True,
            prefetch=4,
            # return_type=OutputDoc,
        ):
            payload = parse_response_to_payload(resp, expect_return_value=False)
            break  # we only need the first response

        return payload
    except Exception as e:
        # TODO :  handle exception
        # raising the exception will cause the job to be marked as failed
        # however, this causes the wrong error stacktrace to be sent to the client
        # the original error stacktrace is lost
        logger.error(f"Processing error: {e}", exc_info=True)
        raise e


async def process_request(
    scope: JobEventScope | None,
    event_pool: AsyncPostgresConnectionPool | None,
    api_tag: str,
    job_id: str,
    payload: Any,
    handler: callable,
    client: Client,
    endpoint: str,
):
    """Process a direct document request and publish its scoped lifecycle."""
    silence_exceptions = strtobool(os.environ.get("MARIE_SILENCE_EXCEPTIONS", False))

    try:
        logger.info(f"Starting request: {job_id}")
        parameters, asset_doc = await parse_payload_to_docs(payload)
        parameters["job_id"] = job_id
        # payload data attribute should be stripped at this time
        parameters["payload"] = payload  # THIS IS TEMPORARY HERE
        input_docs = DocList[AssetKeyDoc]([asset_doc])

        if scope is not None:
            async with event_pool.acquire() as conn, conn.transaction():
                await publish_job_event(conn, scope, job_id, api_tag, 'scheduled')
                await publish_job_event(conn, scope, job_id, api_tag, 'started')
        results = await handler(client, input_docs, parameters, endpoint)
    except Exception as error:
        logger.exception("Document request failed for %s", job_id)
        if scope is not None:
            async with event_pool.acquire() as conn:
                await publish_job_event(conn, scope, job_id, api_tag, 'failed')
        detail = 'Internal Server Error' if silence_exceptions else str(error)
        return {"status": "error", "error": {"code": 500, "message": detail}}
    if scope is not None:
        async with event_pool.acquire() as conn:
            await publish_job_event(conn, scope, job_id, api_tag, 'completed')
    return results
