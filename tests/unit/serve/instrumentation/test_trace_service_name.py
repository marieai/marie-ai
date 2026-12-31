from unittest.mock import patch

from opentelemetry.trace import ProxyTracerProvider

from marie.serve.instrumentation import (
    EXECUTOR_SERVICE_NAME,
    GATEWAY_SERVICE_NAME,
    InstrumentationMixin,
)
from marie.serve.runtimes.gateway.request_handling import GatewayRequestHandler
from marie.serve.runtimes.servers import _trace_service_name
from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler


def test_gateway_and_executor_report_distinct_service_names():
    assert _trace_service_name(GatewayRequestHandler) == GATEWAY_SERVICE_NAME
    assert _trace_service_name(WorkerRequestHandler) == EXECUTOR_SERVICE_NAME
    assert GATEWAY_SERVICE_NAME != EXECUTOR_SERVICE_NAME


def test_setup_instrumentation_passes_service_name_to_register():
    with patch("marie.instrumentation.register") as register:
        InstrumentationMixin()._setup_instrumentation(
            name="gateway/rep-0", tracing=True, service_name=GATEWAY_SERVICE_NAME
        )

    assert register.call_args.kwargs["service_name"] == GATEWAY_SERVICE_NAME


def test_ensure_tracer_provider_passes_service_name_to_register():
    from marie.utils.server_runtime import _ensure_tracer_provider

    with (
        patch(
            "opentelemetry.trace.get_tracer_provider",
            return_value=ProxyTracerProvider(),
        ),
        patch("marie.instrumentation.register") as register,
    ):
        _ensure_tracer_provider(service_name=EXECUTOR_SERVICE_NAME)

    assert register.call_args.kwargs["service_name"] == EXECUTOR_SERVICE_NAME


def test_executor_uses_one_exporter_and_keeps_agent_io_off_console() -> None:
    from uuid import uuid4

    from marie.instrumentation.tenant_scope import TelemetryScope, using_telemetry_scope
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    runtime = InstrumentationMixin()
    output = InMemorySpanExporter()
    console = InMemorySpanExporter()
    with (
        patch.dict("os.environ", MARIE_OTEL_CONSOLE_EXPORT="true"),
        patch("opentelemetry.sdk.trace.export.ConsoleSpanExporter", return_value=console),
        patch("opentelemetry.trace.set_tracer_provider") as install,
        patch(
            "marie.instrumentation._create_otlp_span_exporter", return_value=output
        ) as exporter,
    ):
        runtime._setup_instrumentation(
            name="worker",
            tracing=True,
            service_name=EXECUTOR_SERVICE_NAME,
            traces_exporter_host="http://127.0.0.1",
            traces_exporter_port=4317,
        )
        exporter.assert_called_once_with("http://127.0.0.1:4317")
        provider = runtime.tracer_provider
        try:
            install.assert_called_once_with(provider)
            assert runtime.aio_tracing_server_interceptors() is None
            assert runtime.tracing
            with using_telemetry_scope(TelemetryScope(str(uuid4()))):
                with provider.get_tracer("marie.agent.runtime").start_as_current_span(
                    "agent.invoke"
                ):
                    provider.get_tracer("marie.agent.tools").start_span(
                        "agent.tool.dispatch"
                    ).end()
                    runtime.tracer.start_span("grpc").end()
            assert provider.force_flush()
            assert [s.name for s in console.get_finished_spans()] == ["grpc"]
            assert {
                s.name: s.resource.attributes.get("marie.visibility")
                for s in output.get_finished_spans()
            } == {
                "grpc": None,
                "agent.invoke": "application",
                "agent.tool.dispatch": "application",
            }
        finally:
            provider.shutdown()


def test_disabled_runtime_does_not_install_a_worker_exporter() -> None:
    with patch("marie.instrumentation.register") as register:
        runtime = InstrumentationMixin()
        runtime._setup_instrumentation(
            name="worker", tracing=False, service_name=EXECUTOR_SERVICE_NAME
        )
        register.assert_not_called()
        assert runtime.tracer is None and runtime.tracer_provider is None
