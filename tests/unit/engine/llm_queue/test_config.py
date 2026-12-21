import warnings
from pathlib import Path
from traceback import format_exception
from unittest import mock

import pytest
from marie.engine.batch_processor import BatchProcessor
from marie.engine.llm_queue.config import LlmQueueProducerConfig, LlmQueueRuntimeConfig


@pytest.mark.parametrize("config_type", [LlmQueueRuntimeConfig, LlmQueueProducerConfig])
def test_queue_url_file_loads_generated_client_url(
    tmp_path: Path, config_type: type[LlmQueueRuntimeConfig | LlmQueueProducerConfig]
) -> None:
    path = tmp_path / "queue-url"
    path.write_text("redis://user:test-token@queue:6379/0\n")
    with mock.patch.dict("os.environ", {"LLM_QUEUE_URL_FILE": str(path)}, clear=True):
        config = config_type.from_env()

    assert config.queue_url == "redis://user:test-token@queue:6379/0"
    assert "test-token" not in repr(config)


def test_queue_url_file_does_not_override_explicit_or_canonical_url(
    tmp_path: Path,
) -> None:
    env = {"LLM_QUEUE_URL_FILE": str(tmp_path / "missing")}
    with mock.patch.dict("os.environ", env, clear=True):
        config = LlmQueueRuntimeConfig.from_env(queue_url="redis://explicit")
        assert config.queue_url == "redis://explicit"

    env["LLM_QUEUE_URL"] = "redis://canonical"
    with mock.patch.dict("os.environ", env, clear=True):
        assert LlmQueueRuntimeConfig.from_env().queue_url == "redis://canonical"


@pytest.mark.parametrize(
    "contents", [None, "", "http://user:test-token@queue", "redis://a\nredis://b"]
)
def test_queue_url_file_rejects_bad_input_without_leaking_or_falling_back(
    tmp_path: Path, contents: str | None
) -> None:
    path = tmp_path / "queue-url"
    if contents is not None:
        path.write_text(contents)
    env = {"LLM_QUEUE_URL_FILE": str(path), "LLM_QUEUE_VALKEY_URL": "redis://legacy"}
    with mock.patch.dict("os.environ", env, clear=True):
        with pytest.raises(ValueError, match="LLM_QUEUE_URL_FILE") as error:
            LlmQueueRuntimeConfig.from_env()
    assert "test-token" not in "".join(format_exception(error.value))


def test_queue_config_prefers_canonical_url_and_normalizes_it():
    with mock.patch.dict(
        "os.environ",
        {
            "LLM_QUEUE_URL": " redis://canonical:6379/0 ",
            "LLM_QUEUE_VALKEY_URL": "redis://legacy:6379/0",
        },
        clear=True,
    ):
        config = LlmQueueRuntimeConfig.from_env()

    assert config.queue_url == "redis://canonical:6379/0"
    assert config.valkey_url == "redis://canonical:6379/0"


def test_queue_config_accepts_legacy_url_when_canonical_is_absent():
    with mock.patch.dict(
        "os.environ",
        {"LLM_QUEUE_VALKEY_URL": " redis://legacy:6379/0 "},
        clear=True,
    ):
        config = LlmQueueRuntimeConfig.from_env()

    assert config.queue_url == "redis://legacy:6379/0"


def test_queue_config_prefers_canonical_explicit_url_over_legacy_explicit_url():
    config = LlmQueueRuntimeConfig.from_env(
        queue_url="redis://canonical:6379/0",
        valkey_url="redis://legacy:6379/0",
    )

    assert config.queue_url == "redis://canonical:6379/0"


def test_queue_config_prefers_explicit_legacy_url_over_canonical_environment():
    with mock.patch.dict(
        "os.environ",
        {"LLM_QUEUE_URL": "redis://canonical:6379/0"},
        clear=True,
    ):
        config = LlmQueueRuntimeConfig.from_env(valkey_url="redis://legacy:6379/0")

    assert config.queue_url == "redis://legacy:6379/0"


@pytest.mark.parametrize("value", ["", "  \t "])
def test_queue_config_treats_blank_canonical_url_as_absent(value):
    with mock.patch.dict(
        "os.environ",
        {
            "LLM_QUEUE_URL": value,
            "LLM_QUEUE_VALKEY_URL": "redis://legacy:6379/0",
        },
        clear=True,
    ):
        config = LlmQueueRuntimeConfig.from_env()

    assert config.queue_url == "redis://legacy:6379/0"


def test_queue_config_rejects_invalid_selected_url_without_disclosing_it():
    secret_url = "http://user:secret-token@invalid.example/queue"

    with pytest.raises(ValueError) as error:
        LlmQueueRuntimeConfig.from_env(
            queue_url=secret_url,
            valkey_url="redis://valid:6379/0",
        )

    assert "queue_url" in str(error.value)
    assert secret_url not in str(error.value)
    assert "secret-token" not in str(error.value)


def test_queue_config_sanitizes_malformed_authority_parse_errors():
    malformed_url = "redis://user:dummy-secret＠host/0"

    with pytest.raises(ValueError) as error:
        LlmQueueRuntimeConfig.from_env(queue_url=malformed_url)

    traceback = "".join(format_exception(error.type, error.value, error.tb))
    assert "queue_url" in str(error.value)
    assert "dummy-secret" not in str(error.value)
    assert "dummy-secret" not in traceback


def test_queue_config_rejects_invalid_canonical_environment_without_fallback():
    with mock.patch.dict(
        "os.environ",
        {
            "LLM_QUEUE_URL": "http://not-redis.example/queue",
            "LLM_QUEUE_VALKEY_URL": "redis://legacy:6379/0",
        },
        clear=True,
    ):
        with pytest.raises(ValueError, match="LLM_QUEUE_URL"):
            LlmQueueRuntimeConfig.from_env()


def test_queue_config_legacy_constructor_alias_hides_url_from_repr():
    secret_url = "redis://user:password@queue:6379/0"

    config = LlmQueueRuntimeConfig(enabled=True, valkey_url=secret_url)

    assert config.queue_url == secret_url
    assert config.valkey_url == secret_url
    assert secret_url not in repr(config)


def test_queue_config_warns_once_when_resolved_url_is_forwarded_to_consumer():
    with mock.patch.dict(
        "os.environ",
        {
            "LLM_QUEUE_URL": "redis://canonical:6379/0",
            "LLM_QUEUE_VALKEY_URL": "redis://legacy:6379/0",
        },
        clear=True,
    ):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            producer_config = LlmQueueRuntimeConfig.from_env()
            with mock.patch(
                "marie.engine.batch_processor.AsyncOpenAI",
                new=object,
            ):
                consumer = BatchProcessor(
                    client=object(),
                    model_string="test-model",
                    logger=mock.Mock(),
                    queue_enabled=True,
                    queue_url=producer_config.queue_url,
                )

    assert consumer._queue_config.queue_url == "redis://canonical:6379/0"
    assert len(recorded) == 1
    assert "LLM_QUEUE_URL" in str(recorded[0].message)
    assert "redis://" not in str(recorded[0].message)
