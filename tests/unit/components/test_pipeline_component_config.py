import pytest

from marie.pipe.components import is_component_enabled


@pytest.mark.parametrize(
    'config,default,expected',
    [
        (None, False, False),
        ({}, True, True),
        ({'enabled': False}, True, False),
        ([], True, False),
        ([{'enabled': False}, {'enabled': False}], True, False),
        ([{'enabled': False}, {'enabled': True}], False, True),
        ([{'model_name_or_path': 'classifier'}], True, True),
    ],
)
def test_component_defaults_for_single_and_grouped_models(
    config: dict | list[dict] | None, default: bool, expected: bool
) -> None:
    assert is_component_enabled(config, default) is expected
