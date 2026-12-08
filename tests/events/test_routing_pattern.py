import pytest

from marie.events.pattern import compile_pattern, transform_input, validate_mapping


def test_match_paths_and_typed_input():
    event = {
        'source': 'https://example.test',
        'type': 'invoice',
        'data': {'amount': 4, 'tags': ['PAID'], 'missing_value': None},
    }
    pattern = compile_pattern(
        {
            'source': [{'prefix': 'https://'}],
            '$or': [{'type': ['invoice']}, {'subject': [{'suffix': '.pdf'}]}],
            'data': {
                'amount': [{'numeric': ['>', 1, '<=', 5]}],
                'tags': [{'equals-ignore-case': 'paid'}],
                'unseen': [{'exists': False}],
                'missing_value': [None],
            },
        }
    )
    assert pattern(event)
    assert pattern.first_mismatch({**event, 'source': False}) == '$.source'
    target = {
        'input_paths': {'amount': '$.data.amount', 'tag': '$.data.tags[0]'},
        'input_template': {'amount': '<amount>', 'message': 'is <tag>'},
    }
    validate_mapping(target)
    assert transform_input(target, event) == {'amount': 4, 'message': 'is PAID'}


@pytest.mark.parametrize(
    'pattern',
    [
        {'unknown': ['x']},
        {'type': []},
        {'data': {'amount': [{'numeric': ['=', True]}]}},
        {'source': [{'cidr': 'bad'}]},
        {'$or': [{'unlisted': ['x']}]},
    ],
)
def test_invalid_patterns(pattern):
    with pytest.raises(ValueError):
        compile_pattern(pattern)


def test_arrays_and_scalars_are_distinct():
    assert not compile_pattern({'data': {'n': [1]}})({'data': {'n': True}})
    assert not compile_pattern({'data': {'a': ['$']}})({'data': {'a': None}})
    assert compile_pattern({'data': {'a': [{'anything-but': {'prefix': 'x'}}]}})(
        {'data': {'a': 'ok'}}
    )
    assert compile_pattern({'data': {'ip': [{'cidr': '10.0.0.0/8'}]}})(
        {'data': {'ip': '10.0.0.2'}}
    )


def test_failures_report_nested_path_and_arrays_apply_any_element():
    matcher = compile_pattern({'data': {'status': [{'anything-but': ['PAID', 'OK']}]}})
    assert (
        matcher.first_mismatch({'data': {'status': ['PAID', 'OK']}}) == '$.data.status'
    )
    assert matcher({'data': {'status': ['OK', 'ERROR']}})
    assert compile_pattern({'data': {'tags': [{'exists': True}]}})(
        {'data': {'tags': []}}
    )
