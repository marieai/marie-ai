"""Validate saved agent output before a DAG winner or session transcript is written."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from deploy.marie_sandbox.model_contract import model_selection
from docarray import DocList
from marie.executor.agent.agent_turn import SNAPSHOT_HEADER, AgentTurn
from marie.serve.runtimes.worker.request_handling import WorkerRequestHandler
from marie.types_core.request.data import DataRequest

from marie.executor.agent.agent_executor import AgentResponseDoc
from marie.executor.agent.sandbox_worker import (
    _CURRENT,
    AttemptWorker,
    _publishable_answer,
    _structured_answer,
)

SCHEMA = {
    'type': 'object',
    'additionalProperties': False,
    'properties': {
        'count': {'type': 'integer'},
        'labels': {'type': 'array', 'items': {'type': ['string', 'null']}},
    },
    'required': ['count', 'labels'],
}
OUTPUT = {'name': 'summary', 'schema': SCHEMA}
GOOD = '{ "count": 2, "labels": ["store", null] }'


def test_signed_settings_and_historical_defaults() -> None:
    assert model_selection({'modelId': 'prior'}) == {
        'modelId': 'prior',
        'modelSettings': {},
        'output': 'text',
    }
    selection = {
        'modelId': 'tuned',
        'modelSettings': {
            'temperature': 0.0,
            'reasoningEffort': 'medium',
            'verbosity': 'low',
        },
        'output': OUTPUT,
    }
    assert model_selection(selection) == selection
    for settings in (
        {'temperature': False},
        {'temperature': 2.1},
        {'verbosity': 'auto'},
        {'url': 'override'},
    ):
        with pytest.raises(ValueError):
            model_selection({**selection, 'modelSettings': settings})


@pytest.mark.parametrize(
    'change',
    [
        {'$ref': 'https://example.invalid/schema'},
        {'type': ['null', 'object']},
        {'additionalProperties': True},
        {'required': ['count', 'count']},
        {'properties': {'forbidden field': {'type': 'integer'}}},
        {'description': 'é' * 6200},
        {
            'properties': {
                'count': {'type': 'number', 'minimum': 0},
                'labels': {'type': 'array'},
            }
        },
        {
            'properties': {
                'count': {'type': 'boolean'},
                'labels': {'type': 'string', 'enum': ['a', 'a']},
            }
        },
    ],
)
def test_schema_fails_closed(change: dict) -> None:
    with pytest.raises(ValueError):
        model_selection(
            {'modelId': 'tuned', 'output': {**OUTPUT, 'schema': {**SCHEMA, **change}}}
        )


@pytest.mark.parametrize(
    'kind,values,valid',
    [
        ('string', ['red'], True),
        ('string', ['red', None], False),
        (['string', 'null'], ['red', None], True),
        (['null', 'string'], ['red'], False),
        (['string', 'null'], [None], False),
        (['string', 'null'], [None, 'red', None], False),
        ('string', ['nul\x00'], False),
        ('string', ['surrogate\ud800'], False),
    ],
)
def test_nullable_enum(kind: str | list, values: list, valid: bool) -> None:
    child = {'type': kind, 'enum': values}
    schema = {**SCHEMA, 'properties': {'choice': child}, 'required': ['choice']}
    selection = {'modelId': 'tuned', 'output': {**OUTPUT, 'schema': schema}}
    if valid:
        model_selection(selection)
        for choice in values:
            assert _structured_answer(schema, json.dumps({'choice': choice})) == {
                'choice': choice
            }
    else:
        with pytest.raises(ValueError):
            model_selection(selection)


def test_schema_depth_and_property_budget() -> None:
    nested = {'type': 'string'}
    for _ in range(4):
        nested = {'type': 'array', 'items': nested}
    with pytest.raises(ValueError):
        model_selection(
            {
                'modelId': 'tuned',
                'output': {
                    **OUTPUT,
                    'schema': {
                        **SCHEMA,
                        'properties': {'nested': nested},
                        'required': ['nested'],
                    },
                },
            }
        )
    fields = {f'f{i}': {'type': 'string'} for i in range(100)}
    child = {**SCHEMA, 'properties': fields, 'required': list(fields)}
    with pytest.raises(ValueError):
        model_selection(
            {
                'modelId': 'tuned',
                'output': {
                    **OUTPUT,
                    'schema': {
                        **SCHEMA,
                        'properties': {'nested': child},
                        'required': ['nested'],
                    },
                },
            }
        )


@pytest.mark.parametrize(
    'text',
    [
        '{}',
        '{"count":2,"labels":[],"extra":1}',
        '{"count":"2","labels":[]}',
        '{"count":true,"labels":[]}',
        '{"count":1,"count":2,"labels":[]}',
        '{"count":1e999,"labels":[]}',
        '{"count":1e-999,"labels":[]}',
        '{"count":2.0000000000000000001,"labels":[]}',
        '{"count":NaN,"labels":[]}',
        '{"count":2,"labels":[42]}',
        r'{"count":2,"labels":["\u0000"]}',
        r'{"count":2,"labels":["\ud800"]}',
        '{"count":9007199254740993,"labels":[]}',
        'null',
        '[]',
        'Answer: {}',
        'good text',
    ],
)
def test_untrusted_reply_must_match_the_admitted_schema(text: str) -> None:
    with pytest.raises(ValueError):
        _structured_answer(SCHEMA, text)


@pytest.mark.parametrize('session', [False, True])
@pytest.mark.parametrize('valid', [False, True])
async def test_worker_checks_actual_reply_and_guarded_result(
    session: bool, valid: bool
) -> None:
    worker = object.__new__(AttemptWorker)
    worker.incarnation = uuid4()
    job, task = uuid4(), 'Summarize'
    item = SimpleNamespace(
        binding=SimpleNamespace(
            target=SimpleNamespace(
                selector='repository-agent',
                contract='repository_agent',
                output_format=None,
                result_format='text',
            ),
            max_input_bytes=65536,
            max_output_bytes=65536,
        ),
        claim=SimpleNamespace(
            claim_input=SimpleNamespace(
                worker_incarnation=worker.incarnation, job_id=job
            )
        ),
    )
    turn = AgentTurn(uuid4(), uuid4(), uuid4(), item.claim) if session else None
    reply = GOOD if valid else '{"count":true,"labels":[]}'
    text = (
        json.dumps(
            {
                **SNAPSHOT_HEADER,
                'data': {
                    'messages': [
                        {'role': 'user', 'content': [{'text': task}]},
                        {'role': 'assistant', 'content': [{'text': reply}]},
                    ]
                },
            }
        )
        if turn
        else reply
    )
    worker.lifecycle = SimpleNamespace(
        run_claimed=AsyncMock(return_value=json.dumps({'text': text}).encode())
    )
    worker.provider = object()
    params = {
        'job_id': str(job),
        'payload': {
            'op_params': {
                'task': task,
                'agent_id': str(uuid4()),
                'workload': 'repository-agent',
            }
        },
    }
    token = _CURRENT.set((item, turn, SCHEMA, False))
    try:
        operation = worker.execute(task, 'Review', params, submitted_task=task)
        if not valid:
            with pytest.raises(ValueError, match='does not match'):
                await operation
            return
        assert await operation == reply
    finally:
        _CURRENT.reset(token)
    if turn:
        assert turn.current[-1]['content'] == [{'text': reply}]
    answer = AgentResponseDoc(text=reply, tags={'status': 'completed'})
    assert _publishable_answer([answer], SCHEMA, turn) == {
        'text': reply,
        'structured': json.loads(reply),
    }
    answer.text = '{"count":3,"labels":[]}'
    assert _publishable_answer([answer], SCHEMA, turn) == {
        'text': answer.text,
        'structured': {'count': 3, 'labels': []},
    }
    answer.text = 'redacted'
    with pytest.raises(ValueError):
        _publishable_answer([answer], SCHEMA, turn)
    answer.tags['status'] = 'blocked'
    if turn:
        assert _publishable_answer([answer], SCHEMA, turn) is None
    else:
        with pytest.raises(ValueError, match='Guardrails withheld'):
            _publishable_answer([answer], SCHEMA, None)


def test_large_integer_on_the_scheduled_response_wire() -> None:
    text = '{"count":4294967297,"labels":[]}'
    docs = DocList[AgentResponseDoc](
        [AgentResponseDoc(text=text, tags={'status': 'completed'})]
    )
    output = _publishable_answer(docs, SCHEMA, None)
    assert type(output['structured']['count']) is int
    worker = object.__new__(WorkerRequestHandler)
    worker.args = SimpleNamespace(name='agent', output_array_type=None)
    request = DataRequest()
    request.document_array_cls = DocList[AgentResponseDoc]
    worker._set_result([request], {'job_output': output}, docs)
    assert request.docs[0].text == text
    assert (
        request.parameters['__results__']['agent']['job_output']['structured']['count']
        == 4294967297
    )
