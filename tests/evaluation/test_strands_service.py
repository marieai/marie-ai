from __future__ import annotations

import secrets

import pytest
from fastapi.testclient import TestClient

URL = '/v1/evaluations'


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    pytest.importorskip('strands_evals')
    pytest.importorskip('stickler')
    from marie.evaluation.strands_service import app

    token = secrets.token_urlsafe()
    monkeypatch.setenv('MARIE_EVALS_TOKEN', token)
    return TestClient(app, headers={'Authorization': f'Bearer {token}'})


def test_service_requires_credentials(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = {'metric': 'equals', 'items': [{'output': 'a', 'expectedOutput': 'a'}]}
    assert (
        client.post(URL, json=body, headers={'Authorization': 'invalid'}).status_code
        == 401
    )
    monkeypatch.delenv('MARIE_EVALS_TOKEN')
    assert client.post(URL, json=body).status_code == 503


def test_structured_batch(client: TestClient) -> None:
    expected = '{"number":"A123","currency":"USD","total":42}'
    res = client.post(
        URL,
        json={
            'metric': 'structured',
            'passThreshold': 0.8,
            'items': [
                {'output': value, 'expectedOutput': expected}
                for value in [expected, expected.replace('USD', 'EUR'), 'invalid', '{}']
            ],
        },
    )
    assert res.status_code == 200
    good, partial, malformed, missing = res.json()
    assert good['passed'] and good['score'] == 1
    assert partial['score'] == pytest.approx(2 / 3)
    assert partial['fieldScores'] == {'number': 1, 'currency': 0, 'total': 1}
    assert partial['metrics']['f1'] == pytest.approx(0.8)
    assert not partial['passed']
    assert malformed['error'] and missing['error']


def test_metrics_and_invalid_requests(client: TestClient) -> None:
    for metric, expected, output in [
        ('equals', 'yes', 'yes'),
        ('contains', 'abc', '1abc'),
        ('tool_sequence', '["ocr","parse"]', '["ocr","parse"]'),
    ]:
        res = client.post(
            URL,
            json={
                'metric': metric,
                'items': [
                    {'output': output, 'expectedOutput': expected},
                    {'output': '[]', 'expectedOutput': expected},
                    {'output': 'a'},
                ],
            },
        )
        matched, failed, invalid = res.json()
        assert matched['passed'] and not failed['passed'] and invalid['error']
    for metric in ['arbitrary_class', 'py_code']:
        assert (
            client.post(
                URL, json={'metric': metric, 'items': [{'output': 'sensitive'}]}
            ).status_code
            == 422
        )


def test_invalid_schema_does_not_echo_content(client: TestClient) -> None:
    result = client.post(
        URL,
        json={
            'metric': 'structured',
            'items': [{'output': '{}', 'expectedOutput': '{"__class__":"sensitive"}'}],
        },
    )
    assert result.json()[0]['error']
    assert 'sensitive' not in result.text
