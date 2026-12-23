"""Boundaries of the worker's managed web tools."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import httpx
import pytest

from marie.executor.agent import repository_web as web
from marie.executor.agent.repository_tools import (
    tool_descriptors,
    validate_repository_tool_arguments,
)


@pytest.mark.parametrize(
    'value',
    [
        'http://example.com/',
        'https://localhost/',
        'https://user:pwd@example.com',
        'https://127.0.0.1',
        'https://[::1]',
        'https://example.com:8443',
        'https://169.254.169.254/latest/',
        'file:///tmp/test',
        'https://example.local',
        'https://metadata.google.internal/',
        'https://2130706433/',
        'https://0x7f.0.0.1',
    ],
)
def test_validate_redirects_and_initial_destination(value: str) -> None:
    with pytest.raises(ValueError):
        web._destination(value, web.URL('https://example.com/start'))


def test_input_contract() -> None:
    descriptors = tool_descriptors(
        [
            {
                'toolId': f'786c8dbd-328b-4cb2-9bbd-8c17a8bbfe0{n}',
                'binding': name,
                'requireApproval': True,
            }
            for n, name in enumerate(web.DESCRIPTORS, start=5)
        ]
    )
    for descriptor in descriptors:
        assert descriptor['requireApproval']
    for args in (
        {'query': 'a', 'max_results': 6},
        {'query': 'a', 'provider': 'other'},
        {'query': 'x' * 513},
    ):
        with pytest.raises(ValueError):
            validate_repository_tool_arguments('web_search', args)
    with pytest.raises(ValueError):
        validate_repository_tool_arguments(
            'web_fetch', {'url': 'https://example.org', 'headers': {}}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'blocked',
    [
        '10.1.2.3',
        '127.0.0.1',
        '169.254.169.254',
        '100.100.100.200',
        '168.63.129.16',
        '::1',
        '::ffff:127.0.0.1',
        '64:ff9b::a00:1',
        '2002:7f00:0001::',
        'fe80::1',
        '224.0.0.1',
    ],
)
async def test_dns_rejects_mixed_answers(monkeypatch, blocked: str) -> None:
    answers = [{'host': '93.184.216.34'}, {'host': blocked}]
    lookup = AsyncMock(return_value=answers)
    monkeypatch.setattr(aiohttp.ThreadedResolver, 'resolve', lookup)
    with pytest.raises(ValueError, match='non-public'):
        await web._PublicResolver().resolve('example.org', 443)
    answers.pop()
    assert await web._PublicResolver().resolve('example.org', 443) is answers


@pytest.mark.asyncio
async def test_search_limits_and_credentials(monkeypatch) -> None:
    monkeypatch.setenv('EXA_API_KEY', 'fixture-only')
    text = 'Title: Example\nURL: https://example.org\nHighlights:\n' + 'a' * 2000
    reply = SimpleNamespace(
        result={'content': [{'type': 'text', 'text': text + '\n' + text}]}
    )
    call = AsyncMock(return_value=reply)
    monkeypatch.setattr(web.MCPClient, 'call_tool', call)
    result = await web.call_web_tool(
        'web_search', {'query': 'example', 'max_results': 1}
    )
    assert call.await_args.kwargs['headers'] == {'x-api-key': 'fixture-only'}
    assert call.await_args.kwargs['arguments']['numResults'] == 1
    assert result == {
        'results': [
            {'title': 'Example', 'url': 'https://example.org', 'snippet': 'a' * 1000}
        ]
    }
    call.side_effect = httpx.HTTPStatusError(
        'do not echo', request=None, response=httpx.Response(403)
    )
    assert await web.call_web_tool('web_search', {'query': 'example'}) == {
        'error': 'Web provider returned HTTP 403.'
    }
    call.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await web.call_web_tool('web_search', {'query': 'example'})


@pytest.mark.asyncio
async def test_fetch_redirect_and_size(monkeypatch) -> None:
    response = AsyncMock()
    response.status = 302
    response.headers = {'Location': 'https://127.0.0.1/'}
    response.__aenter__.return_value = response
    monkeypatch.setattr(aiohttp.ClientSession, 'get', lambda *a, **kw: response)
    args = {'url': 'https://example.org'}
    assert 'public HTTPS' in (await web.call_web_tool('web_fetch', args))['error']
    response.headers = {'Location': '/next'}
    assert 'redirect limit' in (await web.call_web_tool('web_fetch', args))['error']
    response.status = 200
    response.content_type = 'text/html'
    response.url = args['url']

    async def chunks(size):
        yield b'<script>ignore</script><p>Hello world</p>' + b'z' * 12000

    response.content = SimpleNamespace(iter_chunked=chunks)
    result = await web.call_web_tool('web_fetch', args)
    assert result['text'].startswith('Hello world') and result['truncated']
    assert len(result['text']) == 10000
    response.content_type = 'image/jpeg'
    assert 'error' in await web.call_web_tool('web_fetch', args)
    monkeypatch.setattr(web, '_fetch', AsyncMock(side_effect=TimeoutError))
    assert 'timed out' in (await web.call_web_tool('web_fetch', args))['error']


def test_search_details_minimize_private_data(monkeypatch) -> None:
    args = {'query': 'private query'}
    reply = {
        'results': [
            {
                'url': 'https://example.org/page?token=secret#fragment',
                'snippet': 'private',
            },
            {'url': 'https://user:password@example.org/path'},
            {'url': 'javascript:alert(1)'},
        ]
    }
    details = web.search_details(args, reply)
    assert details == {
        'provider': 'Exa',
        'resultCount': 3,
        'retryCount': 0,
        'query': 'private query',
        'sources': ['https://example.org/page'],
    }
    monkeypatch.setenv('OPENINFERENCE_HIDE_INPUTS', 'true')
    assert 'query' not in web.search_details(args, reply)
    monkeypatch.setenv('OPENINFERENCE_HIDE_OUTPUT_TEXT', 'true')
    assert 'sources' not in web.search_details(args, reply)
    assert web.search_details(args, {'error': 'Web provider returned HTTP 403.'}) == {
        'provider': 'Exa',
        'resultCount': 0,
        'retryCount': 0,
        'error': 'Web provider returned HTTP 403.',
    }
