import json

import httpx
import pytest

from deploy.firecracker.local_model import LocalModel


@pytest.mark.asyncio
async def test_local_model_limits_guest_to_one_completion_endpoint() -> None:
    seen = []

    def complete(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                'choices': [
                    {'message': {'content': 'hello', 'reasoning_content': 'private'}}
                ]
            },
        )

    model = LocalModel.from_base_url('http://localhost:4012/v1/')
    body = {'model': 'local-model', 'messages': [{'role': 'user', 'content': 'test'}]}
    async with httpx.AsyncClient(transport=httpx.MockTransport(complete)) as client:
        reply = await model.complete(client, 'local-model', json.dumps(body).encode())
        assert json.loads(reply)['choices'][0]['message'] == {'content': 'hello'}
        assert json.loads(reply)['model'] == 'local-model'
        for change in [
            {'model': 'other'},
            {'stream': True},
            {'base_url': 'http://example.org'},
            {'messages': [{'role': 'user', 'content': [{'type': 'image_url'}]}]},
        ]:
            with pytest.raises(ValueError):
                await model.complete(
                    client, 'local-model', json.dumps(body | change).encode()
                )
        with pytest.raises(ValueError):
            await model.complete(client, 'other', json.dumps(body).encode())
        # A different admitted package may pin a different model on the same gateway.
        other = await model.complete(
            client, 'other', json.dumps(body | {'model': 'other'}).encode()
        )
        assert json.loads(other)['model'] == 'other'
    request, second = seen
    assert json.loads(second.content)['model'] == 'other'
    assert str(request.url) == 'http://127.0.0.1:4012/v1/chat/completions'
    assert json.loads(request.content)['model'] == 'local-model'
    assert 'authorization' not in request.headers


@pytest.mark.asyncio
async def test_local_model_refuses_redirects() -> None:
    seen = []

    def redirect(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.host)
        return httpx.Response(307, headers={'Location': 'https://other.invalid/'})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(redirect), follow_redirects=True
    ) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await LocalModel.from_base_url('http://localhost:4012/v1/').complete(
                client,
                'local-model',
                b'{"model":"local-model","messages":[{"role":"user","content":"hi"}]}',
            )
    assert seen == ['127.0.0.1']


@pytest.mark.parametrize(
    'url',
    [
        None,
        '',
        'http://example.org/v1',
        'http://localhost:4000/v1?other=1',
        'http://localhost:4000/admin',
        'http://localhost:99999/v1',
        'http://user@127.0.0.1:4000/v1',
    ],
)
def test_local_model_requires_configured_loopback_endpoint(url: str | None) -> None:
    with pytest.raises(ValueError, match='backend_config.base_url'):
        LocalModel.from_base_url(url)
