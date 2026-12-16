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

    model = LocalModel(4012, 'local-model', alias='saved-model')
    body = {'model': 'saved-model', 'messages': [{'role': 'user', 'content': 'test'}]}
    async with httpx.AsyncClient(transport=httpx.MockTransport(complete)) as client:
        reply = await model.complete(client, 'saved-model', json.dumps(body).encode())
        assert json.loads(reply)['choices'][0]['message'] == {'content': 'hello'}
        assert json.loads(reply)['model'] == 'saved-model'
        for change in [
            {'model': 'other'},
            {'stream': True},
            {'base_url': 'http://example.org'},
            {'messages': [{'role': 'user', 'content': [{'type': 'image_url'}]}]},
        ]:
            with pytest.raises(ValueError):
                await model.complete(
                    client, 'saved-model', json.dumps(body | change).encode()
                )
        with pytest.raises(ValueError):
            await model.complete(client, 'other', json.dumps(body).encode())
    (request,) = seen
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
            await LocalModel(4012, 'local-model').complete(
                client,
                'local-model',
                b'{"model":"local-model","messages":[{"role":"user","content":"hi"}]}',
            )
    assert seen == ['127.0.0.1']
