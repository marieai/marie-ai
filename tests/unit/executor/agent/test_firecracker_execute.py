from __future__ import annotations

import pytest
from docarray import DocList
from docarray.documents import TextDoc

from marie.executor.agent import AgentExecutor
from tests.agent.reply_model import ReplyModel


@pytest.mark.asyncio
@pytest.mark.parametrize('doc_text', [None, 'Existing document'])
async def test_local_executor_keeps_existing_document_and_content_items(doc_text):
    model = ReplyModel('received')
    worker = AgentExecutor(model=model)
    docs = DocList[TextDoc]([TextDoc(text=doc_text)] if doc_text else [])
    await worker.execute_endpoint(
        docs,
        {
            'payload': {'op_params': {'task': 'Incidental metadata'}},
            'content_items': [{'text': 'Existing content'}],
        },
    )
    text = [block['text'] for block in model.requests[0][0]['content']]
    assert text == ([doc_text] if doc_text else []) + ['Existing content']


@pytest.mark.parametrize('old', [{}, {'capability': 'text'}, {'capability': 'invoice'}])
def test_retired_firecracker_configuration_points_to_sandbox_release(old):
    with pytest.raises(ValueError, match='sandbox.release'):
        AgentExecutor(firecracker=old)


@pytest.mark.parametrize(
    'overrides',
    [
        {'tools': ['calculator']},
        {'model': ReplyModel('local')},
        {'dynamic_batching': {'/agent/execute': {'preferred_batch_size': 5}}},
        {'requests': {'/agent/execute': 'chat_endpoint'}},
    ],
)
def test_sandbox_refuses_local_or_remapped_execution(overrides):
    with pytest.raises(ValueError, match='Marie Sandbox'):
        AgentExecutor(sandbox={'release': 'unused'}, **overrides)
