from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from botocore.exceptions import ClientError

from marie.executor.agent import skill_resources as resources

SKILL = 'brand-guidelines'


@pytest.fixture
def turn():
    claim = SimpleNamespace(organization_id=uuid4(), job_id=uuid4())
    return SimpleNamespace(
        claim=SimpleNamespace(claim_input=claim),
        skills={SKILL: ''},
        thread=uuid4(),
        user=uuid4(),
        message=uuid4(),
    )


def test_requires_explicit_pinned_invocation(turn):
    for task in ('', 'branding/', 'Use /brand-guidelines', '/brand-guidelines-other'):
        assert resources.resource_loader(None, turn, SKILL, task) is None
    for folder in (
        'branding/../other',
        'branding//',
        'branding/a//b',
        'branding/.hidden',
        '/branding/a',
        '"branding/a',
    ):
        with pytest.raises(ValueError):
            resources.resource_loader(None, turn, SKILL, '/brand-guidelines ' + folder)
    assert resources.resource_loader(None, None, SKILL, '/brand-guidelines') is None
    turn.skills.clear()
    assert resources.resource_loader(None, turn, SKILL, '/brand-guidelines') is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('arg', 'suffix'),
    [('', ''), ('branding/', ''), ('"branding/Acme Inc/RFP/"', 'Acme Inc/RFP/')],
)
async def test_scope_checked_at_execution(turn, monkeypatch, arg, suffix):
    pool = SimpleNamespace(fetchval=AsyncMock(side_effect=[False, True]))
    read = Mock(return_value={'guide.md': b'guide'})
    monkeypatch.setattr(resources, '_read_folder', read)
    load = resources.resource_loader(
        pool, turn, SKILL, f'/brand-guidelines {arg} write a report'
    )
    with pytest.raises(PermissionError):
        await load()
    read.assert_not_called()
    assert await load() == {'guide.md': b'guide'}
    read.assert_called_once_with(
        f'branding/{turn.claim.claim_input.organization_id}/{suffix}', bool(suffix)
    )


def test_read_only_selected_files_from_storage():
    client = Mock()
    prefix = 'branding/org/'
    paginate = client.get_paginator.return_value.paginate

    def contents(*names, size=5):
        paginate.return_value = [
            {'Contents': [{'Key': name, 'Size': size, 'ETag': 'v1'} for name in names]}
        ]

    contents(
        prefix + 'other/logo.png',
        prefix + '.env.md',
        prefix + '../other/logo.png',
        prefix + 'script.py',
        prefix + 'guide.md',
    )
    client.get_object.return_value = {'Body': BytesIO(b'hello')}
    assert resources._collect(client, 'bucket', prefix, False) == {'guide.md': b'hello'}
    paginate.assert_called_once_with(Bucket='bucket', Prefix=prefix, Delimiter='/')
    client.get_object.assert_called_once_with(
        Bucket='bucket', Key=prefix + 'guide.md', IfMatch='v1'
    )
    contents('branding/other/guide.md')
    with pytest.raises(PermissionError):
        resources._collect(client, 'bucket', prefix, True)
    contents(prefix + 'large.pptx', size=resources.ARTIFACT_LIMIT + 1)
    with pytest.raises(ValueError, match='smaller'):
        resources._collect(client, 'bucket', prefix, True)
    contents(prefix + 'assets/logo.png')
    client.get_object.return_value = {'Body': BytesIO(b'hi')}
    with pytest.raises(ValueError, match='changed'):
        resources._collect(client, 'bucket', prefix, True)
    client.get_object.side_effect = ClientError(
        {'Error': {'Code': 'PreconditionFailed'}}, 'GetObject'
    )
    with pytest.raises(ValueError, match='changed'):
        resources._collect(client, 'bucket', prefix, True)
