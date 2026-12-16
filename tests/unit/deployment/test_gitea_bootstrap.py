"""Check local Compose Gitea provisioning without using deployment credentials."""

from __future__ import annotations

import json
import stat
from pathlib import Path
from secrets import token_urlsafe
from unittest.mock import Mock

import pytest

from deploy.bootstrap import gitea


@pytest.fixture(autouse=True)
def local_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('DATA_DIR', str(tmp_path))
    for name in (
        'GITEA_SECURITY_DIR',
        'GITEA_ADMIN_PASSWORD',
        'GITEA_ADMIN_USER',
        'GITEA_HTTP_PORT',
        'GITEA_OAUTH_APP_NAME',
        'GITEA_OAUTH_REDIRECT_URI',
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gitea.sys, 'argv', ['gitea.py'])
    monkeypatch.setattr(gitea.os, 'umask', Mock())


def test_new_instance_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    header = 'ID Username Email IsActive IsAdmin\n'
    existing = header + '1 marie user@example.org true true\n'
    users = Mock(side_effect=[header, existing])
    create = Mock()
    monkeypatch.setattr(gitea.subprocess, 'check_output', users)
    monkeypatch.setattr(gitea.subprocess, 'run', create)
    admin = {'login': 'marie', 'is_admin': True}
    app = {
        'name': 'marie-studio',
        'client_id': 'first',
        'client_secret': token_urlsafe(),
        'confidential_client': True,
        'redirect_uris': ['http://localhost:5173/api/auth/gitea/connect/callback'],
    }
    org = {'id': 42, 'visibility': 'private'}
    repos = [{'id': 1, 'private': True}]
    api = Mock(
        side_effect=[
            admin,
            [],
            app,
            None,
            org,
            *[value for repo in repos for value in (None, repo)],
            {'sha1': token_urlsafe()},
            admin,
            [app],
            org,
            *repos,
        ]
    )
    monkeypatch.setattr(gitea.Gitea, 'request', api)
    gitea.main()
    directory = tmp_path / 'security' / 'gitea'
    password = directory / 'admin-password'
    credentials = directory / 'studio' / 'oauth.json'
    before = credentials.read_bytes()
    gitea.main()
    create.assert_called_once()
    assert create.call_args.kwargs['input'] == password.read_text()
    assert credentials.read_bytes() == before
    assert json.loads(before)['clientSecret'] == app['client_secret']
    platform = directory / 'studio' / 'managed.json'
    state = json.loads(platform.read_text())
    assert set(state['repositories']) == {'config'}
    creates = [
        call.args[1]
        for call in api.call_args_list
        if call.args[0] == '/orgs/marie-platform/repos'
    ]
    assert len(creates) == 1
    assert all(data['private'] and not data['auto_init'] for data in creates)
    for file in [password, credentials, platform]:
        assert stat.S_IMODE(file.stat().st_mode) == 0o600
    output = capsys.readouterr().out
    assert state['provisioner'] not in output
    assert password.read_text().strip() not in output
    assert app['client_secret'] not in output


def test_never_replace_an_existing_admin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        gitea.subprocess, 'check_output', Mock(return_value='ID Username\n1 another\n')
    )
    create = Mock()
    monkeypatch.setattr(gitea.subprocess, 'run', create)
    with pytest.raises(RuntimeError, match='administrator missing'):
        gitea.main()
    create.assert_not_called()
    assert not (tmp_path / 'security/gitea/admin-password').exists()


def test_does_not_rotate_unmanaged_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = gitea.Gitea(3001, 'marie', token_urlsafe())
    apps = Mock(
        return_value=[
            {
                'name': 'marie-studio',
                'client_id': 'unmanaged',
                'redirect_uris': [
                    'http://localhost:5173/api/auth/gitea/connect/callback'
                ],
                'confidential_client': True,
            }
        ]
    )
    monkeypatch.setattr(g, 'request', apps)
    with pytest.raises(RuntimeError, match='no matching local credentials'):
        g.ensure_oauth(tmp_path / 'oauth.json')
    apps.assert_called_once()


def test_refuses_to_adopt_an_existing_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = gitea.Gitea(3001, 'marie', token_urlsafe())
    request = Mock(return_value={'id': 22, 'visibility': 'private'})
    monkeypatch.setattr(client, 'request', request)
    with pytest.raises(RuntimeError, match='Refusing to adopt'):
        client.ensure_platform(tmp_path / 'managed.json')
    request.assert_called_once()
