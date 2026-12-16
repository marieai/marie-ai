"""Provision the running Compose Gitea instance without restarting the stack."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
from http.client import HTTPConnection
from pathlib import Path
from secrets import token_urlsafe
from urllib.parse import quote


def _write_private(path: Path, value: str) -> None:
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as file:
        file.write(value + '\n')
    os.replace(file.name, path)


def _admin_password(directory: Path, username: str, verify: bool) -> str:
    password_file = directory / 'admin-password'
    users = subprocess.check_output(
        [
            'docker',
            'exec',
            '-u',
            'git',
            'marie-gitea',
            'gitea',
            'admin',
            'user',
            'list',
        ],
        text=True,
    ).splitlines()
    if not users or users[0].split()[:2] != ['ID', 'Username']:
        raise RuntimeError('Unexpected Gitea user list')
    accounts = [line.split()[1] for line in users[1:] if line.strip()]
    password = os.getenv('GITEA_ADMIN_PASSWORD')
    if not password and password_file.exists():
        password = password_file.read_text().rstrip('\n')
    if username not in accounts:
        if verify or accounts:
            raise RuntimeError(
                'Expected Gitea administrator missing. Check GITEA_ADMIN_USER.'
            )
        if not password:
            password = token_urlsafe(32)
            _write_private(password_file, password)
        email = os.getenv('GITEA_ADMIN_EMAIL') or 'marie@marie.local'
        subprocess.run(
            [
                'docker',
                'exec',
                '-i',
                '-u',
                'git',
                'marie-gitea',
                'sh',
                '-ec',
                'IFS= read -r password; exec gitea admin user create --admin '
                '--username "$1" --email "$2" --password "$password" --must-change-password=false',
                'bootstrap',
                username,
                email,
            ],
            input=password + '\n',
            text=True,
            stdout=subprocess.DEVNULL,
            check=True,
        )
    if not password:
        raise RuntimeError(
            'Set GITEA_ADMIN_PASSWORD for the existing Gitea administrator.'
        )
    if not verify and not os.getenv('GITEA_ADMIN_PASSWORD'):
        print(f'Local Gitea password file: {password_file}')
    return password


class Gitea:
    def __init__(self, port: int, username: str, password: str) -> None:
        self.port = port
        self.username = username
        self.auth = base64.b64encode(f'{username}:{password}'.encode()).decode()

    def request(
        self, path: str, data: dict | None = None, *, missing_ok: bool = False
    ) -> dict | list | None:
        """Only send credentials to the local port, without redirects or proxies."""
        conn = HTTPConnection('127.0.0.1', self.port, timeout=15)
        method = 'GET' if data is None else 'POST'
        try:
            conn.request(
                method,
                '/api/v1' + path,
                None if data is None else json.dumps(data),
                {
                    'Authorization': 'Basic ' + self.auth,
                    'Content-Type': 'application/json',
                },
            )
            response = conn.getresponse()
            if missing_ok and response.status == 404:
                return None
            if response.status not in (200, 201):
                raise RuntimeError(
                    f'Gitea {method} {path} returned HTTP {response.status}'
                )
            return json.load(response)
        finally:
            conn.close()

    def verify_admin(self) -> None:
        """Confirm authenticated administrator access before making API changes."""
        user = self.request('/user')
        if not user['is_admin'] or user['login'] != self.username:
            raise RuntimeError('Gitea administrator verification failed')
        print(f'Gitea administrator verified: {self.username}')

    def ensure_platform(self, file: Path) -> None:
        """Own only the private namespace created by this installation."""
        url = f'http://localhost:{self.port}'
        owner = 'marie-platform'
        state = json.loads(file.read_text()) if file.exists() else None
        org = self.request(f'/orgs/{owner}', missing_ok=True)
        if state is None:
            if org is not None:
                raise RuntimeError('Refusing to adopt an existing marie-platform')
            org = self.request(
                '/orgs',
                {
                    'username': owner,
                    'full_name': 'Marie Platform',
                    'visibility': 'private',
                },
            )
            state = dict(giteaUrl=url, platformId=org['id'], repositories={})
            _write_private(file, json.dumps(state))
        if (
            not org
            or org['id'] != state['platformId']
            or state['giteaUrl'] != url
            or org.get('visibility') != 'private'
        ):
            raise RuntimeError('Managed Gitea platform identity or visibility changed')
        name = 'config'
        path = f'/repos/{owner}/{name}'
        repo = self.request(path, missing_ok=True)
        expected = state['repositories'].get(name)
        if not repo and expected is None:
            repo = self.request(
                f'/orgs/{owner}/repos',
                {
                    'name': name,
                    'private': True,
                    'auto_init': False,
                    'default_branch': 'main',
                },
            )
            expected = state['repositories'][name] = repo['id']
            _write_private(file, json.dumps(state))
        if not repo or repo['id'] != expected or not repo['private']:
            raise RuntimeError(f'Unrecognized or public platform repository: {name}')
        if not state.get('provisioner'):
            # Only the local provisioner receives this token. Never use it for Git.
            token = self.request(
                f'/users/{quote(self.username, safe="")}/tokens',
                {'name': 'marie-studio-provisioner', 'scopes': ['write:admin']},
            )
            state['provisioner'] = token['sha1']
            _write_private(file, json.dumps(state))
        print('Managed Gitea platform ready')

    def ensure_oauth(self, file: Path) -> None:
        """Save the one-time secret for the local Studio API, never rotate on retry."""
        name = os.getenv('GITEA_OAUTH_APP_NAME') or 'marie-studio'
        callback = (
            os.getenv('GITEA_OAUTH_REDIRECT_URI')
            or 'http://localhost:5173/api/auth/gitea/connect/callback'
        )
        url = f'http://localhost:{self.port}'
        endpoint = '/user/applications/oauth2'
        page = 1
        while True:
            apps = self.request(f'{endpoint}?page={page}&limit=50')
            if not apps:
                break
            for app in apps:
                if app['name'] != name:
                    continue
                if callback not in app['redirect_uris'] or not app.get(
                    'confidential_client'
                ):
                    raise RuntimeError(
                        'Existing Gitea OAuth app does not match the requested callback or client type.'
                    )
                saved = json.loads(file.read_text()) if file.exists() else {}
                if (
                    saved.get('clientId') != app['client_id']
                    or not saved.get('clientSecret')
                    or saved.get('redirectUri') != callback
                    or saved.get('giteaUrl') != url
                ):
                    raise RuntimeError(
                        'Existing Gitea OAuth app has no matching local credentials. Configure Forge manually.'
                    )
                print('Existing Gitea OAuth application verified')
                return
            page += 1

        app = self.request(
            endpoint,
            {'name': name, 'redirect_uris': [callback], 'confidential_client': True},
        )
        if not app.get('client_id') or not app.get('client_secret'):
            raise RuntimeError('Gitea did not return OAuth credentials')
        _write_private(
            file,
            json.dumps(
                {
                    'giteaUrl': url,
                    'redirectUri': callback,
                    'clientId': app['client_id'],
                    'clientSecret': app['client_secret'],
                }
            ),
        )
        print('Gitea OAuth application created for Forge')


def main() -> None:
    """Provision Compose dependencies or verify the current login without changes."""
    verify = sys.argv[1:] == ['--verify']
    port = int(os.getenv('GITEA_HTTP_PORT') or 3001)
    username = os.getenv('GITEA_ADMIN_USER') or 'marie'
    data = Path(os.getenv('DATA_DIR') or '/mnt/data/marie-ai')
    directory = Path(os.getenv('GITEA_SECURITY_DIR') or data / 'security' / 'gitea')
    if not verify:
        os.umask(0o077)
        (directory / 'studio').mkdir(mode=0o700, parents=True, exist_ok=True)
    password = _admin_password(directory, username, verify)
    gitea = Gitea(port, username, password)
    gitea.verify_admin()
    if not verify:
        gitea.ensure_oauth(directory / 'studio' / 'oauth.json')
        gitea.ensure_platform(directory / 'studio' / 'managed.json')


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f'Gitea bootstrap failed: {error}')
