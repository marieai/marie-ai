"""Loopback browser application for the assigned invoice reviewer."""

from __future__ import annotations

import argparse
import os
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from getpass import getpass
from importlib.resources import files
from uuid import UUID

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from marie_workflow_examples.invoice.reviewer.client import ReviewerClient, service_url


def create_app(client: ReviewerClient, local_token: str) -> FastAPI:
    """Serve the reviewer UI and keep all upstream credentials on the server."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await client.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost'])

    @app.middleware('http')
    async def browser_request(
        request: Request, next_handler: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path.startswith('/api/') and not secrets.compare_digest(
            request.headers.get('authorization', '').encode(),
            f'Bearer {local_token}'.encode(),
        ):
            return JSONResponse(
                {'detail': 'Open the private link printed by invoice-reviewer.'},
                status_code=401,
            )
        if request.method == 'POST':
            origin = request.headers.get('origin')
            if origin and origin != str(request.base_url).rstrip('/'):
                return JSONResponse(
                    {'detail': 'Open the reviewer locally to submit.'}, status_code=403
                )
            if (
                request.headers.get('content-type', '').split(';')[0].strip()
                != 'application/json'
            ):
                return JSONResponse(
                    {'detail': 'Expected application/json.'}, status_code=415
                )
        response = await next_handler(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Content-Security-Policy'] = (
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"
        )
        return response

    @app.exception_handler(httpx.HTTPStatusError)
    async def upstream_status(
        request: Request, exc: httpx.HTTPStatusError
    ) -> JSONResponse:
        code = exc.response.status_code
        message = {
            401: 'The configured credential is invalid or expired.',
            403: 'The configured credential is not authorized for this operation.',
            404: 'The review or configured endpoint could not be found.',
            409: 'This revision or decision already exists. Refresh to see its status.',
            429: 'The gateway rate limit was reached. Retry shortly.',
        }.get(code, f'The upstream service returned HTTP {code}.')
        return JSONResponse(
            {'detail': message}, status_code=code if 400 <= code < 500 else 502
        )

    @app.exception_handler(httpx.RequestError)
    async def upstream_unavailable(
        request: Request, exc: httpx.RequestError
    ) -> JSONResponse:
        return JSONResponse(
            {'detail': 'Unable to reach the configured service.'}, status_code=502
        )

    @app.get('/api/reviews')
    async def reviews() -> dict:
        return {'reviews': await client.list_reviews()}

    @app.post('/api/invoices')
    async def submit(invoice: dict) -> dict:
        try:
            return await client.submit(invoice)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post('/api/reviews/{review_id}/decision')
    async def decide(review_id: UUID, body: dict) -> dict:
        if set(body) != {'decision'} or body['decision'] not in ('approve', 'reject'):
            raise HTTPException(400, 'Choose approve or reject.')
        try:
            return await client.decide(review_id, body['decision'])
        except LookupError as exc:
            raise HTTPException(404, 'Invoice review not found.') from exc

    @app.get('/')
    async def index() -> Response:
        return Response(
            files(__package__).joinpath('index.html').read_bytes(),
            media_type='text/html',
        )

    @app.get('/{asset}')
    async def static_asset(asset: str) -> Response:
        types = {'app.css': 'text/css', 'app.js': 'text/javascript'}
        if asset not in types:
            raise HTTPException(404)
        return Response(
            files(__package__).joinpath(asset).read_bytes(), media_type=types[asset]
        )

    return app


def main() -> None:
    """Start the reviewer for one local user."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--gateway', required=True, type=service_url, help='Marie event gateway origin'
    )
    parser.add_argument(
        '--studio', required=True, type=service_url, help='Studio API origin'
    )
    parser.add_argument('--organization', required=True, type=UUID)
    parser.add_argument(
        '--results-rule',
        required=True,
        type=UUID,
        help='invoice-results subscription UUID',
    )
    parser.add_argument('--port', default=8765, type=int)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535.')
    key = os.environ.get('MARIE_EVENT_API_KEY') or getpass(
        'Organization event API key: '
    )
    key = key.strip()
    if not key:
        parser.error('An organization event API key is required.')
    token = os.environ.get('MARIE_REVIEWER_ACCESS_TOKEN', '').strip()
    if token:
        studio = httpx.AsyncClient(
            base_url=args.studio,
            headers={'Authorization': f'Bearer {token}'},
            timeout=15,
        )
    else:
        email = input('Assigned reviewer email: ').strip()
        password = getpass('Reviewer password: ')
        try:
            login = httpx.post(
                f'{args.studio}/api/trpc/auth.login',
                json={'json': {'email': email, 'password': password}},
                timeout=15,
            )
            login.raise_for_status()
        except httpx.HTTPStatusError as exc:
            parser.exit(
                1, f'Studio sign-in returned HTTP {exc.response.status_code}.\n'
            )
        except httpx.RequestError:
            parser.exit(1, 'Could not reach the configured Studio API.\n')
        try:
            session = login.json()['result']['data']['json']['sessionToken']
            if not isinstance(session, str) or not session:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            parser.exit(
                1, 'Studio sign-in returned no session. Check the Studio API origin.\n'
            )
        cookies = httpx.Cookies()
        cookies.set('session_token', session, path='/api/trpc')
        studio = httpx.AsyncClient(base_url=args.studio, cookies=cookies, timeout=15)
    client = ReviewerClient(
        httpx.AsyncClient(base_url=args.gateway, timeout=15),
        studio,
        args.organization,
        key,
        args.results_rule,
    )
    local_token = secrets.token_urlsafe(32)
    print(
        f'Open your private reviewer link: http://127.0.0.1:{args.port}/#access={local_token}',
        flush=True,
    )
    uvicorn.run(
        create_app(client, local_token),
        host='127.0.0.1',
        port=args.port,
        proxy_headers=False,
    )


if __name__ == '__main__':
    main()
