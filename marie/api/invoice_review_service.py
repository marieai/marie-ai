"""Serve the pilot reviewer API against its dedicated scheduler database."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from marie.api.routes.agent_reviews import register_agent_review_routes
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value or not value.strip():
        raise ValueError(f'{name} is required for the invoice review service')
    return value


def create_app() -> FastAPI:
    """Build the reviewer service for Uvicorn's factory entry point."""
    dsn = _required('MARIE_INVOICE_DSN')
    config = {
        'enabled': True,
        'issuer': _required('MARIE_REVIEWER_ISSUER'),
        'audience': _required('MARIE_REVIEWER_AUDIENCE'),
        'jwks_url': _required('MARIE_REVIEWER_JWKS_URL'),
        'max_grant_lag_seconds': os.getenv(
            'MARIE_REVIEWER_MAX_GRANT_LAG_SECONDS', '300'
        ),
        'schema': os.getenv('MARIE_INVOICE_SCHEMA', 'marie_scheduler'),
    }
    pool = AsyncPostgresConnectionPool()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await pool.initialize_dsn(dsn)
        try:
            yield
        finally:
            await pool.close()

    app = FastAPI(title='Invoice review', lifespan=lifespan)
    register_agent_review_routes(app, config, lambda: pool)
    return app
