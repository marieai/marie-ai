"""PostgreSQL key lookup shared by gateway and standalone server authentication."""

from __future__ import annotations

from typing import Any

import psycopg

from marie.excepts import BadConfigSource

RESOLVE_GATEWAY_KEY = 'SELECT * FROM marie_runtime.resolve_gateway_key(%s)'


class ExecutorKeyResolver:
    """Resolve local bearer checks without creating a scheduler or a pre-fork pool."""

    def __init__(self, config: dict[str, Any] | None) -> None:
        if not isinstance(config, dict) or not all(
            config.get(field) for field in ('hostname', 'username', 'database', 'port')
        ):
            raise BadConfigSource(
                'Database authentication requires scheduler.psql connection settings.'
            )
        self._config = config

    async def resolve_gateway_key(self, digest: str) -> tuple | None:
        """Look up current grants only when the executor host checks a bearer."""
        async with await psycopg.AsyncConnection.connect(
            host=self._config['hostname'],
            port=self._config['port'],
            user=self._config['username'],
            password=self._config.get('password'),
            dbname=self._config['database'],
            connect_timeout=5,
            autocommit=True,
        ) as connection:
            cursor = await connection.execute(RESOLVE_GATEWAY_KEY, (digest,))
            return await cursor.fetchone()
