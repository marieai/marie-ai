"""Manage a fabric's platform notification subscription using a trusted libpq connection."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import psycopg

from marie.events.json_codec import dumps, loads
from marie.events.routing import PlatformSubscriptions
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


async def _run(options: argparse.Namespace) -> dict | list[dict]:
    pool = AsyncPostgresConnectionPool()
    try:
        await pool.initialize_dsn('', min_size=1, max_size=1)
        subscription = PlatformSubscriptions(pool, options.fabric)
        if options.action == 'get':
            return await subscription.get()
        if options.action == 'deliveries':
            return await subscription.deliveries(
                dead_only=options.dead_only, limit=options.limit
            )
        if options.action in ('redrive', 'skip'):
            return await subscription.dispose_delivery(
                options.delivery_id, options.action, options.request_id
            )
        spec = loads(
            sys.stdin.read() if options.spec == '-' else Path(options.spec).read_bytes()
        )
        return await subscription.put(spec, expected_revision=options.expected_revision)
    finally:
        await pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fabric', required=True)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('get')
    deliveries = actions.add_parser('deliveries')
    deliveries.add_argument('--dead-only', action='store_true')
    deliveries.add_argument('--limit', type=int, default=100)
    for action in ('redrive', 'skip'):
        command = actions.add_parser(action)
        command.add_argument('delivery_id')
        command.add_argument('--request-id', required=True)
    put = actions.add_parser('put')
    put.add_argument('spec', help='JSON file path, or - for stdin')
    put.add_argument(
        '--expected-revision',
        type=int,
        required=True,
        help='Revision returned by get, or 0 to create',
    )
    try:
        print(dumps(asyncio.run(_run(parser.parse_args())), indent=2))
    except psycopg.Error as exc:
        parser.exit(
            1, (exc.diag.message_primary or 'PostgreSQL operation failed') + '\n'
        )
    except (LookupError, ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, str(exc) + '\n')


if __name__ == '__main__':
    main()
