"""Provision event delegations for existing Studio API keys using an operator DB connection."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from uuid import UUID

import psycopg
from psycopg import Connection

from marie.events.access import grant_parameters


def _bind_key(conn: Connection, principal_id: UUID, key_id: UUID) -> None:
    conn.execute(
        """INSERT INTO marie_runtime.event_credential_binding(api_key_id,grant_id)
            VALUES (%s,%s) ON CONFLICT(api_key_id) DO NOTHING""",
        (key_id, principal_id),
    )
    bound = conn.execute(
        'SELECT grant_id FROM marie_runtime.event_credential_binding WHERE api_key_id=%s FOR SHARE',
        (key_id,),
    ).fetchone()
    if not bound or bound[0] != principal_id:
        raise ValueError('Key is already bound to another event principal')
    if not conn.execute(
        'SELECT marie_runtime.event_access_for_key(%s,NULL)', (key_id,)
    ).fetchone()[0]:
        raise ValueError(
            'Studio key, user, membership, workspace or tenant is inactive or outside the grant'
        )


def bind_key(conn: Connection, principal_id: UUID, key_id: UUID) -> None:
    """Attach a replacement Studio key to an existing active event principal."""
    with conn.transaction():
        _bind_key(conn, principal_id, key_id)


def set_grant(
    conn: Connection,
    principal_id: UUID,
    key_id: UUID,
    tenant_id: UUID,
    *,
    workspace_id: UUID | None = None,
    scopes: Iterable[str],
    sources: Iterable[str] = (),
    source_subtrees: Iterable[str] = (),
) -> None:
    """Replace an event policy and bind its initial Studio key in one transaction."""
    parameters = grant_parameters(
        None,
        tenant_id,
        key_id,
        principal_id,
        workspace_id,
        scopes,
        sources,
        source_subtrees,
    )
    try:
        with conn.transaction():
            conn.execute(
                'SELECT marie_runtime.put_event_access_grant(%s,%s,%s,%s,%s,%s,%s)',
                parameters,
            )
    except psycopg.Error as exc:
        if exc.sqlstate in {'P0403', 'P0404', 'P0409'}:
            raise ValueError(exc.diag.message_primary) from exc
        raise


def unbind_key(conn: Connection, key_id: UUID) -> None:
    """Revoke this credential's event access while keeping other bound keys active."""
    conn.execute(
        'DELETE FROM marie_runtime.event_credential_binding WHERE api_key_id=%s',
        (key_id,),
    )


def revoke_grant(conn: Connection, principal_id: UUID) -> None:
    """Disable every credential associated with this event principal."""
    conn.execute(
        'UPDATE marie_runtime.event_access_grant SET enabled=false,operator_disabled=true,updated_at=now() WHERE id=%s',
        (principal_id,),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('grant', 'bind', 'unbind', 'revoke'):
        command = actions.add_parser(name)
        if name != 'unbind':
            command.add_argument('--principal-id', type=UUID, required=True)
        if name != 'revoke':
            command.add_argument('--key-id', type=UUID, required=True)
        if name == 'grant':
            command.add_argument('--tenant-id', type=UUID, required=True)
            command.add_argument('--workspace-id', type=UUID)
            command.add_argument(
                '--scope', dest='scopes', action='append', required=True
            )
            command.add_argument(
                '--source', dest='sources', action='append', default=[]
            )
            command.add_argument(
                '--source-subtree', dest='source_subtrees', action='append', default=[]
            )
    options = vars(parser.parse_args())
    action = options.pop('action')
    operation = {
        'grant': set_grant,
        'bind': bind_key,
        'unbind': unbind_key,
        'revoke': revoke_grant,
    }[action]
    try:
        with psycopg.connect('') as conn:
            operation(conn, **options)
    except (ValueError, psycopg.Error) as exc:
        parser.exit(1, str(exc) + '\n')


if __name__ == '__main__':
    main()
