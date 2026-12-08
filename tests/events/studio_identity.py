"""Minimal PostgreSQL projection of the Studio tables used by event bearer authentication."""

from __future__ import annotations

import hashlib
import secrets
from uuid import UUID, uuid4

from psycopg import Connection


def install_studio_identity(conn: Connection) -> None:
    conn.execute(
        """
        CREATE SCHEMA IF NOT EXISTS marie_studio;
        CREATE TABLE IF NOT EXISTS marie_studio."user" (id uuid PRIMARY KEY, is_active boolean NOT NULL);
        CREATE TABLE IF NOT EXISTS marie_studio.organization_membership (
            organization_id uuid NOT NULL, user_id uuid NOT NULL, status text NOT NULL,
            role text NOT NULL DEFAULT 'member',
            PRIMARY KEY(organization_id,user_id)
        );
        CREATE TABLE IF NOT EXISTS marie_studio.workspace (
            id uuid PRIMARY KEY, organization_id uuid NOT NULL, owner_id uuid NOT NULL,
            owner_type text NOT NULL, status text NOT NULL
        );
        CREATE TABLE IF NOT EXISTS marie_studio.api_key (
            id uuid PRIMARY KEY, name varchar(255), key_hash varchar(255) NOT NULL UNIQUE, key_type text NOT NULL,
            user_id uuid NOT NULL, organization_id uuid NOT NULL, enabled boolean NOT NULL, roles text[] NOT NULL DEFAULT '{}'
        );
    """
    )


def seed_studio_key(
    conn: Connection,
    organization_id: UUID,
    *,
    user_id: UUID | None = None,
    key_id: UUID | None = None,
    key_type: str = 'mas',
) -> tuple[str, UUID, UUID]:
    key_id = key_id or uuid4()
    user_id = user_id or uuid4()
    token = key_type + '_' + secrets.token_urlsafe(41)[:54]
    conn.execute(
        'INSERT INTO marie_studio."user"(id,is_active) VALUES (%s,true) ON CONFLICT DO NOTHING',
        (user_id,),
    )
    conn.execute(
        "INSERT INTO marie_studio.organization_membership(organization_id,user_id,status) VALUES(%s,%s,'active') ON CONFLICT DO NOTHING",
        (organization_id, user_id),
    )
    conn.execute(
        'INSERT INTO marie_studio.api_key(id,key_hash,key_type,user_id,organization_id,enabled) VALUES (%s,%s,%s,%s,%s,true)',
        (
            key_id,
            hashlib.sha256(token.encode()).hexdigest(),
            key_type,
            user_id,
            organization_id,
        ),
    )
    return token, key_id, user_id
