"""Seed identities and review votes in the scheduler-installed runtime schema."""

from __future__ import annotations

import hashlib
import secrets
from uuid import UUID, uuid4

from psycopg import Connection

# User and membership creation share a statement so sync and async fixtures
# can seed the same records through their ordinary PostgreSQL connections.
SEED_MEMBER = """
    WITH member AS (
        SELECT %s::uuid AS organization_id, %s::uuid AS user_id,
               %s::marie_runtime.organization_membership_role AS role
    ), account AS (
        INSERT INTO marie_runtime."user"(id,email)
        SELECT user_id,user_id::text || '@example.invalid' FROM member
        ON CONFLICT (id) DO NOTHING
    )
    INSERT INTO marie_runtime.organization_membership(organization_id,user_id,role)
    SELECT organization_id,user_id,role FROM member
    ON CONFLICT (organization_id,user_id) DO NOTHING
"""

INSERT_REVIEW_VOTE = """
    INSERT INTO marie_runtime.hitl_response
        (request_id,user_id,decision,user_name,user_email,response_type,selected_options)
    VALUES (%s,%s,%s,'Test reviewer','reviewer@example.invalid','decision','{}')
"""


def seed_runtime_key(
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
    conn.execute(SEED_MEMBER, (organization_id, user_id, 'member'))
    conn.execute(
        'INSERT INTO marie_runtime.api_key(id,key_hash,key_prefix,key_type,user_id,organization_id,enabled) VALUES (%s,%s,%s,%s,%s,%s,true)',
        (
            key_id,
            hashlib.sha256(token.encode()).hexdigest(),
            token[:10],
            key_type,
            user_id,
            organization_id,
        ),
    )
    return token, key_id, user_id
