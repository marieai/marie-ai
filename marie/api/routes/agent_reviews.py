"""Authenticated review of frozen invoice-note proposals."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import UUID

import jwt
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg import Error as DatabaseError
from pydantic import BaseModel, ConfigDict, Field, field_validator

from marie.scheduler.repository.agent_reviews import (
    AgentReviewRepository,
    ReviewConflict,
    ReviewNotFound,
)
from marie.storage.database.postgres_pool import AsyncPostgresConnectionPool


class ReviewerConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')

    enabled: Literal[True]
    issuer: str
    audience: str = Field(min_length=1)
    jwks_url: str
    db_schema: str = Field(
        default='marie_scheduler', alias='schema', pattern=r'^[a-z_][a-z0-9_]{0,62}$'
    )
    max_grant_lag_seconds: int = Field(default=300, gt=0)

    @field_validator('issuer', 'jwks_url')
    @classmethod
    def https_endpoint(cls, value: str) -> str:
        url = urlsplit(value)
        if (
            url.scheme != 'https'
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ValueError('Expected an HTTPS endpoint without credentials or query')
        return value


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')

    decision: Literal['approve', 'deny']
    proposal_digest: str = Field(pattern=r'^[a-f0-9]{64}$')
    idempotency_key: str = Field(min_length=1, max_length=256, pattern=r'^[^\x00]+$')


class DecisionResponse(BaseModel):
    review_id: str
    proposal_digest: str
    decision: Literal['approve', 'deny']
    decided_at: datetime


class ReviewReceipt(BaseModel):
    receipt_id: str
    job_id: str
    review_id: str
    generation: int
    tool_use_id: str
    proposal_digest: str
    destination: str
    note: str


class ReviewResponse(BaseModel):
    review_id: str
    tenant_id: str
    document_id: str
    input_version: str
    input_digest: str
    note: str
    destination: str
    expires_at: datetime
    proposal_digest: str
    decision: Literal['approve', 'deny'] | None
    decided_at: datetime | None
    agent_text: str | None = None
    receipt: ReviewReceipt | None


async def _result(operation: Awaitable[dict[str, Any]]) -> dict[str, Any]:
    try:
        return await operation
    except ReviewNotFound:
        raise HTTPException(404, 'Review not found') from None
    except ReviewConflict:
        raise HTTPException(
            409, 'Review decision conflicts with current state'
        ) from None
    except DatabaseError:
        raise HTTPException(503, 'Review service unavailable') from None


def register_agent_review_routes(
    app: FastAPI,
    raw_config: dict[str, Any],
    get_pool: Callable[[], AsyncPostgresConnectionPool | None],
) -> None:
    """Mount bearer-only reviewer endpoints on the scheduler gateway."""
    config = ReviewerConfig.model_validate(raw_config)
    keys = jwt.PyJWKClient(config.jwks_url, timeout=5, lifespan=300)
    bearer = HTTPBearer(auto_error=False, scheme_name='ReviewerOIDC')

    def principal(
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    ) -> tuple[str, str]:
        # FastAPI runs this sync dependency in a worker thread during JWKS refresh.
        unauthorized = HTTPException(
            401,
            'Reviewer authentication required',
            headers={'WWW-Authenticate': 'Bearer'},
        )
        if credentials is None or len(credentials.credentials) > 16_384:
            raise unauthorized
        token = credentials.credentials
        try:
            header = jwt.get_unverified_header(token)
            kid = header.get('kid')
            if header.get('alg') != 'RS256' or not isinstance(kid, str) or not kid:
                raise unauthorized
            # Fetch keys at cache expiry. An unknown token header cannot force a refresh.
            key = keys.match_kid(keys.get_signing_keys(), kid)
            if key is None or key.algorithm_name != 'RS256':
                raise unauthorized
            claims = jwt.decode(
                token,
                key,
                algorithms=['RS256'],
                issuer=config.issuer,
                audience=config.audience,
                options={'require': ['iss', 'sub', 'aud', 'exp']},
            )
            subject = claims['sub']
            if (
                not isinstance(subject, str)
                or not subject.strip()
                or len(subject) > 255
            ):
                raise unauthorized
        except jwt.PyJWKClientConnectionError:
            raise HTTPException(503, 'Reviewer identity service unavailable') from None
        except (jwt.PyJWTError, ValueError, TypeError, OverflowError):
            raise unauthorized from None
        return config.issuer, subject

    def repository() -> AgentReviewRepository:
        pool = get_pool()
        if pool is None or not pool.is_initialized:
            raise HTTPException(503, 'Review service unavailable')
        return AgentReviewRepository(
            pool,
            schema=config.db_schema,
            max_grant_lag_seconds=config.max_grant_lag_seconds,
        )

    @app.get('/api/agent-reviews/{review_id}', response_model=ReviewResponse)
    async def get_review(
        review_id: UUID,
        response: Response,
        reviewer: tuple[str, str] = Depends(principal),
    ) -> dict[str, Any]:
        response.headers['Cache-Control'] = 'no-store'
        issuer, subject = reviewer
        return await _result(
            repository().get_review(str(review_id), issuer=issuer, subject=subject)
        )

    @app.post(
        '/api/agent-reviews/{review_id}/decision', response_model=DecisionResponse
    )
    async def decide(
        review_id: UUID,
        vote: ReviewDecision,
        response: Response,
        reviewer: tuple[str, str] = Depends(principal),
    ) -> dict[str, Any]:
        response.headers['Cache-Control'] = 'no-store'
        issuer, subject = reviewer
        return await _result(
            repository().decide(
                str(review_id), issuer=issuer, subject=subject, **vote.model_dump()
            )
        )
