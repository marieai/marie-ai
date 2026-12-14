"""Internal, stateless Strands scoring service for M3 Forge."""

from __future__ import annotations

import json
import math
import os
import secrets
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response
from strands_evals.evaluators import Contains, Equals, StructuredOutputSimilarity
from strands_evals.types.evaluation import EvaluationData

app = FastAPI(
    title='Marie evaluations', docs_url=None, redoc_url=None, openapi_url=None
)


class Case(BaseModel):
    model_config = ConfigDict(extra='forbid')
    output: str = Field(max_length=200_000)
    expected_output: str | None = Field(
        default=None, alias='expectedOutput', max_length=200_000
    )


class Batch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    metric: Literal['equals', 'contains', 'structured', 'tool_sequence']
    threshold: float = Field(default=1, alias='passThreshold', ge=0, le=1)
    items: list[Case] = Field(min_length=1, max_length=200)


class Grade(BaseModel):
    score: float = Field(ge=0, le=1)
    passed: bool
    reasoning: str
    error: str | None = None
    fieldScores: dict[str, float] | None = None
    metrics: dict[str, float] | None = None


@app.middleware('http')
async def authenticate(
    request: Request, call_next: RequestResponseEndpoint
) -> Response:
    token = os.environ.get('MARIE_EVALS_TOKEN')
    if not token:
        return JSONResponse({'detail': 'Scoring is disabled'}, status_code=503)
    auth = request.headers.get('authorization', '')
    if not secrets.compare_digest(auth.encode(), f'Bearer {token}'.encode()):
        return JSONResponse({'detail': 'Unauthorized'}, status_code=401)
    length = request.headers.get('content-length', '')
    if not length.isdecimal() or int(length) > 8 * 1024 * 1024:
        return JSONResponse({'detail': 'Invalid request size'}, status_code=413)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def invalid_request(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    # Validation errors may contain document text. Keep it out of responses.
    return JSONResponse({'detail': 'Invalid evaluation request'}, status_code=422)


@lru_cache(maxsize=64)
def _structured(fields: tuple[tuple[str, type], ...]) -> StructuredOutputSimilarity:
    model = create_model(
        'ExtractedFields', **{key: (kind, ...) for key, kind in fields}
    )
    return StructuredOutputSimilarity(model)


def _fields(text: str) -> dict[str, str | float | bool]:
    data = json.loads(text)
    if not isinstance(data, dict) or not 1 <= len(data) <= 100:
        raise ValueError('Expected a non-empty object')
    for name, value in data.items():
        if (
            not name.isidentifier()
            or len(name) > 100
            or name.startswith(('_', 'model_'))
            or hasattr(BaseModel, name)
            or name in {'constructor', 'prototype'}
            or not isinstance(value, (str, float, int, bool))
            or (isinstance(value, float) and not math.isfinite(value))
        ):
            raise ValueError('Unsupported field')
    return data


def _tools(text: str) -> list[str]:
    names = json.loads(text)
    if not isinstance(names, list) or not all(
        isinstance(name, str) and name for name in names
    ):
        raise ValueError('Expected tool names')
    return names


def _error(message: str) -> Grade:
    return Grade(score=0, passed=False, reasoning='', error=message)


def _score(batch: Batch, case: Case) -> Grade:
    expected = case.expected_output
    if not expected:
        return _error('Provide an expected output or a fixed reference.')
    try:
        if batch.metric == 'structured':
            reference = _fields(expected)
            actual = _fields(case.output)
            schema = tuple((name, type(value)) for name, value in reference.items())
            result = _structured(schema).evaluate(
                EvaluationData(
                    input='', actual_output=actual, expected_output=reference
                )
            )[0]
            meta = result.metadata or {}
            if meta.get('error') or not meta.get('field_scores'):
                return _error(
                    'Check the required fields and types against the reference.'
                )
            return Grade(
                score=result.score,
                passed=result.score >= batch.threshold,
                reasoning=result.reason,
                fieldScores=meta['field_scores'],
                metrics={key: meta[key] for key in ('precision', 'recall', 'f1')},
            )

        if batch.metric == 'tool_sequence':
            data = EvaluationData(
                input='',
                actual_output=_tools(case.output),
                expected_output=_tools(expected),
            )
        else:
            data = EvaluationData(
                input='', actual_output=case.output, expected_output=expected
            )
        evaluator = Contains(expected) if batch.metric == 'contains' else Equals()
        result = evaluator.evaluate(data)[0]
        return Grade(
            score=result.score,
            passed=result.score >= batch.threshold,
            reasoning='Matched reference'
            if result.test_pass
            else 'Reference did not match',
        )
    except (ValueError, TypeError, OverflowError, RecursionError):
        return _error(
            'Use JSON arrays of tool names.'
            if batch.metric == 'tool_sequence'
            else 'Use flat JSON objects with named string, number or boolean fields.'
        )


@app.post('/v1/evaluations', response_model_exclude_none=True)
def evaluate(batch: Batch) -> list[Grade]:
    """Score independent outputs in request order without invoking a model."""
    return [_score(batch, item) for item in batch.items]
