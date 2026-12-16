"""Single-host development access for the LiteLLM proxy."""

import os
from secrets import compare_digest

from fastapi import Request
from litellm.proxy._types import (
    LiteLLMRoutes,
    LitellmUserRoles,
    ProxyException,
    UserAPIKeyAuth,
)

_INFERENCE = {
    ('GET', '/models'),
    ('GET', '/v1/models'),
    ('GET', '/api/v1/models'),
    ('GET', '/model_group/info'),
    ('POST', '/chat/completions'),
    ('POST', '/v1/chat/completions'),
}


async def user_api_key_auth(request: Request, api_key: str | None) -> UserAPIKeyAuth:
    """Allow local inference and reserve management operations for the admin."""
    master = os.environ.get('LITELLM_MASTER_KEY')
    if master and api_key and compare_digest(api_key.encode(), master.encode()):
        return UserAPIKeyAuth(api_key=api_key, user_role=LitellmUserRoles.PROXY_ADMIN)

    path = request.scope['path']
    if (
        request.method,
        path,
    ) in _INFERENCE or path in LiteLLMRoutes.public_routes.value:
        return UserAPIKeyAuth(
            user_id='local-inference', user_role=LitellmUserRoles.INTERNAL_USER
        )
    raise ProxyException(
        message='A master key is required for this management route',
        type='auth_error',
        param='api_key',
        code=401,
    )
