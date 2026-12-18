from typing import Literal

from fastapi import HTTPException, Request
from fastapi.security import HTTPBearer

from marie.auth.api_key_manager import APIKeyManager, WorkspaceJobKey


class TokenBearer(HTTPBearer):
    def __init__(
        self,
        auto_error: bool = True,
        *,
        access: Literal['service', 'operator', 'invoke'] = 'service',
    ) -> None:
        super().__init__(auto_error=auto_error)
        self.access = access

    async def __call__(self, request: Request) -> str | WorkspaceJobKey:
        credentials = await HTTPBearer(auto_error=False)(request)
        try:
            key = await APIKeyManager.authenticate(
                credentials.credentials if credentials else None
            )
        except Exception:
            raise HTTPException(503, 'Gateway key lookup unavailable') from None
        if not key:
            raise HTTPException(
                status_code=401,
                detail='authentication_required',
                headers={'WWW-Authenticate': 'Bearer'},
            )
        if self.access == 'invoke':
            return key
        if isinstance(key, WorkspaceJobKey) or (
            self.access == 'service' and not APIKeyManager.is_service(key)
        ):
            raise HTTPException(403, 'Deployment permission required')
        return key
