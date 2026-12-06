"""Optional API-key authentication (enabled when API_KEYS is set)."""

from __future__ import annotations

import hmac
import os

from fastapi import Header, HTTPException, status


def _keys() -> list[str]:
    return [k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()]


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    keys = _keys()
    if not keys:
        return
    if not x_api_key or not any(hmac.compare_digest(x_api_key, k) for k in keys):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing X-API-Key")
