"""API key gate for mutating catalog routes."""

from __future__ import annotations

import os
import secrets
from typing import Annotated

from fastapi import Header, HTTPException, status

ENV_API_KEY = "API_KEY"
API_KEY_HEADER = "X-API-Key"


def configured_api_key() -> str | None:
    """Return the configured API key, or ``None`` when unset/blank."""
    value = os.environ.get(ENV_API_KEY)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def require_api_key(
    x_api_key: Annotated[str | None, Header(alias=API_KEY_HEADER)] = None,
) -> None:
    """Reject mutating requests unless ``X-API-Key`` matches ``API_KEY``.

    Raises:
        HTTPException: 503 when ``API_KEY`` is unset; 401 when the header
            is missing or does not match.
    """
    expected = configured_api_key()
    if expected is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API_KEY is not configured; mutating catalog routes are disabled",
        )
    provided = (x_api_key or "").strip()
    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key",
        )
