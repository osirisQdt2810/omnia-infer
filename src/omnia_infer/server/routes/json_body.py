"""A request's body as a JSON object, with a default where it is not one."""

from __future__ import annotations

from typing import Any

from fastapi import Request

#: ``read``'s "no default given".
_EMPTY = object()


class JsonBody:
    """Reads a request body that should be a JSON object."""

    @staticmethod
    async def read(request: Request, default: Any = _EMPTY) -> Any:
        """The body as a JSON object; ``{}`` (or ``default``) when it is empty, not JSON, or not
        an object."""
        try:
            data = await request.json()
        except Exception:  # noqa: BLE001 - an empty or non-JSON body means "the defaults"
            return {} if default is _EMPTY else default
        if isinstance(data, dict):
            return data
        return {} if default is _EMPTY else default
