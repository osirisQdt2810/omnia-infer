"""``require``: a route's own check of what the request's token may do.

The middleware (``gateway/api/policy/``) already checked the same table before the request came
here; this is defense in depth, explicit in the routes that change what is installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import Depends, Request
from fastapi.params import Depends as DependsType

from omnia_infer.core.errors import Forbidden
from omnia_infer.core.home.tokens import Permission, refusal

if TYPE_CHECKING:
    from omnia_infer.core.home.tokens import TokenHolder


def require(permission: Permission) -> DependsType:
    """A route ``dependencies=[...]`` entry: refuses with :class:`Forbidden` unless the
    request's token grants ``permission`` (defense in depth; ``AccessGuard`` already
    checked, with the same words)."""

    def checker(request: Request) -> "TokenHolder":
        holder = request.state.holder
        if not holder.permits(permission):
            raise Forbidden(refusal(holder.name, permission))
        return holder

    return Depends(checker)
