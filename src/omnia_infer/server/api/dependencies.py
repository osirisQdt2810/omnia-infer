"""``ApiDependencies``: ``Depends()`` for the token holder, and a per-route scope check.

The middleware (:class:`~omnia_infer.server.api.policy.access.AccessGuard`) already enforces
:class:`~omnia_infer.server.api.policy.scopes.ScopePolicy`'s table; ``require`` is defense in
depth, explicit in the one router that needs it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from fastapi import Depends, Header, Request
from fastapi.params import Depends as DependsType

from omnia_infer.client.schemas.values import MODE_HEADER
from omnia_infer.core.errors import Forbidden
from omnia_infer.server.api.policy.access import AccessGuard
from omnia_infer.server.services.tenancy.tokens import Permission

if TYPE_CHECKING:
    from omnia_infer.server.services.tenancy.tokens import TokenHolder


class ApiDependencies:
    @staticmethod
    def holder(request: Request) -> "TokenHolder":
        return request.state.holder

    @staticmethod
    def require(permission: Permission) -> DependsType:
        """A route ``dependencies=[...]`` entry: refuses with :class:`Forbidden` unless the
        request's token grants ``permission`` (defense in depth; ``AccessGuard`` already
        checked, with the same words)."""

        def checker(request: Request) -> "TokenHolder":
            holder = request.state.holder
            if not holder.permits(permission):
                raise Forbidden(AccessGuard.refusal(holder.name, permission))
            return holder

        return Depends(checker)

    @staticmethod
    def mode_header() -> DependsType:
        """A model route's ``dependencies=[...]`` entry that documents the ``X-Omnia-Mode``
        request header in the contract; reading it is the inference service's own
        (``ModelResolver``), so this does nothing with it."""

        def documented(mode: Optional[str] = Header(
                None, alias=MODE_HEADER,
                description="cpu or gpu: the mode to run the model in. Without it: the mode "
                            "it is loaded in now, else GPU where it is installed and viable, "
                            "else CPU. A mode it is not installed in is 404 "
                            "model_not_installed.")) -> None:
            return None

        return Depends(documented)
