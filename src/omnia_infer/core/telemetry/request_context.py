"""``RequestContext``: one request's id, the model and mode it turned out to name, and (under
tenancy) the tenant it is for, for every line logged and every metric recorded while it is
served.

The id is the one join key across the gateway and its engines: a client's own ``X-Request-Id``
is kept when it is safe to log (``[A-Za-z0-9._:-]``, 1 to 128 characters), otherwise a new one
is made; it is never refused. It lives in a ``ContextVar``, so each asyncio task (and the start
task a request begins) sees its own.
"""

from __future__ import annotations

import contextvars
import re
import uuid
from typing import Optional

#: The header the id travels in, both ways and to the engine.
REQUEST_ID_HEADER = "X-Request-Id"

_ACCEPTED = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_CURRENT: contextvars.ContextVar[Optional[RequestContext]] = contextvars.ContextVar(
    "omnia_infer_request", default=None)


class RequestContext:
    """The request being served: its id, and once its model is resolved, model and mode."""

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self.model = ""
        self.mode = ""
        #: The tenant its token belongs to; "" without tenancy (``[tenants]``).
        self.tenant = ""
        #: ``(predicted cached tokens, prompt tokens)`` when a precise route predicted them
        #: (D25); None otherwise.
        self.prefix: Optional[tuple[int, int]] = None

    @classmethod
    def begin(cls, incoming: Optional[str]) -> tuple[RequestContext, contextvars.Token]:
        """A context for a new request, made current: ``incoming`` as its id when
        :meth:`accepted`, else a new one. :meth:`end` with the token when it is done."""
        context = cls(incoming if cls.accepted(incoming) else uuid.uuid4().hex)
        return context, _CURRENT.set(context)

    @staticmethod
    def end(token: contextvars.Token) -> None:
        """Make current again whatever was before :meth:`begin`."""
        _CURRENT.reset(token)

    @classmethod
    def current(cls) -> Optional[RequestContext]:
        """The request being served here; None outside one."""
        return _CURRENT.get()

    @staticmethod
    def accepted(raw: Optional[str]) -> bool:
        """Whether a client's id is kept: letters, digits and ``._:-``, 1 to 128 of them."""
        return bool(raw) and _ACCEPTED.fullmatch(raw) is not None

    def label(self, model: str, mode: str) -> None:
        """The model and mode the request resolved to."""
        self.model = model
        self.mode = mode

    def assign(self, tenant: str) -> None:
        """The tenant the request is for (tenancy only)."""
        self.tenant = tenant

    def note_prefix(self, predicted: int, prompt: int) -> None:
        """The router predicted ``predicted`` of the prompt's ``prompt`` tokens cached on the
        replica it chose."""
        self.prefix = (predicted, prompt)
