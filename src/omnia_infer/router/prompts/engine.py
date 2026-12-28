"""The engine tokenises for the router (D26), the fallback since 0.19 (D31): the pool asks one
replica's own ``/tokenize``, which renders the chat template exactly as the request will be, and
keys the tokens it answers with omnia's block keys (D25).

Holds: ``TokenizeCall`` (pure: what a request asks the engine to tokenise, and what its answer
reads as; pinned by ``contracts/conformance/kv/v1/render/`` and ``tokenizer/``; the local
tokenizer renders the same body), ``Engine`` (what is asked: a replica), ``TokenizeMeter``
(what a call records; ``RefMeter`` satisfies it) and ``EngineTokenizer`` (the call itself,
within :attr:`EngineTokenizer.timeout_seconds`).
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Protocol

from omnia_infer.core.contracts.kv.keys import BlockKeys

if TYPE_CHECKING:
    from omnia_infer.core.contracts.kv.source import EngineKvEvents

_UINT32 = 2 ** 32
#: A chat request's fields that change what its template renders, forwarded as they are.
_CHAT_FIELDS = ("tools", "continue_final_message", "chat_template", "chat_template_kwargs",
                "documents")


class TokenizeCall:
    """What a request asks its engine to tokenise (vLLM's ``/tokenize`` body), and what the
    answer reads as. Never raises: what it cannot say is None (the route stays approximate)."""

    MAX_BODY_BYTES: ClassVar[int] = 1 << 20

    @classmethod
    def body(cls, path: str, request: bytes, model: str) -> Optional[bytes]:
        """The ``/tokenize`` body for ``request`` posted to ``path``, for ``model`` (the id the
        engine serves it under): a chat's messages with
        what its template reads (``add_generation_prompt`` true and ``add_special_tokens``
        false unless it says otherwise, as a chat request is rendered), or a completion's
        prompt string; None for anything else (a non-text part, a list of prompts, another
        route, a body over 1 MiB or not JSON)."""
        asked = cls.asked(path, request, model)
        return json.dumps(asked).encode() if asked is not None else None

    @classmethod
    def asked(cls, path: str, request: bytes, model: str) -> Optional[dict[str, Any]]:
        """:meth:`body`, as the object it writes (what a tokenizer lane renders, 0.19)."""
        payload = cls._payload(request)
        if payload is None:
            return None
        if path.endswith("/chat/completions"):
            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages \
                    or not all(cls._text_only(m) for m in messages):
                return None
            out: dict[str, Any] = {"model": model, "messages": messages,
                                   "add_generation_prompt": payload.get(
                                       "add_generation_prompt", True),
                                   "add_special_tokens": payload.get("add_special_tokens",
                                                                     False)}
            out.update({f: payload[f] for f in _CHAT_FIELDS if payload.get(f) is not None})
            return out
        if path.endswith("/completions") and isinstance(payload.get("prompt"), str):
            return {"model": model, "prompt": payload["prompt"],
                    "add_special_tokens": payload.get("add_special_tokens", True)}
        return None

    @classmethod
    def given_tokens(cls, path: str, request: bytes) -> Optional[list[int]]:
        """A completion whose prompt is already token ids: those; None otherwise."""
        payload = cls._payload(request)
        if payload is None or not path.endswith("/completions") \
                or path.endswith("/chat/completions"):
            return None
        return cls._ids(payload.get("prompt"))

    @classmethod
    def tokens(cls, reply: bytes) -> Optional[list[int]]:
        """The ``tokens`` of an engine's ``/tokenize`` answer; None for any other answer."""
        try:
            data = json.loads(reply)
        except (ValueError, RecursionError):
            return None
        return cls._ids(data.get("tokens")) if isinstance(data, dict) else None

    @staticmethod
    def _ids(value: Any) -> Optional[list[int]]:
        if not isinstance(value, list) or not value or not all(
                isinstance(t, int) and not isinstance(t, bool) and 0 <= t < _UINT32
                for t in value):
            return None
        return value

    @classmethod
    def _payload(cls, request: bytes) -> Optional[dict]:
        if not request or len(request) > cls.MAX_BODY_BYTES:
            return None
        try:
            payload = json.loads(request)
        except (ValueError, RecursionError):
            return None
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _text_only(message: Any) -> bool:
        """A message whose content is a string, nothing, or text parts only."""
        if not isinstance(message, dict):
            return False
        content = message.get("content")
        if content is None or isinstance(content, str):
            return True
        return isinstance(content, list) and all(
            isinstance(part, dict) and part.get("type") == "text"
            and isinstance(part.get("text"), str) for part in content)


class Engine(Protocol):
    """Where a prompt is sent to be tokenised: one run of a replica (``CurrentRun``)."""

    async def send(self, method: str, path: str, body: bytes, headers: dict) -> Any:
        """The engine's reply, read whole."""
        ...


class TokenizeMeter(Protocol):
    """What a tokenize records; the prompts package never imports the serving metrics."""

    def tokenized(self, outcome: str, seconds: float) -> None: ...


class EngineTokenizer:
    """Asks a replica's engine for a prompt's tokens and keys them, within
    :attr:`timeout_seconds`; every call counted by its outcome."""

    timeout_seconds: ClassVar[float] = 0.1

    async def blocks(self, replica: Engine, source: "EngineKvEvents", path: str, body: bytes,
                     model: str, block_tokens: int,
                     meter: "TokenizeMeter") -> Optional[tuple[tuple[int, ...], int]]:
        """``(the prompt's block keys, its tokens)``; None when there is nothing to ask, or the
        engine did not answer well in time (``timeout``, ``error``, ``unread``)."""
        tokens = TokenizeCall.given_tokens(path, body)
        if tokens is None:
            request = TokenizeCall.body(path, body, model)
            if request is None or not source.tokenize_path:
                return None
            began = time.perf_counter()
            tokens, outcome = await self._ask(replica, source.tokenize_path, request)
            meter.tokenized(outcome, time.perf_counter() - began)
            if tokens is None:
                return None
        return BlockKeys.of(model, block_tokens, tokens), len(tokens)

    async def _ask(self, replica: Engine, tokenize_path: str, request: bytes,
                   timeout: Optional[float] = None) -> tuple[Optional[list[int]], str]:
        """``request``'s tokens from ``replica`` (None when it failed), and the outcome."""
        try:
            response = await asyncio.wait_for(
                replica.send("POST", tokenize_path, request,
                            {"Content-Type": "application/json"}),
                self.timeout_seconds if timeout is None else timeout)
        except asyncio.TimeoutError:
            return None, "timeout"
        except Exception:  # noqa: BLE001 - any failure leaves the route approximate
            return None, "error"
        if response.status_code != 200:
            return None, "error"
        tokens = TokenizeCall.tokens(response.content)
        return (tokens, "ok") if tokens is not None else (None, "unread")

    async def tokens(self, replica: Engine, tokenize_path: str, request: bytes, *,
                     timeout: float) -> Optional[list[int]]:
        """The engine's tokens for a ``/tokenize`` ``request``, uncounted (a shadow check's
        call, off the request's path); None when it did not answer well within ``timeout``."""
        return (await self._ask(replica, tokenize_path, request, timeout))[0]
