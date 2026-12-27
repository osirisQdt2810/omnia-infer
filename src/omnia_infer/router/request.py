"""``RouteRequest``: what the router reads from a request, cheaply and once (§6.6, D7).

The prompt is read as text, never tokenised here (the pool may add the engine's own block keys,
D26): its leading full chunks of
:attr:`RouteRequest.CHUNK_CHARS` characters are hashed, each chained to the one before, so two
prompts share a leading hash exactly as far as they share their leading text. The session (the
``X-Session-Id`` header, else the OpenAI ``user`` field) is kept only as a digest. Nothing of
the prompt or the session is kept or logged.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, ClassVar, Mapping

from omnia_infer.core.contracts.gateway.messages import RouteDigest

#: The header a client names its conversation with (case does not matter).
SESSION_HEADER = "X-Session-Id"


@dataclasses.dataclass(frozen=True)
class RouteRequest:
    """One request, as the router sees it."""

    #: Chained 64-bit hashes of the prompt's leading FULL chunks.
    chunks: tuple[int, ...] = ()
    #: A digest of the session; "" for none.
    session: str = dataclasses.field(default="", repr=False)
    #: The prompt's block keys (``kv.v1``, D25), from the engine's own tokens; empty unless
    #: the pool tokenised it (never set by :meth:`of`). Since 0.19 (D33) they may be a
    #: *partial* keying: an exact leading prefix, :attr:`prompt_tokens` then an estimate.
    blocks: tuple[int, ...] = dataclasses.field(default=(), repr=False)
    #: The tokens a block of :attr:`blocks` holds, and the prompt's tokens in all.
    block_tokens: int = 0
    prompt_tokens: int = 0

    CHUNK_CHARS: ClassVar[int] = 512
    #: The most blocks a prompt is keyed by (``kv.v1``'s own bound).
    MAX_BLOCKS: ClassVar[int] = 2048
    #: At most this many chunks are hashed: 32k characters.
    MAX_CHUNKS: ClassVar[int] = 64
    #: A larger body is not parsed: no chunks (the session header is still read).
    MAX_BODY_BYTES: ClassVar[int] = 1 << 20

    @property
    def total_blocks(self) -> int:
        """The prompt's full blocks in all: :attr:`blocks` for a full keying, more for a
        partial one (its estimated tokens), at most :attr:`MAX_BLOCKS`."""
        if not self.block_tokens:
            return len(self.blocks)
        return max(len(self.blocks),
                   min(self.prompt_tokens // self.block_tokens, self.MAX_BLOCKS))

    def digest(self) -> RouteDigest:
        """What a gateway worker sends the coordinator of it (``omnia.gateway.v1``)."""
        return RouteDigest(tuple(f"{c:016x}" for c in self.chunks), self.session,
                           tuple(f"{b:016x}" for b in self.blocks), self.block_tokens,
                           self.prompt_tokens)

    @classmethod
    def of_digest(cls, digest: RouteDigest) -> RouteRequest:
        """The request ``digest`` was made of, exactly.

        Raises:
            ValueError: a hash that is not hex.
        """
        return cls(tuple(int(c, 16) for c in digest.chunks), digest.session,
                   tuple(int(b, 16) for b in digest.blocks), digest.block_tokens,
                   digest.prompt_tokens)

    @classmethod
    def of(cls, body: bytes, headers: Mapping[str, str]) -> RouteRequest:
        """``body`` and ``headers`` read; never raises. Only a JSON object body has a prompt:
        the tools (``json.dumps``, keys sorted) if any, then each message's role and content
        (a string, or each part's ``text``, other parts dumped with sorted keys); else
        ``prompt`` (a string, or a list of strings); else ``input``."""
        wanted = SESSION_HEADER.lower()
        session = next((str(v) for k, v in headers.items() if k.lower() == wanted), "").strip()
        payload = cls._payload(body)
        if not session and isinstance(payload.get("user"), str):
            session = payload["user"].strip()
        try:
            text = cls._prompt(payload)
        except (TypeError, ValueError, RecursionError):
            text = ""
        return cls(cls.chained(text), cls._digest(session) if session else "")

    @classmethod
    def chained(cls, text: str) -> tuple[int, ...]:
        """``h0 = 0; h_i = blake2b(h_(i-1) as 8 bytes + chunk_i as UTF-8)``, 8 bytes each, for
        the ``len(text) // CHUNK_CHARS`` full chunks, at most :attr:`MAX_CHUNKS`."""
        hashes: list[int] = []
        previous = 0
        for index in range(min(len(text) // cls.CHUNK_CHARS, cls.MAX_CHUNKS)):
            chunk = text[index * cls.CHUNK_CHARS:(index + 1) * cls.CHUNK_CHARS]
            digest = hashlib.blake2b(previous.to_bytes(8, "big")
                                     + chunk.encode("utf-8", "surrogatepass"), digest_size=8)
            previous = int.from_bytes(digest.digest(), "big")
            hashes.append(previous)
        return tuple(hashes)

    @classmethod
    def _payload(cls, body: bytes) -> dict:
        """The body as a JSON object; ``{}`` for anything else (empty, multipart, too large,
        not JSON, not an object)."""
        if not body or len(body) > cls.MAX_BODY_BYTES or body[:256].lstrip()[:1] != b"{":
            return {}
        try:
            payload = json.loads(body)
        except (ValueError, RecursionError):
            return {}
        return payload if isinstance(payload, dict) else {}

    @classmethod
    def _prompt(cls, payload: dict) -> str:
        tools = payload.get("tools")
        text = json.dumps(tools, sort_keys=True) if tools is not None else ""
        messages = payload.get("messages")
        if isinstance(messages, list):
            for message in messages:
                if isinstance(message, dict):
                    text += (f"{message.get('role', '')}\x1f"
                             f"{cls._content(message.get('content'))}\x1e")
            return text
        for field in ("prompt", "input"):
            value = payload.get(field)
            if isinstance(value, str):
                return text + value
            if isinstance(value, list):
                return text + "\x1e".join(v for v in value if isinstance(v, str))
        return text

    @staticmethod
    def _content(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(part["text"] if isinstance(part, dict)
                           and isinstance(part.get("text"), str)
                           else json.dumps(part, sort_keys=True) for part in content)
        return json.dumps(content, sort_keys=True)

    @staticmethod
    def _digest(session: str) -> str:
        return hashlib.blake2b(session.encode("utf-8", "surrogatepass"),
                               digest_size=8).hexdigest()
