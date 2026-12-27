"""``HotFrames``: the per-request frames of ``omnia.gateway.v1`` written and read by hand (0.19,
Q14), the supervisor's measured hot spot. ``Admit``, ``Admitted``, ``Release`` and
``StreamEnded`` (and the ``RouteDigest``, ``FlowTerms`` and ``PromptInput`` they hold) skip
``ProtoJson``'s reflection: the bytes written are exactly the ones ``Frame.dumps`` writes (golden
files and a seeded property test hold them equal), and a frame is read by hand only in the form
this writer gives it (snake_case keys it knows, each value of its exact type); anything else (a
lowerCamelCase key, a number as a string, an unknown field, an error) is read by
``Frame.loads``, unchanged. So the wire and every decision stay byte for byte as before.
"""

from __future__ import annotations

import json
from typing import Any, Callable, ClassVar, Mapping, Optional

from omnia_infer.core.contracts.admission.grant import Outcome
from omnia_infer.core.contracts.gateway.messages import (
    Admit,
    Admitted,
    FlowTerms,
    Frame,
    PromptInput,
    Release,
    StreamEnded,
)
from omnia_infer.core.contracts.routing.digest import RouteDigest
from omnia_infer.core.contracts.wire import UINT32_MAX

#: The names this reader takes, per message (anything else: ``Frame.loads``).
_KEYS = {
    "admit": frozenset({"call", "model", "mode", "request_id", "digest", "flow",
                        "wait_seconds", "prompt"}),
    "admitted": frozenset({"call", "ticket", "key", "base_url", "proxied", "headers",
                           "predicted_tokens", "resend_unsent", "waited_seconds"}),
    "release": frozenset({"ticket", "outcome"}),
    "stream_ended": frozenset({"ticket"}),
    "digest": frozenset({"chunks", "session", "blocks", "block_tokens", "prompt_tokens"}),
    "flow": frozenset({"tenant", "weight", "rank"}),
    "prompt": frozenset({"path", "body"}),
}
_OUTCOMES = {f"OUTCOME_{o.name}": o for o in Outcome}


class _NotHot(Exception):
    """A value this writer or reader does not handle by hand: the general codec does."""


def _uint(value: Any) -> int:
    if type(value) is not int or not 0 <= value <= UINT32_MAX:
        raise _NotHot
    return value


def _float(value: Any) -> float:
    if type(value) is not float or value != value or value in (float("inf"), float("-inf")):
        raise _NotHot
    return value


def _str(value: Any) -> str:
    if type(value) is not str:
        raise _NotHot
    return value


def _bool(value: Any) -> bool:
    if type(value) is not bool:
        raise _NotHot
    return value


def _strs(value: Any) -> tuple[str, ...]:
    if type(value) is not list:
        raise _NotHot
    return tuple(_str(v) for v in value)


class HotFrames:
    """``Frame.of(message).dumps()`` and ``Frame.loads(payload).body`` for the per-request
    frames, by hand; every other frame through ``Frame``."""

    _WRITERS: ClassVar[Mapping[type, tuple[str, Callable[[Any], dict]]]] = {}
    _READERS: ClassVar[Mapping[str, Callable[[Any], Any]]] = {}

    @classmethod
    def dumps(cls, message: Any) -> bytes:
        """``message`` as one frame's payload, byte for byte ``Frame.of(message).dumps()``.

        Raises:
            ~omnia_infer.core.contracts.wire.WireError: as ``Frame.dumps``.
        """
        writer = cls._WRITERS.get(type(message))
        if writer is not None:
            try:
                written = writer[1](message)
            except _NotHot:
                pass
            else:
                return json.dumps({writer[0]: written}, sort_keys=True, allow_nan=False,
                                  separators=(",", ":")).encode()
        return Frame.of(message).dumps()

    @classmethod
    def body(cls, payload: bytes) -> Any:
        """``Frame.loads(payload).body``.

        Raises:
            ~omnia_infer.core.contracts.wire.WireError: as ``Frame.loads``.
        """
        try:
            data = json.loads(payload)
        except ValueError:
            return Frame.loads(payload).body  # raises its own error
        if type(data) is dict and len(data) == 1:
            name, raw = next(iter(data.items()))
            reader = cls._READERS.get(name)
            if reader is not None and type(raw) is dict and raw.keys() <= _KEYS[name]:
                try:
                    return reader(raw)
                except _NotHot:
                    pass
        return Frame.loads(payload).body

    # --- writing: what ProtoJson writes, zero fields left out -----------------------------------
    @staticmethod
    def _digest(digest: RouteDigest) -> dict:
        out: dict[str, Any] = {}
        if digest.chunks:
            out["chunks"] = [_str(c) for c in digest.chunks]
        if _str(digest.session):
            out["session"] = digest.session
        if digest.blocks:
            out["blocks"] = [_str(b) for b in digest.blocks]
        if _uint(digest.block_tokens):
            out["block_tokens"] = digest.block_tokens
        if _uint(digest.prompt_tokens):
            out["prompt_tokens"] = digest.prompt_tokens
        return out

    @staticmethod
    def _flow(flow: FlowTerms) -> dict:
        out: dict[str, Any] = {}
        if _str(flow.tenant):
            out["tenant"] = flow.tenant
        if _float(flow.weight) != 0.0:
            out["weight"] = flow.weight
        if _uint(flow.rank):
            out["rank"] = flow.rank
        return out

    @staticmethod
    def _prompt(prompt: PromptInput) -> dict:
        out = {}
        if _str(prompt.path):
            out["path"] = prompt.path
        if _str(prompt.body):
            out["body"] = prompt.body
        return out

    @classmethod
    def _admit(cls, admit: Admit) -> dict:
        out: dict[str, Any] = {}
        if _uint(admit.call):
            out["call"] = admit.call
        for name in ("model", "mode", "request_id"):
            if _str(getattr(admit, name)):
                out[name] = getattr(admit, name)
        if admit.digest is not None:
            out["digest"] = cls._digest(admit.digest)
        if admit.flow is not None:
            out["flow"] = cls._flow(admit.flow)
        if _float(admit.wait_seconds) != 0.0:
            out["wait_seconds"] = admit.wait_seconds
        if admit.prompt is not None:
            out["prompt"] = cls._prompt(admit.prompt)
        return out

    @staticmethod
    def _admitted(admitted: Admitted) -> dict:
        out: dict[str, Any] = {}
        for name in ("call", "ticket"):
            if _uint(getattr(admitted, name)):
                out[name] = getattr(admitted, name)
        for name in ("key", "base_url"):
            if _str(getattr(admitted, name)):
                out[name] = getattr(admitted, name)
        if _bool(admitted.proxied):
            out["proxied"] = True
        if admitted.headers:
            out["headers"] = {_str(k): _str(v) for k, v in admitted.headers.items()}
        if admitted.predicted_tokens is not None:
            out["predicted_tokens"] = _uint(admitted.predicted_tokens)
        if _bool(admitted.resend_unsent):
            out["resend_unsent"] = True
        if _float(admitted.waited_seconds) != 0.0:
            out["waited_seconds"] = admitted.waited_seconds
        return out

    @staticmethod
    def _release(release: Release) -> dict:
        out: dict[str, Any] = {}
        if _uint(release.ticket):
            out["ticket"] = release.ticket
        if type(release.outcome) is not Outcome:
            raise _NotHot
        if release.outcome is not Outcome.UNSPECIFIED:
            out["outcome"] = f"OUTCOME_{release.outcome.name}"
        return out

    @staticmethod
    def _stream_ended(ended: StreamEnded) -> dict:
        return {"ticket": ended.ticket} if _uint(ended.ticket) else {}

    # --- reading: only what the writer above gives -----------------------------------------------
    @staticmethod
    def _read_digest(raw: Any) -> RouteDigest:
        if type(raw) is not dict or not raw.keys() <= _KEYS["digest"]:
            raise _NotHot
        return RouteDigest(_strs(raw.get("chunks", [])), _str(raw.get("session", "")),
                           _strs(raw.get("blocks", [])), _uint(raw.get("block_tokens", 0)),
                           _uint(raw.get("prompt_tokens", 0)))

    @staticmethod
    def _read_flow(raw: Any) -> FlowTerms:
        if type(raw) is not dict or not raw.keys() <= _KEYS["flow"]:
            raise _NotHot
        return FlowTerms(_str(raw.get("tenant", "")), _float(raw.get("weight", 0.0)),
                         _uint(raw.get("rank", 0)))

    @staticmethod
    def _read_prompt(raw: Any) -> PromptInput:
        if type(raw) is not dict or not raw.keys() <= _KEYS["prompt"]:
            raise _NotHot
        return PromptInput(_str(raw.get("path", "")), _str(raw.get("body", "")))

    @classmethod
    def _read_admit(cls, raw: dict) -> Admit:
        digest, flow, prompt = raw.get("digest"), raw.get("flow"), raw.get("prompt")
        return Admit(_uint(raw.get("call", 0)), _str(raw.get("model", "")),
                     _str(raw.get("mode", "")), _str(raw.get("request_id", "")),
                     cls._read_digest(digest) if digest is not None else None,
                     cls._read_flow(flow) if flow is not None else None,
                     _float(raw.get("wait_seconds", 0.0)),
                     cls._read_prompt(prompt) if prompt is not None else None)

    @staticmethod
    def _read_admitted(raw: dict) -> Admitted:
        headers = raw.get("headers", {})
        if type(headers) is not dict:
            raise _NotHot
        predicted: Optional[int] = raw.get("predicted_tokens")
        return Admitted(_uint(raw.get("call", 0)), _uint(raw.get("ticket", 0)),
                        _str(raw.get("key", "")), _str(raw.get("base_url", "")),
                        _bool(raw.get("proxied", False)),
                        {_str(k): _str(v) for k, v in headers.items()},
                        _uint(predicted) if predicted is not None else None,
                        _bool(raw.get("resend_unsent", False)),
                        _float(raw.get("waited_seconds", 0.0)))

    @staticmethod
    def _read_release(raw: dict) -> Release:
        outcome = raw.get("outcome", "OUTCOME_UNSPECIFIED")
        if type(outcome) is not str or outcome not in _OUTCOMES:
            raise _NotHot
        return Release(_uint(raw.get("ticket", 0)), _OUTCOMES[outcome])

    @staticmethod
    def _read_stream_ended(raw: dict) -> StreamEnded:
        return StreamEnded(_uint(raw.get("ticket", 0)))


HotFrames._WRITERS = {
    Admit: ("admit", HotFrames._admit), Admitted: ("admitted", HotFrames._admitted),
    Release: ("release", HotFrames._release),
    StreamEnded: ("stream_ended", HotFrames._stream_ended)}
HotFrames._READERS = {
    "admit": HotFrames._read_admit, "admitted": HotFrames._read_admitted,
    "release": HotFrames._read_release, "stream_ended": HotFrames._read_stream_ended}
