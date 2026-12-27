"""``PromptKeyer``: one pool's way to a prompt's block keys (D25, D31): the routing process's own
tokenizer lanes first, the engine's ``/tokenize`` when the lanes cannot render the request, and
the approximate route when neither answers in time.

The decision, per request whose pool streams KV events:

- a completion of token ids: keyed as given;
- local tokenising on (the files found, the ``[kv]`` extra installed, not turned off): the
  request's ``/tokenize`` body goes to its lane. ``ok``: its keys; ``partial``: the keys of its
  cached prefix and an estimated token count, and a ``populate`` job encodes the rest for the
  next request; ``unsupported`` (the engine must render it) or ``error``: the engine is asked;
  ``busy``, ``timeout`` or ``broken``: approximate (the lane is the bottleneck, and the engine's
  call costs more);
- otherwise the engine is asked (0.18's path, within 100 ms), else approximate.

**The shadow check.** The local tokens are compared, off the request's path and one at a time, with
the engine's own ``/tokenize`` for the model's first :attr:`PromptKeyer.shadow_first` ``ok`` results
and one in :attr:`PromptKeyer.shadow_every` after them. One difference turns local tokenising off
for the model until its pool is built again, says so once (the first differing block, never any
text) and counts ``local_mismatch``; the engine's path takes over, exactly 0.18's behaviour.

Every answer is counted in ``omnia_infer_router_tokenize_total`` (``local_ok``,
``local_partial``, ``local_unsupported``, ``local_busy``, ``local_timeout``, ``local_error``,
``local_mismatch``, and the engine's own outcomes), and the tokens a lane took from its
PrefixStore or encoded in ``omnia_infer_tokenizer_tokens_total``.

Holds: ``KeyerMeter`` (what keying records; ``RefMeter`` satisfies it) and ``PromptKeyer``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from typing import TYPE_CHECKING, ClassVar, Optional, Protocol

from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.serving.prompts.engine import EngineTokenizer, TokenizeCall
from omnia_infer.inference.serving.prompts.local import TokenizeJob, TokenizeResult

if TYPE_CHECKING:
    from omnia_infer.inference.engines.kv.source import EngineKvEvents
    from omnia_infer.inference.serving.prompts.engine import Engine
    from omnia_infer.inference.serving.prompts.files import TokenizerFiles
    from omnia_infer.inference.serving.prompts.pool import TokenizerPool
    from omnia_infer.inference.serving.routing.request import RouteRequest

_LOG = logging.getLogger(__name__)
#: A lane's statuses that leave the route approximate, and the outcome each is counted as.
_APPROXIMATE = {"busy": "local_busy", "timeout": "local_timeout", "broken": "local_error"}


class KeyerMeter(Protocol):
    """What keying records; ``RefMeter`` satisfies it."""

    def tokenized(self, outcome: str, seconds: float) -> None: ...

    def tokens(self, cached: int, encoded: int) -> None: ...


class PromptKeyer:
    """One model's prompt keys: local, then the engine, then none; with its shadow check."""

    shadow_first: ClassVar[int] = 32
    shadow_every: ClassVar[int] = 1024
    #: A shadow call's bound (off the request's path).
    shadow_timeout_seconds: ClassVar[float] = 5.0

    def __init__(self, model_id: str, files: Optional["TokenizerFiles"],
                 pool: Optional["TokenizerPool"], engine: EngineTokenizer, *,
                 local: bool = True, inline_chars: int = 4096) -> None:
        """``files`` and ``pool``: the model's tokenizer on this machine and the lanes (None:
        the engine only); ``local``: False turns local tokenising off (``[engines.vllm]
        local_tokenizer = false``)."""
        self.model_id = model_id
        self.files = files
        self._pool = pool
        self._engine = engine
        self._local = local and files is not None and pool is not None
        self.inline_chars = inline_chars
        self._sampled = 0
        self._tasks: set[asyncio.Task] = set()
        if self._local and pool is not None and files is not None:
            pool.warm(files)

    @classmethod
    def engine_only(cls, model_id: str) -> "PromptKeyer":
        """The engine's ``/tokenize`` alone: 0.18's keying."""
        return cls(model_id, None, None, EngineTokenizer(), local=False)

    @property
    def local(self) -> bool:
        """Whether prompts are tokenised in this process's lanes."""
        return self._local

    async def keyed(self, request: "RouteRequest", path: str, body: bytes, *,
                    engine: Optional["Engine"], source: Optional["EngineKvEvents"],
                    block_tokens: int, meter: KeyerMeter) -> "RouteRequest":
        """``request`` with its block keys at ``block_tokens``; as it was when none are known.
        ``engine`` and ``source``: the replica asked on the engine's path and for the shadow
        check (None: there is none on this machine)."""
        given = TokenizeCall.given_tokens(path, body)
        if given is not None:
            return self._with(request, BlockKeys.of(self.model_id, block_tokens, given),
                              block_tokens, len(given))
        if self._local:
            keyed = await self._locally(request, path, body, block_tokens, meter, engine,
                                        source)
            if keyed is not None:
                return keyed
        if engine is None or source is None:
            return request
        found = await self._engine.blocks(engine, source, path, body, self.model_id,
                                          block_tokens, meter)
        if found is None or not found[0]:
            return request
        return self._with(request, found[0], block_tokens, found[1])

    async def _locally(self, request: "RouteRequest", path: str, body: bytes,
                       block_tokens: int, meter: KeyerMeter, engine: Optional["Engine"],
                       source: Optional["EngineKvEvents"]) -> Optional["RouteRequest"]:
        """The lane's answer: the request keyed, or as it was (approximate, or nothing to
        tokenise); None when the engine is to be asked instead."""
        assert self._pool is not None and self.files is not None
        job = TokenizeJob(self.files, self.model_id, path, body, block_tokens,
                          self.inline_chars)
        lane = request.chunks[0] if request.chunks else 0
        began = time.perf_counter()
        result = await self._pool.submit(job, lane)
        seconds = time.perf_counter() - began
        if not self._local:  # a shadow check turned it off while this job waited: not trusted
            return None
        if result.status == "none":
            return request
        if result.status in _APPROXIMATE:
            meter.tokenized(_APPROXIMATE[result.status], seconds)
            return request
        if result.status in ("unsupported", "error"):
            meter.tokenized("local_unsupported", seconds)
            return None
        meter.tokenized(f"local_{result.status}", seconds)
        meter.tokens(result.cached_tokens, result.encoded_tokens)
        if result.status == "partial":
            self._pool.populate(dataclasses.replace(job, populate=True), lane)
            if not result.keys:
                return request
        elif engine is not None and source is not None and source.tokenize_path \
                and self._sample():
            asked = TokenizeCall.body(path, body, self.model_id)
            if asked is not None:
                self._shadow(engine, source.tokenize_path, asked, result, block_tokens, meter)
        return self._with(request, BlockKeys.unpack(result.keys), block_tokens,
                          result.prompt_tokens)

    @staticmethod
    def _with(request: "RouteRequest", keys: tuple[int, ...], block_tokens: int,
              prompt_tokens: int) -> "RouteRequest":
        if not keys:
            return request
        return dataclasses.replace(request, blocks=keys, block_tokens=block_tokens,
                                   prompt_tokens=prompt_tokens)

    # --- the shadow check -----------------------------------------------------------------------
    def _sample(self) -> bool:
        """Whether this ``ok`` result is checked: the first :attr:`shadow_first`, then one in
        :attr:`shadow_every`; one check at a time (a result met while one runs is not counted,
        so a burst never sends the engine a burst of calls)."""
        if self._tasks:
            return False
        self._sampled += 1
        return self._sampled <= self.shadow_first or \
            (self._sampled - self.shadow_first) % self.shadow_every == 0

    def _shadow(self, engine: "Engine", tokenize_path: str, asked: bytes,
                result: TokenizeResult, block_tokens: int, meter: KeyerMeter) -> None:
        task = asyncio.ensure_future(self._compare(engine, tokenize_path, asked, result,
                                                   block_tokens, meter))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _compare(self, engine: "Engine", tokenize_path: str, asked: bytes,
                       result: TokenizeResult, block_tokens: int, meter: KeyerMeter) -> None:
        tokens = await self._engine.tokens(engine, tokenize_path, asked,
                                           timeout=self.shadow_timeout_seconds)
        if tokens is None or not self._local:
            return
        if TokenizeResult.digest_of(tokens) == result.digest:
            return
        self._local = False
        meter.tokenized("local_mismatch", 0.0)
        theirs, ours = BlockKeys.of(self.model_id, block_tokens, tokens), \
            BlockKeys.unpack(result.keys)
        pairs = zip(theirs, ours, strict=False)
        block = next((i for i, (a, b) in enumerate(pairs) if a != b), min(len(theirs), len(ours)))
        _LOG.warning("[%s] the local tokenizer differs from the engine's (%d tokens against "
                     "%d, from block %d): prompts are tokenised by the engine from now on",
                     self.model_id, result.prompt_tokens, len(tokens), block)

    def close(self) -> None:
        """Cancel the shadow checks still waiting."""
        for task in list(self._tasks):
            task.cancel()
