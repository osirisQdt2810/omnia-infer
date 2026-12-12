"""A prompt tokenised in the routing process's own lanes (D31): the request's ``/tokenize`` body
(``TokenizeCall.body``, what the engine would be asked) rendered with the model's template, its
cached leading segments taken from the lane's PrefixStore, the rest encoded with HF
``tokenizers`` (imported here only, in a lane), and the tokens keyed into blocks (D25).

A rest longer than ``inline_chars`` is not encoded on the request's path: the answer is
``partial``, the keys of the cached prefix's full blocks and an estimated token count, and the
caller queues a ``populate`` job that encodes and stores it for the requests that follow, as
llm-d's asynchronous tokenisation does.

Holds: ``TokenizeJob``, ``TokenizeResult``, ``LocalTokenizer`` and ``encode()`` (a lane's entry
point, keeping two ``LocalTokenizer``s).
"""

from __future__ import annotations

import array
import collections
import dataclasses
import hashlib
import json
import math
import sys
from typing import Any, ClassVar, Optional, Sequence

from omnia_infer.inference.engines.kv import BlockKeys
from omnia_infer.inference.serving.prompts.files import TokenizerFiles
from omnia_infer.inference.serving.prompts.render import ChatTemplate, Unsupported
from omnia_infer.inference.serving.prompts.segments import PrefixStore, SpecialSplit

#: Characters a token stands for when nothing better is known (a partial's estimate).
_CHARS_PER_TOKEN = 4.0


@dataclasses.dataclass(frozen=True)
class TokenizeJob:
    """One prompt to tokenise: whose files, the model its keys are seeded with, the request's
    route and its ``/tokenize`` body, and the block size."""

    files: TokenizerFiles
    model: str
    path: str
    body: bytes
    block_tokens: int
    #: The most characters past the cached prefix encoded on the request's path.
    inline_chars: int = 4096
    #: Encode and store it whole, whatever its length (a partial's follow-up).
    populate: bool = False


@dataclasses.dataclass(frozen=True)
class TokenizeResult:
    """What a lane answers. ``ok``: every token, keyed; ``partial``: the cached prefix's full
    blocks and an estimate of the tokens; ``unsupported``: the engine must render it;
    ``error``: it failed here (the engine is asked instead); and, from the pool, ``busy``,
    ``timeout`` or ``broken`` (the route stays approximate)."""

    status: str
    keys: tuple[int, ...] = ()
    prompt_tokens: int = 0
    cached_tokens: int = 0
    encoded_tokens: int = 0
    #: blake2b-64 of every token id as uint32 little-endian (hex); ``ok`` only.
    digest: str = ""
    #: A reason, never prompt text.
    detail: str = ""

    @staticmethod
    def digest_of(ids: Sequence[int]) -> str:
        packed = array.array("I", ids)
        if sys.byteorder == "big":
            packed.byteswap()
        return hashlib.blake2b(packed.tobytes(), digest_size=8).hexdigest()


class LocalTokenizer:
    """One file set in one lane: its tokenizer, its templates and its PrefixStore."""

    def __init__(self, files: TokenizerFiles) -> None:
        from tokenizers import Tokenizer

        self.files = files
        self._tokenizer = Tokenizer.from_file(files.tokenizer)
        with open(files.tokenizer, encoding="utf-8") as handle:
            added = json.load(handle).get("added_tokens") or []
        specials = [t.get("content", "") for t in added if isinstance(t, dict)
                    and t.get("special") and not t.get("normalized")
                    and not (t.get("lstrip") or t.get("rstrip") or t.get("single_word"))]
        self.store = PrefixStore(files.fingerprint, SpecialSplit(specials))
        self._templates: dict[bool, Optional[ChatTemplate]] = {}
        #: Whether encoding with the special tokens adds any (a BOS): then such a prompt is
        #: encoded whole, never spliced.
        self._adds = bool(self._tokenizer.encode("", add_special_tokens=True).ids)

    def template(self, tools: bool) -> Optional[ChatTemplate]:
        if tools not in self._templates:
            self._templates[tools] = ChatTemplate.of(self.files, tools=tools)
        return self._templates[tools]

    def text(self, body: dict) -> tuple[str, bool]:
        """The text the engine tokenises for ``body``, and whether with special tokens.

        Raises:
            Unsupported: the engine must render it.
        """
        special = body.get("add_special_tokens", "messages" not in body)
        if not isinstance(special, bool):
            raise Unsupported("add_special_tokens is no bool")
        if "messages" in body:
            template = self.template(body.get("tools") is not None)
            if template is None:
                raise Unsupported("the files name no chat template")
            return template.render(body), special
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise Unsupported("no prompt string")
        return prompt, special

    def result(self, job: TokenizeJob) -> TokenizeResult:
        """``job``'s tokens and keys.

        Raises:
            Unsupported: the engine must render it.
            Exception: the template or the tokenizer failed (an ``error``).
        """
        body = json.loads(job.body)
        if not isinstance(body, dict):
            raise Unsupported("the body is no object")
        text, special = self.text(body)
        if (special and self._adds) or not self.store.splicing:
            ids = self._tokenizer.encode(text, add_special_tokens=special).ids
            return self._ok(job, ids, 0, len(ids))
        cached, covered = self.store.lookup(text)
        rest = text[covered:]
        if len(rest) > job.inline_chars and not job.populate:
            estimate = len(cached) + math.ceil(
                len(rest) / (covered / len(cached) if cached else _CHARS_PER_TOKEN))
            keys = BlockKeys.of(job.model, job.block_tokens, cached)
            return TokenizeResult("partial", keys, estimate, len(cached), 0)
        encoding = self._tokenizer.encode(rest, add_special_tokens=False)
        fresh = encoding.ids
        self.store.store(text, covered, fresh, encoding.offsets)
        ids = list(cached) + list(fresh)
        if covered and self.store.needs_check():
            whole = self._tokenizer.encode(text, add_special_tokens=False).ids
            self.store.checked(whole == ids)
            if whole != ids:
                return self._ok(job, whole, 0, len(whole))
        return self._ok(job, ids, len(cached), len(fresh))

    @staticmethod
    def _ok(job: TokenizeJob, ids: Sequence[int], cached: int,
            encoded: int) -> TokenizeResult:
        return TokenizeResult("ok", BlockKeys.of(job.model, job.block_tokens, ids), len(ids),
                              cached, encoded, TokenizeResult.digest_of(ids))


class _Lane:
    """What one lane process keeps: its two latest ``LocalTokenizer``s, by fingerprint."""

    capacity: ClassVar[int] = 2
    held: ClassVar[collections.OrderedDict[str, LocalTokenizer]] = collections.OrderedDict()

    @classmethod
    def tokenizer(cls, files: TokenizerFiles) -> LocalTokenizer:
        found = cls.held.get(files.fingerprint)
        if found is None:
            found = LocalTokenizer(files)
            cls.held[files.fingerprint] = found
            while len(cls.held) > cls.capacity:
                cls.held.popitem(last=False)
        cls.held.move_to_end(files.fingerprint)
        return found


def encode(job: TokenizeJob) -> TokenizeResult:
    """A lane's entry point: ``job`` answered, never raising (a failure is ``error``, an
    unsupported request ``unsupported``, each with its reason)."""
    try:
        return _Lane.tokenizer(job.files).result(job)
    except Unsupported as exc:
        return TokenizeResult("unsupported", detail=str(exc))
    except Exception as exc:  # noqa: BLE001 - the engine is asked instead
        return TokenizeResult("error", detail=type(exc).__name__)


def warm(files: TokenizerFiles) -> Any:
    """Load ``files`` in a lane ahead of its first request."""
    _Lane.tokenizer(files)
    return None
