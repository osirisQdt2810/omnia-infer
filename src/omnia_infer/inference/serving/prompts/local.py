"""A prompt tokenised in the routing process's own lanes (D31): the request's ``/tokenize`` body
(``TokenizeCall.asked``, what the engine would be asked, read here from the request as it came, so
the routing process parses nothing) rendered with the model's template, its cached leading segments
taken from the lane's PrefixStore, the rest encoded with HF ``tokenizers`` (imported here only, in a
lane), and the tokens keyed into blocks (D25).

A rest longer than ``inline_chars`` that the store could cache (it holds a special token) is not
encoded on the request's path: the answer is ``partial``, the keys of the cached prefix's full
blocks and an estimated token count, and the caller queues a ``populate`` job that encodes and
stores it for the requests that follow, as llm-d's asynchronous tokenisation does.

Holds: ``TokenizeJob``, ``TokenizeResult``, ``LocalTokenizer``, ``encode()`` (a lane's entry
point, keeping two ``LocalTokenizer``s) and ``serve()`` (a lane process's loop: it dials the
routing process back on loopback and answers each job it is sent, in order).
"""

from __future__ import annotations

import array
import collections
import contextlib
import dataclasses
import hashlib
import json
import math
import sys
from typing import Any, ClassVar, Optional, Sequence

from omnia_infer.inference.engines.kv.keys import BlockKeys
from omnia_infer.inference.serving.prompts.engine import TokenizeCall
from omnia_infer.inference.serving.prompts.files import TokenizerFiles
from omnia_infer.inference.serving.prompts.render import ChatTemplate, Unsupported
from omnia_infer.inference.serving.prompts.segments import PrefixStore, SpecialSplit

#: transformers' tokenizer classes whose post-processor follows ``add_bos_token``.
_LLAMA = frozenset({"LlamaTokenizer", "LlamaTokenizerFast", "CodeLlamaTokenizer",
                    "CodeLlamaTokenizerFast"})
#: Characters a token stands for when nothing better is known (a partial's estimate).
_CHARS_PER_TOKEN = 4.0


@dataclasses.dataclass(frozen=True)
class TokenizeJob:
    """One prompt to tokenise: whose files, the model its keys are seeded with (and its
    ``/tokenize`` body names), the request's route and its body as it came, and the block
    size."""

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
    blocks and an estimate of the tokens; ``none``: there is nothing to tokenise (a non-text
    part, another route: the engine would be asked nothing either); ``unsupported``: the
    engine must render it;
    ``error``: it failed here (the engine is asked instead); and, from the pool, ``busy``,
    ``timeout`` or ``broken`` (the route stays approximate)."""

    status: str
    #: The block keys packed (``BlockKeys.packed``: 8 big-endian bytes each, D43), so the
    #: loopback answer carries bytes rather than a pickled tuple of ints.
    keys: bytes = b""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    encoded_tokens: int = 0
    #: blake2b-64 of every token id as uint32 little-endian (hex); ``ok`` only.
    digest: str = ""
    #: A reason, never prompt text.
    detail: str = ""

    @staticmethod
    def digest_of(ids: Sequence[int]) -> str:
        packed = array.array("I", ids)  # a copy: never the caller's swapped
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
        self._llama_special_tokens()
        self._templates: dict[bool, Optional[ChatTemplate]] = {}
        #: Whether encoding with the special tokens adds any (a BOS): then such a prompt is
        #: encoded whole, never spliced.
        self._adds = bool(self._tokenizer.encode("", add_special_tokens=True).ids)

    def _llama_special_tokens(self) -> None:
        """transformers' Llama tokenizers (``LlamaTokenizerFast``) rewrite the post-processor
        from ``add_bos_token`` (true unless said) and ``add_eos_token``: so is it here."""
        if not self.files.config:
            return
        with open(self.files.config, encoding="utf-8") as handle:
            config = json.load(handle)
        if not isinstance(config, dict) or config.get("tokenizer_class") not in _LLAMA:
            return
        from tokenizers import processors

        def text(key: str) -> Optional[str]:
            value = config.get(key)
            return value.get("content") if isinstance(value, dict) else value

        bos, eos = text("bos_token"), text("eos_token")
        add_bos, add_eos = config.get("add_bos_token", True), config.get("add_eos_token", False)
        if (add_bos and bos is None) or (add_eos and eos is None):
            return
        single = f"{bos + ':0 ' if add_bos else ''}$A:0{' ' + eos + ':0' if add_eos else ''}"
        pair = (f"{single}{' ' + bos + ':1' if add_bos else ''} $B:1"
                f"{' ' + eos + ':1' if add_eos else ''}")
        tokens = [(t, self._tokenizer.token_to_id(t)) for t, on in ((bos, add_bos),
                                                                    (eos, add_eos)) if on]
        self._tokenizer.post_processor = processors.TemplateProcessing(
            single=single, pair=pair, special_tokens=tokens)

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

    def ids(self, body: dict) -> list[int]:
        """``body``'s tokens, encoded whole (as the engine itself would: no store).

        Raises:
            Unsupported: the engine must render it.
        """
        text, special = self.text(body)
        return self._tokenizer.encode(text, add_special_tokens=special).ids

    def result(self, job: TokenizeJob) -> TokenizeResult:
        """``job``'s tokens and keys.

        Raises:
            Unsupported: the engine must render it.
            Exception: the template or the tokenizer failed (an ``error``).
        """
        body = TokenizeCall.asked(job.path, job.body, job.model)
        if body is None:
            return TokenizeResult("none")
        text, special = self.text(body)
        if (special and self._adds) or not self.store.splicing:
            ids = self._tokenizer.encode(text, add_special_tokens=special).ids
            return self._ok(job, ids, 0, len(ids))
        cached, covered = self.store.lookup(text)
        rest = text[covered:]
        if len(rest) > job.inline_chars and not job.populate \
                and any(b > covered for b in self.store.split.boundaries(text)):
            estimate = len(cached) + math.ceil(
                len(rest) / (covered / len(cached) if cached else _CHARS_PER_TOKEN))
            keys = BlockKeys.packed(job.model, job.block_tokens, cached)  # an array('I')
            return TokenizeResult("partial", keys, estimate, len(cached), 0)
        encoding = self._tokenizer.encode(rest, add_special_tokens=False)
        fresh = encoding.ids
        self.store.store(text, covered, fresh, encoding.offsets)
        reused = len(cached)
        ids = cached  # the lookup's own array: the fresh tokens joined to it
        ids.extend(fresh)
        if covered and self.store.needs_check():
            whole = array.array("I", self._tokenizer.encode(text, add_special_tokens=False).ids)
            self.store.checked(whole == ids)
            if whole != ids:
                return self._ok(job, whole, 0, len(whole))
        return self._ok(job, ids, reused, len(fresh))

    @staticmethod
    def _ok(job: TokenizeJob, ids: Sequence[int], cached: int,
            encoded: int) -> TokenizeResult:
        packed = ids if isinstance(ids, array.array) else array.array("I", ids)
        return TokenizeResult("ok", BlockKeys.packed(job.model, job.block_tokens, packed),
                              len(packed), cached, encoded, TokenizeResult.digest_of(packed))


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
    """Load ``files`` in a lane ahead of its first request; one answer either way (files that
    do not load are an ``error``, and the lane serves on: a request for them later is answered
    ``error`` and goes to the engine)."""
    try:
        _Lane.tokenizer(files)
    except Exception as exc:  # noqa: BLE001 - a bad tokenizer never ends a shared lane
        return TokenizeResult("error", detail=type(exc).__name__)
    return None


def serve(port: int, secret: str, entry: str = "") -> None:
    """A lane process: dial ``127.0.0.1:port``, say ``secret``, then answer each job sent (a
    4-byte big-endian length, then a pickle) with ``entry(job)`` (``module:name``; ``encode``
    unless said), a ``TokenizerFiles`` with ``warm``, until the routing process hangs up."""
    import importlib
    import pickle
    import signal
    import socket
    import struct

    # A terminal's Ctrl-C reaches the whole process group: the routing process stops its lanes
    # itself (it hangs up, and a lane ends at the end of its stream).
    with contextlib.suppress(ValueError):  # not the main thread: a test's stand-in
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    handler: Any = encode
    if entry:
        module, _, name = entry.partition(":")
        handler = getattr(importlib.import_module(module), name)
    sock = socket.create_connection(("127.0.0.1", port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.sendall(secret.encode("ascii") + b"\n")
    incoming = sock.makefile("rb")
    while True:
        head = incoming.read(4)
        if len(head) < 4:
            return
        job = pickle.loads(incoming.read(struct.unpack(">I", head)[0]))
        answer = warm(job) if isinstance(job, TokenizerFiles) else handler(job)
        data = pickle.dumps(answer, protocol=pickle.HIGHEST_PROTOCOL)
        sock.sendall(struct.pack(">I", len(data)) + data)

