"""``ChatTemplate``: a model's own chat template, rendered as vLLM 0.16 renders a ``/tokenize``
body through transformers 4.57 (D32), so the routing process reads the same text the engine
would tokenise. Runs in a tokenizer lane (a process of its own); ``jinja2`` is imported there
only, never on the gateway's loop.

What it reproduces: the template's choice (``chat_template.jinja``, else
``tokenizer_config.json``'s ``chat_template``; a list of named templates gives ``default``, or
``tool_use`` for a request with tools); a sandboxed environment with ``trim_blocks`` and
``lstrip_blocks``, ``loopcontrols``, a no-op ``{% generation %}``, transformers' ``tojson``,
``raise_exception`` and ``strftime_now``; the special tokens as variables, the request's
``chat_template_kwargs`` over them (a value of None or ``"auto"`` left out, as vLLM merges
them); vLLM's content-format detection (a template that loops over a message's ``content`` gets
it as a list of text parts, any other as a string); the tools as vLLM dumps them; and
``continue_final_message``'s cut. What it does not (``Unsupported``): a request's own
``chat_template``, content that is not a string, a message field vLLM rewrites beyond tool
calls, keyword arguments transformers consumes itself. Its result is verified against the
engine's own ``/tokenize`` at run time (``PromptKeyer``'s shadow check), never trusted alone.

Holds: ``Unsupported`` and ``ChatTemplate``.
"""

from __future__ import annotations

import copy
import datetime
import json
from collections import deque
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Iterator, Mapping, Optional

if TYPE_CHECKING:
    from omnia_infer.inference.serving.prompts.files import TokenizerFiles

#: The special-token attributes transformers passes to a template.
_SPECIAL_KEYS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token",
                 "mask_token", "additional_special_tokens")
#: Keyword arguments that change more than a template variable (transformers' own parameters,
#: or what vLLM refuses): such a request is rendered by the engine.
_RESERVED_KWARGS = frozenset({
    "tools", "documents", "tokenize", "chat_template", "conversation", "messages",
    "add_generation_prompt", "continue_final_message", "return_dict", "padding",
    "truncation", "max_length", "return_tensors", "tokenizer_kwargs",
    "return_assistant_tokens_mask", "strftime_now", "raise_exception"})
#: A message's fields this renderer reproduces; any other is the engine's.
_MESSAGE_KEYS = frozenset({"role", "content", "name", "tool_calls", "tool_call_id"})
#: transformers' marker for ``continue_final_message``.
_CONTINUE_TAG = "CONTINUE_FINAL_MESSAGE_TAG "


class Unsupported(ValueError):
    """A request the engine must render: what this renderer cannot reproduce exactly."""


class ChatTemplate:
    """A model's own template, rendered as vLLM 0.16 / transformers 4.57.6 render it."""

    #: Compiled templates by source, shared by every instance in a lane.
    _COMPILED: ClassVar[dict[str, Any]] = {}

    def __init__(self, source: str, special: Mapping[str, Any], *,
                 clock: Callable[[], datetime.datetime] = datetime.datetime.now) -> None:
        """``special``: the special tokens transformers passes as variables (``bos_token``
        …, ``additional_special_tokens`` a list); ``clock``: what ``strftime_now`` reads."""
        self.source = source
        self.special = dict(special)
        self._clock = clock
        self._format: Optional[str] = None

    @classmethod
    def of(cls, files: "TokenizerFiles", *, tools: bool = False) -> Optional["ChatTemplate"]:
        """``files``' template for a request with (``tools``) or without tools; None when the
        files name none (the engine would refuse, or fall back to a template of its own)."""
        config = cls._config(files.config)
        source: Any = None
        if files.template:
            with open(files.template, encoding="utf-8") as handle:
                source = handle.read()
        else:
            source = config.get("chat_template")
        if isinstance(source, list):
            named = {t.get("name"): t.get("template") for t in source if isinstance(t, dict)}
            source = (named.get("tool_use") if tools and "tool_use" in named
                      else named.get("default"))
        if not isinstance(source, str) or not source:
            return None
        return cls(source, cls._special(config))

    @staticmethod
    def _config(path: str) -> dict:
        if not path:
            return {}
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _special(config: Mapping[str, Any]) -> dict[str, Any]:
        """The special tokens as transformers' ``special_tokens_map`` says them: each set one's
        text (an ``AddedToken``'s ``content``)."""
        special: dict[str, Any] = {}
        for key in _SPECIAL_KEYS:
            value = config.get(key)
            if isinstance(value, dict):
                value = value.get("content")
            if key == "additional_special_tokens":
                if isinstance(value, list) and value:
                    special[key] = [v.get("content") if isinstance(v, dict) else v
                                    for v in value]
            elif isinstance(value, str):
                special[key] = value
        return special

    # --- the template ---------------------------------------------------------------------------
    def _compiled(self) -> Any:
        compiled = self._COMPILED.get(self.source)
        if compiled is None:
            compiled = self._environment().from_string(self.source)
            self._COMPILED[self.source] = compiled
        return compiled

    @staticmethod
    def _environment() -> Any:
        """transformers' environment, with ``strftime_now`` left to each render's clock."""
        import jinja2
        import jinja2.ext
        import jinja2.sandbox

        class Generation(jinja2.ext.Extension):
            """``{% generation %}…{% endgeneration %}``: rendered as its body."""

            tags = {"generation"}

            def parse(self, parser: Any) -> Any:
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
                return jinja2.nodes.CallBlock(self.call_method("_body"), [], [], body) \
                    .set_lineno(lineno)

            def _body(self, caller: Callable[[], str]) -> str:
                return caller()

        def raise_exception(message: Any) -> None:
            raise jinja2.exceptions.TemplateError(message)

        def tojson(x: Any, ensure_ascii: bool = False, indent: Any = None,
                   separators: Any = None, sort_keys: bool = False) -> str:
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                              separators=separators, sort_keys=sort_keys)

        environment = jinja2.sandbox.ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True,
            extensions=[Generation, jinja2.ext.loopcontrols])
        environment.filters["tojson"] = tojson
        environment.globals["raise_exception"] = raise_exception
        return environment

    @property
    def content_format(self) -> str:
        """``"openai"`` when the template loops over a message's ``content`` (vLLM's
        detection), else ``"string"``."""
        if self._format is None:
            self._format = _ContentFormat.detect(self._environment(), self.source)
        return self._format

    # --- rendering ------------------------------------------------------------------------------
    def render(self, tokenize: Mapping[str, Any]) -> str:
        """The text vLLM tokenises for a chat ``/tokenize`` body.

        Raises:
            Unsupported: the engine must render it.
            jinja2.TemplateError: the template refused it (``raise_exception``), as the
                engine's would.
        """
        if tokenize.get("chat_template") is not None:
            raise Unsupported("the request names its own chat_template")
        generation = tokenize.get("add_generation_prompt", True)
        cont = tokenize.get("continue_final_message", False)
        if not isinstance(generation, bool) or not isinstance(cont, bool):
            raise Unsupported("add_generation_prompt or continue_final_message is no bool")
        if generation and cont:
            raise Unsupported("continue_final_message with add_generation_prompt")
        kwargs = self._kwargs(tokenize.get("chat_template_kwargs"))
        tools = self._tools(tokenize.get("tools"))
        conversation = self._conversation(tokenize.get("messages"))
        final = ""
        if cont:
            final, conversation = self._tagged(conversation)
        import jinja2

        variables = {**self.special, **kwargs}
        rendered = self._compiled().render(
            messages=conversation, tools=tools, documents=None,
            add_generation_prompt=generation,
            strftime_now=lambda fmt: self._clock().strftime(fmt), **variables)
        if cont:
            rendered = self._cut(rendered, final, jinja2)
        return rendered

    @staticmethod
    def _kwargs(raw: Any) -> dict[str, Any]:
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            raise Unsupported("chat_template_kwargs is no object")
        if _RESERVED_KWARGS & raw.keys():
            raise Unsupported("chat_template_kwargs names a reserved argument")
        return {k: v for k, v in raw.items() if not _ContentFormat.unset(v)}

    @staticmethod
    def _tools(raw: Any) -> Optional[list[dict]]:
        """The tools as vLLM dumps ``ChatCompletionToolsParam``: ``type``, then ``function``
        (``name``, ``description``, ``parameters``, then any other field), then any other."""
        if raw is None:
            return None
        if not isinstance(raw, list):
            raise Unsupported("tools is no list")
        dumped = []
        for tool in raw:
            if not isinstance(tool, dict) or tool.get("type", "function") != "function":
                raise Unsupported("a tool that is not a function")
            function = tool.get("function")
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                raise Unsupported("a tool without a function name")
            description, parameters = function.get("description"), function.get("parameters")
            if not (description is None or isinstance(description, str)) or not (
                    parameters is None or isinstance(parameters, dict)):
                raise Unsupported("a tool function's description or parameters")
            body = {"name": function["name"], "description": description,
                    "parameters": copy.deepcopy(parameters)}
            body.update({k: copy.deepcopy(v) for k, v in function.items() if k not in body})
            out = {"type": "function", "function": body}
            out.update({k: copy.deepcopy(v) for k, v in tool.items() if k not in out})
            dumped.append(out)
        return dumped

    def _conversation(self, raw: Any) -> list[dict]:
        """vLLM's conversation: each message's content as a string, or (``openai``) as text
        parts; its name, a tool's call id, an assistant's tool calls (arguments parsed)."""
        if not isinstance(raw, list) or not raw:
            raise Unsupported("no messages")
        wrap = self.content_format == "openai"
        conversation = []
        for message in raw:
            if not isinstance(message, dict) or not isinstance(message.get("role"), str) \
                    or not message.keys() <= _MESSAGE_KEYS:
                raise Unsupported("a message field the engine rewrites")
            content = message.get("content")
            role = message["role"]
            if content is not None and not isinstance(content, str):
                raise Unsupported("content that is not a string")
            if content is None and role != "assistant":
                raise Unsupported("no content outside an assistant message (vLLM refuses it)")
            texts = [] if content is None else [content]
            out: dict[str, Any] = {"role": role, "content": (
                [{"type": "text", "text": t} for t in texts] if wrap else "\n".join(texts))}
            if role == "assistant" and message.get("tool_calls") is not None:
                calls = self._calls(message["tool_calls"])
                if calls:
                    out["tool_calls"] = calls
            elif message.get("tool_calls") is not None:
                raise Unsupported("tool calls outside an assistant message")
            if role == "tool" and "tool_call_id" in message:
                out["tool_call_id"] = message["tool_call_id"]
            if isinstance(message.get("name"), str):
                out["name"] = message["name"]
            conversation.append(out)
        return conversation

    @staticmethod
    def _calls(raw: Any) -> list[dict]:
        if not isinstance(raw, list):
            raise Unsupported("tool_calls is no list")
        calls = []
        for call in raw:
            if not isinstance(call, dict) or not call.keys() <= {"id", "type", "function"}:
                raise Unsupported("a tool call field the engine rewrites")
            function = call.get("function")
            if not isinstance(function, dict) or not function.keys() <= {"name", "arguments"}:
                raise Unsupported("a tool call's function")
            arguments = function.get("arguments")
            if arguments and not isinstance(arguments, (dict, list)):
                try:
                    arguments = json.loads(arguments)
                except (TypeError, ValueError):
                    raise Unsupported("tool call arguments that are not JSON") from None
            elif not arguments:
                arguments = {}
            calls.append({**copy.deepcopy(call),
                          "function": {**function, "arguments": arguments}})
        return calls

    @staticmethod
    def _tagged(conversation: list[dict]) -> tuple[str, list[dict]]:
        """transformers' ``continue_final_message``: the tag after the final text."""
        chat = copy.deepcopy(conversation)
        content = chat[-1]["content"]
        if isinstance(content, list):
            for part in reversed(content):
                if "text" in part:
                    final = part["text"]
                    part["text"] = part["text"] + _CONTINUE_TAG
                    return final, chat
            raise Unsupported("continue_final_message with no text to continue")
        chat[-1]["content"] = content + _CONTINUE_TAG
        return content, chat

    @staticmethod
    def _cut(rendered: str, final: str, jinja2: Any) -> str:
        if final.strip() not in rendered or _CONTINUE_TAG.strip() not in rendered:
            raise jinja2.exceptions.TemplateError(
                "continue_final_message is set but the final message does not appear in the "
                "chat after applying the chat template")
        at = rendered.rindex(_CONTINUE_TAG.strip())
        if rendered[at:at + len(_CONTINUE_TAG)] == _CONTINUE_TAG:
            return rendered[:at]
        return rendered[:at].rstrip()


class _ContentFormat:
    """vLLM 0.16's detection of a template's content format, over the template's syntax tree."""

    @staticmethod
    def unset(value: Any) -> bool:
        """vLLM's ``merge_kwargs``: a value of None or ``"auto"`` is not set."""
        return value is None or (isinstance(value, str) and value == "auto")

    @classmethod
    def detect(cls, environment: Any, source: str) -> str:
        try:
            tree = environment.parse(source)
        except Exception:  # noqa: BLE001 - vLLM's default when it cannot parse
            return "string"
        try:
            next(cls._content_loops(tree))
        except StopIteration:
            return "string"
        except Exception:  # noqa: BLE001 - vLLM's default when it cannot walk the tree
            return "string"
        return "openai"

    @staticmethod
    def _var(node: Any, name: str) -> bool:
        import jinja2.nodes

        return isinstance(node, jinja2.nodes.Name) and node.ctx == "load" and node.name == name

    @classmethod
    def _attr(cls, node: Any, name: str, key: str) -> bool:
        import jinja2.nodes

        if isinstance(node, jinja2.nodes.Getitem):
            return (cls._var(node.node, name) and isinstance(node.arg, jinja2.nodes.Const)
                    and node.arg.value == key)
        if isinstance(node, jinja2.nodes.Getattr):
            return cls._var(node.node, name) and node.attr == key
        return False

    @classmethod
    def _access(cls, node: Any, name: str, key: Optional[str] = None) -> bool:
        import jinja2.nodes

        if isinstance(node, jinja2.nodes.Filter):
            return node.node is not None and cls._access(node.node, name, key)
        if isinstance(node, jinja2.nodes.Test):
            return cls._access(node.node, name, key)
        if isinstance(node, jinja2.nodes.Getitem) and isinstance(node.arg, jinja2.nodes.Slice):
            return cls._access(node.node, name, key)
        return cls._attr(node, name, key) if key else cls._var(node, name)

    @classmethod
    def _assigned(cls, root: Any, name: str) -> Iterator[str]:
        import jinja2.nodes

        yield name
        related = deque([name])
        while related:
            current = related.popleft()
            for assign in root.find_all(jinja2.nodes.Assign):
                if cls._access(assign.node, current):
                    yield assign.target.name
                    if assign.target.name != current:
                        related.append(assign.target.name)

    @classmethod
    def _loops(cls, root: Any, names: list[str], key: Optional[str]) -> Iterator[str]:
        import jinja2.nodes

        for loop in root.find_all(jinja2.nodes.For):
            if any(cls._access(loop.iter, name, key) for name in names):
                yield loop.target.name

    @classmethod
    def _content_loops(cls, root: Any) -> Iterator[str]:
        messages = list(cls._assigned(root, "messages"))
        message_names = list(cls._loops(root, messages, None))
        return cls._loops(root, message_names, "content")
