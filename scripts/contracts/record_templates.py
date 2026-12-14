#!/usr/bin/env python3
"""Record the chat-template vectors (``contracts/conformance/kv/v1/templates/``) with vLLM's own
code: run it with the interpreter of a vLLM 0.16 environment (CPU only: no model is loaded).

    python -m scripts.contracts.record_templates OUT_DIR NAME=TOKENIZER_DIR [NAME=TOKENIZER_DIR ...]

Each ``TOKENIZER_DIR`` holds a public model's tokenizer files (``tokenizer.json``,
``tokenizer_config.json`` and, when the model has one, ``chat_template.jinja``). For each, every
generic case below is rendered exactly as vLLM renders a ``/tokenize`` body: the request read as
``TokenizeChatRequest``, its tools dumped, its parameters merged, the content format detected,
the messages parsed and the template applied through transformers; a case vLLM refuses records
``"error": true``. The vectors hold the template text and the special tokens inline, so they
replay with no tokenizer files (``tests/contracts/test_kv_templates.py``). A release-time tool,
never run by the gateway.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

TOOL = {"type": "function", "function": {
    "name": "lookup_card", "description": "Find a flash card by its front text.",
    "parameters": {"type": "object", "properties": {"front": {"type": "string"}},
                   "required": ["front"]}}}
SYSTEM = {"role": "system", "content": "You are a helpful assistant for a flash-card app."}


def _cases() -> list[tuple[str, dict]]:
    user = {"role": "user", "content": "What does the word \"tide\" mean? Answer briefly."}
    answer = {"role": "assistant", "content": "The rise and fall of the sea."}
    follow = {"role": "user", "content": "And \"lantern\"? Café, naïve, 日本語."}
    return [
        ("one_user_turn", {"messages": [user]}),
        ("system_and_user", {"messages": [SYSTEM, user]}),
        ("four_turns", {"messages": [SYSTEM, user, answer, follow]}),
        ("no_generation_prompt", {"messages": [SYSTEM, user, answer],
                                  "add_generation_prompt": False}),
        ("continue_final_message", {"messages": [user, {"role": "assistant",
                                                        "content": "The rise and"}],
                                    "add_generation_prompt": False,
                                    "continue_final_message": True}),
        ("tools", {"messages": [SYSTEM, user], "tools": [TOOL]}),
        ("tool_call_and_result", {"messages": [
            user, {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {
                    "name": "lookup_card", "arguments": "{\"front\": \"tide\"}"}}]},
            {"role": "tool", "content": "{\"back\": \"rise and fall\"}",
             "tool_call_id": "call_1"}], "tools": [TOOL]}),
        ("kwargs", {"messages": [user], "chat_template_kwargs": {
            "enable_thinking": False, "date_string": "02 Jan 2026", "unused": 1}}),
        ("kwargs_unset", {"messages": [user], "chat_template_kwargs": {
            "enable_thinking": None, "reasoning_effort": "auto"}}),
        ("empty_content", {"messages": [{"role": "user", "content": None}]}),
        ("named_user", {"messages": [{"role": "user", "content": "Hello.", "name": "learner"}]}),
        ("assistant_first", {"messages": [answer, user]}),
        ("two_users", {"messages": [user, follow]}),
        ("system_only", {"messages": [SYSTEM]}),
    ]


def _render(tokenizer, body: dict) -> str:
    """``body`` rendered by vLLM 0.16's ``/tokenize`` path, without an engine."""
    from vllm.entrypoints.chat_utils import parse_chat_messages
    from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest
    from vllm.renderers.hf import resolve_chat_template_content_format, safe_apply_chat_template
    from vllm.renderers.params import merge_kwargs

    config = types.SimpleNamespace(trust_remote_code=False, multimodal_config=None,
                                   hf_config=types.SimpleNamespace(model_type="text"),
                                   is_multimodal_model=False, allowed_local_media_path="",
                                   allowed_media_domains=None)
    request = TokenizeChatRequest(**body)
    tools = None if request.tools is None else [t.model_dump() for t in request.tools]
    params = request.build_chat_params(None, "auto").with_defaults(
        merge_kwargs(None, {"tools": tools, "tokenize": False}))
    content_format = resolve_chat_template_content_format(
        params.chat_template, params.chat_template_kwargs.get("tools"), "auto", tokenizer,
        model_config=config)
    conversation, _data, _uuids = parse_chat_messages(request.messages, config, content_format)
    return safe_apply_chat_template(config, tokenizer, conversation,
                                    **params.get_apply_chat_template_kwargs())


def record(name: str, directory: Path, out: Path) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(directory))
    config = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    jinja = directory / "chat_template.jinja"
    template = jinja.read_text(encoding="utf-8") if jinja.is_file() \
        else config.get("chat_template")
    cases = []
    for case, body in _cases():
        asked = {"model": name, "add_generation_prompt": True, "add_special_tokens": False,
                 **body}
        try:
            rendered = {"rendered": _render(tokenizer, asked)}
        except Exception:  # noqa: BLE001 - vLLM refuses it: so must the local renderer
            rendered = {"error": True}
        cases.append({"name": case, "tokenize": asked, **rendered})
    from vllm.renderers.hf import _detect_content_format

    vector = {"comment": f"Recorded with vLLM 0.16.0 and transformers 4.57.6 from {name}'s own "
                         "tokenizer files: each case's /tokenize body rendered by vLLM's code.",
              "model": name, "template": template,
              "special": {k: v for k, v in tokenizer.special_tokens_map.items()},
              "content_format": _detect_content_format(
                  template if isinstance(template, str) else tokenizer.get_chat_template(),
                  default="string"),
              "cases": cases}
    # Keys in the order the request had them: a template dumps a tool's object as it is.
    (out / f"{name}.json").write_text(json.dumps(vector, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")


def main(argv: list[str]) -> int:
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    for pair in argv[1:]:
        name, _, directory = pair.partition("=")
        record(name, Path(directory), out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
