"""``ChatTemplate``: vLLM 0.16's rendering of a ``/tokenize`` body: the template's choice, the
content-format detection, tools as vLLM dumps them, ``chat_template_kwargs``,
``continue_final_message``, ``raise_exception``, ``strftime_now`` on the injected clock, and
each case left to the engine. The recorded vectors (``kv/v1/templates/``) are replayed by
``tests/contracts/test_kv_templates.py``."""

from __future__ import annotations

import datetime
import json

import pytest

from omnia_infer.inference.serving.prompts.files import TokenizerFiles
from omnia_infer.inference.serving.prompts.render import ChatTemplate, Unsupported

jinja2 = pytest.importorskip("jinja2")

LOOPS = ("{% for m in messages %}{% for part in m['content'] %}{{ part.text }}{% endfor %}"
         "{% endfor %}")
PLAIN = "{% for m in messages %}<{{ m.role }}>{{ m.content }}</>{% endfor %}"


def _chat(*messages, **fields):
    return {"messages": [{"role": r, "content": c} for r, c in messages], **fields}


def test_a_plain_template_reads_strings():
    template = ChatTemplate(PLAIN, {})
    assert template.content_format == "string"
    assert template.render(_chat(("user", "hi"), ("assistant", None))) == \
        "<user>hi</><assistant></>"


def test_a_template_that_loops_over_content_reads_parts():
    template = ChatTemplate(LOOPS, {})
    assert template.content_format == "openai"
    assert template.render(_chat(("user", "a"), ("user", "b"))) == "ab"


@pytest.mark.parametrize("source", [
    "{% set ms = messages %}{% for m in ms %}{% for c in m.content %}{{ c.text }}{% endfor %}"
    "{% endfor %}",
    "{% for m in messages[1:] %}{% for c in m['content'] | list %}{% endfor %}{% endfor %}",
])
def test_the_detection_follows_assignments_slices_and_filters(source):
    assert ChatTemplate(source, {}).content_format == "openai"


def test_a_template_that_cannot_parse_reads_strings():
    assert ChatTemplate("{% for %}", {}).content_format == "string"


def test_special_tokens_are_variables_and_kwargs_lay_over_them():
    template = ChatTemplate("{{ bos_token }}|{{ flag }}|{{ messages[0].content }}",
                            {"bos_token": "<s>"})
    assert template.render(_chat(("user", "x"))) == "<s>||x"
    assert template.render(_chat(("user", "x"), chat_template_kwargs={
        "flag": True, "bos_token": "B"})) == "B|True|x"


def test_a_kwarg_of_none_or_auto_is_left_unset():
    template = ChatTemplate("{{ x is defined }}", {})
    for value in (None, "auto"):
        assert template.render(_chat(("user", ""), chat_template_kwargs={"x": value})) == "False"
    assert template.render(_chat(("user", ""), chat_template_kwargs={"x": 0})) == "True"


def test_the_generation_prompt_is_on_unless_said():
    template = ChatTemplate("{{ add_generation_prompt }}", {})
    assert template.render(_chat(("user", ""))) == "True"
    assert template.render(_chat(("user", ""), add_generation_prompt=False)) == "False"


def test_continue_final_message_cuts_after_the_final_content():
    template = ChatTemplate(PLAIN, {})
    body = _chat(("user", "q"), ("assistant", "partial answer"), add_generation_prompt=False,
                 continue_final_message=True)
    assert template.render(body) == "<user>q</><assistant>partial answer"
    parts = ChatTemplate(LOOPS, {})
    assert parts.render(body) == "qpartial answer"


def test_continue_final_message_with_a_template_that_drops_it_is_the_templates_error():
    template = ChatTemplate("{% for m in messages %}{{ m.role }}{% endfor %}", {})
    with pytest.raises(jinja2.TemplateError):
        template.render(_chat(("assistant", "gone"), add_generation_prompt=False,
                              continue_final_message=True))


def test_raise_exception_is_the_templates_error():
    template = ChatTemplate("{{ raise_exception('no system role') }}", {})
    with pytest.raises(jinja2.TemplateError, match="no system role"):
        template.render(_chat(("system", "x")))


def test_strftime_now_reads_the_injected_clock():
    clock = lambda: datetime.datetime(2026, 1, 2, 3, 4)  # noqa: E731
    template = ChatTemplate("{{ strftime_now('%d %b %Y') }}", {}, clock=clock)
    assert template.render(_chat(("user", ""))) == "02 Jan 2026"


def test_tojson_keeps_unicode_and_takes_options():
    template = ChatTemplate("{{ tools | tojson }}|{{ messages[0].content | tojson(indent=1) }}",
                            {})
    tools = [{"type": "function", "function": {"name": "café", "extra": 1}, "x": 2}]
    out = template.render(_chat(("user", "é"), tools=tools))
    assert out == json.dumps([{"type": "function", "function": {
        "name": "café", "description": None, "parameters": None, "extra": 1}, "x": 2}],
        ensure_ascii=False) + '|"é"'


def test_generation_blocks_render_their_body():
    template = ChatTemplate("{% generation %}body{% endgeneration %}", {})
    assert template.render(_chat(("user", ""))) == "body"


def test_tool_calls_are_parsed_as_vllm_does():
    template = ChatTemplate("{% for m in messages %}{{ m.tool_calls is defined }}"
                            "{% if m.tool_calls %}{{ m.tool_calls | tojson }}{% endif %}"
                            "{% endfor %}", {})
    body = {"messages": [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}},
        {"id": "2", "type": "function", "function": {"name": "g", "arguments": ""}}]},
        {"role": "assistant", "content": "x", "tool_calls": []}]}
    assert template.render(body) == "True" + json.dumps([
        {"id": "1", "type": "function", "function": {"name": "f", "arguments": {"a": 1}}},
        {"id": "2", "type": "function", "function": {"name": "g", "arguments": {}}}],
        ensure_ascii=False) + "False"


@pytest.mark.parametrize("body", [
    _chat(("user", "x"), chat_template="{{ 1 }}"),
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]},
    {"messages": [{"role": "user", "content": "x", "reasoning": "r"}]},
    {"messages": [{"role": "user", "content": "x", "tool_calls": []}]},
    {"messages": [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "1", "function": {"name": "f", "arguments": "not json"}}]}]},
    {"messages": []}, {"messages": "x"}, {"messages": [{"content": "x"}]},
    _chat(("user", "x"), chat_template_kwargs={"tokenize": True}),
    _chat(("user", "x"), chat_template_kwargs={"documents": []}),
    _chat(("user", "x"), chat_template_kwargs=[]),
    _chat(("user", "x"), add_generation_prompt=True, continue_final_message=True),
    _chat(("user", "x"), add_generation_prompt="yes"),
    _chat(("user", "x"), tools={"a": 1}),
    _chat(("user", "x"), tools=[{"type": "code"}]),
    _chat(("user", "x"), tools=[{"function": {"description": "no name"}}]),
    _chat(("user", "x"), tools=[{"function": {"name": "f", "parameters": "x"}}]),
])
def test_what_it_cannot_reproduce_is_the_engines(body):
    with pytest.raises(Unsupported):
        ChatTemplate(PLAIN, {}).render(body)


def _files(tmp_path, config: dict, template: str = "") -> TokenizerFiles:
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    if template:
        (tmp_path / "chat_template.jinja").write_text(template, encoding="utf-8")
    return TokenizerFiles.of(tmp_path)


def test_the_template_file_wins_over_the_config(tmp_path):
    files = _files(tmp_path, {"chat_template": "config"}, template="file")
    assert ChatTemplate.of(files).source == "file"


def test_named_templates_give_default_or_tool_use(tmp_path):
    files = _files(tmp_path, {"chat_template": [{"name": "default", "template": "d"},
                                                {"name": "tool_use", "template": "t"}]})
    assert ChatTemplate.of(files).source == "d"
    assert ChatTemplate.of(files, tools=True).source == "t"
    only = _files(tmp_path, {"chat_template": [{"name": "default", "template": "d"}]})
    assert ChatTemplate.of(only, tools=True).source == "d"


def test_no_template_is_none(tmp_path):
    assert ChatTemplate.of(_files(tmp_path, {})) is None
    assert ChatTemplate.of(_files(tmp_path, {"chat_template": [{"name": "x",
                                                                "template": "t"}]})) is None


def test_the_special_tokens_are_read_as_transformers_says_them(tmp_path):
    files = _files(tmp_path, {"chat_template": "t", "bos_token": {"content": "<s>"},
                              "eos_token": "</s>", "pad_token": None,
                              "additional_special_tokens": ["<a>", {"content": "<b>"}]})
    assert ChatTemplate.of(files).special == {"bos_token": "<s>", "eos_token": "</s>",
                                              "additional_special_tokens": ["<a>", "<b>"]}
