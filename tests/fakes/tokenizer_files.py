"""Synthetic tokenizer files for the local tokenizer's tests, built at test time with HF
``tokenizers`` (the ``[kv]`` extra): a byte-level BPE with a ChatML template (as Qwen's), and a
Metaspace BPE (``prepend_scheme = "first"``, a BOS added) with an INST-style template (as
Mistral's; an assistant's reply right after ``[/INST]``, so a splice there differs). No model,
no download: a small deterministic vocabulary over generic words.

``build(kind, directory)`` writes ``tokenizer.json`` and ``tokenizer_config.json`` there;
``slow_entry`` and ``dying_entry`` stand in for a lane's entry point (``TokenizerPool``'s tests),
and ``InlineLanes`` for the lanes themselves, running the real entry in process.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

#: The words both vocabularies are trained on (generic, deterministic).
WORDS = ("compass river signal island lantern mast sail summit keeper beacon anchor rope valley "
         "meadow stone voyage tide north forest chart storm shore harbor current the a of to and "
         "you are helpful assistant user system tool call answer question card deck review "
         "héllo café naïve 日本語 汉字 ünïcödé emoji 🙂 tabs\tand\nnewlines {\"json\": [1, 2]}")

CHATML = (
    "{%- if tools %}<|im_start|>system\n"
    "{%- if messages[0]['role'] == 'system' %}{{ messages[0]['content'] }}"
    "{%- else %}You are a helpful assistant.{%- endif %}\n# Tools\n"
    "{%- for tool in tools %}\n{{ tool | tojson }}{%- endfor %}<|im_end|>\n"
    "{%- elif messages[0]['role'] == 'system' %}"
    "<|im_start|>system\n{{ messages[0]['content'] }}<|im_end|>\n{%- endif %}"
    "{%- for message in messages %}"
    "{%- if not (message.role == 'system' and loop.first) %}"
    "<|im_start|>{{ message.role }}\n{{ message.content }}"
    "{%- if message.tool_calls %}{%- for call in message.tool_calls %}\n<tool_call>"
    "{{ call.function | tojson }}</tool_call>{%- endfor %}{%- endif %}<|im_end|>\n"
    "{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}")

INST = (
    "{{ bos_token }}{%- for message in messages %}"
    "{%- if message['role'] == 'user' %}[INST] {{ message['content'] }} [/INST]"
    "{%- elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
    "{%- elif message['role'] == 'system' %}[INST] {{ message['content'] }} [/INST]"
    "{%- else %}{{ raise_exception('Only user, assistant and system roles') }}{%- endif %}"
    "{%- endfor %}")


def build(kind: str, directory: Path) -> Path:
    """Write the ``kind`` (``byte_level`` or ``metaspace``) files into ``directory``."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

    directory.mkdir(parents=True, exist_ok=True)
    corpus = [WORDS] * 20 + [" ".join(reversed(WORDS.split()))] * 20
    if kind == "byte_level":
        specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=specials,
                                      show_progress=False,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        tokenizer.train_from_iterator(corpus, trainer)
        config = {"chat_template": CHATML, "eos_token": "<|im_end|>",
                  "pad_token": "<|endoftext|>", "bos_token": None}
    elif kind == "metaspace":
        specials = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]"]
        tokenizer = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
        tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="first")
        tokenizer.decoder = decoders.Metaspace(prepend_scheme="first")
        trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=specials,
                                      show_progress=False)
        tokenizer.train_from_iterator(corpus, trainer)
        bos = tokenizer.token_to_id("<s>")
        tokenizer.post_processor = processors.TemplateProcessing(
            single="<s> $A", pair="<s> $A <s> $B", special_tokens=[("<s>", bos)])
        config = {"chat_template": INST, "bos_token": {"content": "<s>", "special": True},
                  "eos_token": "</s>", "unk_token": "<unk>"}
    else:
        raise ValueError(kind)
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return directory


def slow_entry(job):
    """A lane's stand-in entry: answers ``ok`` after ``job.inline_chars`` milliseconds."""
    import time

    from omnia_infer.inference.engines.kv.keys import BlockKeys
    from omnia_infer.inference.serving.prompts.local import TokenizeResult

    time.sleep(job.inline_chars / 1000)
    return TokenizeResult("ok", BlockKeys.packed("m", 1, [1]), 16, detail=str(os.getpid()))


def dying_entry(job):
    """A lane's stand-in entry whose process dies at once."""
    os._exit(3)


class InlineLanes:
    """``TokenizerPool``'s stand-in that runs the real lane entry in this process (a scenario's
    or a cluster test's supervisor, deterministic: no process, no timeout)."""

    lanes = 1

    def warm(self, files) -> None:
        pass

    async def submit(self, job, lane_key):
        from omnia_infer.inference.serving.prompts.local import encode

        return encode(job)

    def populate(self, job, lane_key) -> None:
        from omnia_infer.inference.serving.prompts.local import encode

        encode(job)
