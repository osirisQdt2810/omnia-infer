"""The PrefixStore never changes a token (seeded, 500 cases): over random multi-turn chats
(random roles and lengths, Unicode, special tokens inside the content, conversations that grow
turn by turn and branch), through both synthetic tokenizers, a lane's answer is always the whole
encode of the rendered text, and while splicing stays on every spliced answer is too."""

from __future__ import annotations

import json
import random

import pytest

from omnia_infer.inference.serving.prompts.local import (
    LocalTokenizer,
    TokenizeJob,
    TokenizeResult,
)

pytest.importorskip("tokenizers")

WORDS = ["tide", "river", "storm", "café", "naïve", "日本語", "🙂", "the", "a", "of", "{", "}",
         "[1,", "2]", "\n", "\t", "<|im_end|>", "<|im_start|>", "</s>", "[INST]", "[/INST]",
         "<s>", "x"]


def _content(rng: random.Random) -> str:
    return "".join(rng.choice(WORDS) + rng.choice(("", " ", "  ", "\n"))
                   for _ in range(rng.randint(0, 12)))


@pytest.mark.parametrize("kind", ["byte_level", "metaspace"])
def test_every_answer_is_the_whole_encode(built, kind):
    files = built[kind]
    rng = random.Random(f"segments-{kind}")
    tokenizer = LocalTokenizer(files)
    spliced = 0
    histories: list[list[dict]] = [[]]
    for _case in range(250):
        base = list(rng.choice(histories))
        roles = ("user", "assistant") if kind == "metaspace" else ("user", "assistant",
                                                                   "system", "tool")
        for _ in range(rng.randint(1, 3)):
            base.append({"role": rng.choice(roles), "content": _content(rng)})
        if kind == "metaspace":
            base = [dict(m, role=("user", "assistant")[i % 2]) for i, m in enumerate(base)]
        histories.append(base)
        body = json.dumps({"messages": base, "add_generation_prompt": rng.random() < 0.5,
                           "add_special_tokens": False}).encode()
        result = tokenizer.result(TokenizeJob(files, "m", "/v1/chat/completions", body, 4,
                                              inline_chars=1 << 20))
        text, special = tokenizer.text(json.loads(body))
        whole = tokenizer._tokenizer.encode(text, add_special_tokens=special).ids
        assert result.status == "ok"
        assert result.digest == TokenizeResult.digest_of(whole)
        assert result.prompt_tokens == len(whole)
        spliced += bool(result.cached_tokens)
    if kind == "byte_level":
        assert tokenizer.store.splicing and spliced > 100
    else:
        assert spliced > 0 or not tokenizer.store.splicing
