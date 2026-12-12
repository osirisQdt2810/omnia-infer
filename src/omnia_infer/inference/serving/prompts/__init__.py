"""A prompt's tokens for precise routing (D25, D31): tokenised in the routing process's own lanes
with the model's tokenizer and template, the engine's ``/tokenize`` as the fallback.

    files.py     TokenizerFiles: where a model's tokenizer and template are on this machine,
                 fingerprinted
    render.py    ChatTemplate, Unsupported: the model's template, rendered as vLLM renders a
                 ``/tokenize`` body (D32; jinja2 imported in a lane only)
    segments.py  SpecialSplit, PrefixStore: the exact cache of encoded prompt segments (D33);
                 pure
    local.py     TokenizeJob, TokenizeResult, LocalTokenizer, encode(): a lane's work (HF
                 tokenizers imported there only)
    pool.py      TokenizerPool: the lanes, ``spawn`` processes (C1's one exception, §6.13 rule 3)
    keyer.py     PromptKeyer, KeyerMeter: local, then the engine, then none; the shadow check
    engine.py    TokenizeCall, Engine, TokenizeMeter, EngineTokenizer: a prompt tokenised by its
                 engine's own ``/tokenize`` (D26; the fallback since 0.19)
"""

from omnia_infer.inference.serving.prompts.engine import (
    Engine,
    EngineTokenizer,
    TokenizeCall,
    TokenizeMeter,
)
from omnia_infer.inference.serving.prompts.files import TokenizerFiles
from omnia_infer.inference.serving.prompts.keyer import KeyerMeter, PromptKeyer
from omnia_infer.inference.serving.prompts.local import (
    LocalTokenizer,
    TokenizeJob,
    TokenizeResult,
    encode,
)
from omnia_infer.inference.serving.prompts.pool import TokenizerPool
from omnia_infer.inference.serving.prompts.render import ChatTemplate, Unsupported
from omnia_infer.inference.serving.prompts.segments import PrefixStore, SpecialSplit

__all__ = ["ChatTemplate", "Engine", "EngineTokenizer", "KeyerMeter", "LocalTokenizer",
           "PrefixStore", "PromptKeyer", "SpecialSplit", "TokenizeCall", "TokenizeJob",
           "TokenizeMeter", "TokenizeResult", "TokenizerFiles", "TokenizerPool", "Unsupported",
           "encode"]
