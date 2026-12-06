"""``ContextOverflow``: llama.cpp's 400 ``exceed_context_size_error``, said plainly.

Ported from 0.5's ``ProcessEngine.clarified``: a prompt longer than the model's context comes
back worded for llama.cpp's own developers ("try increasing it"); this says it with the numbers
and what to change, under the same error type so nothing that reads the code changes.
"""

from __future__ import annotations

import json


class ContextOverflow:
    @staticmethod
    def adapt(status: int, body: bytes) -> bytes:
        try:
            error = json.loads(body)["error"] if status == 400 else None
        except (ValueError, KeyError, TypeError):
            return body
        if not isinstance(error, dict) or error.get("type") != "exceed_context_size_error":
            return body
        prompt, ctx = error.get("n_prompt_tokens"), error.get("n_ctx")
        message = (f"the request is {prompt} tokens long; this model holds {ctx} tokens for "
                  "one request. Send less (a shorter prompt or history), or raise the model's "
                  "ctx_size in the server's config.toml")
        return json.dumps({"error": {"message": message, "type": "exceed_context_size_error",
                                     "code": "exceed_context_size_error",
                                     "n_prompt_tokens": prompt, "n_ctx": ctx}}).encode()
