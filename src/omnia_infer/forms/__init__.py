"""Reading a request's body no further than a limit.

    capped_body.py     CappedBody: a body read no further than MAX_BODY_BYTES
"""

from omnia_infer.forms.capped_body import MAX_BODY_BYTES, CappedBody

__all__ = ["MAX_BODY_BYTES", "CappedBody"]
