"""Reading a request's body: no further than a limit, and as a ``multipart/form-data`` form.

    multipart_form.py  MultipartForm: a form's text fields and file parts, split as bytes
    capped_body.py     CappedBody: a body read no further than MAX_BODY_BYTES
"""

from omnia_infer.forms.capped_body import MAX_BODY_BYTES, CappedBody
from omnia_infer.forms.multipart_form import FormError, MultipartForm

__all__ = ["MAX_BODY_BYTES", "CappedBody", "FormError", "MultipartForm"]
