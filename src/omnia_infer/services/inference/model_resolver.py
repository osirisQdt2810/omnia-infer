"""``ModelResolver``: ``(kind, requested id)`` -> the model id to forward to.

0.5's lenient rule, unchanged: a request naming no model gets the kind's first; one naming a
model this server does not serve as that kind is refused (never answered by another model).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Optional

from omnia_infer.core.multipart_form import FormError, MultipartForm

if TYPE_CHECKING:
    from omnia_infer.inference.serving import ModelManager


class ModelResolver:
    def __init__(self, model_manager: "ModelManager") -> None:
        self.model_manager = model_manager

    def resolve(self, kind: str, body: bytes, content_type: str = "") -> Optional[str]:
        """The model id ``body`` should reach; None when ``kind`` is served by nothing.

        Raises:
            ~omnia_infer.inference.serving.ModelNotServed: the named model is not one of ``kind`` served.
        """
        return self.model_manager.route(kind, self.requested_model(body, content_type))

    @staticmethod
    def requested_model(body: bytes, content_type: str = "") -> str:
        """The ``model`` a request names: a JSON body's, or a multipart form's; "" for none."""
        if MultipartForm.is_multipart(content_type):
            try:
                return MultipartForm.parse(content_type, body, fields_only=True).get("model")
            except FormError:
                return ""
        try:
            data = json.loads(body) if body else {}
        except ValueError:
            return ""
        return str(data.get("model") or "") if isinstance(data, dict) else ""
