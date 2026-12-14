"""``GithubOutput``: a step's outputs, appended to ``$GITHUB_OUTPUT`` (nothing outside Actions)."""

from __future__ import annotations

import os
import uuid
from typing import Mapping


class GithubOutput:
    @staticmethod
    def write(values: Mapping[str, str]) -> None:
        """``values`` into ``$GITHUB_OUTPUT``, a multi-line value with a delimiter."""
        path = os.environ.get("GITHUB_OUTPUT")
        if not path:
            return
        with open(path, "a", encoding="utf-8") as out:
            for key, value in values.items():
                if "\n" in value:
                    delimiter = f"EOF_{uuid.uuid4().hex}"
                    out.write(f"{key}<<{delimiter}\n{value}\n{delimiter}\n")
                else:
                    out.write(f"{key}={value}\n")
