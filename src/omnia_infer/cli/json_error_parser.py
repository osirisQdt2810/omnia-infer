"""argparse, whose usage mistakes are also a JSON ``error`` line."""

from __future__ import annotations

import argparse
import json


class JsonErrorParser(argparse.ArgumentParser):
    """An ArgumentParser that prints ``{"event": "error", "code": "usage", ...}`` on stdout
    before argparse's own usage message and exit code 2."""

    def error(self, message: str):  # type: ignore[override]
        print(json.dumps({"event": "error", "code": "usage", "message": message}), flush=True)
        super().error(message)
