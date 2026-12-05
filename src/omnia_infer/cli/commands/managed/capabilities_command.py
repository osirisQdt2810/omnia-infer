"""``omnia-infer capabilities``: what this machine can run as a managed install."""

from __future__ import annotations

import argparse
import json

from omnia_infer.cli.commands.command import Command
from omnia_infer.config import resolve_home


class CapabilitiesCommand(Command):
    """The capability report: the whole of it as JSON, or a summary for a person."""

    name = "capabilities"
    help = "what this machine can run as a managed install"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--json", action="store_true", help="the full report, as JSON")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.managed import Capabilities, ManagedHome

        home = ManagedHome(resolve_home(args.home))
        report = Capabilities.here(home).report(current_mode=home.mode() if home.managed else "")
        if args.json:
            print(json.dumps(report, indent=2))
            return 0
        self._summary(report)
        return 0

    @staticmethod
    def _summary(report: dict) -> None:
        print(f"omnia-infer {report['version']} on {report['os']} {report['arch']}")
        for mode, state in report["modes"].items():
            if state["supported"]:
                engine = "fetched" if state["engine_ready"] else "not fetched"
                print(f"  {mode}  supported: {state['backend']} (llama.cpp build {engine})")
            else:
                print(f"  {mode}  not supported: {state['reason']} [{state['reason_code']}]")
            for kind in report["kinds"]:
                for model in report["models"][kind][mode]:
                    if model["default"]:
                        where = ("" if model["runs_on"] == mode
                                 else f", runs on the {model['runs_on']}")
                        print(f"       {kind} model: {model['id']} ({model['size_mb']} MB{where})")
        if not report["engines"]["faster_whisper"]["installed"]:
            print("  speech recognition: not installed (the `stt` extra)")
