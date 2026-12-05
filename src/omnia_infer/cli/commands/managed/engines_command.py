"""``omnia-infer engines fetch``: a pinned llama.cpp build, or the CUDA libraries."""

from __future__ import annotations

import argparse

from omnia_infer.cli.commands.command import Command
from omnia_infer.cli.commands.managed.fetch_report import FetchReport
from omnia_infer.cli.failure import Failure


class EnginesCommand(Command):
    """Downloads an engine's files into the home."""

    name = "engines"
    help = ("download a pinned llama.cpp build, or the CUDA libraries "
            "speech recognition loads on NVIDIA, into the home")

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("action", choices=("fetch",))
        parser.add_argument("engine", choices=("llamacpp", "cuda-libs"))
        parser.add_argument("--backend", choices=("cpu", "metal", "cuda", "vulkan"),
                            help="llamacpp: the build's backend")

    def run(self, args: argparse.Namespace) -> int:
        installer = FetchReport.installer(args.home)
        if args.engine == "cuda-libs":
            return FetchReport().run(installer.gpu_libs)
        if not args.backend:
            return Failure.usage("engines fetch llamacpp: --backend cpu|metal|cuda|vulkan is "
                                 "required").report()
        return FetchReport().run(lambda progress: installer.engine(args.backend, progress))
