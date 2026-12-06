"""``omnia-infer init``: write a managed home's config, the models chosen, each in its mode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omnia_infer.cli.commands.command import Command
from omnia_infer.config import MODES, AppConfig, ConfigError, ModelChoice, resolve_home


class InitCommand(Command):
    """Writes the home's config. What is given replaces what the home had; what is left out is
    kept (an existing home's models, their modes, and its llama-server), so re-running it on a
    home only picks fresh engine ports. A new home needs ``--mode``.

    A model is ``ID`` or ``ID:MODE`` (``--text gemma-4-26b-a4b-it:gpu --stt
    whisper-large-v3-turbo:cpu``); an id alone takes ``--mode``, or the mode it had. ``--mode``
    alone moves every model to that mode, as 0.4's one mode did.

    ``--llamacpp-binary PATH`` runs every llama.cpp model on that llama-server instead of a
    prebuilt build, once its ``--version`` runs here; ``""`` goes back to the prebuilt build."""

    name = "init"
    help = "write a managed home's config: a mode and the models chosen"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--mode", choices=MODES,
                            help="needed for a new home; the mode of every model given without "
                                 "one, and of every model kept")
        parser.add_argument("--text", "--model", dest="text", metavar="ID[:MODE]",
                            help="a pinned text model id (see capabilities), optionally with "
                                 "its mode; \"\" for none")
        parser.add_argument("--stt", action="append", metavar="ID[:MODE]",
                            help="a pinned speech model id, optionally with its mode; repeat for "
                                 "several, \"\" for none")
        parser.add_argument("--shared", action=argparse.BooleanOptionalAction, default=None,
                            help="a server other people share: models take turns on one device")
        parser.add_argument("--port", type=int,
                            help="the gateway's port (default: kept, or free)")
        parser.add_argument("--llamacpp-binary", metavar="PATH",
                            help="run llama.cpp models on this llama-server (one you built) "
                                 "instead of a prebuilt build; kept by later runs, \"\" for the "
                                 "prebuilt build")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.managed import Capabilities, ManagedHome, ManagedInit, Selection
        from omnia_infer.managed.llama_server import llama_server_check

        home = ManagedHome(resolve_home(args.home))
        binary = args.llamacpp_binary
        if binary:
            binary = str(Path(binary).expanduser().absolute())
            # Run once, now, as the operator sets it: a server that cannot start says why (the
            # loader's words) before it is written into the config. Never run again to decide.
            llama_server_check.DEFAULT_CHECK.verify(Path(binary))
        capabilities = Capabilities.here(home, llamacpp_binary=binary)
        init = ManagedInit(capabilities)
        before = init.selection_of(home)
        if before is None and not args.mode:
            raise ConfigError(f"{home.config_file} does not exist yet: pass --mode cpu|gpu")
        text = args.text if not args.text else self._entry(args.text)  # None keeps, "" clears
        stt = None if args.stt is None else [self._entry(s) for s in args.stt if s]
        try:
            selection = (before or Selection(idle_mode=args.mode)).changed(
                mode=args.mode, text=text, stt=stt)
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
        path = init.write(home, selection, args.port, shared=args.shared)
        config = AppConfig.load(path, home=home.root)
        ports = {spec.id: spec.port for spec in config.models}
        text_id = selection.text.model if selection.text else ""
        # The llama.cpp server of the text model's mode (the selection's, with none).
        mode = selection.text.mode if selection.text else selection.mode
        support = capabilities.support(mode)
        server = capabilities.llama_server(mode, support)
        print(json.dumps({"event": "ready", "config": str(path), "mode": selection.mode,
                          "backend": support.backend, "text": text_id,
                          "stt": [c.model for c in selection.stt],
                          "choices": selection.to_dict()["choices"],
                          "shared": bool(config.managed.shared),
                          "port": config.server.port, "engine_ports": ports,
                          "llamacpp": server.to_dict(capabilities.engine_ready(support))
                          if server else None,
                          # 0.3's names for the text model and its port.
                          "model": text_id, "engine_port": ports.get(text_id)}))
        return 0

    @staticmethod
    def _entry(value: str) -> str | ModelChoice:
        """``ID`` (its mode left to ``--mode`` or what it had), or ``ID:MODE``.

        Raises:
            ConfigError: a mode that is neither ``cpu`` nor ``gpu``.
        """
        model, sep, mode = value.partition(":")
        if not sep:
            return model
        if mode not in MODES:
            raise ConfigError(f"{value!r}: the mode after ':' must be cpu or gpu")
        return ModelChoice(model, mode)
