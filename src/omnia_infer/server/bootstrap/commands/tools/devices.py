"""``omnia-infer devices``: what this machine can run on."""

from __future__ import annotations

import argparse

from omnia_infer.server.bootstrap.commands.subcommand import Command


class DevicesCommand(Command):
    """Lists the devices one probe (or the first available) finds, whether each is free, and
    whether the home's ``[devices] exclusive`` lets a model start on it — the verdict ``serve``
    reaches from the same config."""

    name = "devices"
    help = "what this machine can run on"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--probe", default="auto")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.core.home import DevicesStore, HomeLayout, resolve_home
        from omnia_infer.devices import detect

        probe = detect(args.probe)
        probe.user_exclusive = DevicesStore(HomeLayout(resolve_home(args.home)).config_file
                                            ).exclusive()
        print(f"probe: {type(probe).registry_name}")
        for device in probe.list_devices():
            state = "free" if device.is_free else "busy"
            print(f"  {device.id:10} {device.name:28} {device.memory_used_mib:>6}/"
                  f"{device.memory_total_mib} MiB  {device.utilization_pct:>3}%  {state}  "
                  f"({probe.eligibility(device).reason})")
        return 0
