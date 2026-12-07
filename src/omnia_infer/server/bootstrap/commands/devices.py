"""``omnia-infer devices``: what this machine can run on."""

from __future__ import annotations

import argparse

from omnia_infer.server.bootstrap.commands.base import Command


class DevicesCommand(Command):
    """Lists the devices one probe (or the first available) finds, and whether each is free."""

    name = "devices"
    help = "what this machine can run on"
    homed = False

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--probe", default="auto")

    def run(self, args: argparse.Namespace) -> int:
        from omnia_infer.devices import detect

        probe = detect(args.probe)
        print(f"probe: {type(probe).registry_name}")
        for device in probe.list_devices():
            state = "free" if device.is_free else "busy"
            print(f"  {device.id:10} {device.name:28} {device.memory_used_mib:>6}/"
                  f"{device.memory_total_mib} MiB  {device.utilization_pct:>3}%  {state}  "
                  f"({probe.eligibility(device).reason})")
        return 0
