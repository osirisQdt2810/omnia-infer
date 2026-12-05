"""Stand-ins shared by the llama-server tests: C runtimes, and fake ``subprocess.run``s."""

from __future__ import annotations

import subprocess

from omnia_infer.devices import CRuntime

JAMMY = CRuntime(glibc=(2, 35), glibcxx=(3, 4, 30))
NOBLE = CRuntime(glibc=(2, 39), glibcxx=(3, 4, 33))
UNKNOWN = CRuntime()
LOADER = (b"llama-server: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found "
          b"(required by libllama.so.1)\n")


class Runs:
    """Stands in for subprocess.run: answers ``output`` with ``code``, and counts the runs."""

    def __init__(self, output=b"version: 1.0.0-dev (build 1, commit 9183a55)\n", code=0):
        self.output, self.code, self.calls = output, code, []

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        return subprocess.CompletedProcess(argv, self.code, self.output)


class Refuses:
    """A check that must not run anything: the capability decision is static."""

    def __call__(self, argv, **kw):
        raise AssertionError(f"ran {argv}")


def server(tmp_path, content=b"\x7fELF", name="llama-server"):
    path = tmp_path / name
    path.write_bytes(content)
    path.chmod(0o755)
    return path
