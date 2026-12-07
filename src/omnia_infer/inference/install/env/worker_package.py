"""``WorkerPackage``: copies the gateway's own worker-side code into every engine env.

Each engine's venv is isolated (D3) and never pip-installs the gateway itself; instead this
class copies ``omnia_infer/{__init__.py,core/__init__.py,core/multipart_form.py,workers/}`` and
``omnia_infer_client/`` (about 40 small, stdlib-only files) into ``<home>/runtime/worker-pkg/<version>/`` once per gateway
version, and drops a ``.pth`` file into an env's site-packages pointing at it — no network, no
symlinks (Windows), and it works under ``python -I``.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omnia_infer.inference.engines.launch import EngineEnv

_PTH_NAME = "omnia_infer_worker.pth"


class WorkerPackage:
    def __init__(self, version: str, server_source: Path, client_source: Path) -> None:
        #: The INSTALLED ``omnia_infer`` package's own directory (``Path(omnia_infer.__file__)
        #: .parent``), and likewise for ``omnia_infer_client``.
        self.version = version
        self._server_source = server_source
        self._client_source = client_source

    def ensure(self, runtime_dir: Path) -> Path:
        """``<runtime_dir>/worker-pkg/<version>/``, (re)built when this version is not there."""
        target = runtime_dir / "worker-pkg" / self.version
        marker = target / ".complete"
        if marker.is_file():
            return target
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        dest_pkg = target / "omnia_infer"
        dest_pkg.mkdir()
        shutil.copy2(self._server_source / "__init__.py", dest_pkg / "__init__.py")
        (dest_pkg / "core").mkdir()
        for name in ("__init__.py", "multipart_form.py"):
            shutil.copy2(self._server_source / "core" / name, dest_pkg / "core" / name)
        shutil.copytree(self._server_source / "workers", dest_pkg / "workers")
        shutil.copytree(self._client_source, target / "omnia_infer_client")
        marker.write_text(self.version, encoding="utf-8")
        return target

    def install_into(self, env: "EngineEnv", runtime_dir: Path) -> None:
        """Write the ``.pth`` that makes the worker package importable inside ``env`` (left as
        it is when it already names this version's copy)."""
        package_dir = self.ensure(runtime_dir)
        pth = env.site_dir / _PTH_NAME
        if pth.is_file() and pth.read_text(encoding="utf-8") == str(package_dir):
            return
        env.site_dir.mkdir(parents=True, exist_ok=True)
        pth.write_text(str(package_dir), encoding="utf-8")
