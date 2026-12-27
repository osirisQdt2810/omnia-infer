"""``WorkerPackage``: copies the gateway's own worker-side code into every engine env.

Each engine's venv is isolated (D3) and never pip-installs the gateway itself; instead this
class copies the worker side of every engine (:meth:`WorkerPackage.files`, small files that
need no package) into ``<home>/runtime/worker-pkg/<version>/`` once per gateway
version, and drops a ``.pth`` file into an env's site-packages pointing at it — no network, no
symlinks (Windows), and it works under ``python -I``.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from omnia_infer.core.contracts.engine.launch import OUR_CODE_PTH

if TYPE_CHECKING:
    from omnia_infer.core.contracts.engine.launch import EngineEnv


class WorkerPackage:
    def __init__(self, version: str, server_source: Path) -> None:
        #: The INSTALLED ``omnia_infer`` package's own directory (``Path(omnia_infer.__file__)
        #: .parent``).
        self.version = version
        self._server_source = server_source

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
        for file in self.files(self._server_source):
            copy = dest_pkg / file.relative_to(self._server_source)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, copy)
        extensions = self.extensions(self._server_source)
        if extensions is not None:
            shutil.copytree(extensions, target / extensions.name,
                            ignore=shutil.ignore_patterns("__pycache__"))
        marker.write_text(self.version, encoding="utf-8")
        return target

    @staticmethod
    def files(source: Path) -> list[Path]:
        """What of ``source`` (the package) an engine's environment is given: ``client/``, the form
        reader, every ``worker/`` folder under ``engines/`` with its engine's ``options.py``, and
        each ``__init__.py`` on the way there (none of which imports anything)."""
        found = {source / "__init__.py", source / "core/__init__.py",
                 source / "core/multipart_form.py", *(source / "client").rglob("*")}
        for worker in (source / "engines").rglob("worker"):
            found.update(worker.rglob("*"))
            if (worker.parent / "engine.py").is_file():  # an engine's own, read by both halves
                found.add(worker.parent / "options.py")
            found.update(folder / "__init__.py" for folder in worker.parents
                         if folder.is_relative_to(source))
        return sorted(f for f in found if f.is_file() and "__pycache__" not in f.parts)

    @staticmethod
    def extensions(source: Path) -> Optional[Path]:
        """``omnia_ext/``, our code inside other people's engines: beside the installed package, or
        in ``extensions/`` of the checkout it runs from; None where it was left out."""
        places = (source.parent / "omnia_ext", source.parents[1] / "extensions" / "omnia_ext")
        return next((place for place in places if place.is_dir()), None)

    def install_into(self, env: "EngineEnv", runtime_dir: Path) -> None:
        """Write the ``.pth`` that makes the worker package importable inside ``env`` (left as
        it is when it already names this version's copy)."""
        package_dir = self.ensure(runtime_dir)
        pth = env.site_dir / OUR_CODE_PTH
        if pth.is_file() and pth.read_text(encoding="utf-8") == str(package_dir):
            return
        env.site_dir.mkdir(parents=True, exist_ok=True)
        pth.write_text(str(package_dir), encoding="utf-8")
