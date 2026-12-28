"""What docs/architecture.md draws of the engines (§6.5), read from the code.

    HalvesDrawing   one engine's two halves, and where they meet
    EngineDrawing   the classes of all engines, once for each half: parents on the left, each with
                    its file, the first sentence of its docstring and the names an engine that
                    extends it has to write; the engines on the right, each with what it answers
                    otherwise than its parent
"""

from __future__ import annotations

import inspect
import itertools
from pathlib import Path

import omnia_infer.engines
from omnia_infer.client.schemas.values import Kind
from omnia_infer.core.devices.base import Device
from omnia_infer.engines.base import WorkerEngine
from omnia_infer.engines.launch import EngineEnv, ServedModel
from omnia_infer.engines.registry import ENGINES
from omnia_infer.engines.worker.run import worker_class

PACKAGE = omnia_infer.engines.__name__
FOLDER = Path(omnia_infer.engines.__file__).parent


def file_of(cls: type) -> str:
    return Path(inspect.getfile(cls)).relative_to(FOLDER).as_posix()


class HalvesDrawing:
    """Of an engine with a worker of ours."""

    def __init__(self, engine: type[WorkerEngine]) -> None:
        self.engine, self.worker = engine, worker_class(engine.worker_path())

    def mermaid(self) -> str:
        launch = self.engine().launch(
            ServedModel(id="", kind=self.engine.kind.value, mode="cpu", options={"model": "m"}),
            Device(backend="cpu", index=0, name="", memory_total_mib=0),
            EngineEnv(Path("env"), Path("models")), port=0)
        flags = " ".join(arg for arg in launch.argv if arg.startswith("--"))
        ran = launch.argv[3].removeprefix(PACKAGE + ".")
        return f"""flowchart TB
    subgraph server["the server's Python"]
        engine["<b>{self.engine.__name__}</b><br/>{self._short(self.engine)}"]
        gateway["gateway"]
    end
    subgraph worker["the engine's environment"]
        run["worker/run.py"]
        half["<b>{self.worker.__name__}</b><br/>{self._short(self.worker)}"]
    end
    engine -->|"launch(): python -m {launch.argv[2]}<br/>{ran}<br/>{flags}"| run
    run -->|"load(), then api()"| half
    gateway -->|"a request, over HTTP"| half
"""

    @staticmethod
    def _short(cls: type) -> str:
        """Its file, in its engine's folder."""
        return "/".join(file_of(cls).split("/")[2:])


class EngineDrawing:
    """The classes ``engines`` are made of, from the root each tree starts at."""

    def __init__(self, engines: list[type]) -> None:
        self.engines = engines
        #: Parent -> its children, in the order the engines come in.
        self.children: dict[type, list[type]] = {}
        for engine in engines:
            line = [cls for cls in engine.__mro__ if cls.__module__.startswith(PACKAGE)]
            for child, parent in itertools.pairwise(line):
                beside = self.children.setdefault(parent, [])
                if child not in beside:
                    beside.append(child)

    @classmethod
    def of_the_server(cls) -> "EngineDrawing":
        kinds = list(Kind)
        return cls(sorted((engine for _, engine in ENGINES.items()),
                          key=lambda engine: (issubclass(engine, WorkerEngine),
                                              kinds.index(engine.kind), engine.__module__)))

    @classmethod
    def of_the_workers(cls) -> "EngineDrawing":
        return cls([worker_class(engine.worker_path()) for engine in cls.of_the_server().engines
                    if issubclass(engine, WorkerEngine)])

    def mermaid(self) -> str:
        lines = ["flowchart LR"]
        lines += [f'    {cls.__name__}["{self._parent(cls)}"]' for cls in self.children]
        lines += [f'    {cls.__name__}(["{self._engine(cls)}"])' for cls in self.engines]
        lines += [f"    {parent.__name__} --- {child.__name__}"
                  for parent, children in self.children.items() for child in children]
        return "\n".join(lines) + "\n"

    def _parent(self, cls: type) -> str:
        says = " ".join(inspect.cleandoc(cls.__dict__["__doc__"]).split("\n\n")[0].split())
        left = ", ".join(self._to_write(cls))
        return f"<b>{cls.__name__}</b><br/>{file_of(cls)}<br/>{says}<br/><i>to write: {left}</i>"

    def _engine(self, cls: type) -> str:
        asked = {name for parent in cls.__mro__[1:] if parent in self.children
                 for name in self._to_write(parent)}
        known = {name for parent in cls.__mro__[1:] if parent in self.children
                 for name in self._methods(parent)}
        otherwise = [name for name in self._methods(cls) if name in known - asked]
        return "<br/>".join([f"<b>{cls.__name__}</b>", *([", ".join(otherwise)]
                                                         if otherwise else [])])

    @staticmethod
    def _to_write(cls: type) -> list[str]:
        """What ``cls`` leaves open: abstract, or announced without a value."""
        announced = {name for parent in cls.__mro__ if parent.__module__.startswith(PACKAGE)
                     for name in vars(parent).get("__annotations__", {})
                     if not hasattr(cls, name)}
        return sorted(announced | set(cls.__abstractmethods__))

    @staticmethod
    def _methods(cls: type) -> list[str]:
        return [name for name, value in vars(cls).items() if not name.startswith("_")
                and (isinstance(value, property)
                     or inspect.isfunction(getattr(value, "__func__", value)))]
