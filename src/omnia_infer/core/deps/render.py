"""``PinsRenderer``: the Python source of the modules generated from the manifest (D39).

Three modules, each the exact text ``omnia-infer deps generate`` writes and ``deps check``
compares: the engines' upstream pins and the native gateway worker's own binaries
(``inference/engines/pins.py``), every model's weights
(``inference/catalog/entries/weights.py``) and Kokoro's pin tables
(``workers/tts/pins.py``, where a worker can read them); and, since 1.1 (D43), the Rust
toolchain file of ``native/rust/kv-keys`` (from ``[[tool]] rust``). Deterministic: rows are
sorted by id, so the same manifest gives the same bytes whatever order its rows are written in;
a row's own files keep their order (a variant's assets are listed in it).
"""

from __future__ import annotations

from typing import Callable, ClassVar, Mapping, Sequence
from urllib.parse import unquote

from omnia_infer.core.deps.manifest import (
    ArtifactFile,
    BinaryArchive,
    Entry,
    Manifest,
    ManifestError,
    PythonBuild,
    ToolRow,
    WeightsRow,
    WheelFile,
)

_WIDTH = 100
_GENERATED = "Generated from ``deploy/deps/manifest.toml`` by ``omnia-infer deps generate``: do " \
             "not edit\n(D39)."


def _literal(text: str, indent: int, tail: str = ",") -> list[str]:
    """``text`` as a string literal of one or more lines (implicit concatenation), each within
    the line width with ``tail`` after the last; a long string is cut after a ``/``."""
    pad = " " * indent
    if len(pad) + len(text) + 2 + len(tail) <= _WIDTH:
        return [f'{pad}"{text}"{tail}']
    room = _WIDTH - indent - 2 - len(tail)
    chunks = []
    while len(text) > room:
        cut = text.rfind("/", 0, room) + 1 or room
        chunks.append(text[:cut])
        text = text[cut:]
    chunks.append(text)
    return [f'{pad}"{chunk}"' for chunk in chunks[:-1]] + [f'{pad}"{chunks[-1]}"{tail}']


def _call(head: str, args: Sequence[str], indent: int, tail: str = ",") -> list[str]:
    """``head(arg, ...)`` on one line when it fits, else one argument per line (each a literal
    already, a long string literal split by :func:`_literal`)."""
    pad = " " * indent
    line = f"{pad}{head}({', '.join(args)}){tail}"
    if len(line) <= _WIDTH:
        return [line]
    out = [f"{pad}{head}("]
    for index, arg in enumerate(args):
        last = index == len(args) - 1
        end = f"){tail}" if last else ","
        if arg.startswith('"') and len(" " * (indent + 4) + arg + end) > _WIDTH:
            out.extend(_literal(arg[1:-1], indent + 4, end))
        else:
            out.append(f"{' ' * (indent + 4)}{arg}{end}")
    return out


def _q(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


class PinsRenderer:
    """The generated modules' text, from a manifest."""

    ENGINES: ClassVar[str] = "src/omnia_infer/inference/engines/pins.py"
    WEIGHTS: ClassVar[str] = "src/omnia_infer/inference/catalog/entries/weights.py"
    TTS: ClassVar[str] = "src/omnia_infer/workers/tts/pins.py"
    RUST: ClassVar[str] = "native/rust/kv-keys/rust-toolchain.toml"
    #: Every generated file (repository path) -> what it holds.
    GENERATED: ClassVar[Mapping[str, str]] = {ENGINES: "engines", WEIGHTS: "weights",
                                              TTS: "tts", RUST: "rust"}
    #: The weights rows ``workers/tts/pins.py`` is rendered from.
    KOKORO_MODEL: ClassVar[str] = "kokoro-82m/model"
    KOKORO_VOICES: ClassVar[str] = "kokoro-82m/voices"
    #: The ``[[artifact]]`` rows rendered as ``GATEWAY_WORKER``: those built from this folder.
    GATEWAY_WORKER_SOURCE: ClassVar[str] = "native/go/gateway-worker"

    def render(self, manifest: Manifest) -> Mapping[str, str]:
        """Every generated file's exact text, by repository path."""
        sections: dict[str, Callable[[Manifest], str]] = {
            "engines": self._engines, "weights": self._weights, "tts": self._tts,
            "rust": self._rust}
        return {path: sections[section](manifest) for path, section in self.GENERATED.items()}

    def modules_of(self, entry: Entry) -> tuple[str, ...]:
        """The generated modules (dotted) ``entry`` is rendered into; none for a lock or a
        row no module holds yet (a tool, our own wheels, other artifacts, sources)."""
        paths: list[str] = []
        if isinstance(entry, (PythonBuild, BinaryArchive)) or (
                isinstance(entry, WheelFile) and entry.origin == "upstream") or (
                isinstance(entry, ArtifactFile)
                and entry.source == self.GATEWAY_WORKER_SOURCE):
            paths.append(self.ENGINES)
        if isinstance(entry, WeightsRow):
            paths.append(self.WEIGHTS)
            if entry.id in (self.KOKORO_MODEL, self.KOKORO_VOICES):
                paths.append(self.TTS)
        return tuple(path[len("src/"):-len(".py")].replace("/", ".") for path in paths)

    # -- native/rust/kv-keys/rust-toolchain.toml -------------------------------------------

    @staticmethod
    def _rust(manifest: Manifest) -> str:
        rust = next((row for row in manifest.of_kind(ToolRow) if row.id == "rust"), None)
        if rust is None:
            raise ManifestError("no [[tool]] rust: native/rust/kv-keys has no toolchain")
        return ("# " + _GENERATED.replace("``", "`").replace("\n", " ") + "\n"
                "[toolchain]\n"
                f"channel = {_q(rust.version)}\n"
                'components = ["rustfmt", "clippy"]\n'
                'profile = "minimal"\n')

    # -- inference/engines/pins.py ---------------------------------------------------------

    def _engines(self, manifest: Manifest) -> str:
        lines = ['"""' + _GENERATED + " The engines' upstream pins: llama.cpp's archives "
                 "(``[[binary]]``),\nthe shared CUDA libraries (upstream ``[[wheel]]`` rows) "
                 "and the python-build-standalone\nbuilds (``[[python]]``); and the native "
                 "gateway worker's binaries (``[[artifact]]``, 1.1).",
                 "",
                 "    BINARIES        id -> BinaryRequirement",
                 "    GPU_LIBS        id -> GpuLibsRequirement",
                 "    PYTHON_BUILDS   (major, minor) -> (full version, {target triple: (url, "
                 "size, sha256)})",
                 "    GATEWAY_WORKER  platform (<os>-<arch>) -> PinnedArtifact",
                 '"""', "", "from __future__ import annotations", "",
                 "from types import MappingProxyType", "from typing import Mapping", "",
                 "from omnia_infer.inference.engines.requirements import (",
                 "    BinaryRequirement,", "    GpuLibsRequirement,", "    PinnedArtifact,", ")",
                 "",
                 "BINARIES: Mapping[str, BinaryRequirement] = MappingProxyType({"]
        for row in sorted(manifest.of_kind(BinaryArchive), key=lambda r: r.id):
            lines.append(f"    {_q(row.id)}:")
            lines.extend(_call("BinaryRequirement", [_q(row.url), _q(row.sha256), str(row.size),
                                                     _q(row.member)], 8))
        lines += ["})", "", "GPU_LIBS: Mapping[str, GpuLibsRequirement] = MappingProxyType({"]
        for row in sorted(manifest.of_kind(WheelFile), key=lambda r: r.id):
            if row.origin == "upstream":
                lines.append(f"    {_q(row.id)}:")
                lines.extend(_call("GpuLibsRequirement", [_q(row.version), _q(row.url),
                                                          _q(row.sha256), str(row.size)], 8))
        lines += ["})", "",
                  "PYTHON_BUILDS: Mapping[tuple[int, int], tuple[str, Mapping[str, "
                  "tuple[str, int, str]]]] = (",
                  "    MappingProxyType({"]
        for minor, version, builds in self._python_minors(manifest):
            lines.append(f"        ({minor[0]}, {minor[1]}): ({_q(version)}, MappingProxyType({{")
            for row in builds:
                lines.append(f"            {_q(row.target)}: (")
                lines.extend(_literal(row.url, 16))
                lines.append(f"                {row.size}, {_q(row.sha256)}),")
            lines.append("        })),")
        lines += ["    })", ")", "",
                  "GATEWAY_WORKER: Mapping[str, PinnedArtifact] = MappingProxyType({"]
        for platform, row in self._gateway_workers(manifest):
            lines.append(f"    {_q(platform)}:")
            lines.extend(_call("PinnedArtifact", [_q(row.version), _q(row.url), _q(row.sha256),
                                                  str(row.size)], 8))
        lines += ["})", ""]
        return "\n".join(lines)

    def _gateway_workers(self, manifest: Manifest) -> list[tuple[str, ArtifactFile]]:
        """The native gateway worker's rows by platform: each names one platform and a
        version, and no platform twice."""
        by_platform: dict[str, ArtifactFile] = {}
        for row in manifest.of_kind(ArtifactFile):
            if row.source != self.GATEWAY_WORKER_SOURCE:
                continue
            if len(row.platforms) != 1 or not row.version:
                raise ManifestError(f"{row.ref}: a gateway worker build names one platform and "
                                    "its version")
            if row.platforms[0] in by_platform:
                raise ManifestError(f"{row.ref}: a second gateway worker for "
                                    f"{row.platforms[0]}")
            by_platform[row.platforms[0]] = row
        return sorted(by_platform.items())

    @staticmethod
    def _python_minors(manifest: Manifest):
        by_minor: dict[tuple[int, int], list[PythonBuild]] = {}
        for row in manifest.of_kind(PythonBuild):
            by_minor.setdefault(row.minor, []).append(row)
        for minor in sorted(by_minor):
            builds = sorted(by_minor[minor], key=lambda r: r.target)
            versions = {row.version for row in builds}
            if len(versions) != 1:
                raise ManifestError(f"python {minor[0]}.{minor[1]}: one version per minor, "
                                    f"not {sorted(versions)}")
            for row in builds:
                if unquote(row.url.rsplit("/", 1)[-1]).startswith(f"cpython-{row.version}+"):
                    continue
                raise ManifestError(f"{row.ref}: the url names another version than "
                                    f"{row.version}")
            yield minor, versions.pop(), builds

    # -- inference/catalog/entries/weights.py ---------------------------------------------

    def _weights(self, manifest: Manifest) -> str:
        lines = ['"""' + _GENERATED + " Every model variant's weights, by ``[[weights]]`` id: "
                 "what the\ncatalog's entries pin (``WEIGHTS[\"<model id>/<format>\"]``).",
                 "",
                 "    WEIGHTS   id -> the variant's PinnedAssets, in the manifest's order",
                 '"""', "", "from __future__ import annotations", "",
                 "from types import MappingProxyType", "from typing import Mapping", "",
                 "from omnia_infer.inference.catalog.models import PinnedAsset", "", "",
                 "def _hf(repo: str, revision: str, folder: str,",
                 "        files: tuple[tuple[str, int, str], ...]) -> tuple[PinnedAsset, ...]:",
                 "    return tuple(PinnedAsset.huggingface(repo, revision, path, size, sha256, "
                 "folder=folder)",
                 "                 for path, size, sha256 in files)", "", "",
                 "WEIGHTS: Mapping[str, tuple[PinnedAsset, ...]] = MappingProxyType({"]
        for row in sorted(manifest.of_kind(WeightsRow), key=lambda r: r.id):
            lines.append(f"    {_q(row.id)}:")
            if row.repo:
                lines.extend(self._hf_head(row))
                for file in row.files:
                    lines.extend(self._entry([_q(file.path), str(file.size), _q(file.sha256)],
                                             12))
                lines.append("        )),")
            else:
                lines.append("        (")
                for file in row.files:
                    lines.extend(_call("PinnedAsset", [_q(file.url), str(file.size),
                                                       _q(file.sha256), _q(file.path)], 12))
                lines.append("        ),")
        lines += ["})", ""]
        return "\n".join(lines)

    @staticmethod
    def _hf_head(row: WeightsRow) -> list[str]:
        one = f"        _hf({_q(row.repo)}, {_q(row.revision)}, {_q(row.folder)}, ("
        if len(one) <= _WIDTH:
            return [one]
        return ["        _hf(", f"            {_q(row.repo)},",
                f"            {_q(row.revision)}, {_q(row.folder)}, ("]

    @staticmethod
    def _entry(args: Sequence[str], indent: int) -> list[str]:
        """A tuple of ``args`` on one line, or with its last item (a sha256) on the next."""
        pad = " " * indent
        line = f"{pad}({', '.join(args)}),"
        if len(line) <= _WIDTH:
            return [line]
        return [f"{pad}({', '.join(args[:-1])},", f"{pad} {args[-1]}),"]

    # -- workers/tts/pins.py ---------------------------------------------------------------

    def _tts(self, manifest: Manifest) -> str:
        model = manifest.entry(f"weights:{self.KOKORO_MODEL}")
        voices = manifest.entry(f"weights:{self.KOKORO_VOICES}")
        assert isinstance(model, WeightsRow) and isinstance(voices, WeightsRow)
        if (model.repo, model.revision) != (voices.repo, voices.revision) or not model.repo:
            raise ManifestError(f"{voices.ref}: Kokoro's model and voices share one repo and "
                                "revision")
        if model.folder or voices.folder:
            raise ManifestError(f"{model.ref}: Kokoro's files sit at its model folder's root "
                                "(no folder)")
        config = self._one(model, ".json", "config")
        checkpoint = self._one(model, ".pth", "checkpoint")
        lines = ['"""' + _GENERATED + " Kokoro-82M's pin tables, from the "
                 f"``{self.KOKORO_MODEL}`` and\n``{self.KOKORO_VOICES}`` weights rows: the "
                 "gateway's catalog fetches the files (``install/fetch``);\nthe worker "
                 "verifies what is on disk.",
                 "",
                 "    REPO_ID, REVISION   where the files come from",
                 "    CONFIG_FILE         the model's config, as the worker loads it",
                 "    CHECKPOINT_FILE     the model's weights, as the worker loads them",
                 "    MODEL_FILES         ``filename -> (bytes, sha256)`` for the model itself",
                 "    VOICE_FILES         ``voice -> (bytes, sha256)`` for every English voice",
                 '"""', "", "from __future__ import annotations", "",
                 f"REPO_ID = {_q(model.repo)}", f"REVISION = {_q(model.revision)}",
                 f"CONFIG_FILE = {_q(config)}", f"CHECKPOINT_FILE = {_q(checkpoint)}", "",
                 "MODEL_FILES: dict[str, tuple[int, str]] = {"]
        for file in model.files:
            lines.extend(self._pair(file.path, file.size, file.sha256))
        lines += ["}", "", "VOICE_FILES: dict[str, tuple[int, str]] = {"]
        for file in voices.files:
            folder, _, name = file.path.rpartition("/")
            if folder != "voices" or not name.endswith(".pt"):
                raise ManifestError(f"{voices.ref}: {file.path} is not voices/<voice>.pt")
            lines.extend(self._pair(name[:-len(".pt")], file.size, file.sha256))
        lines += ["}", ""]
        return "\n".join(lines)

    @staticmethod
    def _one(row: WeightsRow, suffix: str, what: str) -> str:
        """The one file of ``row`` ending in ``suffix`` (what the worker loads as ``what``)."""
        names = [file.path for file in row.files if file.path.endswith(suffix)]
        if len(names) != 1 or "/" in names[0]:
            raise ManifestError(f"{row.ref}: Kokoro's model needs exactly one {what} file "
                                f"(*{suffix}) at its root, not {names}")
        return names[0]

    @staticmethod
    def _pair(key: str, size: int, sha256: str) -> list[str]:
        line = f"    {_q(key)}: ({size}, {_q(sha256)}),"
        if len(line) <= _WIDTH:
            return [line]
        return [f"    {_q(key)}: ({size},", f"{' ' * (len(_q(key)) + 7)}{_q(sha256)}),"]
