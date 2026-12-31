"""``PinsRenderer``: the Python source of the modules generated from the manifest (D39).

Each module is the exact text ``omnia-infer deps generate`` writes and ``deps check`` compares:
what several engines are built with (``engines/builds/pins.py``: upstream wheels, the standalone
Pythons, our other artifacts, the source tarballs), llama.cpp's archives
(``engines/text/backends/llamacpp/pins.py``), the native gateway worker's
(``gateway/workers/go/pins.py``), every model's weights (``library/catalog/entries/weights.py``),
Kokoro's and MiniLM's pin tables (``engines/tts/backends/kokoro/worker/pins.py``,
``engines/embeddings/backends/sentence_onnx/worker/pins.py``, where a worker can read them), and
the Rust toolchain file of each crate in ``native/rust/`` (from ``[[tool]] rust``, D43).
Deterministic: rows are sorted by id, so the same manifest gives the same bytes whatever order its
rows are written in; a row's own files keep their order (a variant's assets are listed in it).
"""

from __future__ import annotations

from typing import Callable, ClassVar, Mapping, Sequence
from urllib.parse import unquote

from omnia_infer.bootstrap.commands.tools.deps.manifest import (
    ArtifactFile,
    BinaryArchive,
    Bundled,
    BundleRow,
    Entry,
    Manifest,
    ManifestError,
    PinnedFile,
    PythonBuild,
    SourceTarball,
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

    ENGINES: ClassVar[str] = "src/omnia_infer/engines/builds/pins.py"
    LLAMACPP: ClassVar[str] = "src/omnia_infer/engines/text/backends/llamacpp/pins.py"
    GATEWAY_WORKER: ClassVar[str] = "src/omnia_infer/gateway/workers/go/pins.py"
    WEIGHTS: ClassVar[str] = "src/omnia_infer/library/catalog/entries/weights.py"
    TTS: ClassVar[str] = "src/omnia_infer/engines/tts/backends/kokoro/worker/pins.py"
    EMBEDDINGS: ClassVar[str] = ("src/omnia_infer/engines/embeddings/backends/sentence_onnx/"
                                 "worker/pins.py")
    #: One a crate: cargo reads the file in the folder it runs in.
    RUST: ClassVar[tuple[str, ...]] = ("native/rust/kv-keys/rust-toolchain.toml",
                                       "native/rust/tinyasr/rust-toolchain.toml")
    #: Every generated file (repository path) -> what it holds.
    GENERATED: ClassVar[Mapping[str, str]] = {ENGINES: "engines", LLAMACPP: "llamacpp",
                                              GATEWAY_WORKER: "gateway_worker",
                                              WEIGHTS: "weights", TTS: "tts",
                                              EMBEDDINGS: "embeddings",
                                              RUST[0]: "rust", RUST[1]: "rust"}
    #: The weights rows ``engines/tts/backends/kokoro/worker/pins.py`` is rendered from.
    KOKORO_MODEL: ClassVar[str] = "kokoro-82m/model"
    KOKORO_VOICES: ClassVar[str] = "kokoro-82m/voices"
    #: The ``[[artifact]]`` rows rendered as ``GATEWAY_WORKER``: those built from this folder.
    GATEWAY_WORKER_SOURCE: ClassVar[str] = "native/go/gateway-worker"
    #: The weights rows ``engines/embeddings/backends/sentence_onnx/worker/pins.py`` is rendered
    #: from: those that name this user.
    SENTENCE_ONNX: ClassVar[str] = "engine:sentence_onnx"

    def render(self, manifest: Manifest) -> Mapping[str, str]:
        """Every generated file's exact text, by repository path."""
        sections: dict[str, Callable[[Manifest], str]] = {
            "engines": self._engines, "llamacpp": self._llamacpp,
            "gateway_worker": self._gateway_worker, "weights": self._weights,
            "tts": self._tts, "embeddings": self._embeddings, "rust": self._rust}
        rendered = {path: sections[section](manifest)
                    for path, section in self.GENERATED.items()}
        return rendered

    def modules_of(self, entry: Entry) -> tuple[str, ...]:
        """The generated modules (dotted) of the package ``entry`` is rendered into; none for a
        lock or a tool."""
        paths: list[str] = []
        if isinstance(entry, BundleRow) or getattr(entry, "source", "") == \
                self.GATEWAY_WORKER_SOURCE:
            paths.append(self.GATEWAY_WORKER)
        elif isinstance(entry, BinaryArchive):
            paths.append(self.LLAMACPP)
        elif isinstance(entry, (PythonBuild, WheelFile, ArtifactFile, SourceTarball)):
            paths.append(self.ENGINES)
        if isinstance(entry, WeightsRow):
            paths.append(self.WEIGHTS)
            if entry.id in (self.KOKORO_MODEL, self.KOKORO_VOICES):
                paths.append(self.TTS)
            if self.SENTENCE_ONNX in entry.used_by:
                paths.append(self.EMBEDDINGS)
        return tuple(path[len("src/"):-len(".py")].replace("/", ".") for path in paths)

    # -- native/rust/<crate>/rust-toolchain.toml -------------------------------------------

    @staticmethod
    def _rust(manifest: Manifest) -> str:
        rust = next((row for row in manifest.of_kind(ToolRow) if row.id == "rust"), None)
        if rust is None:
            raise ManifestError("no [[tool]] rust: native/rust/ has no toolchain")
        return ("# " + _GENERATED.replace("``", "`").replace("\n", " ") + "\n"
                "[toolchain]\n"
                f"channel = {_q(rust.version)}\n"
                'components = ["rustfmt", "clippy"]\n'
                'profile = "minimal"\n')

    # -- engines/builds/pins.py ---------------------------------------------------------

    def _engines(self, manifest: Manifest) -> str:
        lines = ['"""' + _GENERATED + " What several engines are built with: the shared CUDA "
                 "libraries (upstream\n``[[wheel]]`` rows), the python-build-standalone builds "
                 "(``[[python]]``), our other\nartifacts (``[[artifact]]``) and the source "
                 "tarballs (``[[source]]``).",
                 "",
                 "    GPU_LIBS        id -> GpuLibsRequirement",
                 "    PYTHON_BUILDS   (major, minor) -> (full version, {target triple: (url, "
                 "size, sha256)})",
                 "    ARTIFACTS       id -> (url, size, sha256), every other [[artifact]]",
                 "    SOURCES         id -> (url, size, sha256)",
                 '"""', "", "from __future__ import annotations", "",
                 "from types import MappingProxyType", "from typing import Mapping", "",
                 "from omnia_infer.engines.builds.requirements import GpuLibsRequirement", "",
                 "GPU_LIBS: Mapping[str, GpuLibsRequirement] = MappingProxyType({"]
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
        lines += ["    })", ")"]
        others = [row for row in manifest.of_kind(ArtifactFile)
                  if row.source != self.GATEWAY_WORKER_SOURCE and not row.bundle]
        for name, rows in (("ARTIFACTS", others), ("SOURCES", manifest.of_kind(SourceTarball))):
            lines += ["", f"{name}: Mapping[str, tuple[str, int, str]] = MappingProxyType({{"]
            for row in sorted(rows, key=lambda r: r.id):
                lines += self._pinned(row)
            lines.append("})")
        lines.append("")
        return "\n".join(lines)

    # -- engines/text/backends/llamacpp/pins.py ---------------------------------------------

    @staticmethod
    def _llamacpp(manifest: Manifest) -> str:
        lines = ['"""' + _GENERATED + " llama.cpp's release archives (``[[binary]]``).",
                 "",
                 "    BINARIES   id -> BinaryRequirement",
                 '"""', "", "from __future__ import annotations", "",
                 "from types import MappingProxyType", "from typing import Mapping", "",
                 "from omnia_infer.engines.builds.requirements import BinaryRequirement", "",
                 "BINARIES: Mapping[str, BinaryRequirement] = MappingProxyType({"]
        for row in sorted(manifest.of_kind(BinaryArchive), key=lambda r: r.id):
            lines.append(f"    {_q(row.id)}:")
            lines.extend(_call("BinaryRequirement", [_q(row.url), _q(row.sha256), str(row.size),
                                                     _q(row.member)], 8))
        return "\n".join([*lines, "})", ""])

    # -- gateway/workers/go/pins.py ------------------------------------------------------

    def _gateway_worker(self, manifest: Manifest) -> str:
        lines = ['"""' + _GENERATED + " The native gateway worker's binaries "
                 "(``[[artifact]]``, 1.1) and the release kits they\nship in "
                 "(``[[bundle]]``).",
                 "",
                 "    BUNDLES         id -> PinnedBundle, one platform's release kit",
                 "    GATEWAY_WORKER  platform (<os>-<arch>) -> BundleMember",
                 '"""', "", "from __future__ import annotations", "",
                 "from types import MappingProxyType", "from typing import Mapping", "",
                 "from omnia_infer.gateway.workers.go.release_kit import BundleMember, "
                 "PinnedBundle", "",
                 "BUNDLES: Mapping[str, PinnedBundle] = MappingProxyType({"]
        for bundle in sorted(manifest.of_kind(BundleRow), key=lambda r: r.id):
            lines.append(f"    {_q(bundle.id)}:")
            lines.extend(_call("PinnedBundle", [_q(bundle.version), _q(bundle.url)], 8))
        lines += ["})", "", "GATEWAY_WORKER: Mapping[str, BundleMember] = MappingProxyType({"]
        for platform, row in self._gateway_workers(manifest):
            lines.append(f"    {_q(platform)}:")
            lines.extend(self._member(row, 8))
        lines += ["})", ""]
        return "\n".join(lines)

    def _gateway_workers(self, manifest: Manifest) -> list[tuple[str, ArtifactFile]]:
        """The native gateway worker's rows by platform: each names one platform and a
        version, and no platform twice."""
        by_platform: dict[str, ArtifactFile] = {}
        for row in manifest.of_kind(ArtifactFile):
            if row.source != self.GATEWAY_WORKER_SOURCE:
                continue
            if len(row.platforms) != 1 or not row.version or not row.bundle:
                raise ManifestError(f"{row.ref}: a gateway worker build names one platform, "
                                    "its version and the bundle it ships in")
            if row.platforms[0] in by_platform:
                raise ManifestError(f"{row.ref}: a second gateway worker for "
                                    f"{row.platforms[0]}")
            by_platform[row.platforms[0]] = row
        return sorted(by_platform.items())

    @staticmethod
    def _member(row: Bundled, indent: int, tail: str = ",") -> list[str]:
        """``row`` as the ``BundleMember`` of its bundle (``BUNDLES[<id>]``)."""
        return _call("BundleMember", [f"BUNDLES[{_q(row.bundle)}]", _q(row.path),
                                      _q(row.sha256), str(row.size)], indent, tail)

    @staticmethod
    def _pinned(row: PinnedFile) -> list[str]:
        lines = [f"    {_q(row.id)}: ("]
        lines.extend(_literal(row.url, 8))
        lines.append(f"        {row.size}, {_q(row.sha256)}),")
        return lines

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

    # -- library/catalog/entries/weights.py ---------------------------------------------

    def _weights(self, manifest: Manifest) -> str:
        # A file's line is its path, size and sha256 together, whatever its length.
        lines = ["# ruff: noqa: E501",
                 '"""' + _GENERATED + " Every model variant's weights, by ``[[weights]]`` id: "
                 "what the\ncatalog's entries pin (``WEIGHTS[\"<model id>/<format>\"]``).",
                 "",
                 "    WEIGHTS   id -> the variant's PinnedAssets, in the manifest's order",
                 '"""', "", "from __future__ import annotations", "",
                 "from types import MappingProxyType", "from typing import Mapping", "",
                 "from omnia_infer.library.catalog.models import PinnedAsset", "", "",
                 "def _hf(repo: str, revision: str, folder: str, files: str"
                 ") -> tuple[PinnedAsset, ...]:",
                 '    """``files``: one ``<path> <size> <sha256>`` a line (one line a file keeps '
                 'this',
                 '    module short as the catalog grows)."""',
                 "    return tuple(PinnedAsset.huggingface(repo, revision, path, int(size), "
                 "sha256,",
                 "                                         folder=folder)",
                 "                 for path, size, sha256 in (line.split() for line in "
                 "files.split(\"\\n\")",
                 "                                            if line))", "", "",
                 "WEIGHTS: Mapping[str, tuple[PinnedAsset, ...]] = MappingProxyType({"]
        for row in sorted(manifest.of_kind(WeightsRow), key=lambda r: r.id):
            lines.append(f"    {_q(row.id)}:")
            if row.repo:
                lines.extend(self._hf_head(row))
                for file in row.files:
                    if any(c.isspace() for c in file.path):
                        raise ManifestError(f"{row.ref}: {file.path!r} holds a space")
                    lines.append(f"{file.path} {file.size} {file.sha256}")
                lines.append('"""),')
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
        one = f'        _hf({_q(row.repo)}, {_q(row.revision)}, {_q(row.folder)}, """'
        if len(one) <= _WIDTH:
            return [one]
        return ["        _hf(", f"            {_q(row.repo)},",
                f'            {_q(row.revision)}, {_q(row.folder)}, """']

    # -- engines/tts/backends/kokoro/worker/pins.py -----------------------------------------------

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
                 "gateway's catalog fetches the files (``library/install``);\nthe worker "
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
    def _pair(key: str, size: int, sha256: str, indent: int = 4) -> list[str]:
        line = f"{' ' * indent}{_q(key)}: ({size}, {_q(sha256)}),"
        if len(line) <= _WIDTH:
            return [line]
        return [f"{' ' * indent}{_q(key)}: ({size},",
                f"{' ' * (indent + len(_q(key)) + 3)}{_q(sha256)}),"]

    # -- engines/embeddings/backends/sentence_onnx/worker/pins.py ----------------------------------

    def _embeddings(self, manifest: Manifest) -> str:
        lines = ['"""' + _GENERATED + " The sentence models' files, from the weights rows "
                 f"that name\n``{self.SENTENCE_ONNX}``: the gateway's catalog fetches them "
                 "(``library/install``); the worker\nverifies what is on disk.",
                 "",
                 "    MODEL_FILES   model id -> ``path -> (bytes, sha256)``",
                 '"""', "", "from __future__ import annotations", "",
                 "MODEL_FILES: dict[str, dict[str, tuple[int, str]]] = {"]
        for row in sorted(manifest.of_kind(WeightsRow), key=lambda r: r.id):
            if self.SENTENCE_ONNX not in row.used_by:
                continue
            if not row.repo or row.folder:
                raise ManifestError(f"{row.ref}: a sentence model's files come from one repo, at "
                                    "its model folder's root (no folder)")
            lines.append(f"    {_q(row.id.partition('/')[0])}: {{")
            for file in row.files:
                lines.extend(self._pair(file.path, file.size, file.sha256, 8))
            lines.append("    },")
        lines += ["}", ""]
        return "\n".join(lines)
