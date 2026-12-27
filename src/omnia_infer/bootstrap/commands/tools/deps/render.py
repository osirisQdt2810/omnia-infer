"""``PinsRenderer``: the Python source of the modules generated from the manifest (D39).

Each module is the exact text ``omnia-infer deps generate`` writes and ``deps check`` compares:
the engines' pins (``engines/builds/pins.py``: upstream archives and wheels, our own wheels
by engine, the native gateway worker's binaries and our other artifacts, the source
tarballs), every model's weights (``library/catalog/entries/weights.py``), Kokoro's and
MiniLM's pin tables (``engines/tts/backends/kokoro/worker/pins.py``,
``engines/embeddings/backends/sentence_onnx/worker/pins.py``, where a worker can read them), for
each of our wheels with ``tested_with``, ``<source>/src/<import package>/patch/tested.py`` (its
version guard's table, D41), and the Rust toolchain file of ``native/rust/kv-keys`` (from
``[[tool]] rust``, D43). Deterministic: rows are sorted by id, so the same manifest gives the same
bytes whatever order its rows are written in; a row's own files keep their order (a variant's
assets are listed in it).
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
    package_name,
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
    WEIGHTS: ClassVar[str] = "src/omnia_infer/library/catalog/entries/weights.py"
    TTS: ClassVar[str] = "src/omnia_infer/engines/tts/backends/kokoro/worker/pins.py"
    EMBEDDINGS: ClassVar[str] = ("src/omnia_infer/engines/embeddings/backends/sentence_onnx/"
                                 "worker/pins.py")
    RUST: ClassVar[str] = "native/rust/kv-keys/rust-toolchain.toml"
    #: Every generated file (repository path) -> what it holds; each of our wheels with
    #: ``tested_with`` adds its own ``tested.py`` (:meth:`generated_paths`).
    GENERATED: ClassVar[Mapping[str, str]] = {ENGINES: "engines", WEIGHTS: "weights",
                                              TTS: "tts", EMBEDDINGS: "embeddings",
                                              RUST: "rust"}
    #: The weights rows ``engines/tts/backends/kokoro/worker/pins.py`` is rendered from.
    KOKORO_MODEL: ClassVar[str] = "kokoro-82m/model"
    KOKORO_VOICES: ClassVar[str] = "kokoro-82m/voices"
    #: The ``[[artifact]]`` rows rendered as ``GATEWAY_WORKER``: those built from this folder.
    GATEWAY_WORKER_SOURCE: ClassVar[str] = "native/go/gateway-worker"
    #: The weights row ``engines/embeddings/backends/sentence_onnx/worker/pins.py`` is rendered
    #: from.
    MINILM: ClassVar[str] = "all-minilm-l6-v2/onnx"

    def render(self, manifest: Manifest) -> Mapping[str, str]:
        """Every generated file's exact text, by repository path."""
        sections: dict[str, Callable[[Manifest], str]] = {
            "engines": self._engines, "weights": self._weights, "tts": self._tts,
            "embeddings": self._embeddings, "rust": self._rust}
        rendered = {path: sections[section](manifest)
                    for path, section in self.GENERATED.items()}
        for row in self._tested_wheels(manifest):
            rendered[self.tested_path(row)] = self._tested(row)
        return rendered

    def generated_paths(self, manifest: Manifest) -> frozenset[str]:
        """Every file :meth:`render` writes for ``manifest``."""
        return frozenset({*self.GENERATED,
                          *(self.tested_path(row) for row in self._tested_wheels(manifest))})

    @staticmethod
    def tested_path(row: WheelFile) -> str:
        """Where one of our wheels' version table is rendered, beside its version guard:
        ``<source>/src/<import package>/patch/tested.py``."""
        return f"{row.source.rstrip('/')}/src/{row.package}/patch/tested.py"

    def modules_of(self, entry: Entry) -> tuple[str, ...]:
        """The generated modules (dotted) of the package ``entry`` is rendered into; none for a
        lock or a tool (an extension's own ``tested.py`` is no module of the package: a row
        names the tests it reaches in its ``used_by``)."""
        paths: list[str] = []
        if isinstance(entry, (PythonBuild, BinaryArchive, WheelFile, ArtifactFile,
                              SourceTarball, BundleRow)):
            paths.append(self.ENGINES)
        if isinstance(entry, WeightsRow):
            paths.append(self.WEIGHTS)
            if entry.id in (self.KOKORO_MODEL, self.KOKORO_VOICES):
                paths.append(self.TTS)
            if entry.id == self.MINILM:
                paths.append(self.EMBEDDINGS)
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

    # -- engines/builds/pins.py ---------------------------------------------------------

    def _engines(self, manifest: Manifest) -> str:
        lines = ['"""' + _GENERATED + " The engines' pins: llama.cpp's archives "
                 "(``[[binary]]``), the shared\nCUDA libraries (upstream ``[[wheel]]`` rows), "
                 "the python-build-standalone builds\n(``[[python]]``), our own wheels by the "
                 "engine they are installed into (enabled ``[[wheel]]``\nrows of origin "
                 "``ours``), the native gateway worker's binaries and our other artifacts\n"
                 "(``[[artifact]]``, 1.1), the release kits they ship in (``[[bundle]]``) and "
                 "the source\ntarballs (``[[source]]``).",
                 "",
                 "    BINARIES        id -> BinaryRequirement",
                 "    GPU_LIBS        id -> GpuLibsRequirement",
                 "    PYTHON_BUILDS   (major, minor) -> (full version, {target triple: (url, "
                 "size, sha256)})",
                 "    BUNDLES         id -> PinnedBundle, one platform's release kit",
                 "    GATEWAY_WORKER  platform (<os>-<arch>) -> BundleMember",
                 "    EXTENSIONS      engine -> its ExtensionRequirements, by id",
                 "    ARTIFACTS       id -> (url, size, sha256), every other [[artifact]]",
                 "    SOURCES         id -> (url, size, sha256)",
                 '"""', "", "from __future__ import annotations", "",
                 "from types import MappingProxyType", "from typing import Mapping", "",
                 "from omnia_infer.engines.builds.requirements import (",
                 "    BinaryRequirement,", "    BundleMember,", "    ExtensionRequirement,",
                 "    GpuLibsRequirement,", "    PinnedBundle,", ")", "",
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
        lines += ["    })", ")", "", "BUNDLES: Mapping[str, PinnedBundle] = MappingProxyType({"]
        for bundle in sorted(manifest.of_kind(BundleRow), key=lambda r: r.id):
            lines.append(f"    {_q(bundle.id)}:")
            lines.extend(_call("PinnedBundle", [_q(bundle.version), _q(bundle.url)], 8))
        lines += ["})", "", "GATEWAY_WORKER: Mapping[str, BundleMember] = MappingProxyType({"]
        for platform, row in self._gateway_workers(manifest):
            lines.append(f"    {_q(platform)}:")
            lines.extend(self._member(row, 8))
        lines += ["})", ""]
        lines += self._extensions(manifest)
        others = [row for row in manifest.of_kind(ArtifactFile)
                  if row.source != self.GATEWAY_WORKER_SOURCE and not row.bundle]
        for name, rows in (("ARTIFACTS", others), ("SOURCES", manifest.of_kind(SourceTarball))):
            lines += ["", f"{name}: Mapping[str, tuple[str, int, str]] = MappingProxyType({{"]
            for row in sorted(rows, key=lambda r: r.id):
                lines += self._pinned(row)
            lines.append("})")
        lines.append("")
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

    def _extensions(self, manifest: Manifest) -> list[str]:
        by_engine: dict[str, list[WheelFile]] = {}
        for row in sorted(manifest.of_kind(WheelFile), key=lambda r: r.id):
            if row.origin == "ours" and row.enabled:
                for engine in row.engines:
                    by_engine.setdefault(engine, []).append(row)
        lines = ["EXTENSIONS: Mapping[str, tuple[ExtensionRequirement, ...]] = "
                 "MappingProxyType({"]
        for engine in sorted(by_engine):
            lines.append(f"    {_q(engine)}: (")
            for row in by_engine[engine]:
                if not row.bundle:
                    raise ManifestError(f"{row.ref}: an enabled wheel of ours ships in a bundle")
                lines.append(f"        ExtensionRequirement({_q(row.id)},")
                lines.extend(self._member(row, 12, tail="),"))
            lines.append("    ),")
        lines.append("})")
        return lines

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
    def _pair(key: str, size: int, sha256: str) -> list[str]:
        line = f"    {_q(key)}: ({size}, {_q(sha256)}),"
        if len(line) <= _WIDTH:
            return [line]
        return [f"    {_q(key)}: ({size},", f"{' ' * (len(_q(key)) + 7)}{_q(sha256)}),"]

    # -- engines/embeddings/backends/sentence_onnx/worker/pins.py ----------------------------------

    def _embeddings(self, manifest: Manifest) -> str:
        row = manifest.entry(f"weights:{self.MINILM}")
        assert isinstance(row, WeightsRow)
        if not row.repo or row.folder:
            raise ManifestError(f"{row.ref}: MiniLM's files come from one repo, at its model "
                                "folder's root (no folder)")
        lines = ['"""' + _GENERATED + " all-MiniLM-L6-v2's pin table, from the "
                 f"``{self.MINILM}`` weights row:\nthe gateway's catalog fetches the files "
                 "(``library/install``); the sentence worker verifies\nwhat is on disk.",
                 "",
                 "    EMBEDDING_MODEL_FILES   ``path -> (bytes, sha256)``, its own ONNX export",
                 '"""', "", "from __future__ import annotations", "",
                 "EMBEDDING_MODEL_FILES: dict[str, tuple[int, str]] = {"]
        for file in row.files:
            lines.extend(self._pair(file.path, file.size, file.sha256))
        lines += ["}", ""]
        return "\n".join(lines)

    # -- <source>/src/<import package>/patch/tested.py -------------------------------------

    @staticmethod
    def _tested_wheels(manifest: Manifest) -> list[WheelFile]:
        return sorted((row for row in manifest.of_kind(WheelFile)
                       if row.origin == "ours" and row.tested_with), key=lambda r: r.id)

    @staticmethod
    def _tested(row: WheelFile) -> str:
        versions: dict[str, list[str]] = {}
        for pin in row.tested_with:
            name, _, version = pin.partition("==")
            versions.setdefault(package_name(name), []).append(version)
        lines = ['"""' + _GENERATED + f" What ``{row.id}`` is tested with, from its "
                 "``[[wheel]]`` row's\n``tested_with`` (each pinned by the locks of the engines "
                 "it is installed into): its version\nguard serves stock on anything else.",
                 "",
                 "    TESTED_WITH   package -> the versions tested",
                 '"""', "", "from __future__ import annotations", "",
                 "TESTED_WITH: dict[str, frozenset[str]] = {"]
        for name in sorted(versions):
            items = ", ".join(_q(v) for v in sorted(versions[name]))
            lines.append(f"    {_q(name)}: frozenset({{{items}}}),")
        lines += ["}", ""]
        return "\n".join(lines)
