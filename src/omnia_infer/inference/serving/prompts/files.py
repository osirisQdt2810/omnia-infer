"""``TokenizerFiles``: where a model's tokenizer and chat template are on the routing process's
own machine, so it can tokenise a prompt itself (D31, D32): a weights directory holding
``tokenizer.json``, else a Hugging Face cache snapshot of the repo id the engine was given.

Nothing is hashed: a file set is fingerprinted by each file's path, size and modification time,
so a tokenizer changed on disk is a new fingerprint (and a new store namespace) at the next pool
build, and reading it costs a few ``stat`` calls.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path
from typing import ClassVar, Optional, Sequence


@dataclasses.dataclass(frozen=True)
class TokenizerFiles:
    """One model's tokenizer files: ``tokenizer.json``, ``tokenizer_config.json`` ("" when
    absent) and ``chat_template.jinja`` ("" when absent), with their fingerprint."""

    directory: str
    tokenizer: str
    config: str
    template: str = ""
    #: blake2b-64 over each file's path, size and mtime_ns (hex).
    fingerprint: str = ""

    #: Launch arguments that make the engine tokenise or render other than these files say
    #: (``--chat-template-content-format``: the content's form, which the local renderer
    #: otherwise detects from the template).
    OVERRIDES: ClassVar[tuple[str, ...]] = ("--chat-template", "--chat-template-content-format",
                                            "--tokenizer", "--tokenizer-mode", "--revision",
                                            "--tokenizer-revision")
    #: Files that mean a processor's template (a multimodal model): the engine renders.
    PROCESSOR_FILES: ClassVar[tuple[str, ...]] = ("chat_template.json", "processor_config.json",
                                                  "preprocessor_config.json")

    @classmethod
    def locate(cls, model: str, *, args: Sequence[str],
               hub_cache: Optional[Path]) -> Optional["TokenizerFiles"]:
        """``model``'s files: ``model`` itself when it is a directory with ``tokenizer.json``,
        else the snapshot ``refs/main`` names in ``hub_cache`` for the repo id ``model``. None
        when they are not there, when the launch ``args`` override the tokenizer, template or
        revision, or when a processor's files say the engine renders another template."""
        if any(cls._overrides(arg) for arg in args):
            return None
        directory = Path(model)
        if not (directory / "tokenizer.json").is_file():
            snapshot = cls._snapshot(model, hub_cache)
            if snapshot is None:
                return None
            directory = snapshot
        if any((directory / name).exists() for name in cls.PROCESSOR_FILES):
            return None
        return cls.of(directory)

    @classmethod
    def _overrides(cls, arg: str) -> bool:
        """Whether ``arg`` is an override, as ``--flag value`` or ``--flag=value``, with dashes
        or underscores (vLLM reads both)."""
        flag = arg.partition("=")[0]
        if flag.startswith("--"):
            flag = "--" + flag[2:].replace("_", "-")
        return flag in cls.OVERRIDES

    @classmethod
    def of(cls, directory: Path) -> Optional["TokenizerFiles"]:
        """The files in ``directory``, fingerprinted; None without ``tokenizer.json``."""
        tokenizer = directory / "tokenizer.json"
        if not tokenizer.is_file():
            return None
        config = directory / "tokenizer_config.json"
        template = directory / "chat_template.jinja"
        paths = [tokenizer, config if config.is_file() else None,
                 template if template.is_file() else None]
        digest = hashlib.blake2b(digest_size=8)
        for path in paths:
            if path is None:
                digest.update(b"-\x1e")
                continue
            stat = path.stat()
            digest.update(f"{path.resolve()}\x1f{stat.st_size}\x1f{stat.st_mtime_ns}\x1e"
                          .encode("utf-8", "surrogatepass"))
        return cls(str(directory), str(tokenizer), str(paths[1] or ""), str(paths[2] or ""),
                   digest.hexdigest())

    @staticmethod
    def _snapshot(repo: str, hub_cache: Optional[Path]) -> Optional[Path]:
        """``hub_cache``'s snapshot of ``repo`` at ``refs/main``; None for none."""
        if hub_cache is None or repo.count("/") != 1 or os.sep in repo.replace("/", ""):
            return None
        folder = hub_cache / ("models--" + repo.replace("/", "--"))
        try:
            revision = (folder / "refs" / "main").read_text(encoding="utf-8").strip()
        except OSError:
            return None
        snapshot = folder / "snapshots" / revision
        return snapshot if revision and (snapshot / "tokenizer.json").is_file() else None
