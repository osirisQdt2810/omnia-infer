"""``TokenizerFiles``: a weights directory, a Hugging Face cache snapshot, each override and a
processor's files giving None, and a fingerprint that follows the files."""

from __future__ import annotations

import os

import pytest

from omnia_infer.inference.serving.prompts.files import TokenizerFiles


def _directory(root, *, template: bool = False):
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    if template:
        (root / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    return root


def test_a_weights_directory_is_its_own_files(tmp_path):
    files = TokenizerFiles.locate(str(_directory(tmp_path / "w", template=True)), args=(),
                                  hub_cache=None)
    assert files is not None and files.directory == str(tmp_path / "w")
    assert files.template.endswith("chat_template.jinja") and len(files.fingerprint) == 16
    bare = TokenizerFiles.locate(str(_directory(tmp_path / "bare")), args=(), hub_cache=None)
    assert bare is not None and bare.template == ""


def test_a_repo_id_is_found_in_the_hub_cache_at_main(tmp_path):
    hub = tmp_path / "hub"
    folder = hub / "models--org--name"
    _directory(folder / "snapshots" / "abc123")
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text("abc123\n", encoding="utf-8")
    files = TokenizerFiles.locate("org/name", args=(), hub_cache=hub)
    assert files is not None and files.directory.endswith("abc123")
    assert TokenizerFiles.locate("org/other", args=(), hub_cache=hub) is None
    assert TokenizerFiles.locate("org/name", args=(), hub_cache=None) is None
    assert TokenizerFiles.locate("no-slash", args=(), hub_cache=hub) is None


@pytest.mark.parametrize("args", [("--chat-template", "x.jinja"), ("--tokenizer=other",),
                                  ("--tokenizer-mode", "mistral"), ("--revision", "v2"),
                                  ("--tokenizer-revision=v2",),
                                  ("--chat-template-content-format", "openai"),
                                  ("--chat-template-content-format=openai",),
                                  ("--chat_template_content_format", "openai")])
def test_an_override_leaves_it_to_the_engine(tmp_path, args):
    assert TokenizerFiles.locate(str(_directory(tmp_path)), args=args, hub_cache=None) is None


def test_other_arguments_do_not(tmp_path):
    assert TokenizerFiles.locate(str(_directory(tmp_path)), args=("--max-num-seqs", "8"),
                                 hub_cache=None) is not None


@pytest.mark.parametrize("name", TokenizerFiles.PROCESSOR_FILES)
def test_a_processors_template_is_the_engines(tmp_path, name):
    (_directory(tmp_path) / name).write_text("{}", encoding="utf-8")
    assert TokenizerFiles.locate(str(tmp_path), args=(), hub_cache=None) is None


def test_missing_files_are_none(tmp_path):
    assert TokenizerFiles.locate(str(tmp_path), args=(), hub_cache=None) is None
    assert TokenizerFiles.of(tmp_path) is None


def test_the_fingerprint_changes_with_a_files_time_or_size(tmp_path):
    root = _directory(tmp_path)
    first = TokenizerFiles.of(root).fingerprint
    assert TokenizerFiles.of(root).fingerprint == first
    stat = (root / "tokenizer.json").stat()
    os.utime(root / "tokenizer.json", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    second = TokenizerFiles.of(root).fingerprint
    assert second != first
    (root / "chat_template.jinja").write_text("x", encoding="utf-8")
    assert TokenizerFiles.of(root).fingerprint not in (first, second)
