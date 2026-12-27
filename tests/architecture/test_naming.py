"""Naming rules (N1-N6): a module's name says what it is, once, and never what its path already
says; no grab bags, no stdlib shadows, no ``*_main.py``; an extension is named after its key.

Every check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; each is run
once on the real tree and once on a synthetic tree with a planted violation, which it must
report.
"""

from __future__ import annotations

import fnmatch
import re
from collections import Counter

import pytest

from tests.architecture.source_tree import SourceTree, stdlib, synthetic_tree

TREE = SourceTree()
#: Names that say nothing about what a package or module is responsible for (N5).
GRAB_BAGS = frozenset({"utils", "util", "helpers", "helper", "misc", "common", "lib", "shared"})
#: ``base.py`` is only for the ABCs a package's implementations subclass, where no name for the
#: concept fits (N1 forbids ``engines/engine.py``); elsewhere the module names it (N5).
BASE_ALLOWED = ("engines", "engines/*", "router",
                "engines/ocr/worker/readers")
#: Modules named for the part they play in a folder per thing: an engine's gateway half, a command.
ROLES = frozenset({"command", "engine"})
#: The longest a ``__main__.py`` shim may be (N4).
MAX_MAIN_LINES = 10
#: Registry keys whose module cannot carry the key's own name (N6), and why.
N6_EXCEPTIONS = {
    "token": ("tokens", "N3: 'token' is a stdlib module"),
    "fake-engine": ("fake_engine", "a module name cannot hold '-'"),
}


def path_word_forms(word: str) -> set[str]:
    """``word``, its singular, and its agent form: ``services`` gives service, ``install``
    gives installer, ``jobs`` gives job."""
    forms = {word}
    singular = word
    if word.endswith("ies"):
        singular = word[:-3] + "y"
    elif word.endswith("s") and not word.endswith("ss"):
        singular = word[:-1]
    forms.add(singular)
    forms.add(singular + ("r" if singular.endswith("e") else "er"))
    return forms


def _words(name: str) -> list[str]:
    return [w for w in name.split("_") if w]


# --- N1 ----------------------------------------------------------------------------------------
def suffix_repeating_the_path(tree: SourceTree) -> list[str]:
    bad = []
    for module in tree.modules:
        if module.is_init or module.is_main:
            continue
        forms = set().union(*(path_word_forms(p) for p in module.package_parts)) \
            if module.package_parts else set()
        # one word, the same as its folder's (router/router.py): the folder's own main thing
        if len(_words(module.name)) > 1 and _words(module.name)[-1] in forms:
            bad.append(f"{module.rel}: ends with '{_words(module.name)[-1]}', which its path says")
    return bad


# --- N2 ----------------------------------------------------------------------------------------
def siblings_sharing_a_word(tree: SourceTree) -> list[str]:
    bad = []
    for package in tree.packages:
        modules, _ = tree.children(package)
        names = [m.name for m in modules if not m.name.startswith("__")]
        for position, label in ((0, "first"), (-1, "last")):
            counts = Counter(_words(n)[position] for n in names)
            for word, count in counts.items():
                if count > 2:
                    bad.append(f"{package.relative_to(tree.root)}: {count} modules share the "
                               f"{label} word '{word}': it belongs in the package path")
    return bad


# --- N3 ----------------------------------------------------------------------------------------
def stdlib_or_imported_names(tree: SourceTree) -> list[str]:
    bad = []
    for module in tree.modules:
        if module.is_init or module.is_main:
            continue
        if stdlib(module.name):
            bad.append(f"{module.rel}: '{module.name}' is a stdlib module")
        siblings = [m for m in tree.modules if m.path.parent == module.path.parent]
        if any(module.name == imp.top for m in siblings for imp in m.imports):
            bad.append(f"{module.rel}: '{module.name}' is a package it or a sibling imports")
    for package in tree.packages[1:]:
        if stdlib(package.name):
            bad.append(f"{package.relative_to(tree.root)}/: '{package.name}' is a stdlib module")
    return bad


# --- N4 ----------------------------------------------------------------------------------------
def main_modules(tree: SourceTree) -> list[str]:
    bad = []
    for module in tree.modules:
        if module.name.endswith("_main"):
            bad.append(f"{module.rel}: no *_main.py; a runnable package has a __main__.py")
        if module.is_main:
            if module.lines > MAX_MAIN_LINES or not re.search(r"\bmain\(\)", module.text):
                bad.append(f"{module.rel}: a __main__.py is a shim of at most "
                           f"{MAX_MAIN_LINES} lines that calls main()")
        elif re.search(r"""^if __name__ == ["']__main__["']:""", module.text, re.M):
            bad.append(f"{module.rel}: only a __main__.py runs as __main__")
    return bad


# --- N5 ----------------------------------------------------------------------------------------
def grab_bags(tree: SourceTree) -> list[str]:
    bad = [f"{m.rel}: a grab-bag name" for m in tree.modules if m.name in GRAB_BAGS]
    bad += [f"{p.relative_to(tree.root)}/: a grab-bag name" for p in tree.packages
            if p.name in GRAB_BAGS]
    bad += [f"{m.rel}: base.py is only for the ABCs a package's implementations subclass, "
            "where no name for the concept fits"
            for m in tree.modules if m.name == "base"
            and not any(fnmatch.fnmatch("/".join(m.package_parts), p) for p in BASE_ALLOWED)]
    return bad


# --- N6 ----------------------------------------------------------------------------------------
def extension_names(extensions: dict[str, type]) -> list[str]:
    """``extensions``: registry key (or subcommand) -> the class registered under it."""
    bad = []
    for key, cls in extensions.items():
        expected = N6_EXCEPTIONS.get(key, (key, ""))[0]
        *_, folder, module = cls.__module__.split(".")
        if expected not in (module, folder if module in ROLES else module):
            bad.append(f"{cls.__module__}.{cls.__name__}: registered as {key!r}, so its module "
                       f"or its folder is {expected}")
    return bad


def _registered_extensions() -> dict[str, type]:
    import omnia_infer.core.devices.probes  # noqa: F401 - registers every probe
    from omnia_infer.bootstrap.commands import COMMANDS
    from omnia_infer.core.devices import DEVICE_PROBES
    from omnia_infer.engines.registry import ENGINES
    from omnia_infer.router import FILTERS, PICKERS, SCORERS

    found = dict(ENGINES.items())
    found.update(DEVICE_PROBES.items())
    for registry in (FILTERS, SCORERS, PICKERS):
        found.update(registry.items())
    found.update({command.name: command for command in COMMANDS})
    return found


# --- the checks on the real tree ---------------------------------------------------------------
CHECKS = {
    "N1": suffix_repeating_the_path, "N2": siblings_sharing_a_word,
    "N3": stdlib_or_imported_names, "N4": main_modules, "N5": grab_bags,
}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_the_tree_keeps_the_naming_rule(rule):
    assert CHECKS[rule](TREE) == []


def test_every_extension_is_named_after_its_key():
    extensions = _registered_extensions()
    assert len(extensions) > 15
    assert extension_names(extensions) == []


# --- each check fails on a planted violation ---------------------------------------------------
_VIOLATIONS = {
    "N1": {"__init__.py": "", "server/__init__.py": "",
           "server/services/__init__.py": "", "coordinator/admin/jobs/__init__.py": "",
           "coordinator/admin/jobs/warm_job.py": "", "server/services/token_service.py": ""},
    "N2": {"__init__.py": "", "x/__init__.py": "", "x/model_a.py": "", "x/model_b.py": "",
           "x/model_c.py": ""},
    "N3": {"__init__.py": "", "x/__init__.py": "", "x/types.py": "",
           "x/vllm.py": "", "x/serve.py": "import vllm\n"},
    "N4": {"__init__.py": "", "x/__init__.py": "", "x/tts_main.py": "",
           "x/app.py": 'if __name__ == "__main__":\n    pass\n',
           "x/__main__.py": "\n" * 12 + "main()\n"},
    "N5": {"__init__.py": "", "x/__init__.py": "", "x/utils.py": "", "x/base.py": "",
           "common/__init__.py": ""},
}
_EXPECTED_HITS = {"N1": 2, "N2": 1, "N3": 2, "N4": 3, "N5": 3}


@pytest.mark.parametrize("rule", sorted(CHECKS))
def test_each_naming_check_reports_a_planted_violation(rule, tmp_path):
    tree = synthetic_tree(tmp_path, _VIOLATIONS[rule])
    assert len(CHECKS[rule](tree)) == _EXPECTED_HITS[rule], CHECKS[rule](tree)


def test_the_extension_check_reports_a_misnamed_extension():
    class Misnamed:
        pass

    Misnamed.__module__ = "omnia_infer.inference.engines.text.llama"
    assert extension_names({"llamacpp": Misnamed}) != []
    Misnamed.__module__ = "omnia_infer.engines.tts.backends.viet_tts.engine"
    assert extension_names({"viet_tts": Misnamed}) == []


@pytest.mark.parametrize("word, forms", [("services", {"service"}), ("install", {"installer"}),
                                         ("jobs", {"job"}), ("policy", {"policy"}),
                                         ("server", {"server"})])
def test_the_path_word_forms(word, forms):
    assert forms <= path_word_forms(word)
