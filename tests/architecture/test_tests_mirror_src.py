"""The test tree mirrors the source tree (§6.5): ``tests/<path>/test_<module>[_<aspect>].py``
tests ``src/omnia_infer/<path>/<module>.py`` (or the package ``<module>/``, or the package the
folder itself is), so a test is found where its subject lives.

Repository-level tests sit at ``tests/`` and test the repository, not a module; the architecture
checks live in ``tests/architecture/``, and the contract checks (the schemas and conformance
vectors of the repository's ``contracts/``, D16) in ``tests/contracts/``. The repository's tools
are tested the same way: ``tests/scripts/<path>/test_<module>.py`` tests
``scripts/<path>/<module>.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.architecture.source_tree import SOURCE

TESTS = Path(__file__).resolve().parents[1]
#: The repository's tools (``scripts/``), mirrored by ``tests/scripts/``.
SCRIPTS = TESTS.parent / "scripts"
#: ``tests/`` files about the repository itself, not one module.
REPOSITORY_TESTS = frozenset({"test_repository.py", "test_version_lockstep.py"})
#: ``tests/`` folders that mirror no ``src`` package: the architecture, the contracts, and the
#: tools (which mirror ``scripts/``, below).
NOT_MIRRORED = frozenset({"architecture", "contracts", "scripts"})


def subjectless_tests(tests: Path, source: Path) -> list[str]:
    bad = []
    for test in sorted(tests.rglob("test_*.py")):
        rel = test.relative_to(tests)
        if rel.parts[0] in NOT_MIRRORED or (len(rel.parts) == 1 and rel.name in
                                               REPOSITORY_TESTS):
            continue
        folder = source.joinpath(*rel.parts[:-1])
        name = test.stem[len("test_"):]
        if not folder.is_dir():
            bad.append(f"tests/{rel}: there is no src folder {folder.relative_to(source.parent)}")
            continue
        subjects = {p.stem for p in folder.glob("*.py")} | {
            p.name for p in folder.iterdir() if (p / "__init__.py").is_file()}
        if folder != source:
            subjects.add(folder.name)
        if not any(name == s or name.startswith(s + "_") for s in subjects):
            bad.append(f"tests/{rel}: names no module or package in "
                       f"{folder.relative_to(source.parent)}")
    return bad


def test_every_test_names_its_subject():
    assert subjectless_tests(TESTS, SOURCE) == []


def test_every_tool_test_names_its_tool():
    assert subjectless_tests(TESTS / "scripts", SCRIPTS) == []


def test_the_check_reports_a_test_with_no_subject(tmp_path):
    source = tmp_path / "omnia_infer"
    (source / "core").mkdir(parents=True)
    (source / "core" / "__init__.py").write_text("")
    (source / "core" / "errors.py").write_text("")
    tests = tmp_path / "tests"
    (tests / "core").mkdir(parents=True)
    for name in ("test_errors.py", "test_errors_contract.py", "test_core_wiring.py",
                 "test_nothing.py"):
        (tests / "core" / name).write_text("")
    (tests / "gone").mkdir()
    (tests / "gone" / "test_x.py").write_text("")
    assert len(subjectless_tests(tests, source)) == 2


@pytest.mark.parametrize("name", sorted(REPOSITORY_TESTS))
def test_each_repository_test_exists(name):
    assert (TESTS / name).is_file()
