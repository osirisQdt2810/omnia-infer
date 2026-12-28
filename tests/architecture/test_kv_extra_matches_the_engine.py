"""The ``[kv]`` extra (0.19, D31) is the routing process's tokenizer: its ``tokenizers`` and
``jinja2`` ranges must hold the versions vLLM's own lock pins, so the routing process renders
and tokenises with what the engine does (the shadow check is the run-time backstop). Its third
requirement, ``omnia-infer-kv`` (1.1, D43), is ours and in no engine's lock: ``deps check`` holds it
to the manifest's ``[[wheel]]`` rows."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

try:  # stdlib from 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - depends on the interpreter
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[2]
EXTRA = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
    "project"]["optional-dependencies"]["kv"]
#: The extra's requirements an engine's lock also pins.
TOKENIZER = [r for r in EXTRA if not r.startswith("omnia-infer-kv")]
LOCKS = sorted((ROOT / "src/omnia_infer/engines/text/backends/vllm/locks").glob("*.txt"))


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def _holds(spec: str, version: str) -> bool:
    """Whether ``version`` meets every ``>=``/``<``/``==`` clause of ``spec``."""
    have = _version(version)
    for clause in spec.split(","):
        operator, bound = re.match(r"\s*(>=|<=|==|<|>)\s*([\d.]+)", clause).groups()
        want = _version(bound)
        width = len(want)
        ok = {">=": have >= want, "<": have < want, "<=": have <= want, ">": have > want,
              "==": have[:width] == want}[operator]
        if not ok:
            return False
    return True


def _pinned(package: str, lock: Path) -> str:
    match = re.search(rf"^{package}==([\w.]+)", lock.read_text(encoding="utf-8"), re.M)
    assert match, f"{lock.name} pins no {package}"
    return match.group(1)


def test_there_is_a_vllm_lock_and_the_extra_names_both():
    assert LOCKS
    assert {re.split(r"[<>=]", r, maxsplit=1)[0] for r in EXTRA} == {
        "tokenizers", "jinja2", "omnia-infer-kv"}


@pytest.mark.parametrize("lock", LOCKS, ids=lambda p: p.name)
@pytest.mark.parametrize("requirement", TOKENIZER)
def test_the_extra_holds_the_engines_pin(requirement, lock):
    package = re.split(r"[<>=]", requirement, maxsplit=1)[0]
    spec = requirement[len(package):]
    assert _holds(spec, _pinned(package, lock)), (requirement, lock.name)


def test_the_check_refuses_a_range_that_misses():
    assert _holds(">=0.22,<0.23", "0.22.2") and not _holds(">=0.22,<0.23", "0.23.0")
    assert not _holds(">=3.1", "3.0.9")
