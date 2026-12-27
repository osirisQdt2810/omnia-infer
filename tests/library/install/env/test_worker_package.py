"""``WorkerPackage``: one copy of our worker code a version, named by each engine's environment."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import omnia_infer
from omnia_infer.core.contracts.engine.launch import OUR_CODE_PTH, EngineEnv
from omnia_infer.library.install.env.worker_package import WorkerPackage

SOURCE = Path(omnia_infer.__file__).parent


def test_agents_of_one_machine_that_start_together_build_it_once(tmp_path, monkeypatch):
    build, built, together = WorkerPackage._build, [], threading.Barrier(4)

    def slowly(package, target):
        built.append(target)
        time.sleep(0.2)
        build(package, target)

    def ensure(_agent):
        together.wait()
        return WorkerPackage("9.9", SOURCE).ensure(tmp_path)

    monkeypatch.setattr(WorkerPackage, "_build", slowly)
    with ThreadPoolExecutor(4) as agents:
        copies = set(agents.map(ensure, range(4)))
    assert copies == {tmp_path / "worker-pkg" / "9.9"} and len(built) == 1
    assert (copies.pop() / "omnia_infer/engines/worker/__main__.py").is_file()


def test_a_copy_that_was_never_finished_is_built_again_and_other_versions_stay(tmp_path):
    begun = tmp_path / "worker-pkg" / "9.9" / "omnia_infer" / "gone.py"
    older = tmp_path / "worker-pkg" / "9.8" / ".complete"
    for left in (begun, older):
        left.parent.mkdir(parents=True)
        left.write_text("")
    env = EngineEnv(tmp_path / "env", tmp_path / "models")
    WorkerPackage("9.9", SOURCE).install_into(env, tmp_path)
    assert not begun.exists() and older.exists()
    assert (env.site_dir / OUR_CODE_PTH).read_text(encoding="utf-8") == str(begun.parents[1])
