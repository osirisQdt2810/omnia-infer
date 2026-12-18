"""Concurrency rule (C1, docs/architecture.md section 6.13): one asyncio loop per process on the
hot path, and no threads there. The gateway's request path and its control loops (the API, the
services, serving, the agents, and the side listener the nodes and a node's proxy are served
on) never import a thread or process pool; a blocking native or OS
call leaves the loop through ``asyncio.to_thread`` alone, which this allows. What runs in a
worker's own process (``workers/``) and the gateway's thread-safe metric lock are not the hot
path.

The check is a function over a :class:`~tests.architecture.source_tree.SourceTree`; it is run
once on the real tree and once on a synthetic tree with a planted violation, which it must
report.
"""

from __future__ import annotations

from tests.architecture.source_tree import SourceTree, synthetic_tree

TREE = SourceTree()
#: The hot path and the control loops: one event loop each, no threads.
ONE_LOOP = ("server/api/", "server/services/", "inference/serving/", "inference/agents/",
            "inference/bench/", "server/bootstrap/listener.py", "server/bootstrap/gateway/",
            "server/bootstrap/gateway_workers/", "server/bootstrap/commands/node/gateway.py")
#: Modules that start threads or pools of their own.
THREADED = frozenset({"threading", "_thread", "concurrent", "multiprocessing"})
#: The one exception, and why: CPU-bound Python (rendering a chat template, tokenising) goes to
#: processes of its own, never to a thread (§6.13 rule 3, D31). Nothing else on the hot path
#: may join it.
EXCEPTIONS = {"inference/serving/prompts/pool.py": "§6.13 rule 3, D31: the tokenizer lanes, "
                                                   "a spawn process pool"}


def threads_on_the_loop(tree: SourceTree) -> list[str]:
    return [f"{m.rel}: imports {imp.targets[0]}; the hot path runs on one loop "
            "(asyncio.to_thread for a blocking call)"
            for m in tree.modules if m.rel.as_posix().startswith(ONE_LOOP)
            and m.rel.as_posix() not in EXCEPTIONS
            for imp in m.imports if imp.top in THREADED]


def test_the_hot_path_starts_no_thread():
    assert threads_on_the_loop(TREE) == []


def test_the_check_reports_a_planted_thread(tmp_path):
    tree = synthetic_tree(tmp_path, {
        "__init__.py": "", "server/__init__.py": "", "server/api/__init__.py": "",
        "server/api/x.py": "import threading\n",
        "inference/__init__.py": "", "inference/serving/__init__.py": "",
        "inference/serving/y.py": "def f():\n    from concurrent.futures import "
                                  "ThreadPoolExecutor\n",
        "inference/serving/z.py": "import asyncio\nasync def f():\n"
                                  "    await asyncio.to_thread(print)\n",
        "workers/__init__.py": "", "workers/w.py": "import threading\n",
        "inference/serving/prompts/__init__.py": "",
        "inference/serving/prompts/pool.py": "def f():\n    import multiprocessing\n",
        "inference/serving/prompts/keyer.py": "import concurrent.futures\n"})
    assert len(threads_on_the_loop(tree)) == 3


def test_the_exception_is_one_module_with_its_reason():
    assert list(EXCEPTIONS) == ["inference/serving/prompts/pool.py"]
    assert all(reason for reason in EXCEPTIONS.values())
