"""``WorkerLaunch.portable``/``placed``: this machine's folders become tokens and another's come
back, in argv (``--flag=/path`` too), env values and library folders, the longest folder first;
nothing else is touched, and placing twice changes nothing."""

from __future__ import annotations

import pytest

from omnia_infer.core.contracts.engine.launch import HostPaths, WorkerLaunch

GATEWAY = HostPaths("/srv/omnia", "/srv/omnia/models")
NODE = HostPaths("/home/someone/.omnia-infer", "/data/weights")


def _launch():
    return WorkerLaunch(
        ("/srv/omnia/engines/vllm/env/bin/python", "-m", "vllm", "serve",
         "/srv/omnia/models/text/qwen", "--download-dir=/srv/omnia/models", "--port", "4100",
         "--api-key", "/srv/omnia-other"),
        {"HF_HOME": "/srv/omnia/models/hf", "PATH": "/usr/bin:/srv/omnia/bin",
         "HF_HUB_OFFLINE": "1"},
        library_dirs=("/srv/omnia/bin/cuda",), device_mib=2048)


def test_portable_turns_this_machines_folders_into_tokens():
    portable = _launch().portable(GATEWAY)
    assert portable.argv == (
        "${OMNIA_HOME}/engines/vllm/env/bin/python", "-m", "vllm", "serve",
        "${OMNIA_MODELS}/text/qwen", "--download-dir=${OMNIA_MODELS}", "--port", "4100",
        "--api-key", "/srv/omnia-other")
    assert portable.env == {"HF_HOME": "${OMNIA_MODELS}/hf", "PATH": "/usr/bin:${OMNIA_HOME}/bin",
                            "HF_HUB_OFFLINE": "1"}
    assert portable.library_dirs == ("${OMNIA_HOME}/bin/cuda",)
    assert (portable.device_mib, portable.health_path) == (2048, "/health")


def test_placed_puts_the_other_machines_folders_back():
    placed = _launch().portable(GATEWAY).placed(NODE)
    assert placed.argv[0] == "/home/someone/.omnia-infer/engines/vllm/env/bin/python"
    assert placed.argv[4:6] == ("/data/weights/text/qwen", "--download-dir=/data/weights")
    assert placed.env["PATH"] == "/usr/bin:/home/someone/.omnia-infer/bin"
    assert placed.library_dirs == ("/home/someone/.omnia-infer/bin/cuda",)


def test_a_round_trip_on_the_same_machine_is_the_launch():
    assert _launch().portable(GATEWAY).placed(GATEWAY) == _launch()


def test_placed_is_idempotent():
    once = _launch().portable(GATEWAY).placed(NODE)
    assert once.placed(NODE) == once and _launch().placed(NODE) == _launch()


@pytest.mark.parametrize("arg", ["/srv/omniax/models", "x/srv/omnia/models", "/srv/omnia.bak",
                                 "omnia", "/srv", "/srv/omnia old/llama-server",
                                 "/srv/omnia-2/x", "/srv/omnia@x"])
def test_a_folder_inside_another_word_is_left_alone(arg):
    assert WorkerLaunch((arg,)).portable(GATEWAY).argv == (arg,)


def test_a_trailing_separator_and_windows_paths():
    paths = HostPaths("C:\\omnia\\", "D:\\weights")
    launch = WorkerLaunch(("C:\\omnia\\engines\\x.exe", "--model=D:\\weights\\m.gguf"))
    portable = launch.portable(paths)
    assert portable.argv == ("${OMNIA_HOME}\\engines\\x.exe", "--model=${OMNIA_MODELS}\\m.gguf")
    assert portable.placed(paths) == WorkerLaunch(("C:\\omnia\\engines\\x.exe",
                                                   "--model=D:\\weights\\m.gguf"))
