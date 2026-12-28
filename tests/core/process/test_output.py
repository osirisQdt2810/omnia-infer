"""What a failed process said, cut down to the lines that say why, and masked; and one model's
log: each run under its own header, and a failure reports its own run only."""

from __future__ import annotations

import pytest

from omnia_infer.core.process import FailureOutput, RunLog

#: What llama.cpp's prebuilt CUDA build printed on Ubuntu 22.04, as the gateway's user saw it.
LOADER = """\
/home/someone/omnia-infer/bin/llama.cpp/b12977-cuda/llama-b12977/llama-server: \
/lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found (required by \
/home/someone/omnia-infer/bin/llama.cpp/b12977-cuda/llama-b12977/libllama.so.1)
llama-server: /lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.32' not found
"""


def test_the_loaders_lines_are_kept_without_the_folders_of_the_files():
    assert FailureOutput(LOADER, home="/home/someone").lines() == [
        "llama-server: libc.so.6: version `GLIBC_2.38' not found (required by libllama.so.1)",
        "llama-server: libstdc++.so.6: version `GLIBCXX_3.4.32' not found"]


def test_the_home_folder_itself_is_a_tilde():
    text = "error: cannot write to /home/someone (disk full)"
    assert FailureOutput(text, home="/home/someone").lines() == [
        "error: cannot write to ~ (disk full)"]


def test_an_old_runtime_is_recognised():
    assert FailureOutput(LOADER).runtime_too_old
    assert not FailureOutput("CUDA error: out of memory").runtime_too_old


def test_the_telling_lines_win_over_the_chatter_after_them():
    text = "loading model\nerror: failed to open model.gguf\nmain: exiting\nbye\n"
    assert FailureOutput(text, home="").lines() == ["error: failed to open model.gguf"]


def test_with_no_telling_line_the_last_lines_are_kept():
    text = "\n".join(f"line {i}" for i in range(10))
    assert FailureOutput(text, home="").lines(limit=2) == ["line 8", "line 9"]


def test_nothing_said_is_an_empty_summary():
    assert FailureOutput("\n\n", home="").summary() == ""


def test_tokens_and_keys_are_masked():
    token = "omnia-" + "Ab1" * 14
    text = (f"error: Authorization: Bearer {token}\n"
            f"failed: api_key=sk-{'x' * 30} hf_{'Q' * 30} and a random {'aZ9' * 12}\n")
    said = FailureOutput(text, home="").summary()
    assert token not in said and "sk-" not in said and "hf_" not in said
    assert "aZ9aZ9" not in said and "***" in said


def test_file_names_and_digests_are_not_taken_for_tokens():
    name = "cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64"
    digest = "894a5a682bf6dd95782b2f3225da8eb042ec99dc1d934b0d6d8ac1088a2b9ef9"
    said = FailureOutput(f"error: {name}/libcudart.so.12 {digest}", home="").summary()
    assert name in said and digest in said


def test_only_this_runs_lines_are_read_from_a_log(tmp_path):
    log = tmp_path / "m.log"
    log.write_bytes(b"=== m on cpu ===\nerror: an earlier run's failure\n=== m on cpu ===\n")
    offset = log.stat().st_size
    with open(log, "ab") as out:
        out.write(LOADER.encode())
    lines = FailureOutput.from_log(log, offset).lines()
    assert len(lines) == 2 and not any("earlier" in line for line in lines)


def test_a_missing_log_says_nothing(tmp_path):
    assert FailureOutput.from_log(tmp_path / "none.log").summary() == ""


def test_a_failure_reports_the_lines_of_its_own_run(tmp_path):
    log = RunLog(tmp_path / "logs", "m")
    with log.run("cpu:0") as out:
        out.write(b"error: an earlier run failed\n")
    with log.run("cpu:0") as out:
        out.write(b"error: this run failed\n")
    assert log.failure().lines() == ["error: this run failed"]
    assert log.path.read_text().count("=== m on cpu:0 at ") == 2


@pytest.mark.parametrize("said", [
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
    "torch.cuda.OutOfMemoryError: CUDA out of memory.",
    "RuntimeError: CUDA error: out of memory",
    "ValueError: Free memory on device (3.1/23.6 GiB) on startup is less than desired GPU memory "
    "utilization (0.9, 21.2 GiB).",
    "ValueError: No available memory for the cache blocks. Try increasing "
    "`gpu_memory_utilization` when initializing the engine.",
    "libc++abi: terminating due to uncaught exception of type std::runtime_error: [METAL] "
    "Command buffer execution failed: Insufficient Memory "
    "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)",
    "RuntimeError: [metal::malloc] Attempting to allocate 21474836480 bytes which is greater "
    "than the maximum allowed buffer size of 17179869184 bytes.",
])
def test_running_out_of_gpu_memory_is_recognised(said):
    assert FailureOutput(f"INFO loading\n{said}\n", home="").out_of_device_memory


def test_another_failure_is_not_taken_for_running_out_of_memory():
    assert not FailureOutput("OSError: model.safetensors not found\n", home="").out_of_device_memory
