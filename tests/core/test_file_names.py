"""``FileNames``: a text told without the folders of this machine's files, all else as it was: what
follows a path, web addresses, routes and relative paths."""

from __future__ import annotations

import time

import pytest

from omnia_infer.core.file_names import FileNames

GLIBC = "version `GLIBC_2.38' not found"


def _told(text: str, home: str = "") -> str:
    return FileNames(home).without_folders(text)


@pytest.mark.parametrize("text, told", [
    ("No such file or directory: '/Users/learner/My Models/vi/a b.onnx'",
     "No such file or directory: 'a b.onnx'"),
    (r"No such file or directory: 'C:\\Users\\learner\\a.onnx'",
     "No such file or directory: 'a.onnx'"),
    ('No such file or directory: "/srv/the learner\'s models/a.bin"',
     'No such file or directory: "a.bin"'),
    ("cannot copy '/a/b c.bin' to '/d/e f/g'", "cannot copy 'b c.bin' to 'g'"),
    ("cannot open '/a/b.onnx in /c/d", "cannot open 'b.onnx in d")])
def test_in_quotes_a_folder_is_called_what_it_likes(text, told):
    assert _told(text) == told


@pytest.mark.parametrize("text, told", [
    (r"cannot open C:\Users\Learner Two\AppData\Local\a.bin", "cannot open a.bin"),
    (r"cannot open D:\my old models\the good ones\a.bin", "cannot open a.bin"),
    ("cannot open C:/Users/Learner Two/models/a.bin", "cannot open a.bin"),
    (r"C:\Program Files (x86)\Some Tool 2\x.dll is missing", "x.dll is missing"),
    (r"\\server\share\my dir\a.bin is gone", "a.bin is gone"),
    ("voices.bin is not in /Users/learner/Library/Application Support/Anki2/models/kokoro: it "
     "should have been fetched", "voices.bin is not in kokoro: it should have been fetched"),
    ("/Volumes/External SSD/llm models/text/qwen/model.gguf: bad magic", "model.gguf: bad magic"),
    ("/Applications/Some Tool.app/Contents/MacOS/x failed", "x failed"),
    ("/srv/the learner's/a.bin", "a.bin")])
def test_a_folder_with_spaces_is_cut_whole(text, told):
    assert _told(text) == told


@pytest.mark.parametrize("text, told", [
    ("cannot open /a/b.bin in /c/d", "cannot open b.bin in d"),
    (r"cannot open C:\My Models\a.bin in D:\b c\d.bin or e", "cannot open a.bin in d.bin or e"),
    ("Load model from /Library/Application Support/a.onnx failed: not a model",
     "Load model from a.onnx failed: not a model"),
    ("cannot load /srv/models/a and/or b", "cannot load a and/or b"),
    ("cannot load /srv/models/a.onnx and/or b.onnx", "cannot load a.onnx and/or b.onnx"),
    ("cannot load /srv/voice for text/plain", "cannot load voice for text/plain"),
    ("/srv/models/x is missing onnx/model.onnx", "x is missing onnx/model.onnx"),
    ("/srv/models/x has no a.bin, see docs/voices/README",
     "x has no a.bin, see docs/voices/README"),
    ("read /srv/models/x. See Docs/Readme (or Docs/More)",
     "read x. See Docs/Readme (or Docs/More)"),
    ("read /srv/models/x (see Docs/Readme): I/O error", "read x (see Docs/Readme): I/O error"),
    ("/srv/models/x/ does not appear to have a file named config.json",
     "x/ does not appear to have a file named config.json")])
def test_the_sentence_after_a_path_stays(text, told):
    assert _told(text) == told


@pytest.mark.parametrize("text, told", [
    (f"/opt/bin/llama-server: /lib/x86_64-linux-gnu/libc.so.6: {GLIBC} (required by "
     "/opt/lib/libllama.so.1)",
     f"llama-server: libc.so.6: {GLIBC} (required by libllama.so.1)"),
    ('File "/opt/env/lib/python3.12/site-packages/torch/nn/module.py", line 12, in f',
     'File "module.py", line 12, in f'),
    ("--model=/srv/models/x --port 1", "--model=x --port 1"),
    ("see file:///srv/models/README", "see file:README"),
    ("PATH=/usr/local/bin:/usr/bin", "PATH=bin:bin"),
    (r"C:\a\x.dll;D:\b\y.dll", "x.dll;y.dll")])
def test_each_of_several_paths_is_told_by_its_name(text, told):
    assert _told(text) == told


@pytest.mark.parametrize("text", [
    "fetch https://example.org/a/b.onnx, ./here/c or ../d/e; and/or 1/2/3 of image/png",
    "connect to tcp://127.0.0.1:5557/a/b or ws://gateway/v1/realtime",
    "no route for POST /v1/images/generations",
    r"/a.bin, /data and C:\x.bin",
    "s/a/b/ on 28/12/2026, a / b / c"])
def test_what_names_no_folder_of_this_machine_is_left_alone(text):
    assert _told(text) == text


@pytest.mark.parametrize("home, text, told", [
    ("/home/learner", "cannot write to /home/learner (disk full)", "cannot write to ~ (disk full)"),
    ("/data/me", "/data/me: cannot write to /data/me.", "~: cannot write to ~."),
    ("/data/me", "/data/men/x and /data/me/y", "x and y"),
    ("/home/learner", "Checkout 'https://hub.example//home/learner/models/x/tree/main'",
     "Checkout 'https://hub.example/main'"),
    ("C:\\Users\\learner two", "C:\\Users\\learner two/.cache/x, c:/users/Learner Two is full",
     "x, ~ is full"),
    ("C:\\Users\\learner two", r"'C:\\Users\\learner two' is full", "'~' is full"),
    ("/root", "must be root, not /root", "must be root, not ~"),
    ("/home/learner", "cc -I/home/learner/env/include failed", "cc -I~/env/include failed"),
    ("/home/learner", "\x1b[36m/home/learner/app/x.py\x1b[0m", "\x1b[36m~/app/x.py\x1b[0m"),
    ("/", "/ is full, /a/b too", "/ is full, b too")])
def test_the_home_folder_does_not_name_its_user(home, text, told):
    assert _told(text, home) == told


def test_it_is_this_user_s_home_unless_another_is_given(monkeypatch):
    monkeypatch.setattr("os.path.expanduser", {"~": "/home/learner"}.get)
    assert FileNames().without_folders("no room in /home/learner") == "no room in ~"


@pytest.mark.parametrize("motif", ["/", "\\", "/a b", "\\a b c", "/A A", "~/", "'/a", "\"'/a b/",
                                   "/x a ", "(\\/'/", "\\~:"])
def test_a_long_text_takes_no_longer_than_its_length(motif):
    """A client's own words may be in it, and must not hold a worker up: 64 KB take some 15 ms, and
    took 11 s where each separator of a row began a search of its own."""
    began = time.perf_counter()
    _told(motif * (64 * 1024 // len(motif)), "/home/learner")
    assert time.perf_counter() - began < 2.0
