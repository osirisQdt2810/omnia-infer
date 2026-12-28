"""``WorkerLaunch.shown_argv()``: the command line ``/admin/status`` shows, its secrets masked."""

from __future__ import annotations

import pytest

from omnia_infer.core.contracts.engine.launch import WorkerLaunch


def _shown(*argv: str) -> tuple[str, ...]:
    return WorkerLaunch(argv=argv).shown_argv()


@pytest.mark.parametrize("flag", ["--api-key", "--hf-token", "-hft", "--token"])
def test_the_value_after_a_secret_flag_is_masked(flag):
    assert _shown("serve", flag, "s3cret", "--port", "9000") == (
        "serve", flag, "***", "--port", "9000")


def test_the_equals_form_is_masked():
    assert _shown("serve", "--hf-token=s3cret") == ("serve", "--hf-token=***")


def test_two_secret_flags_in_a_row_show_neither_value():
    assert _shown("serve", "--api-key", "--token", "s3cret", "--port", "9000") == (
        "serve", "--api-key", "***", "***", "--port", "9000")


def test_a_trailing_secret_flag_with_no_value_stays_as_it_is():
    assert _shown("serve", "--api-key") == ("serve", "--api-key")


def test_a_flag_that_only_looks_alike_is_untouched():
    argv = ("serve", "--max-num-batched-tokens", "8192", "--tokenizer", "x")
    assert _shown(*argv) == argv


def test_an_argv_without_secrets_is_unchanged():
    argv = ("python", "-m", "vllm.entrypoints.cli.main", "serve", "/weights/q", "--port", "1")
    assert _shown(*argv) == argv
