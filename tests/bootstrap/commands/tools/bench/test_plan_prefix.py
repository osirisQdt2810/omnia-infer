"""``BenchPlan``'s shared prefix: checked before anything is sent, and described."""

from __future__ import annotations

import pytest

from omnia_infer.bootstrap.commands.tools.bench.plan import BenchPlan

URL = "http://127.0.0.1:8721"


@pytest.mark.parametrize("change, said", [
    ({"shared_prefix": -1}, "the shared prefix is 0 characters or more"),
    ({"prefix_groups": 0}, "the prefix groups are 1 or more"),
    ({"prefix_groups": 3}, "prefix groups need a shared prefix"),
])
def test_what_cannot_be_run_is_a_value_error(change, said):
    with pytest.raises(ValueError, match=said):
        BenchPlan(URL, "qwen", **change)


def test_by_default_there_is_none_and_one_group():
    plan = BenchPlan(URL, "qwen")
    assert (plan.shared_prefix, plan.prefix_groups) == (0, 1)


def test_describe_says_both():
    described = BenchPlan(URL, "qwen", shared_prefix=6000, prefix_groups=24).describe()
    assert (described["shared_prefix"], described["prefix_groups"]) == (6000, 24)
