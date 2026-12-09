"""``Workload``: the plan's own body without a shared prefix; with one, a long system prompt per
group, drawn in a fixed pseudo-random order, ahead of a user message unique to the request."""

from __future__ import annotations

import json

from omnia_infer.inference.bench.plan import BenchPlan
from omnia_infer.inference.bench.workload import Workload

URL = "http://127.0.0.1:8721"


def _plan(**kwargs) -> BenchPlan:
    return BenchPlan(URL, "qwen", max_tokens=8, **kwargs)


def _messages(workload: Workload, n: int) -> list[dict]:
    return json.loads(workload.body(n))["messages"]


def test_without_a_prefix_every_body_is_the_plans_own():
    plan = _plan()
    workload = Workload(plan)
    assert workload.body(1) == workload.body(-1) == plan.body()


def test_a_prefix_is_long_enough_the_same_in_a_group_and_different_across_groups():
    workload = Workload(_plan(shared_prefix=2000, prefix_groups=4))
    by_group: dict[int, str] = {}
    for n in range(40):
        system = _messages(workload, n)[0]
        assert system["role"] == "system" and len(system["content"]) >= 2000
        by_group.setdefault(workload.group(n), system["content"])
        assert by_group[workload.group(n)] == system["content"]
    starts = {content[:512] for content in by_group.values()}
    assert len(starts) == len(by_group) == 4


def test_the_body_keeps_the_plans_other_fields():
    plan = _plan(shared_prefix=600, ignore_eos=True)
    body = json.loads(Workload(plan).body(3))
    assert {k: v for k, v in body.items() if k != "messages"} == {
        k: v for k, v in json.loads(plan.body()).items() if k != "messages"}


def test_the_groups_are_drawn_the_same_every_run_not_in_turn_and_all_of_them():
    plan = _plan(shared_prefix=600, prefix_groups=2)
    draws = [Workload(plan).group(n) for n in range(1, 65)]
    assert draws == [Workload(plan).group(n) for n in range(1, 65)]
    assert draws != [n % 2 for n in range(1, 65)] and draws != [(n + 1) % 2 for n in range(1, 65)]
    many = Workload(_plan(shared_prefix=600, prefix_groups=24))
    assert {many.group(n) for n in range(1, 400)} == set(range(24))


def test_each_request_has_a_user_message_of_its_own():
    workload = Workload(_plan(shared_prefix=600, prefix_groups=1, prompt="Tell me"))
    assert _messages(workload, 7)[1] == {"role": "user", "content": "Tell me [7]"}
    assert len({workload.body(n) for n in range(-3, 20)}) == 23
