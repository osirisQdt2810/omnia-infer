"""``scripts/ci/review_gate.py``, the PR pipeline's review gate, fed recorded GitHub API shapes.

The fixtures in ``tests/fixtures/review_gate/`` hold what the reviews, inline-comment and
issue-comment endpoints return in each case: a full review with a Minor or a Major comment, a
Major listed only in a review's body, a clean full review, only nitpicks, a rate-limit notice,
nothing yet (a timeout), and a review of an older commit only."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
FIXTURES = TESTS / "fixtures" / "review_gate"
#: Before every recorded comment: a notice written after this is "recent".
SINCE = datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)
HEAD = "4f2c9a1e8b7d6c5f4e3d2c1b0a9f8e7d6c5b4a39"


def _load_review_gate():
    """``scripts/ci/review_gate.py``, loaded by path -- a CI tool, not a package under src/."""
    path = TESTS.parent / "scripts" / "ci" / "review_gate.py"
    spec = importlib.util.spec_from_file_location("review_gate", path)
    module = importlib.util.module_from_spec(spec)
    # Registered first: a dataclass resolves its annotations through its module's entry.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GATE = _load_review_gate()


class Recorded:
    """One fixture: the head and the lists the endpoints returned; what the gate posts shows up."""

    def __init__(self, name: str) -> None:
        self.data = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
        self.head = self.data["head"]
        self.calls = 0
        self.posted: list[str] = []

    def reviews(self):
        self.calls += 1
        return self.data["reviews"]

    def review_comments(self):
        return self.data["review_comments"]

    def issue_comments(self):
        mine = [{"user": {"login": "github-actions[bot]"}, "body": b} for b in self.posted]
        return self.data["issue_comments"] + mine

    def post_comment(self, body):
        self.posted.append(body)


def reading(name: str, since=SINCE):
    pr = Recorded(name)
    return GATE.CodeRabbitReading(
        pr.head, pr.reviews(), pr.review_comments(), pr.issue_comments(), since)


class TestCodeRabbitsVerdict:
    def test_a_full_review_with_a_minor_blocks_and_lists_it(self):
        outcome = reading("full_review_minor").judge()
        assert outcome.verdict == GATE.BLOCKING
        (finding,) = outcome.findings
        assert (finding.severity, finding.title) == ("Minor", "Typo in the docstring.")
        assert finding.url.endswith("#discussion_r8105")

    def test_a_major_comment_blocks(self):
        assert reading("major_comment").judge().verdict == GATE.BLOCKING

    def test_a_clean_full_review_approves(self):
        assert reading("clean_full_review").judge().verdict == GATE.APPROVE

    def test_nitpicks_only_approve(self):
        outcome = reading("nitpick_only").judge()
        assert outcome.verdict == GATE.APPROVE and outcome.findings == ()

    def test_a_rate_limit_notice_falls_through(self):
        outcome = reading("rate_limit").judge()
        assert outcome is not None and not outcome.decided
        assert "Rate limit exceeded" in outcome.reason

    def test_nothing_yet_is_pending(self):
        assert reading("timeout").judge() is None

    def test_a_review_of_an_older_commit_is_ignored(self):
        assert reading("older_commit").judge() is None
        assert reading("older_commit").reviewed_before()

    def test_a_critical_label_blocks(self):
        pr = Recorded("major_comment")
        comment = dict(pr.review_comments()[0])
        comment["body"] = comment["body"].replace("🟠 Major", "🔴 Critical")
        outcome = GATE.CodeRabbitReading(pr.head, pr.reviews(), [comment], []).judge()
        assert [f.severity for f in outcome.findings] == ["Critical"]

    def test_an_old_limit_notice_not_naming_the_head_is_ignored(self):
        assert reading("rate_limit", since=None).judge() is None

    def test_a_heading_about_an_upgrade_is_not_a_limit_notice(self):
        walkthrough = {"user": {"login": "coderabbitai[bot]"}, "updated_at": "2026-12-10T15:20:00Z",
                       "body": "## Upgrade dependency\n\nBumps the paused worker.\n"}
        assert GATE.CodeRabbitReading(HEAD, [], [], [walkthrough], SINCE).judge() is None

    def test_a_major_listed_only_in_the_review_body_blocks(self):
        outcome = reading("outside_diff_major").judge()
        assert outcome.verdict == GATE.BLOCKING
        assert [(f.severity, f.title) for f in outcome.findings] == [
            ("Major", "The retry loop never gives up.")]

    def test_body_items_of_inline_comments_are_not_counted_twice(self):
        assert len(reading("full_review_minor").judge().findings) == 1


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def poll(api, time, sleep=None):
    return GATE.CodeRabbitPoller(api, api.head, clock=time.clock, sleep=sleep or time.sleep,
                                 now=lambda: SINCE)()


def requests(api) -> int:
    return sum("@coderabbitai full review" in body for body in api.posted)


class TestThePoller:
    def test_nothing_in_20_minutes_falls_through(self):
        time, api = FakeTime(), Recorded("timeout")
        outcome = poll(api, time)
        assert not outcome.decided and "within 20 min" in outcome.reason
        assert set(time.sleeps) == {30} and api.calls == 41

    def test_a_first_head_is_asked_for_only_after_the_grace(self):
        time, api = FakeTime(), Recorded("timeout")
        asked_at = []

        def sleep(seconds):
            if api.posted and not asked_at:
                asked_at.append(time.now)
            time.sleep(seconds)

        poll(api, time, sleep)
        assert asked_at == [GATE.FullReviewRequest.GRACE] and requests(api) == 1

    def test_a_later_head_is_asked_for_once_and_its_review_decides(self):
        time, api = FakeTime(), Recorded("older_commit")
        arrived = Recorded("full_review_minor")

        def sleep(seconds):
            assert requests(api) == 1
            time.sleep(seconds)
            if time.now >= 180:
                api.data = arrived.data

        assert poll(api, time, sleep).verdict == GATE.BLOCKING
        assert requests(api) == 1

    def test_a_second_run_on_the_same_head_does_not_ask_again(self):
        api = Recorded("older_commit")
        api.posted.append(GATE.FullReviewRequest(api.head).body())
        poll(api, FakeTime())
        assert requests(api) == 1

    def test_an_api_error_falls_through(self):
        class Broken(Recorded):
            def reviews(self):
                raise GATE.ApiError("HTTP 502")

        outcome = poll(Broken("timeout"), FakeTime())
        assert not outcome.decided and "HTTP 502" in outcome.reason


class TestTheChain:
    def reviewers(self, claude=False, coderabbit=None):
        found = GATE.ReviewChain.builtin(claude)
        found["coderabbit"] = lambda: coderabbit or GATE.Outcome.fall_through("timed out")
        return found

    def test_the_default_is_coderabbit_then_off(self):
        assert GATE.ReviewChain("").entries == ["coderabbit", "off"]

    def test_a_coderabbit_verdict_decides(self):
        result = GATE.ReviewChain("coderabbit,off").run(
            self.reviewers(coderabbit=GATE.Outcome(GATE.BLOCKING, "1 Major")))
        assert (result.verdict, result.source) == (GATE.BLOCKING, "coderabbit")

    def test_a_coderabbit_fall_through_reaches_off(self):
        result = GATE.ReviewChain(" CodeRabbit , off").run(self.reviewers())
        assert (result.verdict, result.source) == (GATE.APPROVE, "off")

    @pytest.mark.parametrize("chain", ["gemini,off", ",off", "nonsense,off"])
    def test_gemini_empty_and_unknown_entries_fall_through(self, chain):
        assert GATE.ReviewChain(chain).run(self.reviewers()).source == "off"

    def test_claude_defers_unless_switched_off(self):
        chain = GATE.ReviewChain("claude,off")
        assert chain.run(self.reviewers(claude=True)).verdict == GATE.DEFERRED
        assert chain.run(self.reviewers(claude=False)).source == "off"

    def test_nothing_deciding_is_blocking(self):
        result = GATE.ReviewChain("coderabbit,gemini").run(self.reviewers())
        assert (result.verdict, result.source) == (GATE.BLOCKING, "none")

    def test_the_report_names_verdict_source_and_findings(self):
        finding = GATE.Finding("Minor", "Typo.", "https://example.com/c/1", "a.py:3")
        chain = GATE.ReviewChain("coderabbit,off")
        result = chain.run({"coderabbit": lambda: GATE.Outcome(GATE.BLOCKING, "1 Minor",
                                                               (finding,))})
        text = GATE.GateReport(result, HEAD, chain.entries).markdown()
        assert "**Verdict:** BLOCKING · **Source:** `coderabbit` · head `4f2c9a1`" in text
        assert "- **Minor** `a.py:3`: [Typo.](https://example.com/c/1)" in text


class TestTheEntryPoint:
    @pytest.mark.parametrize("value, deferred", [("off", False), ("OFF", False), (" Off ", False),
                                                 ("", True), ("on", True)])
    def test_claude_review_off_is_case_insensitive(self, monkeypatch, tmp_path, value, deferred):
        output = tmp_path / "output"
        for name, setting in {"HEAD_SHA": HEAD, "REPO": "example/repo", "PR": "7",
                              "REVIEW_CHAIN": "claude,off", "CLAUDE_REVIEW": value,
                              "GITHUB_OUTPUT": str(output)}.items():
            monkeypatch.setenv(name, setting)
        monkeypatch.setattr(GATE.PullRequestApi, "upsert_report", lambda self, body: None)
        assert GATE.main() == 0
        assert ("verdict=DEFERRED" in output.read_text()) is deferred


class TestTheApi:
    def test_pages_back_to_back_are_flattened(self):
        pages = '[{"id": 1}]\n[{"id": 2}][]'
        assert GATE.PullRequestApi.flatten(pages) == [{"id": 1}, {"id": 2}]

    def test_garbage_is_an_api_error(self):
        with pytest.raises(GATE.ApiError):
            GATE.PullRequestApi.flatten("<html>502</html>")

    def test_the_report_comment_is_edited_in_place(self, monkeypatch):
        calls = []
        mine = {"id": 42, "user": {"login": "github-actions[bot]"},
                "body": "<!-- omnia-review-gate -->"}

        def gh(*args):
            calls.append(args)
            return json.dumps([mine]) if "--paginate" in args else "{}"

        monkeypatch.setattr(GATE.PullRequestApi, "_gh", staticmethod(gh))
        GATE.PullRequestApi("example/repo", 7).upsert_report("## Review gate\n")
        assert calls[-1][:3] == ("-X", "PATCH", "repos/example/repo/issues/comments/42")
