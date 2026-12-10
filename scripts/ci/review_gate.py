"""The PR pipeline's review gate: the repo variable ``REVIEW_CHAIN`` tried in order.

    python3 scripts/ci/review_gate.py

The same gate as Omnia's ``scripts/ci/review_gate/`` package, in one file (a CI tool, loaded by
path in the tests). The chain is a comma list such as ``coderabbit,off`` (empty:
:attr:`ReviewChain.DEFAULT`):

- ``claude``: the Claude review jobs decide (DEFERRED), when ``CLAUDE_REVIEW`` is not ``off``;
  when it is, the entry is unavailable and falls through;
- ``coderabbit``: CodeRabbit's FULL review of this head. The gate asks for it once per head
  (:class:`FullReviewRequest`) and waits up to 20 minutes (:class:`CodeRabbitPoller`):
  BLOCKING when the review has a Critical, Major or Minor finding, APPROVE when it has none
  (:class:`CodeRabbitReading`). It falls through ONLY when CodeRabbit is unavailable: no review
  of the head in 20 minutes, a rate/usage-limit notice, an API error;
- ``gemini``: not wired yet, always falls through;
- ``off``: APPROVE, no review.

An unknown or empty entry falls through. When every entry falls through the gate is BLOCKING
(fails closed), with the source ``none``.

Inputs come from the environment the workflow sets: ``REPO``, ``PR``, ``HEAD_SHA``,
``REVIEW_CHAIN``, ``CLAUDE_REVIEW`` and ``GH_TOKEN`` (for ``gh``). Writes ``verdict`` and
``source`` to ``$GITHUB_OUTPUT``, the report to ``$GITHUB_STEP_SUMMARY``, and posts it as the PR's
one gate comment, edited in place. Exits 1 on BLOCKING.

Stdlib only: CI runs it straight after checkout, before anything is installed.
"""

from __future__ import annotations

import html
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

APPROVE = "APPROVE"
BLOCKING = "BLOCKING"
#: The chain reached ``claude``: the Claude review job decides, the gate does not.
DEFERRED = "DEFERRED"


@dataclass(frozen=True)
class Finding:
    """One inline review comment marked Critical, Major or Minor."""

    severity: str
    title: str
    url: str
    #: ``path:line`` of the comment.
    where: str = ""

    def render(self) -> str:
        """Return the finding as one Markdown list item."""
        place = f" `{self.where}`" if self.where else ""
        return f"- **{self.severity}**{place}: [{self.title}]({self.url})"


@dataclass(frozen=True)
class Outcome:
    """One chain entry's answer: a verdict, or ``None`` to fall through to the next entry."""

    verdict: str | None
    reason: str
    #: The Critical/Major/Minor comments behind a BLOCKING verdict.
    findings: tuple[Finding, ...] = ()

    @classmethod
    def fall_through(cls, reason: str) -> Outcome:
        """Return the answer of an entry that could not decide."""
        return cls(None, reason)

    @property
    def decided(self) -> bool:
        """Whether this entry settled the gate (APPROVE, BLOCKING or DEFERRED)."""
        return self.verdict is not None


Item = dict[str, Any]


class ApiError(Exception):
    """A GitHub API call failed."""


class PullRequestApi:
    """The GitHub REST endpoints of one PR the gate needs."""

    MARKER = "<!-- omnia-review-gate -->"
    AUTHOR = "github-actions[bot]"

    def __init__(self, repo: str, number: int) -> None:
        self._repo = repo
        self._number = number

    def reviews(self) -> list[Item]:
        """Return the PR's reviews."""
        return self._list(f"pulls/{self._number}/reviews")

    def review_comments(self) -> list[Item]:
        """Return the PR's inline review comments."""
        return self._list(f"pulls/{self._number}/comments")

    def issue_comments(self) -> list[Item]:
        """Return the PR's conversation comments."""
        return self._list(f"issues/{self._number}/comments")

    def post_comment(self, body: str) -> None:
        """Post a conversation comment on the PR."""
        path = f"repos/{self._repo}/issues/{self._number}/comments"
        self._gh("-X", "POST", path, "-f", f"body={body}")

    def upsert_report(self, body: str) -> None:
        """Post the gate's report, or edit the one an earlier run posted."""
        body = f"{self.MARKER}\n{body}"
        existing = [
            c
            for c in self.issue_comments()
            if (c.get("user") or {}).get("login") == self.AUTHOR
            and self.MARKER in (c.get("body") or "")
        ]
        if existing:
            path = f"repos/{self._repo}/issues/comments/{existing[-1]['id']}"
            self._gh("-X", "PATCH", path, "-f", f"body={body}")
        else:
            self.post_comment(body)

    def _list(self, path: str) -> list[Item]:
        return self.flatten(self._gh("--paginate", f"repos/{self._repo}/{path}"))

    @staticmethod
    def flatten(text: str) -> list[Item]:
        """Return the items of ``gh api --paginate`` output: one JSON array per page."""
        decoder = json.JSONDecoder()
        items: list[Item] = []
        index = 0
        text = text.strip()
        try:
            while index < len(text):
                value: Any
                value, index = decoder.raw_decode(text, index)
                items.extend(value if isinstance(value, list) else [value])
                while index < len(text) and text[index].isspace():
                    index += 1
        except json.JSONDecodeError as error:
            raise ApiError(f"unreadable API output: {error}") from error
        return items

    @staticmethod
    def _gh(*args: str) -> str:
        try:
            done = subprocess.run(
                ["gh", "api", *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ApiError(str(error)) from error
        if done.returncode != 0:
            raise ApiError((done.stderr or done.stdout).strip()[:300] or "gh api failed")
        return done.stdout


class SeverityLabel:
    """Finds a blocking severity label (Critical, Major, Minor) in a finding's opening lines."""

    #: The severity right after its badge image (``</picture> Major**``), its emoji
    #: (``_🟠 Major_``) or a ``|`` label separator, or alone in bold (``** Major**``); never a
    #: bold title that merely starts with the word. Not ``\b`` after the word: ``_`` (italic)
    #: is a word character.
    PATTERN = re.compile(
        r"(?:</picture>\s*(Critical|Major|Minor)\s*\*\*)"
        r"|(?:(?:🔴|🟠|🟡|\|)\s*[_*]*\s*(Critical|Major|Minor)(?![a-z]))"
        r"|(?:\*\*\s*(Critical|Major|Minor)\s*\*\*)",
        re.IGNORECASE,
    )
    #: Only the opening lines carry the labels; the prose below may say "a major refactor".
    OPENING_LINES = 3

    @classmethod
    def blocking(cls, text: str) -> str:
        """Return ``Critical``, ``Major`` or ``Minor`` from ``text``'s opening lines; else empty."""
        opening = [line for line in text.splitlines() if line.strip()]
        for line in opening[: cls.OPENING_LINES]:
            found = cls.PATTERN.search(line)
            if found:
                return next(group for group in found.groups() if group).capitalize()
        return ""


class ReviewBody:
    """One review's body, read for the Critical, Major and Minor findings it alone carries."""

    BADGE = re.compile(
        r'alt="(Critical|Major|Minor)"[^\n]*?</sub>\s*\d+\s*</summary>(.*?)</details>',
        re.IGNORECASE | re.DOTALL,
    )
    ITEM = re.compile(r"<li>(.*?)</li>", re.DOTALL)
    #: Items found elsewhere (inline comments) or not findings on a line (design notes).
    SKIPPED = ("actionable-inline", "actionable-architecture-row")
    LINK = re.compile(r'<a href="([^"]+)">(.*?)</a>', re.DOTALL)
    TAG = re.compile(r"<[^>]+>")
    OUTSIDE_DIFF = re.compile(
        r"Outside diff range comments(.*?)(?=<summary>[^<]*(?:Nitpick|Review details)|\Z)",
        re.DOTALL,
    )
    BOLD = re.compile(r"\*\*(.+?)\*\*")

    def __init__(self, body: str, url: str) -> None:
        self._body = body
        self._url = url

    def findings(self) -> list[Finding]:
        """Return the blocking findings listed only in the body, in both layouts."""
        return self._badge_items() + self._outside_diff()

    def _badge_items(self) -> list[Finding]:
        found = []
        for severity, section in self.BADGE.findall(self._body):
            for item in self.ITEM.findall(section):
                if any(mark in item for mark in self.SKIPPED):
                    continue
                link = self.LINK.search(item)
                title = self._text(link[2] if link else item)
                url = html.unescape(link[1]) if link else self._url
                found.append(Finding(severity.capitalize(), title[:120], url))
        return found

    def _outside_diff(self) -> list[Finding]:
        section = self.OUTSIDE_DIFF.search(self._body)
        if section is None:
            return []
        found = []
        for line in section[1].splitlines():
            severity = SeverityLabel.blocking(line)
            if severity:
                bold = self.BOLD.search(line)
                title = bold[1] if bold else self._text(line)
                found.append(Finding(severity, title.strip()[:120], self._url))
        return found

    @classmethod
    def _text(cls, fragment: str) -> str:
        return " ".join(html.unescape(cls.TAG.sub("", fragment)).split())


class CodeRabbitReading:
    """CodeRabbit's output for one head commit, judged as APPROVE, BLOCKING or fall-through."""

    BOT = "coderabbitai[bot]"
    NOTHING_ACTIONABLE = "No actionable comments were generated"
    COVERED = re.compile(r'"coveredCommitId":"([0-9a-f]{40})"')
    #: A notice that CodeRabbit will not review (now). Matched only on callout lines (``>``),
    #: where CodeRabbit puts its notices (``> ## Rate limit exceeded``): a walkthrough's
    #: summary or a heading about a rate limiter or an upgrade must not read as one.
    LIMIT = re.compile(r"rate limit|review limit|usage limit|paused|upgrade", re.IGNORECASE)
    TITLE = re.compile(r"\*\*(.+?)\*\*")

    def __init__(
        self,
        head: str,
        reviews: list[Item],
        review_comments: list[Item],
        issue_comments: list[Item],
        since: datetime | None = None,
    ) -> None:
        self._head = head
        self._reviews = [r for r in reviews if self._by_bot(r)]
        self._inline = [c for c in review_comments if self._by_bot(c)]
        self._comments = [c for c in issue_comments if self._by_bot(c)]
        #: A limit notice counts when it names the head or was written after this.
        self._since = since

    def judge(self) -> Outcome | None:
        """Return the verdict for the head, a fall-through, or ``None`` while it is pending."""
        # A reply in a review thread is filed as a review of the current head with an empty
        # body: it reviews nothing, so only a review with a body counts.
        head_reviews = [
            r
            for r in self._reviews
            if r.get("commit_id") == self._head and (r.get("body") or "").strip()
        ]
        if head_reviews:
            findings = self._findings(head_reviews)
            if findings:
                reason = (
                    f"{len(findings)} Critical/Major/Minor finding(s) in the review of this head"
                )
                return Outcome(BLOCKING, reason, findings)
            return Outcome(APPROVE, "reviewed this head: no Critical, Major or Minor finding")
        if any(
            self._head in self.covered(c) and self.NOTHING_ACTIONABLE in c.get("body", "")
            for c in self._comments
        ):
            return Outcome(APPROVE, "no actionable comments were generated for this head")
        notice = self._limit_notice()
        if notice:
            return Outcome.fall_through(f"CodeRabbit is not reviewing: {notice}")
        return None

    def reviewed_before(self) -> bool:
        """Whether CodeRabbit reviewed an older commit of this PR (it will not auto-review)."""
        if any(r.get("commit_id") not in (None, self._head) for r in self._reviews):
            return True
        return any(sha != self._head for c in self._comments for sha in self.covered(c))

    @classmethod
    def covered(cls, comment: Item) -> list[str]:
        """Return the commits a walkthrough comment says its review covered."""
        return cls.COVERED.findall(comment.get("body") or "")

    def _findings(self, head_reviews: list[Item]) -> tuple[Finding, ...]:
        """Return the head reviews' blocking findings: inline comments, then body-only ones."""
        ids = {r.get("id") for r in head_reviews}
        found = []
        for comment in self._inline:
            if comment.get("in_reply_to_id") or comment.get("pull_request_review_id") not in ids:
                continue
            body = comment.get("body") or ""
            severity = SeverityLabel.blocking(body)
            if severity:
                line = comment.get("line") or comment.get("original_line") or ""
                found.append(
                    Finding(
                        severity,
                        self._title(body),
                        comment.get("html_url", ""),
                        f"{comment.get('path', '')}:{line}".rstrip(":"),
                    )
                )
        for review in head_reviews:
            body = ReviewBody(review.get("body") or "", review.get("html_url", ""))
            found += body.findings()
        return tuple(found)

    @classmethod
    def _title(cls, body: str) -> str:
        """Return the comment's title: its first line that is all bold, past the label line."""
        for line in body.splitlines():
            found = cls.TITLE.fullmatch(line.strip())
            if found and "<" not in found[1]:
                return found[1].strip()[:120]
        return "(untitled comment)"

    def _limit_notice(self) -> str:
        for comment in self._comments:
            body = comment.get("body") or ""
            if not (self._head in body or self._recent(comment)):
                continue
            for line in body.splitlines():
                text = line.strip()
                if text.startswith(">") and self.LIMIT.search(text):
                    return text.lstrip("#> ").strip()[:200]
        return ""

    def _recent(self, comment: Item) -> bool:
        stamp = comment.get("updated_at") or comment.get("created_at")
        if self._since is None or not stamp:
            return False
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")) >= self._since

    @classmethod
    def _by_bot(cls, item: Item) -> bool:
        return (item.get("user") or {}).get("login") == cls.BOT


class FullReviewRequest:
    """The gate's ``@coderabbitai full review`` comment for one head commit."""

    AUTHOR = "github-actions[bot]"
    COMMAND = "@coderabbitai full review"
    #: Seconds to wait for CodeRabbit's own review of a PR's first head before asking.
    GRACE = 5 * 60

    def __init__(self, head: str) -> None:
        self._head = head

    @property
    def marker(self) -> str:
        """Return the hidden line naming the head this request is for."""
        return f"<!-- omnia-review-gate full-review sha={self._head} -->"

    def body(self) -> str:
        """Return the comment that asks for the review."""
        return f"{self.COMMAND}\n\n{self.marker}\n"

    def posted(self, issue_comments: list[Item]) -> bool:
        """Whether the gate already asked for a full review of this head."""
        return any(
            (c.get("user") or {}).get("login") == self.AUTHOR
            and self.marker in (c.get("body") or "")
            for c in issue_comments
        )


class PullRequestReader(Protocol):
    """What the poller reads and posts on one PR; each call may raise :class:`ApiError`."""

    def reviews(self) -> list[Item]: ...

    def review_comments(self) -> list[Item]: ...

    def issue_comments(self) -> list[Item]: ...

    def post_comment(self, body: str) -> None: ...


class CodeRabbitPoller:
    """Polls one PR until CodeRabbit answers for ``head``, or gives up."""

    def __init__(
        self,
        api: PullRequestReader,
        head: str,
        timeout: float = 20 * 60,
        interval: float = 30,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._api = api
        self._head = head
        self._request = FullReviewRequest(head)
        self.timeout = timeout
        self.interval = interval
        self._clock = clock
        self._sleep = sleep
        self._now = now

    def __call__(self) -> Outcome:
        """Return CodeRabbit's verdict for the head, or a fall-through."""
        since = self._now()
        start = self._clock()
        asked = False
        while True:
            try:
                comments = self._api.issue_comments()
                reading = CodeRabbitReading(
                    self._head,
                    self._api.reviews(),
                    self._api.review_comments(),
                    comments,
                    since,
                )
                outcome = reading.judge()
                if outcome is not None:
                    return outcome
                waited = self._clock() - start
                if not (asked or self._request.posted(comments)) and (
                    reading.reviewed_before() or waited >= FullReviewRequest.GRACE
                ):
                    self._api.post_comment(self._request.body())
                    asked = True
            except ApiError as error:
                return Outcome.fall_through(f"GitHub API error: {error}")
            if waited >= self.timeout:
                minutes = round(self.timeout / 60)
                return Outcome.fall_through(
                    f"no CodeRabbit review of {self._head[:7]} within {minutes} min"
                )
            self._sleep(self.interval)


Reviewer = Callable[[], Outcome]


@dataclass(frozen=True)
class GateResult:
    """The gate's verdict, the entry that decided it, and what every tried entry answered."""

    verdict: str
    source: str
    outcome: Outcome
    #: ``(entry, outcome)`` for every entry tried, in order.
    trail: tuple[tuple[str, Outcome], ...]


class ReviewChain:
    """An ordered list of reviewer names, run against the reviewers available."""

    DEFAULT = "coderabbit,off"

    def __init__(self, text: str) -> None:
        self.entries = [entry.strip().lower() for entry in (text or self.DEFAULT).split(",")]

    @staticmethod
    def builtin(claude_enabled: bool) -> dict[str, Reviewer]:
        """Return the reviewers that need nothing from GitHub: ``claude``, ``gemini``, ``off``."""

        def claude() -> Outcome:
            if not claude_enabled:
                return Outcome.fall_through("CLAUDE_REVIEW is off")
            return Outcome(DEFERRED, "the Claude review jobs decide")

        return {
            "claude": claude,
            "gemini": lambda: Outcome.fall_through("Gemini review is not available yet"),
            "off": lambda: Outcome(APPROVE, "review switched off"),
        }

    def run(self, reviewers: Mapping[str, Reviewer]) -> GateResult:
        """Try each entry in order; return the first decision, or BLOCKING when none decided."""
        trail: list[tuple[str, Outcome]] = []
        for entry in self.entries:
            reviewer = reviewers.get(entry)
            if reviewer is None:
                outcome = Outcome.fall_through(f"unknown chain entry {entry!r}")
            else:
                outcome = reviewer()
            trail.append((entry or "(empty)", outcome))
            if outcome.decided:
                assert outcome.verdict is not None
                return GateResult(outcome.verdict, entry, outcome, tuple(trail))
        last = Outcome(BLOCKING, "no entry of the review chain could decide")
        return GateResult(BLOCKING, "none", last, tuple(trail))


class GateReport:
    """One run's result, rendered for the PR comment and ``$GITHUB_STEP_SUMMARY``."""

    def __init__(self, result: GateResult, head: str, chain: list[str]) -> None:
        self._result = result
        self._head = head
        self._chain = chain

    def markdown(self) -> str:
        """Return the report: verdict, source, why, the findings and the chain's trail."""
        result = self._result
        lines = [
            "## Review gate",
            "",
            f"**Verdict:** {result.verdict} · **Source:** `{result.source}`"
            f" · head `{self._head[:7]}` · chain `{','.join(self._chain)}`",
            "",
            result.outcome.reason,
        ]
        if result.outcome.findings:
            lines += ["", "### Critical / Major / Minor findings", ""]
            lines += [finding.render() for finding in result.outcome.findings]
        lines += ["", "<details><summary>Chain</summary>", ""]
        for entry, outcome in result.trail:
            answer = outcome.verdict or "fell through"
            lines.append(f"- `{entry}`: {answer} ({outcome.reason})")
        lines += ["", "</details>"]
        return "\n".join(lines) + "\n"


def _append(variable: str, text: str) -> None:
    path = os.environ.get(variable)
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)


def main() -> int:
    """Run the chain, publish the verdict; return the exit code."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    head = os.environ["HEAD_SHA"]
    api = PullRequestApi(os.environ["REPO"], int(os.environ["PR"]))
    chain = ReviewChain(os.environ.get("REVIEW_CHAIN", ""))
    # Case-insensitive, like the workflow's own `vars.CLAUDE_REVIEW != 'off'` job guards.
    claude_review = os.environ.get("CLAUDE_REVIEW", "").strip().lower()
    reviewers = ReviewChain.builtin(claude_review != "off")
    reviewers["coderabbit"] = CodeRabbitPoller(api, head)
    result = chain.run(reviewers)
    report = GateReport(result, head, chain.entries).markdown()
    print(report)
    _append("GITHUB_OUTPUT", f"verdict={result.verdict}\nsource={result.source}\n")
    _append("GITHUB_STEP_SUMMARY", report)
    try:
        api.upsert_report(report)
    except ApiError as error:
        print(f"::warning::could not post the gate comment: {error}")
    if result.verdict == BLOCKING:
        print(f"::error::Review gate: BLOCKING ({result.source}): {result.outcome.reason}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
