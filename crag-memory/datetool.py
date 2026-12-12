"""The date tool: exact calendar arithmetic a reader model calls inside its reasoning, as crag will run it.

The model writes `<date>EXPR</date>` and stops; the harness appends ` = RESULT` and a line break and lets it
continue, so a call and its result fill one line. EXPR is one of

  2023-03-01 - 2023-02-12      days between two dates   -> 17 days (2 weeks 3 days)
  2023-05-05 - 14 days         a date before or after   -> 2023-04-21 (Friday)
  2023-05-05 + 3 weeks         (days, weeks or months)
  2023-05-05                   the weekday of a date    -> Friday

Dates are YYYY-MM-DD; YYYY/MM/DD and '12 February 2023' are read too. An expression the tool cannot read returns
'error: ...', which the model sees and can correct.

  python datetool.py "2023-03-01 - 2023-02-12"
"""

import calendar
import datetime as dt
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

OPEN, CLOSE = "<date>", "</date>"
# The line a system prompt carries when the tool is on, word for word in training and at inference.
RULE = ("For any date arithmetic (days or weeks between two dates, a date some days before or after another, "
        "the weekday of a date), write it as <date>EXPR</date> on its own line, e.g. <date>2023-03-01 - 2023-02-12"
        "</date> or <date>2023-05-05 - 14 days</date>; the exact result is filled in after ' = '. Never count "
        "days by hand.")
MAX_CALLS = 8
MAX_RECOVERY_TOKENS = 256
_DATE = r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2} [A-Za-z]+,? \d{4})"
_SPAN = re.compile(rf"^{_DATE}\s*-\s*{_DATE}$")
_SHIFT = re.compile(rf"^{_DATE}\s*([+-])\s*(\d+)\s*(day|week|month|year)s?$", re.I)
_ONE = re.compile(rf"^{_DATE}$")
_CALL = re.compile(re.escape(OPEN) + r"(.*?)" + re.escape(CLOSE) + r"( = [^\n]*)?", re.S)
_TOOL_TAG = re.compile(r"</?date\b", re.I)
_PARTIAL_TOOL_TAG = re.compile(r"</?(?:d(?:a(?:t)?)?)?\s*$", re.I)
_ANSWER = re.compile(r"(?im)^[ \t]*(?:\*\*)?(?:final[ \t]+)?answer[ \t]*(?:\*\*)?[:：](?:\*\*)?[ \t]*")
_REASONING_MARKERS = (("<think>", "</think>"), ("[THINK]", "[/THINK]"), ("assistantanalysis", "assistantfinal"))


@dataclass(frozen=True)
class DateCompletion:
    text: str
    finish_reason: str
    stop_reason: str | int | None
    completion_tokens: int


@dataclass(frozen=True)
class DateReply:
    reply: str
    answer: str
    status: Literal["native", "recovered", "failed"]
    finish_reason: str
    date_calls: int
    completion_tokens: int
    recovery_reason: str | None = None
    recovery_completion_tokens: int = 0


def parse_date(text: str) -> dt.date:
    text = text.strip().replace(",", "")
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d %B %Y", "%d %b %Y"):
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    raise ValueError(f"cannot read date {text!r}; write YYYY-MM-DD")


def _months_and_days(lo: dt.date, hi: dt.date) -> tuple[int, int]:
    months = (hi.year - lo.year) * 12 + hi.month - lo.month
    if hi.day < lo.day:
        months -= 1
    anchor = _add_months(lo, months)
    return months, (hi - anchor).days


def _add_months(d: dt.date, n: int) -> dt.date:
    y, m = divmod(d.month - 1 + n, 12)
    year, month = d.year + y, m + 1
    return dt.date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def _evaluate(expr: str) -> tuple[str, tuple]:
    """Return the result and the operation identity used to detect repeated calls."""
    expr = " ".join(expr.split())
    invalid = ("invalid", expr.casefold())
    try:
        if m := _SPAN.match(expr):
            a, b = parse_date(m.group(1)), parse_date(m.group(2))
            days = (a - b).days
            lo, hi = sorted((a, b))
            months, rest = _months_and_days(lo, hi)
            sign = "-" if days < 0 else ""
            return (f"{sign}{abs(days)} days ({abs(days) // 7} weeks {abs(days) % 7} days; "
                    f"{months} months {rest} days)", ("span", a, b))
        if m := _SHIFT.match(expr):
            d, op, n, unit = parse_date(m.group(1)), m.group(2), int(m.group(3)), m.group(4).lower()
            n = n if op == "+" else -n
            out = (d + dt.timedelta(days=n) if unit == "day" else d + dt.timedelta(weeks=n) if unit == "week"
                   else _add_months(d, n if unit == "month" else 12 * n))
            return f"{out.isoformat()} ({out.strftime('%A')})", ("shift", d, out)
        if m := _ONE.match(expr):
            date = parse_date(m.group(1))
            return date.strftime("%A"), ("weekday", date)
    except (ValueError, OverflowError) as err:
        return f"error: {err}", invalid
    return "error: write 'DATE - DATE', 'DATE +/- N days|weeks|months' or 'DATE', with dates as YYYY-MM-DD", invalid


def evaluate(expr: str) -> str:
    """The result text for one expression, or 'error: ...'."""
    return _evaluate(expr)[0]


def with_rule(messages: list[dict], rule: str = RULE) -> list[dict]:
    """Add the rule once to the system prompt, creating a system prompt if needed."""
    if messages and messages[0]["role"] == "system":
        if rule in messages[0]["content"]:
            return messages
        return [{**messages[0], "content": messages[0]["content"] + "\n" + rule}, *messages[1:]]
    return [{"role": "system", "content": rule}, *messages]


def with_answer_prefix(prefix: str) -> str:
    """Append the recovery cue on its own line of the assistant turn."""
    prefix = prefix.rstrip()
    return f"{prefix}\nAnswer:" if prefix else "Answer:"


def fill(text: str) -> str:
    """Every call in a written trace with its true result, replacing the rest of the call's line."""
    return _CALL.sub(lambda m: f"{OPEN}{m.group(1)}{CLOSE} = {evaluate(m.group(1))}", text)


def run(complete, messages: list[dict]) -> tuple[str, int]:
    """Generate a reply, running each date call the model makes: (reply, calls).

    `complete(messages, prefix)` returns the model's continuation of an assistant turn that starts with `prefix`,
    stopping after the closing tag or at the end of the reply.
    """
    reply, calls = "", 0
    while True:
        part = complete(messages, reply)
        reply += part
        open_at = reply.rfind(OPEN)
        if calls >= MAX_CALLS or open_at < 0 or CLOSE in reply[open_at:] or not part:
            return reply, calls
        expr = reply[open_at + len(OPEN):]
        reply += f"{CLOSE} = {evaluate(expr)}\n"
        calls += 1


def _terminal_answer(text: str, prefix: str = "") -> str:
    for opening, closing in _REASONING_MARKERS:
        if closing in text:
            text = text.rsplit(closing, 1)[-1]
        elif prefix.rfind(opening) > prefix.rfind(closing):
            return ""
        if opening in text:
            return ""
    return _ANSWER.split(text)[-1].strip()


def run_without_dates(part: DateCompletion, max_tokens: int) -> DateReply:
    """Score a single completion with the same terminal-answer rules and no tool execution."""
    if type(part.completion_tokens) is not int or not 0 <= part.completion_tokens <= max_tokens:
        raise ValueError("invalid completion_tokens returned by the reader")
    finish_reason = part.finish_reason
    if finish_reason == "stop":
        if part.stop_reason is not None:
            finish_reason = "unexpected_stop"
        elif _TOOL_TAG.search(part.text):
            finish_reason = "invalid_tool_call"
        elif answer := _terminal_answer(part.text):
            return DateReply(part.text, answer, "native", "stop", 0, part.completion_tokens)
        else:
            finish_reason = "empty_answer"
    return DateReply(part.text, "", "failed", finish_reason, 0, part.completion_tokens)


def run_with_recovery(complete: Callable[[str, int, bool], DateCompletion], max_tokens: int) -> DateReply:
    """Run verified date calls and allow one tool-free answer within the same generation budget."""
    if max_tokens < 2:
        raise ValueError("max_tokens must allow at least one generation token and one recovery token")
    reserve = max(1, min(MAX_RECOVERY_TOKENS, max_tokens // 4))
    trace, unfinished, used = "", "", 0
    calls: set[tuple] = set()

    def generate(prefix: str, budget: int, tools_enabled: bool) -> DateCompletion:
        nonlocal used
        completion = complete(prefix, budget, tools_enabled)
        if type(completion.completion_tokens) is not int or not 0 <= completion.completion_tokens <= budget:
            raise ValueError("invalid completion_tokens returned by the reader")
        used += completion.completion_tokens
        return completion

    while True:
        budget = max_tokens - used - reserve
        if budget <= 0:
            recovery_reason = "length"
            break
        part = generate(trace, budget, True)
        unfinished = part.text
        if part.finish_reason == "length":
            recovery_reason = "length"
            break
        if part.finish_reason != "stop":
            return DateReply(trace + unfinished, "", "failed", part.finish_reason, len(calls), used)
        if part.stop_reason not in (None, CLOSE):
            return DateReply(trace + unfinished, "", "failed", "unexpected_stop", len(calls), used)
        if part.stop_reason is None and not _TOOL_TAG.search(part.text):
            answer = _terminal_answer(part.text, trace)
            if answer:
                return DateReply(trace + part.text, answer, "native", "stop", len(calls), used)
            return DateReply(trace + part.text, "", "failed", "empty_answer", len(calls), used)

        before, tag, expression = part.text.rstrip().rpartition(OPEN)
        if (part.stop_reason != CLOSE or not tag or not expression.endswith(CLOSE)
                or _TOOL_TAG.search(before) or _TOOL_TAG.search(expression[:-len(CLOSE)])):
            recovery_reason = "invalid_tool_call"
            break
        if len(calls) >= MAX_CALLS:
            recovery_reason = "call_limit"
            break
        result, key = _evaluate(expression[:-len(CLOSE)])
        if key in calls:
            recovery_reason = "duplicate_call"
            break
        calls.add(key)
        trace += f"{before}{OPEN}{expression} = {result}\n"
        unfinished = ""

    before_call = _TOOL_TAG.split(unfinished, maxsplit=1)[0]
    prefix = trace + _PARTIAL_TOOL_TAG.sub("", before_call)
    # The finish gets the rest of the budget (at least the reserve): a fixed cap would cut off verbose readers.
    recovered = generate(prefix, max_tokens - used, False)
    reply = (with_answer_prefix(trace + unfinished) + recovered.text).strip()
    finish_reason = recovered.finish_reason
    if finish_reason == "stop":
        if recovered.stop_reason is not None:
            finish_reason = "unexpected_stop"
        elif _TOOL_TAG.search(recovered.text):
            finish_reason = "invalid_tool_call"
        elif answer := _terminal_answer(recovered.text, prefix):
            return DateReply(reply, answer, "recovered", "stop", len(calls), used,
                             recovery_reason, recovered.completion_tokens)
        else:
            finish_reason = "empty_answer"
    return DateReply(reply, "", "failed", finish_reason, len(calls), used, recovery_reason, recovered.completion_tokens)


if __name__ == "__main__":
    print(evaluate(" ".join(sys.argv[1:])))  # noqa: T201 - command output
