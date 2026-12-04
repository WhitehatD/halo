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

OPEN, CLOSE = "<date>", "</date>"
# The line a system prompt carries when the tool is on, word for word in training and at inference.
RULE = ("For any date arithmetic (days or weeks between two dates, a date some days before or after another, "
        "the weekday of a date), write it as <date>EXPR</date> on its own line, e.g. <date>2023-03-01 - 2023-02-12"
        "</date> or <date>2023-05-05 - 14 days</date>; the exact result is filled in after ' = '. Never count "
        "days by hand.")
MAX_CALLS = 8
_DATE = r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2} [A-Za-z]+,? \d{4})"
_SPAN = re.compile(rf"^{_DATE}\s*-\s*{_DATE}$")
_SHIFT = re.compile(rf"^{_DATE}\s*([+-])\s*(\d+)\s*(day|week|month|year)s?$", re.I)
_ONE = re.compile(rf"^{_DATE}$")
_CALL = re.compile(re.escape(OPEN) + r"(.*?)" + re.escape(CLOSE) + r"( = [^\n]*)?", re.S)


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


def evaluate(expr: str) -> str:
    """The result text for one expression, or 'error: ...'."""
    expr = " ".join(expr.split())
    try:
        if m := _SPAN.match(expr):
            a, b = parse_date(m.group(1)), parse_date(m.group(2))
            days = (a - b).days
            lo, hi = sorted((a, b))
            months, rest = _months_and_days(lo, hi)
            sign = "-" if days < 0 else ""
            return (f"{sign}{abs(days)} days ({abs(days) // 7} weeks {abs(days) % 7} days; "
                    f"{months} months {rest} days)")
        if m := _SHIFT.match(expr):
            d, op, n, unit = parse_date(m.group(1)), m.group(2), int(m.group(3)), m.group(4).lower()
            n = n if op == "+" else -n
            out = (d + dt.timedelta(days=n) if unit == "day" else d + dt.timedelta(weeks=n) if unit == "week"
                   else _add_months(d, n if unit == "month" else 12 * n))
            return f"{out.isoformat()} ({out.strftime('%A')})"
        if m := _ONE.match(expr):
            return parse_date(m.group(1)).strftime("%A")
    except ValueError as err:
        return f"error: {err}"
    return "error: write 'DATE - DATE', 'DATE +/- N days|weeks|months' or 'DATE', with dates as YYYY-MM-DD"


def with_rule(messages: list[dict]) -> list[dict]:
    """The messages with RULE on the system prompt (added once; a system prompt is created when there is none)."""
    if messages and messages[0]["role"] == "system":
        if RULE in messages[0]["content"]:
            return messages
        return [{**messages[0], "content": messages[0]["content"] + "\n" + RULE}, *messages[1:]]
    return [{"role": "system", "content": RULE}, *messages]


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


if __name__ == "__main__":
    print(evaluate(" ".join(sys.argv[1:])))
