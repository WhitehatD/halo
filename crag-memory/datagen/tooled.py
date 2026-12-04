"""Rewrite the hand-counted date arithmetic of template traces as date-tool calls, results filled by the tool.

A template trace counts days month by month and resolves 'N days ago' in prose. With the tool on, each count
becomes one <date> line whose result the tool computes, so the model learns to call it instead of counting.
The system prompt gains datetool.RULE. Rows whose trace holds no date arithmetic are returned unchanged.

  python tooled.py --rows in.jsonl --out out.jsonl
"""

import argparse
import datetime as dt
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from datetool import CLOSE, OPEN, RULE, evaluate  # noqa: E402

_D = r"(\d{1,2} [A-Z][a-z]+ \d{4})"
_SPAN = re.compile(rf"Counting from {_D} to {_D}:\n(?:[^\n]*\n)*?That is (\d+) days\.")
_AGO = re.compile(rf"Today is {_D}\. Counting from {_D}:\n(?:[^\n]*\n)*?That is (\d+) days\.")
_BACK = re.compile(rf"\(({_D}|[^)]*?)\): ([^\n]*?) on {_D}\. \((?:The note counts|Counted) (\d+) days? back from "
                   r"(?:its own date|that day)\.\)")


def _iso(text: str) -> str:
    return dt.datetime.strptime(text, "%d %B %Y").date().isoformat()


def _call(expr: str) -> str:
    return f"{OPEN}{expr}{CLOSE} = {evaluate(expr)}"


def retool(trace: str) -> str:
    trace = _AGO.sub(lambda m: f"Today is {m.group(1)}.\n{_call(f'{_iso(m.group(1))} - {_iso(m.group(2))}')}\n"
                               f"That is {m.group(3)} days.", trace)
    trace = _SPAN.sub(lambda m: f"{_call(f'{_iso(m.group(2))} - {_iso(m.group(1))}')}\nThat is {m.group(3)} days.",
                      trace)

    def back(m: re.Match) -> str:
        note_day = m.group(1)
        if not re.fullmatch(_D, note_day):
            return m.group(0)
        return f"({note_day}): {m.group(3)} {int(m.group(5))} days before the note:\n{_call(f'{_iso(note_day)} - {m.group(5)} days')}"

    return _BACK.sub(back, trace)


def retool_row(row: dict) -> dict:
    msgs = row["messages"]
    if msgs[-1]["role"] != "assistant" or msgs[0]["role"] != "system":
        return row
    new = retool(msgs[-1]["content"])
    if OPEN not in new:
        return row
    out = dict(row)
    out["messages"] = [{**msgs[0], "content": msgs[0]["content"] + "\n" + RULE}, *msgs[1:-1],
                       {**msgs[-1], "content": new}]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    n = changed = 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for line in open(args.rows, encoding="utf-8"):
            row = json.loads(line)
            new = retool_row(row)
            changed += new is not row
            n += 1
            fh.write(json.dumps(new, ensure_ascii=False) + "\n")
    print(f"{changed} of {n} rows now call the date tool")


if __name__ == "__main__":
    main()
