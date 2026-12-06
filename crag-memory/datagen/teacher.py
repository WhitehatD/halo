"""Teacher-written reasoning traces for prompts with a known gold answer, kept only when they grade correct.

With --date_tool the teacher writes date arithmetic as date-tool calls with its own result after ' = '; the trace
is kept only when every such result equals the tool's and the answer grades correct, so a kept trace never
carries arithmetic the tool would not produce.

  python teacher.py --prompts p.jsonl --gold g.jsonl --out traces.jsonl [--date_tool] [--limit N]
"""

import argparse
import json
import os
import pathlib
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "eval"))
from datetool import CLOSE, OPEN, RULE, evaluate  # noqa: E402
from grade import grade  # noqa: E402
from openai_chat import chat, no_thinking  # noqa: E402

STYLE = ("\nWrite your reasoning for the user to read: list each session or note you use on its own line with its "
         "date and what it says that matters, resolve relative dates from that session's date, do any arithmetic "
         "one step at a time, then end with 'Answer: <answer>'. Keep it short.")
TOOL_STYLE = (" Write each date call with its result yourself, as <date>EXPR</date> = RESULT, on its own line; "
              "RESULT for two dates is 'N days', for a shifted date 'YYYY-MM-DD'.")
_CALL = re.compile(re.escape(OPEN) + r"(.*?)" + re.escape(CLOSE) + r" = ([^\n]*)")


def _first_value(text: str) -> str:
    m = re.match(r"\s*(-?\d+ days|\d{4}-\d{2}-\d{2}|[A-Z][a-z]+day)", text)
    return m.group(1) if m else text.strip()


def checked_trace(reply: str) -> str | None:
    """The trace with every call's result written by the tool, or None when the teacher's own result was wrong."""
    for m in _CALL.finditer(reply):
        if _first_value(m.group(2)) != _first_value(evaluate(m.group(1))):
            return None
    return _CALL.sub(lambda m: f"{OPEN}{m.group(1)}{CLOSE} = {evaluate(m.group(1))}", reply)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, help="rows {id, messages: [system, user]}")
    parser.add_argument("--gold", required=True, help="rows {id, gold, source}")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--base_url", default="https://api.tokenfactory.nebius.com/v1")
    parser.add_argument("--api_key_env", default="NEBIUS_API_KEY")
    parser.add_argument("--date_tool", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--thinking", action="store_true",
                        help="leave the teacher's thinking on; only its visible reply becomes the trace")
    args = parser.parse_args()
    prompts = [json.loads(line) for line in open(args.prompts, encoding="utf-8")][: args.limit]
    gold = {r["id"]: r for r in map(json.loads, open(args.gold, encoding="utf-8"))}
    key = os.environ[args.api_key_env]
    tool_rule = "\n" + RULE if args.date_tool else ""

    def one(row: dict) -> tuple[dict | None, str]:
        system, user = row["messages"][0], row["messages"][1]
        msgs = [{"role": "system", "content": system["content"] + tool_rule + STYLE + (TOOL_STYLE if tool_rule else "")},
                user]
        try:
            reply, _ = chat(args.base_url, args.model, msgs, key, max_tokens=12000 if args.thinking else 6000,
                            extra=None if args.thinking else no_thinking(args.base_url))
        except Exception as err:  # noqa: BLE001 - one failed call must not stop the batch
            return None, f"error {str(err)[:80]}"
        reply = reply.strip()
        if args.date_tool:
            reply = checked_trace(reply)
            if reply is None:
                return None, "wrong date result"
        g = gold[row["id"]]
        if not reply or not grade(reply, g["gold"]):
            return None, "wrong answer"
        used_tool = args.date_tool and OPEN in reply
        kept = {"messages": [{**system, "content": system["content"] + (tool_rule if used_tool else "")}, user,
                             {"role": "assistant", "content": reply}],
                "source": "teacher-" + str(g.get("source"))}
        return kept, "kept-tool" if used_tool else "kept"

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(one, prompts))
    counts: dict[str, int] = {}
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for row, why in results:
            counts[why.split(" ")[0] if why.startswith("error") else why] = counts.get(why, 0) + 1
            if row:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
