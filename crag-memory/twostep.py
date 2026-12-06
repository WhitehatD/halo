"""The two-pass reader: extract what each session says about the question, then answer from the extracts.

Pass 1 shows the model one session at a time with the question and asks for every statement in it that bears on the
question, after naming the question's topics. Pass 2 shows the dated extracts of all sessions and asks for the answer, with the date tool. Both
passes are the same model; this module only builds the prompts and parses the memory a reader prompt carries.
"""

import argparse
import json
import re

EXTRACT_SYSTEM = (
    "You read ONE session of a user's chat history and copy out what it says about the things a question names. "
    "Questions usually need several sessions, so a session that covers only one of the things still matters.\n"
    "Reply in exactly this form:\n"
    "Topics: <the 1 to 4 things the question itself names or asks for, separated by ';'>\n"
    "- <one statement from this session about one of those topics, close to the speaker's words, with every "
    "number, amount, "
    "name and date phrase in it>\n"
    "Write one '- ' line per statement about a topic, including ones mentioned only in passing; skip everything "
    "else (advice, recipes, background the assistant gives). Add the resolved date to any "
    "relative date ('yesterday', 'last Sunday', 'on March 19th') using the session date. Mark a statement that did "
    "not happen (cancelled, hypothetical, turned down) by saying so, and one said only by the assistant with "
    "'(assistant)'. If no topic appears in the session at all, write '- none' as the only line. Do not answer "
    "the question."
)
ANSWER_SYSTEM = (
    "You answer the user's question from extracts of their earlier sessions, each under its session date. The "
    "extracts list what each session says that bears on the question. Use only them.\n"
    "- Facts can be out of date. When two sessions disagree, the newer one holds, unless the question asks about "
    "an earlier date.\n"
    "- To count or total, list every distinct item with its session first, merging repeats of the same item, then "
    "count.\n"
    "- Something not done, hypothetical, or about another person does not count for the user.\n"
    "- If the extracts do not hold the answer, say so instead of guessing.\n"
    "Reason briefly, then end with one line 'Answer: ...'."
)
_SESSION = re.compile(r"^### Session on (.+)$", re.M)


def split_memory(messages: list[dict]) -> tuple[str, list[tuple[str, str]], str]:
    """(today, [(session date, session text)], question) from a reader prompt of either memory format."""
    system = messages[0]["content"] if messages[0]["role"] == "system" else ""
    user = messages[-1]["content"]
    m = re.search(r'today="([^"]+)"', user) or re.search(r"Current date:\s*(.+)", system + "\n" + user)
    today = m.group(1).strip() if m else ""
    body = user.split("<memory", 1)[1].split("</memory>", 1)[0]
    heads = list(_SESSION.finditer(body))
    sessions = [(h.group(1).strip(), body[h.end():heads[i + 1].start() if i + 1 < len(heads) else len(body)].strip())
                for i, h in enumerate(heads)]
    question = user.rsplit("Question:", 1)[1].strip()
    return today, sessions, question


def extract_messages(today: str, date: str, session: str, question: str) -> list[dict]:
    return [{"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": f"Today: {today}\n\n### Session on {date}\n{session}\n\nQuestion: {question}"}]


def _empty(extract: str) -> bool:
    lines = [ln.strip() for ln in extract.strip().splitlines() if ln.strip().startswith("-")]
    return not lines or all(ln.lower().strip("- .") in ("none", "") for ln in lines)


def answer_messages(today: str, extracts: list[tuple[str, str]], question: str) -> list[dict]:
    body = "\n\n".join(f"### Session on {date}\n{text.strip()}" for date, text in extracts
                       if not _empty(text)) or "(no session holds anything relevant)"
    return [{"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"Today: {today}\n\n<extracts>\n{body}\n</extracts>\n\nQuestion: {question}"}]


def main() -> None:
    """extract: reader rows -> one extraction row per session ({id}#{k}); answer: + extraction replies -> answer rows."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("mode", choices=["extract", "answer"])
    parser.add_argument("--prompts", required=True, help="reader rows {id, messages}")
    parser.add_argument("--extracts", help="extraction replies {id, reply} (answer mode)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.prompts, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    got = {}
    if args.mode == "answer":
        with open(args.extracts, encoding="utf-8") as fh:
            got = {r["id"]: r["reply"] for r in map(json.loads, fh)}
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            today, sessions, question = split_memory(row["messages"])
            if args.mode == "extract":
                out = [{"id": f"{row['id']}#{k}", "messages": extract_messages(today, d, s, question)}
                       for k, (d, s) in enumerate(sessions)]
            else:
                extracts = [(d, got.get(f"{row['id']}#{k}", "")) for k, (d, _) in enumerate(sessions)]
                out = [{"id": row["id"], "messages": answer_messages(today, extracts, question)}]
            for o in out:
                fh.write(json.dumps(o, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
