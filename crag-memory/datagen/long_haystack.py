"""Long-haystack memory items: transcript items padded with real, assistant-heavy chat sessions as distractors.

Real chat histories are long and mostly assistant text, with the user's facts in a few short user turns; the
transcript items are short and fact-dense. Padding each item with unrelated multi-turn chats (UltraChat) brings
it to that shape without touching the gold: distractor sessions get dates no evidence session uses, and the
trace already cites evidence by session date. Session headers are written in one of two date styles.

  python long_haystack.py --items tr.jsonl --chats ultrachat.jsonl --out long.jsonl --copies 2
"""

import argparse
import datetime as dt
import json
import random
import re

HEADER = re.compile(r"^### Session on (\d{1,2} \w+ \d{4})$", re.M)
PERSONAL = re.compile(r"\bI (spent|ran|finished|got back|moved|work|live|bought|paid|adopted|switched)\b", re.I)


def _parse(day: str) -> dt.date:
    return dt.datetime.strptime(day, "%d %B %Y").date()


def _header(day: dt.date, style: str, rng: random.Random) -> str:
    if style == "iso":
        return f"### Session on {day:%Y/%m/%d} ({day:%a}) {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}"
    return f"### Session on {day.day} {day:%B %Y}"


def _restyle(text: str, style: str) -> str:
    """Cite sessions in the same date style as the headers."""
    if style != "iso":
        return text
    return re.sub(r"the (\d{1,2} \w+ \d{4}) session", lambda m: f"the {_parse(m.group(1)):%Y/%m/%d} session", text)


def _chat_text(messages: list[dict]) -> str:
    return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages if m["role"] in ("user", "assistant"))


def pad(item: dict, chats: list[list[dict]], rng: random.Random, target_chars: int) -> dict | None:
    user = item["messages"][1]["content"]
    head, rest = user.split("\n", 1)
    memory, question = rest.rsplit("\n</memory>", 1)
    blocks = re.split(r"\n\n(?=### Session on )", memory.strip())
    sessions = []
    for b in blocks:
        m = HEADER.match(b.split("\n", 1)[0])
        if not m:
            return None
        sessions.append((_parse(m.group(1)), b.split("\n", 1)[1] if "\n" in b else ""))
    used = {d for d, _ in sessions}
    lo, hi = min(used) - dt.timedelta(days=60), max(used)
    size = sum(len(t) for _, t in sessions)
    while size < target_chars:
        chat = rng.choice(chats)
        day = lo + dt.timedelta(days=rng.randint(0, (hi - lo).days))
        if day in used:
            continue
        used.add(day)
        text = _chat_text(chat)
        sessions.append((day, text))
        size += len(text)
    style = rng.choice(("iso", "text"))
    sessions.sort(key=lambda s: s[0])
    body = "\n\n".join(f"{_header(d, style, rng)}\n{t}" for d, t in sessions)
    out = dict(item)
    out["messages"] = [item["messages"][0], {"role": "user", "content": f"{head}\n{body}\n</memory>{question}"}]
    out["messages"] += [{**m, "content": _restyle(m["content"], style)} for m in item["messages"][2:]]
    out["target"] = _restyle(item["target"], style)
    out["renderer"] = "transcript-long"
    out["n_notes"] = len(sessions)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True)
    parser.add_argument("--chats", required=True, help="jsonl rows with a 'messages' list (multi-turn chats)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--copies", type=int, default=1, help="padded variants per item")
    parser.add_argument("--min_chars", type=int, default=15000)
    parser.add_argument("--max_chars", type=int, default=45000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    chats = []
    for line in open(args.chats, encoding="utf-8"):
        msgs = json.loads(line)["messages"]
        if len(msgs) >= 4 and not any(PERSONAL.search(m["content"]) for m in msgs if m["role"] == "user"):
            chats.append(msgs)
    rng = random.Random(args.seed)
    n = 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for line in open(args.items, encoding="utf-8"):
            item = json.loads(line)
            for _ in range(args.copies):
                padded = pad(item, chats, rng, rng.randint(args.min_chars, args.max_chars))
                if padded:
                    fh.write(json.dumps(padded, ensure_ascii=False) + "\n")
                    n += 1
    print(n, "items from", len(chats), "distractor chats")


if __name__ == "__main__":
    main()
