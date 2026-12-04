"""Synthesis questions over a long personal memory: what a matter is about, how it changed, who the user is, where
things stand, a briefing before meeting someone. Answers are pieced together from many notes, not read off one.

A writer invents a memory with several matters that run over months, and for each question the key points a
correct answer holds and the wrong claims a careless reader would make (stale values, another person's facts).
A teacher answers blind; a judge with the notes checks the answer against those points. Training rows keep only
answers that hold most key points, make no wrong claim and invent nothing; --eval keeps every question with its
rubric instead, for scoring any model the same way.

  python genie.py --start 0 --worlds 300 --out genie.jsonl --cache_dir genie-cache
  python genie.py --start 990000 --worlds 40 --out genie-eval.jsonl --eval
"""

import argparse
import json
import math
import os
import pathlib
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from build import SYSTEM_PROMPT  # noqa: E402
from crag_render import render_block  # noqa: E402
from openai_chat import chat, no_thinking  # noqa: E402
from openworld import CODING_DOMAINS, expand_notes, memory_block, parse_json  # noqa: E402

MATTERS = (
    "a dispute with a landlord over service costs that ends in a settlement",
    "a falling-out with a co-founder that turns into a legal claim",
    "a startup that changes direction three or four times",
    "a job hunt with recruiters, interviews and offers",
    "a freelance client whose scope and payments keep changing",
    "a move to another country, with housing, registration and banks",
    "a health problem seen by several doctors before a diagnosis",
    "caring for a parent as their needs grow",
    "a thesis with a supervisor, deadlines and rewrites",
    "an open-source project and its maintainers' disagreements",
    "an insurance claim after an accident, with appeals",
    "a visa or residence permit application",
    "a side business selling online, from first sale to scaling",
    "a band or creative project with members joining and leaving",
    "planning a wedding with a changing budget and guest list",
    "buying a house, from viewings to the notary",
    "a friendship strained by a loan that was not repaid",
    "a team at work through a reorganisation",
    "a grant or investor pitch that is rejected, revised and resubmitted",
    "a renovation with a contractor who overruns",
)
KINDS = (
    "how a matter changed over time (three or more phases): the phases in order, each with its date",
    "what a matter is about, where no single note says it outright and it has to be pieced together from several "
    "notes that each name only a part (an amount, a place, a counterpart, a document)",
    "who the user is: a short profile from what the memory says about their work, places, people and preferences",
    "where a matter with many updates stands now, including what is still open",
    "why a matter ended the way it did: the chain of causes across notes",
    "a briefing before meeting or contacting a named person: the history with them, what is owed or pending, and "
    "what to watch for",
    "what is still unresolved across the whole memory, with the dates things are due",
    "a question about a matter the memory covers only in part: the answer gives that part and says what is missing",
)
WRITER = (
    "You invent a realistic long-term memory for a personal AI assistant: the notes it saved about one user over "
    "many conversations, and synthesis questions the user might later ask with a rubric for the answer.\n"
    "Notes: id (1, 2, ...), date (YYYY-MM-DD, in order), subject (dotted key; the matter's first word as prefix, "
    "e.g. 'flat.service-costs'), headline (one line saying what the note decides or finds) and story (2 to 6 "
    "sentences, specific: amounts, dates, names, places, document names). Each matter runs over many notes and "
    "changes: amounts revised, plans reversed, people replaced. A note often names only part of a matter (an "
    "amount, a counterpart, a hearing date) without restating what it is about. Add notes on unrelated small "
    "things, and facts about other people that must not be mixed up with the user's.\n"
    "Questions: one per kind listed, in the user's own casual words (e.g. 'what's the deal with Marta?', 'how did "
    "the shop thing evolve?', 'who am I?'). For each give key_points: 3 to 6 facts a correct answer states, each "
    "with the note ids it comes from, newest values only unless the question asks for the history; and wrong: 2 "
    "to 4 claims a careless reader would make (a replaced value, another person's fact, a cancelled plan as done).\n"
    'Reply with JSON only: {"user": "First Last", "today": "YYYY-MM-DD", "notes": [{"id": 1, "date": "...", '
    '"subject": "...", "headline": "...", "story": "..."}], "questions": [{"kind": "...", "question": "...", '
    '"key_points": [{"point": "...", "notes": [ids]}], "wrong": ["..."]}]}'
)
STYLE = (
    "\nWhen the question asks what something is about, how it went, where it stands, who someone is or for a "
    "briefing, piece the answer together from what the notes say and imply, even when no note says it outright. "
    "First list the notes you use on their own lines as '- #id (date): what it adds', in date order. Then end with "
    "'Answer:' and the answer in 2 to 6 sentences on that line, newest facts first where they replaced older ones. "
    "Answer 'unknown' only when no note bears on the question; when the notes cover part of it, answer that part "
    "and say what is missing."
)
JUDGE = (
    "You check an answer to a question about a memory against a rubric. You get the memory's notes, the "
    "question, the key points a correct answer states, wrong claims, and the answer. Count a key point as covered "
    "when the answer states it or something equivalent (paraphrase is fine, a stale or vaguer value is not). A "
    "wrong claim counts when the answer makes it. 'invented' is true when the answer states a specific fact "
    "(amount, date, name, outcome) that no note supports.\n"
    'Reply with JSON only: {"covered": [indices of key points, from 0], "wrong": [indices of wrong claims, '
    'from 0], "invented": true|false}'
)


def judge(judge_model: dict, block: str, question: dict, answer: str, seed: int) -> dict | None:
    """The rubric verdict for one answer: covered and wrong indices, invented flag and a pass bit; None if unreadable."""
    points = "\n".join(f"{i}. {p['point']}" for i, p in enumerate(question["key_points"]))
    wrong = "\n".join(f"{i}. {w}" for i, w in enumerate(question["wrong"]))
    user = f"{block}\n\nQuestion: {question['question']}\n\nKey points:\n{points}\n\nWrong claims:\n{wrong}\n\nAnswer:\n{answer}"
    reply, _ = chat(judge_model["base_url"], judge_model["model"],
                    [{"role": "system", "content": JUDGE}, {"role": "user", "content": user}], judge_model["key"],
                    max_tokens=800, seed=seed, extra=no_thinking(judge_model["base_url"]))
    v = parse_json(reply)
    if not v or not isinstance(v.get("covered"), list):
        return None
    n = len(question["key_points"])
    covered = sorted({i for i in v["covered"] if isinstance(i, int) and 0 <= i < n})
    wrong_hit = sorted({i for i in v.get("wrong", []) if isinstance(i, int) and 0 <= i < len(question["wrong"])})
    invented = bool(v.get("invented"))
    return {"covered": covered, "wrong": wrong_hit, "invented": invented, "coverage": len(covered) / n,
            "pass": len(covered) >= math.ceil(0.75 * n) and not wrong_hit and not invented}


def _valid(q: dict) -> bool:
    return (isinstance(q, dict) and isinstance(q.get("question"), str) and isinstance(q.get("wrong"), list)
            and isinstance(q.get("key_points"), list) and len(q["key_points"]) >= 2
            and all(isinstance(p, dict) and p.get("point") for p in q["key_points"]))


def build_world(seed: int, writer: dict, teacher: dict, cache_dir: pathlib.Path | None, keep_all: bool) -> list[dict]:
    cache = cache_dir / f"genie-{seed}.json" if cache_dir else None
    if cache and cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))["items"]
    rng = random.Random(f"genie:{seed}")
    matters = rng.sample(MATTERS, rng.randint(2, 4)) + rng.sample(CODING_DOMAINS, rng.randint(0, 1))
    start = f"20{rng.randint(23, 27)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    brief = (f"Matters: {'; '.join(matters)}.\nThe conversations start on {start} and span {rng.randint(3, 12)} "
             f"months; {rng.randint(28, 45)} notes.\nQuestion kinds, one question each:\n"
             + "\n".join(f"- {k}" for k in KINDS))
    reply, _ = chat(writer["base_url"], writer["model"],
                    [{"role": "system", "content": WRITER}, {"role": "user", "content": brief}], writer["key"],
                    max_tokens=24000, temperature=0.9, seed=seed, extra=no_thinking(writer["base_url"]))
    world = parse_json(reply) or {}
    notes = [n for n in world.get("notes") or [] if isinstance(n, dict) and {"id", "date", "headline", "story"} <= n.keys()]
    stats = {"seed": seed, "matters": matters, "asked": 0, "kept": 0, "failed": []}
    items = []
    if notes and world.get("questions"):
        for n in notes:
            n.setdefault("subject", "note")
        if rng.random() < 0.5:
            expand_notes(notes, writer, seed)
        world["notes"] = notes
        crag = rng.random() < 0.7
        block = render_block(world, rng) if crag else memory_block(world, notes)
        for qi, q in enumerate(world["questions"]):
            if not _valid(q):
                continue
            stats["asked"] += 1
            user = f"{block}\n\nQuestion: {q['question']}"
            item = {"id": f"genie-{seed}-{qi}", "seed": seed, "qtype": "genie:" + str(q.get("kind", ""))[:40],
                    "question": q["question"], "key_points": q["key_points"], "wrong": q["wrong"],
                    "renderer": "crag-block" if crag else "openworld",
                    "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]}
            if keep_all:
                items.append(item)
                continue
            answer, _ = chat(teacher["base_url"], teacher["model"],
                             [{"role": "system", "content": SYSTEM_PROMPT + STYLE}, {"role": "user", "content": user}],
                             teacher["key"], max_tokens=3000, seed=seed + qi, extra=no_thinking(teacher["base_url"]))
            answer = answer.strip()
            verdict = judge(teacher, block, q, answer, seed + qi) if "Answer:" in answer else None
            if not verdict or not verdict["pass"]:
                stats["failed"].append({"q": q["question"], "verdict": verdict})
                continue
            stats["kept"] += 1
            item["messages"] = item["messages"] + [{"role": "assistant", "content": answer}]
            items.append(item)
    if cache:
        cache.write_text(json.dumps({"stats": stats, "world": world, "items": items}, ensure_ascii=False),
                         encoding="utf-8")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--base_url", default="https://api.tokenfactory.nebius.com/v1")
    parser.add_argument("--api_key_env", default="NEBIUS_API_KEY")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--eval", action="store_true", help="keep every question with its rubric, unanswered")
    args = parser.parse_args()
    model = {"model": args.model, "base_url": args.base_url, "key": os.environ[args.api_key_env]}
    cache_dir = pathlib.Path(args.cache_dir) if args.cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def safe(seed: int) -> list[dict]:
        try:
            return build_world(seed, model, model, cache_dir, args.eval)
        except Exception as err:  # noqa: BLE001 - one failed world must not stop the batch
            print(f"world {seed}: {err}", file=sys.stderr)
            return []

    n = 0
    with ThreadPoolExecutor(args.workers) as pool, open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for items in pool.map(safe, range(args.start, args.start + args.worlds)):
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                n += 1
    print(n, "items")


if __name__ == "__main__":
    main()
