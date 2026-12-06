"""Two-person chat histories with checked questions: a teacher plans months of chats between two friends (dated
facts per session, questions with gold and evidence), writes each session as a casual chat, then answers every
question blind from the raw history. A trace is kept only when its date calls match the date tool and its answer
matches the planned gold: a strict equivalence check for answerable questions, an abstention for 'unknown' ones.

Each answerable single-hop question has an unanswerable twin over the same history (asked about the other person or
a detail never said), so the reader learns where the evidence stops rather than how often to abstain.

  python dialogs.py --base_url http://127.0.0.1:8000/v1 --model teacher --start 0 --worlds 200 --split train \
      --out dialogs-train.jsonl
"""

import argparse
import datetime as dt
import json
import os
import pathlib
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "eval"))
from datetool import RULE  # noqa: E402
from grade import final_answer, is_abstention  # noqa: E402
from openai_chat import chat, no_thinking  # noqa: E402
from pools import entity_pool  # noqa: E402
from teacher import STYLE, TOOL_STYLE, checked_trace  # noqa: E402

READER = ("You answer the user's question from the memory given: notes saved from earlier sessions, or the raw "
          "history of those sessions. Use only the memory. Reason briefly, then give the answer.")
LIVES = (
    "a nurse on night shifts", "a primary school teacher", "a junior architect", "a pastry chef opening a bakery",
    "a grad student in marine biology", "a freelance illustrator", "a firefighter", "a startup founder",
    "a retired engineer who volunteers", "a single parent of two", "a musician in a touring band",
    "a veterinary assistant", "a long-distance runner training for a marathon", "a software developer",
    "a social worker", "an amateur potter", "a bus driver who writes poetry", "a new dad", "a yoga instructor",
    "a medical resident", "a photographer starting a studio", "a trans woman active in an LGBTQ support group",
    "a gamer who streams", "an environmental activist", "a dancer", "a car mechanic", "a beekeeper",
    "a librarian", "a foster parent", "an immigrant learning the language", "a chess coach", "a florist",
)
PLAN = """You design the shared history of two friends who chat over many months; it will test an assistant's memory.
Speakers: {a} ({la}) and {b} ({lb}). The chats start on {start} and run {n} sessions over about {months} months.

For each session give its date and time (in order, gaps of days to weeks) and 4 to 7 facts that come up in it:
things each person did, bought, made, visited, felt, planned or thinks; people in their lives by name; numbers.
Some facts change later (a plan cancelled, a new job, a moved date). About a third are told relative to the
session ('yesterday', 'last weekend', 'two weeks ago', 'next month'). One or two per session share a photo.

Then {q} questions about the two of them, each with a short gold answer and the session numbers holding the evidence:
- 6 single-hop: one fact from one session (what, who, where, which), several about minor details
- 4 multi-hop: facts from two or more sessions combined (every X they did, a count, what changed)
- 5 temporal: when something happened, worked out from the session date and its relative word (gold like
  '7 May 2023', 'the week before 25 May 2023', 'June 2023'), or how long between two events
- 3 inference: what one of them would likely do, think or enjoy, answered by reasoning from what they said
  (gold like 'Likely yes, she loves hiking')
- 3 unanswerable: copies of single-hop questions changed so the chats hold no answer (asked about the other
  person, who never did it, or about a detail never said); gold 'unknown'

Reply with JSON only: {{"sessions": [{{"date": "YYYY-MM-DD HH:MM", "facts": ["..."]}}], "questions": [{{"category":
"single-hop|multi-hop|temporal|inference|unanswerable", "question": "...", "answer": "...", "evidence": [1]}}]}}"""
RENDER = """Write session {i} of a text chat between {a} and {b}, on {date}, as two friends really text: casual,
12 to 24 short turns, alternating, with warm small talk around the facts. Every fact below comes up naturally,
told by the person it is about, keeping its specifics exactly (names, numbers, places, relative time words such
as 'yesterday'). Add no other facts about either life: no new names, places, numbers, dates or events. A shared
photo goes at the end of its turn as [shares a photo: <what it shows>].

Earlier sessions, for continuity only:
{before}

Facts of this session:
{facts}

Reply with JSON only: {{"turns": [{{"speaker": "{a}", "text": "..."}}]}}"""
SOLVE_RULES = ("\nWhen the chats imply the answer without stating it word for word, give the best-supported answer; "
               "answer 'unknown' only when nothing in the chats bears on the question.")
VERIFY = """Question: {q}
Gold answer: {g}
Given answer: {r}

Does the given answer state the same thing as the gold? The same date or period, the same items, the same person
or place; extra correct detail is fine, a missing, wrong or hedged item is not. Reply with one word: yes or no."""
DATE_STYLES = ("%Y/%m/%d (%a) %H:%M", "%I:%M %p on %d %B, %Y", "%d %B %Y, %H:%M", "%Y-%m-%d %H:%M")


def _json(reply: str) -> dict | None:
    m = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def _when(text: str) -> dt.datetime | None:
    try:
        return dt.datetime.strptime(text.strip()[:16], "%Y-%m-%d %H:%M")
    except ValueError:
        return None


def build_world(seed: int, split: str, llm, cache_dir: pathlib.Path) -> tuple[list[dict], dict]:
    """(items, stats) for one world; items carry messages, the assistant trace (train) or the gold (dev)."""
    cache = cache_dir / f"dlg-{split}-{seed}.json"
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        return saved["items"], saved["stats"]
    rng = random.Random(f"dialogs:{split}:{seed}")
    a, b = rng.sample(entity_pool("first_name", split), 2)
    start = dt.date(rng.randint(2022, 2026), rng.randint(1, 12), rng.randint(1, 28))
    n = rng.randint(12, 20)
    stats = {"seed": seed, "asked": 0, "kept": 0, "wrong": 0, "bad": 0}
    plan = _json(llm(PLAN.format(a=a, b=b, la=rng.choice(LIVES), lb=rng.choice(LIVES), start=start, n=n,
                                 months=rng.randint(4, 12), q=21), 40000, True, seed))
    sessions = [s for s in (plan or {}).get("sessions", []) if isinstance(s, dict) and _when(str(s.get("date", "")))]
    if len(sessions) < 8 or not (plan or {}).get("questions"):
        stats["error"] = "plan unparsable"
        cache.write_text(json.dumps({"items": [], "stats": stats}), encoding="utf-8")
        return [], stats
    style, shout = rng.choice(DATE_STYLES), rng.random() < 0.5
    blocks, before = [], []
    for i, s in enumerate(sessions, 1):
        when = _when(s["date"])
        facts = "\n".join(f"- {f}" for f in s.get("facts", []) if isinstance(f, str))
        prompt = RENDER.format(i=i, a=a, b=b, date=when.strftime("%d %B %Y"), facts=facts,
                               before="\n".join(before[-6:]) or "(none)")
        for attempt in range(3):  # a reply cut off or off-format is drawn again
            got = _json(llm(prompt, 6000, False, seed + i + 1000 * attempt))
            turns = [t for t in (got or {}).get("turns", []) if isinstance(t, dict) and t.get("speaker") in (a, b)
                     and isinstance(t.get("text"), str)]
            if len(turns) >= 8:
                break
        if len(turns) < 8:
            stats["error"] = f"session {i} unrendered"
            cache.write_text(json.dumps({"items": [], "stats": stats}), encoding="utf-8")
            return [], stats
        text = "\n".join(f"{t['speaker'].upper() if shout else t['speaker']}: {t['text']}" for t in turns)
        blocks.append(f"### Session on {when.strftime(style)}\n{text}")
        before.append(f"session {i} ({when:%Y-%m-%d}): " + "; ".join(f for f in s.get("facts", [])[:7] if isinstance(f, str)))
    now = _when(sessions[-1]["date"]) + dt.timedelta(days=rng.randint(0, 30), hours=rng.randint(0, 9))
    memory = f"Current date: {now.strftime(style)}\n\n<memory>\n" + "\n\n".join(blocks) + "\n</memory>\n\nQuestion: "
    system = READER + "\n" + RULE

    def solve(qi: int, q: dict) -> tuple[str, dict | None]:
        """(outcome, item): the teacher answers blind; the item is kept only when the answer checks out."""
        cat, gold, user = str(q.get("category", "")), str(q["answer"]).strip(), memory + str(q["question"])
        reply = llm([{"role": "system", "content": system + STYLE + TOOL_STYLE + SOLVE_RULES},
                     {"role": "user", "content": user}], 16000, True, seed + 100 + qi).strip()
        reply = checked_trace(reply) if reply else None
        ans = final_answer(reply or "")
        if ans is None:
            return "wrong", None
        if cat == "unanswerable" or gold.lower() == "unknown":
            ok = is_abstention(ans)
        else:
            verdict = llm(VERIFY.format(q=q["question"], g=gold, r=ans), 16, False, 0).strip().lower()
            ok = not is_abstention(ans) and verdict.startswith("yes")
        if not ok:
            return "wrong", None
        if split != "train":  # held-out questions keep only gold the teacher reached blind
            return "kept", {"id": f"dlg-{split}-{seed}-{qi}", "category": cat, "question": q["question"], "gold": gold,
                            "messages": [{"role": "system", "content": READER}, {"role": "user", "content": user}]}
        source = cat if cat in ("single-hop", "multi-hop", "temporal", "inference") else "unanswerable"
        return "kept", {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                                     {"role": "assistant", "content": reply}], "source": "dialog-" + source}

    asked = [(qi, q) for qi, q in enumerate(plan["questions"])
             if isinstance(q, dict) and q.get("question") and str(q.get("answer", "")).strip()]
    stats["bad"] = len(plan["questions"]) - len(asked)
    stats["asked"] = len(asked)
    with ThreadPoolExecutor(len(asked) or 1) as pool:
        outcomes = list(pool.map(lambda job: solve(*job), asked))
    items = [item for _, item in outcomes if item]
    stats["kept"] = len(items)
    stats["wrong"] = sum(why == "wrong" for why, _ in outcomes)
    cache.write_text(json.dumps({"items": items, "stats": stats}, ensure_ascii=False), encoding="utf-8")
    return items, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api_key_env", default="LOCAL_TEACHER_KEY")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--split", choices=("train", "eval"), default="train",
                        help="eval draws names from the held-out pool and writes the checked questions with gold, no traces")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    key = os.environ[args.api_key_env]
    local = "127.0.0.1" in args.base_url or "localhost" in args.base_url
    think_off = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}} if local         else no_thinking(args.base_url)
    cache_dir = pathlib.Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def llm(prompt, max_tokens: int, think: bool, seed: int) -> str:
        msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        reply, _ = chat(args.base_url, args.model, msgs, key, max_tokens=max_tokens, seed=seed,
                        temperature=0.0 if max_tokens <= 16 else 0.7, extra=None if think else think_off)
        return reply

    def safe(seed: int) -> tuple[list[dict], dict]:
        try:
            return build_world(seed, args.split, llm, cache_dir)
        except Exception as err:  # noqa: BLE001 - one failed world must not stop the batch
            return [], {"seed": seed, "error": str(err)[:200]}

    totals: dict[str, int] = {}
    with ThreadPoolExecutor(args.workers) as pool, open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for items, stats in pool.map(safe, range(args.start, args.start + args.worlds)):
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            for k in ("asked", "kept", "wrong", "bad"):
                totals[k] = totals.get(k, 0) + stats.get(k, 0)
            totals["failed_worlds"] = totals.get("failed_worlds", 0) + ("error" in stats)
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
