"""Open-world memory-QA items: a teacher invents a user's memory in any life domains, with questions and answers;
a second model answers the same questions blind, and an item is kept only when both answers grade equal.

The template worlds teach the procedure on a closed set of fact kinds; these rows carry it to arbitrary topics,
wording and note shapes, so the model does not learn the template's phrasing as the skill.

  python openworld.py --start 0 --worlds 300 --out ow.jsonl --cache_dir ow-cache
"""

import argparse
import json
import os
import pathlib
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "eval"))
from build import SYSTEM_PROMPT  # noqa: E402
from grade import grade  # noqa: E402
from openai_chat import chat, no_thinking  # noqa: E402

DOMAINS = (
    "home renovation", "gardening", "a chronic health condition", "fitness training", "learning a language",
    "a small online shop", "freelance clients", "university courses", "a band they play in", "cooking and recipes",
    "a dog's vet visits", "cat adoption", "car maintenance", "cycling", "board games night", "tabletop RPG campaign",
    "photography gear", "a podcast they host", "personal budget", "investing", "a wedding they are planning",
    "a new baby", "elderly parent care", "moving apartments", "job hunting", "a startup side project",
    "volunteering", "marathon training", "climbing", "hiking trips", "concerts and festivals", "TV series watched",
    "films watched", "video games", "knitting and sewing", "woodworking", "home lab and servers", "open-source work",
    "a book club", "museum visits", "coffee brewing", "wine tasting", "allergies and diet", "dentist and doctors",
    "therapy sessions", "kids' school activities", "sports league", "chess", "piano lessons", "art classes",
    "a vegetable allotment", "beekeeping", "fishing", "camping gear", "travel bookings", "loyalty points",
    "subscriptions", "phone and laptop purchases", "insurance claims", "taxes", "a court case", "a research thesis",
    "conference talks", "team management at work", "on-call shifts", "a house purchase", "solar panels",
    "an electric car", "a family reunion", "friends' birthdays", "a long-distance relationship", "skincare routine",
    "sleep tracking", "meditation", "a book they are writing", "a YouTube channel", "language exchange partners",
)
CODING_DOMAINS = (
    "a web app's deployment pipeline", "a database migration", "an API redesign", "a production incident",
    "a flaky test hunt", "a dependency upgrade", "choosing a queue or cache", "an auth and permissions change",
    "a pricing page and billing integration", "a mobile app release", "a data pipeline and its schedules",
    "a monorepo build speedup", "a client project with changing requirements", "an open-source library's issues",
    "an on-call rotation", "a cloud cost cut", "a search feature", "an ML model rollout", "a CLI tool",
    "a security audit's findings", "a design system", "a self-hosted server", "a hackathon entry",
    "a contract and invoices with a client", "a team's sprint decisions", "a performance regression",
)
QUESTION_KINDS = (
    "count of things across several sessions (some mentioned only in passing, one mentioned twice)",
    "total of amounts, durations or quantities spread over several notes",
    "the current value of something that changed more than once",
    "the value something had at an earlier date, before a later change",
    "how many days, weeks or months between two dated events, or since one",
    "which of several things happened first or last",
    "a recommendation that must respect a stated preference or restriction",
    "a question the memory cannot answer (never mentioned, or only about another person, or a plan that was cancelled)",
)
TEMPORAL_KINDS = (
    "how many days between two dated events, where one date is given only relative to its note ('last Tuesday', 'three days ago')",
    "how many weeks or months ago something happened, counted from today",
    "which of two or three events happened first, where their dates are stated in different ways",
    "the order of four or more events, from earliest to latest",
    "what the user was doing, or where they were, on a given date or during a given week",
    "how long something lasted, from a start note to an end note",
    "how many times something happened within a named month or between two dates",
    "the age or duration of something as of today (since they adopted, started, moved, joined)",
)
# Question kinds weighted the way a coding agent's user asks its memory: mostly where work stands, current values
# and past decisions, then dates, earlier values and the rest. Free-form kinds are asked as multiple choice so
# their gold stays checkable.
SHAPED_KINDS = (
    "where the work on one project stands now (the last step done or the next step planned), asked as multiple "
    "choice A) to D) where the wrong options are steps that were done earlier, replaced, or belong to another project",
    "where the work on a second project stands now, as multiple choice A) to D) with the same kind of wrong options",
    "the current value of a setting, version, port, path, price or count that was changed two or more times",
    "the current value of a second thing that changed, where the latest change sits in a note mainly about something else",
    "what was decided between options, and the reason, as multiple choice A) to D) whose wrong options were "
    "considered, tried and dropped, or decided earlier and reversed",
    "the value something had before a named change or on a named date",
    "when something happened or how long ago, counted in days from today",
    "a question the memory cannot answer (never recorded, recorded only for another project, or planned and dropped)",
)
SHAPED_NOTES = (
    "Shape the notes like a coding agent's working memory (each story is expanded to full length afterwards, so "
    "keep stories to 1 to 3 sentences here), dense with specifics: versions, ports, file paths, "
    "counts, sizes, amounts, timings, error codes, often 10 or more numbers in one note. Each note has a type "
    "tag at the start of its story, one of [gotcha] [decision] [architecture] [bug-fix] [reference] [pattern]. "
    "Work comes in bursts: several notes in one day, a value revised within the hour, then quiet days. About one "
    "subject in six changes over time, and a few change many times; a later note on a subject often says what "
    "it replaces ('replaces #12', 'builds on #7'). Notes give dates as YYYY-MM-DD HH:MM. Relative words are "
    "mostly 'today', 'tonight' and 'tomorrow'. Mix two to four projects, plus a few notes on the user's tools "
    "and preferences.\n"
    "A multiple-choice question carries its four options inside the question text itself, as "
    "'... A) ... B) ... C) ... D) ...', and its answer is the letter alone."
)
EXPANDER = (
    "You rewrite short memory notes into the long notes a coding agent saves for itself. For each note you get, "
    "write a story of 500 to 1,200 characters (a few up to 2,000) in 1 to 3 paragraphs that keeps every fact of "
    "the short note exactly: every number, date, name, value, and anything cancelled, replaced or not done stays "
    "so. Add only working detail around it: commands run, files and paths touched, error text, timings, sizes, "
    "what was tried first, why. Added numbers describe the work itself (line counts, durations, test counts, "
    "sizes) and never give a new value, count, date or price for anything the short note or the other notes "
    "talk about. Start each story with its type tag, one of [gotcha] [decision] [architecture] [bug-fix] "
    "[reference] [pattern].\n"
    'Reply with JSON only: {"notes": [{"id": 1, "story": "..."}]}'
)
EXPAND_BATCH = 6
WRITER = (
    "You invent realistic memory for a personal AI assistant: the notes it saved about one user across many "
    "conversations, then questions the user might later ask and their correct answers.\n"
    "Notes: each has id (1, 2, ...), date (YYYY-MM-DD, in order of the conversations, spread over the period "
    "given), subject (short dotted key), headline (one line) and story (1 to 5 sentences). Vary the style: "
    "terse, chatty, bullet-like. Include: facts that change later; events with dates, sometimes given only "
    "relative to the note's date ('yesterday', 'last Saturday', 'two weeks ago'); amounts and quantities; "
    "facts about other people in the user's life; plans that were cancelled or never happened; and several "
    "notes of small talk that hold nothing.\n"
    "Questions: one per kind listed, asked in the user's own words, first person, about details in the "
    "notes, needing two or more notes where the kind allows. Each answer must be exactly right from the notes "
    "alone; for a count or total, list every counted item in 'evidence' order.\n"
    "Answers: a number alone for counts, totals and day counts (no unit); a short name or value otherwise; "
    "for a recommendation give options A) B) C) in the question and answer with the letter; 'unknown' when "
    "the memory does not hold the answer.\n"
    'Reply with JSON only: {"user": "First Last", "today": "YYYY-MM-DD", "notes": [{"id": 1, "date": "...", '
    '"subject": "...", "headline": "...", "story": "..."}], "questions": [{"kind": "...", "question": "...", '
    '"answer": "...", "answer_type": "number|text|choice|unknown", "evidence": [ids]}]}'
)
TRACE_RULES = (
    "\nFirst list each note you use on its own line as '- #id (date): what it says that matters', in date "
    "order, saying which counted item or value it gives. Resolve relative dates from the note's date. Then do "
    "any arithmetic one step at a time (running totals; day counts month by month). Keep it short."
)


def memory_block(world: dict, notes: list[dict]) -> str:
    parts = [f'<memory user="{world["user"]}" today="{world["today"]}">']
    for n in notes:
        parts.append(f'#{n["id"]} | {n["date"]} | {n["subject"]}\n{n["headline"]}\n{n["story"]}')
    parts.append("</memory>")
    return "\n\n".join(parts)


def parse_json(reply: str) -> dict | None:
    m = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def _gold(q: dict) -> dict | None:
    kind, ans = q.get("answer_type"), str(q.get("answer", "")).strip()
    if kind == "unknown" or ans.lower() == "unknown":
        return {"type": "unknown"}
    if kind == "number":
        try:
            return {"type": "number", "value": float(ans.replace(",", ""))}
        except ValueError:
            return None
    if kind == "choice" and re.fullmatch(r"[A-E]", ans):
        return {"type": "choice", "value": ans}
    if kind == "text" and ans:
        return {"type": "text", "value": ans, "aliases": []}
    return None


def expand_notes(notes: list[dict], writer: dict, seed: int) -> None:
    """Rewrite each note's story at the length of a coding agent's notes, in place; a batch that fails stays short."""
    context = "\n".join(f"#{n['id']} {n['date']} {n.get('subject', '')}: {n['headline']}" for n in notes)
    for i in range(0, len(notes), EXPAND_BATCH):
        batch = notes[i:i + EXPAND_BATCH]
        todo = "\n\n".join(f"#{n['id']} | {n['date']} | {n.get('subject', '')}\n{n['headline']}\n{n['story']}"
                            for n in batch)
        reply, _ = chat(writer["base_url"], writer["model"],
                        [{"role": "system", "content": EXPANDER},
                         {"role": "user", "content": f"All notes, for context:\n{context}\n\nRewrite these:\n\n{todo}"}],
                        writer["key"], max_tokens=8000, temperature=0.7, seed=seed + i,
                        extra=no_thinking(writer["base_url"]))
        got = {str(x.get("id")): x.get("story") for x in ((parse_json(reply) or {}).get("notes") or []) if isinstance(x, dict)}
        for n in batch:
            story = got.get(str(n["id"]))
            if isinstance(story, str) and len(story) > len(str(n["story"])):
                n["story"] = story


def build_world(seed: int, writer: dict, solver: dict, cache_dir: pathlib.Path | None,
                kinds: tuple = QUESTION_KINDS, domains_pool: tuple = DOMAINS, shaped: bool = False) -> list[dict]:
    cache = cache_dir / f"ow-{seed}.json" if cache_dir else None
    if cache and cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))["items"]
    rng = random.Random(f"openworld:{seed}")
    domains = rng.sample(domains_pool, rng.randint(3, 6))
    start = f"20{rng.randint(23, 27)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    span = f"{rng.randint(2, 8)} weeks" if shaped else f"{rng.randint(2, 14)} months"
    brief = (f"Life domains: {', '.join(domains)}.\nThe conversations start on {start} and span "
             f"{span}; {rng.randint(18, 28) if shaped else rng.randint(25, 60)} notes.\n"
             + (SHAPED_NOTES + "\n" if shaped else "")
             + "Question kinds, one question each:\n" + "\n".join(f"- {k}" for k in kinds))
    reply, usage_w = chat(writer["base_url"], writer["model"],
                          [{"role": "system", "content": WRITER}, {"role": "user", "content": brief}],
                          writer["key"], max_tokens=32000 if shaped else 16000, temperature=0.9, seed=seed,
                          extra=no_thinking(writer["base_url"]))
    world = parse_json(reply)
    items, stats = [], {"seed": seed, "domains": domains, "asked": 0, "kept": 0, "disagree": 0, "bad_gold": 0}
    if not world or not isinstance(world.get("notes"), list) or not world.get("questions"):
        stats["error"] = "writer reply unparsable"
    else:
        notes = [n for n in world["notes"] if isinstance(n, dict) and {"id", "date", "headline", "story"} <= n.keys()]
        if shaped:
            expand_notes(notes, writer, seed)
            if sorted(len(str(n["story"])) for n in notes)[len(notes) // 2] < 350:
                world["questions"] = []  # the shape is the point of this mode: a world of one-liners is dropped
                stats["error"] = "notes too short for --shaped"
        for n in notes:
            n.setdefault("subject", "note")
        for qi, q in enumerate(world["questions"]):
            stats["asked"] += 1
            gold = _gold(q)
            if gold is None or not q.get("question"):
                stats["bad_gold"] += 1
                continue
            shown = list(notes)
            if rng.random() < 0.5:
                rng.shuffle(shown)
            user_msg = memory_block(world, shown) + "\n\nQuestion: " + q["question"]
            messages = [{"role": "system", "content": SYSTEM_PROMPT + TRACE_RULES},
                        {"role": "user", "content": user_msg}]
            trace, usage_s = chat(solver["base_url"], solver["model"], messages, solver["key"], max_tokens=6000,
                                  temperature=0.0, seed=seed)
            stats["solver_tokens"] = [a + usage_s.get(k, 0) for a, k in
                                      zip(stats.get("solver_tokens", [0, 0]), ("prompt_tokens", "completion_tokens"))]
            trace = trace.strip()
            if not grade(trace, gold):
                stats["disagree"] += 1
                stats.setdefault("disagreements", []).append(
                    {"question": q["question"], "gold": q.get("answer"), "solver": trace[-300:]})
                continue
            stats["kept"] += 1
            items.append({
                "id": f"ow-{seed}-{qi}", "split": "train", "seed": seed, "qtype": "ow:" + str(q.get("kind", ""))[:40],
                "question": q["question"], "gold": gold, "evidence": q.get("evidence", []), "n_notes": len(shown),
                "renderer": "openworld",
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
                "target": trace,
            })
    stats["writer_tokens"] = [usage_w.get("prompt_tokens", 0), usage_w.get("completion_tokens", 0)]
    if cache:
        cache.write_text(json.dumps({"stats": stats, "world": world, "items": items}, ensure_ascii=False),
                         encoding="utf-8")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--writer", default="deepseek/deepseek-v4.1-flash-1017")
    parser.add_argument("--solver", default="deepseek/deepseek-v4.1-flash-1017")
    parser.add_argument("--base_url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--writer_url", default=None, help="writer endpoint when it differs from --base_url")
    parser.add_argument("--writer_key_env", default=None)
    parser.add_argument("--api_key_env", default="OPENROUTER_API_KEY")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sft", action="store_true", help="append the target as the assistant turn")
    parser.add_argument("--temporal", action="store_true", help="ask only date and time questions")
    parser.add_argument("--coding", action="store_true", help="software-project memories instead of life domains")
    parser.add_argument("--shaped", action="store_true",
                        help="coding-agent memory: long number-dense typed notes, bursty updates, status questions")
    args = parser.parse_args()
    key = os.environ[args.api_key_env]
    writer = {"model": args.writer, "base_url": args.writer_url or args.base_url,
              "key": os.environ[args.writer_key_env] if args.writer_key_env else key}
    solver = {"model": args.solver, "base_url": args.base_url, "key": key}
    cache_dir = pathlib.Path(args.cache_dir) if args.cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def safe(seed):
        try:
            kinds = SHAPED_KINDS if args.shaped else TEMPORAL_KINDS if args.temporal else QUESTION_KINDS
            return build_world(seed, writer, solver, cache_dir, kinds,
                               CODING_DOMAINS if args.coding or args.shaped else DOMAINS, args.shaped)
        except Exception as e:  # noqa: BLE001 - one failed world must not stop the batch
            print(f"world {seed}: {e}", file=sys.stderr)
            return []

    n = 0
    with ThreadPoolExecutor(args.workers) as pool, open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for items in pool.map(safe, range(args.start, args.start + args.worlds)):
            for item in items:
                if args.sft:
                    item["messages"] = item["messages"] + [{"role": "assistant", "content": item["target"]}]
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                n += 1
    print(n, "items")


if __name__ == "__main__":
    main()
