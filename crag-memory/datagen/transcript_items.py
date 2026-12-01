"""Memory-QA items whose memory is raw chat sessions instead of notes, from the same worlds and gold answers.

A teacher writes each session as a chat holding every anchor verbatim (transcripts.py); an item shows a subset of
sessions, gold comes from the notes inside them, and the trace cites sessions by date instead of note ids.

  python transcript_items.py --start 3000 --worlds 300 --out tr.jsonl --cache_dir tr-cache
"""

import argparse
import json
import os
import pathlib
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from build import CATEGORY_WEIGHTS, _relevant
from questions import answer, build_specs
from render_template import date_text, render_world
from transcripts import build_transcripts
from world import build_world

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from openai_chat import chat  # noqa: E402

SYSTEM_PROMPT = (
    "You answer the user's question from a memory: the raw history of earlier sessions with them, each with "
    "its date. Use only what the sessions say.\n"
    "- Facts can be out of date. When two sessions disagree, the newer one holds, unless the question asks "
    "about an earlier date.\n"
    "- Something said about another person or another project does not answer a question about the user.\n"
    "- Relative words such as 'yesterday' count from that session's own date. 'Today' in the question is the "
    "memory's today date.\n"
    "- If the sessions do not hold the answer, say so instead of guessing.\n"
    "Reason briefly, citing the sessions you use by date. Then end with one line: 'Answer: <answer>'. Give a "
    "number for counts, amounts and days; separate list items with commas; give the letter for a "
    "multiple-choice question; answer 'unknown' when the sessions do not hold the answer."
)


def _session_trace(trace: str, date_of: dict[int, str]) -> str:
    """Rewrite a note-citing trace to cite sessions by date."""
    trace = re.sub(r"#(\d+) \(([^)]+)\)", lambda m: f"the {m.group(2)} session", trace)
    trace = re.sub(r"#(\d+)", lambda m: f"the {date_of[int(m.group(1))]} session", trace)
    return trace.replace("(The note counts", "(Counted").replace("back from its own date.)", "back from that day.)")


def _transcript_text(turns: list[dict]) -> str:
    return "\n\n".join(f"{t['role'].upper()}: {t['content']}" for t in turns)


def build_items(seed: int, per_world: int, teacher: dict, cache_dir: pathlib.Path) -> list[dict]:
    world = render_world(build_world(seed, "train"))
    cache = cache_dir / f"tr-{seed}.json"
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
    else:
        transcripts, tstats = build_transcripts(world, lambda m, a: chat(
            teacher["base_url"], teacher["model"], m, teacher["key"], max_tokens=4000, temperature=0.8,
            seed=seed + 97 * a, extra=teacher.get("extra")))
        saved = {"transcripts": transcripts, "tstats": tstats}
        cache.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    sessions = [t for t in saved["transcripts"] if t["turns"] and not t.get("failed")]
    by_note = {i: s for s in sessions for i in s["note_ids"]}
    notes = {n.id: n for n in world.notes}
    date_of = {i: date_text(notes[i].date) for i in by_note}

    rng = random.Random(f"train:{seed}:transcript-items")
    specs = build_specs(rng, world)
    items, used = [], set()
    for _ in range(per_world * 8):
        if len(items) == per_world:
            break
        cats = [c for c in CATEGORY_WEIGHTS if specs[c]]
        spec = rng.choice(specs[rng.choices(cats, weights=[CATEGORY_WEIGHTS[c] for c in cats])[0]])
        if (spec.op, spec.text, spec.owner, spec.key) in used:
            continue
        evidence, near = _relevant(world, spec)
        if any(n.id not in by_note for n in evidence):
            continue  # a failed session would make the gold unverifiable
        wanted = {by_note[n.id]["date"] for n in evidence + near if n.id in by_note}
        if evidence and rng.random() < 0.12:
            wanted.discard(by_note[rng.choice(evidence).id]["date"])
        others = [s["date"] for s in sessions if s["date"] not in wanted]
        wanted |= set(rng.sample(others, min(len(others), max(0, rng.randint(6, 14) - len(wanted)))))
        shown_sessions = sorted((s for s in sessions if s["date"] in wanted), key=lambda s: s["date"])
        shown_notes = sorted((notes[i] for s in shown_sessions for i in s["note_ids"]), key=lambda n: n.id)
        result = answer(spec, shown_notes, world, rng)
        if result is None:
            continue
        memory = "\n\n".join(f"### Session on {date_text(notes[s['note_ids'][0]].date)}\n{_transcript_text(s['turns'])}"
                             for s in shown_sessions)
        user_msg = (f'<memory user="{world.user}" today="{date_text(world.today)}">\n{memory}\n</memory>'
                    f"\n\nQuestion: {result.question}")
        if len(user_msg) > 26000:
            continue  # keep rows inside the 8k-token training length
        used.add((spec.op, spec.text, spec.owner, spec.key))
        items.append({
            "id": f"tr-{seed}-{len(items)}", "split": "train", "seed": seed, "qtype": result.qtype,
            "question": result.question, "gold": result.gold, "evidence": result.evidence,
            "n_notes": len(shown_sessions), "renderer": "transcript",
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            "target": _session_trace(result.reasoning, date_of) + "\nAnswer: " + result.answer,
        })
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--per_world", type=int, default=4)
    parser.add_argument("--out", required=True)
    parser.add_argument("--teacher", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--teacher_url", default="https://api.tokenfactory.nebius.com/v1")
    parser.add_argument("--api_key_env", default="NEBIUS_API_KEY")
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sft", action="store_true")
    args = parser.parse_args()
    teacher = {"model": args.teacher, "base_url": args.teacher_url, "key": os.environ[args.api_key_env],
               "extra": None if "api.mistral.ai" in args.teacher_url else {"chat_template_kwargs": {"thinking": False}}}
    cache_dir = pathlib.Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def safe(seed):
        try:
            return build_items(seed, args.per_world, teacher, cache_dir)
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
