"""Build memory-QA items: python build.py --split train --start 0 --worlds 500 --out items.jsonl"""

import argparse
import json
import os
import pathlib
import random
import sys
from concurrent.futures import ThreadPoolExecutor

from questions import Spec, answer, build_specs
from render_llm import render_world_llm
from render_template import date_text, render_world
from world import Note, World, build_world

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from openai_chat import chat  # noqa: E402

SYSTEM_PROMPT = (
    "You answer the user's question from a memory: notes saved in earlier sessions with them, each with an id, "
    "a date and a subject. Use only what the notes say.\n"
    "- Notes can be out of date. When two notes disagree, the newer one holds, unless the question asks about "
    "an earlier date.\n"
    "- A note about another person or another project does not answer a question about the user.\n"
    "- Relative words such as 'yesterday' count from the note's own date. 'Today' in the question is the "
    "memory's today date.\n"
    "- If the notes do not hold the answer, say so instead of guessing.\n"
    "Reason briefly, citing the notes you use by id. Then end with one line: 'Answer: <answer>'. Give a number "
    "for counts, amounts and days; separate list items with commas; give the letter for a multiple-choice "
    "question; answer 'unknown' when the notes do not hold the answer."
)
CATEGORY_WEIGHTS = {"attr_now": 12, "attr_asof": 22, "aggregate": 24, "temporal": 22, "preference": 8, "abstain": 12}


def memory_block(world: World, notes: list[Note]) -> str:
    parts = [f'<memory user="{world.user}" today="{date_text(world.today)}">']
    for n in notes:
        parts.append(f"#{n.id} | {date_text(n.date)} | {n.subject}\n{n.headline}\n{n.story}")
    parts.append("</memory>")
    return "\n\n".join(parts)


def _relevant(world: World, spec: Spec) -> tuple[list[Note], list[Note]]:
    """(evidence notes for spec, near-miss notes: same key, another owner)."""
    evidence, near = [], []
    hop_kind = spec.args[0] if spec.op == "hop" else None
    for n in world.notes:
        if hop_kind and any(f.kind == "event" and f.key == hop_kind and f.value == spec.args[1] for f in n.facts):
            evidence.append(n)
            continue
        for f in n.facts:
            if f.key == spec.key and f.owner == spec.owner and f.kind != "decoy":
                evidence.append(n)
                break
            if f.key == spec.key:
                near.append(n)
                break
    return evidence, near


def choose_notes(rng: random.Random, world: World, spec: Spec) -> list[Note]:
    evidence, near = _relevant(world, spec)
    dropped = rng.choice(evidence).id if evidence and rng.random() < 0.12 else None
    evidence = [n for n in evidence if n.id != dropped]
    target = rng.randint(20, 140)
    chosen = {n.id: n for n in evidence + near}
    rest = [n for n in world.notes if n.id not in chosen and n.id != dropped]
    for n in rng.sample(rest, max(0, min(len(rest), target - len(chosen)))):
        chosen[n.id] = n
    notes = list(chosen.values())
    if rng.random() < 0.5:
        notes.sort(key=lambda n: n.id)
    else:
        rng.shuffle(notes)
    return notes


def rendered_world(seed: int, split: str, teacher: dict | None, cache_dir: pathlib.Path | None) -> World:
    """The world with template notes, rewritten by the teacher when one is given (cached per world)."""
    world = render_world(build_world(seed, split))
    if teacher is None:
        return world
    cache = cache_dir / f"{split}-{seed}.json" if cache_dir else None
    if cache and cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        for note in world.notes:
            note.headline, note.story, note.renderer = saved["notes"][str(note.id)]
        return world

    def complete(messages):
        return chat(teacher["base_url"], teacher["model"], messages, teacher["key"], max_tokens=8000,
                    temperature=0.9, seed=seed, extra=teacher.get("extra"))

    stats = render_world_llm(world, complete)
    if cache:
        notes = {str(n.id): [n.headline, n.story, n.renderer] for n in world.notes}
        cache.write_text(json.dumps({"model": teacher["model"], "stats": stats, "notes": notes}, ensure_ascii=False),
                         encoding="utf-8")
    return world


def build_items(seed: int, split: str, per_world: int, teacher: dict | None = None,
                cache_dir: pathlib.Path | None = None) -> list[dict]:
    world = rendered_world(seed, split, teacher, cache_dir)
    rng = random.Random(f"{split}:{seed}:items")
    specs = build_specs(rng, world)
    items, used = [], set()
    for attempt in range(per_world * 6):
        if len(items) == per_world:
            break
        cats = [c for c in CATEGORY_WEIGHTS if specs[c]]
        cat = rng.choices(cats, weights=[CATEGORY_WEIGHTS[c] for c in cats])[0]
        spec = rng.choice(specs[cat])
        if (spec.op, spec.text, spec.owner, spec.key) in used:
            continue
        notes = choose_notes(rng, world, spec)
        result = answer(spec, notes, world, rng)
        if result is None:
            continue
        used.add((spec.op, spec.text, spec.owner, spec.key))
        user_msg = memory_block(world, notes) + "\n\nQuestion: " + result.question
        items.append({
            "id": f"{split}-{seed}-{len(items)}",
            "split": split,
            "seed": seed,
            "qtype": result.qtype,
            "question": result.question,
            "gold": result.gold,
            "evidence": result.evidence,
            "n_notes": len(notes),
            "renderer": "llm" if any(n.renderer == "llm" for n in notes) else "template",
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            "target": result.reasoning + "\nAnswer: " + result.answer,
        })
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "eval"), required=True)
    parser.add_argument("--start", type=int, default=0, help="first world seed")
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--per_world", type=int, default=4)
    parser.add_argument("--out", required=True)
    parser.add_argument("--teacher", default=None, help="model that rewrites notes as prose; templates only if unset")
    parser.add_argument("--teacher_url", default="https://api.tokenfactory.nebius.com/v1")
    parser.add_argument("--api_key_env", default="NEBIUS_API_KEY")
    parser.add_argument("--cache_dir", default=None, help="where rewritten worlds are kept, so a rerun pays nothing")
    parser.add_argument("--workers", type=int, default=4, help="worlds rendered at once")
    parser.add_argument("--no_thinking", action="store_true", help="ask the teacher to skip its reasoning")
    parser.add_argument("--sft", action="store_true", help="append the target as the assistant turn")
    args = parser.parse_args()
    teacher = None
    if args.teacher:
        teacher = {"model": args.teacher, "base_url": args.teacher_url, "key": os.environ[args.api_key_env],
                   "extra": {"chat_template_kwargs": {"thinking": False}}
                   if args.no_thinking and "api.mistral.ai" not in args.teacher_url else None}
    cache_dir = pathlib.Path(args.cache_dir) if args.cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    seeds = range(args.start, args.start + args.worlds)
    with ThreadPoolExecutor(args.workers if teacher else 1) as pool, \
            open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for items in pool.map(lambda s: build_items(s, args.split, args.per_world, teacher, cache_dir), seeds):
            for item in items:
                if args.sft:
                    item["messages"] = item["messages"] + [{"role": "assistant", "content": item["target"]}]
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
