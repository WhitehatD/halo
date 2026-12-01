"""Build memory-QA items: python build.py --split train --start 0 --worlds 500 --out items.jsonl"""

import argparse
import json
import random

from questions import Spec, answer, build_specs
from render_template import date_text, render_world
from world import Note, World, build_world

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


def build_items(seed: int, split: str, per_world: int) -> list[dict]:
    world = render_world(build_world(seed, split))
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
            "renderer": "template",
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
    args = parser.parse_args()
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for seed in range(args.start, args.start + args.worlds):
            for item in build_items(seed, args.split, args.per_world):
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
