"""Preference pairs from a model's own samples, graded by code against computed gold answers.

For each prompt sampled several times, a group with both a right and a wrong reply gives one pair: the shortest
right reply (chosen) against a wrong reply (rejected), preferring a wrong reply that commits to an answer over one
with no 'Answer:' line. Every date call in both replies already carries the tool's result, as at inference, so the
pair contrasts reasoning, never tool output. Groups the model always or never solves carry no preference and are
skipped.

  python self_pairs.py --prompts p.jsonl --gold g.jsonl --samples s.jsonl [--samples s2.jsonl ...] --out pairs.jsonl
"""

import argparse
import collections
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "eval"))
from datetool import with_rule  # noqa: E402
from grade import final_answer, grade  # noqa: E402


def _rows(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def build_pairs(prompts: dict, gold: dict, samples: list[dict], rng: random.Random) -> list[dict]:
    """One pair per prompt whose samples hold both a right and a wrong reply."""
    groups = collections.defaultdict(list)
    for s in samples:
        if s["id"] in gold and s["reply"].strip():
            groups[s["id"]].append(s["reply"])
    pairs = []
    for pid, replies in groups.items():
        right = sorted({r for r in replies if grade(r, gold[pid])}, key=len)
        wrong = [r for r in set(replies) if not grade(r, gold[pid])]
        if not right or not wrong:
            continue
        committed = [r for r in wrong if final_answer(r) is not None]
        pairs.append({"id": pid, "prompt": with_rule(prompts[pid]),
                      "chosen": [{"role": "assistant", "content": right[0]}],
                      "rejected": [{"role": "assistant", "content": rng.choice(committed or wrong)}]})
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", action="append", required=True, help="rows {id, messages}; repeatable")
    parser.add_argument("--gold", action="append", required=True, help="rows {id, gold}; repeatable")
    parser.add_argument("--samples", action="append", required=True, help="rows {id, reply}; repeatable")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    prompts = {r["id"]: r["messages"] for p in args.prompts for r in _rows(p)}
    gold = {r["id"]: r["gold"] for p in args.gold for r in _rows(p)}
    samples = [s for p in args.samples for s in _rows(p)]
    rng = random.Random(args.seed)
    pairs = build_pairs(prompts, gold, samples, rng)
    rng.shuffle(pairs)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs from {len({s['id'] for s in samples})} prompts")


if __name__ == "__main__":
    main()
