"""RL prompts for online GRPO: the items a policy solves only sometimes, as {prompt, answer} rows.

An item whose samples all score alike (always or never solved) gives every completion of its group the same reward, so it
carries no gradient; keeping the mixed ones spends every rollout where the policy can still learn. The answer is the
item's computed gold, JSON-encoded, which the reward grades against (crag-memory/rl/grpo_memory.py).

  python rl_prompts.py --prompts p.jsonl --gold g.jsonl --samples s.jsonl [repeatable] --out rl.jsonl
"""

import argparse
import collections
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "eval"))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "rl"))
from datetool import with_rule  # noqa: E402
from golong import score as golong_score  # noqa: E402
from grade import grade  # noqa: E402


def _score(reply: str, gold: dict) -> float:
    if "golong" in gold:
        return golong_score(gold["golong"], reply) or 0.0
    return float(grade(reply, gold))


def _rows(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8")]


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
    solved = collections.defaultdict(list)
    for s in (s for p in args.samples for s in _rows(p)):
        solved[s["id"]].append(_score(s["reply"], gold[s["id"]]))
    keep = [pid for pid, hits in solved.items() if min(hits) < max(hits)]
    random.Random(args.seed).shuffle(keep)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for pid in keep:
            fh.write(json.dumps({"id": pid, "prompt": with_rule(prompts[pid]), "answer": json.dumps(gold[pid])},
                                ensure_ascii=False) + "\n")
    print(f"{len(keep)} of {len(solved)} items solved only sometimes")


if __name__ == "__main__":
    main()
