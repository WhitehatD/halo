"""Rejection-sampling selection: keep the model's own correct answers as SFT rows (rejection-sampling fine-tuning).

Reads the prompts, their gold answers and several sampled replies per prompt, grades every reply with the
deterministic grader, and writes one SFT row per prompt the model solved at least once but not every time,
plus a small share of always-solved prompts. The kept reply is the shortest correct one.

With --format offline_grpo it writes Halo's offline GRPO rows instead: one group per prompt the model solved
sometimes, every sampled reply with its reward (1 correct, 0 wrong, -0.5 when the reply has no Answer line).

  python rft_select.py --prompts p.jsonl --gold g.jsonl --samples s.jsonl --out rft-train.jsonl
  python rft_select.py --prompts p.jsonl --gold g.jsonl --samples s.jsonl --out grpo.jsonl --format offline_grpo
"""

import argparse
import collections
import json
import random
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent / "eval"))
from grade import final_answer, grade  # noqa: E402


def reward(reply: str, gold: dict) -> float:
    if final_answer(reply) is None:
        return -0.5
    return 1.0 if grade(reply, gold) else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--easy_share", type=float, default=0.25, help="share of always-solved prompts kept")
    parser.add_argument("--format", choices=("sft", "offline_grpo"), default="sft")
    args = parser.parse_args()
    prompts = {r["id"]: r["messages"] for r in map(json.loads, open(args.prompts, encoding="utf-8"))}
    gold = {r["id"]: r for r in map(json.loads, open(args.gold, encoding="utf-8"))}
    replies = collections.defaultdict(list)
    for r in map(json.loads, open(args.samples, encoding="utf-8")):
        if r["reply"].strip():
            replies[r["id"]].append(r["reply"].strip())
    rng = random.Random(0)
    stats = collections.Counter()
    rows = []
    for rid, outs in replies.items():
        ok = [o for o in outs if grade(o, gold[rid]["gold"])]
        stats["prompts"] += 1
        stats["samples"] += len(outs)
        stats["correct"] += len(ok)
        if not ok:
            stats["never_solved"] += 1
            continue
        if len(ok) == len(outs):
            stats["always_solved"] += 1
            if rng.random() > args.easy_share:
                continue
        else:
            stats["sometimes_solved"] += 1
        if args.format == "offline_grpo":
            if len(ok) < len(outs):
                rows.append({"prompt": prompts[rid], "completions": [[{"role": "assistant", "content": o}] for o in outs],
                             "rewards": [reward(o, gold[rid]["gold"]) for o in outs],
                             "source": str(gold[rid].get("source"))})
            continue
        rows.append({"messages": prompts[rid] + [{"role": "assistant", "content": min(ok, key=len)}],
                     "source": "rft-" + str(gold[rid].get("source"))})
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats["kept"] = len(rows)
    stats["pass_at_1"] = round(stats["correct"] / max(1, stats["samples"]), 3)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
