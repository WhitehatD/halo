"""Near-duplicate check between training and eval items: word 5-gram Jaccard of the user turns, via MinHash.

python crag-memory/eval/contamination.py --train train.jsonl --eval eval.jsonl
Prints the exact-duplicate count and, for each eval item, the highest estimated similarity to any train item.
"""

import argparse
import hashlib
import json
import re
import statistics

PERMUTATIONS = 64
BANDS = 16  # 16 bands of 4 rows: pairs above ~0.5 Jaccard collide with high probability
MASK = (1 << 61) - 1


def shingles(text: str, n: int = 5) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    return {int.from_bytes(hashlib.blake2b(" ".join(words[i:i + n]).encode(), digest_size=8).digest(), "big")
            for i in range(max(1, len(words) - n + 1))}


def signature(sh: set[int]) -> list[int]:
    return [min(((h ^ (seed * 0x9E3779B97F4A7C15)) * (2 * seed + 1)) & MASK for h in sh) for seed in range(1, PERMUTATIONS + 1)]


def similarity(a: list[int], b: list[int]) -> float:
    return sum(x == y for x, y in zip(a, b)) / PERMUTATIONS


def user_text(item: dict) -> str:
    return next(m["content"] for m in item["messages"] if m["role"] == "user")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True)
    parser.add_argument("--eval", required=True)
    args = parser.parse_args()
    train = [json.loads(line) for line in open(args.train, encoding="utf-8")]
    evals = [json.loads(line) for line in open(args.eval, encoding="utf-8")]

    exact = {hashlib.sha256(user_text(t).encode()).hexdigest() for t in train}
    n_exact = sum(hashlib.sha256(user_text(e).encode()).hexdigest() in exact for e in evals)

    rows = 64 // BANDS
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    train_sigs = [signature(shingles(user_text(t))) for t in train]
    for i, sig in enumerate(train_sigs):
        for b in range(BANDS):
            buckets.setdefault((b, tuple(sig[b * rows:(b + 1) * rows])), []).append(i)
    best = []
    for e in evals:
        sig = signature(shingles(user_text(e)))
        cands = {i for b in range(BANDS) for i in buckets.get((b, tuple(sig[b * rows:(b + 1) * rows])), [])}
        best.append(max((similarity(sig, train_sigs[i]) for i in cands), default=0.0))
    best.sort()
    print(json.dumps({
        "train": len(train), "eval": len(evals), "exact_duplicates": n_exact,
        "max_similarity": round(best[-1], 3), "p95_similarity": round(best[int(0.95 * (len(best) - 1))], 3),
        "median_similarity": round(statistics.median(best), 3),
        "eval_items_above_0.5": sum(s > 0.5 for s in best), "eval_items_above_0.8": sum(s > 0.8 for s in best),
    }, indent=2))


if __name__ == "__main__":
    main()
