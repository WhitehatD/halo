"""Score saved replies with memory_eval.py's judge (gpt-oss-120b, reasoning effort medium, the same prompts), for
readers that cannot be served by vLLM, such as the 4-bit GGUF on llama.cpp.

    python crag-memory/eval/judge_replies.py --bench lme --replies replies.jsonl --tag lme-cortex-q4 --work /tmp/w
"""

import argparse
import collections
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import memory_eval as me  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", choices=("lme", "locomo"), default="lme")
    parser.add_argument("--replies", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--judge", default="openai/gpt-oss-120b")
    parser.add_argument("--work", default="/tmp/memory-eval")
    args = parser.parse_args()
    work = pathlib.Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    items = {x["id"]: x for x in (me.lme_items(work) if args.bench == "lme" else me.locomo_items(work))}
    replies = [json.loads(line) for line in open(args.replies, encoding="utf-8")]
    if {r["id"] for r in replies} != set(items):
        raise SystemExit(f"replies cover {len(replies)} of {len(items)} questions")
    judge = me.serve(args.judge, 16_384, [])
    try:
        with ThreadPoolExecutor(64) as pool:
            verdicts = list(pool.map(lambda r: me.judge_reply(items[r["id"]], r["answer"], args.bench), replies))
    finally:
        me.stop(judge)
    parts = collections.defaultdict(lambda: [0, 0])
    status = collections.Counter()
    with open(work / f"{args.tag}.jsonl", "w", encoding="utf-8") as f:
        for r, (ok, said) in zip(replies, verdicts, strict=True):
            f.write(json.dumps({**r, "correct": ok, "judge": said}, ensure_ascii=False) + "\n")
            parts[r["type"]][0] += ok
            parts[r["type"]][1] += 1
            status[r["status"]] += ok
    print(json.dumps({"protocol": me.EVAL_PROTOCOL, "bench": args.bench, "tag": args.tag, "judge": args.judge,  # noqa: T201
                      "correct": status.total(), "total": len(replies), "native_correct": status["native"],
                      "outcomes": collections.Counter(r["status"] for r in replies),
                      "by_type": {k: f"{a}/{n}" for k, (a, n) in sorted(parts.items())}}))


if __name__ == "__main__":
    main()
