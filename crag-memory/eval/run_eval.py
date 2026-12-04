"""Score a model on memory-QA items through any OpenAI-compatible chat endpoint (vLLM, Nebius, OpenRouter).

python crag-memory/eval/run_eval.py --items eval.jsonl --model <id> --base_url http://localhost:8000/v1 --out out.jsonl
"""

import argparse
import collections
import json
import os
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from grade import final_answer, grade  # noqa: E402
from openai_chat import chat, chat_with_dates  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base_url", default="http://localhost:8000/v1")
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY", help="env var holding the key; local vLLM needs none")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--date_tool", action="store_true", help="run the model's <date> calls (vLLM only)")
    parser.add_argument("--out", required=True, help="JSONL of replies and grades")
    args = parser.parse_args()

    items = [json.loads(line) for line in open(args.items, encoding="utf-8")][: args.limit]
    key = os.environ.get(args.api_key_env, "none")

    def run(item: dict) -> dict:
        ask = chat_with_dates if args.date_tool else chat
        reply, usage = ask(args.base_url, args.model, item["messages"], key, seed=args.seed,
                           max_tokens=args.max_tokens, temperature=args.temperature)
        return {"id": item["id"], "qtype": item["qtype"], "gold": item["gold"], "answer": final_answer(reply),
                "correct": grade(reply, item["gold"]), "usage": usage, "reply": reply}

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, items))
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_type = collections.defaultdict(list)
    for r in results:
        by_type[r["qtype"]].append(r["correct"])
    summary = {"model": args.model, "seed": args.seed, "n": len(results),
               "accuracy": round(sum(r["correct"] for r in results) / len(results), 4),
               "no_answer_line": sum(r["answer"] is None for r in results),
               "tokens_in": sum(r["usage"].get("prompt_tokens", 0) for r in results),
               "tokens_out": sum(r["usage"].get("completion_tokens", 0) for r in results),
               "by_type": {t: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)} for t, v in sorted(by_type.items())}}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
