"""LongMemEval or LoCoMo replies from a running llama-server (the 4-bit GGUF), through the same date tool and stop as
memory_eval.py (protocol date-recovery-v4). llama-server's chat route does not continue a final assistant message, so
the chat is rendered once with the model's own template (/apply-template) and continued as raw text on /completion,
as vLLM's continue_final_message does. Writes replies only; judge_replies.py scores them with the same judge.

    llama-server -m <q4.gguf> -ngl 99 -np 2 -c 98304 -ctk q8_0 -ctv q8_0 --jinja -fa on --port 8080
    python crag-memory/eval/llamacpp_replies.py --bench lme --out replies.jsonl
"""

import argparse
import json
import pathlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import memory_eval as me  # noqa: E402
from datetool import CLOSE, DateCompletion, run_with_recovery, with_answer_prefix, with_rule  # noqa: E402

SERVER = "http://127.0.0.1:8080"


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(SERVER + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.load(resp)


def reply(item: dict, max_tokens: int):
    head = post("/apply-template", {"messages": with_rule(item["messages"])})["prompt"].removeprefix("<s>")

    def complete(prefix: str, budget: int, tools_enabled: bool) -> DateCompletion:
        text = prefix if tools_enabled else with_answer_prefix(prefix)
        body = {"prompt": head + text, "n_predict": budget, "temperature": 0, "cache_prompt": True}
        if tools_enabled:
            body["stop"] = [CLOSE]
        out = post("/completion", body)
        content, kind = out["content"], out.get("stop_type")
        if kind == "word" and out.get("stopping_word") == CLOSE:
            return DateCompletion(content + CLOSE, "stop", CLOSE, out.get("tokens_predicted", 0))
        return DateCompletion(content, "length" if kind == "limit" else "stop", None, out.get("tokens_predicted", 0))

    return run_with_recovery(complete, max_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", choices=("lme", "locomo"), default="lme")
    parser.add_argument("--work", default="D:/playground/halo-data/memeval-all/memeval-debug")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max_tokens", type=int, default=me.DEFAULT_READER_TOKENS)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    work = pathlib.Path(args.work)
    items = me.lme_items(work) if args.bench == "lme" else me.locomo_items(work)
    out = pathlib.Path(args.out)
    done = {json.loads(line)["id"] for line in out.open(encoding="utf-8")} if out.exists() else set()
    todo = [x for x in items if x["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    with ThreadPoolExecutor(args.workers) as pool, out.open("a", encoding="utf-8") as f:
        for n, (item, r) in enumerate(zip(todo, pool.map(lambda x: reply(x, args.max_tokens), todo)), 1):
            f.write(json.dumps({"id": item["id"], "type": item["type"], **asdict(r)}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    main()
