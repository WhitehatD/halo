"""Score a thinking model at the settings its own model card recommends, on the same questions and judge as
memory_eval.py: thinking on and parsed apart by vLLM's reasoning parser, no date tool, the card's sampling, and room
for long reasoning. Only the final answer (vLLM's `content`, after the reasoning) reaches the judge.

    python crag-memory/eval/thinking_eval.py --model Qwen/Qwen3.5-4B --bench lme --seed 0 --work /tmp/memory-eval
"""

import argparse
import collections
import json
import pathlib
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import memory_eval as me  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from openai_chat import _chat  # noqa: E402

# From each model card: the serving flags and the sampling it recommends for thinking mode.
PROFILES = {
    "Qwen/Qwen3.5-4B": {
        "serve": ["--reasoning-parser", "qwen3"],
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5},
    },
    "mistralai/Ministral-3-3B-Reasoning-2512": {
        "serve": ["--tokenizer_mode", "mistral", "--config_format", "mistral", "--load_format", "mistral",
                  "--reasoning-parser", "mistral"],
        "sampling": {"temperature": 0.7, "top_p": 0.95},
        # The card's SYSTEM_PROMPT.txt turns thinking on; without it the model answers directly.
        "system_prompt_file": "SYSTEM_PROMPT.txt",
    },
}
MAX_TOKENS = 32_768


def with_card_system_prompt(messages: list[dict], model: str, filename: str) -> list[dict]:
    """Append the card's system prompt to ours, its [THINK] block as a closed thinking chunk, as the card shows."""
    text = pathlib.Path(hf_hub_download(model, filename)).read_text(encoding="utf-8")
    head, rest = text.split("[THINK]", 1)
    thinking, tail = rest.split("[/THINK]", 1)
    system = {"role": "system", "content": [
        {"type": "text", "text": messages[0]["content"] + "\n\n" + head},
        {"type": "thinking", "thinking": thinking, "closed": True},
        {"type": "text", "text": tail},
    ]}
    return [system, *messages[1:]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(PROFILES))
    parser.add_argument("--bench", choices=("lme", "locomo"), default="lme")
    parser.add_argument("--judge", default="openai/gpt-oss-120b")
    parser.add_argument("--work", default="/tmp/memory-eval")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    profile = PROFILES[args.model]
    work = pathlib.Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    items = (me.lme_items(work) if args.bench == "lme" else me.locomo_items(work))[: args.limit]
    if "system_prompt_file" in profile:
        for item in items:
            item["messages"] = with_card_system_prompt(item["messages"], args.model, profile["system_prompt_file"])
    context = me.READER_PROMPT_WINDOW[args.bench] + MAX_TOKENS + me.TOOL_CONTEXT_HEADROOM

    reader = me.serve(args.model, context, profile["serve"])
    try:
        def answer(item: dict) -> dict:
            choice, usage = _chat(me.URL, "m", item["messages"], "x", seed=args.seed, max_tokens=MAX_TOKENS,
                                  temperature=profile["sampling"]["temperature"],
                                  extra={k: v for k, v in profile["sampling"].items() if k != "temperature"})
            message = choice["message"]
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            content = message.get("content") or ""
            return {"answer": content.strip() if choice["finish_reason"] == "stop" else "", "reply": content,
                    "reasoning": reasoning, "finish_reason": choice["finish_reason"],
                    "completion_tokens": usage.get("completion_tokens", 0)}

        with ThreadPoolExecutor(args.workers) as pool:
            replies = list(pool.map(answer, items))
    finally:
        me.stop(reader)

    judge = me.serve(args.judge, max(16_384, 8_192 + me.JUDGE_MAX_TOKENS + me.JUDGE_PROMPT_HEADROOM), [])
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            verdicts = list(pool.map(lambda i, r: me.judge_reply(i, r["answer"], args.bench), items, replies))
    finally:
        me.stop(judge)

    tag = f"{args.bench}-{re.sub(r'[^A-Za-z0-9]+', '_', args.model)}-thinking-card-s{args.seed}-n{MAX_TOKENS}"
    tag += f"-limit{args.limit}" if args.limit else ""
    parts = collections.defaultdict(lambda: [0, 0])
    with open(work / f"{tag}.jsonl", "w", encoding="utf-8") as f:
        for item, reply, (ok, said) in zip(items, replies, verdicts, strict=True):
            f.write(json.dumps({"id": item["id"], "type": item["type"], **reply, "correct": ok, "judge": said},
                               ensure_ascii=False) + "\n")
            parts[item["type"]][0] += ok
            parts[item["type"]][1] += 1
    tokens = sorted(r["completion_tokens"] for r in replies)
    correct = sum(ok for ok, _ in verdicts)
    print(json.dumps({  # noqa: T201 - command output
        "protocol": "thinking-card", "bench": args.bench, "model": args.model, "judge": args.judge, "seed": args.seed,
        "sampling": profile["sampling"], "max_tokens": MAX_TOKENS, "correct": correct, "total": len(items),
        "accuracy": round(correct / len(items), 4),
        "finish_reasons": collections.Counter(r["finish_reason"] for r in replies),
        "completion_tokens": {"p50": statistics.median(tokens), "max": tokens[-1], "total": sum(tokens)},
        "by_type": {k: f"{a}/{n}" for k, (a, n) in sorted(parts.items())},
    }))


if __name__ == "__main__":
    main()
