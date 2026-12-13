"""Score a model as a long-memory reader on LongMemEval (all 500 questions, raw session history) or LoCoMo (1,540
questions, category 5 left out), with crag's date tool, judged by an open-weights model. Needs no token: the data,
the model and the judge are public, and both are served by vLLM on this machine, one after the other.

Run it in Halo's vLLM image, which has vLLM on PATH:

  docker run --rm --gpus all --ipc=host -v "$PWD:/w" -w /w --entrypoint python3 \
      public.ecr.aws/whitecircle/halo:vllm-0.32.0 crag-memory/eval/memory_eval.py \
      --model WhitehatD/Ministral-3B-Cortex --bench lme --seed 0 --work /tmp/memory-eval

--model mistralai/Ministral-3-3B-Instruct-2512-BF16 scores the base, --bench locomo the other benchmark. One H100 80 GB
holds the reader and then gpt-oss-120b, one after the other.

Only terminal answers are graded. The JSON summary separates native and recovered answers. Versioned transcripts
and verdicts stay in --work. Use the same --max_tokens for every model in a comparison and check budget_limited
at a larger shared budget before treating the scores as insensitive to the cap.
"""

import argparse
import collections
import json
import pathlib
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from datetool import DateReply  # noqa: E402
from openai_chat import chat, chat_with_date_recovery  # noqa: E402

LME_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json"
URL = "http://127.0.0.1:8000/v1"
EVAL_PROTOCOL = "date-recovery-v4"
DEFAULT_READER_TOKENS = 16_384
READER_PROMPT_WINDOW = {"lme": 32_768, "locomo": 65_536}
TOOL_CONTEXT_HEADROOM = 1_024
JUDGE_MAX_TOKENS = 4_000
JUDGE_PROMPT_HEADROOM = 2_048
READER = ("You answer the user's question from the memory given: notes saved from earlier sessions, or the raw "
          "history of those sessions. Use only the memory. Reason briefly, then give the answer.")
# Ministral 3 scales its queries past 16,384 positions; vLLM applies it to a config.json checkpoint only when told.
MINISTRAL_SCALE = {"text_config": {"llama_4_scaling": {"original_max_position_embeddings": 16384, "beta": 0.1}}}
# Adapted from LongMemEval's judge prompts (evaluate_qa.py, get_anscheck_prompt).
_LME_HEAD = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
             "model states the correct answer or an equivalent answer. Otherwise, answer no. If the response only "
             "contains a subset of the information required by the answer, answer no. ")
_LME_TAIL = "\n\nQuestion: {q}\n\nCorrect Answer: {a}\n\nModel Response: {r}\n\nIs the model response correct? Answer yes or no only."
LME_JUDGE = {
    "default": _LME_HEAD + _LME_TAIL,
    "temporal-reasoning": _LME_HEAD + (
        "In addition, do not penalize off-by-one errors for the number of days. If the question asks for the "
        "number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when "
        "the answer is 18), the model's response is still correct. ") + _LME_TAIL,
    "knowledge-update": (
        "I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
        "response contains the correct answer. Otherwise, answer no. If the response contains some previous "
        "information along with an updated answer, the response should be considered as correct as long as the "
        "updated answer is the required answer.") + _LME_TAIL,
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and a response from a model. "
        "Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does "
        "not need to reflect all the points in the rubric. The response is correct as long as it recalls and "
        "utilizes the user's personal information correctly.\n\nQuestion: {q}\n\nRubric: {a}\n\nModel Response: "
        "{r}\n\nIs the model response correct? Answer yes or no only."),
    "abstention": (
        "I will give you an unanswerable question, an explanation, and a response from a model. Please answer "
        "yes if the model correctly identifies the question as unanswerable. The model could say that the "
        "information is incomplete, or some other information is given but the asked information is not.\n\n"
        "Question: {q}\n\nExplanation: {a}\n\nModel Response: {r}\n\nDoes the model correctly identify the "
        "question as unanswerable? Answer yes or no only."),
}
# The Mem0 paper's LoCoMo judge (evaluation/metrics/llm_judge.py).
LOCOMO_JUDGE = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data: (1) a question (posed by one user to another user), (2) a 'gold' (ground truth) answer, (3) a generated answer which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations. The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer can use different wording or give more detail. Count it as CORRECT if it gives the same answer.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {q}
Gold answer: {a}
Generated answer: {r}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG. Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script."""
LOCOMO_CATEGORY = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
JUDGE_ANSWER_RULE = ("Grade only the answer explicitly stated by the model. Intermediate reasoning, tool output, "
                     "or sharing the topic without answering is insufficient. A stated answer may be unlabelled.")


def _fetch(url: str, path: pathlib.Path):
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return json.loads(path.read_text(encoding="utf-8"))


def _row(rid: str, now: str, sessions: list[tuple[str, str]], question: str) -> dict:
    memory = "\n\n".join(f"### Session on {d}\n{t}" for d, t in sessions)
    user = f"Current date: {now}\n\n<memory>\n{memory}\n</memory>\n\nQuestion: {question}"
    return {"id": rid, "messages": [{"role": "system", "content": READER}, {"role": "user", "content": user}]}


def lme_items(work: pathlib.Path, *, dataset_path: pathlib.Path | None = None) -> list[dict]:
    """Each LongMemEval question over its evidence sessions in date order, with its judge prompt filled but the reply."""
    items = []
    data = (_fetch(LME_URL, work / "longmemeval_oracle.json") if dataset_path is None
            else json.loads(dataset_path.read_text(encoding="utf-8")))
    for x in data:
        sessions = [(d, "\n\n".join(f"{t['role'].upper()}: {t['content']}" for t in s))
                    for d, s in sorted(zip(x["haystack_dates"], x["haystack_sessions"], strict=True))]
        kind = "abstention" if x["question_id"].endswith("_abs") else x["question_type"]
        items.append({**_row(x["question_id"], x["question_date"], sessions, x["question"]), "type": x["question_type"],
                      "judge": LME_JUDGE.get(kind, LME_JUDGE["default"]), "q": x["question"], "a": str(x["answer"])})
    return items


def locomo_items(work: pathlib.Path) -> list[dict]:
    """Each LoCoMo question of categories 1-4 over its whole conversation, asked on the last session's date."""
    items = []
    for x in _fetch(LOCOMO_URL, work / "locomo10.json"):
        c = x["conversation"]
        order = sorted(int(k.split("_")[1]) for k in c if re.fullmatch(r"session_\d+", k))

        def turn(t: dict) -> str:
            photo = f" [shares a photo: {t['blip_caption']}]" if t.get("blip_caption") else ""
            return f"{t['speaker'].upper()}: {t['text']}{photo}"

        sessions = [(c[f"session_{i}_date_time"], "\n".join(turn(t) for t in c[f"session_{i}"])) for i in order]
        for j, qa in enumerate(x["qa"]):
            if qa["category"] in LOCOMO_CATEGORY:
                items.append({**_row(f"{x['sample_id']}|{j}", sessions[-1][0], sessions, qa["question"]),
                              "type": LOCOMO_CATEGORY[qa["category"]], "judge": LOCOMO_JUDGE, "q": qa["question"],
                              "a": str(qa["answer"])})
    return items


def serve(model: str, max_len: int, extra: list[str]) -> subprocess.Popen:
    """A vLLM server for `model` on port 8000, returned once it answers."""
    proc = subprocess.Popen(["vllm", "serve", model, "--served-model-name", "m", "--port", "8000",
                             "--max-model-len", str(max_len), "--enable-prefix-caching", *extra])
    deadline = time.time() + 3600
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"vLLM exited with code {proc.returncode} while loading {model}")
        try:
            urllib.request.urlopen(URL + "/models", timeout=5)
            return proc
        except OSError:
            time.sleep(5)
    proc.terminate()
    raise SystemExit(f"vLLM did not load {model} within an hour")


def stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()


def needs_query_scale(model: str, *, revision: str | None = None) -> bool:
    """True for a Ministral 3 checkpoint (its config carries llama_4_scaling_beta), whatever its repo is called."""
    local = pathlib.Path(model) / "config.json"
    path = local if local.exists() else pathlib.Path(hf_hub_download(model, "config.json", revision=revision))
    config = json.loads(path.read_text(encoding="utf-8"))
    rope = config.get("text_config", config).get("rope_parameters") or {}
    return "llama_4_scaling_beta" in rope


def _final_channel(text: str) -> str:
    """The judge's verdict alone. vLLM here serves gpt-oss without its reasoning parser, so the reply carries the
    harmony analysis channel too ("analysis...assistantfinalyes"); a yes/no or CORRECT/WRONG inside the analysis
    must not decide the verdict."""
    return text.rsplit("assistantfinal", 1)[-1]


def judge_prompt(item: dict, answer: str) -> str:
    return JUDGE_ANSWER_RULE + "\n\n" + item["judge"].format(q=item["q"], a=item["a"], r=answer)


def judge_reply(item: dict, answer: str, bench: str) -> tuple[bool, str]:
    """Return correctness and the judge's reply for the extracted terminal answer."""
    if not answer.strip():
        return False, ""
    prompt = judge_prompt(item, answer)
    # Effort medium agreed with two API judges on 98.1% of 5,601 replies they agree on, low on 97.5%.
    text = chat(URL, "m", [{"role": "user", "content": prompt}], "x", max_tokens=JUDGE_MAX_TOKENS,
                extra={"reasoning_effort": "medium"})[0]
    said = _final_channel(text)
    if bench == "locomo":
        if verdict := re.search(r"\b(correct|wrong)\b\W*$", said, re.I):
            return verdict[1].lower() == "correct", text
    elif verdict := re.fullmatch(r"\W*(yes|no)\W*", said, re.I):
        return verdict[1].lower() == "yes", text
    raise ValueError(f"judge did not return a valid {bench} verdict for {item.get('id', item['q'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub id or local path of the reader")
    parser.add_argument("--bench", choices=("lme", "locomo"), default="lme")
    parser.add_argument("--judge", default="openai/gpt-oss-120b")
    parser.add_argument("--work", default="/tmp/memory-eval", help="downloads, replies and verdicts; outside the repo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_READER_TOKENS,
                        help="total generated tokens per question, including recovery (default: %(default)s)")
    parser.add_argument("--limit", type=int, default=None, help="score the first N questions only (a smoke run)")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--fewshot", type=pathlib.Path, default=None,
                        help="JSON list of {user, assistant} worked examples put before each question (a prompt-only "
                             "control for the base model)")
    args = parser.parse_args()
    if args.max_tokens < 2:
        parser.error("--max_tokens must allow at least one generation token and one recovery token")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    work = pathlib.Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    items = (lme_items(work) if args.bench == "lme" else locomo_items(work))[: args.limit]
    if not items:
        raise SystemExit(f"no questions loaded for {args.bench}")
    model_tag = re.sub(r"[^A-Za-z0-9]+", "_", args.model).strip("_")
    tag = f"{args.bench}-{model_tag}-{EVAL_PROTOCOL}-s{args.seed}-t{args.temperature:g}-n{args.max_tokens}"
    if args.limit is not None:
        tag += f"-limit{args.limit}"
    if args.fewshot is not None:
        shots = json.loads(args.fewshot.read_text(encoding="utf-8"))
        turns = [m for x in shots for m in ({"role": "user", "content": x["user"]},
                                             {"role": "assistant", "content": x["assistant"]})]
        items = [{**x, "messages": [x["messages"][0], *turns, *x["messages"][1:]]} for x in items]
        tag += f"-fewshot{len(shots)}"

    reader_context = READER_PROMPT_WINDOW[args.bench] + args.max_tokens + TOOL_CONTEXT_HEADROOM
    reader_flags = ["--generation-config", "vllm"]
    if needs_query_scale(args.model):
        reader_flags += ["--hf-overrides", json.dumps(MINISTRAL_SCALE)]
    reader = serve(args.model, reader_context, reader_flags)
    try:
        def answer(item: dict) -> DateReply:
            return chat_with_date_recovery(URL, "m", item["messages"], "x", seed=args.seed,
                                           max_tokens=args.max_tokens, temperature=args.temperature,
                                           context_window=reader_context)

        with ThreadPoolExecutor(args.workers) as pool:
            replies = list(pool.map(answer, items))
    finally:
        stop(reader)

    judge_context = max(16_384, args.max_tokens + JUDGE_MAX_TOKENS + JUDGE_PROMPT_HEADROOM)
    judge = serve(args.judge, judge_context, [])
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            verdicts = list(pool.map(lambda item, reply: judge_reply(item, reply.answer, args.bench), items, replies))
    finally:
        stop(judge)

    parts = collections.defaultdict(lambda: [0, 0])
    correct_by_status = collections.Counter()
    with open(work / f"{tag}.jsonl", "w", encoding="utf-8") as f:
        for item, reply, (ok, said) in zip(items, replies, verdicts, strict=True):
            f.write(json.dumps({"id": item["id"], "type": item["type"], **asdict(reply), "correct": ok, "judge": said},
                               ensure_ascii=False) + "\n")
            parts[item["type"]][0] += ok
            parts[item["type"]][1] += 1
            correct_by_status[reply.status] += ok
    correct = correct_by_status.total()
    total = len(items)
    completion_tokens = sorted(r.completion_tokens for r in replies)
    print(json.dumps({  # noqa: T201 - command output
        "protocol": EVAL_PROTOCOL, "bench": args.bench, "model": args.model, "judge": args.judge,
        "seed": args.seed, "temperature": args.temperature, "max_tokens": args.max_tokens,
        "reader_context": reader_context, "judge_context": judge_context, "judge_max_tokens": JUDGE_MAX_TOKENS,
        "correct": correct, "total": total, "accuracy": round(correct / total, 4),
        "native_correct": correct_by_status["native"], "native_accuracy": round(correct_by_status["native"] / total, 4),
        "recovered_correct": correct_by_status["recovered"],
        "outcomes": collections.Counter(r.status for r in replies),
        "finish_reasons": collections.Counter(r.finish_reason for r in replies),
        "recovery_reasons": collections.Counter(r.recovery_reason for r in replies if r.recovery_reason is not None),
        "budget_limited": sum("length" in (r.recovery_reason, r.finish_reason) for r in replies),
        "completion_tokens": {
            "p50": statistics.median(completion_tokens), "p95": completion_tokens[(95 * total - 1) // 100],
            "max": completion_tokens[-1], "total": sum(completion_tokens),
            "recovery_total": sum(r.recovery_completion_tokens for r in replies),
        },
        "by_type": {k: f"{a}/{n}" for k, (a, n) in sorted(parts.items())},
    }))


if __name__ == "__main__":
    main()
