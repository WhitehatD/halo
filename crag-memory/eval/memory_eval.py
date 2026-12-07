"""Score a model as a long-memory reader on LongMemEval (all 500 questions, raw session history) or LoCoMo (1,540
questions, category 5 left out), with crag's date tool, judged by an open-weights model. Needs no token: the data,
the model and the judge are public, and both are served by vLLM on this machine, one after the other.

Run it in Halo's vLLM image, which has vLLM on PATH:

  docker run --rm --gpus all --ipc=host -v "$PWD:/w" -w /w --entrypoint python3 \
      public.ecr.aws/whitecircle/halo:vllm-0.32.0 crag-memory/eval/memory_eval.py \
      --model WhitehatD/Ministral-3B-Cortex --bench lme --seed 0 --work /tmp/memory-eval

--model mistralai/Ministral-3-3B-Instruct-2512-BF16 scores the base, --bench locomo the other benchmark. One H100 80 GB
holds the reader and then gpt-oss-120b, one after the other.

Prints one JSON line: the score, its parts per question type, and the counts; replies and verdicts stay in --work.
"""

import argparse
import collections
import json
import pathlib
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from openai_chat import chat, chat_with_dates  # noqa: E402

LME_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json"
URL = "http://127.0.0.1:8000/v1"
READER = ("You answer the user's question from the memory given: notes saved from earlier sessions, or the raw "
          "history of those sessions. Use only the memory. Reason briefly, then give the answer.")
# Ministral 3 scales its queries past 16,384 positions; vLLM applies it to a config.json checkpoint only when told.
MINISTRAL_SCALE = {"text_config": {"llama_4_scaling": {"original_max_position_embeddings": 16384, "beta": 0.1}}}
# LongMemEval's judge prompts (evaluate_qa.py, get_anscheck_prompt).
_LME_HEAD = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
             "response contains the correct answer. Otherwise, answer no. If the response is equivalent to the "
             "correct answer or contains all the intermediate steps to get the correct answer, you should also "
             "answer yes. If the response only contains a subset of the information required by the answer, "
             "answer no. ")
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
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {q}
Gold answer: {a}
Generated answer: {r}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG. Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script."""
LOCOMO_CATEGORY = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def _fetch(url: str, path: pathlib.Path):
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return json.loads(path.read_text(encoding="utf-8"))


def _row(rid: str, now: str, sessions: list[tuple[str, str]], question: str) -> dict:
    memory = "\n\n".join(f"### Session on {d}\n{t}" for d, t in sessions)
    user = f"Current date: {now}\n\n<memory>\n{memory}\n</memory>\n\nQuestion: {question}"
    return {"id": rid, "messages": [{"role": "system", "content": READER}, {"role": "user", "content": user}]}


def lme_items(work: pathlib.Path) -> list[dict]:
    """Each LongMemEval question over its evidence sessions in date order, with its judge prompt filled but the reply."""
    items = []
    for x in _fetch(LME_URL, work / "longmemeval_oracle.json"):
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


def needs_query_scale(model: str) -> bool:
    """True for a Ministral 3 checkpoint (its config carries llama_4_scaling_beta), whatever its repo is called."""
    local = pathlib.Path(model) / "config.json"
    path = local if local.exists() else pathlib.Path(hf_hub_download(model, "config.json"))
    config = json.loads(path.read_text(encoding="utf-8"))
    rope = config.get("text_config", config).get("rope_parameters") or {}
    return "llama_4_scaling_beta" in rope


def _final_channel(text: str) -> str:
    """The judge's verdict alone. vLLM here serves gpt-oss without its reasoning parser, so the reply carries the
    harmony analysis channel too ("analysis...assistantfinalyes"); a yes/no or CORRECT/WRONG inside the analysis
    must not decide the verdict."""
    return text.rsplit("assistantfinal", 1)[-1]


def _answer_line(reply: str) -> str:
    lines = re.findall(r"(?im)^\W*answer\s*[:：]\s*(.+)$", reply)
    return lines[-1] if lines else reply[-1500:]


def judge_reply(item: dict, reply: str, bench: str) -> tuple[bool, str]:
    """(correct, the judge's full reply) for one reader reply, from the judge served at URL."""
    if not reply.strip() or reply.startswith("[error:"):
        return False, ""
    shown = _answer_line(reply) if bench == "locomo" else reply
    prompt = item["judge"].format(q=item["q"], a=item["a"], r=shown)
    # Effort medium agreed with two API judges on 98.1% of 5,601 replies they agree on, low on 97.5%.
    text = chat(URL, "m", [{"role": "user", "content": prompt}], "x", max_tokens=4000,
                extra={"reasoning_effort": "medium"})[0]
    said = _final_channel(text)
    if bench == "locomo":
        return "CORRECT" in said.upper() and "WRONG" not in said.upper(), text
    words = re.findall(r"\b(yes|no)\b", said.lower())
    return bool(words) and words[-1] == "yes", text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub id or local path of the reader")
    parser.add_argument("--bench", choices=("lme", "locomo"), default="lme")
    parser.add_argument("--judge", default="openai/gpt-oss-120b")
    parser.add_argument("--work", default="/tmp/memory-eval", help="downloads, replies and verdicts; outside the repo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=None, help="score the first N questions only (a smoke run)")
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    work = pathlib.Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    items = (lme_items(work) if args.bench == "lme" else locomo_items(work))[: args.limit]
    tag = f"{args.bench}-{re.sub(r'[^A-Za-z0-9]+', '_', args.model).strip('_')}-s{args.seed}"

    reader = serve(args.model, 65536 if args.bench == "locomo" else 32768,
                   ["--hf-overrides", json.dumps(MINISTRAL_SCALE)] if needs_query_scale(args.model) else [])
    try:
        def answer(item: dict) -> str:
            try:
                return chat_with_dates(URL, "m", item["messages"], "x", seed=args.seed,
                                       max_tokens=args.max_tokens, temperature=args.temperature)[0]
            except Exception as err:  # noqa: BLE001 - a failed question scores wrong; the rest go on
                return f"[error: {str(err)[:200]}]"

        with ThreadPoolExecutor(args.workers) as pool:
            replies = list(pool.map(answer, items))
    finally:
        stop(reader)

    judge = serve(args.judge, 16384, [])
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            correct, verdicts = (list(x) for x in zip(*pool.map(lambda p: judge_reply(*p, args.bench),
                                                                 zip(items, replies, strict=True)), strict=True))
    finally:
        stop(judge)

    with open(work / f"{tag}.jsonl", "w", encoding="utf-8") as f:
        for item, reply, ok, said in zip(items, replies, correct, verdicts, strict=True):
            f.write(json.dumps({"id": item["id"], "type": item["type"], "reply": reply, "correct": ok, "judge": said},
                               ensure_ascii=False) + "\n")
    parts = collections.defaultdict(lambda: [0, 0])
    for item, ok in zip(items, correct, strict=True):
        parts[item["type"]][0] += ok
        parts[item["type"]][1] += 1
    print(json.dumps({"bench": args.bench, "model": args.model, "judge": args.judge, "seed": args.seed,
                      "correct": sum(correct), "total": len(items), "accuracy": round(sum(correct) / len(items), 4),
                      "by_type": {k: f"{a}/{n}" for k, (a, n) in sorted(parts.items())},
                      "errors": sum(r.startswith("[error:") for r in replies)}))


if __name__ == "__main__":
    main()
