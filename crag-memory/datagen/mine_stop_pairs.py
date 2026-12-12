"""Mine on-policy stop/continue decisions from Cortex v17 at every date-tool result, on training prompts only.

For each prompt v17 answers once greedily and several times sampled, with the date tool. After every tool result the
reply is also forced to finish ("Answer:" with the tool off), and gpt-oss-120b judges each forced and native answer
against the training row's own answer. The records feed build_stop_pairs.py.

    python -m modal run --detach crag-memory/datagen/mine_stop_pairs.py --limit 6000
"""

import json
import pathlib
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import modal

VOLUME = "/mnt/halo"
HF_HOME = f"{VOLUME}/hf"
V17 = f"{HF_HOME}/hub/models--WhitehatD--Ministral-3B-Cortex/snapshots/d2e7d7c6deb56bf0bc1082628c469b70088ae19a"
JUDGE = f"{HF_HOME}/hub/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
TRAIN = f"{VOLUME}/data/crag-memory/sft-train-v17.jsonl"
OUT = f"{VOLUME}/data/crag-memory/stop-mine"
SOURCE = pathlib.Path(__file__).resolve().parents[1]
REMOTE = "/w/crag-memory"
MAX_PROMPT_CHARS = 48_000  # about 12k tokens: keeps DPO rows short enough to train in minutes
SAMPLES = 4  # one greedy reply and three at temperature 0.7
REPLY_TOKENS = 4096
FORCED_TOKENS = 200

app = modal.App("cortex-stop-mine")
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0",
                              setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'])
    .entrypoint([])
    .run_commands("python3 -m pip install --no-cache-dir grpclib")
    .env({"HF_HOME": HF_HOME, "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"})
)
for name in ("datetool.py", "openai_chat.py", "eval/memory_eval.py"):
    image = image.add_local_file(SOURCE / name, f"{REMOTE}/{name}")


def select_rows(rows: list[dict], limit: int) -> list[dict]:
    """Training rows whose v17 target used the date tool, short enough to train on, with a question and an answer."""
    picked = []
    for i, row in enumerate(rows):
        *prompt, target = row["messages"]
        user, target = prompt[-1]["content"], target["content"]
        answer = re.findall(r"(?m)^Answer:\s*(.+)$", target)
        size = sum(len(m["content"]) for m in prompt)
        if "<date>" in target and "Question: " in user and answer and size <= MAX_PROMPT_CHARS:
            picked.append({"row": i, "source": row["source"], "messages": prompt,
                           "question": user.rsplit("Question: ", 1)[1].strip(), "gold": answer[-1].strip()})
    random.Random(0).shuffle(picked)
    return picked[:limit]


def sample_reply(url: str, item: dict, seed: int, temperature: float) -> dict:
    """One reply with the date tool, keeping every generated segment so each result is a decision point."""
    from datetool import CLOSE, MAX_CALLS, OPEN, evaluate  # noqa: PLC0415 - remote-only module path
    from openai_chat import complete_with_date_prefix  # noqa: PLC0415

    trace, segments, boundaries, used = "", [], [], 0
    while True:
        part = complete_with_date_prefix(url, "m", item["messages"], "x", trace, seed=seed,
                                         max_tokens=max(1, REPLY_TOKENS - used), temperature=temperature)
        used += part.completion_tokens
        segments.append(part.text)
        is_call = part.stop_reason == CLOSE and OPEN in part.text
        if not is_call or len(boundaries) == MAX_CALLS or used >= REPLY_TOKENS:
            return {"seed": seed, "temperature": temperature, "trace": trace, "segments": segments,
                    "boundaries": boundaries, "stalled": is_call, "finish_reason": part.finish_reason}
        expr = part.text.rsplit(OPEN, 1)[1][: -len(CLOSE)]
        trace += f"{part.text} = {evaluate(expr)}\n"
        boundaries.append(len(trace))


def forced_answer(url: str, item: dict, prefix: str) -> str:
    """v17's own finish from `prefix` with the tool off, continuing a blank line and "Answer:"."""
    from datetool import with_rule  # noqa: PLC0415
    from openai_chat import _date_completion  # noqa: PLC0415

    part = _date_completion(url, "m", with_rule(item["messages"]), "x", seed=0,
                            max_tokens=FORCED_TOKENS, temperature=0.0, context_window=None,
                            prefix=prefix + "\nAnswer:")
    return part.text if part.finish_reason == "stop" else ""


@app.function(image=image, gpu="H100", volumes={VOLUME: volume}, timeout=8 * 3600)
def mine(limit: int, tag: str) -> str:
    sys.path.insert(0, REMOTE)
    sys.path.insert(0, f"{REMOTE}/eval")
    import memory_eval as me  # noqa: PLC0415
    from datetool import _terminal_answer  # noqa: PLC0415

    volume.reload()
    rows = [json.loads(line) for line in open(TRAIN, encoding="utf-8")]
    items = select_rows(rows, limit)
    out = pathlib.Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    reader = me.serve(V17, 16_384 + REPLY_TOKENS + 1_024,
                      ["--generation-config", "vllm", "--hf-overrides", json.dumps(me.MINISTRAL_SCALE),
                       "--max-num-seqs", "256"])
    try:
        jobs = [(item, s) for item in items for s in range(SAMPLES)]
        with ThreadPoolExecutor(256) as pool:
            replies = list(pool.map(lambda j: sample_reply(me.URL, j[0], j[1], 0.0 if j[1] == 0 else 0.7), jobs))
        for (item, _), reply in zip(jobs, replies, strict=True):
            item.setdefault("replies", []).append(reply)
        prefixes = sorted({(i, r["trace"][:b]) for i, item in enumerate(items) for r in item["replies"]
                           for b in r["boundaries"]})
        print(f"{len(jobs)} replies, {len(prefixes)} decision points, {time.time() - started:.0f}s", flush=True)
        with ThreadPoolExecutor(256) as pool:
            forced = dict(zip(prefixes, pool.map(lambda p: forced_answer(me.URL, items[p[0]], p[1]), prefixes)))
    finally:
        me.stop(reader)

    for i, item in enumerate(items):
        for r in item["replies"]:
            r["forced"] = [forced[(i, r["trace"][:b])] for b in r["boundaries"]]
            r["native"] = "" if r["stalled"] else _terminal_answer(r["segments"][-1], r["trace"])

    judge = me.serve(JUDGE, 16_384, [])
    try:
        def verdict(item: dict, answer: str) -> bool:
            kind = "abstention" if item["source"].endswith("unanswerable") else "default"
            task = {"judge": me.LME_JUDGE[kind], "q": item["question"], "a": item["gold"]}
            return me.judge_reply(task, answer, "lme")[0] if answer.strip() else False

        tasks = [(item, r, k, ans) for item in items for r in item["replies"]
                 for k, ans in [*enumerate(r["forced"]), ("native", r["native"])]]
        with ThreadPoolExecutor(128) as pool:
            marks = list(pool.map(lambda t: verdict(t[0], t[3]), tasks))
    finally:
        me.stop(judge)
    for (item, r, k, _), ok in zip(tasks, marks, strict=True):
        if k == "native":
            r["native_correct"] = ok
        else:
            r.setdefault("forced_correct", [None] * len(r["forced"]))[k] = ok

    path = out / f"{tag}.jsonl"
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
    volume.commit()
    stalled = sum(r["stalled"] for item in items for r in item["replies"])
    summary = {"prompts": len(items), "replies": len(jobs), "stalled": stalled, "decision_points": len(prefixes),
               "seconds": round(time.time() - started), "path": str(path)}
    print(json.dumps(summary), flush=True)
    return json.dumps(summary)


@app.local_entrypoint()
def main(limit: int = 6000, tag: str = "v17-mine"):
    print(mine.remote(limit, tag))
