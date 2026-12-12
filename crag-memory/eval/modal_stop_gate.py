"""Gate a stop-DPO candidate against v17 on the 1,124 held-out chats (dialogs/eval.jsonl + asst-eval.jsonl), before
any benchmark. Both readers go through memory_eval's harness (date tool, recovery after a repeat or the 8-call cap),
judged by the same gpt-oss-120b, and are compared per question.

    python -m modal run --detach crag-memory/eval/modal_stop_gate.py \
        --candidate /mnt/halo/checkpoints/stop-dpo/<run>/merged --tag <tag> [--baseline <earlier tag>]
"""

import collections
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import modal

VOLUME = "/mnt/halo"
HF_HOME = f"{VOLUME}/hf"
V17 = f"{HF_HOME}/hub/models--WhitehatD--Ministral-3B-Cortex/snapshots/d2e7d7c6deb56bf0bc1082628c469b70088ae19a"
JUDGE = f"{HF_HOME}/hub/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
HELD_OUT = (f"{VOLUME}/data/crag-memory/heldout-eval.jsonl", f"{VOLUME}/data/crag-memory/heldout-asst-eval.jsonl")
SOURCE = pathlib.Path(__file__).resolve().parents[1]
REMOTE = "/w/crag-memory"
MAX_TOKENS = 8192

app = modal.App("cortex-stop-gate")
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


@app.function(image=image, gpu="H100", volumes={VOLUME: volume}, timeout=3 * 3600)
def gate(candidate: str, tag: str, limit: int = 0, baseline: str = "") -> str:
    sys.path[:0] = [REMOTE, f"{REMOTE}/eval"]
    import memory_eval as me  # noqa: PLC0415
    from openai_chat import chat_with_date_recovery  # noqa: PLC0415

    volume.reload()
    items = [json.loads(line) for path in HELD_OUT for line in open(path, encoding="utf-8")]
    items = items[::max(1, len(items) // limit)][:limit] if limit else items
    context = 32_768 + MAX_TOKENS + 1_024
    replies, saved = {}, {}
    if baseline:  # reuse v17's replies and marks from an earlier gate on the same chats
        rows = [json.loads(line) for line in open(f"{VOLUME}/eval/stop-gate/{baseline}/rows.jsonl", encoding="utf-8")]
        if [r["id"] for r in rows] != [x["id"] for x in items]:
            raise ValueError("baseline rows do not match these chats")
        saved = {"v17": rows}
    for name, model in (("v17", V17), ("candidate", candidate)):
        if name in saved:
            continue
        flags = ["--generation-config", "vllm", "--hf-overrides", json.dumps(me.MINISTRAL_SCALE)]
        reader = me.serve(model, context, flags)
        try:
            with ThreadPoolExecutor(128) as pool:
                replies[name] = list(pool.map(lambda x: chat_with_date_recovery(
                    me.URL, "m", x["messages"], "x", max_tokens=MAX_TOKENS, context_window=context), items))
        finally:
            me.stop(reader)

    judge = me.serve(JUDGE, 16_384, [])
    try:
        def mark(x, reply):
            kind = "abstention" if x["category"] == "unanswerable" else "default"
            task = {"judge": me.LME_JUDGE[kind], "q": x["question"], "a": str(x["gold"])}
            return me.judge_reply(task, reply.answer, "lme")[0]

        with ThreadPoolExecutor(128) as pool:
            marks = {n: list(pool.map(mark, items, replies[n])) for n in replies}
    finally:
        me.stop(judge)
    if saved:
        from datetool import DateReply  # noqa: PLC0415

        old = saved["v17"]
        recovered_calls = [r["v17"].get("date_calls", 0) for r in old]
        replies["v17"] = [DateReply(r["v17"]["reply"], "", r["v17"]["status"], "", c, 0,
                                    r["v17"].get("recovery_reason")) for r, c in zip(old, recovered_calls)]
        marks["v17"] = [r["v17"]["correct"] for r in old]
        replies = {"v17": replies["v17"], "candidate": replies["candidate"]}

    report = {}
    for n in replies:
        by = collections.defaultdict(collections.Counter)
        for x, r, ok in zip(items, replies[n], marks[n], strict=True):
            for key in (x["category"], "all"):
                by[key]["n"] += 1
                by[key][r.status] += 1
                by[key]["native_correct"] += ok and r.status == "native"
                by[key]["correct"] += ok
                by[key]["used_tool"] += r.date_calls > 0
                by[key][f"reason_{r.recovery_reason}"] += r.recovery_reason is not None
        report[n] = {k: dict(v) for k, v in by.items()}
    pairs = list(zip(marks["v17"], marks["candidate"], strict=True))
    report["paired"] = {"gained": sum(not a and b for a, b in pairs), "lost": sum(a and not b for a, b in pairs)}
    out = pathlib.Path(f"{VOLUME}/eval/stop-gate/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for i, x in enumerate(items):
            row = {"id": x["id"], "category": x["category"]}
            for n in replies:
                r = replies[n][i]
                row[n] = {"status": r.status, "reply": r.reply, "correct": marks[n][i], "date_calls": r.date_calls,
                          "recovery_reason": r.recovery_reason}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    volume.commit()
    return json.dumps(report)


@app.local_entrypoint()
def main(candidate: str, tag: str, limit: int = 0, baseline: str = ""):
    print(gate.remote(candidate, tag, limit, baseline))
