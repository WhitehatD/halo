"""Turn mine_stop_pairs.py records into stop/continue preference pairs over v17's own text.

At a decision point (right after a date-tool result) the prefix is the reply so far. v17's forced finish there was
judged; its actual next action is the following segment.
- stop pair: the forced finish is right and v17 made another call instead. Chosen: the finish. Rejected: the call.
  Only the first such point of a reply counts, the moment the surplus calculation starts.
- continue pair: the forced finish is wrong, v17 made another call, and the reply later reached a right answer.
  Chosen: the call. Rejected: the premature finish.

    python crag-memory/datagen/build_stop_pairs.py mined.jsonl pairs-dir
"""

import collections
import hashlib
import json
import pathlib
import random
import sys

PER_PROMPT = 2  # at most this many pairs of each kind per training prompt, from different replies


def finish(text: str) -> str:
    return "\nAnswer:" + text.rstrip()


def pairs_for(item: dict) -> list[dict]:
    out, seen = [], set()
    kinds = collections.Counter()
    for reply in item["replies"]:
        segments, marks = reply["segments"], reply.get("forced_correct") or []
        later_right = [any(marks[j + 1:]) or bool(reply.get("native_correct")) for j in range(len(marks))]
        stop_taken = False
        for j, (right, forced) in enumerate(zip(marks, reply["forced"], strict=True)):
            action = segments[j + 1]
            if "<date>" not in action or not forced.strip():
                continue  # the next action is a finish already, or the forced finish was cut off
            prefix = reply["trace"][: reply["boundaries"][j]]
            if right and not stop_taken:
                stop_taken = True
                pair = ("stop", prefix, finish(forced), action)
            elif not right and later_right[j]:
                pair = ("continue", prefix, action, finish(forced))
            else:
                continue
            key = (pair[0], pair[1])
            if key in seen or kinds[pair[0]] >= PER_PROMPT:
                continue
            seen.add(key)
            kinds[pair[0]] += 1
            out.append({"kind": pair[0], "row": item["row"], "source": item["source"], "messages": item["messages"],
                        "prefix": pair[1], "chosen": pair[2], "rejected": pair[3]})
    return out


def main() -> None:
    mined, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    items = [json.loads(line) for line in mined.open(encoding="utf-8")]
    pairs = [p for item in items for p in pairs_for(item)]
    rows = sorted({p["row"] for p in pairs})
    random.Random(0).shuffle(rows)
    held = set(rows[: max(1, len(rows) // 20)])  # validation pairs come from prompts training never sees
    splits = {"train": [p for p in pairs if p["row"] not in held],
              "validation": [p for p in pairs if p["row"] in held]}
    out.mkdir(parents=True, exist_ok=True)
    report = {"mined_prompts": len(items), "replies": sum(len(i["replies"]) for i in items)}
    for name, split in splits.items():
        data = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in split).encode()
        (out / f"{name}.jsonl").write_bytes(data)
        report[name] = {"pairs": len(split), "kinds": collections.Counter(p["kind"] for p in split),
                        "sha256": hashlib.sha256(data).hexdigest()}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))  # noqa: T201


if __name__ == "__main__":
    main()
