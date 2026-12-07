"""SFT v9 mix: the v8 rows plus rubric-checked genie synthesis rows, the date-tool rule on every memory prompt."""
import json, os, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from datetool import with_rule
H = os.environ["CRAG_DATA"].rstrip("/") + "/"  # folder holding the generated sources
rows = [json.loads(l) for l in open(H + "sft-v2/sft-train-v8.jsonl", encoding="utf-8")]
genie = [json.loads(l) for l in open(H + "genie/genie.jsonl", encoding="utf-8")]
for g in genie:
    m = g["messages"]
    if m[-1]["role"] == "assistant":
        rows.append({"messages": [*with_rule(m[:-1]), m[-1]], "source": "genie"})
random.Random(9).shuffle(rows)
with open(H + "sft-v2/sft-train-v9.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "rows,", sum(r["source"] == "genie" for r in rows), "genie")
