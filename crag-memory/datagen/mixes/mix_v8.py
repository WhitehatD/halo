"""SFT v8 mix: one run from the base model. Every memory prompt carries the date-tool rule, as at inference;
rows whose trace still counts days by hand after retooling are dropped."""
import collections, hashlib, json, os, pathlib, random, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from datetool import OPEN, with_rule
from tooled import retool_row
H = os.environ["CRAG_DATA"].rstrip("/") + "/"  # folder holding the generated sources
HAND = re.compile(r"\b\d+ (days|weeks)\b")
def jl(p): return [json.loads(l) for l in open(H + p, encoding="utf-8")]
def by(rows, *srcs): return [r for r in rows if r.get("source") in srcs]
v4, v5, v6 = jl("sft-v2/sft-train-v4.jsonl"), jl("sft-v2/sft-train-v5.jsonl"), jl("sft-v2/sft-train-v6.jsonl")
shaped = [{"messages": r["messages"] + [{"role": "assistant", "content": r["target"]}], "source": "shaped"} for r in jl("ow-shaped/ow-s.jsonl")]
rng = random.Random(8)
rng.shuffle(shaped)
SRC = [  # (name, rows, cap)
    ("teacher-trv3-tool", jl("tr-v3/teacher-tool.jsonl"), 9999),
    ("teacher-raw-v5", by(v5, "teacher2"), 9999),
    ("teacher-raw-v4", by(v4, "teacher-transcript-long") + by(v6, "teacher-raw-chat"), 9999),
    ("teacher-openworld", by(v4, "teacher-openworld"), 9999),
    ("shaped", shaped, 1600),
    ("crag-format", by(v6, "crag-format"), 1100),
    ("notes-format", by(v6, "notes-format"), 700),
    ("template", by(v5, "template-hard", "template", "long-template") + by(v6, "template-hard"), 9999),
    ("ow-temporal", by(v5, "ow-temporal"), 9999),
]
seen, rows, count, dropped = set(), [], collections.Counter(), collections.Counter()
for name, src, cap in SRC:
    rng.shuffle(src); n = 0
    for r in src:
        k = hashlib.md5((r["messages"][1]["content"] + r["messages"][-1]["content"][:200]).encode()).hexdigest()
        if k in seen or n >= cap: continue
        seen.add(k)
        r = retool_row(r); t = r["messages"][-1]["content"]
        if OPEN not in t and HAND.search(t):
            dropped[name] += 1; continue
        rows.append({"messages": [*with_rule(r["messages"][:-1]), r["messages"][-1]], "source": name}); n += 1
    count[name] = n
prompts = {r["id"]: r["messages"] for r in jl("selfdistill/uc-prompts.jsonl")}
sd = [r for r in jl("selfdistill/uc-base-replies.jsonl") if r["reply"].strip() and r["usage"].get("completion_tokens", 9999) < 1450]
rng.shuffle(sd)
for r in sd[:900]:
    rows.append({"messages": prompts[r["id"]] + [{"role": "assistant", "content": r["reply"]}], "source": "selfdistill"}); count["selfdistill"] += 1
rng.shuffle(rows)
with open(H + "sft-v2/sft-train-v8.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), dict(count), "dropped", dict(dropped), "tool rows", sum(OPEN in r["messages"][-1]["content"] for r in rows))
