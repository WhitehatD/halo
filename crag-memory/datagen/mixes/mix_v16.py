"""SFT v16 mix: the v9 rows with 'unknown' answers thinned to ABSTAIN_SHARE of the v9 part, plus the checked
two-person dialog rows (datagen/dialogs.py), each kept only when its prompt fits the 16,384-token window."""
import collections, json, os, pathlib, random, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "eval"))
from grade import final_answer, is_abstention
H = os.environ["CRAG_DATA"].rstrip("/") + "/"  # folder holding the generated sources
ABSTAIN_SHARE = 0.06   # LongMemEval's own rate is 30 of 500
MAX_CHARS = 15000 * 3  # ~15K tokens of prompt at ~3 characters per token for chat text, leaving room for the reply
rng = random.Random(16)


def abstains(r):
    ans = final_answer(r["messages"][-1]["content"])
    return ans is not None and is_abstention(ans)


v9 = [json.loads(l) for l in open(H + "sft-v2/sft-train-v9.jsonl", encoding="utf-8")]
yes = [r for r in v9 if not abstains(r)]
no = [r for r in v9 if abstains(r)]
keep_no = rng.sample(no, round(ABSTAIN_SHARE * len(yes) / (1 - ABSTAIN_SHARE)))
dialog = [json.loads(l) for k in ("train", "train2") for l in open(H + f"dialogs/{k}.jsonl", encoding="utf-8")]
fits = [r for r in dialog if len(r["messages"][1]["content"]) <= MAX_CHARS]
rows = yes + keep_no + fits
rng.shuffle(rows)
with open(H + "sft-v2/sft-train-v16.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
share = sum(abstains(r) for r in rows) / len(rows)
print(f"{len(rows)} rows: v9 answered {len(yes)}, v9 unknown {len(keep_no)} of {len(no)}, dialog {len(fits)} of "
      f"{len(dialog)}; unknown share {share:.3f}")
print(collections.Counter(r.get("source") for r in fits))
