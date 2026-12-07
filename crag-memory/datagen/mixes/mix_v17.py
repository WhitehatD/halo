"""SFT v17 mix: the v16 recipe (v9 rows, 'unknown' answers thinned to ABSTAIN_SHARE) with the two-person dialogs
regenerated over seeds 100-459 (train3) and one person's task chats with an assistant (asst-train: counts across
sessions, dates, latest values, preference rubrics), each kept only when the whole row, counted with the Ministral
tokenizer, fits the 16,384-token training window."""
import collections, json, os, pathlib, random, sys
from tokenizers import Tokenizer
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "eval"))
from grade import final_answer, is_abstention
H = os.environ["CRAG_DATA"].rstrip("/") + "/"  # folder holding the generated sources
ABSTAIN_SHARE = 0.06
MAX_TOKENS = 16000  # the window is 16,384; the chat template adds a few dozen tokens
TOK = Tokenizer.from_pretrained("mistralai/Ministral-3-3B-Instruct-2512-BF16")
rng = random.Random(17)


def abstains(r):
    ans = final_answer(r["messages"][-1]["content"])
    return ans is not None and is_abstention(ans)


def load(name):
    return [json.loads(l) for l in open(H + name, encoding="utf-8")]


v9 = load("sft-v2/sft-train-v9.jsonl")
yes = [r for r in v9 if not abstains(r)]
no = [r for r in v9 if abstains(r)]
keep_no = rng.sample(no, round(ABSTAIN_SHARE * len(yes) / (1 - ABSTAIN_SHARE)))
def tokens(r):
    return sum(len(TOK.encode(m["content"]).ids) for m in r["messages"])


new = [r for r in load("dialogs/train3.jsonl") + load("dialogs/asst-train.jsonl") if tokens(r) <= MAX_TOKENS]
rows = yes + keep_no + new
rng.shuffle(rows)
with open(H + "sft-v2/sft-train-v17.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
share = sum(abstains(r) for r in rows) / len(rows)
print(f"{len(rows)} rows: v9 answered {len(yes)}, v9 unknown {len(keep_no)}, new {len(new)}; unknown share {share:.3f}")
print(collections.Counter(r.get("source") for r in new))
