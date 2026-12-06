"""Candidate RL prompts from GoLongRL (Kwai-Klear/GoLongRL, CC-BY-4.0): English items that fit the training window.

Each row is {"id", "messages", "gold": {"golong": {"source", "mode", "gold"}}}, scored by rl/golong.py. Chinese items,
summaries (ROUGE, not ported) and items over --max-tokens are left out; --cap-em keeps the plentiful exact-match
items from crowding out the rest. Runs on Modal CPU, writing to the halo-runs volume.

  python -m modal run crag-memory/datagen/golong_pool.py --max-tokens 29000 --cap-em 1200 --out /data/golong-pool.jsonl
"""

import collections
import json
import random
import re

import modal

app = modal.App("golong-pool")
image = modal.Image.debian_slim(python_version="3.12").pip_install("datasets", "transformers", "tokenizers")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=3600, cpu=8, memory=32768)
def build(max_tokens: int, cap_em: int, out: str, seed: int) -> str:
    from datasets import load_dataset  # noqa: PLC0415 - installed only in the Modal image
    from transformers import AutoTokenizer  # noqa: PLC0415 - installed only in the Modal image

    tok = AutoTokenizer.from_pretrained("mistralai/Ministral-3-3B-Instruct-2512-BF16")
    ds = load_dataset("Kwai-Klear/GoLongRL", split="train")
    rows, kept = [], collections.Counter()
    for i, r in enumerate(ds):
        mode = r["extra_info"]["reward_mode"]
        text = "\n".join(m["content"] for m in r["prompt"])
        if mode.startswith("T4") or len(re.findall(r"[一-鿿]", text[:20000])) > 200 or len(text) > 5 * max_tokens:
            continue
        if len(tok(text, add_special_tokens=False)["input_ids"]) > max_tokens:
            continue
        truth = r["reward_model"]["ground_truth"]
        gold = truth["doc_ids"] if r["data_source"] == "longbench_pro" else truth["golden_label"]
        rows.append({"id": f"gl-{i}", "messages": [{"role": m["role"], "content": m["content"]} for m in r["prompt"]],
                     "gold": {"golong": {"source": r["data_source"], "mode": mode, "gold": gold}}})
    rng = random.Random(seed)
    rng.shuffle(rows)
    em = 0
    with open(f"/mnt/halo{out}", "w", encoding="utf-8") as fh:
        for row in rows:
            g = row["gold"]["golong"]
            if g["source"] == "EM":
                em += 1
                if em > cap_em:
                    continue
            kept[g["source"] if g["source"] != "longbench_pro" else g["mode"][:5]] += 1
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    volume.commit()
    return f"{sum(kept.values())} rows: " + ", ".join(f"{k} {v}" for k, v in kept.most_common())


@app.local_entrypoint()
def main(max_tokens: int = 29000, cap_em: int = 1200, out: str = "/data/golong-pool.jsonl", seed: int = 0) -> None:
    print(build.remote(max_tokens, cap_em, out, seed))
