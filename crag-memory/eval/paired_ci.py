"""Paired bootstrap 95% CIs over questions for Cortex v18 minus base (mean of 3 runs per question)."""
import glob, json, random, statistics
def load(pattern):
    fs = sorted(glob.glob(pattern)); assert len(fs) == 3, pattern
    runs = [{r["id"]: r["correct"] for r in map(json.loads, open(f, encoding="utf-8"))} for f in fs]
    return {i: sum(r[i] for r in runs) / 3 for i in runs[0]}
L = "D:/playground/halo-private/crag-memory/results/eval-v4/"
H = "runs-v4/results/"
out = {}
for bench in ("lme", "locomo"):
    b = load(L + f"{bench}-mistralai_Ministral_3_3B_Instruct_2512_BF16-date-recovery-v4-s*-n16384.jsonl")
    c = load(H + f"{bench}/WhitehatD_cortex_v18_candidate/{bench}-*v4-s*-n16384.jsonl")
    ids = sorted(b); d = [c[i] - b[i] for i in ids]
    rng = random.Random(0); boots = []
    for _ in range(10000):
        s = [d[rng.randrange(len(d))] for _ in d]; boots.append(100 * sum(s) / len(s))
    boots.sort()
    out[bench] = {"n": len(ids), "base": round(100 * statistics.mean(b.values()), 1), "cortex": round(100 * statistics.mean(c.values()), 1),
                  "gain": round(100 * statistics.mean(d), 1), "ci95": [round(boots[249], 1), round(boots[9749], 1)]}
print(json.dumps(out, indent=1))
