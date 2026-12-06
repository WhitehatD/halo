"""Rule rewards for GoLongRL's long-context tasks (Kwai-Klear/GoLongRL, CC-BY-4.0), each task scored by its own metric.

Ported from GoLongRL's verl reward functions (github.com/xiaoxuanNLP/GoLongRL, Train/verl/verl/utils/reward_score):
exact match, multiple choice, boxed math, multi-table rows (Jaccard over rows) and the LongBench-Pro metrics
(first-line accuracy, set F1, subset match, NDCG, pairwise order). Summary tasks (ROUGE) are not ported; rows of those
tasks are never selected. Besides each task's own answer marker, the reader's 'Answer:' line is read as the answer area,
so the reward measures the answer, not a switch of format. A score is in [0, 1], or None when there is no answer area.
"""

import itertools
import json
import math
import re
from collections import Counter

LONGBENCH_METRIC = {
    "T1.1": "ndcg", "T1.2": "ndcg", "T2.1": "pairwise", "T2.2": "pairwise", "T3.1": "accuracy", "T3.2": "accuracy",
    "T5.1": "f1", "T5.2": "f1", "T6.1": "subem", "T6.2": "f1", "T6.3": "pairwise", "T7.1": "f1", "T7.2": "f1",
    "T7.3": "f1", "T8.1": "subem", "T8.2": "subem", "T8.3": "subem", "T9.1": "f1", "T9.2": "f1", "T10.1": "subem",
    "T10.2": "subem", "T11.1": "accuracy", "T11.2": "accuracy",
}


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


_ANSWER_LINE = re.compile(r"(?im)^\W*answer\s*[:：]\s*")


def _answer_lines(reply: str) -> list[str] | None:
    """The lines after the last '[Answer]' marker, else after the reader's last 'Answer:' line (the format crag
    reads), where one line may list several items separated by commas."""
    at = reply.rfind("[Answer]")
    if at >= 0:
        lines = reply[at + len("[Answer]"):].strip().split("\n")
    else:
        hits = list(_ANSWER_LINE.finditer(reply))
        if not hits:
            return None
        lines = reply[hits[-1].end():].strip().split("\n")
        if len(lines) == 1:
            lines = re.split(r"\s*[,;]\s*", lines[0])
    lines = [_norm(line.strip().strip("*").strip()) for line in lines]
    return [line for line in lines if line]


def _ndcg(gold: list[str], pred: list[str]) -> float:
    k = len(gold)
    rel = {g: k - i for i, g in enumerate(gold)}
    dcg = sum(rel.get(p, 0) / math.log2(i + 2) for i, p in enumerate(pred[:k]))
    ideal = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(rel.values(), reverse=True)))
    return dcg / ideal if ideal else 0.0


def _pairwise(gold: list[str], pred: list[str]) -> float:
    if len(gold) <= 1 or len(pred) <= 1:
        return 0.0
    where = {p: i for i, p in enumerate(pred)}
    right = sum(1 for a, b in itertools.combinations(gold, 2) if a in where and b in where and where[a] < where[b])
    return right / (len(pred) * (len(pred) - 1) // 2)


def _longbench(task: str, gold: list[str], reply: str) -> float | None:
    pred = _answer_lines(reply)
    if pred is None:
        return None
    gold = [_norm(g) for g in gold]
    if not gold or not pred:
        return 0.0
    metric = LONGBENCH_METRIC[task]
    if metric == "accuracy":
        return float(pred[0] == gold[0])
    if metric == "subem":
        return sum(g in pred for g in gold) / len(gold)
    if metric == "f1":
        common = set(gold) & set(pred)
        if not common:
            return 0.0
        p, r = len(common) / len(set(pred)), len(common) / len(set(gold))
        return 2 * p * r / (p + r)
    if metric == "ndcg":
        return _ndcg(gold, pred)
    return _pairwise(gold, pred)


def _table(gold: str, reply: str) -> float | None:
    if "<answer>" not in reply:
        return None
    body = reply.partition("<answer>")[2].partition("</answer>")[0].strip()
    try:
        pred = json.loads(body).get("data", [])
        want = json.loads(gold).get("data", [])
    except (json.JSONDecodeError, AttributeError, TypeError):
        return 0.0
    if not isinstance(pred, list):
        return 0.0

    def key(row):
        return tuple(str(v) for v in row) if isinstance(row, list) else str(row)

    got, ref = Counter(key(r) for r in pred), Counter(key(r) for r in want)
    hits = sum((got & ref).values())
    total = len(pred) + len(want) - hits
    return hits / total if total else 0.0


def _number(text: str) -> float | None:
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", text)
    return float(m.group(0).replace(",", "")) if m else None


def _boxed(gold: str, reply: str) -> float | None:
    hits = re.findall(r"\\boxed\{([^{}]*)\}", reply) or (_answer_lines(reply) or [])[:1]
    if not hits:
        return None
    got, want = _number(hits[-1]), _number(gold)
    if got is None or want is None:
        return float(_norm(hits[-1]) == _norm(gold))
    return float(abs(got - want) <= 1e-6 * max(1.0, abs(want)))


def _choice(gold: str, reply: str) -> float | None:
    m = re.findall(r"The correct answer is \(?([A-E])\)?", reply.replace("*", ""))
    if not m:
        lines = _answer_lines(reply)
        m = re.findall(r"^\(?([a-e])\b", lines[0]) if lines else []
        m = [c.upper() for c in m]
    if not m:
        return None
    label = re.search(r"The correct answer is \(?([A-E])\)?", gold)
    return float(m[-1] == (label.group(1) if label else gold.strip()))


def score(item: dict, reply: str) -> float | None:
    """The task's own score of a reply for one GoLongRL item {"source", "mode", "gold"}; None for no answer area."""
    source, gold = item["source"], item["gold"]
    if source == "EM":
        lines = _answer_lines(reply)
        return float((lines[0] if lines else _norm(reply)) == _norm(gold))
    if source == "selection":
        return _choice(gold, reply)
    if source == "math_longcot_math_verify":
        return _boxed(gold, reply)
    if source == "multitableqa_pretraining":
        return _table(gold, reply)
    return _longbench(item["mode"].split()[0], gold, reply)
