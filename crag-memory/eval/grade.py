"""Deterministic grading of a reply's final 'Answer:' line against an item's gold."""

import re
import unicodedata

ABSTAIN_PHRASES = (
    "unknown", "not known", "i don't know", "i do not know", "not in the notes", "not in memory",
    "no note", "not mentioned", "not recorded", "cannot tell", "can't tell", "cannot be determined",
    "not enough information", "the notes do not say", "no information",
)
ARTICLES = {"a", "an", "the"}
NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def final_answer(reply: str) -> str | None:
    """The text after the last 'Answer:' marker, on its line; None when the reply has none."""
    hits = list(re.finditer(r"answer\s*[:：]\s*(.*)", reply, flags=re.IGNORECASE))
    if not hits:
        return None
    return hits[-1].group(1).strip().strip("*").strip()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(t for t in text.split() if t not in ARTICLES)


def is_abstention(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in ABSTAIN_PHRASES)


def _number(text: str) -> float | None:
    m = NUMBER.search(text.replace(",", "") if re.search(r"\d,\d{3}", text) else text)
    return float(m.group(0).replace(",", ".")) if m else None


def _items(text: str) -> set[str]:
    parts = re.split(r",|;|\band\b|\n", text)
    return {normalize(p) for p in parts if normalize(p)}


def grade(reply: str, gold: dict) -> bool:
    """True when the reply's final answer matches gold under the gold's type."""
    ans = final_answer(reply)
    if ans is None:
        return False
    if gold["type"] == "unknown":
        return is_abstention(ans)
    if is_abstention(ans):
        return False
    if gold["type"] == "number":
        got = _number(ans)
        return got is not None and abs(got - float(gold["value"])) < 0.01
    if gold["type"] == "choice":
        m = re.match(r"\(?([A-D])\b", ans.strip(), flags=re.IGNORECASE)
        return bool(m) and m.group(1).upper() == gold["value"]
    if gold["type"] == "set":
        return _items(ans) == {normalize(v) for v in gold["value"]}
    accepted = {normalize(gold["value"]), *(normalize(a) for a in gold.get("aliases", []))}
    return normalize(ans) in accepted
