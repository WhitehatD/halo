"""Rewrite a world's template notes as natural memory notes with a teacher model, keeping every fact checkable.

A rewrite is kept only if it holds every anchor verbatim (values, amounts, time phrases, owners, decoy
sentences), adds no number and names no entity the template did not. A rejected note keeps its template text,
so the gold answers never depend on the teacher.
"""

import json
from concurrent.futures import ThreadPoolExecutor
import re

import pools
from world import World

SYSTEM = (
    "You turn stiff, machine-written memory notes into the notes a thoughtful AI assistant would really save "
    "about its user after a session. Write each note fresh in your own words: do not copy the input's "
    "sentences. Vary the style from note to note: some terse, some chatty, some a short list with dashes, "
    "some mentioning why the user brought it up. Replace the filler sentences with different, ordinary "
    "small talk of your own, or drop it.\n"
    "Hard rules:\n"
    "- Every phrase under 'keep' appears exactly as written, character for character.\n"
    "- Add no new facts, people, names, places, companies, numbers or dates; the small talk you add states no "
    "fact about anyone.\n"
    "- Keep what happened, to whom, and whether it happened: a plan that was cancelled stays cancelled.\n"
    "- The headline is one line saying what the note records.\n"
    'Reply with JSON only: {"notes": [{"id": <id>, "headline": "...", "story": "..."}]}'
)
NUMBER = re.compile(r"\d+")
ENTITIES = tuple(
    sorted({name for kind in pools.ENTITY_POOLS.values() for half in kind.values() for name in half}
           | set(pools.FIRST_NAMES) | set(pools.LAST_NAMES), key=len, reverse=True)
)


def _payload(world: World, notes) -> str:
    first = world.user.split()[0]
    rows = [{"id": n.id, "subject": n.subject, "headline": n.headline, "story": n.story, "keep": n.anchors}
            for n in notes]
    return f"The user is {first}. Rewrite these notes:\n" + json.dumps(rows, ensure_ascii=False, indent=1)


def _parse(reply: str) -> dict[int, dict]:
    m = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    if not m:
        return {}
    try:
        rows = json.loads(m.group(0)).get("notes", [])
    except (json.JSONDecodeError, AttributeError):
        return {}
    return {int(r["id"]): r for r in rows if isinstance(r, dict) and "id" in r}


def rejection(note, headline: str, story: str, allowed: frozenset[str] = frozenset()) -> str | None:
    """Why a rewrite of note must be refused, or None when it keeps every fact and adds none.

    `allowed` names entities that may appear although the template note did not use them (the user's surname).
    """
    old = f"{note.headline}\n{note.story}"
    new = f"{headline}\n{story}"
    low = new.lower()
    for anchor in note.anchors:
        if anchor.lower() not in low:
            return f"lost anchor {anchor!r}"
    if set(NUMBER.findall(new)) - set(NUMBER.findall(old)):
        return "added a number"
    for name in ENTITIES:
        if name in allowed:
            continue
        if re.search(rf"\b{re.escape(name)}\b", new) and not re.search(rf"\b{re.escape(name)}\b", old):
            return f"added entity {name!r}"
    if not headline.strip() or not story.strip() or "\n" in headline:
        return "empty or multi-line field"
    return None


def render_world_llm(world: World, complete, batch: int = 12, workers: int = 4) -> dict:
    """Rewrite world's notes in place with complete(messages) -> (text, usage); returns counts and usage."""
    stats = {"kept": 0, "rejected": 0, "reasons": {}, "prompt_tokens": 0, "completion_tokens": 0}
    chunks = [world.notes[i:i + batch] for i in range(0, len(world.notes), batch)]
    allowed = frozenset(world.user.split()[1:])

    def ask(chunk):
        return complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": _payload(world, chunk)}])

    with ThreadPoolExecutor(workers) as pool:
        replies = list(pool.map(ask, chunks))
    for chunk, (reply, usage) in zip(chunks, replies):
        stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
        stats["completion_tokens"] += usage.get("completion_tokens", 0)
        rewrites = _parse(reply)
        for note in chunk:
            r = rewrites.get(note.id)
            why = "missing from reply" if r is None else rejection(note, str(r.get("headline", "")),
                                                                    str(r.get("story", "")), allowed)
            if why:
                stats["rejected"] += 1
                stats["reasons"][why] = stats["reasons"].get(why, 0) + 1
                continue
            note.headline, note.story, note.renderer = r["headline"].strip(), r["story"].strip(), "llm"
            stats["kept"] += 1
    return stats
