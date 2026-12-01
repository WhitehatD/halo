"""Raw session transcripts from a world: a teacher turns each session's facts into a user-assistant chat.

Every anchor of the session's notes (values, amounts, time phrases, owners, decoy statements' items) must
appear verbatim in the user's turns, or the session is regenerated; a session that never passes is reported.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor

from world import World

SYSTEM = (
    "You write realistic chat transcripts between a user and an AI assistant. The user brings up, in their own "
    "words and in the first person, everything listed for the session, spread naturally through the chat, mixed "
    "with the small talk and side requests listed. The assistant answers helpfully and briefly, and never "
    "restates the user's facts as a summary.\n"
    "Hard rules:\n"
    "- Every phrase under 'keep' appears in one of the USER's turns exactly as written, character for character.\n"
    "- Things that did not happen (cancelled plans, offers turned down, books abandoned) stay that way.\n"
    "- Add no other facts about the user, their people or projects: no new names, places, numbers or dates.\n"
    "- 4 to 10 turns, starting with the user.\n"
    'Reply with JSON only: {"turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}'
)


def _first_person(text: str, first: str) -> str:
    """Turn the note's third-person facts about the user into first person, so the teacher starts close."""
    text = re.sub(rf"\b{re.escape(first)}'s\b", "my", text)
    return re.sub(rf"\b{re.escape(first)}\b", "I", text)


def sessions(world: World) -> list[tuple]:
    """(date, notes) per session, oldest first."""
    by_date: dict = {}
    for note in world.notes:
        by_date.setdefault(note.date, []).append(note)
    return sorted(by_date.items())


def _user_anchors(notes, first: str) -> list[str]:
    """The note anchors, in the user's voice; a decoy's whole sentence is relaxed to the item it names."""
    out = []
    for n in notes:
        decoys = {f.value for f in n.facts if f.kind == "decoy"}
        for a in n.anchors:
            if a.endswith(".") and len(a) > 30:
                out.extend(v for v in decoys if v in a)
            else:
                out.append(_first_person(a, first) if first in a else a)
    return list(dict.fromkeys(out))


def _request(world: World, date, notes) -> list[dict]:
    first = world.user.split()[0]
    payload = {
        "user_first_name": first,
        "session_date": date.isoformat(),
        "things_the_user_mentions": [_first_person(n.story, first) for n in notes if n.facts],
        "small_talk_and_side_requests": [_first_person(n.story, first) for n in notes if not n.facts],
        "keep": _user_anchors(notes, first),
    }
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def _parse(reply: str) -> list[dict] | None:
    m = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    try:
        turns = json.loads(m.group(0))["turns"] if m else None
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    if not turns or not all(isinstance(t, dict) and t.get("role") in ("user", "assistant") for t in turns):
        return None
    return [{"role": t["role"], "content": str(t.get("content", ""))} for t in turns]


def missing_anchors(turns: list[dict], anchors: list[str]) -> list[str]:
    said = "\n".join(t["content"] for t in turns if t["role"] == "user").lower()
    return [a for a in anchors if a.lower() not in said]


def build_transcripts(world: World, complete, workers: int = 8, attempts: int = 3) -> tuple[list[dict], dict]:
    """[{date, turns, note_ids}] for every session, and stats; complete(messages, attempt) -> (text, usage)."""
    first = world.user.split()[0]

    def one(item):
        date, notes = item
        anchors = _user_anchors(notes, first)
        usage_in = usage_out = 0
        missing, turns_kept = anchors, None
        for attempt in range(attempts):
            reply, usage = complete(_request(world, date, notes), attempt)
            usage_in += usage.get("prompt_tokens", 0)
            usage_out += usage.get("completion_tokens", 0)
            turns = _parse(reply)
            if turns is None:
                continue
            missing, turns_kept = missing_anchors(turns, anchors), turns
            if not missing:
                return {"date": date.isoformat(), "turns": turns, "note_ids": [n.id for n in notes]}, usage_in, usage_out, None
        failed = {"date": date.isoformat(), "missing": missing[:5], "note_ids": [n.id for n in notes]}
        kept = {"date": date.isoformat(), "turns": turns_kept or [], "note_ids": failed["note_ids"], "failed": True}
        return kept, usage_in, usage_out, failed

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, sessions(world)))
    out = [r[0] for r in results if r[0]]
    stats = {"sessions": len(results), "failed": [r[3] for r in results if r[3]],
             "prompt_tokens": sum(r[1] for r in results), "completion_tokens": sum(r[2] for r in results)}
    return out, stats
