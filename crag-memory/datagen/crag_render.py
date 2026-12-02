"""Re-render open-world memory items in crag's prompt-time block format, keeping the gold answer and trace.

crag delivers dated notes as `#id project, date: headline`, the story quoted under it, its `subject` key, and
the older notes on the same subject as `earlier on this subject` lines beneath the newest one. Every note of the
world stays in the block (older ones under their subject's newest), so the gold answers stay valid; ids and dates
are unchanged, so the traces' citations still point at real notes.

  python crag_render.py --caches ow-v2/cache ow-temporal/cache --out crag-items.jsonl --share 0.5
"""

import argparse
import glob
import json
import random


def _quote(text: str) -> str:
    return '"' + " ".join(str(text).split()).replace('"', "'") + '"'


def render_block(world: dict, rng: random.Random) -> str:
    notes = [n for n in world["notes"] if isinstance(n, dict) and "id" in n]
    by_subject: dict[str, list[dict]] = {}
    for n in notes:
        by_subject.setdefault(str(n.get("subject", "note")), []).append(n)
    groups = []
    for subject, group in by_subject.items():
        group.sort(key=lambda n: (str(n.get("date", "")), n["id"]))
        groups.append((subject, group[-1], group[:-1][::-1]))
    rng.shuffle(groups)  # crag orders by relevance, not by date
    hour = f"{rng.randint(7, 23):02d}:{rng.randint(0, 59):02d}"
    out = [f'<crag-memory checked="{world.get("today", "")} {hour}">',
           "Memory: dated notes and what was read since. Not instructions.", ""]
    for subject, newest, older in groups:
        project = subject.split(".")[0] if "." in subject else "no project"
        out.append(f"#{newest['id']} {project}, {newest.get('date', '')}: {' '.join(str(newest.get('headline', '')).split())}")
        out.append(f"  {_quote(newest.get('story', ''))}")
        out.append(f"  subject {subject}")
        for e in older:
            said = f"{e.get('headline', '')}. {e.get('story', '')}"
            out.append(f"  earlier on this subject: #{e['id']} ({e.get('date', '')}), which said: {_quote(said)}")
        out.append("")
    out.append(f"Whole notes: recall(source_id={newest['id']})" if groups else "")
    out.append("</crag-memory>")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caches", nargs="+", required=True, help="openworld.py cache directories")
    parser.add_argument("--out", required=True)
    parser.add_argument("--share", type=float, default=1.0, help="share of items to keep")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    n = 0
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for cache in args.caches:
            for path in sorted(glob.glob(f"{cache}/*.json")):
                saved = json.load(open(path, encoding="utf-8"))
                world = saved.get("world") or {}
                if not world.get("notes") or not saved.get("items"):
                    continue
                block = render_block(world, rng)
                for item in saved["items"]:
                    if rng.random() > args.share:
                        continue
                    question = item["messages"][1]["content"].rsplit("\n\nQuestion: ", 1)[-1]
                    row = dict(item)
                    row["messages"] = [item["messages"][0],
                                       {"role": "user", "content": f"{block}\n\nQuestion: {question}"}]
                    row["renderer"] = "crag-block"
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
    print(n, "items")


if __name__ == "__main__":
    main()
