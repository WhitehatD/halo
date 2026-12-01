"""Questions over a world. Each answer is computed from the notes shown with it, never from a model."""

import datetime as dt
import random
from dataclasses import dataclass

import pools
from render_template import date_text, who_text
from world import PERSON_ATTRS, PROJECT_ATTRS, RELATIONS, RELATIVE_ATTRS, Fact, Note, World

NOUN = {
    "city": "home city", "employer": "employer", "role": "job title", "car": "car", "sport": "main sport",
    "pet": "pet", "database": "database", "host": "hosting provider", "ci": "CI system",
    "framework": "web framework", "staging_port": "staging port",
}
NOW_TEMPLATES = ("What is {poss} {noun} now?", "What's {poss} current {noun}?", "Remind me, what is {poss} {noun}?")
PREVIOUS_TEMPLATES = ("What was {poss} {noun} before the current one?", "What was {poss} previous {noun}?")
PLURAL = {"city": "home cities", "employer": "employers", "car": "cars", "role": "job titles"}
HOP = {  # event kind -> (attribute asked about, question template)
    "trip": (("city", "Which city was I living in when I got back from {item}?"),
             ("employer", "Where was I working when I got back from {item}?")),
    "book": (("city", "Which city was I living in when I finished {item}?"),
             ("employer", "Who was my employer when I finished {item}?")),
}
WINDOW = {
    "book": ("count", "How many books did I finish in {month}?"),
    "trip": ("count", "How many trips did I come back from in {month}?"),
    "expense": ("sum", "How much did I spend on {cat} in {month}, in euros?"),
    "run": ("sum", "How many kilometres did I run in {month}?"),
}
ASOF_TEMPLATES = ("What was {poss} {noun} on {date}?", "On {date}, what was {poss} {noun}?")
DISHES = {
    "vegan": ("a lentil and spinach curry", "a chickpea and roasted pepper salad", "mushroom risotto made with olive oil"),
    "vegetarian": ("a goat cheese tart", "a four-cheese pizza", "eggs florentine"),
    "fish": ("grilled sea bass", "a salmon poke bowl", "a tuna nicoise salad"),
    "meat": ("a beef burger", "chicken schnitzel", "lamb kofta", "a pork belly ramen"),
}
DIET_ALLOWS = {
    "vegan": ("vegan",), "vegetarian": ("vegan", "vegetarian"), "pescatarian": ("vegan", "vegetarian", "fish"),
}
SEATS = {"window": "14A (window)", "aisle": "14C (aisle)", "middle": "14B (middle)"}
SLOTS = {"mornings": "9:30", "afternoons": "15:00", "evenings": "20:30"}
MERGES = {"squash merges": "squash and merge", "rebase merges": "rebase and merge",
          "merge commits": "create a merge commit", "direct": "push straight to main"}
LETTERS = "ABCD"


@dataclass
class Spec:
    """What a question asks, independent of which notes end up shown with it."""

    op: str
    text: str
    owner: str = "user"
    key: str = ""
    args: tuple = ()


@dataclass
class Answered:
    qtype: str
    gold: dict
    evidence: list[int]
    reasoning: str
    answer: str
    question: str


def _poss(world: World, owner: str) -> str:
    if owner == "user":
        return "my"
    if owner.startswith("project:"):
        return f"the {owner.split(':', 1)[1]} project's"
    return f"my {owner}'s"


def _attr_specs(rng: random.Random, world: World) -> tuple[list[Spec], list[Spec], list[Spec]]:
    """(current-value specs, as-of specs, abstain specs for attributes no note sets)."""
    held: dict[tuple[str, str], list[Fact]] = {}
    for _, f in world.facts():
        if f.kind == "attr":
            held.setdefault((f.owner, f.key), []).append(f)
    now, asof = [], []
    for (owner, key), facts in held.items():
        poss = _poss(world, owner)
        now.append(Spec("attr_now", rng.choice(NOW_TEMPLATES).format(poss=poss, noun=NOUN[key]), owner, key))
        if len(facts) > 1:
            i = rng.randrange(len(facts) - 1)
            gap = (facts[i + 1].date - facts[i].date).days
            if gap > 1:
                when = facts[i].date + dt.timedelta(days=rng.randint(1, gap - 1))
                text = rng.choice(ASOF_TEMPLATES).format(poss=poss, noun=NOUN[key], date=date_text(when))
                asof.append(Spec("attr_asof", text, owner, key, (when,)))
            asof.append(Spec("previous", rng.choice(PREVIOUS_TEMPLATES).format(poss=poss, noun=NOUN[key]), owner, key))
            if owner == "user" and key in PLURAL:
                now.append(Spec("distinct", f"Going by the notes, how many different {PLURAL[key]} have I had?",
                                owner, key))
    missing = [("user", k) for k in PERSON_ATTRS if ("user", k) not in held]
    missing += [(r, k) for r in world.relatives for k in RELATIVE_ATTRS if (r, k) not in held]
    missing += [(r, rng.choice(RELATIVE_ATTRS)) for r in RELATIONS if r not in world.relatives]
    missing += [(f"project:{p}", k) for p in world.projects for k in PROJECT_ATTRS if (f"project:{p}", k) not in held]
    abstain = []
    for owner, key in rng.sample(missing, min(4, len(missing))):
        text = rng.choice(NOW_TEMPLATES).format(poss=_poss(world, owner), noun=NOUN[key])
        abstain.append(Spec("attr_now", text, owner, key))
    return now, asof, abstain


def _event_specs(rng: random.Random, world: World) -> tuple[list[Spec], list[Spec], list[Spec]]:
    """(aggregate specs, temporal specs, false-premise specs)."""
    events: dict[str, list[Fact]] = {}
    for _, f in world.facts():
        if f.kind == "event":
            events.setdefault(f.key, []).append(f)
    agg, temporal, premise = [], [], []
    for kind, facts in events.items():
        owner = facts[0].owner
        if kind == "book":
            agg += [Spec("count", "How many books have I finished?", owner, kind),
                    Spec("list", "Which books have I finished? List every title.", owner, kind)]
            temporal += [Spec("first", "Which book did I finish first?", owner, kind)]
            f = rng.choice(facts)
            temporal.append(Spec("days_ago", f"How many days ago did I finish {f.value}?", owner, kind, (f.value,)))
            fake = rng.choice([t for t in pools.entity_pool("title", world.split) if t not in {x.value for x in facts}])
            premise.append(Spec("days_ago", f"How many days ago did I finish {fake}?", owner, kind, (fake,)))
        elif kind == "trip":
            agg += [Spec("count", "How many trips have I come back from?", owner, kind),
                    Spec("list", "Which cities have I travelled to? List them all.", owner, kind)]
            temporal += [Spec("first", "Which city did I visit first?", owner, kind),
                         Spec("last", "Where was my most recent trip?", owner, kind)]
            f = rng.choice(facts)
            temporal.append(Spec("days_ago", f"How many days ago did I get back from {f.value}?", owner, kind, (f.value,)))
            if len(facts) > 1:
                a, b = rng.sample(facts, 2)
                temporal.append(Spec("days_between", f"How many days passed between getting back from {a.value} "
                                     f"and getting back from {b.value}?", owner, kind, (a.value, b.value)))
            fake = rng.choice([c for c in pools.entity_pool("city", world.split) if c not in {x.value for x in facts}])
            premise.append(Spec("days_between", f"How many days passed between getting back from {facts[0].value} "
                                f"and getting back from {fake}?", owner, kind, (facts[0].value, fake)))
        elif kind == "expense":
            cat = facts[0].value
            agg += [Spec("sum", f"How much have I spent on {cat} in total, in euros?", owner, kind),
                    Spec("count", f"How many separate times did I pay for {cat}?", owner, kind)]
        elif kind == "run":
            agg += [Spec("sum", "How many kilometres have I run in total?", owner, kind),
                    Spec("count", "How many runs have I logged?", owner, kind),
                    Spec("max", "What was my longest run, in km?", owner, kind)]
        elif kind == "incident":
            name = owner.split(":", 1)[1]
            agg.append(Spec("count", f"How many incidents has the {name} project had?", owner, kind))
            svc = rng.choice(facts).value
            agg.append(Spec("count", f"How many times did {svc} of the {name} project go down?", owner, kind, (svc,)))
    for kind, facts in events.items():
        if kind in WINDOW:
            op, template = WINDOW[kind]
            f = rng.choice(facts)
            month = f.date.strftime("%B %Y")
            agg.append(Spec(op, template.format(month=month, cat=f.value), f.owner, kind,
                            ("month", f.date.year, f.date.month)))
    held = {f.key for _, f in world.facts() if f.kind == "attr" and f.owner == "user"}
    hops = []
    for kind, options in HOP.items():
        for key, template in options:
            if kind in events and key in held:
                f = rng.choice(events[kind])
                hops.append(Spec("hop", template.format(item=f.value), "user", key, (kind, f.value)))
    return agg, temporal + hops, premise


def _pref_specs(world: World) -> list[Spec]:
    specs = []
    keys = {(f.owner, f.key) for _, f in world.facts() if f.kind == "pref"}
    for owner, key in sorted(keys):
        specs.append(Spec("pref", "", owner, key))
    if not any(k == "seat" for _, k in keys):
        specs.append(Spec("pref", "", "user", "seat"))  # asked with no preference shown: unknown
    return specs


def build_specs(rng: random.Random, world: World) -> dict[str, list[Spec]]:
    now, asof, attr_abstain = _attr_specs(rng, world)
    agg, temporal, premise = _event_specs(rng, world)
    return {"attr_now": now, "attr_asof": asof, "aggregate": agg, "temporal": temporal,
            "preference": _pref_specs(world), "abstain": attr_abstain + premise}


# ---------------------------------------------------------------------------------------------------------
# Answering from the shown notes
# ---------------------------------------------------------------------------------------------------------

def gist(world: World, f: Fact) -> str:
    who = who_text(world, f.owner)
    if f.kind == "attr":
        return f"{who}'s {NOUN[f.key]} is {f.value}"
    if f.kind == "pref":
        return f"{who} prefers {f.value}" if f.key != "diet" else f"{who} is {f.value}"
    when = date_text(f.date)
    if f.key == "book":
        return f"finished {f.value} on {when}"
    if f.key == "trip":
        return f"got back from {f.value} on {when}"
    if f.key == "expense":
        return f"spent {f.amount:.0f} euros on {f.value}"
    if f.key == "run":
        return f"ran {f.amount:.0f} km on {when}"
    return f"{f.value} of {who} went down on {when}"


def _cite(world: World, note: Note, f: Fact) -> str:
    line = f"- #{note.id} ({date_text(note.date)}): {gist(world, f)}."
    if f.kind == "event" and f.relative_day:
        line += f" (The note counts {f.relative_day} day{'s' if f.relative_day > 1 else ''} back from its own date.)"
    return line


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}"


def _month_days(year: int, month: int) -> int:
    nxt = dt.date(year + month // 12, month % 12 + 1, 1)
    return (nxt - dt.timedelta(days=1)).day


def _day_count(a: dt.date, b: dt.date) -> str:
    """Days from a to b (a <= b) counted month by month with a running total, ending in the total."""
    if (a.year, a.month) == (b.year, b.month):
        return f"Both are in {b.strftime('%B %Y')}: {b.day} - {a.day} = {(b - a).days} days."
    rest = _month_days(a.year, a.month) - a.day
    lines = [f"Rest of {a.strftime('%B %Y')} after day {a.day}: {_month_days(a.year, a.month)} - {a.day} = {rest}."]
    total, y, m = rest, a.year, a.month
    while True:
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        if (y, m) == (b.year, b.month):
            break
        days = _month_days(y, m)
        lines.append(f"{dt.date(y, m, 1).strftime('%B %Y')}: {days} days, running total {total} + {days} = {total + days}.")
        total += days
    lines.append(f"{b.strftime('%B %Y')} up to day {b.day}: {b.day}, running total {total} + {b.day} = {total + b.day}.")
    assert total + b.day == (b - a).days
    return "\n".join(lines)


def _running_sum(values: list[float]) -> str:
    if len(values) == 1:
        return f"Only one amount: {_num(values[0])}."
    total, steps = values[0], []
    for v in values[1:]:
        steps.append(f"{_num(total)} + {_num(v)} = {_num(total + v)}")
        total += v
    return "Adding them one at a time: " + "; ".join(steps) + "."


def _before_check(world: World, hits: list, when: dt.date) -> str:
    """Which cited values were set on or before `when`, said explicitly."""
    on_or_before = [f"#{n.id} ({date_text(f.date)})" for n, f in hits if f.date <= when]
    after = [f"#{n.id} ({date_text(f.date)})" for n, f in hits if f.date > when]
    out = "Set on or before " + date_text(when) + ": " + (", ".join(on_or_before) if on_or_before else "none") + "."
    if after:
        out += " Set after it: " + ", ".join(after) + "."
    return out


def _unknown(reason: str, cited: list[str], ids: list[int], question: str, qtype: str = "abstain") -> Answered:
    body = ("\n".join(cited) + "\n" if cited else "") + reason
    return Answered(qtype, {"type": "unknown"}, ids, body, "unknown", question)


def _aliases(value: str) -> list[str]:
    out = []
    if " the " in value:
        out.append(value.split(" the ")[0])  # "Hazel the rabbit" -> "Hazel"
    for art in ("a ", "an "):
        if value.startswith(art):
            out.append(value[len(art):])
    return out


def answer(spec: Spec, shown: list[Note], world: World, rng: random.Random) -> Answered | None:
    """The gold answer and a reasoning trace for spec, from the facts in `shown` alone."""
    hits = [(n, f) for n in shown for f in n.facts
            if f.owner == spec.owner and f.key == spec.key and f.kind in ("attr", "pref", "event")]
    hits.sort(key=lambda nf: (nf[1].date, nf[0].id))
    ids = [n.id for n, _ in hits]
    cited = [_cite(world, n, f) for n, f in hits]
    q = spec.text

    if spec.op == "attr_now":
        if not hits:
            near = [(n, f) for n in shown for f in n.facts if f.kind == "attr" and f.key == spec.key]
            why = f"No note gives {who_text(world, spec.owner)}'s {NOUN[spec.key]}."
            if near:
                n, f = near[0]
                why += f" #{n.id} is about {who_text(world, f.owner)}, not {who_text(world, spec.owner)}."
            return _unknown(why, [], [], q)
        n, f = hits[-1]
        step = ("Only one note sets it." if len(hits) == 1 else
                f"The newest of these is #{n.id} ({date_text(n.date)}), so the earlier values are out of date.")
        qtype = "single" if len(hits) == 1 else "latest"
        gold = {"type": "text", "value": f.value, "aliases": _aliases(f.value)}
        return Answered(qtype, gold, ids, "\n".join(cited) + "\n" + step, f.value, q)

    if spec.op == "previous":
        if len(hits) < 2:
            why = ("Only one value is recorded, so there is no earlier one." if hits else
                   f"No note gives {who_text(world, spec.owner)}'s {NOUN[spec.key]}.")
            return _unknown(why, cited, ids, q)
        n, f = hits[-2]
        step = f"The newest is #{hits[-1][0].id}; the one before it is #{n.id}."
        gold = {"type": "text", "value": f.value, "aliases": _aliases(f.value)}
        return Answered("previous", gold, ids, "\n".join(cited) + "\n" + step, f.value, q)

    if spec.op == "distinct":
        if not hits:
            return None
        values = list(dict.fromkeys(f.value for _, f in hits))
        step = f"The distinct values are {', '.join(values)}: {len(values)}."
        return Answered("aggregate", {"type": "number", "value": len(values)}, ids,
                        "\n".join(cited) + "\n" + step, str(len(values)), q)

    if spec.op == "hop":
        kind, item = spec.args
        ev = [(n, f) for n in shown for f in n.facts if f.kind == "event" and f.key == kind and f.value == item]
        if not ev:
            return _unknown(f"No note records {item}, so there is no date to look up.", cited, ids, q)
        en, ef = ev[-1]
        before = [(n, f) for n, f in hits if f.date <= ef.date]
        lines = [_cite(world, en, ef)] + cited
        check = f"That happened on {date_text(ef.date)}. " + _before_check(world, hits, ef.date)
        if not before:
            return _unknown(check + " So no value was set yet then.", lines, [en.id] + ids, q)
        n, f = before[-1]
        step = check + f" The last of those is #{n.id}."
        gold = {"type": "text", "value": f.value, "aliases": _aliases(f.value)}
        return Answered("multi_hop", gold, [en.id] + ids, "\n".join(lines) + "\n" + step, f.value, q)

    if spec.op == "attr_asof":
        (when,) = spec.args
        before = [(n, f) for n, f in hits if f.date <= when]
        check = _before_check(world, hits, when)
        if not before:
            return _unknown(check + " So no value was set yet then.", cited, ids, q)
        n, f = before[-1]
        step = check + f" The last of those is #{n.id}."
        gold = {"type": "text", "value": f.value, "aliases": _aliases(f.value)}
        return Answered("as_of", gold, ids, "\n".join(cited) + "\n" + step, f.value, q)

    if spec.op in ("count", "sum", "max", "list", "first", "last"):
        window_note = ""
        if spec.args and spec.args[0] == "month":
            _, year, month = spec.args
            label = dt.date(year, month, 1).strftime("%B %Y")
            outside = [f"#{n.id} ({date_text(f.date)})" for n, f in hits if (f.date.year, f.date.month) != (year, month)]
            hits = [(n, f) for n, f in hits if (f.date.year, f.date.month) == (year, month)]
            ids, cited = [n.id for n, _ in hits], [_cite(world, n, f) for n, f in hits]
            if outside:
                window_note = (f"Outside {label}, so not counted: "
                               + ", ".join(outside) + ".\n")
        elif spec.args:  # count filtered by item
            hits = [(n, f) for n, f in hits if f.value == spec.args[0]]
            ids, cited = [n.id for n, _ in hits], [_cite(world, n, f) for n, f in hits]
        if not hits:
            return None  # "none shown" is not a fair question for an aggregate
        qtype = "aggregate" if spec.op in ("count", "sum", "max", "list") else "temporal"
        if spec.op == "count":
            val, gold = _num(len(hits)), {"type": "number", "value": len(hits)}
            step = window_note + "Counting them: " + ", ".join(
                f"{i + 1}) #{n.id}" for i, (n, _) in enumerate(hits)) + f". That is {len(hits)}."
        elif spec.op == "sum":
            total = sum(f.amount for _, f in hits)
            val, gold = _num(total), {"type": "number", "value": total}
            step = window_note + _running_sum([f.amount for _, f in hits])
        elif spec.op == "max":
            top = max(f.amount for _, f in hits)
            val, gold = _num(top), {"type": "number", "value": top}
            step = f"The largest is {_num(top)}."
        elif spec.op == "list":
            items = [f.value for _, f in hits]
            val, gold = ", ".join(items), {"type": "set", "value": items}
            step = f"That makes {len(items)}."
        else:
            n, f = hits[0] if spec.op == "first" else hits[-1]
            val, gold = f.value, {"type": "text", "value": f.value, "aliases": []}
            step = f"The {'earliest' if spec.op == 'first' else 'latest'} by date is #{n.id}."
        return Answered(qtype, gold, ids, "\n".join(cited) + "\n" + step, val, q)

    if spec.op == "days_ago":
        (item,) = spec.args
        match = [(n, f) for n, f in hits if f.value == item]
        if not match:
            return _unknown(f"No note mentions {item}, so the question rests on something never recorded.",
                            [], [], q)
        n, f = match[-1]
        days = (world.today - f.date).days
        step = (f"Today is {date_text(world.today)}. Counting from {date_text(f.date)}:\n"
                + _day_count(f.date, world.today) + f"\nThat is {days} days.")
        return Answered("temporal", {"type": "number", "value": days}, [n.id],
                        _cite(world, n, f) + "\n" + step, str(days), q)

    if spec.op == "days_between":
        a, b = spec.args
        fa = [(n, f) for n, f in hits if f.value == a]
        fb = [(n, f) for n, f in hits if f.value == b]
        if not fa or not fb:
            missing = a if not fa else b
            seen = [_cite(world, n, f) for n, f in fa + fb]
            return _unknown(f"No note mentions a trip to {missing}, so the gap cannot be worked out.",
                            seen, [n.id for n, _ in fa + fb], q)
        (na, xa), (nb, xb) = fa[-1], fb[-1]
        days = abs((xb.date - xa.date).days)
        lo, hi = sorted((xa.date, xb.date))
        step = (f"Counting from {date_text(lo)} to {date_text(hi)}:\n" + _day_count(lo, hi)
                + f"\nThat is {days} days.")
        return Answered("temporal", {"type": "number", "value": days}, [na.id, nb.id],
                        _cite(world, na, xa) + "\n" + _cite(world, nb, xb) + "\n" + step, str(days), q)

    if spec.op == "pref":
        return _pref_answer(spec, hits, ids, cited, world, rng)
    raise ValueError(f"unknown spec op {spec.op!r}")


def _options(rng: random.Random, gold: str, wrong: list[str]) -> tuple[list[str], str]:
    opts = rng.sample(wrong, min(3, len(wrong))) + [gold]
    rng.shuffle(opts)
    return opts, LETTERS[opts.index(gold)]


def _pref_answer(spec, hits, ids, cited, world, rng) -> Answered | None:
    current = hits[-1][1].value if hits else None
    if spec.key == "diet":
        if current == "omnivore":
            return None
        if current is None:
            current_allowed = None
        else:
            current_allowed = DIET_ALLOWS[current]
        allowed_kind = rng.choice(current_allowed) if current_allowed else "vegan"
        gold_dish = rng.choice(DISHES[allowed_kind])
        banned = [d for k, ds in DISHES.items() if not current_allowed or k not in current_allowed for d in ds]
        if not current_allowed:
            banned = [d for k, ds in DISHES.items() if k != allowed_kind for d in ds]
        opts, letter = _options(rng, gold_dish, banned)
        stem = "I'm ordering dinner for myself tonight. Which dish should I pick?"
        why = f"so only {gold_dish} fits."
    elif spec.key == "seat":
        target = current or "window"
        opts, letter = _options(rng, SEATS[target], [v for k, v in SEATS.items() if k != target])
        stem = "I'm checking in for a flight. Which seat should I take?"
        why = f"so seat {SEATS[target]} fits."
    elif spec.key == "meetings":
        target = current or "mornings"
        opts, letter = _options(rng, SLOTS[target], [v for k, v in SLOTS.items() if k != target])
        stem = "I need to book a one-hour meeting with a client. Which start time suits me best?"
        why = f"so {SLOTS[target]} fits."
    else:
        target = current or "squash merges"
        name = spec.owner.split(":", 1)[1]
        opts, letter = _options(rng, MERGES[target], [v for k, v in MERGES.items() if k != target])
        stem = f"A pull request on the {name} project is approved. How should I land it?"
        why = f"so '{MERGES[target]}' fits."
    question = stem + " " + " ".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(opts))
    if current is None:
        return _unknown("No note records a preference that settles this.", [], [], question)
    step = (f"The newest preference is in #{hits[-1][0].id}: {current}, " if len(hits) > 1
            else f"The preference is {current}, ") + why
    return Answered("preference", {"type": "choice", "value": letter}, ids, "\n".join(cited) + "\n" + step,
                    letter, question)
