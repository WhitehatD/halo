"""A world: one synthetic person's months of sessions, as dated facts grouped into notes."""

import datetime as dt
import random
from dataclasses import dataclass, field

import pools

# Attribute keys a person can hold, with the pool each value is drawn from.
PERSON_ATTRS = {
    "city": "city",
    "employer": "company",
    "role": pools.ROLES,
    "car": pools.CARS,
    "sport": pools.SPORTS,
    "pet": "pet",
}
RELATIVE_ATTRS = ("city", "employer", "role", "pet")
RELATIONS = ("cousin", "best friend", "colleague", "neighbour", "flatmate", "manager")
PROJECT_ATTRS = {
    "database": pools.DATABASES,
    "host": pools.HOSTS,
    "ci": pools.CI_SYSTEMS,
    "framework": pools.FRAMEWORKS,
    "staging_port": tuple(str(p) for p in range(8000, 9000, 37)),
}
# Preferences: each value, and which multiple-choice option kinds it accepts.
PREFERENCES = {
    "diet": ("vegan", "vegetarian", "pescatarian", "omnivore"),
    "seat": ("window", "aisle"),
    "meetings": ("mornings", "afternoons"),
    "merge": ("squash merges", "rebase merges", "merge commits"),
}
EVENT_KINDS = ("book", "trip", "expense", "run", "incident")


@dataclass(frozen=True)
class Fact:
    """One thing a note states. `date` is when it became true or happened, which can precede the note."""

    kind: str  # attr | event | pref
    owner: str  # "user", a relation such as "sister", or "project:<Name>"
    key: str  # attribute or preference key, or event kind
    value: str  # attribute or preference value, or the event's item (title, city, category, service)
    date: dt.date
    amount: float | None = None  # euros for an expense, km for a run
    relative_day: int = 0  # how many days before the note it happened: 0 today, 1 yesterday


@dataclass
class Note:
    id: int
    date: dt.date
    subject: str
    facts: list[Fact]
    headline: str = ""
    story: str = ""
    anchors: list[str] = field(default_factory=list)  # phrases a rewrite must keep verbatim
    renderer: str = "template"


@dataclass
class World:
    seed: int
    split: str
    user: str
    relatives: dict[str, str]  # relation -> first name
    projects: list[str]
    today: dt.date
    notes: list[Note] = field(default_factory=list)

    def facts(self) -> list[tuple[Note, Fact]]:
        return [(n, f) for n in self.notes for f in n.facts]


def _value(rng: random.Random, pool, split: str, taken: set[str]) -> str:
    if isinstance(pool, tuple):
        choices = pool
    elif pool == "pet":
        choices = tuple(f"{name} the {sp}" for name in pools.entity_pool("pet_name", split) for sp in pools.SPECIES)
    else:
        choices = pools.entity_pool(pool, split)
    free = [c for c in choices if c not in taken]
    value = rng.choice(free)
    taken.add(value)
    return value


def _history(rng: random.Random, pool, split: str, n_values: int, slots: list[int]) -> list[tuple[int, str]]:
    """n_values distinct values, each set at a later session slot than the one before."""
    taken: set[str] = set()
    picks = sorted(rng.sample(slots, n_values))
    return [(slot, _value(rng, pool, split, taken)) for slot in picks]


def build_world(seed: int, split: str) -> World:
    """A deterministic world for (seed, split); the split decides which entity names it may use."""
    rng = random.Random(f"{split}:{seed}")
    first = rng.choice(pools.entity_pool("first_name", split))
    user = f"{first} {rng.choice(pools.LAST_NAMES)}"
    names = [n for n in pools.entity_pool("first_name", split) if n != first]
    relations = rng.sample(RELATIONS, rng.randint(2, 4))
    relatives = dict(zip(relations, rng.sample(names, len(relations))))
    projects = rng.sample(pools.entity_pool("project", split), rng.randint(1, 2))

    n_sessions = rng.randint(35, 70)
    start = dt.date(2025, 1, 1) + dt.timedelta(days=rng.randint(0, 540))
    dates, day = [], start
    for _ in range(n_sessions):
        day += dt.timedelta(days=rng.randint(1, 9))
        dates.append(day)
    slots = list(range(n_sessions))
    today = dates[-1] + dt.timedelta(days=rng.randint(1, 20))

    pending: list[tuple[int, str, list[Fact]]] = []  # (slot, subject, facts)

    def add(slot: int, subject: str, fact: Fact) -> None:
        pending.append((slot, subject, [fact]))

    for key in rng.sample(list(PERSON_ATTRS), rng.randint(3, 5)):
        n_values = rng.choices((1, 2, 3, 4), weights=(3, 4, 2, 1))[0] if key != "pet" else 1
        for slot, value in _history(rng, PERSON_ATTRS[key], split, n_values, slots):
            add(slot, f"user.{key}", Fact("attr", "user", key, value, dates[slot]))

    for relation in relatives:
        for key in rng.sample(RELATIVE_ATTRS, rng.randint(1, 2)):
            n_values = rng.choices((1, 2), weights=(3, 1))[0]
            for slot, value in _history(rng, PERSON_ATTRS[key], split, n_values, slots):
                subject = f"{relation.replace(' ', '_')}.{key}"
                add(slot, subject, Fact("attr", relation, key, value, dates[slot]))

    for project in projects:
        for key in rng.sample(list(PROJECT_ATTRS), rng.randint(2, 4)):
            n_values = rng.choices((1, 2, 3), weights=(3, 3, 1))[0]
            for slot, value in _history(rng, PROJECT_ATTRS[key], split, n_values, slots):
                subject = f"{project.lower()}.{key}"
                add(slot, subject, Fact("attr", f"project:{project}", key, value, dates[slot]))

    project_of_merge = rng.choice(projects)
    for key in rng.sample(list(PREFERENCES), rng.randint(1, 3)):
        n_values = rng.choices((1, 2), weights=(1, 1))[0]
        for slot, value in _history(rng, PREFERENCES[key], split, n_values, slots):
            owner = f"project:{project_of_merge}" if key == "merge" else "user"
            subject = f"{project_of_merge.lower()}.preference.merge" if key == "merge" else f"user.preference.{key}"
            add(slot, subject, Fact("pref", owner, key, value, dates[slot]))

    for kind in rng.sample(EVENT_KINDS, rng.randint(3, 5)):
        _add_events(rng, kind, split, slots, dates, projects, add)

    for slot, subject, fact in _decoys(rng, split, pending, dates, slots):
        add(slot, subject, fact)

    for slot in rng.sample(slots, rng.randint(15, 35)):
        pending.append((slot, "user.chatter", []))

    pending = _bundle_sessions(rng, pending)
    pending.sort(key=lambda p: (p[0], p[1]))
    notes = [Note(i + 1, dates[slot], subject, facts) for i, (slot, subject, facts) in enumerate(pending)]
    return World(seed, split, user, relatives, projects, today, notes)


KM = (3, 4, 5, 6, 7, 8, 10, 12, 15, 21)
EVENT_SUBJECT = {"book": "user.books", "trip": "user.travel", "expense": "user.spending", "run": "user.running"}
SESSION_SUBJECTS = ("user.session-notes", "user.catch-up", "user.weekly-checkin")


def _event(kind: str, owner: str, value: str, note_date: dt.date, back: int, amount: float | None = None) -> Fact:
    return Fact("event", owner, kind, value, note_date - dt.timedelta(days=back), amount=amount, relative_day=back)


def _add_events(rng, kind, split, slots, dates, projects, add) -> None:
    count = rng.randint(3, 10)
    picks = sorted(rng.sample(slots, count))
    if kind == "book":
        titles = rng.sample(pools.entity_pool("title", split), count)
        for slot, title in zip(picks, titles):
            add(slot, "user.books", _event("book", "user", title, dates[slot], rng.choice((0, 0, 1, 2))))
    elif kind == "trip":
        cities = rng.sample(pools.entity_pool("city", split), count)
        for slot, city in zip(picks, cities):
            add(slot, "user.travel", _event("trip", "user", city, dates[slot], rng.choice((0, 1, 1, 2, 3, 4, 5, 6))))
    elif kind == "expense":
        category = rng.choice(pools.EXPENSE_CATEGORIES)
        for slot in picks:
            add(slot, "user.spending", _event("expense", "user", category, dates[slot], 0, float(rng.randrange(8, 240))))
    elif kind == "run":
        for slot in picks:
            add(slot, "user.running", _event("run", "user", "run", dates[slot], rng.choice((0, 0, 1, 2, 3)),
                                             float(rng.choice(KM))))
    elif kind == "incident":
        project = rng.choice(projects)
        for slot in picks:
            add(slot, f"{project.lower()}.incidents", _event("incident", f"project:{project}",
                rng.choice(pools.INCIDENT_SERVICES), dates[slot], rng.choice((0, 0, 1, 2, 3))))


def _decoys(rng, split, pending, dates, slots) -> list[tuple[int, str, Fact]]:
    """Plans, refusals and abandoned attempts near real facts: mentioned, never true, never counted."""
    held: dict[tuple[str, str], tuple[str, set[str], Fact]] = {}
    for _, subject, facts in pending:
        for f in facts:
            entry = held.setdefault((f.owner, f.key), (subject, set(), f))
            entry[1].add(f.value)
    candidates = []
    for (owner, key), (subject, values, sample) in held.items():
        if sample.kind == "pref" or key in ("role", "pet", "staging_port") or (owner != "user" and key in
                                                                               ("city", "employer")):
            continue
        if key in ("expense", "run", "incident"):
            value = sample.value if key != "incident" else rng.choice(pools.INCIDENT_SERVICES)
        else:
            pool = {"city": "city", "employer": "company", "book": "title", "trip": "city"}.get(key)
            choices = pools.entity_pool(pool, split) if pool else PERSON_ATTRS.get(key) or PROJECT_ATTRS[key]
            value = rng.choice([c for c in choices if c not in values])
        candidates.append((owner, key, subject, value, sample.kind))
    out = []
    for owner, key, subject, value, kind in rng.sample(candidates, min(len(candidates), rng.randint(5, 12))):
        slot = rng.choice(slots)
        amount = float(rng.randrange(8, 240)) if key == "expense" else float(rng.choice(KM)) if key == "run" else None
        back = rng.choice((0, 1, 2)) if kind == "event" else 0
        fact = Fact("decoy", owner, key, value, dates[slot] - dt.timedelta(days=back), amount=amount,
                    relative_day=back)
        out.append((slot, subject if rng.random() < 0.6 else "user.plans", fact))
    return out


def _bundle_sessions(rng, pending):
    """Merge some sessions' single-fact notes into one note under a generic subject, as a real session note."""
    by_slot: dict[int, list] = {}
    for entry in pending:
        by_slot.setdefault(entry[0], []).append(entry)
    out = []
    for slot, entries in by_slot.items():
        with_facts = [e for e in entries if e[2]]
        if len(with_facts) >= 2 and rng.random() < 0.45:
            merged = [f for e in with_facts[:4] for f in e[2]]
            out.append((slot, rng.choice(SESSION_SUBJECTS), merged))
            out.extend(with_facts[4:])
            out.extend(e for e in entries if not e[2])
        else:
            out.extend(entries)
    return out
