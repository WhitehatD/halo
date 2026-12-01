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

    n_sessions = rng.randint(20, 45)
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

    for slot in rng.sample(slots, rng.randint(6, 14)):
        pending.append((slot, "user.chatter", []))

    pending.sort(key=lambda p: (p[0], p[1]))
    notes = [Note(i + 1, dates[slot], subject, facts) for i, (slot, subject, facts) in enumerate(pending)]
    return World(seed, split, user, relatives, projects, today, notes)


def _add_events(rng, kind, split, slots, dates, projects, add) -> None:
    count = rng.randint(2, 8)
    picks = sorted(rng.sample(slots, count))
    if kind == "book":
        titles = rng.sample(pools.entity_pool("title", split), count)
        for slot, title in zip(picks, titles):
            add(slot, "user.books", Fact("event", "user", "book", title, dates[slot]))
    elif kind == "trip":
        cities = rng.sample(pools.entity_pool("city", split), count)
        for slot, city in zip(picks, cities):
            back = rng.choice((0, 1, 1, 2))
            add(slot, "user.travel", Fact("event", "user", "trip", city, dates[slot] - dt.timedelta(days=back),
                                          relative_day=back))
    elif kind == "expense":
        category = rng.choice(pools.EXPENSE_CATEGORIES)
        for slot in picks:
            amount = float(rng.randrange(8, 240))
            add(slot, "user.spending", Fact("event", "user", "expense", category, dates[slot], amount=amount))
    elif kind == "run":
        for slot in picks:
            km = float(rng.choice((3, 4, 5, 6, 7, 8, 10, 12, 15, 21)))
            add(slot, "user.running", Fact("event", "user", "run", "run", dates[slot], amount=km))
    elif kind == "incident":
        project = rng.choice(projects)
        for slot in picks:
            service = rng.choice(pools.INCIDENT_SERVICES)
            add(slot, f"{project.lower()}.incidents",
                Fact("event", f"project:{project}", "incident", service, dates[slot]))
