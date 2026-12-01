"""Deterministic note text from facts: several phrasings per fact, every gold value kept verbatim."""

import datetime as dt
import random

import pools
from world import Fact, Note, World

FIRST_ATTR = {
    "city": ("{who} lives in {v}.", "{who} is based in {v}.", "{who} mentioned living in {v}."),
    "employer": ("{who} works at {v}.", "{who} is employed by {v}.", "{who}'s employer is {v}."),
    "role": ("{who} works as a {v}.", "{who}'s job title is {v}.", "{who} is a {v} by trade."),
    "car": ("{who} drives {v}.", "{who} owns {v}.", "{who}'s car is {v}."),
    "sport": ("{who} does {v} for exercise.", "{who}'s main sport is {v}.", "{who} keeps fit with {v}."),
    "pet": ("{who} has a pet: {v}.", "{who} lives with {v}.", "{who} adopted {v}."),
    "database": ("{who} stores its data in {v}.", "{who} runs on {v} as its database.",
                 "The database for {who} is {v}."),
    "host": ("{who} is deployed on {v}.", "{who} is hosted on {v}.", "Production for {who} runs on {v}."),
    "ci": ("{who} runs its tests on {v}.", "CI for {who} is {v}.", "{who} builds in {v}."),
    "framework": ("{who} is built with {v}.", "The web framework of {who} is {v}.", "{who} uses {v}."),
    "staging_port": ("Staging for {who} listens on port {v}.", "{who}'s staging server uses port {v}.",
                     "The staging port of {who} is {v}."),
}
CHANGED_ATTR = {
    "city": ("{who} has moved to {v}.", "{who} relocated to {v}.", "{who} now lives in {v} after a move."),
    "employer": ("{who} started a new job at {v}.", "{who} switched employers and now works at {v}.",
                 "{who} joined {v}."),
    "role": ("{who} changed roles and is now a {v}.", "{who} was promoted to {v}.",
             "{who}'s new job title is {v}."),
    "car": ("{who} sold the old car and now drives {v}.", "{who} replaced the car with {v}.",
            "{who} bought {v}."),
    "sport": ("{who} took up {v} instead.", "{who} switched to {v} for exercise.",
              "{who} gave up the old sport and does {v} now."),
    "database": ("{who} migrated its database to {v}.", "{who} moved off its old database onto {v}.",
                 "The database of {who} is now {v}."),
    "host": ("{who} moved its deployment to {v}.", "{who} was migrated to {v}.",
             "Production for {who} now runs on {v}."),
    "ci": ("{who} switched its CI to {v}.", "{who} now builds in {v}.", "CI for {who} moved to {v}."),
    "framework": ("{who} was rewritten in {v}.", "{who} moved to {v}.", "{who} now uses {v}."),
    "staging_port": ("Staging for {who} moved to port {v}.", "{who}'s staging port changed to {v}.",
                     "Staging of {who} now listens on port {v}."),
}
HEADLINE_ATTR = {
    "city": "Home city: {v}", "employer": "Employer: {v}", "role": "Job: {v}", "car": "Car: {v}",
    "sport": "Exercise: {v}", "pet": "Pet: {v}", "database": "Database: {v}", "host": "Hosting: {v}",
    "ci": "CI: {v}", "framework": "Framework: {v}", "staging_port": "Staging port: {v}",
}
PREF = {
    "diet": ("{who} eats a {v} diet.", "{who} said they are {v} now.", "{who} keeps to a {v} diet."),
    "seat": ("{who} prefers the {v} seat when flying.", "{who} always asks for the {v} seat.",
             "{who} wants {v} seats on flights."),
    "meetings": ("{who} prefers meetings in the {v}.", "{who} asked to keep meetings to {v}.",
                 "{who} is most focused for meetings in the {v}."),
    "merge": ("{who} uses {v} for pull requests.", "The team on {who} agreed to use {v}.",
              "Pull requests on {who} land with {v}."),
}
HEADLINE_PREF = {"diet": "Diet: {v}", "seat": "Seat preference: {v}", "meetings": "Meetings: {v}",
                 "merge": "Merge policy: {v}"}

DAY_WORDS = {0: "today", 1: "yesterday", 2: "two days ago"}


def date_text(d: dt.date) -> str:
    return f"{d.day} {d.strftime('%B %Y')}"


def who_text(world: World, owner: str) -> str:
    first = world.user.split()[0]
    if owner == "user":
        return first
    if owner.startswith("project:"):
        return f"the {owner.split(':', 1)[1]} project"
    name = world.relatives.get(owner)
    return f"{first}'s {owner} {name}" if name else f"{first}'s {owner}"


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _uncap(s: str) -> str:
    """Lower-case the first letter unless it starts an acronym (CI)."""
    return s if s[1:2].isupper() else s[:1].lower() + s[1:]


def _event_sentence(rng: random.Random, world: World, note: Note, f: Fact) -> tuple[str, str]:
    first = world.user.split()[0]
    when = DAY_WORDS[f.relative_day] if rng.random() < 0.7 else f"on {date_text(f.date)}"
    if f.key == "book":
        line = rng.choice((f"{first} finished reading {f.value}.", f"{first} just finished {f.value}.",
                           f"{first} read {f.value} to the end and liked it."))
        return f"Finished {f.value}", line
    if f.key == "trip":
        line = rng.choice((f"{first} got back from a trip to {f.value} {when}.",
                           f"{first} returned from {f.value} {when}.",
                           f"{first} came home from a few days in {f.value} {when}."))
        return f"Trip to {f.value}", line
    if f.key == "expense":
        amount = f"{f.amount:.0f} euros"
        line = rng.choice((f"{first} spent {amount} on {f.value}.", f"{first} paid {amount} for {f.value}.",
                           f"{_cap(f.value)} cost {first} {amount} this time."))
        return f"Spending on {f.value}", line
    if f.key == "run":
        km = f"{f.amount:.0f} km"
        line = rng.choice((f"{first} ran {km} {when}.", f"{first} logged a {km} run {when}.",
                           f"{first} went for a {km} run {when}."))
        return "Running log", line
    if f.key == "incident":
        who = who_text(world, f.owner)
        line = rng.choice((f"{_cap(who)} had an outage in {f.value} {when}.",
                           f"{f.value[:1].upper() + f.value[1:]} of {who} went down {when}.",
                           f"There was an incident with {f.value} on {who} {when}."))
        return f"Incident: {f.value}", line
    raise ValueError(f"no template for event kind {f.key!r}")


def render_note(world: World, note: Note, history_index: dict[tuple[str, str], list[int]]) -> None:
    """Fill note.headline and note.story in place, seeded by the world and note id."""
    rng = random.Random(f"{world.split}:{world.seed}:note:{note.id}")
    if not note.facts:
        note.headline = "Small talk"
        note.story = " ".join(rng.sample(pools.CHATTER, 1) + rng.sample(pools.FILLER, 1))
        return
    lines, headlines = [], []
    for f in note.facts:
        who = who_text(world, f.owner)
        if f.kind == "attr":
            ids = history_index[(f.owner, f.key)]
            table = CHANGED_ATTR if ids.index(note.id) > 0 and f.key in CHANGED_ATTR else FIRST_ATTR
            lines.append(_cap(rng.choice(table[f.key]).format(who=who, v=f.value)))
            headlines.append(_cap(HEADLINE_ATTR[f.key].format(v=f.value)))
        elif f.kind == "pref":
            lines.append(_cap(rng.choice(PREF[f.key]).format(who=who, v=f.value)))
            headlines.append(HEADLINE_PREF[f.key].format(v=f.value))
        else:
            headline, line = _event_sentence(rng, world, note, f)
            lines.append(line)
            headlines.append(headline)
    if f.owner != "user" and f.kind == "attr":
        headlines = [f"{_cap(who_text(world, f.owner))}: {_uncap(h)}" for h in headlines]
    filler = rng.sample(pools.FILLER, rng.randint(0, 2))
    note.headline = "; ".join(headlines)
    note.story = " ".join(lines + filler)


def history_index(world: World) -> dict[tuple[str, str], list[int]]:
    """For every (owner, attribute), the ids of the notes that set it, oldest first."""
    index: dict[tuple[str, str], list[int]] = {}
    for note, f in world.facts():
        if f.kind == "attr":
            index.setdefault((f.owner, f.key), []).append(note.id)
    return index


def render_world(world: World) -> World:
    index = history_index(world)
    for note in world.notes:
        render_note(world, note, index)
    return world
