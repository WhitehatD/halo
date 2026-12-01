"""Vocabulary the worlds are built from, with entity pools split into disjoint train and eval halves."""

import hashlib
import itertools

FIRST_NAMES = (
    "Mara Ines Tomas Lena Jonah Petra Ravi Noor Elif Bruno Hana Oskar Talia Felix Amara Linus Zofia Kenji "
    "Selin Matteo Ilse Dario Freya Anton Yara Emil Chiara Rafael Ada Viktor Leila Soren Nadia Hugo Mirela "
    "Casper Ingrid Teo Sabine Malik Greta Pavel Lucia Arjun Wren Otto Elena Bastian Ayla Milan Rosa Kai "
    "Thea Lorenz Dalia Jasper Nika Florin Iris Marek Juno Stellan Liv Cosmin Edda Tariq Vera Anselm Maya"
).split()
LAST_NAMES = (
    "Ilic Moreau Varga Lindqvist Okafor Brandt Castell Novak Haddad Ferreira Kowalski Duarte Albescu "
    "Petrov Sandoval Holm Marchetti Yilmaz Strand Kaminski Rossi Dumitru Becker Ozturk Larsen Navarro "
    "Weiss Popescu Laine Romero Fischer Andersen Costa Nieminen Toth Keller Sauer Vidal Eriksen Mazur"
).split()
CITIES = (
    "Porto Lyon Utrecht Ghent Leipzig Bologna Krakow Tallinn Bergen Graz Valencia Brno Aarhus Cluj Malmo "
    "Bilbao Ljubljana Turku Antwerp Nantes Basel Gdansk Seville Trieste Tartu Rotterdam Salzburg Bordeaux "
    "Riga Zagreb Linz Coimbra Uppsala Wroclaw Lille Genoa Freiburg Debrecen Vilnius Split Galway Innsbruck "
    "Toulouse Aalborg Lugano Plovdiv Kaunas Granada Bremen Ostrava"
).split()
COMPANY_HEADS = (
    "Larkspur Tidewell Ferngate Copperline Halvard Brightmoor Quillon Ashgrove Northpeak Silverfin Oakhurst "
    "Meridel Stonebay Velloran Cindral Harrowby Lumen Kestrel Ironleaf Bluehaven"
).split()
COMPANY_TAILS = "Analytics Logistics Health Robotics Labs Foods Energy Systems Media Bank Insurance Studio".split()
PROJECT_NAMES = (
    "Orbit Kestrel Lantern Harbor Juniper Basalt Comet Wicket Sable Thistle Ember Quarry Marlin Fathom "
    "Cobalt Nimbus Tundra Garnet Pylon Rivet Saffron Zephyr Bramble Halcyon Indigo Larch Mosaic Onyx"
).split()
PET_NAMES = (
    "Pixel Biscuit Mochi Juniper Pepper Olive Ziggy Nugget Clover Saffi Tofu Maple Bruno Kiwi Luna Basil "
    "Ginger Pickle Waffle Remy Nala Cosmo Fig Hazel Otis Poppy Sushi Toast Miso Wasabi"
).split()
TITLE_ADJ = (
    "Silent Hollow Crimson Distant Paper Northern Glass Last Hidden Burning Quiet Restless Salt Iron Winter "
    "Velvet Broken Golden Seventh Patient"
).split()
TITLE_NOUN = (
    "Orchard Lighthouse Cartographer Archive Harbour Garden Engine Season Kingdom Atlas River Signal Circus "
    "Tide Library Meadow Ferry Observatory Workshop Bridge"
).split()

ROLES = (
    "data analyst", "product manager", "backend engineer", "UX designer", "nurse", "accountant",
    "civil engineer", "teacher", "pharmacist", "marketing lead", "site reliability engineer",
    "architect", "research scientist", "sales manager", "physiotherapist",
)
CARS = (
    "a Skoda Octavia", "a Toyota Yaris", "a Volvo V60", "a Renault Zoe", "a Mazda 3", "a Kia Niro",
    "a Fiat Panda", "a Peugeot 308", "a Hyundai Ioniq 5", "a Dacia Duster",
)
SPECIES = ("dog", "cat", "rabbit", "parrot", "tortoise", "hamster")
SPORTS = ("bouldering", "swimming", "tennis", "rowing", "yoga", "cycling", "padel", "running")
DATABASES = ("PostgreSQL 16", "PostgreSQL 17", "MySQL 8.4", "SQLite", "MariaDB 11", "CockroachDB", "DuckDB")
HOSTS = ("Fly.io", "a Hetzner VPS", "AWS ECS", "Google Cloud Run", "Render", "a DigitalOcean droplet", "Railway")
CI_SYSTEMS = ("GitHub Actions", "GitLab CI", "Buildkite", "CircleCI", "Woodpecker CI", "Jenkins")
FRAMEWORKS = ("Django", "FastAPI", "Rails", "Next.js", "SvelteKit", "Spring Boot", "Phoenix", "Laravel")
EXPENSE_CATEGORIES = ("groceries", "concert tickets", "plants", "books", "bike repairs", "takeaway")
INCIDENT_SERVICES = ("the login service", "the payment webhook", "the search index", "the image resizer", "the nightly backup")

FILLER = (
    "The rest of the session was small talk about the weather.",
    "They also mentioned being tired after a long week.",
    "Nothing else came up worth keeping.",
    "The conversation then drifted to weekend plans that were not settled.",
    "They said they would follow up later if anything changed.",
    "Most of the session was spent on an unrelated spreadsheet question.",
    "They asked for a short summary and then signed off.",
    "A podcast recommendation came up but no name was given.",
    "They briefly complained about a slow train.",
    "The rest was a quick check on calendar formatting.",
)
CHATTER = (
    "Asked for help drafting a polite email to a landlord about a leaking tap.",
    "Wanted a recipe idea for a rainy evening; no decision was made.",
    "Talked through how to split a long report into sections.",
    "Asked how to convert a spreadsheet column of dates to ISO format.",
    "Brainstormed names for a birthday playlist without choosing one.",
    "Asked for a reminder of how compound interest works.",
    "Discussed whether to repaint a bookshelf; undecided.",
    "Asked how long to boil an egg for a soft yolk.",
    "Wanted tips on keeping houseplants alive over a holiday.",
    "Asked for a quick explanation of what a VPN does.",
)


def _split_of(item: str) -> str:
    """'eval' for about a quarter of items, 'train' for the rest; stable across runs and machines."""
    return "eval" if hashlib.sha256(item.encode()).digest()[0] < 64 else "train"


def _partition(items) -> dict[str, tuple[str, ...]]:
    halves = {"train": [], "eval": []}
    for item in items:
        halves[_split_of(item)].append(item)
    return {k: tuple(v) for k, v in halves.items()}


def _combos(heads, tails, fmt):
    return [fmt.format(a, b) for a, b in itertools.product(heads, tails)]


ENTITY_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "first_name": _partition(FIRST_NAMES),
    "city": _partition(CITIES),
    "company": _partition(_combos(COMPANY_HEADS, COMPANY_TAILS, "{} {}")),
    "project": _partition(PROJECT_NAMES),
    "pet_name": _partition(PET_NAMES),
    "title": _partition(_combos(TITLE_ADJ, TITLE_NOUN, "The {} {}")),
}


def entity_pool(kind: str, split: str) -> tuple[str, ...]:
    """The names of one entity kind that a split may use; train and eval never share one."""
    return ENTITY_POOLS[kind][split]
