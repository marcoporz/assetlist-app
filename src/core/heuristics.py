"""Rule-based visual planning.

This module is the offline brain of AssetList: it turns a transcript beat into a
shotlist-style asset request (one base visual + optional overlays + optional SFX).
It is intentionally rich: a 3-minute voiceover should produce dozens of precise
assets, not three generic ones.

The LLM path in :mod:`analyzer` uses the same output shape, so the rest of the
app does not care whether the plan came from a model or from these rules.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models import Asset, AssetRole, AssetStatus, AssetType, Priority, Segment

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

STOPWORDS = set(
    """a an the of to in on at for with and or but that this these those is was were be been
    being it its he she they we you i my your his her their our as by from into over under about
    than then so if when while until because what who how why where which do does did done have
    has had will would can could should may might must not no yes okay ok well now just also more
    most much many some any all every each other another such own same very too only even still
    yet already again ever never always often sometimes usually really actually basically
    literally maybe perhaps probably definitely absolutely totally completely""".split()
)

# Words that should not become proper nouns on their own.
NAME_STOP = STOPWORDS | {
    "okay", "ok", "well", "so", "then", "now", "but", "and", "who", "what", "why", "how",
    "when", "where", "which", "the", "this", "that", "these", "those", "i", "i'm", "it's",
    "there", "here", "former", "new", "one", "two", "three", "cocoa", "water", "nobody",
    "everything", "nothing", "something", "anything", "yes", "no", "brother", "bravo",
    "god", "honestly", "maybe", "really", "ceo", "president", "founder", "dr", "mr",
    "mrs", "ms", "supreme", "court", "united", "states", "us", "usa",
}

# Unambiguous brand aliases (lowercase -> display name).
BRAND_ALIASES = {
    "nestlé": "Nestlé",
    "nestle": "Nestlé",
    "ness cafe": "Nescafé",
    "nescafé": "Nescafé",
    "nescafe": "Nescafé",
    "kit kat": "KitKat",
    "kitkat": "KitKat",
    "san pellegrino": "San Pellegrino",
    "pellegrino": "San Pellegrino",
    "pelugrino": "San Pellegrino",
    "l'oreal": "L'Oréal",
    "loreal": "L'Oréal",
    "l’oreal": "L'Oréal",
    "maggi": "Maggi",
    "perrier": "Perrier",
    "coca-cola": "Coca-Cola",
    "coca cola": "Coca-Cola",
    "mcdonald's": "McDonald's",
    "mcdonalds": "McDonald's",
    "starbucks": "Starbucks",
    "microsoft": "Microsoft",
    "google": "Google",
    "amazon": "Amazon",
    "tesla": "Tesla",
    "openai": "OpenAI",
    "netflix": "Netflix",
    "disney": "Disney",
    "samsung": "Samsung",
    "sony": "Sony",
}

# Brands that only make sense with series context (avoid false positives).
CONTEXT_BRANDS = {
    "umbrella": "Umbrella Corporation",
    "umbrella corporation": "Umbrella Corporation",
    "umbrella corp": "Umbrella Corporation",
}

PLACE_NAMES = {
    "africa": "Africa",
    "asia": "Asia",
    "europe": "Europe",
    "ethiopia": "Ethiopia",
    "michigan": "Michigan",
    "flint": "Flint",
    "mali": "Mali",
    "ivory coast": "Ivory Coast",
    "raccoon city": "Raccoon City",
    "united states": "the United States",
    "china": "China",
    "india": "India",
    "brazil": "Brazil",
    "london": "London",
    "paris": "Paris",
    "new york": "New York",
    "california": "California",
    "texas": "Texas",
    "germany": "Germany",
    "france": "France",
    "italy": "Italy",
    "spain": "Spain",
    "japan": "Japan",
    "korea": "Korea",
    "mexico": "Mexico",
    "canada": "Canada",
    "australia": "Australia",
    "nigeria": "Nigeria",
    "kenya": "Kenya",
    "egypt": "Egypt",
}

OBJECT_RULES = [
    ("water", {"water", "tap", "pipe", "river", "bottle", "pump", "pumped", "lead", "lid", "dirty"}),
    ("baby", {"baby", "babies", "infant", "formula", "milk", "breast", "mother", "mothers", "crib", "newborn"}),
    ("cocoa", {"cocoa", "chocolate", "plantation", "beans", "harvest"}),
    ("lab", {"virus", "lab", "laboratory", "experiment", "experiments", "sample", "rats", "zombie", "zombies", "raccoon"}),
    ("court", {"court", "case", "gavel", "lawyer", "judge", "compensation", "conviction", "verdict"}),
    ("money", {"dollars", "dollar", "million", "millions", "billion", "money", "check", "bill", "price", "paid", "pay", "cost", "euros"}),
    ("products", {"brand", "brands", "product", "products", "package", "packaging", "label", "shelf", "supermarket", "logo", "logos"}),
    ("people", {"people", "families", "children", "kids", "mothers", "nurses", "government", "country", "workers"}),
    ("famine", {"famine", "starving", "hungry", "drought", "aid", "camp"}),
    ("death", {"died", "die", "death", "dead", "cemetery", "memorial", "hospital", "killed", "bombs"}),
    ("research", {"looked", "research", "document", "documents", "report", "article", "scandal", "headline", "news", "photo", "archive"}),
    ("movie", {"movie", "film", "scene", "fiction", "watched"}),
]

OBJECT_LABELS = {
    "water": "water",
    "baby": "baby formula",
    "cocoa": "cocoa plantation",
    "lab": "virus lab",
    "court": "court case",
    "money": "money",
    "products": "brand products",
    "people": "people affected",
    "famine": "famine",
    "death": "human cost",
    "research": "research documents",
    "movie": "movie scene",
}

MARKERS = {
    "so", "but", "then", "now", "well", "and", "because", "when", "while", "until",
    "in", "at", "from", "for", "with", "meanwhile", "however", "finally",
}

FILLER_WORDS = {
    "okay", "ok", "yeah", "so", "well", "right", "then", "now", "and", "but", "like",
    "you", "know", "i", "mean", "brother", "bravo", "just", "really", "actually",
}

CONTINUATION_STARTS = (
    "and ", "but ", "so ", "then ", "that ", "which ", "because ", "when ", "while ",
    "until ", "right ", "in ", "at ", "for ", "from ", "with ", "much ",
)

FUNCTION_WORDS = set(
    """a an the of to in on at for with and or but that this these those is was were be been
    being it its he she they we you i my your his her their our as by from into over under about
    than then so if when while until because""".split()
)

UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000, "billion": 1000000000, "trillion": 1000000000000}

_NUM_WORD = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
_SCALE_WORD = r"(?:hundred|thousand|million|billion|trillion)"
_NUMBER_RE = re.compile(
    rf"\b(?:(?:{_NUM_WORD}|a|an)\s+)*{_SCALE_WORD}(?:\s+{_SCALE_WORD})*(?:\s+(?:and\s+)?{_NUM_WORD})*\b"
    rf"|\b{_NUM_WORD}(?:\s+{_NUM_WORD})*\b"
    rf"|\b(?:millions|billions|thousands|hundreds)\b",
    re.IGNORECASE,
)

ALLOWED_ANIMATIONS = {
    "static", "push-in-slow", "pull-out-slow", "push-in-fast",
    "pan-lr", "pan-rl", "drift-up",
}
ALLOWED_TRANSITIONS = {"cut", "glitch", "flash", "dip-to-black", "whip-pan", "cross-dissolve"}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Plan:
    kind: str
    intent: str
    description: str
    why: str
    keywords: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    animation: str = "static"
    transition: str = "cut"
    text: str | None = None
    notes: str = ""
    priority: str = "high"
    layer: str = "base"
    start: float | None = None
    duration: float | None = None


@dataclass
class Features:
    lower: str
    numbers: list[str]
    years: list[str]
    brands: list[str]
    people: list[str]
    places: list[str]
    objects: list[str]
    proper_nouns: list[str]
    quote: str | None
    comparison: bool
    question: bool
    movie: bool
    research: bool
    human: bool
    topic: str
    content: list[str]


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        item = (item or "").strip()
        if item and item.lower() not in {x.lower() for x in out}:
            out.append(item)
    return out


def _short(text: str, limit: int = 90) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "…"


def _clean_token(word: str) -> str:
    return re.sub(r"[^\wÀ-ÿ%$'\-]", "", word).lower()


def _number_words_to_int(words: list[str]) -> int:
    total = 0
    current = 0
    for word in words:
        word = word.lower()
        if word in ("a", "an"):
            current += 1
        elif word in UNITS:
            current += UNITS[word]
        elif word in TENS:
            current += TENS[word]
        elif word == "hundred":
            current = (current or 1) * 100
        elif word in SCALES:
            total += (current or 1) * SCALES[word]
            current = 0
    return total + current


def _extract_numbers(text: str) -> list[str]:
    found: list[str] = []
    lower = text.lower()

    for match in re.finditer(r"\$\s?(\d[\d,\.]*)", text):
        found.append("$" + match.group(1))
    for match in re.finditer(r"(\d[\d,\.]*)\s*%", text):
        found.append(match.group(1) + "%")
    for match in re.finditer(r"(?<![\w$])(\d[\d,\.]*)(?![\w%])", text):
        value = match.group(1)
        if re.fullmatch(r"(19|20)\d{2}", value):
            continue
        if len(value.replace(",", "").replace(".", "")) < 3:
            continue
        found.append(value)

    for match in _NUMBER_RE.finditer(lower):
        phrase = match.group(0).strip()
        if not phrase:
            continue
        if phrase in {"millions", "billions", "thousands", "hundreds"}:
            found.append(phrase.upper())
            continue
        value = _number_words_to_int(phrase.replace("-", " ").split())
        if value <= 0:
            continue
        after = lower[match.end(): match.end() + 18]
        currency = None
        if re.match(r"\s*dollars?\b", after):
            currency = "$"
        elif re.match(r"\s*euros?\b", after):
            currency = "€"
        elif re.match(r"\s*pounds?\b", after):
            currency = "£"
        if currency:
            found.append(f"{currency}{value:,}")
        elif "%" in text[match.end(): match.end() + 3]:
            found.append(f"{value}%")
        elif value >= 100:
            found.append(f"{value:,}")

    return _dedupe(found)


def _extract_years(text: str) -> list[str]:
    years: list[str] = []
    for match in re.finditer(r"\b(19\d{2}|20\d{2})\b", text):
        years.append(match.group(1))
    for match in re.finditer(r"\b(\d{2})s\b", text, re.IGNORECASE):
        decade = int(match.group(1))
        if 30 <= decade <= 90:
            years.append(f"19{decade}s")
    return _dedupe(years)


def _extract_brands(text: str, context_brands: set[str] | None = None) -> list[str]:
    lower = text.lower()
    normalized = re.sub(r"\s*'\s*", "'", lower)
    aliases = dict(BRAND_ALIASES)
    if context_brands:
        for alias in context_brands:
            aliases[alias] = CONTEXT_BRANDS.get(alias, alias.title())
    matches: dict[str, int] = {}
    for alias, display in sorted(aliases.items(), key=lambda item: -len(item[0])):
        match = re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", normalized)
        if match:
            position = match.start()
            if display not in matches or position < matches[display]:
                matches[display] = position
    return [display for display, _ in sorted(matches.items(), key=lambda item: item[1])]


def _extract_places(text: str, brands: list[str]) -> list[str]:
    lower = text.lower()
    matches: dict[str, int] = {}
    for alias, display in sorted(PLACE_NAMES.items(), key=lambda item: -len(item[0])):
        match = re.search(rf"\b{re.escape(alias)}\b", lower)
        if match and (display not in matches or match.start() < matches[display]):
            matches[display] = match.start()
    if re.search(r"\bUS\b", text):
        matches.setdefault("the US", 0)
    if re.search(r"\bUSA\b", text):
        matches.setdefault("the USA", 0)

    brand_lower = {b.lower() for b in brands}
    for match in re.finditer(r"\b(?:in|from|to|at)\s+([A-Z][a-zA-ZÀ-ÿ'’\-]+)", text):
        candidate = match.group(1)
        if candidate.lower() in STOPWORDS or candidate.lower() in brand_lower:
            continue
        if candidate not in matches:
            matches[candidate] = match.start()
    return [display for display, _ in sorted(matches.items(), key=lambda item: item[1])]


def _extract_objects(text: str) -> list[str]:
    lower = text.lower()
    found: list[str] = []
    for name, words in OBJECT_RULES:
        if any(re.search(rf"\b{re.escape(word)}\b", lower) for word in words):
            found.append(name)
    return found


def _extract_proper_nouns(text: str) -> list[str]:
    found: list[str] = []
    for match in re.finditer(r"\b([A-Z][a-zA-ZÀ-ÿ'’\-]+(?:\s+[A-Z][a-zA-ZÀ-ÿ'’\-]+){0,3})\b", text):
        words = match.group(1).split()
        while words and words[0].lower() in NAME_STOP:
            words.pop(0)
        while words and words[-1].lower() in NAME_STOP:
            words.pop()
        if not words:
            continue
        candidate = " ".join(words)
        if len(candidate) < 2 or candidate.lower() in NAME_STOP:
            continue
        found.append(candidate)
    return _dedupe(found)


def _extract_people(text: str, proper_nouns: list[str], brands: list[str], places: list[str]) -> list[str]:
    lower = text.lower()
    people: list[str] = []
    for title in ("ceo", "founder", "president", "spokesperson", "chairman", "director"):
        if re.search(rf"\b{title}\b", lower):
            people.append(title.upper() if title == "ceo" else title)
    brand_lower = {b.lower() for b in brands}
    brand_compact = {re.sub(r"\s+", "", b.lower()) for b in brands}
    place_lower = {p.lower().replace("the ", "") for p in places}
    movie_titles = {"resident evil", "the resident evil"}
    for noun in proper_nouns:
        noun_lower = noun.lower()
        noun_compact = re.sub(r"\s+", "", noun_lower)
        if noun_lower in brand_lower or noun_compact in brand_compact:
            continue
        if noun_lower in place_lower or any(p and p in noun_lower for p in place_lower):
            continue
        if noun_lower in movie_titles:
            continue
        if len(noun.split()) >= 2:
            people.append(noun)
    for group in ("nurses", "mothers", "kids", "children", "families", "workers", "government", "people"):
        if re.search(rf"\b{group}\b", lower):
            people.append(group)
    # Prefer specific names over generic titles/groups.
    people.sort(key=lambda item: (0 if len(item.split()) >= 2 else 1, len(item)))
    return _dedupe(people)


def _extract_quote(text: str) -> str | None:
    match = re.search(
        r"\b(?:said|says|saying|told|wrote|claimed)\b[:\s]+(.{8,120}?)(?:[.!?]|$)",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    quote = match.group(1).strip(" ,;:")
    quote = re.sub(r"^that\s+", "", quote, flags=re.IGNORECASE)
    # Cut trailing continuations that belong to the next clause, not the quote.
    quote = re.split(r"\s+(?:it also|and then|but then|so then)\s+", quote, flags=re.IGNORECASE)[0]
    if len(quote) < 8:
        return None
    return _short(quote, 80)


def _has_word(lower: str, words: tuple[str, ...] | set[str] | list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(word)}\b", lower) for word in words)


def _verdict_order(brands: list[str], lower: str) -> tuple[str, str]:
    """Return (winner/worse, loser/other) for a closing verdict."""
    if len(brands) < 2:
        return (brands[0], brands[0]) if brands else ("", "")
    if "worse than" in lower:
        index = lower.index("worse than")
        before = [b for b in brands if lower.find(b.lower()) != -1 and lower.find(b.lower()) < index]
        after = [b for b in brands if lower.find(b.lower()) != -1 and lower.find(b.lower()) > index]
        if before and after:
            return before[0], after[0]
    match = re.search(r"([a-zà-ÿ' ]+?)\s+is\s+(?:doing\s+)?(?:much\s+)?worse", lower)
    if match:
        clause = match.group(1)
        for brand in brands:
            if brand.lower() in clause:
                others = [b for b in brands if b != brand]
                if others:
                    return brand, others[0]
    return brands[0], brands[1]


def _is_filler(f: "Features") -> bool:
    content = [word for word in f.content if word not in FILLER_WORDS]
    return len(content) <= 1 and not (f.brands or f.places or f.objects or f.numbers or f.years)


def _is_continuation(f: "Features", text: str) -> bool:
    if f.brands or f.places or f.objects or f.numbers or f.years or f.people:
        return False
    lower = text.lower().strip()
    return lower.startswith(CONTINUATION_STARTS)


def _content_words(text: str, limit: int = 6) -> list[str]:
    tokens = re.findall(r"[A-Za-zÀ-ÿ0-9'’\-]+", text.lower())
    out: list[str] = []
    for token in tokens:
        token = token.strip("'-")
        if len(token) < 3 or token in STOPWORDS:
            continue
        if token not in out:
            out.append(token)
    return out[:limit]


def _topic(features: Features, text: str) -> str:
    if features.brands:
        return " / ".join(features.brands[:2])
    if features.places:
        place = features.places[0]
        if features.objects:
            return f"{place} — {OBJECT_LABELS[features.objects[0]]}"
        return place
    if features.objects:
        label = OBJECT_LABELS[features.objects[0]]
        extra = [w for w in features.content[:4] if w not in label.lower()]
        return f"{label} — {' '.join(extra)}" if extra else label
    if features.content:
        return " ".join(features.content[:5])
    return _short(text, 60)


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

class HeuristicPlanner:
    """Turn transcript beats into shotlist-style asset requests."""

    def __init__(self, full_text: str = ""):
        self.full_text = full_text.lower()
        self._context_brands: set[str] = set()
        if any(word in self.full_text for word in ("resident evil", "raccoon city", "zombie", "umbrella corporation")):
            self._context_brands.add("umbrella")
            self._context_brands.add("umbrella corporation")

    # -- feature extraction -------------------------------------------------

    def features(self, text: str, index: int, total: int) -> Features:
        lower = text.lower()
        brands = _extract_brands(text, self._context_brands)
        places = _extract_places(text, brands)
        proper_nouns = _extract_proper_nouns(text)
        objects = _extract_objects(text)
        people = _extract_people(text, proper_nouns, brands, places)
        quote = _extract_quote(text)
        content = _content_words(text, 8)
        base = Features(
            lower=lower,
            numbers=_extract_numbers(text),
            years=_extract_years(text),
            brands=brands,
            people=people,
            places=places,
            objects=objects,
            proper_nouns=proper_nouns,
            quote=quote,
            comparison=bool(re.search(r"\b(vs|versus|worse|better|than|compare|comparison|confronto|peggio|meglio)\b", lower)),
            question="?" in text or lower.startswith(("who", "what", "why", "how", "when", "where", "which")),
            movie=_has_word(lower, ("movie", "film", "scene", "fiction", "watched", "resident evil")),
            research=_has_word(lower, ("looked", "research", "document", "documents", "report", "article", "scandal", "headline", "news", "archive")),
            human=_has_word(lower, ("baby", "babies", "mother", "children", "kids", "people", "families", "died", "famine", "starving", "hospital", "cemetery")),
            topic="",
            content=content,
        )
        base.topic = _topic(base, text)
        return base

    # -- public API ---------------------------------------------------------

    def plan_segment(
        self,
        segment: Segment,
        index: int,
        total: int,
        previous: Segment | None = None,
        next_segment: Segment | None = None,
        previous_description: str = "",
    ) -> list[Asset]:
        text = segment.text.strip()
        features = self.features(text, index, total)
        previous_topic = ""
        if previous is not None:
            previous_topic = self.features(previous.text, max(index - 1, 0), total).topic

        if next_segment is not None:
            next_features = self.features(next_segment.text, min(index + 1, total - 1), total)
            if not features.places and next_features.places:
                features.places = next_features.places
            if not features.objects and next_features.objects:
                features.objects = next_features.objects
            if (not features.people or features.people == ["CEO"]) and next_features.people:
                features.people = next_features.people
            if (
                features.quote
                and features.quote.endswith("human")
                and next_segment.text.lower().startswith("right")
            ):
                features.quote = features.quote + " right"
            features.topic = _topic(features, text)

        segment.topic = features.topic
        segment.section = self._section(index, total, text)
        segment.mood = self._mood(features, index, total)
        transition = self._transition(index, total)
        base = self._base_plan(
            features,
            segment,
            index,
            total,
            previous_topic=previous_topic,
            previous_description=previous_description,
        )
        base.transition = transition
        segment.intent = base.intent
        segment.visual_cues = [base.description]

        assets = [self._to_asset(base, segment, index, "base")]
        for overlay_index, overlay in enumerate(self._overlays(features, segment, base), start=1):
            assets.append(self._to_asset(overlay, segment, index, f"o{overlay_index}"))
        sfx = self._sfx(segment, transition, index)
        if sfx:
            assets.append(self._to_asset(sfx, segment, index, "sfx"))
        return assets

    def music_asset(self, total_duration: float) -> Asset:
        plan = Plan(
            kind="music",
            intent="Global music bed: tense corporate-thriller, low drone with a subtle pulse",
            description="?Background music bed: tense corporate-thriller, low drone, subtle pulse",
            why=(
                "A low, tense bed keeps the investigation feeling urgent without competing with the voiceover. "
                "It runs under the whole video, ducked when the speaker talks."
            ),
            keywords=["tense", "corporate", "thriller", "documentary", "drone"],
            sources=["pixabay", "epidemic sound", "artlist"],
            animation="static",
            transition="cut",
            notes="Royalty-free. Loop for the full duration. Duck under voice at -18 to -24 dB.",
            priority="medium",
            layer="base",
            start=0.0,
            duration=total_duration,
        )
        asset = self._to_asset(plan, None, 0, "music")
        asset.id = "global_music"
        asset.role = AssetRole.BACKGROUND
        return asset

    # -- plan construction --------------------------------------------------

    def _to_asset(self, plan: Plan, segment: Segment | None, index: int, suffix: str) -> Asset:
        start = plan.start
        if start is None:
            start = segment.start if segment else 0.0
        duration = plan.duration
        if duration is None:
            duration = (segment.end - segment.start) if segment else 0.0
        kind = plan.kind if plan.kind in {t.value for t in AssetType} else "clip"
        role = AssetRole.OVERLAY if plan.layer == "overlay" else AssetRole.BROLL
        if kind == "sfx":
            role = AssetRole.TRANSITION
        if kind == "music":
            role = AssetRole.BACKGROUND
        return Asset(
            id=f"s{index + 1:02d}_{suffix}" if suffix != "music" else "global_music",
            type=AssetType(kind),
            role=role,
            description=plan.description,
            rationale=plan.why,
            intent=plan.intent,
            layer=plan.layer,
            start=round(start, 2),
            keywords=plan.keywords,
            duration_est=round(max(duration, 0.1), 2),
            priority=Priority(plan.priority),
            status=AssetStatus.NEED,
            suggested_sources=plan.sources,
            animation=plan.animation,
            transition_in=plan.transition,
            text_overlay=plan.text,
            notes=plan.notes,
        )

    def _mk(
        self,
        kind: str,
        intent: str,
        description: str,
        why: str,
        keywords: list[str],
        sources: list[str] | None = None,
        animation: str = "static",
        text: str | None = None,
        notes: str = "",
        priority: str = "high",
        layer: str = "base",
    ) -> Plan:
        if not description.startswith("?") and "/" not in description and "." not in description.rsplit(" ", 1)[-1]:
            description = "?" + description
        if not sources:
            sources = {
                "clip": ["pexels", "pixabay", "archive.org", "self-record"],
                "image": ["unsplash", "wikimedia", "archive.org"],
                "logo": ["brand press kit", "wikipedia", "official site"],
                "screenshot": ["screen-record", "news archive", "archive.org"],
                "text": ["self-create", "canva", "resolve"],
                "ui": ["self-create", "canva", "resolve"],
                "sfx": ["freesound", "pixabay"],
                "music": ["pixabay", "epidemic sound", "artlist"],
            }.get(kind, ["pexels", "pixabay"])
        if not notes:
            notes = {
                "clip": "Placeholder: replace with a real clip or record it yourself.",
                "image": "Placeholder: replace with a real image or generate one.",
                "logo": "Use the official press kit or a transparent PNG.",
                "screenshot": "Capture at high resolution; crop to 1080x1920 in the edit.",
                "text": "Create in Resolve/Canva; keep it readable at 1080x1920.",
                "ui": "Create in Resolve/Canva; keep it readable at 1080x1920.",
                "sfx": "Royalty-free only; keep it short and duck it under the voice.",
                "music": "Royalty-free only; loop for the full duration and duck under voice.",
            }.get(kind, "")
        keywords = _dedupe(keywords)
        if not keywords:
            keywords = [kind]
        return Plan(
            kind=kind,
            intent=intent,
            description=description,
            why=why,
            keywords=keywords,
            sources=sources,
            animation=animation,
            text=text,
            notes=notes,
            priority=priority,
            layer=layer,
        )

    # -- base shot rules ----------------------------------------------------

    def _base_plan(
        self,
        f: Features,
        segment: Segment,
        index: int,
        total: int,
        previous_topic: str = "",
        previous_description: str = "",
    ) -> Plan:
        text = segment.text.strip()
        short = _short(text, 95)
        topic = f.topic or "the idea"
        if previous_topic and not (f.brands or f.places or f.objects or f.numbers):
            topic = previous_topic
        is_hook = index <= 1
        is_conclusion = index >= total - 3 or any(
            phrase in f.lower for phrase in ("so yeah", "in conclusion", "final verdict", "at the end")
        )

        # 1. Closing verdict with both subjects.
        if is_conclusion and len(f.brands) >= 2:
            a, b = _verdict_order(f.brands, f.lower)
            return self._mk(
                "ui",
                f"Verdict graphic: {a} > {b}, dark red, final judgment",
                f"?Verdict graphic: '{a.upper()} > {b.upper()}', dark red, final judgment",
                f"The closing line \"{short}\" delivers the verdict; the graphic makes the comparison feel final.",
                [a, b, "verdict", "versus", "final"],
                ["self-create", "canva", "resolve"],
                animation="pull-out-slow",
                notes="Full-frame graphic. Keep it on screen for the whole closing line.",
            )

        # 2. Late comparison: both consequences side by side, before the verdict.
        if f.comparison and len(f.brands) >= 2 and index >= total - 6:
            a, b = f.brands[0], f.brands[1]
            return self._mk(
                "image",
                f"Split-screen comparison: {a} damage vs {b} victims",
                f"?Split-screen: {a} destruction / {b} victims collage",
                f"The line \"{short}\" starts the final comparison; put both consequences side by side before the verdict.",
                [a, b, "comparison", "victims", "collage"],
                ["archive.org", "news archive", "self-create"],
                animation="pan-lr",
            )

        # 3. Direct comparison / hook.
        if f.comparison and len(f.brands) >= 2:
            a, b = f.brands[0], f.brands[1]
            return self._mk(
                "ui",
                f"Split-screen versus graphic: {a} on the left, {b} on the right",
                f"?Split-screen versus graphic: {a} logo on the left, {b} logo on the right, 'VS' in the center",
                f"The line \"{short}\" is a direct comparison: both subjects must be on screen at the same time so the viewer can weigh them.",
                [a, b, "versus", "split screen", "comparison"],
                ["brand press kit", "wikipedia", "self-create"],
                animation="push-in-fast",
            )
        if is_hook and f.question:
            return self._mk(
                "ui",
                f"Hook visual for the question: {topic}",
                f"?Hook visual: {topic} — bold question card over a dark background",
                f"The opening line \"{short}\" poses the question of the video; the visual must make the promise readable in the first seconds.",
                [topic, "hook", "question", "title card"],
                ["self-create", "canva", "resolve"],
                animation="push-in-fast",
            )

        # 4. Filler / continuation / comparison without a named subject.
        if _is_filler(f):
            if index == 0:
                return self._mk(
                    "ui",
                    "Hook teaser: quick flashes of the two subjects, bold title card",
                    "?Hook teaser: quick flashes of both subjects, bold title card",
                    f"The opening line \"{short}\" is a warm-up; use it to tease the comparison before the question lands.",
                    ["hook", "teaser", "title card", "flash"],
                    ["self-create", "canva", "resolve"],
                    animation="push-in-fast",
                )
            return self._mk(
                "clip",
                "Archive montage: slow push through headlines and documents",
                "?B-roll: archive montage — slow push through newspaper headlines",
                f"The line \"{short}\" is a breathing beat; use a montage to bridge to the next claim.",
                ["archive", "newspaper", "montage", "headlines"],
                ["archive.org", "news archive", "self-create"],
                animation="push-in-slow",
            )
        if f.comparison and not f.brands and previous_topic:
            return self._mk(
                "image",
                f"Collage: {previous_topic} — scandals, victims, documents",
                f"?Collage: {previous_topic} — scandals, victims, documents",
                f"The line \"{short}\" pushes the comparison further; a collage expands the scale beyond one example.",
                [previous_topic, "collage", "scandals", "victims"],
                ["archive.org", "news archive", "self-create"],
                animation="pan-lr",
            )
        if _is_continuation(f, text) and previous_topic:
            return self._mk(
                "clip",
                f"Reaction shot: {previous_topic}",
                f"?Reaction shot: {previous_topic} — aftermath or reaction",
                f"The line \"{short}\" reacts to the previous beat; keep the same visual world and show the reaction.",
                [previous_topic, "reaction", "aftermath", "b-roll"],
                ["pexels", "pixabay", "archive.org"],
                animation="static",
            )

        # 5. Movie / fictional reference.
        if f.movie:
            title = "Resident Evil" if "resident evil" in f.lower else "the film"
            if _has_word(f.lower, ("zombie", "zombies", "raccoon")):
                scene = "Raccoon City overrun by zombies"
            elif _has_word(f.lower, ("lab", "laboratory", "virus", "experiment")):
                scene = "Umbrella secret laboratory and virus experiments"
            elif _has_word(f.lower, ("bomb", "bombs", "bombing")):
                scene = "military bombing and explosions"
            elif title == "Resident Evil":
                scene = "Raccoon City / Umbrella Corporation"
            else:
                scene = topic
            return self._mk(
                "clip",
                f"Clip from {title}: {scene}",
                f"?Clip from {title}: {scene}",
                f"The speaker references {title} here; showing the exact scene turns the reference into an image.",
                [title, scene, "movie clip"],
                ["archive.org", "youtube (fair use)", "self-record"],
                animation="static",
            )

        # 4. Court / legal outcome.
        if "court" in f.objects:
            if any(phrase in f.lower for phrase in ("no conviction", "no compensation", "nothing happened")):
                return self._mk(
                    "text",
                    "Text card: NO CONVICTION / NO COMPENSATION",
                    "?Text card: 'NO CONVICTION / NO COMPENSATION'",
                    f"The line \"{short}\" is the legal outcome; the words must be read, not just heard.",
                    ["no conviction", "no compensation", "verdict", "text card"],
                    ["self-create", "canva", "resolve"],
                    animation="static",
                    text="NO CONVICTION / NO COMPENSATION",
                )
            year = f.years[0] if f.years else ""
            headline = f"US Supreme Court building{' + ' + year + ' headline' if year else ''}"
            return self._mk(
                "screenshot",
                f"Court visual: {headline}",
                f"?Screenshot: {headline}",
                f"The line \"{short}\" is about the legal case; showing the court and the date makes the outcome concrete.",
                ["supreme court", "court case", year or "verdict", "headline"],
                ["news archive", "screen-record", "archive.org"],
                animation="pan-lr",
            )

        # 5. Year / archive fact.
        if f.years:
            year = f.years[0]
            subject = topic
            if f.places:
                subject = f"{f.places[0]} — {topic}" if f.places[0].lower() not in topic.lower() else topic
            if previous_description and year in previous_description:
                if f.brands:
                    brand = f.brands[0]
                    return self._mk(
                        "screenshot",
                        f"Retro {year} archive: {brand} corporate exterior / pharmacy sign",
                        f"?Retro {year} archive: {brand} corporate exterior / pharmacy sign",
                        f"The line \"{short}\" repeats the {year} anchor; change the angle instead of repeating the same archive photo.",
                        [year, brand, "retro archive", "pharmacy"],
                        ["archive.org", "news archive", "wikimedia"],
                        animation="pan-rl",
                    )
                return self._mk(
                    "screenshot",
                    f"Archive montage: {year} newspaper front pages about {subject}",
                    f"?Archive montage: {year} newspaper front pages about {subject}",
                    f"The line \"{short}\" keeps the {year} anchor; a montage adds new evidence without repeating the previous image.",
                    [year, subject, "archive montage", "newspapers"],
                    ["archive.org", "news archive", "wikimedia"],
                    animation="pan-rl",
                )
            return self._mk(
                "screenshot",
                f"Archival photo or newspaper front page from {year} about {subject}",
                f"?Archival photo/newspaper from {year}: {subject}",
                f"The line \"{short}\" anchors the claim to {year}; a dated document makes the fact verifiable.",
                [year, subject, "archive", "newspaper"],
                ["archive.org", "news archive", "wikimedia"],
                animation="pan-lr",
            )

        # 6. Brand / product / packaging.
        product_context = "products" in f.objects or "logo" in f.lower
        if f.brands and (not f.objects or product_context or len(f.brands) >= 2):
            if "package" in f.lower or "label" in f.lower:
                return self._mk(
                    "screenshot",
                    "Packaging close-up where the parent brand is hidden or absent",
                    "?Packaging close-up: product label with no parent brand visible",
                    f"The line \"{short}\" is about invisibility; show a package where the parent brand is hidden.",
                    ["packaging", "label", "supermarket", "brand"],
                    ["self-record", "supermarket", "archive.org"],
                    animation="pan-rl",
                )
            if len(f.brands) >= 2:
                brand_list = ", ".join(f.brands[:5])
                return self._mk(
                    "logo",
                    f"Brand logo grid: {brand_list}",
                    f"?Logo grid: {brand_list}",
                    f"The line \"{short}\" lists several brands; a logo grid makes the scale visible at a glance.",
                    f.brands[:5] + ["logo grid", "brands"],
                    ["brand press kit", "wikipedia", "official site"],
                    animation="push-in-fast",
                )
            brand = f.brands[0]
            return self._mk(
                "logo",
                f"{brand} logo or product shot",
                f"?{brand} logo or product shot, clean corporate background",
                f"The speaker names {brand} at this exact moment; showing the logo fixes the reference.",
                [brand, "logo", "product", "corporate"],
                ["brand press kit", "wikipedia", "official site"],
                animation="push-in-fast",
            )

        # 7. Quote card (the portrait/person rule comes after the topic rules).
        if f.quote:
            return self._mk(
                "text",
                f"Quote card: \"{f.quote}\"",
                f"?Quote card: \"{f.quote}\"",
                f"The line \"{short}\" contains a direct quote; the words must be read, not just heard.",
                [f.quote, "quote card", "text overlay"],
                ["self-create", "canva", "resolve"],
                animation="static",
                text=f.quote,
                notes="Quote card: keep the text exact, do not paraphrase.",
            )

        # 8. Water.
        if "water" in f.objects:
            if "then there's water" in f.lower or f.lower.strip() in ("water", "then water"):
                return self._mk(
                    "clip",
                    "Water pouring, bottle filling, blue light",
                    "?B-roll: water pouring / bottle filling, blue light",
                    f"The line \"{short}\" opens the water chapter; start with the element itself.",
                    ["water pouring", "bottle filling", "blue light", "b-roll"],
                    ["pexels", "pixabay", "archive.org"],
                    animation="static",
                )
            if f.numbers and ("michigan" in f.lower or "pump" in f.lower):
                number = f.numbers[0]
                if previous_description and number in previous_description:
                    return self._mk(
                        "screenshot",
                        f"Water permit or bill close-up: {number} per year",
                        f"?Screenshot: water permit/bill close-up, '{number} per year'",
                        f"The line \"{short}\" repeats the price; show the bill itself so the amount feels absurd.",
                        [number, "water permit", "bill", "Michigan"],
                        ["self-create", "news archive", "canva"],
                        animation="pan-rl",
                    )
                return self._mk(
                    "screenshot",
                    f"Water permit or bill close-up: {number} per year",
                    f"?Screenshot: water permit/bill close-up, '{number} per year'",
                    f"The line \"{short}\" puts a price on the water; show the bill so the number is concrete.",
                    [number, "water permit", "bill", "Michigan"],
                    ["self-create", "news archive", "canva"],
                    animation="pan-lr",
                )
            if "flint" in f.lower or "tap" in f.lower:
                return self._mk(
                    "clip",
                    "Flint tap water: brown/contaminated water in a glass",
                    "?B-roll: Flint tap water, brown water in a glass",
                    f"The line \"{short}\" is about contaminated tap water; show the water people actually drank.",
                    ["Flint", "tap water", "contamination", "b-roll"],
                    ["archive.org", "news archive", "pexels"],
                    animation="static",
                )
            if "lead" in f.lower or "lid" in f.lower or "pipe" in f.lower:
                return self._mk(
                    "clip",
                    "Lead pipe close-up, corrosion",
                    "?B-roll: lead pipe close-up, corrosion",
                    f"The line \"{short}\" points to the cause; show the pipe, not just the water.",
                    ["lead pipe", "corrosion", "water", "b-roll"],
                    ["pexels", "pixabay", "archive.org"],
                    animation="push-in-slow",
                )
            if "baby" in f.objects or "bottle" in f.lower:
                return self._mk(
                    "clip",
                    "Baby bottle prepared with contaminated water, close-up",
                    "?B-roll: baby bottle with contaminated water, close-up",
                    f"The line \"{short}\" links water to the baby; show the contamination entering the bottle.",
                    ["baby bottle", "contaminated water", "close-up"],
                    ["pexels", "pixabay", "archive.org"],
                    animation="push-in-slow",
                )
            if "michigan" in f.lower or "pump" in f.lower:
                return self._mk(
                    "clip",
                    "Michigan lake and water pumping station",
                    "?B-roll: Michigan lake / water pumping station",
                    f"The line \"{short}\" moves to Michigan; show the place and the extraction.",
                    ["Michigan", "water pumping", "lake", "b-roll"],
                    ["pexels", "pixabay", "archive.org"],
                    animation="static",
                )
            return self._mk(
                "clip",
                "Water source: river, well, tap, or bottle close-up",
                "?B-roll: water source — river, well, tap, or bottle close-up",
                f"The line \"{short}\" is about water; show the element itself so the stakes are physical.",
                ["water", "river", "well", "tap", "b-roll"],
                ["pexels", "pixabay", "archive.org"],
                animation="push-in-slow",
            )

        # 9. Cocoa / child labor.
        if "cocoa" in f.objects:
            if any(word in f.lower for word in ("kids", "children", "mali", "forced", "work", "brooding")):
                return self._mk(
                    "clip",
                    "Child labor in cocoa harvest: hands, sacks, plantation",
                    "?B-roll: child labor in cocoa harvest, hands and sacks",
                    f"The line \"{short}\" names the children behind the product; show the labor, not a chocolate bar.",
                    ["child labor", "cocoa", "Ivory Coast", "Mali", "harvest"],
                    ["archive.org", "news archive", "pexels"],
                    animation="static",
                )
            return self._mk(
                "clip",
                "Cocoa plantation: pods, beans, workers harvesting",
                "?B-roll: cocoa plantation, pods and workers harvesting",
                f"The line \"{short}\" starts the cocoa chapter; show the raw material and the labor behind it.",
                ["cocoa", "plantation", "beans", "harvest"],
                ["pexels", "pixabay", "archive.org"],
                animation="static",
            )

        # 10. Baby formula / mothers.
        if "baby" in f.objects:
            if _has_word(f.lower, ("died", "die", "death", "dead")):
                return self._mk(
                    "image",
                    "Hospital crib or empty newborn bed, somber light",
                    "?Image: hospital crib or empty newborn bed, somber light",
                    f"The line \"{short}\" describes the death of babies; the image must be restrained and respectful.",
                    ["hospital crib", "newborn", "somber", "infant mortality"],
                    ["archive.org", "news archive", "wikimedia"],
                    animation="push-in-slow",
                )
            if "breast" in f.lower or "milk" in f.lower:
                return self._mk(
                    "clip",
                    "Mother breastfeeding, then looking at the formula tin",
                    "?B-roll: mother breastfeeding / choosing formula",
                    f"The line \"{short}\" is about the switch from breast milk; show the choice on screen.",
                    ["mother", "baby", "breastfeeding", "formula"],
                    ["pexels", "pixabay", "archive.org"],
                    animation="push-in-slow",
                )
            return self._mk(
                "clip",
                "Mother with baby and formula tin, developing-country setting",
                "?B-roll: mother/baby with formula tin",
                f"The line \"{short}\" is about baby formula; show the mother and the product together.",
                ["mother", "baby", "formula", "b-roll"],
                ["pexels", "pixabay", "archive.org"],
                animation="push-in-slow",
            )

        # 11. Bombing / destruction (before the generic person rule).
        if "bomb" in f.lower:
            return self._mk(
                "clip",
                "Military bombing, explosions and smoke",
                "?B-roll: military bombing, explosions and smoke",
                f"The line \"{short}\" describes the government response; show the destruction without glamorizing it.",
                ["bombing", "explosions", "military", "smoke"],
                ["archive.org", "pexels", "pixabay"],
                animation="static",
            )

        # 12. Specific story beats that beat the generic person rule.
        if "nurse" in f.lower or "sample" in f.lower:
            return self._mk(
                "clip",
                "Fake nurse handing out free formula samples to mothers",
                "?B-roll: fake nurse giving formula samples to mothers",
                f"The line \"{short}\" describes the sampling mechanism; show the handover, not a generic hospital.",
                ["fake nurse", "formula samples", "mothers", "b-roll"],
                ["archive.org", "news archive", "pexels"],
                animation="static",
            )
        if "government" in f.people and ("asked" in f.lower or "demand" in f.lower):
            return self._mk(
                "screenshot",
                "Government building and Nestlé demand letter",
                "?Screenshot: government building / demand letter from Nestlé",
                f"The line \"{short}\" is the request to the government; show the institution and the document.",
                ["government building", "demand letter", "Nestlé", "document"],
                ["news archive", "archive.org", "self-create"],
                animation="pan-lr",
            )
        if "pharmaceutical" in f.lower:
            return self._mk(
                "clip",
                "Pharmaceutical company exterior: corporate campus and pharmacy sign",
                "?B-roll: pharmaceutical company exterior / corporate campus",
                f"The line \"{short}\" introduces the pharmaceutical company; establish the corporate facade before the experiments.",
                ["pharmaceutical company", "corporate campus", "pharmacy", "exterior"],
                ["pexels", "pixabay", "archive.org"],
                animation="push-in-slow",
            )
        if _has_word(f.lower, ("forced", "work")) and _has_word(f.lower, ("pay", "without")):
            return self._mk(
                "clip",
                "Child labor in cocoa harvest: hands, sacks, plantation",
                "?B-roll: child labor in cocoa harvest, hands and sacks",
                f"The line \"{short}\" is about forced, unpaid work; show the labor behind the product.",
                ["child labor", "forced work", "cocoa", "Mali", "harvest"],
                ["archive.org", "news archive", "pexels"],
                animation="static",
            )
        if "nationalized" in f.lower:
            return self._mk(
                "screenshot",
                "Nationalization decree or corporate archive document",
                "?Screenshot: nationalization decree / corporate archive document",
                f"The line \"{short}\" mentions nationalization; a document makes the legal detail concrete.",
                ["nationalization", "decree", "document", "archive"],
                ["news archive", "archive.org", "wikimedia"],
                animation="pan-lr",
            )

        # 13. Person / group. Let lab/zombie beats keep their own visual.
        if f.people and "lab" not in f.objects:
            person = f.people[0]
            if person.lower() in {"nurses", "mothers", "kids", "children", "families", "workers", "government", "people"}:
                return self._mk(
                    "clip",
                    f"B-roll of {person}: {topic}",
                    f"?B-roll: {person} — {topic}",
                    f"The line \"{short}\" focuses on {person}; show the people affected instead of a generic corporate image.",
                    [person, topic, "b-roll"],
                    ["pexels", "pixabay", "archive.org"],
                    animation="static",
                )
            return self._mk(
                "image",
                f"Portrait or archival photo of {person}",
                f"?Portrait/archival photo of {person}",
                f"The speaker names {person}; a face makes the claim personal and verifiable.",
                [person, "portrait", "interview"],
                ["wikimedia", "news archive", "archive.org"],
                animation="push-in-slow",
            )

        # 12. Lab / virus / zombies.
        if "lab" in f.objects:
            if "rats" in f.lower:
                return self._mk(
                    "clip",
                    "Rats in a laboratory or sewer, virus spreading",
                    "?B-roll: rats in lab/sewer, virus spreading",
                    f"The line \"{short}\" says the sample reaches the rats; the contamination starts small.",
                    ["rats", "lab", "sewer", "virus"],
                    ["pexels", "pixabay", "archive.org"],
                    animation="static",
                )
            if "zombie" in f.lower or "raccoon" in f.lower:
                return self._mk(
                    "clip",
                    "Raccoon City overrun by zombies, streets in chaos",
                    "?B-roll: Raccoon City overrun by zombies, streets in chaos",
                    f"The line \"{short}\" shows the consequence; a city full of zombies makes the scale visible.",
                    ["Raccoon City", "zombies", "chaos", "Resident Evil"],
                    ["archive.org", "youtube (fair use)", "self-record"],
                    animation="static",
                )
            if "bomb" in f.lower:
                return self._mk(
                    "clip",
                    "Military bombing, explosions and smoke",
                    "?B-roll: military bombing, explosions and smoke",
                    f"The line \"{short}\" describes the government response; show the destruction without glamorizing it.",
                    ["bombing", "explosions", "military", "smoke"],
                    ["archive.org", "pexels", "pixabay"],
                    animation="static",
                )
            if "experiment" in f.lower or "laboratory" in f.lower or "lab" in f.lower:
                return self._mk(
                    "clip",
                    "Secret laboratory: scientists experimenting with a virus",
                    "?B-roll: secret lab, scientists, virus samples, dim lights",
                    f"The line \"{short}\" describes the hidden experiments; reveal the lab behind the pharmaceutical company.",
                    ["secret lab", "scientists", "virus", "experiment"],
                    ["pexels", "pixabay", "archive.org"],
                    animation="push-in-slow",
                )
            return self._mk(
                "ui",
                "T-virus vial or compound close-up, green liquid",
                "?Close-up: T-virus vial, green liquid",
                f"The line \"{short}\" names the virus; show the object clearly so the threat has a face.",
                ["T-virus", "vial", "green liquid", "close-up"],
                ["self-create", "canva", "pexels"],
                animation="push-in-slow",
            )

        # 13. Famine / human consequence.
        if "famine" in f.objects:
            return self._mk(
                "image",
                "Ethiopia famine: dry land, aid camp, hungry families",
                "?Archival photo: Ethiopia famine — dry land, aid camp, hungry families",
                f"The line \"{short}\" describes the famine; show the human scale without exploiting it.",
                ["Ethiopia", "famine", "aid camp", "hungry families"],
                ["archive.org", "news archive", "wikimedia"],
                animation="push-in-slow",
            )
        if "death" in f.objects or "baby" in f.objects and any(word in f.lower for word in ("die", "died", "death")):
            if "baby" in f.objects:
                return self._mk(
                    "image",
                    "Hospital crib or empty newborn bed, somber light",
                    "?Image: hospital crib or empty newborn bed, somber light",
                    f"The line \"{short}\" describes the death of babies; the image must be restrained and respectful.",
                    ["hospital crib", "newborn", "somber", "infant mortality"],
                    ["archive.org", "news archive", "wikimedia"],
                    animation="push-in-slow",
                )
            return self._mk(
                "image",
                "Cemetery or memorial, wide and quiet",
                "?Image: cemetery/memorial wide shot, quiet",
                f"The line \"{short}\" lands on death; a quiet wide shot lets the scale sink in.",
                ["cemetery", "memorial", "wide shot", "quiet"],
                ["unsplash", "wikimedia", "archive.org"],
                animation="pull-out-slow",
            )

        # 14. Money / numbers.
        if "money" in f.objects or f.numbers:
            number = f.numbers[0] if f.numbers else ""
            if number:
                if previous_description and number in previous_description:
                    return self._mk(
                        "screenshot",
                        f"Check / demand letter close-up: {number}",
                        f"?Close-up: check or demand letter for '{number}'",
                        f"The line \"{short}\" repeats the amount; change the shot to a close-up so the number lands again.",
                        [number, "check", "demand letter", "close-up"],
                        ["self-create", "news archive", "canva"],
                        animation="pan-rl",
                    )
                return self._mk(
                    "screenshot",
                    f"Document or graphic for {number}: demand letter, check, or bill close-up",
                    f"?Document/graphic: '{number}' — demand letter, check, or bill close-up",
                    f"The line \"{short}\" contains {number}; show it as a document so the amount feels real.",
                    [number, topic, "document", "money"],
                    ["self-create", "news archive", "canva"],
                    animation="pan-lr",
                )
            return self._mk(
                "clip",
                f"Money visual: {topic}",
                f"?B-roll: money — {topic}",
                f"The line \"{short}\" is about money; show the transaction or the amount in context.",
                ["money", topic, "b-roll"],
                ["pexels", "pixabay", "archive.org"],
                animation="static",
            )

        # 15. Research / documents / headlines.
        if f.research or "research" in f.objects:
            if "scandal" in f.lower or "headline" in f.lower or "news" in f.lower:
                return self._mk(
                    "screenshot",
                    "News headline screenshot: brand scandal, breaking news",
                    "?News headline screenshot: brand scandal, breaking news",
                    f"The line \"{short}\" describes a scandal breaking; start with the news, not the parent company.",
                    ["news headline", "scandal", topic, "screenshot"],
                    ["news archive", "screen-record", "archive.org"],
                    animation="pan-lr",
                )
            return self._mk(
                "screenshot",
                f"Browser search: {topic}, documents and headlines",
                f"?Browser/screenshot: search results for {topic}",
                f"The line \"{short}\" is part of the research; a screenshot makes the investigation tangible.",
                [topic, "search", "documents", "headlines"],
                ["screen-record", "news archive", "archive.org"],
                animation="pan-lr",
            )

        # 16. Place / context.
        if f.places:
            place = f.places[0]
            if "cocoa" in previous_topic.lower() or "cocoa" in f.lower:
                return self._mk(
                    "clip",
                    f"Child labor in cocoa harvest, {place}: hands, sacks, plantation",
                    f"?B-roll: child labor in cocoa harvest, {place} — hands and sacks",
                    f"The line \"{short}\" moves the cocoa story to {place}; keep the labor in frame.",
                    [place, "cocoa", "child labor", "harvest"],
                    ["archive.org", "news archive", "pexels"],
                    animation="static",
                )
            return self._mk(
                "clip",
                f"B-roll of {place}: {topic}",
                f"?B-roll of {place}: {topic}",
                f"The line \"{short}\" moves the story to {place}; establish the location before the next claim.",
                [place, topic, "b-roll", "location"],
                ["pexels", "pixabay", "archive.org"],
                animation="static",
            )

        # 17. Human consequence / people.
        if f.human or "people" in f.objects:
            return self._mk(
                "clip",
                f"Human consequence: {topic}",
                f"?B-roll: {topic} — people affected, respectful framing",
                f"The line \"{short}\" describes a human consequence; keep the image restrained and show the people, not a statistic.",
                [topic, "people", "human cost", "b-roll"],
                ["pexels", "pixabay", "archive.org"],
                animation="push-in-slow",
            )

        # 18. Default.
        if f.question:
            return self._mk(
                "image",
                f"Visual answer to the question: {topic}",
                f"?Image: {topic} — a clear visual answer to the question",
                f"The line \"{short}\" asks a question; the visual should answer it immediately.",
                [topic, "question", "visual answer"],
                ["unsplash", "wikimedia", "pexels"],
                animation="push-in-slow",
            )
        return self._mk(
            "clip",
            f"B-roll: {topic}",
            f"?B-roll: {topic}",
            f"The line \"{short}\" introduces this idea; a concrete visual keeps the viewer anchored while the voiceover explains it.",
            [topic, "b-roll"],
            ["pexels", "pixabay", "archive.org"],
            animation="static",
        )

    # -- overlays -----------------------------------------------------------

    def _overlays(self, f: Features, segment: Segment, base: Plan) -> list[Plan]:
        overlays: list[Plan] = []
        duration = segment.end - segment.start
        if duration < 1.2:
            return overlays
        overlay_duration = min(2.5, max(0.8, duration - 0.2))

        if base.kind not in ("text", "ui"):
            for year in f.years[:1]:
                overlays.append(
                    Plan(
                        kind="text",
                        intent=f"Text overlay: {year}",
                        description=f"?Text overlay: '{year}'",
                        why="The date is a key fact; put it on screen so it is not lost in speech.",
                        keywords=[year, "text overlay", "date"],
                        sources=["self-create", "canva", "resolve"],
                        animation="static",
                        text=year,
                        notes="Key date: keep it on screen for the whole beat.",
                        priority="high",
                        layer="overlay",
                        start=segment.start + 0.2,
                        duration=overlay_duration,
                    )
                )

        for number in f.numbers[:1]:
            if any(number.lower() in (o.text or "").lower() for o in overlays):
                continue
            if number.lower() in base.description.lower():
                continue
            overlays.append(
                Plan(
                    kind="ui",
                    intent=f"Stat card: {number}",
                    description=f"?Stat card: '{number}' over a dark background",
                    why="The number is the strongest evidence in this beat; put it on screen so the scale lands.",
                    keywords=[number, "stat card", "number graphic"],
                    sources=["self-create", "canva", "resolve"],
                    animation="static",
                    text=number,
                    notes="Key number: keep it readable; animate the count if possible.",
                    priority="high",
                    layer="overlay",
                    start=segment.start + 0.2,
                    duration=overlay_duration,
                )
            )

        if f.quote and base.kind != "screenshot":
            overlays.append(
                Plan(
                    kind="text",
                    intent=f"Quote card: \"{f.quote}\"",
                    description=f"?Quote card: \"{f.quote}\"",
                    why="The quote is the evidence; making it readable turns a claim into a document.",
                    keywords=[f.quote, "quote card", "text overlay"],
                    sources=["self-create", "canva", "resolve"],
                    animation="static",
                    text=f.quote,
                    notes="Quote card: keep the text exact, do not paraphrase.",
                    priority="high",
                    layer="overlay",
                    start=segment.start + 0.2,
                    duration=overlay_duration,
                )
            )

        return overlays[:2]

    # -- sfx / transitions --------------------------------------------------

    def _sfx(self, segment: Segment, transition: str, index: int) -> Plan | None:
        if index == 0:
            return Plan(
                kind="sfx",
                intent="Intro impact: deep bass hit / short whoosh",
                description="?SFX: deep bass hit / short whoosh for the opening",
                why="The first beat needs a clean audio accent to signal that the video has started.",
                keywords=["intro", "bass hit", "whoosh", "sfx"],
                sources=["freesound", "pixabay"],
                animation="static",
                transition="cut",
                notes="Royalty-free. Keep it under 0.8s.",
                priority="medium",
                layer="overlay",
                start=segment.start,
                duration=0.6,
            )
        if transition in ("glitch", "flash", "whip-pan", "dip-to-black"):
            return Plan(
                kind="sfx",
                intent=f"{transition.title()} transition SFX",
                description=f"?SFX: {transition} transition whoosh / glitch",
                why=f"Marks the section change into this beat; the {transition} transition needs an audio accent.",
                keywords=[transition, "whoosh", "glitch", "transition", "sfx"],
                sources=["freesound", "pixabay"],
                animation="static",
                transition=transition,
                notes="Royalty-free. Place at the cut, not in the middle of the line.",
                priority="medium",
                layer="overlay",
                start=segment.start,
                duration=0.6,
            )
        return None

    # -- metadata -----------------------------------------------------------

    def _section(self, index: int, total: int, text: str) -> str:
        if index <= 1:
            return "hook"
        if index >= total - 3:
            return "conclusion"
        if any(word in text.lower() for word in ("but", "however", "then there's", "next", "now")):
            return "turn"
        return "evidence"

    def _mood(self, f: Features, index: int, total: int) -> str:
        if index <= 1:
            return "energetic"
        if f.comparison:
            return "analytical"
        if index >= total - 3:
            return "serious"
        if "death" in f.objects or "famine" in f.objects:
            return "somber"
        if f.research:
            return "investigative"
        return "neutral"

    def _transition(self, index: int, total: int) -> str:
        if index == 0:
            return "cut"
        marks = {max(2, int(total * 0.22)), int(total * 0.46), int(total * 0.72), max(1, int(total * 0.9))}
        if index not in marks:
            return "cut"
        order = ["glitch", "dip-to-black", "flash", "whip-pan"]
        return order[sorted(marks).index(index) % len(order)]
