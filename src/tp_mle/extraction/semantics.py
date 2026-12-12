"""Deterministic entity aliases and conservative polysemy sense helpers."""

from __future__ import annotations

from collections.abc import Mapping
import re

DEFAULT_ENTITY_ALIASES: dict[str, str] = {
    "react": "react",
    "reactjs": "react",
    "react.js": "react",
    "angular": "angular",
    "angularjs": "angular",
    "vue": "vue",
    "vuejs": "vue",
    "vue.js": "vue",
    "svelte": "svelte",
    "nextjs": "next.js",
    "next.js": "next.js",
    "fastapi": "fastapi",
    "django": "django",
    "flask": "flask",
    "express": "express",
    "expressjs": "express",
    "express.js": "express",
    "spring boot": "spring boot",
    "springboot": "spring boot",
    "sqlite": "sqlite",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "pg": "postgresql",
    "mysql": "mysql",
    "mongo": "mongodb",
    "mongodb": "mongodb",
    "redis": "redis",
    "chromadb": "chromadb",
    "chroma": "chromadb",
    "python": "python",
    "py": "python",
    "kotlin": "kotlin",
    "java": "java",
    "typescript": "typescript",
    "ts": "typescript",
    "javascript": "javascript",
    "js": "javascript",
    "rust": "rust",
    "go": "go",
    "golang": "go",
    "c++": "c++",
    "cpp": "c++",
    "swift": "swift",
    "ruby": "ruby",
    "node": "node.js",
    "nodejs": "node.js",
    "node.js": "node.js",
}

_AMBIGUOUS_TECH_TERMS: tuple[str, ...] = ("rust", "go", "swift", "python", "java")

_GENERAL_TECH_CONTEXT_RE = re.compile(
    r"\b(?:language|programming|developer|engineer|code|coding|script|scripting|"
    r"compiler|parser|borrow|cargo|crate|goroutine|microservice|memory-safe|memory\s+safe|"
    r"jvm|android|ios|xcode|app|application|backend|frontend|service|api|framework|"
    r"prefer|prefers|preferred|favorite|favourite|library|sdk|package|syntax|repo|module|cli)\b",
    re.IGNORECASE,
)

_NON_TECH_CUES_BY_TERM: dict[str, re.Pattern[str]] = {
    "rust": re.compile(
        r"\b(?:garden|gate|iron|metal|steel|rain|rainwater|oxide|oxidation|"
        r"paint|bicycle|pipe|stain|corrosion|corroded|hinge|fence)\b",
        re.IGNORECASE,
    ),
    "go": re.compile(
        r"\b(?:went|going|home|walk|vacation|store|bed|trip|sleep|shopping|"
        r"grocery|groceries|movie|dinner|gym|school|work\s+early|board\s+game)\b"
        r"|\bgo\s+(?:to\s+(?:the\s+)?(?:store|bed|gym|park|school|market|sleep|work|home)|"
        r"for\s+a\s+walk|shopping|swimming|hiking|home|out)\b",
        re.IGNORECASE,
    ),
    "swift": re.compile(
        r"\b(?:taylor|bird|birds|wind|river|runner|running|delivery|response|action|fox|current)\b",
        re.IGNORECASE,
    ),
    "python": re.compile(
        r"\b(?:snake|snakes|reptile|reptiles|zoo|pet|pets|terrarium|bite|venom|constrictor|jungle|cage)\b",
        re.IGNORECASE,
    ),
    "java": re.compile(
        r"\b(?:coffee|espresso|roast|latte|beans|cup|cafe|mug|island|indonesia|brew|drink)\b",
        re.IGNORECASE,
    ),
}

_EXCLUSIVITY_CUE_RE = re.compile(
    r"\b(?:only|exclusively|solely|instead\s+of|rather\s+than|"
    r"switched\s+from|moved\s+from|replaced|primary\s+(?:language|stack|framework|database))\b",
    re.IGNORECASE,
)

_MID_SENTENCE_CAP_RE_CACHE: dict[str, re.Pattern[str]] = {
    term: re.compile(rf"(?<!^)\b{term.capitalize()}\b")
    for term in _AMBIGUOUS_TECH_TERMS
}

_TECH_SLOTS = frozenset(
    {
        "project.frontend_framework",
        "project.backend_framework",
        "project.database",
        "project.tech_stack",
        "user.preferred_language",
    }
)


def canonicalize_entity(
    raw_entity: str, aliases: Mapping[str, str] | None = None
) -> str:
    """Normalize a surface entity string through the deterministic alias table."""
    registry = DEFAULT_ENTITY_ALIASES if aliases is None else aliases
    cleaned = re.sub(r"\s+", " ", raw_entity.strip().lower())
    return registry.get(cleaned, cleaned)


def detect_polysemous_senses(
    text: str,
    *,
    slot_key: str | None = None,
) -> list[str]:
    """Conservatively classify ambiguous tech/everyday terms using contextual cues.

    Uncertain occurrences are left untagged rather than forced into non-tech senses,
    preferring false acceptance over suppressing valid engineering memories.
    """
    stripped = text.strip()
    if not stripped:
        return []

    has_tech_context = bool(_GENERAL_TECH_CONTEXT_RE.search(stripped)) or (
        slot_key in _TECH_SLOTS
    )
    tags: list[str] = []

    for term in _AMBIGUOUS_TECH_TERMS:
        term_re = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        if not term_re.search(stripped):
            continue

        non_tech_re = _NON_TECH_CUES_BY_TERM[term]
        has_non_tech_cue = bool(non_tech_re.search(stripped))
        mid_cap = bool(_MID_SENTENCE_CAP_RE_CACHE[term].search(stripped))

        # Check explicit non-tech cues when no software/engineering context is present.
        if has_non_tech_cue and not has_tech_context:
            tags.append(f"non_tech:{term}")
        elif has_tech_context or (mid_cap and not has_non_tech_cue):
            tags.append(f"tech:{term}")
        # Otherwise leave uncertain (never force non_tech without explicit non-tech cue).

    return tags


def extract_entity_mentions(
    text: str,
    *,
    slot_key: str | None = None,
    sense_tags: list[str] | None = None,
    aliases: Mapping[str, str] | None = None,
) -> list[str]:
    """Extract canonicalized technology/entity mentions, excluding non-tech senses."""
    registry = DEFAULT_ENTITY_ALIASES if aliases is None else aliases
    resolved_senses = (
        sense_tags
        if sense_tags is not None
        else detect_polysemous_senses(text, slot_key=slot_key)
    )
    blocked_non_tech = {
        tag.split(":", 1)[1]
        for tag in resolved_senses
        if tag.startswith("non_tech:")
    }

    # Sort longer aliases first so "spring boot" / "next.js" match before short substrings.
    ordered_keys = sorted(registry.keys(), key=len, reverse=True)
    found: list[str] = []
    seen: set[str] = set()
    lowered = text.lower()

    for key in ordered_keys:
        if key == "c++":
            matched = bool(re.search(r"(?<!\w)c\+\+(?!\w)", lowered))
        else:
            matched = bool(re.search(rf"(?<!\w){re.escape(key)}(?!\w)", lowered))
        if not matched:
            continue

        canonical = registry[key]
        if canonical in blocked_non_tech:
            continue
        # Suppress bare ambiguous "go" when it appears purely as an untagged English verb without tech context.
        if canonical == "go" and key == "go" and "tech:go" not in resolved_senses and slot_key not in _TECH_SLOTS:
            continue

        if canonical not in seen:
            seen.add(canonical)
            found.append(canonical)

    return found


def has_exclusivity_cue(text: str) -> bool:
    """Return True if the statement explicitly asserts single-value exclusivity/replacement."""
    return bool(_EXCLUSIVITY_CUE_RE.search(text))
