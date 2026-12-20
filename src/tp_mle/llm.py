"""Local LLM (Ollama) integration: fact extraction and answer generation.

Uses only the Python standard library to talk to an Ollama server
(https://ollama.com, default http://127.0.0.1:11434). If the server is not
reachable, fact extraction falls back to the rule-based extractor, so TP-MLE
keeps working offline without an LLM.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any

from tp_mle.context.schemas import BuiltContext
from tp_mle.contradiction.slot_policy import DEFAULT_SLOT_CARDINALITIES
from tp_mle.extraction.fact_extractor import (
    _DEFAULT_RULES,
    BaseFactExtractor,
    ExtractedFact,
    RuleBasedFactExtractor,
)
from tp_mle.extraction.semantics import detect_polysemous_senses, extract_entity_mentions
from tp_mle.models.schemas import MemoryPolarity

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"
GENERAL_SLOT, GENERAL_DOMAIN = "general.fact", "general"

# slot -> domain, taken from the rule-based extractor so both extractors agree.
SLOT_DOMAINS: dict[str, str] = {r.slot_key: r.domain for r in _DEFAULT_RULES}
SLOT_DOMAINS.setdefault("user.hobbies", "personal")
SLOT_DOMAINS.setdefault("user.skills", "profile")
# Slots decided by named entities (React, Postgres, an IP...), which work in any
# language: these override the LLM's guess, so the same technology always lands
# in the same slot and old/new facts about it get compared.
_ENTITY_SLOTS = frozenset({
    "network.active_ip", "project.frontend_framework", "project.backend_framework", "project.database",
})
_RULES = RuleBasedFactExtractor()
ALLOWED_SLOTS = sorted({*DEFAULT_SLOT_CARDINALITIES, *SLOT_DOMAINS} - {GENERAL_SLOT}) + [GENERAL_SLOT]

_EXTRACT_PROMPT = f"""You extract long-term memory facts from one user message.
The message may be in English, Hindi, Hinglish or another language.
Return ONLY JSON: {{"facts": [{{"fact": str, "slot_key": str, "polarity": "positive"|"negative", "entities": [str]}}]}}
Rules:
- One short, standalone, first-person sentence per fact, in the message's own language.
- Only facts the user states as true now (about themselves, their work, team, projects or systems).
- Skip questions, requests, commands, greetings, thanks, opinions about the assistant and hypotheticals.
- slot_key must be one of: {", ".join(ALLOWED_SLOTS)}. Use general.fact if none fits.
- polarity is "negative" only when the fact denies something ("we do not use React").
- entities: lowercase names of products, technologies, people, places or IPs the fact is about.
- If there are no facts, return {{"facts": []}}."""

_ANSWER_PROMPT = """You are an assistant with long-term memory managed by TP-MLE.
Use ONLY the memory context below; never invent facts about the user.
Memories under "Confirmed" can be used directly.
Memories under "Unverified" may be outdated: if your answer depends on one, first ask the user
one short question to confirm it instead of assuming it.
Reply in the same language as the user's question.

MEMORY CONTEXT:
{context}"""


class OllamaClient:
    """Minimal Ollama /api/chat client (JSON in, JSON out)."""

    def __init__(self, url: str = DEFAULT_OLLAMA_URL, model: str = DEFAULT_OLLAMA_MODEL, timeout: float = 120.0) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(self, system: str, user: str, *, json_mode: bool = False) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if json_mode:
            body["format"] = "json"
        req = urllib.request.Request(
            f"{self.url}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"content-type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())["message"]["content"]

    def is_available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=2) as resp:
                names = [m.get("name", "") for m in json.loads(resp.read()).get("models", [])]
            return any(n == self.model or n.startswith(self.model + ":") for n in names)
        except (urllib.error.URLError, OSError, ValueError):
            return False


class OllamaFactExtractor(BaseFactExtractor):
    """LLM fact extraction (any language) mapped onto TP-MLE slot keys.

    Falls back to the rule-based extractor if the LLM call fails or returns
    invalid JSON, so ingestion never breaks because of the LLM.
    """

    def __init__(self, client: OllamaClient | None = None, fallback: BaseFactExtractor | None = None) -> None:
        self.client = client if client is not None else OllamaClient()
        self.fallback = fallback if fallback is not None else RuleBasedFactExtractor()

    def extract(self, text: str) -> list[ExtractedFact]:
        if not text.strip():
            return []
        try:
            raw = json.loads(self.client.chat(_EXTRACT_PROMPT, text, json_mode=True))
            items = raw.get("facts", []) if isinstance(raw, dict) else []
            return [f for f in (self._to_fact(i) for i in items) if f is not None]
        except Exception as exc:  # network, timeout, bad JSON -> never lose the message
            logger.warning("Ollama extraction failed (%s); using rule-based extractor.", exc)
            return self.fallback.extract(text)

    @staticmethod
    def _to_fact(item: Any) -> ExtractedFact | None:
        if not isinstance(item, dict):
            return None
        fact = str(item.get("fact", "")).strip()
        if not fact:
            return None
        if fact[-1] not in ".!?।":
            fact += "."
        slot = str(item.get("slot_key", GENERAL_SLOT)).strip().lower()
        if slot not in ALLOWED_SLOTS:
            slot = GENERAL_SLOT
        rule_slot, _ = _RULES._match_underlying_rule(fact)
        if rule_slot in _ENTITY_SLOTS:
            slot = rule_slot
        domain = SLOT_DOMAINS.get(slot, GENERAL_DOMAIN)
        negative = str(item.get("polarity", "positive")).strip().lower() == "negative"
        llm_entities = [str(e).strip().lower() for e in item.get("entities", []) or [] if str(e).strip()]
        senses = detect_polysemous_senses(fact, slot_key=slot)
        entities = tuple(dict.fromkeys([*extract_entity_mentions(fact, slot_key=slot, sense_tags=senses), *llm_entities]))
        typed = slot != GENERAL_SLOT
        if negative:
            # Same convention as the rule-based extractor: negations live in
            # general.fact and keep the specific slot as canonical slot.
            return ExtractedFact(
                fact=fact, slot_key=GENERAL_SLOT, domain=GENERAL_DOMAIN,
                polarity=MemoryPolarity.NEGATIVE,
                canonical_slot_key=slot if typed else None,
                canonical_domain=domain if typed else None,
                entity_mentions=entities, sense_tags=tuple(senses),
            )
        return ExtractedFact(
            fact=fact, slot_key=slot, domain=domain,
            canonical_slot_key=slot if typed else None,
            canonical_domain=domain if typed else None,
            entity_mentions=entities, sense_tags=tuple(senses),
        )


def generate_answer(client: OllamaClient, question: str, context: BuiltContext) -> str:
    """Answer `question` with the LLM, grounded only in TP-MLE's built context."""
    ctx = context.context_text.strip() or "(no relevant memories)"
    return client.chat(_ANSWER_PROMPT.format(context=ctx), question).strip()


__all__ = [
    "ALLOWED_SLOTS",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_URL",
    "OllamaClient",
    "OllamaFactExtractor",
    "generate_answer",
]
