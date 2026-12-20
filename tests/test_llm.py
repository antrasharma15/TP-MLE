"""Ollama fact extractor: JSON mapping, negation convention, and fallback (fake LLM)."""

import json

from tp_mle.extraction.fact_extractor import FactExtractor
from tp_mle.llm import OllamaClient, OllamaFactExtractor
from tp_mle.models.schemas import MemoryPolarity


class FakeClient(OllamaClient):
    def __init__(self, reply: str | Exception) -> None:
        super().__init__()
        self.reply = reply

    def chat(self, system: str, user: str, *, json_mode: bool = False) -> str:
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_llm_facts_mapped_to_slots_in_any_language() -> None:
    reply = json.dumps({"facts": [
        {"fact": "हमारा ऐप Angular इस्तेमाल करता है", "slot_key": "project.frontend_framework", "polarity": "positive", "entities": ["Angular"]},
        {"fact": "We do not use React", "slot_key": "project.frontend_framework", "polarity": "negative", "entities": ["react"]},
        {"fact": "I love trekking", "slot_key": "made.up.slot", "entities": []},
        {"fact": "", "slot_key": "general.fact"},
    ]})
    facts = OllamaFactExtractor(FakeClient(reply)).extract("...")
    assert len(facts) == 3
    hi, neg, other = facts
    assert hi.slot_key == "project.frontend_framework" and hi.domain == "engineering"
    assert "angular" in hi.entity_mentions and hi.fact.endswith(".")
    assert neg.polarity == MemoryPolarity.NEGATIVE and neg.slot_key == "general.fact"
    assert neg.canonical_slot_key == "project.frontend_framework"
    assert other.slot_key == "general.fact" and other.domain == "general"


def test_llm_failure_falls_back_to_rules() -> None:
    for bad in (OSError("down"), "not json"):
        mems = FactExtractor(backend=OllamaFactExtractor(FakeClient(bad))).extract_memories("Our app uses React.")
        assert [m.slot_key for m in mems] == ["project.frontend_framework"]


def test_known_technology_overrides_llm_slot_guess() -> None:
    reply = json.dumps({"facts": [{"fact": "Hamara project React use karta hai", "slot_key": "project.backend_framework"}]})
    (fact,) = OllamaFactExtractor(FakeClient(reply)).extract("...")
    assert fact.slot_key == "project.frontend_framework"
