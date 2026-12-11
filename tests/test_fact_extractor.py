"""Unit tests for TP-MLE fact extraction and provenance."""

from datetime import datetime, timezone

import pytest

from tp_mle.extraction import (
    DEFAULT_SOURCE_TRUST,
    BaseFactExtractor,
    ExtractedFact,
    FactExtractor,
    MemorySource,
    RuleBasedFactExtractor,
    get_source_trust,
)
from tp_mle.models.schemas import Memory, MemoryStatus


class _StubBackend(BaseFactExtractor):
    """Custom replaceable backend used to verify FactExtractor modularity."""

    def extract(self, text: str) -> list[ExtractedFact]:
        return [
            ExtractedFact(
                fact=f"Stub extracted: {text.strip()}",
                slot_key="custom.slot",
                domain="custom",
            )
        ]


def test_default_source_trust_values() -> None:
    assert DEFAULT_SOURCE_TRUST[MemorySource.USER] == pytest.approx(0.90)
    assert DEFAULT_SOURCE_TRUST[MemorySource.TOOL] == pytest.approx(0.95)
    assert DEFAULT_SOURCE_TRUST[MemorySource.AGENT_INFERENCE] == pytest.approx(0.50)

    assert get_source_trust("user") == pytest.approx(0.90)
    assert get_source_trust("tool") == pytest.approx(0.95)
    assert get_source_trust("agent_inference") == pytest.approx(0.50)


def test_custom_source_trust_weights_are_configurable() -> None:
    custom = {"user": 0.80, MemorySource.AGENT_INFERENCE: 0.35}
    extractor = FactExtractor(trust_weights=custom)

    user_memories = extractor.extract_memories("Our app uses React.", source="user")
    tool_memories = extractor.extract_memories("Database uses SQLite.", source="tool")
    guess_memories = extractor.extract_memories(
        "My team lead is Arjun.", source="agent_inference"
    )

    assert user_memories[0].source_trust == pytest.approx(0.80)
    assert user_memories[0].confidence == pytest.approx(0.80)
    # Unspecified source in custom mapping falls back to default
    assert tool_memories[0].source_trust == pytest.approx(0.95)
    assert guess_memories[0].source_trust == pytest.approx(0.35)


def test_invalid_source_or_trust_weight_raises_value_error() -> None:
    extractor = FactExtractor()
    with pytest.raises(ValueError):
        extractor.extract_memories("Our app uses React.", source="unknown_source")

    with pytest.raises(ValueError):
        get_source_trust("user", trust_weights={"user": 1.25})


def test_extracts_single_fact_into_memory_schema() -> None:
    ts = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    extractor = FactExtractor()

    memories = extractor.extract_memories(
        "Our web app uses React!",
        source=MemorySource.USER,
        timestamp=ts,
    )

    assert len(memories) == 1
    mem = memories[0]
    assert isinstance(mem, Memory)
    assert mem.fact == "Our web app uses React."
    assert mem.slot_key == "project.frontend_framework"
    assert mem.domain == "engineering"
    assert mem.source == "user"
    assert mem.source_trust == pytest.approx(0.90)
    assert mem.confidence == pytest.approx(0.90)
    assert mem.timestamp == ts
    assert mem.status == MemoryStatus.ACTIVE


def test_extracts_multiple_atomic_facts_from_sentences_and_clauses() -> None:
    extractor = FactExtractor()
    text = (
        "Our app uses React, and my team lead is Arjun. "
        "I prefer Python; the backend runs FastAPI."
    )

    memories = extractor.extract_memories(text, source="user")

    assert len(memories) == 4
    assert [(m.fact, m.slot_key, m.domain) for m in memories] == [
        ("Our app uses React.", "project.frontend_framework", "engineering"),
        ("my team lead is Arjun.", "team.lead", "team"),
        ("I prefer Python.", "user.preferred_language", "preferences"),
        ("the backend runs FastAPI.", "project.backend_framework", "engineering"),
    ]


def test_preserves_meaning_when_conjunction_is_not_an_independent_clause() -> None:
    extractor = FactExtractor()
    memories = extractor.extract_memories("I like Python and Kotlin.", source="user")

    assert len(memories) == 1
    assert memories[0].fact == "I like Python and Kotlin."
    assert memories[0].slot_key == "user.preferred_language"
    assert memories[0].domain == "preferences"


def test_unmatched_factual_declarative_statement_uses_general_fallback() -> None:
    extractor = FactExtractor()
    memories = extractor.extract_memories(
        "The weekly standup starts at 9 AM.", source="tool"
    )

    assert len(memories) == 1
    mem = memories[0]
    assert mem.fact == "The weekly standup starts at 9 AM."
    assert mem.slot_key == "general.fact"
    assert mem.domain == "general"
    assert mem.source == "tool"
    assert mem.source_trust == pytest.approx(0.95)


@pytest.mark.parametrize(
    "non_factual_input",
    [
        "",
        "   ",
        "Hello!",
        "Thank you very much.",
        "Okay, sounds good.",
        "What framework does our app use?",
        "Is Arjun still your team lead?",
        "Can you check the logs",
        "Write a Kotlin function for Android.",
        "Please update the database schema.",
        "Draft an email to the team lead.",
        "If we move to Angular, our app uses TypeScript.",
        "Suppose we switch to PostgreSQL.",
        "Maybe our app uses Vue.",
        "We might migrate to Redis next month.",
        "I want you to write a Python program.",
        "I need you to update the database.",
        "You should use Angular.",
        "You must validate user input.",
        "I'd like you to explain FastAPI.",
        "Do not use React.",
    ],
)
def test_ignores_questions_commands_hypotheticals_and_filler(
    non_factual_input: str,
) -> None:
    extractor = FactExtractor()
    assert extractor.extract_memories(non_factual_input, source="user") == []


def test_splits_shared_subject_verb_phrases_preserving_subject() -> None:
    extractor = FactExtractor()
    memories = extractor.extract_memories(
        "The application uses React and supports Windows.", source="user"
    )

    assert len(memories) == 2
    assert [(m.fact, m.slot_key, m.domain) for m in memories] == [
        ("The application uses React.", "project.frontend_framework", "engineering"),
        ("The application supports Windows.", "general.fact", "general"),
    ]


def test_splits_shared_subject_without_splitting_trailing_coordinated_objects() -> None:
    extractor = FactExtractor()
    memories = extractor.extract_memories(
        "The application uses React and supports Windows and macOS.", source="user"
    )

    assert len(memories) == 2
    assert [m.fact for m in memories] == [
        "The application uses React.",
        "The application supports Windows and macOS.",
    ]


def test_preserves_negation_and_avoids_positive_slot_misclassification() -> None:
    extractor = FactExtractor()

    lang_memories = extractor.extract_memories("I do not prefer Python.", source="user")
    tech_memories = extractor.extract_memories(
        "Our application does not use React.", source="user"
    )

    assert len(lang_memories) == 1
    assert lang_memories[0].fact == "I do not prefer Python."
    assert lang_memories[0].slot_key != "user.preferred_language"
    assert lang_memories[0].slot_key == "general.fact"
    assert lang_memories[0].domain == "general"

    assert len(tech_memories) == 1
    assert tech_memories[0].fact == "Our application does not use React."
    assert tech_memories[0].slot_key != "project.frontend_framework"
    assert tech_memories[0].slot_key == "general.fact"
    assert tech_memories[0].domain == "general"


def test_contraction_and_compound_negation_preserve_meaning() -> None:
    extractor = FactExtractor()
    memories = extractor.extract_memories(
        "Our application doesn't use React and does not support IE.", source="user"
    )

    assert len(memories) == 2
    assert [m.fact for m in memories] == [
        "Our application doesn't use React.",
        "Our application does not support IE.",
    ]
    assert all(m.slot_key == "general.fact" for m in memories)


def test_mixed_input_extracts_only_factual_statements() -> None:
    extractor = FactExtractor()
    text = (
        "Hi there! What database are we using? "
        "We moved to Angular. "
        "If we switch to Go, the API might be faster. "
        "Please generate a sample component. "
        "I live in Bengaluru."
    )

    memories = extractor.extract_memories(text, source="user")

    assert [(m.fact, m.slot_key, m.domain) for m in memories] == [
        ("We moved to Angular.", "project.frontend_framework", "engineering"),
        ("I live in Bengaluru.", "user.location", "personal"),
    ]


def test_candidate_facts_reflect_source_provenance_without_verifying_truth() -> None:
    extractor = FactExtractor()
    # Even a doubtful/false claim from agent_inference is extracted as a candidate
    # fact with low initial confidence (0.50), leaving verification to later stages.
    memories = extractor.extract_memories(
        "The Earth has two moons.", source="agent_inference"
    )

    assert len(memories) == 1
    assert memories[0].fact == "The Earth has two moons."
    assert memories[0].source == "agent_inference"
    assert memories[0].source_trust == pytest.approx(0.50)
    assert memories[0].confidence == pytest.approx(0.50)


def test_extraction_backend_is_replaceable() -> None:
    extractor = FactExtractor(backend=_StubBackend())
    memories = extractor.extract_memories("Anything here", source="tool")

    assert len(memories) == 1
    assert memories[0].fact == "Stub extracted: Anything here"
    assert memories[0].slot_key == "custom.slot"
    assert memories[0].domain == "custom"
    assert memories[0].source == "tool"
    assert memories[0].source_trust == pytest.approx(0.95)


def test_rule_based_extractor_can_use_custom_rules() -> None:
    backend = RuleBasedFactExtractor(rules=())
    extractor = FactExtractor(backend=backend)
    memories = extractor.extract_memories("Our app uses React.", source="user")

    assert len(memories) == 1
    assert memories[0].slot_key == "general.fact"
    assert memories[0].domain == "general"
