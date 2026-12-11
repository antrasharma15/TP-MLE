"""Unit tests for NLI-based contradiction detection in TP-MLE."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import uuid

import pytest
import torch

from tp_mle.contradiction import (
    DEFAULT_NLI_MODEL_ID,
    BaseNLIBackend,
    ContradictionCheckResult,
    ContradictionDetector,
    ContradictionReport,
    HuggingFaceNLIBackend,
    NLIPrediction,
    NLIRelation,
    NLIScores,
)
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.storage.sqlite_store import SQLiteMemoryStore


class _MockNLIBackend(BaseNLIBackend):
    """Deterministic stub NLI backend keyed by (premise, hypothesis) pairs."""

    def __init__(
        self,
        pair_predictions: dict[tuple[str, str], NLIPrediction] | None = None,
        default_relation: NLIRelation = NLIRelation.NEUTRAL,
    ) -> None:
        self.pair_predictions = pair_predictions or {}
        self.default_relation = default_relation
        self.calls: list[tuple[str, str]] = []

    def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        self.calls.append((premise, hypothesis))
        if (premise, hypothesis) in self.pair_predictions:
            return self.pair_predictions[(premise, hypothesis)]

        if self.default_relation == NLIRelation.CONTRADICTION:
            scores = NLIScores(entailment=0.05, contradiction=0.90, neutral=0.05)
        elif self.default_relation == NLIRelation.ENTAILMENT:
            scores = NLIScores(entailment=0.90, contradiction=0.05, neutral=0.05)
        else:
            scores = NLIScores(entailment=0.05, contradiction=0.05, neutral=0.90)
        return NLIPrediction(relation=self.default_relation, scores=scores)


def _make_memory(
    *,
    memory_id: str | None = None,
    fact: str = "Our app uses React.",
    slot_key: str = "project.frontend_framework",
    domain: str = "engineering",
    source: str = "user",
    source_trust: float = 0.90,
    confidence: float = 0.90,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> Memory:
    return Memory(
        memory_id=memory_id or str(uuid.uuid4()),
        fact=fact,
        slot_key=slot_key,
        domain=domain,
        source=source,
        source_trust=source_trust,
        confidence=confidence,
        timestamp=datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc),
        status=status,
    )


@pytest.fixture
def store(tmp_path: Path) -> SQLiteMemoryStore:
    """Provide an isolated temporary SQLiteMemoryStore."""
    return SQLiteMemoryStore(tmp_path / "test_contradiction.db")


def test_detector_filters_only_active_same_slot_candidates(
    store: SQLiteMemoryStore,
) -> None:
    active_same = _make_memory(
        memory_id="active-fe",
        fact="Our app uses React.",
        slot_key="project.frontend_framework",
        status=MemoryStatus.ACTIVE,
    )
    superseded_same = _make_memory(
        memory_id="sup-fe",
        fact="Our app uses Backbone.",
        slot_key="project.frontend_framework",
        status=MemoryStatus.SUPERSEDED,
    )
    suppressed_same = _make_memory(
        memory_id="supp-fe",
        fact="Our app uses Ember.",
        slot_key="project.frontend_framework",
        status=MemoryStatus.SUPPRESSED,
    )
    active_other_slot = _make_memory(
        memory_id="active-be",
        fact="Our backend uses FastAPI.",
        slot_key="project.backend_framework",
        status=MemoryStatus.ACTIVE,
    )

    for item in (active_same, superseded_same, suppressed_same, active_other_slot):
        store.insert_memory(item)

    backend = _MockNLIBackend(default_relation=NLIRelation.CONTRADICTION)
    detector = ContradictionDetector(store=store, nli_backend=backend)
    incoming = _make_memory(
        memory_id="new-fe",
        fact="We moved to Angular.",
        slot_key="project.frontend_framework",
    )

    report = detector.detect(incoming)

    assert report.checked_count == 1
    assert [r.candidate_memory_id for r in report.results] == ["active-fe"]
    assert backend.calls == [("Our app uses React.", "We moved to Angular.")]


def test_detector_skips_self_comparison_if_memory_already_stored(
    store: SQLiteMemoryStore,
) -> None:
    incoming = _make_memory(
        memory_id="self-id",
        fact="Our app uses Angular.",
        slot_key="project.frontend_framework",
    )
    store.insert_memory(incoming)

    backend = _MockNLIBackend(default_relation=NLIRelation.ENTAILMENT)
    detector = ContradictionDetector(store=store, nli_backend=backend)

    report = detector.detect(incoming)

    assert report.checked_count == 0
    assert report.has_contradiction is False
    assert backend.calls == []


def test_detects_all_three_nli_relationships_and_explains_each(
    store: SQLiteMemoryStore,
) -> None:
    existing_react = _make_memory(
        memory_id="mem-react",
        fact="Our app uses React.",
        slot_key="project.frontend_framework",
    )
    existing_web = _make_memory(
        memory_id="mem-web",
        fact="Our app uses Angular for the web client.",
        slot_key="project.frontend_framework",
    )
    existing_note = _make_memory(
        memory_id="mem-note",
        fact="The frontend repository lives on GitHub.",
        slot_key="project.frontend_framework",
    )
    for item in (existing_react, existing_web, existing_note):
        store.insert_memory(item)

    new_fact = "We moved to Angular."
    backend = _MockNLIBackend(
        pair_predictions={
            ("Our app uses React.", new_fact): NLIPrediction(
                relation=NLIRelation.CONTRADICTION,
                scores=NLIScores(entailment=0.03, contradiction=0.92, neutral=0.05),
            ),
            ("Our app uses Angular for the web client.", new_fact): NLIPrediction(
                relation=NLIRelation.ENTAILMENT,
                scores=NLIScores(entailment=0.88, contradiction=0.02, neutral=0.10),
            ),
            ("The frontend repository lives on GitHub.", new_fact): NLIPrediction(
                relation=NLIRelation.NEUTRAL,
                scores=NLIScores(entailment=0.06, contradiction=0.04, neutral=0.90),
            ),
        }
    )
    detector = ContradictionDetector(store=store, nli_backend=backend)
    incoming = _make_memory(
        memory_id="mem-new-angular",
        fact=new_fact,
        slot_key="project.frontend_framework",
    )

    report = detector.detect(incoming)

    assert isinstance(report, ContradictionReport)
    assert report.new_memory_id == "mem-new-angular"
    assert report.slot_key == "project.frontend_framework"
    assert report.checked_count == 3
    assert report.has_contradiction is True

    assert [c.candidate_memory_id for c in report.contradictions] == ["mem-react"]
    assert [e.candidate_memory_id for e in report.entailments] == ["mem-web"]
    assert [n.candidate_memory_id for n in report.neutrals] == ["mem-note"]

    contradiction_result = report.contradictions[0]
    assert isinstance(contradiction_result, ContradictionCheckResult)
    assert contradiction_result.scores.contradiction == pytest.approx(0.92)
    assert "contradicts" in contradiction_result.explanation.lower()
    assert "mem-react" in contradiction_result.explanation
    assert "aligns" in report.entailments[0].explanation.lower()
    assert "neutral" in report.neutrals[0].explanation.lower()


def test_empty_candidate_list_returns_empty_report(store: SQLiteMemoryStore) -> None:
    backend = _MockNLIBackend()
    detector = ContradictionDetector(store=store, nli_backend=backend)
    incoming = _make_memory(
        memory_id="mem-solo",
        fact="Our app uses Angular.",
        slot_key="project.frontend_framework",
    )

    report = detector.detect(incoming)

    assert report.checked_count == 0
    assert report.has_contradiction is False
    assert report.results == []
    assert report.contradictions == []
    assert report.entailments == []
    assert report.neutrals == []
    assert backend.calls == []


def test_detector_does_not_mutate_memory_status_or_confidence(
    store: SQLiteMemoryStore,
) -> None:
    existing = _make_memory(
        memory_id="mem-keep-active",
        fact="Our app uses React.",
        slot_key="project.frontend_framework",
        confidence=0.90,
        status=MemoryStatus.ACTIVE,
    )
    store.insert_memory(existing)

    backend = _MockNLIBackend(default_relation=NLIRelation.CONTRADICTION)
    detector = ContradictionDetector(store=store, nli_backend=backend)
    incoming = _make_memory(
        memory_id="mem-update",
        fact="Our app uses Angular.",
        slot_key="project.frontend_framework",
        confidence=0.95,
    )

    report = detector.detect(incoming)
    assert report.has_contradiction is True

    persisted = store.get_memory_by_id("mem-keep-active")
    assert persisted is not None
    assert persisted.status == MemoryStatus.ACTIVE
    assert persisted.confidence == pytest.approx(0.90)
    assert store.get_memory_by_id("mem-update") is None


def test_huggingface_backend_default_model_and_lazy_initialization(
    store: SQLiteMemoryStore,
) -> None:
    backend = HuggingFaceNLIBackend()
    assert backend.model_id == DEFAULT_NLI_MODEL_ID
    assert backend._tokenizer is None
    assert backend._model is None

    # Creating ContradictionDetector without calling detect() must not load model weights.
    detector = ContradictionDetector(store=store)
    assert isinstance(detector.nli_backend, HuggingFaceNLIBackend)


def test_huggingface_backend_label_mapping_and_softmax_with_mocks() -> None:
    class _FakeTokenizer:
        def __call__(
            self, premise: str, hypothesis: str, *, return_tensors: str, truncation: bool
        ) -> dict[str, torch.Tensor]:
            assert premise == "Our app uses React."
            assert hypothesis == "We moved to Angular."
            assert return_tensors == "pt"
            assert truncation is True
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    class _FakeModel:
        def __init__(self, id2label: dict[int, str], logits: list[float]) -> None:
            self.config = SimpleNamespace(id2label=id2label)
            self._logits = torch.tensor([logits], dtype=torch.float32)

        def __call__(self, **kwargs: torch.Tensor) -> SimpleNamespace:
            assert "input_ids" in kwargs
            return SimpleNamespace(logits=self._logits)

    # DeBERTa-v3 NLI label order: 0=contradiction, 1=entailment, 2=neutral
    raw_logits = [3.0, -1.0, 0.0]
    expected_probs = torch.softmax(torch.tensor(raw_logits), dim=-1).tolist()

    backend = HuggingFaceNLIBackend(
        tokenizer=_FakeTokenizer(),
        model=_FakeModel(
            id2label={0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"},
            logits=raw_logits,
        ),
    )

    prediction = backend.predict("Our app uses React.", "We moved to Angular.")

    assert prediction.relation == NLIRelation.CONTRADICTION
    assert prediction.scores.contradiction == pytest.approx(expected_probs[0], abs=1e-6)
    assert prediction.scores.entailment == pytest.approx(expected_probs[1], abs=1e-6)
    assert prediction.scores.neutral == pytest.approx(expected_probs[2], abs=1e-6)
    assert (
        prediction.scores.contradiction
        + prediction.scores.entailment
        + prediction.scores.neutral
    ) == pytest.approx(1.0, abs=1e-6)


def test_huggingface_backend_handles_alternate_id2label_and_invalid_config() -> None:
    class _MinimalTokenizer:
        def __call__(self, *args: object, **kwargs: object) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1]])}

    class _AlternateModel:
        def __init__(self, id2label: dict[int, str], logits: list[float]) -> None:
            self.config = SimpleNamespace(id2label=id2label)
            self._logits = torch.tensor([logits], dtype=torch.float32)

        def __call__(self, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(logits=self._logits)

    # BART-MNLI order: 0=contradiction, 1=neutral, 2=entailment
    bart_like = HuggingFaceNLIBackend(
        tokenizer=_MinimalTokenizer(),
        model=_AlternateModel(
            id2label={0: "contradiction", 1: "neutral", 2: "entailment"},
            logits=[-2.0, 0.0, 4.0],
        ),
    )
    pred = bart_like.predict("A", "B")
    assert pred.relation == NLIRelation.ENTAILMENT

    # Unrecognized labels without explicit label_map should raise ValueError
    broken = HuggingFaceNLIBackend(
        tokenizer=_MinimalTokenizer(),
        model=_AlternateModel(
            id2label={0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
            logits=[1.0, 2.0, 3.0],
        ),
    )
    with pytest.raises(ValueError):
        broken.predict("A", "B")
