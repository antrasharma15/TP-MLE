"""Hybrid memory retrieval orchestrator combining Modules 1-5 and ChromaDB."""

from datetime import datetime, timezone
import math
import re

from tp_mle.decay.temporal_decay import TemporalDecayCalculator
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.retrieval.doubt_checker import DoubtChecker
from tp_mle.retrieval.schemas import (
    DoubtAction,
    RetrievalQuery,
    RetrievalResult,
    RetrievedMemoryItem,
)
from tp_mle.retrieval.task_gate import TaskRelevanceGate
from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import BaseVectorStore

DEFAULT_SEMANTIC_WEIGHT = 0.70
DEFAULT_KEYWORD_WEIGHT = 0.30
DEFAULT_RELEVANCE_WEIGHT = 0.70
DEFAULT_CONFIDENCE_WEIGHT = 0.30

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.+_-]*", re.IGNORECASE)
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "for",
    "from",
    "help",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "please",
    "should",
    "that",
    "the",
    "this",
    "to",
    "use",
    "uses",
    "was",
    "we",
    "what",
    "which",
    "who",
    "with",
    "write",
    "you",
    "your",
}


def _tokenize_keywords(text: str) -> set[str]:
    """Extract normalized tokens for lexical matching, falling back if all are stopwords."""
    raw_tokens = {
        tok.strip("._-").lower()
        for tok in _TOKEN_RE.findall(text)
        if tok.strip("._-")
    }
    meaningful = {tok for tok in raw_tokens if tok not in _STOPWORDS}
    return meaningful if meaningful else raw_tokens


def compute_keyword_score(query: str, memory: Memory) -> float:
    """Compute a normalized [0.0, 1.0] lexical overlap score against fact and slot_key."""
    query_tokens = _tokenize_keywords(query)
    if not query_tokens:
        return 0.0

    memory_text = f"{memory.fact} {memory.slot_key.replace('.', ' ').replace('_', ' ')}"
    memory_tokens = _tokenize_keywords(memory_text)
    if not memory_tokens:
        return 0.0

    overlap = len(query_tokens & memory_tokens)
    if overlap == 0:
        return 0.0

    base_recall = overlap / len(query_tokens)

    # Small bonus when an entire multi-token query phrase or exact key term appears
    phrase_bonus = 0.0
    normalized_fact = memory.fact.lower()
    if overlap == len(query_tokens) and len(query_tokens) >= 2:
        phrase_bonus = 0.15
    elif any(tok in normalized_fact for tok in query_tokens if len(tok) >= 4):
        phrase_bonus = 0.05

    return min(1.0, max(0.0, base_recall + phrase_bonus))


class HybridRetriever:
    """Combines semantic, keyword, metadata, decay, gating, and doubt-check signals.

    Retrieval is strictly read-only: Memory objects and SQLite rows are never modified.
    """

    def __init__(
        self,
        store: SQLiteMemoryStore,
        *,
        vector_store: BaseVectorStore | None = None,
        decay_calculator: TemporalDecayCalculator | None = None,
        task_gate: TaskRelevanceGate | None = None,
        doubt_checker: DoubtChecker | None = None,
        semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
        keyword_weight: float = DEFAULT_KEYWORD_WEIGHT,
        relevance_weight: float = DEFAULT_RELEVANCE_WEIGHT,
        confidence_weight: float = DEFAULT_CONFIDENCE_WEIGHT,
        vector_candidate_multiplier: int = 3,
    ) -> None:
        self._validate_pair_weights(
            semantic_weight, keyword_weight, "semantic_weight", "keyword_weight"
        )
        self._validate_pair_weights(
            relevance_weight,
            confidence_weight,
            "relevance_weight",
            "confidence_weight",
        )
        if vector_candidate_multiplier < 1:
            raise ValueError("vector_candidate_multiplier must be >= 1.")

        self.store = store
        self.vector_store = vector_store
        self.decay_calculator = (
            decay_calculator if decay_calculator is not None else TemporalDecayCalculator()
        )
        self.task_gate = task_gate if task_gate is not None else TaskRelevanceGate()
        self.doubt_checker = (
            doubt_checker if doubt_checker is not None else DoubtChecker()
        )
        self.semantic_weight = float(semantic_weight)
        self.keyword_weight = float(keyword_weight)
        self.relevance_weight = float(relevance_weight)
        self.confidence_weight = float(confidence_weight)
        self.vector_candidate_multiplier = vector_candidate_multiplier

    @staticmethod
    def _validate_pair_weights(
        w1: float, w2: float, name1: str, name2: str
    ) -> None:
        for val, name in ((w1, name1), (w2, name2)):
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0.0, 1.0], got {val!r}.")
        if not math.isclose(w1 + w2, 1.0, abs_tol=1e-6):
            raise ValueError(
                f"{name1} + {name2} must equal 1.0 to avoid double-counting, got {w1 + w2}."
            )

    def retrieve(self, query: RetrievalQuery | str) -> RetrievalResult:
        """Retrieve, gate, doubt-check, and rank relevant active memories."""
        request = (
            RetrievalQuery(query=query) if isinstance(query, str) else query
        )
        eval_time = (
            request.current_time
            if request.current_time is not None
            else datetime.now(timezone.utc)
        )
        resolved_task_domain = self.task_gate.infer_task_domain(
            request.query, request.task_domain
        )

        # 1. Hard metadata pre-filter over authoritative active SQLite memories
        active_pool = self.store.list_active_memories_filtered(
            domain=request.domain,
            slot_key=request.slot_key,
        )
        keyword_scores_by_id: dict[str, float] = {}
        keyword_candidate_ids: list[str] = []
        for mem in active_pool:
            kw_score = compute_keyword_score(request.query, mem)
            keyword_scores_by_id[mem.memory_id] = kw_score
            if kw_score > 0.0:
                keyword_candidate_ids.append(mem.memory_id)

        # 2. Semantic candidate lookup from vector store (if configured)
        semantic_scores_by_id: dict[str, float] = {}
        if self.vector_store is not None:
            vector_top_k = max(
                request.top_k * self.vector_candidate_multiplier, 20
            )
            vector_hits = self.vector_store.search(
                request.query,
                top_k=vector_top_k,
                domain=request.domain,
                slot_key=request.slot_key,
                status=MemoryStatus.ACTIVE,
            )
            for hit in vector_hits:
                semantic_scores_by_id[hit.memory_id] = hit.similarity_score

        # 3. Union of semantic and keyword candidate IDs
        union_ids = list(
            dict.fromkeys([*semantic_scores_by_id.keys(), *keyword_candidate_ids])
        )
        if not union_ids:
            return RetrievalResult(
                query=request.query,
                resolved_task_domain=resolved_task_domain,
                selected_memories=[],
                verification_required=[],
                blocked_memories=[],
                total_candidates=0,
                explanation="No matching semantic or keyword candidates found.",
            )

        # 4. Batch hydrate from SQLite (single query per chunk) and enforce ACTIVE + hard filters
        hydrated_memories = self.store.get_memories_by_ids(union_ids)
        authoritative_memories = [
            mem
            for mem in hydrated_memories
            if mem.status == MemoryStatus.ACTIVE
            and (request.domain is None or mem.domain == request.domain)
            and (request.slot_key is None or mem.slot_key == request.slot_key)
        ]

        unresolved_conflict_ids: set[str] = set()
        for conflict in self.store.list_unresolved_conflicts():
            unresolved_conflict_ids.add(conflict.existing_memory_id)
            unresolved_conflict_ids.add(conflict.new_memory_id)

        selected_pool: list[RetrievedMemoryItem] = []
        verification_pool: list[RetrievedMemoryItem] = []
        blocked_pool: list[RetrievedMemoryItem] = []

        for mem in authoritative_memories:
            sem_score = semantic_scores_by_id.get(mem.memory_id, 0.0)
            kw_score = keyword_scores_by_id.get(
                mem.memory_id, compute_keyword_score(request.query, mem)
            )
            if self.vector_store is None:
                relevance = kw_score
            else:
                relevance = min(
                    1.0,
                    max(
                        0.0,
                        self.semantic_weight * sem_score
                        + self.keyword_weight * kw_score,
                    ),
                )

            # Use optional Module 4 updated confidence override without mutating stored Memory
            if mem.memory_id in request.confidence_overrides:
                override_conf = request.confidence_overrides[mem.memory_id]
                if not math.isfinite(override_conf) or not 0.0 <= override_conf <= 1.0:
                    raise ValueError(
                        f"confidence_overrides[{mem.memory_id!r}] must be in [0.0, 1.0], "
                        f"got {override_conf!r}."
                    )
                eval_memory = mem.model_copy(update={"confidence": override_conf})
            else:
                eval_memory = mem

            # Single dynamic belief signal (Module 5) - never double-counted with raw confidence
            decay_result = self.decay_calculator.compute_effective_confidence(
                eval_memory, current_time=eval_time
            )
            effective_conf = decay_result.effective_confidence

            final_score = min(
                1.0,
                max(
                    0.0,
                    self.relevance_weight * relevance
                    + self.confidence_weight * effective_conf,
                ),
            )

            gate_decision = self.task_gate.evaluate(
                memory=mem,
                query=request.query,
                relevance_score=relevance,
                effective_confidence=effective_conf,
                task_domain=resolved_task_domain,
                semantic_score=sem_score,
                keyword_score=kw_score,
            )

            if not gate_decision.allowed:
                blocked_pool.append(
                    RetrievedMemoryItem(
                        memory=mem,
                        semantic_score=sem_score,
                        keyword_score=kw_score,
                        relevance_score=relevance,
                        effective_confidence=effective_conf,
                        final_score=final_score,
                        decay_result=decay_result,
                        gate_decision=gate_decision,
                        doubt_check=None,
                    )
                )
                continue

            doubt_result = self.doubt_checker.check(
                belief=effective_conf,
                risk=request.risk_level,
                cost_of_checking=request.cost_of_checking,
            )
            if (
                mem.verification_required
                or mem.memory_id in unresolved_conflict_ids
            ):
                doubt_result = doubt_result.model_copy(
                    update={
                        "passes_check": False,
                        "action": DoubtAction.VERIFY_BEFORE_USE,
                        "explanation": (
                            f"{doubt_result.explanation} Escalated to VERIFY_BEFORE_USE "
                            f"due to persistent verification_required / unresolved conflict."
                        ),
                    }
                )
            item = RetrievedMemoryItem(
                memory=mem,
                semantic_score=sem_score,
                keyword_score=kw_score,
                relevance_score=relevance,
                effective_confidence=effective_conf,
                final_score=final_score,
                decay_result=decay_result,
                gate_decision=gate_decision,
                doubt_check=doubt_result,
            )
            if doubt_result.action == DoubtAction.USE_DIRECTLY:
                selected_pool.append(item)
            else:
                verification_pool.append(item)

        sort_key = lambda entry: (
            -entry.final_score,
            -entry.effective_confidence,
            entry.memory.memory_id,
        )
        selected_pool.sort(key=sort_key)
        verification_pool.sort(key=sort_key)
        blocked_pool.sort(key=sort_key)

        selected_memories = selected_pool[: request.top_k]

        explanation = (
            f"Evaluated {len(authoritative_memories)} active candidate(s) from union "
            f"(semantic={len(semantic_scores_by_id)}, keyword={len(keyword_candidate_ids)}): "
            f"selected={len(selected_memories)}, "
            f"verification_required={len(verification_pool)}, "
            f"blocked={len(blocked_pool)}."
        )

        return RetrievalResult(
            query=request.query,
            resolved_task_domain=resolved_task_domain,
            selected_memories=selected_memories,
            verification_required=verification_pool,
            blocked_memories=blocked_pool,
            total_candidates=len(authoritative_memories),
            explanation=explanation,
        )
