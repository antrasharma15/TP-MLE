"""Module 8: LifecycleEngine — central orchestrator for TP-MLE Modules 1-7."""

from collections.abc import Mapping
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import uuid

from tp_mle.config import TPMLESettings, configure_hf_cache
from tp_mle.context.audit_logger import AuditLogger, SQLiteAuditStore
from tp_mle.context.context_builder import ContextBuilder, _normalize_fact_key
from tp_mle.contradiction.detector import ContradictionDetector
from tp_mle.contradiction.nli_backend import BaseNLIBackend, HuggingFaceNLIBackend
from tp_mle.decay.temporal_decay import TemporalDecayCalculator
from tp_mle.extraction.fact_extractor import FactExtractor
from tp_mle.extraction.provenance import MemorySource, get_source_trust
from tp_mle.invalidation.bayesian_updater import BayesianUpdater
from tp_mle.learning import OnlineCalibrator
from tp_mle.lifecycle import (
    LifecycleAuditLogger,
    SQLiteLifecycleAuditStore,
)
from tp_mle.lifecycle.schemas import (
    CandidateLifecycleOutcome,
    ConfidenceChangeRecord,
    ConflictResolutionResult,
    ContradictionTrace,
    IngestResult,
    LifecycleAuditRecord,
    MemoryUpdateAction,
    RetrievalWorkflowResult,
)
from tp_mle.models.schemas import Memory, MemoryConflict, MemoryStatus
from tp_mle.retrieval.hybrid_retriever import HybridRetriever
from tp_mle.retrieval.schemas import RetrievalQuery
from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import (
    BaseEmbeddingBackend,
    BaseVectorStore,
    ChromaVectorStore,
    SentenceTransformerEmbeddingBackend,
    StructuredEmbeddingFormatter,
)

DEFAULT_CONFIRMATION_STRENGTH = 0.50
DEFAULT_MAX_CONFIDENCE = 0.98


class LifecycleEngine:
    """Coordinates TP-MLE ingestion, conflict resolution, retrieval, and audit.

    Limitations documented for Module 8:
        - Evidence deduplication uses normalized exact fact fingerprints
          `(target_memory_id, source, fact_hash)`. Differently worded statements
          from the same source produce distinct hashes and are not guaranteed to
          represent independent corroboration; semantic/event-level deduplication
          is deferred as future work.
        - Negated statements from Module 2 currently receive `slot_key="general.fact"`
          and are not automatically paired against specific slot keys such as
          `project.frontend_framework` during `ingest()`.
    """

    def __init__(
        self,
        store: SQLiteMemoryStore,
        *,
        vector_store: BaseVectorStore | None = None,
        fact_extractor: FactExtractor | None = None,
        nli_backend: BaseNLIBackend | None = None,
        contradiction_detector: ContradictionDetector | None = None,
        bayesian_updater: BayesianUpdater | None = None,
        decay_calculator: TemporalDecayCalculator | None = None,
        hybrid_retriever: HybridRetriever | None = None,
        context_builder: ContextBuilder | None = None,
        retrieval_audit_logger: AuditLogger | None = None,
        lifecycle_audit_logger: LifecycleAuditLogger | None = None,
        confirmation_strength: float = DEFAULT_CONFIRMATION_STRENGTH,
        max_confidence: float = DEFAULT_MAX_CONFIDENCE,
        hmac_secret: str | bytes | None = None,
        raise_on_vector_error: bool = False,
        calibrator: OnlineCalibrator | None = None,
    ) -> None:
        if not math.isfinite(confirmation_strength) or not 0.0 <= confirmation_strength <= 1.0:
            raise ValueError(
                f"confirmation_strength must be in [0.0, 1.0], got {confirmation_strength!r}."
            )
        if not math.isfinite(max_confidence) or not 0.50 < max_confidence < 1.0:
            raise ValueError(
                f"max_confidence must be in (0.50, 1.0), got {max_confidence!r}."
            )

        self.store = store
        self.vector_store = vector_store
        self.fact_extractor = (
            fact_extractor if fact_extractor is not None else FactExtractor()
        )
        self.contradiction_detector = (
            contradiction_detector
            if contradiction_detector is not None
            else ContradictionDetector(store=store, nli_backend=nli_backend)
        )
        self.bayesian_updater = (
            bayesian_updater if bayesian_updater is not None else BayesianUpdater()
        )
        self.decay_calculator = (
            decay_calculator if decay_calculator is not None else TemporalDecayCalculator()
        )
        self.hybrid_retriever = (
            hybrid_retriever
            if hybrid_retriever is not None
            else HybridRetriever(
                store=store,
                vector_store=vector_store,
                decay_calculator=self.decay_calculator,
            )
        )
        self.context_builder = (
            context_builder if context_builder is not None else ContextBuilder()
        )

        if retrieval_audit_logger is not None:
            self.retrieval_audit_logger = retrieval_audit_logger
        else:
            audit_db = ":memory:" if store._is_in_memory else store.db_path
            self.retrieval_audit_logger = AuditLogger(
                store=SQLiteAuditStore(audit_db),
                hmac_secret=hmac_secret,
            )

        if lifecycle_audit_logger is not None:
            self.lifecycle_audit_logger = lifecycle_audit_logger
        else:
            lifecycle_db = ":memory:" if store._is_in_memory else store.db_path
            self.lifecycle_audit_logger = LifecycleAuditLogger(
                store=SQLiteLifecycleAuditStore(lifecycle_db),
                hmac_secret=hmac_secret,
            )

        self.confirmation_strength = float(confirmation_strength)
        self.max_confidence = float(max_confidence)
        self.raise_on_vector_error = raise_on_vector_error

        # Learn-from-checks: source trust + per-category half-lives.
        self._calibration_path = (
            None if store._is_in_memory else Path(store.db_path).with_suffix(".calibration.json")
        )
        if calibrator is not None:
            self.calibrator = calibrator
        elif self._calibration_path is not None:
            self.calibrator = OnlineCalibrator.load(
                self._calibration_path, alpha=self.decay_calculator.alpha
            )
        else:
            self.calibrator = OnlineCalibrator(alpha=self.decay_calculator.alpha)
        self._default_half_lives = dict(self.decay_calculator.domain_half_lives)
        self._apply_calibration()

    def _apply_calibration(self) -> None:
        """Push learned trust and half-lives into extractor and decay calculator."""
        self.decay_calculator.domain_half_lives.update(
            self.calibrator.learned_half_lives(self._default_half_lives)
        )
        self.fact_extractor.trust_weights = self.calibrator.trust_weights()

    def _learn(
        self,
        mem: Memory,
        *,
        changed: bool,
        source_correct: bool | None,
        at: datetime,
    ) -> None:
        """Record one check outcome for `mem` and update learned parameters."""
        ref = self.decay_calculator.select_reference_timestamp(mem)
        elapsed, *_ = self.decay_calculator.calculate_elapsed_days(ref, current_time=at)
        category, _ = self.decay_calculator.resolve_decay_category(mem)
        self.calibrator.observe_change(category, elapsed, changed)
        if source_correct is not None:
            self.calibrator.observe_source(mem.source, source_correct)
        self._apply_calibration()
        if self._calibration_path is not None:
            self.calibrator.save(self._calibration_path)

    def learned_parameters(self) -> dict[str, dict[str, float]]:
        """Current learned source trust and category half-lives."""
        return {
            "source_trust": {s.value: t for s, t in self.calibrator.trust_weights().items()},
            "half_life_days": dict(self.decay_calculator.domain_half_lives),
        }

    @staticmethod
    def _normalize_utc(ts: datetime | None) -> datetime:
        if ts is None:
            return datetime.now(timezone.utc)
        if ts.tzinfo is None:
            return ts.replace(tzinfo=timezone.utc)
        return ts.astimezone(timezone.utc)

    def _evidence_fingerprint(
        self, target_memory_id: str, source: str, fact: str
    ) -> tuple[str, str]:
        """Hash normalized fact text (HMAC-SHA256 if keyed, else SHA-256 fallback)."""
        normalized_fact = _normalize_fact_key(fact)
        payload = f"{target_memory_id}|{source.strip().lower()}|{normalized_fact}"
        return self.lifecycle_audit_logger.hash_text(payload)

    def _compute_confirmation_confidence(
        self, prior: float, source_reliability: float
    ) -> float:
        """Symmetric log-odds corroboration update capped at max_confidence (< 1.0)."""
        if source_reliability <= 0.50:
            return prior

        eps = self.bayesian_updater.epsilon
        p = min(max(prior, eps), 1.0 - eps)
        r = min(max(source_reliability, eps), 1.0 - eps)

        log_prior_odds = math.log(p) - math.log(1.0 - p)
        log_lr_confirm = math.log(r) - math.log(1.0 - r)
        log_post_odds = log_prior_odds + self.confirmation_strength * log_lr_confirm

        if log_post_odds >= 0.0:
            raw_post = 1.0 / (1.0 + math.exp(-log_post_odds))
        else:
            exp_odds = math.exp(log_post_odds)
            raw_post = exp_odds / (1.0 + exp_odds)

        if prior <= self.max_confidence:
            return min(self.max_confidence, max(prior, raw_post))
        return prior

    def _sync_vector_changes(
        self,
        *,
        active_upserts: list[Memory],
        status_updates: dict[str, MemoryStatus],
    ) -> tuple[bool, str | None]:
        """Synchronize ChromaDB after SQLite commits without rolling back SQLite."""
        if self.vector_store is None:
            return True, None

        try:
            if active_upserts:
                self.vector_store.upsert_memories(active_upserts)
            for mem_id, new_status in status_updates.items():
                self.vector_store.update_memory_status(mem_id, new_status)
        except Exception as exc:
            if self.raise_on_vector_error:
                raise
            return False, f"{type(exc).__name__}: {exc}"
        return True, None

    def sync_vector_store(self) -> dict[str, int]:
        """Reconcile ChromaDB completely from authoritative active SQLite records."""
        if self.vector_store is None:
            return {"upserted": 0, "deleted": 0}

        stats = self.vector_store.sync_from_store(self.store)
        self.lifecycle_audit_logger.log_event(
            event_type="vector_sync",
            notes=f"Reconciled ChromaDB from SQLite: upserted={stats['upserted']}, deleted={stats['deleted']}.",
            vector_synced=True,
        )
        return stats

    def get_unresolved_conflicts(
        self, memory_id: str | None = None
    ) -> list[MemoryConflict]:
        """List unresolved pairwise conflicts from SQLite."""
        return self.store.list_unresolved_conflicts(memory_id=memory_id)

    def ingest(
        self,
        text: str,
        *,
        source: MemorySource | str = MemorySource.USER,
        timestamp: datetime | None = None,
    ) -> IngestResult:
        """Extract candidate facts, resolve conflicts/updates atomically, sync vector index, and audit."""
        recorded_at = self._normalize_utc(timestamp)
        candidates = self.fact_extractor.extract_memories(
            text, source=source, timestamp=recorded_at
        )

        if not candidates:
            audit_rec = self.lifecycle_audit_logger.log_event(
                event_type="ingest",
                raw_input_text=text,
                source=str(source),
                extracted_count=0,
                notes="No factual candidate statements extracted.",
                timestamp=recorded_at,
            )
            return IngestResult(
                source=str(source),
                extracted_count=0,
                outcomes=[],
                vector_synced=True,
                vector_sync_error=None,
                audit_record=audit_rec,
            )

        outcomes: list[CandidateLifecycleOutcome] = []
        active_upserts: list[Memory] = []
        vector_status_updates: dict[str, MemoryStatus] = {}

        affected_ids: list[str] = []
        inserted_ids: list[str] = []
        superseded_ids: list[str] = []
        suppressed_ids: list[str] = []
        conflict_ids: list[str] = []
        contradiction_traces: list[ContradictionTrace] = []
        confidence_changes: list[ConfidenceChangeRecord] = []

        for candidate in candidates:
            existing_same_slot = self.store.list_active_memories_by_slot_key(
                candidate.slot_key
            )
            norm_candidate = _normalize_fact_key(candidate.fact)
            exact_active_match = next(
                (
                    mem
                    for mem in existing_same_slot
                    if mem.source == candidate.source
                    and _normalize_fact_key(mem.fact) == norm_candidate
                ),
                None,
            )

            # 1. Exact duplicate active fact check
            if exact_active_match is not None:
                affected_ids.append(exact_active_match.memory_id)
                has_conflict = (
                    exact_active_match.verification_required
                    or self.store.has_unresolved_conflicts(exact_active_match.memory_id)
                )
                if candidate.source_trust > 0.50 and not has_conflict:
                    self.store.apply_lifecycle_batch(
                        last_verified_updates={exact_active_match.memory_id: recorded_at}
                    )
                    outcomes.append(
                        CandidateLifecycleOutcome(
                            new_memory=exact_active_match,
                            action=MemoryUpdateAction.DUPLICATE_REVERIFIED,
                            details=(
                                f"Refreshed last_verified_at on existing active memory "
                                f"'{exact_active_match.memory_id}'."
                            ),
                        )
                    )
                else:
                    outcomes.append(
                        CandidateLifecycleOutcome(
                            new_memory=exact_active_match,
                            action=MemoryUpdateAction.DUPLICATE_IGNORED,
                            details=(
                                f"Duplicate active memory '{exact_active_match.memory_id}' ignored "
                                f"(source_trust={candidate.source_trust:.2f}, has_conflict={has_conflict})."
                            ),
                        )
                    )
                continue

            # 2. Contradiction Detection (Module 3)
            report = self.contradiction_detector.detect(candidate)
            for check_item in report.results:
                contradiction_traces.append(
                    ContradictionTrace(
                        existing_memory_id=check_item.candidate_memory_id,
                        new_memory_id=check_item.new_memory_id,
                        slot_key=check_item.candidate_slot_key,
                        relation=check_item.relation,
                        scores=check_item.scores,
                    )
                )

            # 3. No contradictions (NEUTRAL / ENTAILMENT / empty slot) -> insert ACTIVE
            if not report.has_contradiction:
                self.store.apply_lifecycle_batch(inserts=[candidate])
                active_upserts.append(candidate)
                inserted_ids.append(candidate.memory_id)
                affected_ids.append(candidate.memory_id)
                confidence_changes.append(
                    ConfidenceChangeRecord(
                        memory_id=candidate.memory_id,
                        previous_confidence=candidate.confidence,
                        new_confidence=candidate.confidence,
                        previous_status=MemoryStatus.ACTIVE,
                        new_status=MemoryStatus.ACTIVE,
                        previous_verification_required=False,
                        new_verification_required=False,
                        reason="Inserted new active memory without contradiction.",
                    )
                )
                outcomes.append(
                    CandidateLifecycleOutcome(
                        new_memory=candidate,
                        action=MemoryUpdateAction.INSERTED_ACTIVE,
                        contradiction_report=report,
                        details="Inserted as ACTIVE (no contradictions detected).",
                    )
                )
                continue

            # 4. Low-trust contradiction protection (source_trust <= 0.50)
            if candidate.source_trust <= 0.50:
                established_conflict = any(
                    (
                        (mem := self.store.get_memory_by_id(c.candidate_memory_id)) is not None
                        and mem.confidence > self.bayesian_updater.superseding_threshold
                    )
                    for c in report.contradictions
                )
                if established_conflict:
                    suppressed = candidate.model_copy(
                        update={
                            "status": MemoryStatus.SUPPRESSED,
                            "verification_required": False,
                        }
                    )
                    self.store.apply_lifecycle_batch(inserts=[suppressed])
                    suppressed_ids.append(suppressed.memory_id)
                    affected_ids.append(suppressed.memory_id)
                    confidence_changes.append(
                        ConfidenceChangeRecord(
                            memory_id=suppressed.memory_id,
                            previous_confidence=suppressed.confidence,
                            new_confidence=suppressed.confidence,
                            previous_status=MemoryStatus.SUPPRESSED,
                            new_status=MemoryStatus.SUPPRESSED,
                            previous_verification_required=False,
                            new_verification_required=False,
                            reason=(
                                "Suppressed low-trust contradictory candidate; "
                                "existing high-confidence active memory preserved."
                            ),
                        )
                    )
                    outcomes.append(
                        CandidateLifecycleOutcome(
                            new_memory=suppressed,
                            action=MemoryUpdateAction.INSERTED_SUPPRESSED,
                            contradiction_report=report,
                            details=(
                                "Low-trust contradictory candidate stored as SUPPRESSED; "
                                "not indexed as active."
                            ),
                        )
                    )
                    continue

            # 5. Trusted contradiction (source_trust > 0.50)
            confidence_updates: dict[str, float] = {}
            status_updates: dict[str, MemoryStatus] = {}
            new_conflicts: list[MemoryConflict] = []
            resolved_conflicts: list[tuple[str, str | None, str, datetime]] = []
            applied_records: list[tuple[str, str, str, str, str, datetime]] = []
            recalc_ids: list[str] = []
            bayesian_results = []
            superseded_for_candidate: list[str] = []
            updated_for_candidate: list[str] = []
            skipped_duplicates = 0
            pre_snapshots: dict[str, Memory] = {}

            for check_item in report.contradictions:
                existing_mem = self.store.get_memory_by_id(check_item.candidate_memory_id)
                if existing_mem is None or existing_mem.status != MemoryStatus.ACTIVE:
                    continue

                fact_hash, hash_algo = self._evidence_fingerprint(
                    existing_mem.memory_id, candidate.source, candidate.fact
                )
                if self.store.has_applied_contradiction(
                    existing_mem.memory_id, candidate.source, fact_hash
                ):
                    skipped_duplicates += 1
                    continue

                pre_snapshots[existing_mem.memory_id] = existing_mem
                bayes_res = self.bayesian_updater.update(
                    existing_mem, candidate, check_item
                )
                bayesian_results.append(bayes_res)
                applied_records.append(
                    (
                        str(uuid.uuid4()),
                        existing_mem.memory_id,
                        candidate.source,
                        fact_hash,
                        hash_algo,
                        recorded_at,
                    )
                )

                confidence_updates[existing_mem.memory_id] = bayes_res.updated_confidence
                updated_for_candidate.append(existing_mem.memory_id)
                affected_ids.append(existing_mem.memory_id)

                if bayes_res.eligible_for_superseding:
                    status_updates[existing_mem.memory_id] = MemoryStatus.SUPERSEDED
                    vector_status_updates[existing_mem.memory_id] = MemoryStatus.SUPERSEDED
                    superseded_for_candidate.append(existing_mem.memory_id)
                    superseded_ids.append(existing_mem.memory_id)
                    recalc_ids.append(existing_mem.memory_id)

                    # Resolve any pre-existing unresolved conflicts involving the newly superseded memory
                    for old_conflict in self.store.list_unresolved_conflicts(
                        memory_id=existing_mem.memory_id
                    ):
                        resolved_conflicts.append(
                            (
                                old_conflict.conflict_id,
                                candidate.memory_id,
                                "superseded_by_bayesian_threshold",
                                recorded_at,
                            )
                        )
                        conflict_ids.append(old_conflict.conflict_id)
                        recalc_ids.extend(
                            [old_conflict.existing_memory_id, old_conflict.new_memory_id]
                        )
                else:
                    conflict = MemoryConflict(
                        existing_memory_id=existing_mem.memory_id,
                        new_memory_id=candidate.memory_id,
                        slot_key=candidate.slot_key,
                        contradiction_score=check_item.scores.contradiction,
                        created_at=recorded_at,
                    )
                    new_conflicts.append(conflict)
                    conflict_ids.append(conflict.conflict_id)
                    recalc_ids.extend([existing_mem.memory_id, candidate.memory_id])

            # If all contradictions were exact-duplicate evidence already applied, do nothing.
            if skipped_duplicates > 0 and not bayesian_results:
                outcomes.append(
                    CandidateLifecycleOutcome(
                        new_memory=candidate,
                        action=MemoryUpdateAction.DUPLICATE_CONTRADICTION_SKIPPED,
                        contradiction_report=report,
                        details="Skipped repeated identical contradiction evidence.",
                    )
                )
                continue

            candidate_to_insert = candidate.model_copy(
                update={"verification_required": bool(new_conflicts)}
            )
            self.store.apply_lifecycle_batch(
                inserts=[candidate_to_insert],
                confidence_updates=confidence_updates,
                status_updates=status_updates,
                new_conflicts=new_conflicts,
                resolved_conflicts=resolved_conflicts,
                applied_contradictions=applied_records,
                recalculate_verification_for=recalc_ids,
            )

            persisted_candidate = self.store.get_memory_by_id(candidate_to_insert.memory_id)
            assert persisted_candidate is not None
            active_upserts.append(persisted_candidate)
            inserted_ids.append(persisted_candidate.memory_id)
            affected_ids.append(persisted_candidate.memory_id)

            verification_ids_for_outcome: list[str] = []
            for mem_id, pre_mem in pre_snapshots.items():
                post_mem = self.store.get_memory_by_id(mem_id)
                assert post_mem is not None
                if (
                    post_mem.status == MemoryStatus.SUPERSEDED
                    and pre_mem.status != MemoryStatus.SUPERSEDED
                ):
                    self._learn(pre_mem, changed=True, source_correct=None, at=recorded_at)
                if post_mem.verification_required:
                    verification_ids_for_outcome.append(mem_id)
                confidence_changes.append(
                    ConfidenceChangeRecord(
                        memory_id=mem_id,
                        previous_confidence=pre_mem.confidence,
                        new_confidence=post_mem.confidence,
                        previous_status=pre_mem.status,
                        new_status=post_mem.status,
                        previous_verification_required=pre_mem.verification_required,
                        new_verification_required=post_mem.verification_required,
                        reason=(
                            "Superseded after Bayesian update crossed threshold."
                            if post_mem.status == MemoryStatus.SUPERSEDED
                            else "Confidence lowered and flagged verification_required on unresolved conflict."
                        ),
                    )
                )

            if persisted_candidate.verification_required:
                verification_ids_for_outcome.append(persisted_candidate.memory_id)

            action = (
                MemoryUpdateAction.EXISTING_SUPERSEDED
                if superseded_for_candidate and not new_conflicts
                else MemoryUpdateAction.CONFLICT_CONFIDENCE_UPDATED
            )
            outcomes.append(
                CandidateLifecycleOutcome(
                    new_memory=persisted_candidate,
                    action=action,
                    superseded_memory_ids=superseded_for_candidate,
                    updated_confidence_memory_ids=updated_for_candidate,
                    verification_required_ids=list(
                        dict.fromkeys(verification_ids_for_outcome)
                    ),
                    created_conflicts=new_conflicts,
                    contradiction_report=report,
                    bayesian_results=bayesian_results,
                    details=(
                        f"Processed trusted contradiction: updated={len(updated_for_candidate)}, "
                        f"superseded={len(superseded_for_candidate)}, "
                        f"unresolved_conflicts={len(new_conflicts)}."
                    ),
                )
            )

        vector_synced, vector_error = self._sync_vector_changes(
            active_upserts=active_upserts,
            status_updates=vector_status_updates,
        )
        audit_rec = self.lifecycle_audit_logger.log_event(
            event_type="ingest",
            raw_input_text=text,
            source=str(source),
            extracted_count=len(candidates),
            affected_memory_ids=affected_ids,
            inserted_memory_ids=inserted_ids,
            superseded_memory_ids=superseded_ids,
            suppressed_memory_ids=suppressed_ids,
            conflict_ids=conflict_ids,
            contradiction_traces=contradiction_traces,
            confidence_changes=confidence_changes,
            vector_synced=vector_synced,
            vector_sync_error=vector_error,
            notes=f"Ingested {len(candidates)} candidate fact(s).",
            timestamp=recorded_at,
        )
        return IngestResult(
            source=str(source),
            extracted_count=len(candidates),
            outcomes=outcomes,
            vector_synced=vector_synced,
            vector_sync_error=vector_error,
            audit_record=audit_rec,
        )

    def resolve_conflict(
        self,
        conflict_id: str,
        winning_memory_id: str,
        *,
        source: MemorySource | str = MemorySource.USER,
        resolved_at: datetime | None = None,
    ) -> ConflictResolutionResult:
        """Explicitly resolve one specific conflict, preserving unrelated conflicts."""
        conflict = self.store.get_conflict_by_id(conflict_id)
        if conflict is None:
            raise ValueError(f"Conflict {conflict_id!r} not found.")
        if conflict.status != "unresolved":
            raise ValueError(
                f"Conflict {conflict_id!r} is already {conflict.status!r}."
            )
        if winning_memory_id not in (
            conflict.existing_memory_id,
            conflict.new_memory_id,
        ):
            raise ValueError(
                f"Memory {winning_memory_id!r} does not belong to conflict {conflict_id!r}."
            )

        losing_memory_id = (
            conflict.new_memory_id
            if winning_memory_id == conflict.existing_memory_id
            else conflict.existing_memory_id
        )

        winning_mem = self.store.get_memory_by_id(winning_memory_id)
        losing_mem = self.store.get_memory_by_id(losing_memory_id)
        if winning_mem is None or losing_mem is None:
            raise ValueError("One or both memories in the conflict do not exist in SQLite.")
        if winning_mem.status != MemoryStatus.ACTIVE:
            raise ValueError(
                f"Winning memory {winning_memory_id!r} must be ACTIVE, got {winning_mem.status.value!r}."
            )

        source_trust = get_source_trust(source, self.calibrator.trust_weights())
        ts = self._normalize_utc(resolved_at)
        prev_win_conf = winning_mem.confidence
        updated_win_conf = self._compute_confirmation_confidence(
            prev_win_conf, source_trust
        )

        self.store.apply_lifecycle_batch(
            confidence_updates={winning_memory_id: updated_win_conf},
            last_verified_updates={winning_memory_id: ts},
            status_updates={losing_memory_id: MemoryStatus.SUPERSEDED},
            resolved_conflicts=[
                (conflict_id, winning_memory_id, "resolved_by_explicit_confirmation", ts)
            ],
            recalculate_verification_for=[winning_memory_id, losing_memory_id],
        )

        post_winning = self.store.get_memory_by_id(winning_memory_id)
        post_losing = self.store.get_memory_by_id(losing_memory_id)
        assert post_winning is not None and post_losing is not None

        # Winner's source was right and the fact survived. A losing *new* claim
        # was wrong (source penalised); a losing *old* fact simply changed.
        self._learn(winning_mem, changed=False, source_correct=True, at=ts)
        loser_is_new = losing_memory_id == conflict.new_memory_id
        self._learn(
            losing_mem,
            changed=not loser_is_new,
            source_correct=False if loser_is_new else None,
            at=ts,
        )

        vector_synced, vector_error = self._sync_vector_changes(
            active_upserts=[post_winning],
            status_updates={losing_memory_id: MemoryStatus.SUPERSEDED},
        )

        changes = [
            ConfidenceChangeRecord(
                memory_id=winning_memory_id,
                previous_confidence=prev_win_conf,
                new_confidence=post_winning.confidence,
                previous_status=winning_mem.status,
                new_status=post_winning.status,
                previous_verification_required=winning_mem.verification_required,
                new_verification_required=post_winning.verification_required,
                reason="Confirmed winning memory in conflict resolution.",
            ),
            ConfidenceChangeRecord(
                memory_id=losing_memory_id,
                previous_confidence=losing_mem.confidence,
                new_confidence=post_losing.confidence,
                previous_status=losing_mem.status,
                new_status=post_losing.status,
                previous_verification_required=losing_mem.verification_required,
                new_verification_required=post_losing.verification_required,
                reason="Superseded losing memory in conflict resolution.",
            ),
        ]

        audit_rec = self.lifecycle_audit_logger.log_event(
            event_type="resolve_conflict",
            source=str(source),
            affected_memory_ids=[winning_memory_id, losing_memory_id],
            superseded_memory_ids=[losing_memory_id],
            conflict_ids=[conflict_id],
            confidence_changes=changes,
            vector_synced=vector_synced,
            vector_sync_error=vector_error,
            notes=(
                f"Resolved conflict '{conflict_id}': winner='{winning_memory_id}', "
                f"superseded='{losing_memory_id}'."
            ),
            timestamp=ts,
        )

        explanation = (
            f"Resolved conflict '{conflict_id}': confirmed '{winning_memory_id}' "
            f"(confidence {prev_win_conf:.4f} -> {post_winning.confidence:.4f}, "
            f"verification_required={post_winning.verification_required}) and "
            f"superseded '{losing_memory_id}'."
        )
        return ConflictResolutionResult(
            conflict_id=conflict_id,
            winning_memory=post_winning,
            superseded_memory=post_losing,
            previous_winning_confidence=prev_win_conf,
            updated_winning_confidence=post_winning.confidence,
            vector_synced=vector_synced,
            vector_sync_error=vector_error,
            audit_record=audit_rec,
            explanation=explanation,
        )

    def confirm_memory(
        self,
        memory_id: str,
        *,
        source: MemorySource | str = MemorySource.USER,
        confirmed_at: datetime | None = None,
    ) -> ConflictResolutionResult:
        """Explicitly confirm a memory when 0 or 1 unresolved conflicts exist.

        Raises ValueError if the memory participates in multiple unresolved
        conflicts so unrelated conflicts are never silently resolved.
        """
        mem = self.store.get_memory_by_id(memory_id)
        if mem is None:
            raise ValueError(f"Memory {memory_id!r} not found.")
        if mem.status != MemoryStatus.ACTIVE:
            raise ValueError(
                f"Cannot confirm non-active memory {memory_id!r} ({mem.status.value!r})."
            )

        unresolved = self.store.list_unresolved_conflicts(memory_id=memory_id)
        if len(unresolved) > 1:
            conflict_list = ", ".join(c.conflict_id for c in unresolved)
            raise ValueError(
                f"Memory {memory_id!r} has {len(unresolved)} unresolved conflicts "
                f"({conflict_list}); call resolve_conflict(conflict_id, winning_memory_id) "
                "explicitly instead of confirm_memory()."
            )
        if len(unresolved) == 1:
            return self.resolve_conflict(
                unresolved[0].conflict_id,
                memory_id,
                source=source,
                resolved_at=confirmed_at,
            )

        # Non-conflicted explicit confirmation
        source_trust = get_source_trust(source, self.calibrator.trust_weights())
        ts = self._normalize_utc(confirmed_at)
        prev_conf = mem.confidence
        updated_conf = self._compute_confirmation_confidence(prev_conf, source_trust)

        self.store.apply_lifecycle_batch(
            confidence_updates={memory_id: updated_conf},
            last_verified_updates={memory_id: ts},
            recalculate_verification_for=[memory_id],
        )
        post_mem = self.store.get_memory_by_id(memory_id)
        assert post_mem is not None
        self._learn(mem, changed=False, source_correct=True, at=ts)

        vector_synced, vector_error = self._sync_vector_changes(
            active_upserts=[post_mem], status_updates={}
        )
        audit_rec = self.lifecycle_audit_logger.log_event(
            event_type="confirm_memory",
            source=str(source),
            affected_memory_ids=[memory_id],
            confidence_changes=[
                ConfidenceChangeRecord(
                    memory_id=memory_id,
                    previous_confidence=prev_conf,
                    new_confidence=post_mem.confidence,
                    previous_status=mem.status,
                    new_status=post_mem.status,
                    previous_verification_required=mem.verification_required,
                    new_verification_required=post_mem.verification_required,
                    reason="Explicit confirmation of non-conflicted memory.",
                )
            ],
            vector_synced=vector_synced,
            vector_sync_error=vector_error,
            notes=f"Confirmed memory '{memory_id}' without unresolved conflicts.",
            timestamp=ts,
        )
        return ConflictResolutionResult(
            conflict_id=None,
            winning_memory=post_mem,
            superseded_memory=None,
            previous_winning_confidence=prev_conf,
            updated_winning_confidence=post_mem.confidence,
            vector_synced=vector_synced,
            vector_sync_error=vector_error,
            audit_record=audit_rec,
            explanation=(
                f"Confirmed '{memory_id}' (confidence {prev_conf:.4f} -> "
                f"{post_mem.confidence:.4f}); no conflicts present."
            ),
        )

    def refute_memory(
        self,
        memory_id: str,
        *,
        conflict_id: str | None = None,
        source: MemorySource | str = MemorySource.USER,
        refuted_at: datetime | None = None,
    ) -> LifecycleAuditRecord:
        """Explicitly refute a memory (or its role in one specific conflict)."""
        mem = self.store.get_memory_by_id(memory_id)
        if mem is None:
            raise ValueError(f"Memory {memory_id!r} not found.")

        ts = self._normalize_utc(refuted_at)
        unresolved = self.store.list_unresolved_conflicts(memory_id=memory_id)

        if conflict_id is not None:
            matching = [c for c in unresolved if c.conflict_id == conflict_id]
            if not matching:
                raise ValueError(
                    f"Unresolved conflict {conflict_id!r} involving {memory_id!r} not found."
                )
            target_conflicts = matching
        else:
            target_conflicts = unresolved

        resolved_tuples: list[tuple[str, str | None, str, datetime]] = []
        recalc_ids: list[str] = [memory_id]
        counterpart_snapshots: dict[str, Memory] = {}

        for conflict in target_conflicts:
            counterpart_id = (
                conflict.new_memory_id
                if conflict.existing_memory_id == memory_id
                else conflict.existing_memory_id
            )
            winner = counterpart_id if conflict_id is not None else None
            resolved_tuples.append(
                (conflict.conflict_id, winner, "refuted_by_user", ts)
            )
            recalc_ids.append(counterpart_id)
            cp = self.store.get_memory_by_id(counterpart_id)
            if cp is not None:
                counterpart_snapshots[counterpart_id] = cp

        self.store.apply_lifecycle_batch(
            status_updates={memory_id: MemoryStatus.SUPERSEDED},
            resolved_conflicts=resolved_tuples,
            recalculate_verification_for=recalc_ids,
        )
        post_refuted = self.store.get_memory_by_id(memory_id)
        assert post_refuted is not None
        # ponytail: a refutation counts as both "fact changed" and "source was wrong";
        # split the two when the UI can ask the user which one it was.
        if mem.status != MemoryStatus.SUPERSEDED:
            self._learn(mem, changed=True, source_correct=False, at=ts)

        vector_synced, vector_error = self._sync_vector_changes(
            active_upserts=[],
            status_updates={memory_id: MemoryStatus.SUPERSEDED},
        )

        changes = [
            ConfidenceChangeRecord(
                memory_id=memory_id,
                previous_confidence=mem.confidence,
                new_confidence=post_refuted.confidence,
                previous_status=mem.status,
                new_status=post_refuted.status,
                previous_verification_required=mem.verification_required,
                new_verification_required=post_refuted.verification_required,
                reason="Memory explicitly refuted and superseded.",
            )
        ]
        for cp_id, pre_cp in counterpart_snapshots.items():
            post_cp = self.store.get_memory_by_id(cp_id)
            if post_cp is not None and post_cp.verification_required != pre_cp.verification_required:
                changes.append(
                    ConfidenceChangeRecord(
                        memory_id=cp_id,
                        previous_confidence=pre_cp.confidence,
                        new_confidence=post_cp.confidence,
                        previous_status=pre_cp.status,
                        new_status=post_cp.status,
                        previous_verification_required=pre_cp.verification_required,
                        new_verification_required=post_cp.verification_required,
                        reason="Recalculated verification flag after counterpart refutation.",
                    )
                )

        return self.lifecycle_audit_logger.log_event(
            event_type="refute_memory",
            source=str(source),
            affected_memory_ids=[memory_id, *counterpart_snapshots.keys()],
            superseded_memory_ids=[memory_id],
            conflict_ids=[c.conflict_id for c in target_conflicts],
            confidence_changes=changes,
            vector_synced=vector_synced,
            vector_sync_error=vector_error,
            notes=f"Refuted memory '{memory_id}'.",
            timestamp=ts,
        )

    def refresh_verification(
        self,
        memory_id: str,
        *,
        verified_at: datetime | None = None,
    ) -> Memory:
        """Timestamp-only staleness refresh for non-conflicted memories."""
        mem = self.store.get_memory_by_id(memory_id)
        if mem is None:
            raise ValueError(f"Memory {memory_id!r} not found.")
        if mem.status != MemoryStatus.ACTIVE:
            raise ValueError(
                f"Cannot refresh non-active memory {memory_id!r} ({mem.status.value!r})."
            )
        if self.store.has_unresolved_conflicts(memory_id):
            raise ValueError(
                f"Memory {memory_id!r} has unresolved conflicts; use resolve_conflict() instead."
            )

        ts = self._normalize_utc(verified_at)
        self.store.apply_lifecycle_batch(
            last_verified_updates={memory_id: ts},
            verification_required_updates={memory_id: False},
        )
        refreshed = self.store.get_memory_by_id(memory_id)
        assert refreshed is not None

        self.lifecycle_audit_logger.log_event(
            event_type="refresh_verification",
            affected_memory_ids=[memory_id],
            notes=f"Refreshed last_verified_at for '{memory_id}' without altering confidence or timestamp.",
            timestamp=ts,
        )
        return refreshed

    def retrieve_context(
        self,
        query: str,
        *,
        task_domain: str | None = None,
        domain: str | None = None,
        slot_key: str | None = None,
        top_k: int = 5,
        max_tokens: int | None = None,
        risk_level: float = 0.50,
        cost_of_checking: float = 0.25,
        current_time: datetime | None = None,
        confidence_overrides: Mapping[str, float] | None = None,
    ) -> RetrievalWorkflowResult:
        """Run Module 6 retrieval + Module 7 context building and retrieval audit logging."""
        retrieval_query = RetrievalQuery(
            query=query,
            task_domain=task_domain,
            domain=domain,
            slot_key=slot_key,
            top_k=top_k,
            risk_level=risk_level,
            cost_of_checking=cost_of_checking,
            current_time=current_time,
            confidence_overrides=dict(confidence_overrides or {}),
        )
        retrieval_result = self.hybrid_retriever.retrieve(retrieval_query)
        built_context = self.context_builder.build(
            query,
            retrieval_result,
            task_domain=task_domain,
            max_tokens=max_tokens,
        )
        audit_record = self.retrieval_audit_logger.log(
            query,
            retrieval_result,
            built_context,
            task_domain=task_domain,
            config_snapshot={
                "top_k": top_k,
                "risk_level": risk_level,
                "cost_of_checking": cost_of_checking,
            },
            timestamp=current_time,
        )
        return RetrievalWorkflowResult(
            retrieval_result=retrieval_result,
            built_context=built_context,
            audit_record=audit_record,
        )


def build_lifecycle_engine(
    settings: TPMLESettings | None = None,
    *,
    store: SQLiteMemoryStore | None = None,
    vector_store: BaseVectorStore | None = None,
    embedding_backend: BaseEmbeddingBackend | None = None,
    nli_backend: BaseNLIBackend | None = None,
    warm_up: bool = False,
) -> LifecycleEngine:
    """Construct a LifecycleEngine configured for real NLI and embedding models.

    Preserves lazy model loading unless `warm_up=True` is explicitly requested,
    and routes Hugging Face / SentenceTransformers caches to `settings.hf_cache_dir`.
    """
    cfg = settings if settings is not None else TPMLESettings.from_env()
    cache_dir = configure_hf_cache(cfg.hf_cache_dir)

    resolved_store = store if store is not None else SQLiteMemoryStore(cfg.sqlite_db_path)

    if embedding_backend is None and vector_store is None:
        embedding_backend = SentenceTransformerEmbeddingBackend(
            model_id=cfg.embedding_model,
            device=cfg.model_device,
            cache_folder=cache_dir,
            local_files_only=cfg.local_files_only,
        )

    if vector_store is None:
        assert embedding_backend is not None
        vector_store = ChromaVectorStore(
            embedding_backend=embedding_backend,
            collection_name=cfg.chroma_collection_name,
            persist_directory=cfg.chroma_persist_dir,
            embedding_formatter=StructuredEmbeddingFormatter(),
        )

    if nli_backend is None:
        nli_backend = HuggingFaceNLIBackend(
            model_id=cfg.nli_model,
            device=cfg.model_device,
            cache_dir=cache_dir,
            local_files_only=cfg.local_files_only,
        )

    fact_extractor = None
    if cfg.fact_extractor == "ollama":
        from tp_mle.extraction.fact_extractor import FactExtractor
        from tp_mle.llm import OllamaClient, OllamaFactExtractor

        client = OllamaClient(cfg.ollama_url, cfg.ollama_model)
        if client.is_available():
            fact_extractor = FactExtractor(backend=OllamaFactExtractor(client))
        else:
            logging.getLogger(__name__).warning(
                "Ollama model %r not reachable at %s; using rule-based fact extraction.",
                cfg.ollama_model, cfg.ollama_url,
            )

    if warm_up:
        if isinstance(embedding_backend, SentenceTransformerEmbeddingBackend):
            embedding_backend.warm_up()
        if isinstance(nli_backend, HuggingFaceNLIBackend):
            nli_backend.warm_up()

    return LifecycleEngine(
        store=resolved_store,
        vector_store=vector_store,
        nli_backend=nli_backend,
        fact_extractor=fact_extractor,
        hmac_secret=cfg.hmac_secret,
    )
