"""Deterministic offline mock backends (and optional live loaders) for evaluation."""

from collections.abc import Sequence
import re

import numpy as np

from tp_mle.config import TPMLESettings, configure_hf_cache
from tp_mle.contradiction.nli_backend import BaseNLIBackend, HuggingFaceNLIBackend
from tp_mle.contradiction.schemas import NLIPrediction, NLIRelation, NLIScores
from tp_mle.storage.vector_store import (
    BaseEmbeddingBackend,
    SentenceTransformerEmbeddingBackend,
)

_TOPIC_CLUSTERS: tuple[tuple[str, ...], ...] = (
    ("react", "angular", "vue", "svelte", "frontend", "component", "navbar", "ui", "form"),
    ("fastapi", "django", "flask", "express", "backend", "api", "endpoint", "server"),
    ("sqlite", "mysql", "postgres", "postgresql", "mongodb", "redis", "database"),
    ("python", "script", "validation", "decorators"),
    ("kotlin", "android"),
    ("typescript",),
    ("arjun", "meera", "team lead", "email", "lead"),
    ("junior", "senior", "role", "developer", "engineer"),
    ("pune", "bengaluru", "live", "city"),
    ("deadline", "friday", "monday", "due date", "sprint"),
    ("microbiology", "biology", "bacteria"),
    ("tested", "repo", "well tested"),
    ("ip", "gateway", "link", "ping", "packet", "router", "network", "failover", "backup", "primary"),
)

_MUTUALLY_EXCLUSIVE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("react", "angular", "vue", "svelte"),
    ("fastapi", "django", "flask", "express"),
    ("sqlite", "mysql", "postgresql", "postgres", "mongodb", "redis"),
    ("arjun", "meera"),
    ("pune", "bengaluru"),
    ("junior", "senior"),
    ("friday", "monday"),
)


_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def _contains_term(text: str, term: str) -> bool:
    return bool(re.search(rf"\b{re.escape(term)}\b", text))


class EvaluationMockEmbeddingBackend(BaseEmbeddingBackend):
    """Deterministic topic-space embedding backend shared by Baseline and TP-MLE."""

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vec = [
                1.0 if any(_contains_term(lowered, term) for term in cluster) else 0.0
                for cluster in _TOPIC_CLUSTERS
            ]
            norm = float(np.linalg.norm(vec))
            if norm == 0.0:
                # Orthogonal fallback dimension
                vectors.append([0.0] * len(_TOPIC_CLUSTERS) + [1.0])
            else:
                vectors.append([v / norm for v in vec] + [0.0])
        return vectors


class EvaluationMockNLIBackend(BaseNLIBackend):
    """Deterministic NLI classifier for offline benchmark reproducibility."""

    def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        p = premise.lower().strip()
        h = hypothesis.lower().strip()

        if p.rstrip(".!?") == h.rstrip(".!?"):
            return NLIPrediction(
                relation=NLIRelation.ENTAILMENT,
                scores=NLIScores(entailment=0.94, contradiction=0.02, neutral=0.04),
            )

        # Two different IPv4 addresses for the active link contradict each other.
        p_ips, h_ips = set(_IPV4_RE.findall(p)), set(_IPV4_RE.findall(h))
        if p_ips and h_ips and p_ips.isdisjoint(h_ips):
            return NLIPrediction(
                relation=NLIRelation.CONTRADICTION,
                scores=NLIScores(entailment=0.03, contradiction=0.86, neutral=0.11),
            )

        for group in _MUTUALLY_EXCLUSIVE_GROUPS:
            p_val = next((item for item in group if _contains_term(p, item)), None)
            h_val = next((item for item in group if _contains_term(h, item)), None)
            if p_val and h_val and p_val != h_val:
                # Normalize postgres/postgresql equivalence
                if {p_val, h_val} == {"postgres", "postgresql"}:
                    return NLIPrediction(
                        relation=NLIRelation.ENTAILMENT,
                        scores=NLIScores(entailment=0.92, contradiction=0.03, neutral=0.05),
                    )
                return NLIPrediction(
                    relation=NLIRelation.CONTRADICTION,
                    scores=NLIScores(entailment=0.03, contradiction=0.92, neutral=0.05),
                )

        return NLIPrediction(
            relation=NLIRelation.NEUTRAL,
            scores=NLIScores(entailment=0.05, contradiction=0.05, neutral=0.90),
        )


def build_backends(*, live: bool = False) -> tuple[BaseEmbeddingBackend, BaseNLIBackend]:
    """Return offline deterministic backends by default, or live HF/ST backends if requested."""
    if live:
        # Same models and device as the app (.env: EMBEDDING_MODEL, NLI_MODEL, MODEL_DEVICE).
        cfg = TPMLESettings.from_env()
        cache_dir = configure_hf_cache(cfg.hf_cache_dir)
        return (
            SentenceTransformerEmbeddingBackend(
                model_id=cfg.embedding_model,
                device=cfg.model_device,
                cache_folder=cache_dir,
            ),
            HuggingFaceNLIBackend(
                model_id=cfg.nli_model,
                device=cfg.model_device,
                cache_dir=cache_dir,
            ),
        )
    return EvaluationMockEmbeddingBackend(), EvaluationMockNLIBackend()
