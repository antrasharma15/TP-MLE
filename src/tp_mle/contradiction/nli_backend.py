"""Replaceable Natural Language Inference (NLI) backends for TP-MLE."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
import threading
from typing import Any

from tp_mle.config import configure_hf_cache
from tp_mle.contradiction.schemas import NLIPrediction, NLIRelation, NLIScores

DEFAULT_NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-small"


class BaseNLIBackend(ABC):
    """Abstract interface for NLI backends (Hugging Face, mock/stub, or custom)."""

    @abstractmethod
    def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        """Classify premise -> hypothesis as entailment, contradiction, or neutral."""


def _normalize_label(raw_label: str) -> NLIRelation | None:
    """Map model label text (case/format variants) to NLIRelation."""
    lowered = raw_label.strip().lower()
    if "entail" in lowered:
        return NLIRelation.ENTAILMENT
    if "contradict" in lowered:
        return NLIRelation.CONTRADICTION
    if "neutral" in lowered:
        return NLIRelation.NEUTRAL
    return None


class HuggingFaceNLIBackend(BaseNLIBackend):
    """Lazy-loading Hugging Face Transformers NLI classifier."""

    def __init__(
        self,
        model_id: str = DEFAULT_NLI_MODEL_ID,
        device: str | None = None,
        label_map: Mapping[int, NLIRelation] | None = None,
        tokenizer: Any = None,
        model: Any = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        max_length: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._explicit_label_map = dict(label_map) if label_map is not None else None
        self._tokenizer = tokenizer
        self._model = model
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.local_files_only = local_files_only
        self.max_length = max_length
        self._resolved_label_map: dict[int, NLIRelation] | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Return True when tokenizer and model are initialized."""
        return self._tokenizer is not None and self._model is not None

    def warm_up(self) -> None:
        """Eagerly load tokenizer and model weights into memory."""
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        """Lazily load tokenizer and sequence-classification model on first use."""
        if self._tokenizer is not None and self._model is not None and self._resolved_label_map is not None:
            return

        with self._lock:
            if self._tokenizer is None or self._model is None:
                if self.cache_dir is not None:
                    configure_hf_cache(self.cache_dir)

                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                load_kwargs: dict[str, Any] = {}
                if self.cache_dir is not None:
                    load_kwargs["cache_dir"] = str(self.cache_dir / "hub")
                if self.local_files_only:
                    load_kwargs["local_files_only"] = True

                if self._tokenizer is None:
                    try:
                        self._tokenizer = AutoTokenizer.from_pretrained(
                            self.model_id, **load_kwargs
                        )
                    except (ImportError, ValueError, RuntimeError) as exc:
                        if "sentencepiece" in str(exc).lower():
                            raise RuntimeError(
                                f"Loading tokenizer for {self.model_id!r} requires the "
                                "'sentencepiece' package. Install it in .venv and re-run."
                            ) from exc
                        raise

                if self._model is None:
                    self._model = AutoModelForSequenceClassification.from_pretrained(
                        self.model_id, **load_kwargs
                    )
                    if self.device is not None:
                        self._model.to(self.device)
                    self._model.eval()

            if self._resolved_label_map is None:
                self._resolved_label_map = self._build_label_map()

    def _build_label_map(self) -> dict[int, NLIRelation]:
        """Resolve class index -> NLIRelation from explicit map or model config."""
        if self._explicit_label_map is not None:
            resolved = dict(self._explicit_label_map)
        else:
            id2label = getattr(getattr(self._model, "config", None), "id2label", None)
            if not id2label:
                raise ValueError(
                    f"Model {self.model_id!r} does not define config.id2label; "
                    "pass an explicit label_map."
                )

            resolved = {}
            for raw_idx, raw_label in id2label.items():
                idx = int(raw_idx)
                normalized = _normalize_label(str(raw_label))
                if normalized is not None:
                    resolved[idx] = normalized

        expected = {NLIRelation.ENTAILMENT, NLIRelation.CONTRADICTION, NLIRelation.NEUTRAL}
        if set(resolved.values()) != expected:
            raise ValueError(
                f"Could not resolve all NLI labels for {self.model_id!r}. "
                f"Resolved mapping: {resolved}"
            )
        return resolved

    def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        """Compute softmax probabilities and top NLI relation for (premise, hypothesis)."""
        import torch

        self._ensure_loaded()
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._resolved_label_map is not None

        tokenizer_kwargs: dict[str, Any] = {
            "return_tensors": "pt",
            "truncation": True,
        }
        if self.max_length is not None:
            tokenizer_kwargs["max_length"] = self.max_length

        encoded = self._tokenizer(
            premise,
            hypothesis,
            **tokenizer_kwargs,
        )
        if self.device is not None:
            encoded = {
                key: value.to(self.device) if hasattr(value, "to") else value
                for key, value in encoded.items()
            }

        with torch.no_grad():
            outputs = self._model(**encoded)
            probabilities = torch.softmax(outputs.logits[0], dim=-1).tolist()

        score_by_relation: dict[NLIRelation, float] = {
            relation: min(1.0, max(0.0, float(probabilities[idx])))
            for idx, relation in self._resolved_label_map.items()
        }

        top_relation = max(
            (NLIRelation.CONTRADICTION, NLIRelation.ENTAILMENT, NLIRelation.NEUTRAL),
            key=lambda rel: score_by_relation[rel],
        )

        return NLIPrediction(
            relation=top_relation,
            scores=NLIScores(
                entailment=score_by_relation[NLIRelation.ENTAILMENT],
                contradiction=score_by_relation[NLIRelation.CONTRADICTION],
                neutral=score_by_relation[NLIRelation.NEUTRAL],
            ),
        )
