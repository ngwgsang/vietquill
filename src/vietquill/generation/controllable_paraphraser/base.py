"""Base class and common helpers for paraphrase generators."""

from abc import ABC, abstractmethod
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

from vietquill.config import GENERATION
from vietquill.generation.controllable_paraphraser.styles import (
    ParaphraseStyle,
    STYLE_DECODING,
    STYLE_MAPPING,
)
from vietquill.utils.config import get_config

logger = logging.getLogger(__name__)

# Levels requested from checkpoints without a control schema (Tsubaki, Ume) by default.
LEGACY_CONTROLS = {"semantic": 90, "syntactic": 85, "lexical": 80}


class BaseParaphraseGenerator(ABC):
    """Abstract base class providing shared control resolution and candidate post-processing."""

    @staticmethod
    def _pop_controls(
        kwargs: Dict[str, Any], defaults: Dict[str, Optional[int]]
    ) -> Dict[str, Optional[float]]:
        """
        Pops semantic, syntactic and lexical levels, taking missing ones from the style preset
        (which also sets decoding defaults) or from ``defaults`` when no style is given.
        """
        style = kwargs.pop("style", None)
        if style is not None:
            if isinstance(style, str):
                try:
                    style = ParaphraseStyle(style.lower())
                except ValueError:
                    raise ValueError(
                        f"Invalid ParaphraseStyle: {style}. Choose from {[s.value for s in ParaphraseStyle]}"
                    )
            elif not isinstance(style, ParaphraseStyle):
                raise TypeError(
                    f"style must be an instance of ParaphraseStyle or a string, not {type(style)}"
                )

            defaults = STYLE_MAPPING[style]
            # Style decoding defaults; explicit keyword arguments take precedence.
            for key, value in STYLE_DECODING[style].items():
                kwargs.setdefault(key, value)

        levels = {
            key: kwargs.pop(key, defaults[key])
            for key in ("semantic", "syntactic", "lexical")
        }
        for key, value in levels.items():
            BaseParaphraseGenerator._check_level(key, value)
        return levels

    @staticmethod
    def _check_level(name: str, value: Optional[float]) -> None:
        """Rejects a requested level outside [0, 100] (None means no request)."""
        if value is not None and not 0 <= value <= 100:
            raise ValueError(f"{name} must be between 0 and 100, got {value}")

    @classmethod
    def _resolve_controls(cls, kwargs: Dict[str, Any]) -> Tuple[int, int, int]:
        """
        Resolves style preset (if provided) and normalizes semantic, syntactic, and lexical controls.
        """
        levels = cls._pop_controls(kwargs, LEGACY_CONTROLS)
        semantic, syntactic, lexical = (
            levels["semantic"], levels["syntactic"], levels["lexical"]
        )

        sem_norm = round(semantic / 5) * 5
        syn_norm = round(syntactic / 5) * 5
        lex_norm = round(lexical / 5) * 5

        return sem_norm, syn_norm, lex_norm

    @staticmethod
    def _format_input_text(
        text: str,
        sem_norm: int,
        syn_norm: int,
        lex_norm: int,
        control_prefix: bool = True,
    ) -> str:
        """Formats the input text with controllable prompt prefix if enabled."""
        if control_prefix:
            return f"SEM_{sem_norm} SYN_{syn_norm} LEX_{lex_norm} : {text}"
        return text

    @staticmethod
    def _prepare_gen_kwargs(kwargs: Dict[str, Any]) -> Tuple[Dict[str, Any], int, int]:
        """
        Prepares decoding keyword arguments and returns (gen_kwargs, max_length, num_candidates).

        ``num_candidates + oversample`` sequences are generated (``oversample`` defaults to 2)
        so duplicates and the source echo can be dropped. Beam search widens ``num_beams`` to
        at least that many; sampling with ``num_beams=1`` draws independent samples instead.
        """
        max_length = kwargs.get(
            "max_length",
            get_config("generation.max_length", GENERATION["max_length"]),
        )
        num_candidates = kwargs.pop(
            "num_candidates",
            get_config("generation.num_candidates", GENERATION["num_candidates"]),
        )
        num_beams = kwargs.pop(
            "num_beams",
            get_config("generation.num_beams", GENERATION["num_beams"]),
        )

        oversample = kwargs.pop("oversample", 2)
        do_sample = kwargs.pop(
            "do_sample", get_config("generation.do_sample", GENERATION["do_sample"])
        )

        actual_num_return = num_candidates + oversample
        if do_sample and num_beams == 1:
            actual_num_beams = 1
        else:
            actual_num_beams = max(num_beams, actual_num_return)

        gen_kwargs = {
            "max_length": max_length,
            "num_return_sequences": actual_num_return,
            "num_beams": actual_num_beams,
            "do_sample": do_sample,
            "no_repeat_ngram_size": get_config(
                "generation.no_repeat_ngram_size", GENERATION["no_repeat_ngram_size"]
            ),
        }
        if actual_num_beams > 1:
            gen_kwargs["early_stopping"] = get_config(
                "generation.early_stopping", GENERATION["early_stopping"]
            )
        if do_sample:
            for key in ("top_k", "top_p", "temperature"):
                gen_kwargs[key] = get_config(f"generation.{key}", GENERATION[key])
        gen_kwargs.update(kwargs)

        return gen_kwargs, max_length, num_candidates

    def _pop_quality_filter(self, kwargs: Dict[str, Any]) -> Tuple[Any, Optional[float]]:
        """
        Pops the optional semantic filter settings and returns (estimator, min_semantic).

        The estimator comes from the ``estimator`` keyword argument or the generator's
        ``estimator`` attribute; it is never loaded implicitly.
        """
        estimator = kwargs.pop("estimator", None) or getattr(self, "estimator", None)
        min_semantic = kwargs.pop("min_semantic", None)
        if min_semantic is not None and estimator is None:
            logger.debug(
                "min_semantic=%s ignored: no estimator supplied for filtering.", min_semantic
            )
        return estimator, min_semantic

    @staticmethod
    def _candidate_pool(text: str, candidates: List[str]) -> Tuple[List[str], bool]:
        """
        Strips and de-duplicates candidates, keeping generation order.

        Returns (pool, is_final). Candidates equal to the source text are dropped; when
        nothing else is left, the pool is the identity paraphrase (or empty) and
        ``is_final`` is True, meaning it must be returned as-is without filtering.
        """
        unique = list(dict.fromkeys(c.strip() for c in candidates if c.strip()))
        source = text.strip()
        different = [c for c in unique if c != source]
        if not different:
            return unique[:1], True
        return different, False

    @staticmethod
    def _semantic_scores(estimator: Any, pairs: List[Tuple[str, str]]) -> List[float]:
        """
        Scores (source, candidate) pairs with ``estimator``, using its ``estimate_batch``
        method when available and falling back to one ``estimate`` call per pair.
        """
        if not pairs:
            return []
        estimate_batch = getattr(estimator, "estimate_batch", None)
        if callable(estimate_batch):
            results = estimate_batch(pairs)
        else:
            results = [estimator.estimate(source, cand) for source, cand in pairs]
        return [r["semantic_score"] for r in results]

    @classmethod
    def _postprocess_batch(
        cls,
        texts: List[str],
        candidate_lists: List[List[str]],
        num_candidates: int,
        estimator: Any = None,
        min_semantic: Optional[float] = None,
    ) -> List[List[str]]:
        """
        Post-processes the generated candidates of several texts at once.
        Returns, per text, at most ``num_candidates`` unique paraphrases; the source text
        itself is returned only when the model produced nothing else.

        When both ``estimator`` and ``min_semantic`` are given, candidates whose estimated
        ``semantic_score`` is below ``min_semantic`` are dropped; if none pass, the single
        best-scoring candidate is returned. Candidates of all texts are scored together,
        in a single ``estimate_batch`` call when the estimator supports it.
        """
        pools = [cls._candidate_pool(t, c) for t, c in zip(texts, candidate_lists)]

        flat_scores = None
        if estimator is not None and min_semantic is not None:
            pairs = [
                (text, cand)
                for text, (pool, is_final) in zip(texts, pools)
                if not is_final
                for cand in pool
            ]
            flat_scores = iter(cls._semantic_scores(estimator, pairs))

        results = []
        for pool, is_final in pools:
            if is_final:
                results.append(pool)
                continue
            if flat_scores is not None:
                scores = [next(flat_scores) for _ in pool]
                passing = [c for c, s in zip(pool, scores) if s >= min_semantic]
                if not passing:
                    results.append([max(zip(pool, scores), key=lambda cs: cs[1])[0]])
                    continue
                pool = passing
            results.append(pool[:num_candidates])

        return results

    @classmethod
    def _postprocess(
        cls,
        text: str,
        candidates: List[str],
        num_candidates: int,
        estimator: Any = None,
        min_semantic: Optional[float] = None,
    ) -> List[str]:
        """Single-text variant of :meth:`_postprocess_batch`."""
        return cls._postprocess_batch(
            [text], [candidates], num_candidates, estimator, min_semantic
        )[0]

    @staticmethod
    def _pop_batch_size(kwargs: Dict[str, Any]) -> int:
        """Pops ``batch_size`` (texts per generate() call), defaulting to the config value."""
        batch_size = kwargs.pop("batch_size", None)
        if batch_size is None:
            batch_size = get_config("generation.batch_size", GENERATION["batch_size"])
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        return batch_size

    def _generate_candidates(
        self, model: Any, inputs: List[str], source_length: int, gen_kwargs: Dict[str, Any]
    ) -> List[List[str]]:
        """Tokenizes one batch, runs ``model.generate`` and returns the candidates per input."""
        encoding = self._encode(inputs, source_length)
        with torch.no_grad():
            outputs = model.generate(**encoding, **gen_kwargs)
        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        n = gen_kwargs["num_return_sequences"]
        return [decoded[i * n : (i + 1) * n] for i in range(len(inputs))]

    def _encode(self, inputs: List[str], source_length: int) -> Dict[str, Any]:
        """Tokenizes model inputs and moves them to the generator's device."""
        encoding = self.tokenizer(
            inputs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=source_length,
        )
        return {
            key: encoding[key].to(self.device) for key in ("input_ids", "attention_mask")
        }

    def paraphrase(self, text: str, **kwargs) -> List[str]:
        """Generates paraphrases for one text; same arguments as :meth:`paraphrases`."""
        return self.paraphrases([text], **kwargs)[0]

    @abstractmethod
    def paraphrases(self, texts: List[str], **kwargs) -> List[List[str]]:
        """Generates paraphrases for a batch of input texts."""
        pass

    def generate(self, text: str, **kwargs) -> List[str]:
        """Alias for paraphrase method."""
        return self.paraphrase(text, **kwargs)
