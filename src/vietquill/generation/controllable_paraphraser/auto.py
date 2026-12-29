"""Auto paraphrase generator using a single specified model."""

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, LogitsProcessorList

from vietquill.config import MODELS
from vietquill.generation.controllable_paraphraser.base import (
    BaseParaphraseGenerator,
)
from vietquill.generation.controllable_paraphraser.control import (
    AUTO_KIND,
    MAX_SOURCE_LENGTH,
    ControlGuidance,
    ControlSchema,
    load_control_tokenizer,
    nfc,
)
from vietquill.utils.config import get_config

logger = logging.getLogger(__name__)

NO_CONTROLS = {"semantic": None, "syntactic": None, "lexical": None}
# Keyword arguments that only joint checkpoints understand.
SCHEMA_KWARGS = ("lexical_relative", "kind", "snap", "guidance")


class AutoModelForParaphraseGeneration(BaseParaphraseGenerator):
    """
    Paraphrase generator using a single model for every input.

    The default checkpoint, VietQuill Base, is a joint model: it handles questions and
    sentences through a type token, and its control values are on the scale of the actual
    metrics. Joint checkpoints are recognized by their ``vietquill_control.json``; without that
    file, the plain ``SEM_ SYN_ LEX_`` prefix is used.
    """

    control: Optional[ControlSchema] = None
    _metric_estimator = None

    def __init__(
        self,
        hub_id: str = None,
        device: str = None,
        **kwargs,
    ):
        """
        Initializes the Paraphrase Generator using a single model.

        Args:
            hub_id: Path or HF repo ID for the model repository or checkpoint.
            device: Device to run the model on ('cuda' or 'cpu').
            **kwargs: Additional keyword arguments passed to AutoModelForSeq2SeqLM.from_pretrained.
        """
        default_hub_id = get_config(
            "models.paraphraser.hub_id", MODELS["paraphraser"]["hub_id"]
        )
        self.hub_id = hub_id or default_hub_id
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.control = ControlSchema.from_pretrained(self.hub_id, **kwargs)

        logger.info(f"Loading tokenizer from {self.hub_id}...")
        if self.control is not None:
            self.tokenizer = load_control_tokenizer(self.hub_id, **kwargs)
            self._control_token_ids = self.control.control_token_ids(self.tokenizer)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.hub_id)

        logger.info(f"Loading model from {self.hub_id}...")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.hub_id, **kwargs)
        self.model.to(self.device)
        self.model.eval()

    def paraphrases(self, texts: List[str], **kwargs) -> List[List[str]]:
        """
        Generates paraphrases for a batch of texts using the single loaded model.

        Args:
            texts: List of input texts to paraphrase.
            **kwargs: Generation parameters and control values.
                - semantic, syntactic, lexical (int): Requested levels (0-100). Joint
                  checkpoints leave an omitted axis free (``*_NA``); others default to
                  90 / 85 / 80.
                - style (ParaphraseStyle | str): Style preset. Also sets decoding defaults
                  (CONSERVATIVE: beam search, BALANCED/DIVERSE: nucleus sampling).
                - control_prefix (bool): Whether to prepend the control prefix. Default True.
                - num_candidates (int): Number of sequences to return.
                - num_beams (int): Number of beams (1 with do_sample=True = plain sampling).
                - oversample (int): Extra sequences generated beyond num_candidates, default 2.
                - estimator: Quality estimator used with min_semantic; never loaded implicitly.
                - min_semantic (float): Drop candidates whose estimated semantic score is
                  below this value (requires an estimator).
                - batch_size (int): Texts per generate() call. Defaults to
                  ``generation.batch_size`` in the config (16).
                - max_length (int): Max length.
                - and any other transformers.GenerationConfig parameters.

                Joint checkpoints only:

                - lexical_relative (float): Word overlap relative to what is normal at the
                  requested semantic level (50 = normal), instead of ``lexical``.
                - kind (str | None): "auto" (default, by the final "?"), "question",
                  "sentence", or None for no type token.
                - snap (bool): Move combinations that are rare in the training data to the
                  nearest well-covered one. Default True.
                - guidance (float): Amplify the control tokens while decoding; 0 (default)
                  is off. Experimental, and roughly doubles decoding cost.

        Returns:
            List of lists of paraphrased strings.
        """
        if not texts:
            return []

        if self.control is not None:
            texts = [nfc(t) for t in texts]
            inputs, references, guidance = self._build_schema_inputs(texts, kwargs)
            self._set_schema_decoding(kwargs)
        else:
            unsupported = [k for k in SCHEMA_KWARGS if k in kwargs]
            if unsupported:
                raise ValueError(
                    f"{', '.join(unsupported)} requires a joint checkpoint with a control "
                    "schema (vietquill_control.json)"
                )
            control_prefix = kwargs.pop("control_prefix", True)
            controls = self._resolve_controls(kwargs)
            inputs = [
                self._format_input_text(t, *controls, control_prefix=control_prefix)
                for t in texts
            ]
            references, guidance = None, 0.0

        estimator, min_semantic = self._pop_quality_filter(kwargs)
        batch_size = self._pop_batch_size(kwargs)
        gen_kwargs, max_length, num_candidates = self._prepare_gen_kwargs(kwargs)
        source_length = max_length if self.control is None else MAX_SOURCE_LENGTH

        results = []
        for start in range(0, len(texts), batch_size):
            chunk = slice(start, start + batch_size)
            chunk_kwargs = gen_kwargs
            if guidance > 0:
                chunk_kwargs = self._with_guidance(
                    gen_kwargs, references[chunk], source_length, guidance
                )
            candidates = self._generate_candidates(
                self.model, inputs[chunk], source_length, chunk_kwargs
            )
            results.extend(
                self._postprocess_batch(
                    texts[chunk], candidates, num_candidates, estimator, min_semantic
                )
            )

        return results

    def _build_schema_inputs(
        self, texts: List[str], kwargs: Dict[str, Any]
    ) -> Tuple[List[str], List[str], float]:
        """Pops the control arguments; returns (inputs, uncontrolled inputs, guidance)."""
        control_prefix = kwargs.pop("control_prefix", True)
        kind = kwargs.pop("kind", AUTO_KIND)
        snap = kwargs.pop("snap", True)
        guidance = kwargs.pop("guidance", 0.0)
        if guidance < 0:
            raise ValueError(f"guidance must be >= 0, got {guidance}")
        lexical_relative = kwargs.pop("lexical_relative", None)
        self._check_level("lexical_relative", lexical_relative)
        explicit_lexical = kwargs.get("lexical") is not None
        levels = self._pop_controls(kwargs, NO_CONTROLS)
        if lexical_relative is not None and not explicit_lexical:
            levels["lexical"] = None  # replaces the lexical level of a style preset

        if not control_prefix:
            return texts, texts, 0.0

        kinds = [self.control.resolve_kind(t, kind) for t in texts]
        bins = {
            k: self.control.resolve_bins(
                **levels, lexical_relative=lexical_relative, kind=k, snap=snap
            )
            for k in set(kinds)
        }
        inputs = [self.control.format_input(t, bins[k], k) for t, k in zip(texts, kinds)]
        references = [self.control.format_input(t, None, k) for t, k in zip(texts, kinds)]
        return inputs, references, guidance

    def _set_schema_decoding(self, kwargs: Dict[str, Any]) -> None:
        """Blocks repeated trigrams by default and never generates control tokens."""
        kwargs.setdefault("no_repeat_ngram_size", 3)
        kwargs["bad_words_ids"] = [
            *(kwargs.get("bad_words_ids") or []),
            *([i] for i in self._control_token_ids),
        ]

    def _with_guidance(
        self,
        gen_kwargs: Dict[str, Any],
        references: List[str],
        source_length: int,
        guidance: float,
    ) -> Dict[str, Any]:
        with torch.no_grad():
            processor = ControlGuidance(
                self.model, **self._encode(references, source_length), guidance=guidance
            )
        return {
            **gen_kwargs,
            "logits_processor": LogitsProcessorList(
                [*(gen_kwargs.get("logits_processor") or []), processor]
            ),
        }

    def score(
        self,
        sources: Sequence[str],
        paraphrases: Sequence[str],
        dimensions: Sequence[str] = ("lexical", "syntactic", "semantic"),
    ) -> List[Dict[str, float]]:
        """
        Measures aligned (source, paraphrase) pairs on the scale of the control values.
        Only for joint checkpoints; the metric models are loaded on first use.

        Returns:
            One dictionary per pair with ``<dimension>_score`` keys, plus
            ``lexical_relative_score`` when both lexical and semantic are measured.
        """
        if self.control is None:
            raise ValueError(
                "score() requires a joint checkpoint; use a quality estimator for this one"
            )
        if len(sources) != len(paraphrases):
            raise ValueError(
                f"Got {len(sources)} sources but {len(paraphrases)} paraphrases"
            )
        if self._metric_estimator is None:
            from vietquill.evaluation.estimators.metric_est import MetricQualityEstimator

            self._metric_estimator = MetricQualityEstimator(
                word_segmenter=self.control.word_segmenter, device=self.device
            )
        pairs = [(nfc(s), nfc(p)) for s, p in zip(sources, paraphrases)]
        results = self._metric_estimator.estimate_batch(pairs, dimensions)
        if self.control.is_lexical_relative and {"lexical", "semantic"} <= set(dimensions):
            for r in results:
                r["lexical_relative_score"] = round(
                    self.control.to_relative_lexical(r["lexical_score"], r["semantic_score"]), 2
                )
        return results
