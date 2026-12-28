"""Ensemble paraphraser bundling sentence and question models."""

import logging
from typing import List

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from vietquill.config import MODELS
from vietquill.generation.controllable_paraphraser.base import (
    BaseParaphraseGenerator,
)
from vietquill.utils.config import get_config

logger = logging.getLogger(__name__)


class EnsembleModelForParaphraseGeneration(BaseParaphraseGenerator):
    """
    Quality Control Paraphraser with automatic routing between specialized sentence and question models.

    For two-model repositories (Tsubaki, Ume). Joint checkpoints (Chimera) handle both kinds
    of text with one model: load them with ``AutoModelForParaphraseGeneration``.
    """

    def __init__(self, hub_id: str = None, device: str = None):
        """
        Initializes the Ensemble Paraphraser with support for both sentence and question models.

        Args:
            hub_id: Path or HF name for the unified model repo.
            device: Device to run the model on.
        """
        self.hub_id = hub_id or get_config(
            "models.paraphraser_ensemble.hub_id",
            MODELS["paraphraser_ensemble"]["hub_id"],
        )
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        logger.info(f"Loading tokenizer from {self.hub_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.hub_id)

        logger.info(f"Loading model from {self.hub_id}/sentence...")
        self.model_sentence = AutoModelForSeq2SeqLM.from_pretrained(
            self.hub_id, subfolder="sentence"
        )
        self.model_sentence.to(self.device)
        self.model_sentence.eval()

        logger.info(f"Loading model from {self.hub_id}/question...")
        self.model_question = AutoModelForSeq2SeqLM.from_pretrained(
            self.hub_id, subfolder="question"
        )
        self.model_question.to(self.device)
        self.model_question.eval()

    def paraphrases(self, texts: List[str], **kwargs) -> List[List[str]]:
        """
        Generates paraphrases for a batch of texts.
        Automatically groups questions and sentences to run them through their respective models.

        Args:
            texts: List of input texts to paraphrase.
            **kwargs: Generation parameters and control values.
                - semantic (int): Semantic control (0-100), default 90.
                - syntactic (int): Syntactic control (0-100), default 85.
                - lexical (int): Lexical control (0-100), default 80.
                - style (ParaphraseStyle | str): Style preset. Also sets decoding defaults
                  (CONSERVATIVE: beam search, BALANCED/DIVERSE: nucleus sampling).
                - num_candidates (int): Number of sequences to return.
                - num_beams (int): Number of beams (1 with do_sample=True = plain sampling).
                - oversample (int): Extra sequences generated beyond num_candidates, default 2.
                - estimator: Quality estimator used with min_semantic; never loaded implicitly.
                - min_semantic (float): Drop candidates whose estimated semantic score is
                  below this value (requires an estimator).
                - max_length (int): Max length.
                - and any other transformers.GenerationConfig parameters.
                - batch_size (int): Texts per generate() call. Defaults to
                  ``generation.batch_size`` in the config (16).

        Returns:
            List of lists of paraphrased strings matching the original text order.
        """
        if not texts:
            return []

        controls = self._resolve_controls(kwargs)
        estimator, min_semantic = self._pop_quality_filter(kwargs)
        batch_size = self._pop_batch_size(kwargs)
        gen_kwargs, max_length, num_candidates = self._prepare_gen_kwargs(kwargs)

        groups = {"sentence": [], "question": []}
        for idx, text in enumerate(texts):
            groups["question" if text.strip().endswith("?") else "sentence"].append(idx)

        results = [None] * len(texts)
        for model, indices in (
            (self.model_sentence, groups["sentence"]),
            (self.model_question, groups["question"]),
        ):
            for start in range(0, len(indices), batch_size):
                chunk = indices[start : start + batch_size]
                sources = [texts[i] for i in chunk]
                inputs = [self._format_input_text(t, *controls) for t in sources]
                candidates = self._generate_candidates(model, inputs, max_length, gen_kwargs)
                processed = self._postprocess_batch(
                    sources, candidates, num_candidates, estimator, min_semantic
                )
                for idx, paraphrases in zip(chunk, processed):
                    results[idx] = paraphrases

        return results
