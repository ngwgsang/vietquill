import logging
from typing import Dict, List, Sequence, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from vietquill.evaluation.estimators.base_est import BaseEstimator
from vietquill.utils.config import get_config
from vietquill.config import MODELS

logger = logging.getLogger(__name__)

DEFAULT_ESTIMATE_BATCH_SIZE = 32


def _to_scores(prediction) -> Dict[str, float]:
    """Clips a (lexical, syntactic, semantic) regression row to [0, 100] and rounds it."""
    lexical, syntactic, semantic = (
        round(max(0.0, min(100.0, float(value))), 2) for value in prediction[:3]
    )
    return {
        "lexical_score": lexical,
        "syntactic_score": syntactic,
        "semantic_score": semantic,
    }


def _predict_pairs(
    model,
    tokenizer,
    device: str,
    pairs: Sequence[Tuple[str, str]],
    batch_size: int,
) -> List[Dict[str, float]]:
    """Scores sentence pairs with a regression model in chunks of ``batch_size``."""
    results = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        inputs = tokenizer(
            [f"{sentence1} [SEP] {sentence2}" for sentence1, sentence2 in chunk],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)

        with torch.no_grad():
            predictions = model(**inputs).logits.cpu().numpy()

        results.extend(_to_scores(row) for row in predictions)
    return results


class EnsembleModelForParaphraseQualityEstimation(BaseEstimator):
    """
    Ensemble Quality Estimator that uses two specialized Sequence Classification models
    (Regression) for declarative sentences and questions, loaded from subfolders
    ('sentence' and 'question') of a unified Hugging Face repository.
    """

    def __init__(self, hub_id: str = None, device: str = None, **kwargs):
        """
        Initializes the Ensemble Quality Estimation Model.

        Args:
            hub_id: Path or HF name for the unified model repo.
            device: Device to run the models on ('cuda' or 'cpu').
            **kwargs: Additional keyword arguments passed to AutoModelForSequenceClassification.from_pretrained.
        """
        default_hub_id = get_config(
            "models.estimators.hub_id", MODELS["estimators"]["hub_id"]
        )
        self.hub_id = hub_id or default_hub_id
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        super().__init__(**kwargs)

        logger.info(f"Loading tokenizer from {self.hub_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.hub_id)

        logger.info(f"Loading sentence estimator from {self.hub_id}/sentence...")
        self.model_sentence = AutoModelForSequenceClassification.from_pretrained(
            self.hub_id, subfolder="sentence", **kwargs
        )
        self.model_sentence.to(self.device)
        self.model_sentence.eval()

        logger.info(f"Loading question estimator from {self.hub_id}/question...")
        self.model_question = AutoModelForSequenceClassification.from_pretrained(
            self.hub_id, subfolder="question", **kwargs
        )
        self.model_question.to(self.device)
        self.model_question.eval()

    def estimate_batch(
        self,
        pairs: Sequence[Tuple[str, str]],
        batch_size: int = DEFAULT_ESTIMATE_BATCH_SIZE,
    ) -> List[Dict[str, float]]:
        """
        Estimate scores for many (source, paraphrase) pairs in batches.
        Pairs whose source is a question are routed to the question model.

        Args:
            pairs: Sequence of (sentence1, sentence2) tuples.
            batch_size: Number of pairs per forward pass.

        Returns:
            One score dictionary per pair, in input order.
        """
        results = [None] * len(pairs)
        sentence_indices, question_indices = [], []
        for idx, (sentence1, _) in enumerate(pairs):
            if sentence1.strip().endswith("?"):
                question_indices.append(idx)
            else:
                sentence_indices.append(idx)

        for model, indices in (
            (self.model_sentence, sentence_indices),
            (self.model_question, question_indices),
        ):
            if not indices:
                continue
            scores = _predict_pairs(
                model, self.tokenizer, self.device, [pairs[i] for i in indices], batch_size
            )
            for idx, score in zip(indices, scores):
                results[idx] = score

        return results

    def estimate(self, sentence1: str, sentence2: str) -> Dict[str, float]:
        """
        Estimate lexical, syntactic, and semantic scores using the appropriate trained model.
        Automatically detects if sentence1 is a question.

        Args:
            sentence1: The source sentence.
            sentence2: The target (paraphrase) sentence.

        Returns:
            Dictionary containing predicted scores (lexical_score, syntactic_score, semantic_score).
        """
        return self.estimate_batch([(sentence1, sentence2)])[0]


class AutoModelForQualityEstimation(BaseEstimator):
    """
    Quality Estimator using a single trained Sequence Classification model (Regression)
    directly loaded from Hugging Face Hub or a local path, without sentence/question splitting.
    """

    def __init__(self, hub_id: str = None, device: str = None, **kwargs):
        """
        Initializes the Quality Estimation Model with a single specified model.

        Args:
            hub_id: Path or HF repo ID for the model repository or checkpoint.
            device: Device to run the model on ('cuda' or 'cpu').
            **kwargs: Additional keyword arguments passed to AutoModelForSequenceClassification.from_pretrained.
        """
        default_hub_id = get_config(
            "models.estimators.hub_id", MODELS["estimators"]["hub_id"]
        )
        self.hub_id = hub_id or default_hub_id
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        super().__init__(**kwargs)

        logger.info(f"Loading tokenizer from {self.hub_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.hub_id)

        logger.info(f"Loading model from {self.hub_id}...")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.hub_id, **kwargs
        )
        self.model.to(self.device)
        self.model.eval()

    def estimate_batch(
        self,
        pairs: Sequence[Tuple[str, str]],
        batch_size: int = DEFAULT_ESTIMATE_BATCH_SIZE,
    ) -> List[Dict[str, float]]:
        """
        Estimate scores for many (source, paraphrase) pairs in batches.

        Args:
            pairs: Sequence of (sentence1, sentence2) tuples.
            batch_size: Number of pairs per forward pass.

        Returns:
            One score dictionary per pair, in input order.
        """
        return _predict_pairs(self.model, self.tokenizer, self.device, list(pairs), batch_size)

    def estimate(self, sentence1: str, sentence2: str) -> Dict[str, float]:
        """
        Estimate lexical, syntactic, and semantic scores using the loaded model.

        Args:
            sentence1: The source sentence.
            sentence2: The target (paraphrase) sentence.

        Returns:
            Dictionary containing predicted scores (lexical_score, syntactic_score, semantic_score).
        """
        return self.estimate_batch([(sentence1, sentence2)])[0]


# Backward compatibility alias
AutoModelForParaphraseQualityEstimation = EnsembleModelForParaphraseQualityEstimation
