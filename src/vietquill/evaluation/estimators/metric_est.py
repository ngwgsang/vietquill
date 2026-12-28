import logging
from typing import Dict, List, Optional, Sequence, Tuple

from vietquill.evaluation.estimators.base_est import BaseEstimator
from vietquill.evaluation.estimators.lexical_est import LexicalEstimator
from vietquill.evaluation.estimators.semantic_est import SemanticEstimator
from vietquill.evaluation.estimators.syntactic_est import SyntacticEstimator

logger = logging.getLogger(__name__)

DIMENSIONS = ("lexical", "syntactic", "semantic")
# Syntactic scores depend on the parser version used to label the training data.
STANZA_LABEL_VERSION = "1.14.0"


class MetricQualityEstimator(BaseEstimator):
    """
    Scores pairs with the three metrics that label the training data of the joint (Chimera)
    checkpoints: word Jaccard, constituency-tree similarity and PhoBERT BERTScore.

    Scores are therefore on the same scale as the control values, unlike the neural
    estimators. Each metric is loaded on first use.
    """

    def __init__(
        self,
        word_segmenter: Optional[str] = "vncorenlp",
        device: str = None,
        dimensions: Sequence[str] = DIMENSIONS,
    ):
        """
        Args:
            word_segmenter: Segmenter applied before BERTScore. "vncorenlp" (requires Java and
                ``pip install vietquill[vncorenlp]``) matches the Chimera labels.
            device: Device for BERTScore ('cuda' or 'cpu').
            dimensions: Dimensions to score, any of "lexical", "syntactic", "semantic".
        """
        super().__init__()
        self.word_segmenter = word_segmenter
        self.device = device
        self.dimensions = self._check(dimensions)
        self._estimators = {}

    @staticmethod
    def _check(dimensions: Sequence[str]) -> Tuple[str, ...]:
        unknown = set(dimensions) - set(DIMENSIONS)
        if unknown:
            raise ValueError(f"Unknown dimensions: {sorted(unknown)}. Choose from {DIMENSIONS}")
        return tuple(dimensions)

    def _get(self, dimension: str) -> BaseEstimator:
        if dimension not in self._estimators:
            if dimension == "lexical":
                estimator = LexicalEstimator()
            elif dimension == "semantic":
                estimator = SemanticEstimator(
                    device=self.device, word_segmenter=self.word_segmenter
                )
            else:
                import stanza

                if stanza.__version__ != STANZA_LABEL_VERSION:
                    logger.warning(
                        "stanza %s differs from %s used for the training labels; "
                        "syntactic scores may be on a different scale.",
                        stanza.__version__, STANZA_LABEL_VERSION,
                    )
                estimator = SyntacticEstimator()
            self._estimators[dimension] = estimator
        return self._estimators[dimension]

    def estimate_batch(
        self, pairs: Sequence[Tuple[str, str]], dimensions: Optional[Sequence[str]] = None
    ) -> List[Dict[str, float]]:
        """Scores (source, paraphrase) pairs; returns one ``{"<dimension>_score": ...}`` per pair."""
        pairs = list(pairs)
        dimensions = self.dimensions if dimensions is None else self._check(dimensions)
        results = [{} for _ in pairs]
        if not pairs:
            return results
        for dimension in dimensions:
            estimator = self._get(dimension)
            if dimension == "semantic":
                scores = estimator.estimate_batch(pairs)
            else:
                scores = [estimator.estimate(source, target) for source, target in pairs]
            for result, score in zip(results, scores):
                result.update(score)
        return results

    def estimate(self, sentence1: str, sentence2: str) -> Dict[str, float]:
        """Scores a single (source, paraphrase) pair."""
        return self.estimate_batch([(sentence1, sentence2)])[0]
