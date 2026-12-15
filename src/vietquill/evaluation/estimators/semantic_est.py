from vietquill.evaluation.estimators.base_est import BaseEstimator
from vietquill.evaluation.metrics.bertscore_metric import BERTScoreMetric
from vietquill.utils.config import get_config
from vietquill.config import EVALUATION

class SemanticEstimator(BaseEstimator):
    """
    Estimator for semantic similarity between Vietnamese sentences using BERTScore.
    """

    def __init__(self, model_type=None, device=None, num_layers=None, word_segmenter=None, **kwargs):
        self.model_type = model_type or get_config("evaluation.bertscore.model", EVALUATION["bertscore"]["model"])
        self.num_layers = num_layers or get_config("evaluation.bertscore.num_layers", EVALUATION["bertscore"]["num_layers"])
        
        super().__init__(model=self.model_type, **kwargs)
        self.bertscore_metric = BERTScoreMetric(
            model_type=self.model_type, device=device, num_layers=self.num_layers, word_segmenter=word_segmenter
        )


    def estimate_batch(self, pairs):
        """
        Estimate semantic similarity scores for a list of (sentence1, sentence2) pairs.

        Args:
            pairs (list[tuple[str, str]]): Sentence pairs to score.

        Returns:
            list[dict]: One ``{"semantic_score": ...}`` dict per pair, in input order.
        """
        if not pairs:
            return []
        sentences1, sentences2 = zip(*pairs)
        f1_scores = self.bertscore_metric.score_batch(list(sentences1), list(sentences2))
        return [{"semantic_score": round(f1 * 100, 2)} for f1 in f1_scores]

    def estimate(self, sentence1, sentence2):
        """
        Estimate the semantic similarity score between two Vietnamese sentences.

        The returned score is the F1 score from BERTScore scaled to [0, 100].

        Args:
            sentence1 (str): The first Vietnamese sentence.
            sentence2 (str): The second Vietnamese sentence.

        Returns:
            dict: A dictionary containing the semantic score.
        """
        return self.estimate_batch([(sentence1, sentence2)])[0]
