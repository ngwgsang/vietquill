import torch
from vietquill.evaluation.metrics.base_metric import BaseMetric
from vietquill.evaluation.metrics.vncorenlp_utils import DEFAULT_VNCORENLP_DIR, vncorenlp_segment

try:
    from bert_score import BERTScorer
except ImportError:
    BERTScorer = None

from vietquill.utils.config import get_config
from vietquill.config import EVALUATION

class BERTScoreMetric(BaseMetric):
    """
    BERTScore metric for semantic similarity using PhoBERT.

    PhoBERT was pre-trained on VnCoreNLP word-segmented text, so pass
    word_segmenter="vncorenlp" to segment inputs before scoring.

    The underlying model is loaded once, on first use, and reused for every call.
    """
    def __init__(self, model_type=None, lang=None, device=None, num_layers=None,
                 word_segmenter=None, vncorenlp_dir=DEFAULT_VNCORENLP_DIR, batch_size=None):
        if BERTScorer is None:
            raise ImportError(
                "bert_score is not installed. "
                "Run: pip install bert-score"
            )

        self.model_type = model_type or get_config("evaluation.bertscore.model", EVALUATION["bertscore"]["model"])
        self.lang = lang or get_config("evaluation.bertscore.lang", EVALUATION["bertscore"]["lang"])
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_layers = num_layers or get_config("evaluation.bertscore.num_layers", EVALUATION["bertscore"]["num_layers"])
        self.batch_size = batch_size or get_config("evaluation.bertscore.batch_size", EVALUATION["bertscore"]["batch_size"])
        if word_segmenter not in (None, "vncorenlp"):
            raise ValueError(f"Unsupported word_segmenter: {word_segmenter}")
        self.word_segmenter = word_segmenter
        self.vncorenlp_dir = vncorenlp_dir

        self._scorer = None
        self.f1_scores = []

    @property
    def scorer(self):
        """
        Lazily created BERTScorer, so the model is loaded once per metric instance.
        """
        if self._scorer is None:
            self._scorer = BERTScorer(
                model_type=self.model_type,
                lang=self.lang,
                num_layers=self.num_layers,
                batch_size=self.batch_size,
                device=self.device,
            )
        return self._scorer

    def preprocess(self, text):
        """
        Apply word segmentation (if configured) before PhoBERT tokenization.
        """
        if self.word_segmenter == "vncorenlp":
            return vncorenlp_segment(text, self.vncorenlp_dir)
        return text

    def score_batch(self, y_true, y_pred):
        """
        Compute BERTScore F1 for aligned lists of sentence pairs.
        """
        if len(y_true) != len(y_pred):
            raise ValueError(
                f"y_true and y_pred must have the same length, got {len(y_true)} and {len(y_pred)}"
            )
        if not y_true:
            return []
        _, _, F1 = self.scorer.score(
            [self.preprocess(p) for p in y_pred],
            [self.preprocess(t) for t in y_true],
            verbose=False,
            batch_size=self.batch_size,
        )
        return F1.tolist()

    def score(self, y_true, y_pred):
        """
        Compute BERTScore for a single sentence pair.
        """
        return self.score_batch([y_true], [y_pred])[0]

    def update(self, y_true, y_pred):
        """
        Update the running metric state.
        """
        score = self.score(y_true, y_pred)
        self.f1_scores.append(score)

    def update_batch(self, y_true, y_pred):
        """
        Update the running metric state with aligned lists of sentence pairs.
        """
        self.f1_scores.extend(self.score_batch(y_true, y_pred))

    def compute(self):
        """
        Compute the average F1 score.
        """
        if not self.f1_scores:
            return 0.0
        return sum(self.f1_scores) / len(self.f1_scores)

    def reset(self):
        """
        Reset the metric state.
        """
        self.f1_scores = []
