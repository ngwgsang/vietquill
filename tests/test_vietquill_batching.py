"""Model-free tests for default batching, batched estimation and BERTScore model reuse."""

import pytest
import torch

from vietquill import (
    AutoModelForParaphraseGeneration,
    AutoModelForQualityEstimation,
    EnsembleModelForParaphraseGeneration,
    EnsembleModelForParaphraseQualityEstimation,
)
from vietquill.config import GENERATION
from vietquill.evaluation.metrics import bertscore_metric
from vietquill.generation.controllable_paraphraser.base import BaseParaphraseGenerator


class FakeEncoding(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    """Maps each input string to a single token id and decodes ids back to strings."""

    def __init__(self):
        self.vocab = []

    def __call__(self, inputs, **kwargs):
        if isinstance(inputs, str):
            inputs = [inputs]
        ids = []
        for text in inputs:
            self.vocab.append(text)
            ids.append([len(self.vocab) - 1])
        input_ids = torch.tensor(ids)
        return FakeEncoding(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))

    def batch_decode(self, outputs, skip_special_tokens=True):
        # Each output row is [input_id, return_index]; strip the control prefix.
        return [
            f"{self.vocab[int(i)].split(' : ', 1)[-1]} #{int(j)}" for i, j in outputs.tolist()
        ]


class FakeSeq2Seq:
    def __init__(self, name):
        self.name = name
        self.batch_sizes = []

    def generate(self, input_ids, attention_mask, num_return_sequences, **kwargs):
        self.batch_sizes.append(input_ids.shape[0])
        rows = [
            [int(i), j] for i in input_ids[:, 0] for j in range(num_return_sequences)
        ]
        return torch.tensor(rows)


def make_auto_generator():
    gen = AutoModelForParaphraseGeneration.__new__(AutoModelForParaphraseGeneration)
    gen.tokenizer, gen.model, gen.device = FakeTokenizer(), FakeSeq2Seq("auto"), "cpu"
    return gen


def make_ensemble_generator():
    gen = EnsembleModelForParaphraseGeneration.__new__(EnsembleModelForParaphraseGeneration)
    gen.tokenizer, gen.device = FakeTokenizer(), "cpu"
    gen.model_sentence, gen.model_question = FakeSeq2Seq("sentence"), FakeSeq2Seq("question")
    return gen


# --- S02: default batch size -------------------------------------------------------


def test_auto_paraphrases_uses_default_batch_size():
    gen = make_auto_generator()
    texts = [f"Câu số {i}." for i in range(40)]
    out = gen.paraphrases(texts)
    default = GENERATION["batch_size"]
    assert max(gen.model.batch_sizes) == default
    assert sum(gen.model.batch_sizes) == 40
    assert [cands[0] for cands in out] == [f"{t} #0" for t in texts]


def test_auto_paraphrases_explicit_batch_size_overrides_default():
    gen = make_auto_generator()
    gen.paraphrases([f"Câu {i}." for i in range(7)], batch_size=3)
    assert gen.model.batch_sizes == [3, 3, 1]


def test_invalid_batch_size_raises():
    gen = make_auto_generator()
    with pytest.raises(ValueError):
        gen.paraphrases(["Câu."], batch_size=0)


def test_ensemble_paraphrases_batches_and_keeps_order():
    gen = make_ensemble_generator()
    texts = [f"Câu hỏi {i}?" if i % 3 == 0 else f"Câu {i}." for i in range(50)]
    out = gen.paraphrases(texts, num_candidates=2)
    default = GENERATION["batch_size"]
    for model in (gen.model_sentence, gen.model_question):
        assert max(model.batch_sizes) <= default
    assert sum(gen.model_question.batch_sizes) == 17
    assert sum(gen.model_sentence.batch_sizes) == 33
    assert out == [[f"{t} #0", f"{t} #1"] for t in texts]


# --- S03: batched semantic filtering -------------------------------------------------


class FakeBatchEstimator:
    def __init__(self, scores):
        self.scores = scores
        self.batch_calls = []

    def estimate_batch(self, pairs):
        self.batch_calls.append(list(pairs))
        return [{"semantic_score": self.scores[cand]} for _, cand in pairs]

    def estimate(self, sentence1, sentence2):
        raise AssertionError("estimate() must not be called when estimate_batch exists")


class FakePairEstimator:
    def __init__(self, scores):
        self.scores = scores
        self.calls = 0

    def estimate(self, sentence1, sentence2):
        self.calls += 1
        return {"semantic_score": self.scores[sentence2]}


def test_postprocess_batch_scores_all_candidates_in_one_call():
    est = FakeBatchEstimator({"A": 60, "B": 85, "C": 92, "D": 50, "E": 70})
    out = BaseParaphraseGenerator._postprocess_batch(
        ["S1", "S2", "S3"],
        [["A", "B", "C"], ["S2", "S2"], ["D", "E"]],
        2,
        est,
        80,
    )
    # S2 only echoes the source -> returned as-is and never scored.
    assert out == [["B", "C"], ["S2"], ["E"]]
    assert len(est.batch_calls) == 1
    assert est.batch_calls[0] == [
        ("S1", "A"), ("S1", "B"), ("S1", "C"), ("S3", "D"), ("S3", "E"),
    ]


def test_postprocess_batch_falls_back_to_estimate():
    est = FakePairEstimator({"A": 90, "B": 10})
    out = BaseParaphraseGenerator._postprocess_batch(["S"], [["A", "B"]], 2, est, 80)
    assert out == [["A"]]
    assert est.calls == 2


def test_paraphrases_filters_with_one_estimator_call_per_chunk():
    gen = make_auto_generator()
    texts = [f"Câu {i}." for i in range(5)]
    # Keep only the second candidate (#1) of every text.
    scores = {f"{t} #{j}": (95 if j == 1 else 10) for t in texts for j in range(3)}
    est = FakeBatchEstimator(scores)
    out = gen.paraphrases(
        texts, num_candidates=1, oversample=2, estimator=est, min_semantic=80, batch_size=2
    )
    assert out == [[f"{t} #1"] for t in texts]
    assert [len(call) for call in est.batch_calls] == [6, 6, 3]


# --- S03: neural estimators estimate_batch --------------------------------------------


class FakeRegressor:
    """Returns logits [id, id, id + offset] so outputs reveal the input and the model used."""

    def __init__(self, offset):
        self.offset = offset
        self.batch_sizes = []

    def __call__(self, input_ids, attention_mask):
        self.batch_sizes.append(input_ids.shape[0])
        ids = input_ids[:, 0].float()
        logits = torch.stack([ids, ids, ids + self.offset], dim=1)
        return type("Output", (), {"logits": logits})()


def test_auto_estimator_estimate_batch_matches_estimate():
    est = AutoModelForQualityEstimation.__new__(AutoModelForQualityEstimation)
    est.tokenizer, est.model, est.device = FakeTokenizer(), FakeRegressor(0), "cpu"
    pairs = [(f"Câu {i}.", f"Câu khác {i}.") for i in range(5)]
    batch = est.estimate_batch(pairs, batch_size=2)
    assert est.model.batch_sizes == [2, 2, 1]
    assert [r["semantic_score"] for r in batch] == [0.0, 1.0, 2.0, 3.0, 4.0]
    single = est.estimate(*pairs[0])
    assert set(single) == {"lexical_score", "syntactic_score", "semantic_score"}


def test_ensemble_estimator_routes_and_keeps_order():
    est = EnsembleModelForParaphraseQualityEstimation.__new__(
        EnsembleModelForParaphraseQualityEstimation
    )
    est.tokenizer, est.device = FakeTokenizer(), "cpu"
    est.model_sentence, est.model_question = FakeRegressor(0), FakeRegressor(50)
    pairs = [("Câu?", "x"), ("Câu.", "y"), ("Câu nữa?", "z"), ("Câu kia.", "w")]
    out = est.estimate_batch(pairs)
    assert est.model_sentence.batch_sizes == [2]
    assert est.model_question.batch_sizes == [2]
    # Sentence pairs are tokenized first (ids 0, 1), then questions (ids 2, 3).
    assert [r["semantic_score"] for r in out] == [52.0, 0.0, 53.0, 1.0]


def test_estimator_scores_are_clipped():
    est = AutoModelForQualityEstimation.__new__(AutoModelForQualityEstimation)
    est.tokenizer, est.model, est.device = FakeTokenizer(), FakeRegressor(200), "cpu"
    assert est.estimate("a", "b")["semantic_score"] == 100.0


# --- S01: BERTScore model reuse -------------------------------------------------------


class FakeBERTScorer:
    instances = 0

    def __init__(self, **kwargs):
        FakeBERTScorer.instances += 1
        self.kwargs = kwargs

    def score(self, cands, refs, verbose=False, batch_size=64):
        f1 = torch.tensor([1.0 if c == r else 0.5 for c, r in zip(cands, refs)])
        return f1, f1, f1


@pytest.fixture
def fake_bert_scorer(monkeypatch):
    FakeBERTScorer.instances = 0
    monkeypatch.setattr(bertscore_metric, "BERTScorer", FakeBERTScorer)
    return FakeBERTScorer


def test_bertscore_loads_model_once(fake_bert_scorer):
    metric = bertscore_metric.BERTScoreMetric(device="cpu")
    assert fake_bert_scorer.instances == 0  # lazy
    metric.score("a", "a")
    metric.score("a", "b")
    metric.update("a", "b")
    assert fake_bert_scorer.instances == 1


def test_bertscore_score_batch(fake_bert_scorer):
    metric = bertscore_metric.BERTScoreMetric(device="cpu", batch_size=8)
    assert metric.score_batch(["a", "b"], ["a", "c"]) == [1.0, 0.5]
    assert metric.score_batch([], []) == []
    assert metric.scorer.kwargs["batch_size"] == 8
    metric.update_batch(["a", "b"], ["a", "c"])
    assert metric.compute() == pytest.approx(0.75)
    with pytest.raises(ValueError):
        metric.score_batch(["a"], [])
