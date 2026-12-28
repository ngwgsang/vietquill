# Paraphrase Evaluation

VietQuill provides a comprehensive suite of evaluation tools, ranging from fast rule-based estimators to state-of-the-art neural quality models and academic NLP metrics.

---

### Neural Quality Estimation

`AutoModelForQualityEstimation` loads a sequence classification model that predicts all three scores in one pass. Use the `sentence` model for statements and the `question` model for questions:

```python
from vietquill import AutoModelForQualityEstimation

estimator = AutoModelForQualityEstimation(
    "ngwgsang/vietquill-velectra-estimator-sentence-tsubaki"
)

original = "Hôm nay trời đẹp quá, mình muốn đi dạo công viên."
paraphrase = "Thời tiết hôm nay thật tuyệt, tôi muốn tản bộ trong công viên."

scores = estimator.estimate(original, paraphrase)
print(scores)  # lexical_score, syntactic_score and semantic_score, each from 0 to 100
```

To score many pairs, use `estimate_batch`, which runs batched forward passes and returns one dictionary per pair in input order:

```python
results = estimator.estimate_batch(
    [(original, paraphrase), (original, "Hôm nay trời đẹp, tôi muốn đi dạo công viên.")],
    batch_size=32,
)
```

When an estimator is used for `min_semantic` filtering during generation, all candidates of a batch are scored with a single `estimate_batch` call.

---

### Metric-Based Quality Estimation

`MetricQualityEstimator` measures the same three dimensions with the metrics that label the Chimera training data, so its scores can be compared directly with the control values you request:

| Score | Metric |
| :--- | :--- |
| `lexical_score` | Jaccard similarity over lowercased, whitespace-separated words |
| `syntactic_score` | Tree edit similarity of Stanza constituency trees, cut at depth 3 |
| `semantic_score` | BERTScore F1 with `vinai/phobert-base`, after VnCoreNLP word segmentation |

```python
from vietquill import MetricQualityEstimator

estimator = MetricQualityEstimator()
scores = estimator.estimate_batch([(original, paraphrase)])

# Only the dimensions you need; each metric is loaded on first use
fast = MetricQualityEstimator(dimensions=("lexical",))
```

See [Installation](installation.md#word-segmentation-for-semantic-scores) for the requirements of the semantic and syntactic scores. Pass `word_segmenter=None` to skip segmentation; semantic scores are then on a different, generally lower scale.

The neural estimators above were trained on other labels. Do not compare their scores with these, or with Chimera control values.

---

### Individual Estimators

VietQuill includes modular estimators for specific evaluation dimensions:

#### 1. Lexical Estimator
Measures word overlap (Jaccard similarity) between texts.

```python
from vietquill.evaluation import LexicalEstimator

estimator = LexicalEstimator()
result = estimator.estimate("Hôm nay trời đẹp quá.", "Hôm nay trời đẹp ghê.")
print(result) # {'lexical_score': 66.67}
```

#### 2. Syntactic Estimator
Parses constituency trees (using Stanza) and compares them by tree edit distance (TED).

```python
from vietquill.evaluation import SyntacticEstimator

estimator = SyntacticEstimator()
result = estimator.estimate("Mẹ nấu cơm rất ngon.", "Cơm do mẹ nấu rất ngon.")
print(result)
```

#### 3. Semantic Estimator
Scores meaning preservation with BERTScore over PhoBERT embeddings.

```python
from vietquill.evaluation import SemanticEstimator

estimator = SemanticEstimator()
result = estimator.estimate("Hà Nội là thủ đô của Việt Nam.", "Thủ đô của Việt Nam là Hà Nội.")
print(result)
```

---

### NLP Benchmark Metrics

For academic benchmarking and standardized comparison against baselines, VietQuill implements standard metrics:

| Metric | Class | Description |
| :--- | :--- | :--- |
| **BLEU** | `BLEUMetric` | Standard n-gram precision metric with brevity penalty |
| **BERTScore** | `BERTScoreMetric` | Token-level contextualized embedding similarity |
| **ParaScore** | `ParaScoreMetric` | Reference-based / reference-free evaluation for paraphrases |
| **Tree Edit Distance** | `TEDMetric` | APTED-based syntactic tree distance |
| **Jaccard** | `JaccardMetric` | Lexical set overlap coefficient |

#### Example: Running Benchmark Metrics

```python
from vietquill.evaluation import (
    BLEUMetric,
    BERTScoreMetric,
    JaccardMetric,
    TEDMetric
)

original = "Trí tuệ nhân tạo đang thay đổi thế giới một cách nhanh chóng."
paraphrase = "AI đang làm thay đổi thế giới với tốc độ rất nhanh."

# BLEU Score
bleu = BLEUMetric()
print(f"BLEU: {bleu.score(original, paraphrase):.4f}")

# Jaccard Similarity
jaccard = JaccardMetric()
print(f"Jaccard: {jaccard.score(original, paraphrase):.4f}")

# BERTScore
bertscore = BERTScoreMetric()
print(f"BERTScore: {bertscore.score(original, paraphrase)}")
```
