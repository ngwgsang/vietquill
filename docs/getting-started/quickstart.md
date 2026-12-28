# Quickstart

Get started with VietQuill in less than 5 minutes!

### 1. Single Sentence Paraphrasing

The primary interface for paraphrase generation is `AutoModelForParaphraseGeneration`. By default it loads [Chimera](generation.md#the-chimera-checkpoint), one model for both sentences and questions.

```python
from vietquill import AutoModelForParaphraseGeneration

# Initializes model and downloads weights from Hugging Face if not cached
model = AutoModelForParaphraseGeneration()

text = "Hôm nay trời đẹp quá, mình muốn đi dạo công viên."
results = model.paraphrase(text)

print(results)
```

### 2. Generating Multiple Candidates

Use the `num_candidates` parameter to generate a list of alternative candidate sentences:

```python
results = model.paraphrase(
    "Thủ đô của nước Pháp là thành phố nào?",
    num_candidates=3
)

for idx, cand in enumerate(results, start=1):
    print(f"{idx}. {cand}")
```

### 3. Using Style Presets

VietQuill provides predefined generation styles via `ParaphraseStyle`:

```python
from vietquill import AutoModelForParaphraseGeneration, ParaphraseStyle

model = AutoModelForParaphraseGeneration()
sentence = "Mỗi ngày, có bao nhiêu người Việt Nam sử dụng mạng xã hội?"

# Conservative: High semantic similarity, low lexical modification
print(model.paraphrase(sentence, style=ParaphraseStyle.CONSERVATIVE))

# Balanced: Good balance between diversity and meaning preservation
print(model.paraphrase(sentence, style=ParaphraseStyle.BALANCED))

# Diverse: Strong structural and vocabulary variations
print(model.paraphrase(sentence, style=ParaphraseStyle.DIVERSE))
```

`BALANCED` and `DIVERSE` use sampling, so their outputs vary between calls; call `torch.manual_seed(...)` first for reproducible results. See [Style Presets](generation.md#style-presets) for the decoding settings of each style.

### 4. Fine-Grained Attribute Control

You can directly control attributes on a scale of `0` to `100`:

- `lexical`: Desired lexical similarity / overlap (higher = more word preservation).
- `syntactic`: Desired syntactic similarity / tree overlap.
- `semantic`: Desired semantic preservation.

An attribute you leave out is not constrained.

```python
result = model.paraphrase(
    "Tôi rất thích ăn phở vào buổi sáng và uống một cốc cà phê nóng.",
    lexical=70,
    syntactic=70,
    semantic=85,
    num_candidates=2
)
print(result)
```

### 5. Measuring Paraphrase Quality

`score` measures outputs with the same metrics, and on the same scale, as the control values above:

```python
source = "Tôi rất thích ăn phở vào buổi sáng và uống một cốc cà phê nóng."
print(model.score([source], [result[0]], dimensions=("lexical", "syntactic")))
```

The `semantic` dimension also needs Java and an extra package, see [Installation](installation.md#word-segmentation-for-semantic-scores).

### 6. Estimating Quality with a Neural Model

A neural estimator predicts all three scores in one pass, on its own scale. Use the `sentence` model for statements and the `question` model for questions:

```python
from vietquill import AutoModelForQualityEstimation

estimator = AutoModelForQualityEstimation(
    "ngwgsang/vietquill-velectra-estimator-sentence-tsubaki"
)

original = "Hôm nay trời đẹp quá, mình muốn đi dạo công viên."
paraphrase = "Thời tiết hôm nay thật tuyệt, tôi muốn tản bộ trong công viên."

scores = estimator.estimate(original, paraphrase)
print(scores)
```
