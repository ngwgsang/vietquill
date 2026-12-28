# Paraphrase Generation

This guide details how to configure and run controllable paraphrase generation with VietQuill.

### How Controllable Generation Works

VietQuill allows you to steer how the model paraphrases sentences using three control knobs (values from `0` to `100`, rounded to the nearest 5). With the default checkpoint, a knob you leave out is not constrained:

| Parameter | What It Controls | Lower Value (0 - 40) | Higher Value (70 - 100) |
| :--- | :--- | :--- | :--- |
| **`lexical`** | Vocabulary overlap | Replaces many words with synonyms | Retains original wording & key terms |
| **`syntactic`** | Sentence structure | Restructures clauses and grammar | Keeps original sentence pattern |
| **`semantic`** | Meaning preservation | More creative / flexible rewriting | Strictly faithful to original meaning |

VietQuill turns these values into the control prefix the loaded checkpoint expects:

| Checkpoint | Prefix |
| :--- | :--- |
| Chimera (default) | `T_SENT SEM_90 SYN_85 LEX_NA : <your_text>` |
| Tsubaki, Ume | `SEM_90 SYN_85 LEX_80 : <your_text>` |

---

### Generation Methods

#### 1. Single Text Paraphrasing: `paraphrase`

```python
from vietquill import AutoModelForParaphraseGeneration

model = AutoModelForParaphraseGeneration(device="cuda")

text = "Chính phủ đang triển khai nhiều chính sách hỗ trợ doanh nghiệp nhỏ và vừa."

results = model.paraphrase(
    text,
    lexical=60,
    syntactic=80,
    semantic=85,
    num_candidates=3,
    num_beams=5
)

for r in results:
    print("-", r)
```

#### 2. Batch Paraphrasing: `paraphrases`

For processing large datasets or multiple sentences efficiently on GPU:

```python
sentences = [
    "Hôm nay trời đẹp quá, mình muốn đi dạo công viên.",
    "Thủ đô của nước Pháp là thành phố nào?",
    "Học máy là một nhánh quan trọng của trí tuệ nhân tạo.",
    "Làm thế nào để học lập trình Python nhanh nhất?"
]

# Batch inference
batch_results = model.paraphrases(
    sentences,
    batch_size=8,
    num_candidates=2
)

for orig, cands in zip(sentences, batch_results):
    print(f"Original: {orig}")
    for c in cands:
        print(f"  -> {c}")
```

`batch_size` is the number of texts per `generate()` call and defaults to `16` (`generation.batch_size` in the config), so large inputs are always processed in chunks. Each text expands into `num_beams` (at least `num_candidates + oversample`) sequences, so lower `batch_size` if you run out of GPU memory.

---

### Style Presets

Instead of manually tuning percentages, you can use `ParaphraseStyle`:

| Style Preset | Lexical | Syntactic | Semantic | Decoding | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ParaphraseStyle.CONSERVATIVE` | 80 | 90 | 95 | Beam search | Proofreading, minor rephrasing, high precision |
| `ParaphraseStyle.BALANCED` | 65 | 85 | 85 | Sampling, `top_p=0.9`, `temperature=0.7`, `oversample=4` | General-purpose paraphrasing |
| `ParaphraseStyle.DIVERSE` | 40 | 60 | 85 | Sampling, `top_p=0.95`, `temperature=1.0`, `oversample=6`, `min_semantic=80` | Data augmentation, creative rewriting |

Each style also sets decoding defaults. The presets were tuned on the Ume checkpoints, whose output changes little with the control values alone. Arguments you pass explicitly (`num_beams`, `top_p`, `do_sample`, ...) always override the preset. Sampled styles give different outputs on each call; seed with `torch.manual_seed` for reproducibility.

`DIVERSE` can drift in meaning. Supply a quality estimator to drop candidates whose estimated semantic score is below `min_semantic` (the best-scoring candidate is kept if none pass). The estimator is never loaded implicitly; pass it per call or set `model.estimator` once:

```python
from vietquill import MetricQualityEstimator

# Same scale as the Chimera control values
model.estimator = MetricQualityEstimator(dimensions=("semantic",))
diverse = model.paraphrase(text, style=ParaphraseStyle.DIVERSE)  # filtered, min_semantic=80
strict = model.paraphrase(text, style=ParaphraseStyle.DIVERSE, min_semantic=90)
```

This estimator needs Java, see [Installation](installation.md#word-segmentation-for-semantic-scores). `AutoModelForQualityEstimation` works without it, but scores on a different scale, so choose `min_semantic` accordingly.

```python
from vietquill import AutoModelForParaphraseGeneration, ParaphraseStyle

model = AutoModelForParaphraseGeneration()

text = "Dữ liệu lớn đóng vai trò then chốt trong chuyển đổi số."

conservative = model.paraphrase(text, style=ParaphraseStyle.CONSERVATIVE)
balanced = model.paraphrase(text, style="balanced") # Strings are also accepted
diverse = model.paraphrase(text, style=ParaphraseStyle.DIVERSE)
```

---

### Advanced Decoding Parameters

`paraphrase` and `paraphrases` forward arbitrary keyword arguments to Hugging Face `transformers.GenerationConfig`:

- `max_length` (int): Maximum generated sequence length (default: 128).
- `num_beams` (int): Number of beams for beam search (default: 5). With `do_sample=True`, `num_beams=1` draws independent samples.
- `no_repeat_ngram_size` (int): Prevent repetition of n-grams (default: 3 with Chimera, 2 with other checkpoints).
- `do_sample` (bool): Sample instead of beam search (default: False).
- `oversample` (int): Extra sequences generated beyond `num_candidates` for de-duplication and filtering (default: 2).
- `estimator` / `min_semantic`: Optional semantic filtering, see Style Presets above.
- `temperature` (float): Sampling temperature (if `do_sample=True`).
- `top_p` (float): Nucleus sampling cutoff.

---

### The Chimera Checkpoint

`AutoModelForParaphraseGeneration` loads **Chimera** by default, a single model for both questions and sentences. Its repository ships a `vietquill_control.json` that defines the control format, and the class follows it automatically:

- **Type token.** The prefix starts with `T_QUES` or `T_SENT`, chosen by the final `?`. Override it with `kind="question"`, `"sentence"` or `None` (no token).
- **Optional axes.** Any of `semantic`, `syntactic`, `lexical` you omit is sent as `*_NA`, meaning "no request".
- **Relative lexical control.** `lexical` is still the absolute word overlap (0-100); it is converted to the overlap relative to what is normal at that semantic level. Pass `lexical_relative` to set that value directly (50 = normal, lower = fewer shared words).
- **`snap`** (default `True`). Combinations that are rare in the training data are moved to the nearest well-covered one.
- **`guidance`** (default `0`). Experimental: amplifies the control tokens while decoding, at roughly twice the cost.

Control is monotonic on all three axes, but the reachable range is narrower than 0-100: beam search measured about 58-98 for `semantic`, 58-92 for `syntactic` and 36-79 for `lexical_relative`. With beam search, `semantic` of 90 or more often copies the source (20-74% of outputs); exact copies are dropped when another candidate exists, and sampling copies less.

`score` measures outputs on the same scale as the control values. See [Installation](installation.md#word-segmentation-for-semantic-scores) for what it needs to match the training labels:

```python
model.score(sources, paraphrases)  # lexical, syntactic, semantic and lexical_relative scores
model.score(sources, paraphrases, dimensions=("lexical",))
```

Use [`MetricQualityEstimator`](evaluation.md#metric-based-quality-estimation) for the same metrics as a standalone estimator, for example with `min_semantic`. The neural estimators were trained on a different scale.

---

### Other Checkpoints

A single Tsubaki or Ume checkpoint loads with the same class and keeps the plain prefix. Omitted knobs default to `semantic=90`, `syntactic=85`, `lexical=80`, and the Chimera-only arguments (`kind`, `lexical_relative`, `snap`, `guidance`) raise an error:

```python
model = AutoModelForParaphraseGeneration(
    hub_id="ngwgsang/vietquill-vit5-base-sentence-tsubaki",
    device="cuda"
)
```
