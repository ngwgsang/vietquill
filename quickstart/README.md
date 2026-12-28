# VietQuill Quickstart

Self-contained case studies. Each script is a single file you can run directly
or copy into a notebook cell.

| Script | Case study | Output |
| :--- | :--- | :--- |
| `01_basic_paraphrase.py` | Single sentence, multiple candidates, style presets, attribute control, quality estimation | console |
| `02_data_augmentation.py` | Augment a labelled intent-classification dataset, filtering out meaning drift | `augmented_intents.csv` |
| `03_quality_ranking.py` | Over-generate, score with the estimator and pick the candidate closest to a target profile | console |
| `04_chatbot_faq_expansion.py` | Expand FAQ questions into variants for a retrieval / intent-matching chatbot | `faq_expanded.jsonl` |
| `05_benchmark_viqp.py` | Benchmark on a ViQP test sample with BLEU, Self-BLEU and BERTScore | console |
| `06_fewshot_llm_style.py` | Custom style transfer (casual to formal) with an LLM through the Mimic few-shot API | console |

## Setup

```bash
pip install -U vietquill
python quickstart/01_basic_paraphrase.py
```

On Google Colab:

```python
!pip install -q -U vietquill
!python quickstart/01_basic_paraphrase.py
```

Model weights are downloaded from the Hugging Face Hub on the first run. A GPU is
used automatically when available.

Scripts 02 and 03 score the `semantic` dimension with `MetricQualityEstimator`, which
needs Java and the VnCoreNLP extra:

```bash
pip install -U "vietquill[vncorenlp]"
```

Script 06 calls an OpenAI-compatible API instead of the local models:

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://openrouter.ai/api/v1   # optional
export LLM_MODEL=qwen/qwen-2.5-72b-instruct           # optional, default gpt-4o-mini
python quickstart/06_fewshot_llm_style.py
```

## Notes

- `BALANCED` / `DIVERSE` styles and sampling give different outputs on each run;
  the scripts call `torch.manual_seed(42)` for reproducibility.
- The quality estimator is a coarse filter: it removes clearly off-meaning
  candidates but can still score an awkward or subtly wrong paraphrase highly.
  Review augmented data before training on it.
- On Windows, set `PYTHONUTF8=1` if the console fails to print Vietnamese text.
