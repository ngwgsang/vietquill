# Models & Checkpoints

The official VietQuill checkpoint is **VietQuill Base**, published on the Hugging Face Hub. [`AutoModelForParaphraseGeneration`](api/generation.md) loads it by default:

| Model | Class | Size |
| :--- | :--- | :--- |
| [`ngwgsang/vietquill-base`](https://huggingface.co/ngwgsang/vietquill-base) | [`AutoModelForParaphraseGeneration`](api/generation.md) | 904 MB |

It is one model for both Vietnamese sentences and questions. See [The VietQuill Base Checkpoint](getting-started/generation.md#the-vietquill-base-checkpoint) for its controls and limits.

---

### Model Details

- **Base Architecture**: ViT5-base (Vietnamese T5 pre-trained on a large-scale Vietnamese corpus).
- **Control Scale**: Control values are on the scale of word Jaccard (LEX), constituency-tree similarity (SYN) and PhoBERT BERTScore (SEM).
- **Control Schema**: `vietquill_control.json` in the repository, read automatically.
- **Input Representation**:
  ```text
  T_QUES|T_SENT SEM_<5..95|NA> SYN_<5..95|NA> LEX_<5..95|NA> : <Input Text>
  ```
  `NA` means no request for that axis, and `LEX` is relative to the overlap that is normal at the requested `SEM`.
