# Models & Checkpoints

VietQuill provides officially trained checkpoints published on the Hugging Face Hub under the [`ngwgsang`](https://huggingface.co/collections/ngwgsang/vietquill) organization.

---

### Official Model Hub Collection

VietQuill models are divided into three series based on training data characteristics:

#### 1. Chimera Series (default)
**Chimera** is one joint model for both sentences and questions, trained on the synthesized data plus ViQPC pairs. `AutoModelForParaphraseGeneration` loads it by default:

| Model | Class | Size |
| :--- | :--- | :--- |
| [`ngwgsang/vietquill-base`](https://huggingface.co/ngwgsang/vietquill-base) | [`AutoModelForParaphraseGeneration`](api/generation.md) | 904 MB |

See [The Chimera Checkpoint](getting-started/generation.md#the-chimera-checkpoint) for its controls and limits.

#### 2. Tsubaki Series
The **Tsubaki** series models are trained on public research datasets (**ViSP** for sentences and **ViQP** for questions). Ideal for standard sentence rewriting, research benchmarks, and question variations:

| Model | Class | Size |
| :--- | :--- | :--- |
| [`ngwgsang/vietquill-vit5-base-sentence-tsubaki`](https://huggingface.co/ngwgsang/vietquill-vit5-base-sentence-tsubaki) | [`AutoModelForParaphraseGeneration`](api/generation.md) | 2.09 GB |
| [`ngwgsang/vietquill-vit5-base-question-tsubaki`](https://huggingface.co/ngwgsang/vietquill-vit5-base-question-tsubaki) | [`AutoModelForParaphraseGeneration`](api/generation.md) | 2.09 GB |

#### 3. Ume Series
The **Ume** series models are trained on **100K synthesized data** comprising longer, more structurally complex, and diverse sentence pairs (sentences: [`ngwgsang/vietquill-qcpg-100k-synthesis-sentence`](https://huggingface.co/datasets/ngwgsang/vietquill-qcpg-100k-synthesis-sentence), questions: [`ngwgsang/vietquill-qcpg-100k-synthesis-question`](https://huggingface.co/datasets/ngwgsang/vietquill-qcpg-100k-synthesis-question)):

| Model | Class | Size |
| :--- | :--- | :--- |
| [`ngwgsang/vietquill-vit5-base-sentence-ume`](https://huggingface.co/ngwgsang/vietquill-vit5-base-sentence-ume) | [`AutoModelForParaphraseGeneration`](api/generation.md) | 2.09 GB |
| [`ngwgsang/vietquill-vit5-base-question-ume`](https://huggingface.co/ngwgsang/vietquill-vit5-base-question-ume) | [`AutoModelForParaphraseGeneration`](api/generation.md) | 2.09 GB |

---

### Model Architecture Details

#### 1. Joint Paraphrase Generator (Chimera)

- **Base Architecture**: ViT5-base, a single checkpoint without subfolders.
- **Training Data**: 200K sampled pairs, 100K questions and 100K sentences.
- **Labels**: Measured directly with word Jaccard (LEX), constituency-tree similarity (SYN) and PhoBERT BERTScore (SEM), not predicted by a quality model.
- **Control Schema**: `vietquill_control.json` in the repository, read automatically.
- **Input Representation**:
  ```text
  T_QUES|T_SENT SEM_<5..95|NA> SYN_<5..95|NA> LEX_<5..95|NA> : <Input Text>
  ```
  `NA` means no request for that axis, and `LEX` is relative to the overlap that is normal at the requested `SEM`.

#### 2. Sentence and Question Generators (Tsubaki, Ume)
**Tsubaki** and **Ume** share the same ViT5 architecture and input representation and differ only in training data. Each series has one checkpoint for sentences and one for questions, so pick the one that matches your text:

- **Base Architecture**: ViT5 (Vietnamese T5 pre-trained on large-scale Vietnamese corpus).
- **Tsubaki**: ViSP for sentences, ViQP for questions.
- **Ume**: the 100K synthesis datasets listed above, with longer, more complex sentences.
- **Input Representation**:
  ```text
  SEM_<0..100> SYN_<0..100> LEX_<0..100> : <Input Text>
  ```

#### 3. Paraphrase Quality Estimator (vELECTRA)
- **Models**: one for sentences and one for questions, loaded with [`AutoModelForQualityEstimation`](api/evaluation.md):

    | Model | Size |
    | :--- | :--- |
    | [`ngwgsang/vietquill-velectra-estimator-sentence-tsubaki`](https://huggingface.co/ngwgsang/vietquill-velectra-estimator-sentence-tsubaki) | 845 MB |
    | [`ngwgsang/vietquill-velectra-estimator-question-tsubaki`](https://huggingface.co/ngwgsang/vietquill-velectra-estimator-question-tsubaki) | 845 MB |

- **Base Architecture**: vELECTRA-base.
- **Output Heads**: Regression heads predicting:
    1. `lexical_score`: Measures token substitution / diversity.
    2. `syntactic_score`: Measures syntactic transformation divergence.
    3. `semantic_score`: Measures meaning preservation fidelity.

