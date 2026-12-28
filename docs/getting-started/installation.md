# Installation

This guide walks you through setting up VietQuill in your Python environment.

### Prerequisites

- **Python**: `>= 3.10`
- **PyTorch**: `>= 2.0.0` (with CUDA support recommended for GPU acceleration)

### Basic Installation

You can install VietQuill directly from PyPI using `pip`:

```bash
pip install vietquill
```

Or install in editable mode from source:

```bash
git clone https://github.com/ngwgsang/vietquill.git
cd vietquill
pip install -e .
```

### Word Segmentation for Semantic Scores

`model.score(...)` and `MetricQualityEstimator` compute semantic scores on text segmented by VnCoreNLP, as in the training labels of VietQuill Base. This needs Java and an optional dependency:

```bash
pip install "vietquill[vncorenlp]"
```

Syntactic scores depend on the parser version. To match those labels exactly, use the same Stanza release:

```bash
pip install stanza==1.14.0
```

Generating paraphrases needs neither of these.

### Installing Optional Documentation Dependencies

If you wish to build or preview this documentation locally:

```bash
pip install "vietquill[docs]"
```

Or manually:

```bash
pip install mkdocs-material "mkdocstrings[python]" mkdocs-autorefs "pymdown-extensions<12"
```

Then preview with `mkdocs serve`.

!!! note
    `pymdown-extensions` 12 is not yet compatible with `mkdocstrings` (`Highlight.__init__() missing 1 required positional argument: 'md'`), so it is pinned below 12.

### GPU Acceleration Setup (PyTorch with CUDA)

VietQuill models use Seq2Seq transformers (such as ViT5) and PhoBERT for semantic scores. A CUDA-enabled GPU significantly speeds up inference.

If you have an NVIDIA GPU, install the appropriate PyTorch build according to your CUDA driver:

```bash
# Example for CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Verify your GPU is available:

```python
import torch
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
```

VietQuill automatically selects `cuda` if available, and falls back to `cpu` otherwise.
