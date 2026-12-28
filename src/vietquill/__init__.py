from vietquill.generation import (
    AutoModelForParaphraseGeneration,
    ControlValue,
    EnsembleModelForParaphraseGeneration,
    FewshotModelForControllableParaphraseGeneration,
    Mimic,
    MimicControl,
    MimicExample,
    ParaphraseStyle,
    VietQuillMimicParaphraseGenerator,
)
from vietquill.evaluation import (
    AutoModelForParaphraseQualityEstimation,
    AutoModelForQualityEstimation,
    EnsembleModelForParaphraseQualityEstimation,
    MetricQualityEstimator,
)

__version__ = "2.2.0"

__all__ = [
    "AutoModelForParaphraseGeneration",
    "EnsembleModelForParaphraseGeneration",
    "EnsembleModelForParaphraseQualityEstimation",
    "AutoModelForQualityEstimation",
    "AutoModelForParaphraseQualityEstimation",
    "MetricQualityEstimator",
    "ParaphraseStyle",
    "ControlValue",
    "Mimic",
    "MimicControl",
    "MimicExample",
    "FewshotModelForControllableParaphraseGeneration",
    "VietQuillMimicParaphraseGenerator",
]
