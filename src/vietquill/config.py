"""
Default configuration for VietQuill.
This file contains the default settings.
"""

MODELS = {
    # Joint checkpoint: one model for questions and sentences (AutoModelForParaphraseGeneration).
    "paraphraser": {
        "hub_id": "ngwgsang/vietquill-base",
    },
    # Two-model repository with sentence/ and question/ (EnsembleModelForParaphraseGeneration).
    "paraphraser_ensemble": {
        "hub_id": "ngwgsang/vietquill-vit5-base-ume",
    },
    "estimators": {
        "hub_id": "ngwgsang/vietquill-velectra-estimator-tsubaki",
    },
}

GENERATION = {
    "max_length": 128,
    "num_beams": 5,
    "num_candidates": 1,
    # Texts per generate() call in paraphrases(); bounds GPU memory on large inputs.
    "batch_size": 16,
    "early_stopping": True,
    "no_repeat_ngram_size": 2,
    # Set to True to sample with top_k/top_p/temperature below (beam-sampling when
    # num_beams > 1, plain sampling when num_beams == 1).
    "do_sample": False,
    "top_k": 50,
    "top_p": 0.95,
    "temperature": 1.0,
}

EVALUATION = {
    "bertscore": {
        "model": "vinai/phobert-base",
        "lang": "vi",
        "num_layers": 12,
        "batch_size": 16,
    },
    "parascore": {
        "model": "vinai/phobert-base",
        "lang": "vi",
        "num_layers": 12,
        "batch_size": 16,
    },
}

# Combined default config
DEFAULT_CONFIG = {
    "models": MODELS,
    "generation": GENERATION,
    "evaluation": EVALUATION,
}
