"""Offline tests for joint (Chimera) checkpoints, using a tiny random T5."""

import json
import unicodedata

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

from vietquill import AutoModelForParaphraseGeneration, MetricQualityEstimator
from vietquill.generation.controllable_paraphraser.control import (
    CONTROL_FILE,
    ControlSchema,
)

AXES = ["SEM", "SYN", "LEX"]
BINS = list(range(5, 100, 5))
# Values from the released Chimera checkpoint; combo counts reduced to a few entries.
CONFIG = {
    "qc_gap": 5,
    "qc_bins": BINS,
    "qc_order": AXES,
    "na_tokens": [f"{a}_NA" for a in AXES],
    "type_tokens": {"question": "T_QUES", "sentence": "T_SENT"},
    "median_bins": {"SEM": 75, "SYN": 75, "LEX": 50},
    "median_bins_by_type": {
        "question": {"SEM": 70, "SYN": 75, "LEX": 50},
        "sentence": {"SEM": 75, "SYN": 75, "LEX": 55},
    },
    "lex_mode": "residual",
    "lex_fit": [0.01731520927959838, -1.221856387966885, 32.32975328023259],
    "lex_res_center": 50,
    "lex_res_scale": 2,
    "combo_counts": {"85_60_25": 67, "80_60_25": 90},
    "combo_counts_by_type": {
        "question": {"85_60_25": 3, "80_60_25": 40},
        "sentence": {"85_60_25": 64, "80_60_25": 50},
    },
    "sem_word_segmenter": "vncorenlp",
}
WORDS = "hôm nay trời đẹp quá . ? : bạn khỏe không".split()


@pytest.fixture
def schema():
    return ControlSchema(CONFIG)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("chimera")
    control = ControlSchema(CONFIG).control_tokens
    vocab = {t: i for i, t in enumerate(["<pad>", "</s>", "<unk>", *WORDS])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens(control)
    backend.post_processor = processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)]
    )
    PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    ).save_pretrained(path)
    torch.manual_seed(0)
    T5ForConditionalGeneration(
        T5Config(
            vocab_size=len(vocab) + len(control), d_model=16, d_kv=8, d_ff=32,
            num_layers=1, num_heads=2, decoder_start_token_id=0,
        )
    ).save_pretrained(path)
    (path / CONTROL_FILE).write_text(json.dumps(CONFIG), encoding="utf-8")
    return str(path)


@pytest.fixture
def generator(checkpoint):
    gen = AutoModelForParaphraseGeneration(checkpoint, device="cpu")
    gen.inputs = []
    encode = gen._encode

    def recording_encode(inputs, source_length):
        gen.inputs.append(list(inputs))
        return encode(inputs, source_length)

    gen._encode = recording_encode
    return gen


def test_type_token_and_free_axes(generator):
    out = generator.paraphrases(["bạn khỏe không ?", "hôm nay trời đẹp ."], max_length=8)
    assert len(out) == 2
    assert generator.inputs == [[
        "T_QUES SEM_NA SYN_NA LEX_NA : bạn khỏe không ?",
        "T_SENT SEM_NA SYN_NA LEX_NA : hôm nay trời đẹp .",
    ]]


def test_kind_can_be_forced_or_disabled(generator):
    generator.paraphrase("bạn khỏe không ?", kind="sentence", semantic=80, max_length=8)
    generator.paraphrase("bạn khỏe không ?", kind=None, semantic=80, max_length=8)
    assert [i[0].split(" : ")[0] for i in generator.inputs] == [
        "T_SENT SEM_80 SYN_NA LEX_NA", "SEM_80 SYN_NA LEX_NA",
    ]
    with pytest.raises(ValueError):
        generator.paraphrase("a", kind="exclamation")


@pytest.mark.parametrize(
    "level", [{"semantic": -1}, {"syntactic": 101}, {"lexical": -5}, {"lexical_relative": 150}]
)
def test_levels_outside_0_100_are_rejected(generator, level):
    name = next(iter(level))
    with pytest.raises(ValueError, match=name):
        generator.paraphrase("hôm nay trời đẹp .", max_length=8, **level)
    assert generator.inputs == []


def test_absolute_lexical_is_converted_to_relative(schema):
    # Expected overlap at SEM 85 is about 53.6, so 40 is below normal.
    assert schema.to_relative_lexical(40, 85) == pytest.approx(22.85, abs=0.01)
    assert schema.resolve_bins(semantic=85, lexical=40)["LEX"] == 25
    assert schema.resolve_bins(semantic=85, lexical_relative=40)["LEX"] == 40
    # Without a semantic level, the median of the kind of text is the reference.
    question = schema.resolve_bins(lexical=40, kind="question")
    sentence = schema.resolve_bins(lexical=40, kind="sentence")
    assert question["LEX"] > sentence["LEX"]
    with pytest.raises(ValueError):
        schema.resolve_bins(lexical=40, lexical_relative=40)


def test_quantize_rounds_half_up_and_clamps(schema):
    assert [schema.quantize(v) for v in (0, 52.4, 52.5, 100)] == [5, 50, 55, 95]


def test_rare_combinations_snap_per_kind(schema):
    levels = dict(semantic=85, syntactic=60, lexical_relative=25)
    assert schema.resolve_bins(**levels, kind="sentence")["SEM"] == 85
    assert schema.resolve_bins(**levels, kind="question")["SEM"] == 80
    assert schema.resolve_bins(**levels, kind="question", snap=False)["SEM"] == 85


def test_lexical_relative_replaces_style_level(generator):
    generator.paraphrase(
        "hôm nay .", style="conservative", lexical_relative=30, snap=False, max_length=8
    )
    assert generator.inputs[0][0].startswith("T_SENT SEM_95 SYN_90 LEX_30 :")


def test_source_is_nfc_normalized(generator):
    generator.paraphrase(unicodedata.normalize("NFD", "trời đẹp"), max_length=8)
    assert generator.inputs[0][0].endswith(": trời đẹp")


@pytest.mark.parametrize("decoding", [{"num_beams": 4}, {"do_sample": True, "num_beams": 1}])
@pytest.mark.parametrize("guidance", [0.0, 0.5])
def test_control_tokens_are_never_generated(generator, monkeypatch, decoding, guidance):
    outputs = []
    generate = generator.model.generate
    monkeypatch.setattr(
        generator.model, "generate", lambda **kw: outputs.append(generate(**kw)) or outputs[-1]
    )
    generator.paraphrases(
        ["bạn khỏe không ?", "hôm nay trời đẹp quá ."],
        semantic=80, guidance=guidance, max_length=12, num_candidates=2, **decoding,
    )
    assert not set(outputs[0].flatten().tolist()) & set(generator._control_token_ids)
    assert len(generator.inputs) == (2 if guidance else 1)


def test_guidance_reference_equal_to_prompt_changes_nothing(generator):
    # With every axis free, prompt and reference are identical.
    text = "hôm nay trời đẹp ."
    assert generator.paraphrase(text, max_length=12) == generator.paraphrase(
        text, guidance=1.0, max_length=12
    )


def test_checkpoint_without_schema_keeps_plain_prefix(checkpoint, tmp_path):
    import shutil

    shutil.copytree(checkpoint, tmp_path / "plain")
    (tmp_path / "plain" / CONTROL_FILE).unlink()
    gen = AutoModelForParaphraseGeneration(str(tmp_path / "plain"), device="cpu")
    assert gen.control is None
    inputs = []
    encode = gen._encode
    gen._encode = lambda batch, length: inputs.extend(batch) or encode(batch, length)
    gen.paraphrase("hôm nay .", max_length=8)
    assert inputs == ["SEM_90 SYN_85 LEX_80 : hôm nay ."]
    with pytest.raises(ValueError, match="guidance"):
        gen.paraphrase("hôm nay .", guidance=0.5)
    with pytest.raises(ValueError):
        gen.score(["a"], ["b"])


def test_unknown_control_tokens_are_rejected(schema, checkpoint):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
    )
    with pytest.raises(ValueError, match="SEM_5"):
        schema.control_token_ids(tokenizer)


def test_score_adds_relative_lexical(generator):
    class FakeSemantic:
        def estimate_batch(self, pairs):
            return [{"semantic_score": 85.0} for _ in pairs]

    estimator = MetricQualityEstimator()
    estimator._estimators["semantic"] = FakeSemantic()
    generator._metric_estimator = estimator
    scores = generator.score(["a b"], ["a c"], dimensions=("lexical", "semantic"))[0]
    assert scores["lexical_score"] == 33.33
    assert scores["lexical_relative_score"] == pytest.approx(9.51, abs=0.01)
    assert generator.score(["a b"], ["a b"], dimensions=("lexical",)) == [{"lexical_score": 100.0}]
    with pytest.raises(ValueError):
        generator.score(["a"], [])
    with pytest.raises(ValueError):
        MetricQualityEstimator(dimensions=("lex",))
