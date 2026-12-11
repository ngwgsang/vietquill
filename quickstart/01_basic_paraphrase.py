"""Case study 1: Basic paraphrasing.

Generate paraphrases for one sentence, several candidates, style presets
and fine-grained lexical / syntactic / semantic control.

Run: python quickstart/01_basic_paraphrase.py
"""
import torch

from vietquill import (
    EnsembleModelForParaphraseGeneration,
    EnsembleModelForParaphraseQualityEstimation,
    ParaphraseStyle,
)

torch.manual_seed(42)  # BALANCED / DIVERSE use sampling
model = EnsembleModelForParaphraseGeneration()

text = "Hôm nay trời đẹp quá, mình muốn đi dạo công viên."
question = "Thủ đô của nước Pháp là thành phố nào?"

print("== Default ==")
print(model.paraphrase(text))

print("\n== Multiple candidates (question routed to the question model) ==")
for i, cand in enumerate(model.paraphrase(question, num_candidates=3), 1):
    print(f"{i}. {cand}")

print("\n== Style presets ==")
for style in ParaphraseStyle:
    print(f"{style.name:<12} {model.paraphrase(text, style=style)}")

print("\n== Fine-grained control (0-100) ==")
# Control values only nudge the output; the decoding settings of the style
# presets above have a much larger effect on diversity.
sentence = "Tôi rất thích ăn phở vào buổi sáng và uống một cốc cà phê nóng."
print(model.paraphrase(sentence, lexical=70, syntactic=70, semantic=95, num_candidates=2))

print("\n== Quality estimation ==")
estimator = EnsembleModelForParaphraseQualityEstimation()
print(estimator.estimate(text, "Thời tiết hôm nay thật tuyệt, tôi muốn tản bộ trong công viên."))
