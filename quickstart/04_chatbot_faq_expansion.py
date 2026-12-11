"""Case study 4: Expanding chatbot FAQ questions.

Users ask the same thing in many ways. Paraphrase each FAQ question into
variants and export (question, answer) pairs as JSONL to train or test a
retrieval / intent-matching chatbot.

Run: python quickstart/04_chatbot_faq_expansion.py
"""
import json

import torch

from vietquill import EnsembleModelForParaphraseGeneration, ParaphraseStyle

FAQ = [
    {
        "question": "Làm thế nào để đổi mật khẩu tài khoản?",
        "answer": "Vào Cài đặt > Bảo mật > Đổi mật khẩu và làm theo hướng dẫn.",
    },
    {
        "question": "Phí vận chuyển cho đơn hàng nội thành là bao nhiêu?",
        "answer": "Đơn hàng nội thành được miễn phí vận chuyển từ 300.000đ.",
    },
    {
        "question": "Tôi có thể trả hàng trong bao nhiêu ngày?",
        "answer": "Bạn có thể trả hàng trong vòng 7 ngày kể từ khi nhận hàng.",
    },
]
VARIANTS_PER_QUESTION = 4
OUTPUT = "faq_expanded.jsonl"

torch.manual_seed(42)
model = EnsembleModelForParaphraseGeneration()

variants = model.paraphrases(
    [item["question"] for item in FAQ],
    style=ParaphraseStyle.BALANCED,
    num_candidates=VARIANTS_PER_QUESTION,
)

with open(OUTPUT, "w", encoding="utf-8") as f:
    for faq_id, (item, questions) in enumerate(zip(FAQ, variants)):
        print(f"\nFAQ #{faq_id}: {item['question']}")
        for q in dict.fromkeys([item["question"], *questions]):
            f.write(json.dumps({"faq_id": faq_id, "question": q, "answer": item["answer"]},
                               ensure_ascii=False) + "\n")
            if q != item["question"]:
                print(f"  - {q}")

print(f"\nSaved to {OUTPUT}")
