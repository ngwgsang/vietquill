"""Case study 2: Data augmentation for text classification.

Expand a small labelled intent dataset with diverse paraphrases. A quality
estimator drops every candidate that drifts in meaning, so labels stay valid.
The augmented dataset is written to augmented_intents.csv.

Run: python quickstart/02_data_augmentation.py
"""
import csv

import torch

from vietquill import (
    EnsembleModelForParaphraseGeneration,
    EnsembleModelForParaphraseQualityEstimation,
    ParaphraseStyle,
)

DATASET = [
    ("Tôi muốn đặt vé máy bay đi Hà Nội vào sáng mai.", "book_flight"),
    ("Cho tôi hỏi chuyến bay đến Đà Nẵng còn chỗ không?", "book_flight"),
    ("Tôi muốn hủy đơn hàng vừa đặt hôm qua.", "cancel_order"),
    ("Làm sao để hủy đơn hàng đã thanh toán?", "cancel_order"),
    ("Thời tiết ở Huế cuối tuần này thế nào?", "weather"),
    ("Ngày mai thành phố Hồ Chí Minh có mưa không?", "weather"),
]
AUGMENT_PER_SAMPLE = 3
MIN_SEMANTIC = 85
OUTPUT = "augmented_intents.csv"

torch.manual_seed(42)
model = EnsembleModelForParaphraseGeneration()
estimator = EnsembleModelForParaphraseQualityEstimation()

texts = [text for text, _ in DATASET]
batches = model.paraphrases(
    texts,
    style=ParaphraseStyle.DIVERSE,
    num_candidates=AUGMENT_PER_SAMPLE,
)

rows = []
for (text, label), candidates in zip(DATASET, batches):
    rows.append({"text": text, "label": label, "source": "original"})
    for cand in candidates:
        # Strict filter: a paraphrase that changes the meaning would carry a wrong label
        if cand != text and estimator.estimate(text, cand)["semantic_score"] >= MIN_SEMANTIC:
            rows.append({"text": cand, "label": label, "source": "paraphrase"})

with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["text", "label", "source"])
    writer.writeheader()
    writer.writerows(rows)

for row in rows:
    print(f"[{row['label']:<12}] ({row['source']:<10}) {row['text']}")
print(f"\n{len(DATASET)} -> {len(rows)} samples, saved to {OUTPUT}")
